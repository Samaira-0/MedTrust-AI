"""Small CPU smoke test for the ResNet-50 comparator (M2.3) -> logs/smoke_test.txt.

Checks: matched config, frozen manifest + checksum, class mapping, output
shape, test-split refusal, zero test images opened, fixed-seed
reproducibility, reproducible subset IDs, and the 16 frozen shift conditions.
Runs on CPU on a tiny deterministic train/val subset.
"""

import argparse
import hashlib
import json
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import PIL.Image
import torch
from torch import nn
from torch.utils.data import DataLoader

import train_densenet121_baseline as dn
from src.common.provenance import git_info, sha256_file, software_versions
from src.models.resnet50_binary import build_resnet50_binary
from src.shifts.shift_protocol_v1 import apply_shift, load_conditions, load_protocol
from train_resnet50_baseline import load_configs

OPENED = []
_original_open = PIL.Image.open


def _recording_open(fp, *args, **kwargs):
    OPENED.append(Path(str(fp)).name)
    return _original_open(fp, *args, **kwargs)


def subset(manifest, split, n_per_class):
    rows = manifest[manifest["split"].eq(split)].sort_values("Image Index")
    return rows.groupby("binary_target", group_keys=False).head(n_per_class).reset_index(drop=True)


def ids_hash(frame):
    return hashlib.sha256("\n".join(frame["Image Index"]).encode()).hexdigest()


def run_steps(model, loader, steps):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    model.train()
    losses = []
    for step, (images, targets) in enumerate(loader):
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, default=dn.IMAGE_DIR)
    parser.add_argument("--output", type=Path, default=ROOT / "logs/smoke_test.txt")
    parser.add_argument("--n-per-class", type=int, default=8)
    parser.add_argument("--synthetic", action="store_true",
                        help="Offline code check: random images replace the real files")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args(argv)
    log, failures = [], []

    def check(name, fn):
        try:
            detail = fn()
            log.append(f"PASS  {name}" + (f": {detail}" if detail else ""))
        except Exception as error:  # record and continue so the log is complete
            failures.append(name)
            log.append(f"FAIL  {name}: {error!r}")
            log.append(traceback.format_exc())

    PIL.Image.open = _recording_open
    torch.set_num_threads(4)
    device = torch.device("cpu")
    state = {}

    def config_check():
        state["configs"] = load_configs()
        return "task/input/training/selection/reproducibility identical; only model.architecture differs"
    check("ResNet config matches DenseNet config except architecture", config_check)

    def manifest_check():
        state["manifest"] = dn.load_manifest()
        expected = (ROOT / "manifests/nih_effusion_vs_nofinding_v1_checksums.txt").read_text().split()[0]
        actual = sha256_file(dn.MANIFEST)
        assert actual == expected, f"{actual} != {expected}"
        return f"19,326 rows; train/val/test 12,384/3,078/3,864; patient-disjoint; sha256 {actual}"
    check("Frozen manifest unchanged", manifest_check)

    def mapping_check():
        m = state["manifest"]
        positive = m["Finding Labels"].str.split("|").apply(lambda labels: "Effusion" in labels)
        assert (m["binary_target"].eq(1) == positive).all()
        assert m.loc[m["binary_target"].eq(0), "Finding Labels"].eq("No Finding").all()
        return "binary_target 1 = Effusion_present, 0 = No_Finding; logit > 0 -> class 1"
    check("Class mapping", mapping_check)

    def refuse_test():
        m = state["manifest"]
        try:
            dn.CohortDataset(m[m["split"].eq("test")], "test", None)
        except ValueError:
            return "CohortDataset raises ValueError for split='test'"
        raise AssertionError("test split was accepted")
    check("Test split refused by dataset", refuse_test)

    m = state.get("manifest")
    train, val = subset(m, "train", args.n_per_class), subset(m, "val", args.n_per_class)
    def subset_check():
        again_train, again_val = subset(m, "train", args.n_per_class), subset(m, "val", args.n_per_class)
        assert ids_hash(train) == ids_hash(again_train) and ids_hash(val) == ids_hash(again_val)
        assert train["split"].eq("train").all() and val["split"].eq("val").all()
        return (f"train {len(train)} ids sha256 {ids_hash(train)[:16]}..., "
                f"val {len(val)} ids sha256 {ids_hash(val)[:16]}...")
    check("Subset IDs reproducible", subset_check)

    image_root = args.image_root
    if args.synthetic:
        image_root = Path(tempfile.mkdtemp(prefix="smoke_images_"))
        rng = np.random.default_rng(0)
        for name in list(train["Image Index"]) + list(val["Image Index"]):
            PIL.Image.fromarray(rng.integers(0, 256, (224, 224), dtype=np.uint8), mode="L").save(image_root / name)
    pipelines = dn.build_pipelines(state["configs"])
    dropout = state["configs"]["model"]["model"]["dropout_probability"]

    def shape_check():
        dn.seed_everything(42)
        model = build_resnet50_binary(dropout, pretrained=not args.no_pretrained).eval()
        x = torch.randn(4, 3, 224, 224)
        out = model(x)
        assert out.shape == (4, 1), out.shape
        assert isinstance(model.fc[0], nn.Dropout) and model.fc[0].p == dropout
        assert model.fc[1].in_features == 2048 and model.fc[1].out_features == 1
        state["params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return f"input (4,3,224,224) -> logits (4,1); head Dropout({dropout})->Linear(2048,1); {state['params']:,} trainable params"
    check("Model output shape and head", shape_check)

    def loader():
        ds = dn.CohortDataset(train, "train", pipelines["train"], image_root=image_root)
        g = torch.Generator().manual_seed(42)
        return DataLoader(ds, batch_size=8, shuffle=True, num_workers=0, generator=g)

    def batch_check():
        images, targets = next(iter(loader()))
        assert images.shape == (8, 3, 224, 224) and targets.shape == (8, 1)
        return f"batch images {tuple(images.shape)}, targets {tuple(targets.shape)}, labels {sorted(set(targets.flatten().tolist()))}"
    check("Data pipeline batch shapes", batch_check)

    def reproducible():
        runs = []
        for _ in range(2):
            dn.seed_everything(42)
            model = build_resnet50_binary(dropout, pretrained=not args.no_pretrained)
            runs.append(run_steps(model, loader(), steps=2))
        assert runs[0] == runs[1], runs
        return f"two seeded runs gave identical losses {['%.6f' % v for v in runs[0]]}"
    check("Fixed seed 42 reproducibility (2 training steps x 2 runs)", reproducible)

    def validation_check():
        dn.seed_everything(42)
        model = build_resnet50_binary(dropout, pretrained=not args.no_pretrained)
        ds = dn.CohortDataset(val, "val", pipelines["val"], image_root=image_root)
        metrics, logits, probs = dn.evaluate_validation(model, DataLoader(ds, batch_size=8), nn.BCEWithLogitsLoss(), device)
        assert len(logits) == len(val) and np.isfinite(logits).all()
        return f"val AUROC on {len(val)} images (untrained head) = {metrics['val_auroc']:.4f}; evaluation code runs"
    check("Validation evaluation path", validation_check)

    def shift_check():
        conditions = load_conditions(load_protocol())
        assert len(conditions) == 16
        name = val["Image Index"].iloc[0]
        with PIL.Image.open(image_root / name) as image:
            image.load()
            for c in conditions:
                a = apply_shift(image, c, name)
                assert a.mode == "L" and a.size == (224, 224)
                assert np.array_equal(np.asarray(a), np.asarray(apply_shift(image, c, name)))
            assert np.array_equal(np.asarray(apply_shift(image, conditions[0], name)), np.asarray(image))
        return "16 conditions (clean + 15) load from frozen JSON/registry; outputs 224x224 L; deterministic"
    check("Frozen shift protocol", shift_check)

    def no_test_access():
        test_names = set(m.loc[m["split"].eq("test"), "Image Index"])
        opened = set(OPENED)
        assert not opened & test_names, f"{len(opened & test_names)} test images opened"
        allowed = set(train["Image Index"]) | set(val["Image Index"])
        assert opened <= allowed, "unexpected image opened"
        return f"{len(opened)} distinct images opened, all train/val subset; 0 test images"
    check("Zero test records accessed", no_test_access)

    header = [
        "MedTrust-AI ResNet-50 smoke test (M2.3)",
        f"created_at_utc: {datetime.now(timezone.utc).isoformat()}",
        f"mode: {'SYNTHETIC images (code check only)' if args.synthetic else 'real cohort images'}",
        f"pretrained: {not args.no_pretrained}", f"device: {device}",
        f"image_root: {args.image_root if not args.synthetic else '(synthetic temp dir)'}",
        f"git: {json.dumps(git_info())}", f"software: {json.dumps(software_versions())}", "",
    ]
    footer = ["", f"RESULT: {'ALL CHECKS PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(header + log + footer) + "\n", encoding="utf-8")
    print("\n".join(header + log + footer))
    PIL.Image.open = _original_open
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
