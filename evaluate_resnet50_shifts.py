"""Clean + 15 frozen-shift VALIDATION inference for the ResNet-50 comparator.

Mirrors EXP-DN121-BASE-S42 stages calibration_temperature_v1 and
shift_validation_deterministic_v1:
  * load checkpoint_best.pt (no retraining / finetuning),
  * fit ONE temperature on clean validation logits (binary NLL) and reuse it
    for every shifted condition (no per-shift recalibration),
  * threshold 0.5, identical per-image columns and condition metrics.
Only split == "val" rows are ever read. Outputs go to new versioned
subdirectories; nothing existing is overwritten.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import train_densenet121_baseline as dn
from src.common.provenance import git_info, sha256_file, software_versions, write_sha256sums
from src.evaluation.metrics import (METRIC_COLUMNS, PREDICTION_COLUMNS, all_condition_metrics,
                                    fit_temperature, per_image_columns, sigmoid)
from src.models.resnet50_binary import build_resnet50_binary
from src.shifts.shift_protocol_v1 import PROTOCOL_JSON, REGISTRY_CSV, apply_shift, load_conditions, load_protocol
from train_resnet50_baseline import DEFAULT_EXPERIMENT_DIR, EXPERIMENT_ID, load_configs


class ShiftedValidationDataset(Dataset):
    """Validation images with exactly one frozen shift applied before preprocessing."""

    def __init__(self, rows, condition, transform, image_root, global_seed=42):
        if not rows["split"].eq("val").all():
            raise ValueError("Only validation rows are allowed in development analysis")
        self.rows = rows.reset_index(drop=True)
        self.condition, self.transform = condition, transform
        self.image_root, self.global_seed = Path(image_root), global_seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        name = self.rows.at[index, "Image Index"]
        assert Path(name).name == name
        with Image.open(self.image_root / name) as image:
            image.load()
            assert image.mode == "L" and image.size == (224, 224)
            shifted = apply_shift(image, self.condition, name, self.global_seed)
        tensor = self.transform(shifted)
        assert tensor.shape == (3, 224, 224) and torch.isfinite(tensor).all()
        return tensor


@torch.no_grad()
def predict_logits(model, dataset, device, batch_size, num_workers):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    return torch.cat([model(images.to(device)).float().cpu().flatten() for images in loader]).numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, default=dn.IMAGE_DIR)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--limit-per-class", type=int, default=None,
                        help="Testing only: evaluate a small balanced val subset")
    args = parser.parse_args(argv)

    exp = args.experiment_dir
    calib_dir, shift_dir = exp / "calibration_temperature_v1", exp / "shift_validation_deterministic_v1"
    for d in (calib_dir, shift_dir):
        if d.exists() and any(d.iterdir()):
            raise FileExistsError(f"Refusing to overwrite: {d}")

    configs = load_configs()
    pipelines = dn.build_pipelines(configs)
    manifest = dn.load_manifest()
    val = manifest[manifest["split"].eq("val")].reset_index(drop=True)
    if args.limit_per_class:
        val = (val.groupby("binary_target", group_keys=False).head(args.limit_per_class)
               .reset_index(drop=True))
    assert val["split"].eq("val").all()

    protocol = load_protocol()
    conditions = load_conditions(protocol)
    global_seed = protocol["shift_families"]["gaussian_noise"]["global_seed"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(exp / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    assert checkpoint.get("architecture") == "resnet50"
    model = build_resnet50_binary(configs["model"]["model"]["dropout_probability"], pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    logits = {}
    for condition in conditions:
        dataset = ShiftedValidationDataset(val, condition, pipelines["val"], args.image_root, global_seed)
        logits[condition["condition_id"]] = predict_logits(model, dataset, device,
                                                           args.batch_size, args.num_workers)
        print(f"{condition['condition_id']}: {len(dataset)} images", flush=True)

    # Checkpoint reload check: clean logits must reproduce the training-time val predictions.
    saved = pd.read_csv(exp / "val_predictions.csv").set_index("Image Index")
    reload_diff = float(np.max(np.abs(saved.loc[val["Image Index"], "raw_logit"].to_numpy()
                                      - logits["clean"])))
    print("Max |clean logit - training-time val logit|:", reload_diff)
    assert reload_diff < 1e-3, "Saved checkpoint does not reproduce its validation predictions"

    # Temperature scaling: fitted once, on clean validation only.
    targets = val["binary_target"].to_numpy().astype(int)
    temperature = fit_temperature(logits["clean"], targets)
    calib_dir.mkdir(parents=True, exist_ok=True)
    (calib_dir / "temperature_scaling.json").write_text(json.dumps({
        "method": "temperature_scaling", "version": "1.0", "experiment_id": EXPERIMENT_ID,
        "fit_split": "validation", "fit_samples": len(val), "temperature": temperature,
        "objective": "binary_negative_log_likelihood",
        "optimizer": "scipy.optimize.minimize_scalar",
        "parameterization": "positive temperature via exp(log_temperature)",
        "test_samples_accessed": 0}, indent=2) + "\n")
    calibrated = val[["Image Index", "Patient ID", "split", "binary_target"]].copy()
    calibrated["raw_logit"] = logits["clean"]
    calibrated["uncalibrated_probability"] = sigmoid(logits["clean"])
    calibrated["temperature"] = temperature
    calibrated["calibrated_logit"] = logits["clean"] / temperature
    calibrated["calibrated_probability"] = sigmoid(calibrated["calibrated_logit"])
    calibrated.to_csv(calib_dir / "val_calibrated_predictions.csv", index=False)
    write_sha256sums(calib_dir)

    frames = []
    for condition in conditions:
        frame = val[["Image Index", "Patient ID", "split", "binary_target"]].copy()
        frame["condition_id"] = condition["condition_id"]
        frame["shift_family"] = condition["shift_family"]
        frame["severity"] = condition["severity"]
        for column, values in per_image_columns(logits[condition["condition_id"]],
                                                targets, temperature).items():
            frame[column] = values
        frames.append(frame[PREDICTION_COLUMNS])
    predictions = pd.concat(frames, ignore_index=True)
    assert not predictions.duplicated(["Image Index", "condition_id"]).any()
    metrics = all_condition_metrics(predictions, [c["condition_id"] for c in conditions])
    assert list(metrics.columns) == METRIC_COLUMNS and len(metrics) == 16

    shift_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(shift_dir / "shift_all_predictions.csv", index=False)
    metrics.to_csv(shift_dir / "shift_condition_metrics.csv", index=False)
    (shift_dir / "analysis_metadata.json").write_text(json.dumps({
        "experiment_id": EXPERIMENT_ID,
        "analysis": "deterministic_progressive_distribution_shift_validation",
        "analysis_version": "1.0", "checkpoint": "checkpoint_best.pt",
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_sha256": sha256_file(exp / "checkpoint_best.pt"),
        "checkpoint_reload_max_abs_logit_diff": reload_diff,
        "temperature": temperature, "temperature_source": "clean validation temperature scaling",
        "conditions": len(conditions), "validation_samples_per_condition": len(val),
        "subset_for_testing_only": bool(args.limit_per_class),
        "shift_protocol": "distribution_shift_protocol_v1",
        "shift_protocol_sha256": sha256_file(PROTOCOL_JSON),
        "shift_registry_sha256": sha256_file(REGISTRY_CSV),
        "noise_seed_derivation": "sha256('{global_seed}|{Image Index}|{severity}')[:8] little-endian mod 2**32 -> numpy default_rng",
        "uint8_rounding": "np.rint then clip to [0,255] for brightness/contrast/noise",
        "device": str(device), **git_info(), "software_versions": software_versions(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_samples_accessed": 0,
        "important_rule": "No shift-specific recalibration, retraining, finetuning, or threshold selection was performed.",
    }, indent=2) + "\n")
    write_sha256sums(shift_dir)
    print(metrics[["condition_id", "auroc", "accuracy", "failure_detection_auroc", "aurc"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
