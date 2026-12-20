"""Train the ResNet-50 comparator on the frozen train split; select by val AUROC.

Matched to scripts/train_densenet121_baseline.py: the frozen manifest checks,
preprocessing/augmentation pipelines, CohortDataset (which refuses the test
split), seeding, and validation-metric code are IMPORTED from the DenseNet
trainer rather than re-implemented, so the data path is identical by
construction. Only the backbone differs. Test images are never loaded.
"""

import argparse
import json
import os
import random
import sys
import time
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
import yaml
from torch import nn
from torch.utils.data import DataLoader

import train_densenet121_baseline as dn  # frozen, committed baseline trainer
from src.common.provenance import (git_info, sha256_file, software_versions, source_hashes,
                                   write_sha256sums)
from src.models.resnet50_binary import PRETRAINED_WEIGHTS, build_resnet50_binary

EXPERIMENT_ID = "EXP-RN50-BASE-S42"
DEFAULT_EXPERIMENT_DIR = ROOT / "experiments" / EXPERIMENT_ID
MODEL_CONFIG = ROOT / "configs/resnet50_baseline_v1.yaml"
DENSENET_CONFIG = ROOT / "configs/densenet121_baseline_v1.yaml"
MATCHED_SECTIONS = ("task", "input", "training", "selection", "reproducibility")


def load_configs():
    """ResNet config + the SAME frozen preprocessing/augmentation configs."""
    configs = {}
    for key, path in (("model", MODEL_CONFIG),
                      ("preprocessing", ROOT / "configs/preprocessing_v1.yaml"),
                      ("augmentation", ROOT / "configs/augmentation_v1.yaml")):
        configs[key] = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = configs["model"]
    densenet = yaml.safe_load(DENSENET_CONFIG.read_text(encoding="utf-8"))
    for section in MATCHED_SECTIONS:
        assert config[section] == densenet[section], f"Unmatched setting vs DenseNet: {section}"
    expected_model = dict(densenet["model"], architecture="resnet50",
                          pretrained_weights=PRETRAINED_WEIGHTS)
    assert config["model"] == expected_model, "Only the architecture may differ from DenseNet"
    assert config["experiment_id"] == EXPERIMENT_ID
    return configs


def restore_rng(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader_generator"])
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, default=dn.IMAGE_DIR)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted run from checkpoint_last.pt (same settings)")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Testing only: random init (offline). Never use for the real run.")
    args = parser.parse_args(argv)

    configs = load_configs()
    config, training = configs["model"], configs["model"]["training"]
    manifest = dn.load_manifest()  # frozen counts, balance, patient-disjointness, cap of 5
    pipelines = dn.build_pipelines(configs)  # identical transforms to DenseNet
    dn.seed_everything(training["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda:
        assert device.type == "cuda", "CUDA required: enable a GPU runtime"
    torch.set_num_threads(4)
    datasets = {split: dn.CohortDataset(manifest[manifest["split"].eq(split)], split,
                                        pipelines[split], image_root=args.image_root)
                for split in ("train", "val")}
    generator = torch.Generator().manual_seed(training["seed"])
    loaders = {split: DataLoader(dataset, batch_size=training["batch_size"],
                                shuffle=(split == "train"), num_workers=0,
                                generator=generator if split == "train" else None)
               for split, dataset in datasets.items()}

    out = args.experiment_dir
    last_path = out / "checkpoint_last.pt"
    if args.resume:
        assert last_path.is_file(), f"Nothing to resume: {last_path}"
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing experiment: {out}")

    model = build_resnet50_binary(config["model"]["dropout_probability"],
                                  pretrained=not args.no_pretrained).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"],
                                  weight_decay=training["weight_decay"])
    sched = training["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=sched["mode"], factor=sched["factor"], patience=sched["patience"])
    early = training["early_stopping"]

    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        restore_rng(state["rng_state"], generator)
        history, best, bad_epochs = state["history"], state["best_val_auroc"], state["bad_epochs"]
        start_epoch = state["epoch"] + 1
        metadata = json.loads((out / "metadata.json").read_text())
        metadata.setdefault("resumed_at_epochs", []).append(start_epoch)
        if early["enabled"] and bad_epochs >= early["patience"]:
            print("Run had already early-stopped; nothing to resume.")
            return
    else:
        (out / "config_snapshot.yaml").write_text(yaml.safe_dump(configs, sort_keys=False))
        history, best, bad_epochs, start_epoch = [], float("-inf"), 0, 1
        metadata = {
            "experiment_id": EXPERIMENT_ID, "comparator_of": "EXP-DN121-BASE-S42",
            "architecture": "resnet50", "pretrained_weights":
                None if args.no_pretrained else PRETRAINED_WEIGHTS,
            "seed": training["seed"], "cohort_version": "1.0",
            "preprocessing_version": configs["preprocessing"]["version"],
            "augmentation_version": configs["augmentation"]["version"],
            **git_info(), "source_sha256": source_hashes(),
            "manifest_sha256": sha256_file(dn.MANIFEST),
            "optimizer": "AdamW", "learning_rate": training["learning_rate"],
            "weight_decay": training["weight_decay"], "loss": "BCEWithLogitsLoss",
            "batch_size": training["batch_size"],
            "dropout_probability": config["model"]["dropout_probability"],
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "best_epoch": None, "best_val_auroc": None, "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "auprc_definition": "sklearn average_precision_score (non-interpolated)",
            "descriptive_threshold": 0.5, "splits_loaded": ["train", "val"],
            "test_images_loaded": 0, "software_versions": software_versions(),
            "epoch_seconds": [], "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    for epoch in range(start_epoch, training["epochs"] + 1):
        started = time.time()
        model.train()
        train_loss = 0.0
        learning_rate = optimizer.param_groups[0]["lr"]
        for images, targets in loaders["train"]:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            assert logits.shape == targets.shape and torch.isfinite(logits).all()
            loss = criterion(logits, targets)
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(targets)
        metrics, val_logits, probabilities = dn.evaluate_validation(
            model, loaders["val"], criterion, device)
        improved = metrics["val_auroc"] > best
        if improved:
            best, bad_epochs = metrics["val_auroc"], 0
            metadata.update(best_epoch=epoch, best_val_auroc=best)
        else:
            bad_epochs += 1
        scheduler.step(metrics["val_auroc"])
        history.append({"epoch": epoch, "learning_rate": learning_rate,
                        "train_bce_nll": train_loss / len(datasets["train"]), **metrics})
        pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
        checkpoint = {"epoch": epoch, "model_state_dict": model.state_dict(),
                      "optimizer_state_dict": optimizer.state_dict(),
                      "scheduler_state_dict": scheduler.state_dict(),
                      "rng_state": dn.rng_state(generator), "configs": configs,
                      "architecture": "resnet50", "best_val_auroc": best,
                      "best_epoch": metadata["best_epoch"], "bad_epochs": bad_epochs,
                      "history": history}
        if improved:
            torch.save(checkpoint, out / "checkpoint_best.pt")
            predictions = datasets["val"].rows[["Image Index", "Patient ID", "split",
                                                "binary_target"]].copy()
            predictions["raw_logit"] = val_logits
            predictions["probability"] = probabilities
            predictions.to_csv(out / "val_predictions.csv", index=False)
            np.save(out / "val_logits.npy", val_logits)
        torch.save(checkpoint, out / "checkpoint_last.pt")  # last: makes resume safe
        metadata["epoch_seconds"].append(round(time.time() - started, 1))
        metadata.update(completed_epochs=epoch, bad_epochs=bad_epochs,
                        updated_at_utc=datetime.now(timezone.utc).isoformat())
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps(history[-1]), flush=True)
        if early["enabled"] and bad_epochs >= early["patience"]:
            print(f"Early stopping at epoch {epoch}; best epoch {metadata['best_epoch']}")
            metadata["early_stopped"] = True
            break
    metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    assert all(name not in set(manifest.loc[manifest["split"].eq("test"), "Image Index"])
               for ds in datasets.values() for name in ds.loaded_filenames), "Test image loaded!"
    metadata["test_images_loaded"] = 0
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    write_sha256sums(out)
    print(f"Finished {EXPERIMENT_ID}; no test images loaded or test predictions generated.")


if __name__ == "__main__":
    main()
