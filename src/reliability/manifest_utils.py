import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd


def get_git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "UNKNOWN"


def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def write_run_manifest(output_dir: Path, config: dict, files_to_hash: list[Path]) -> None:
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": get_git_sha(),
        "python_version": platform.python_version(),
        "test_set_accessed": False,
        "config": config,
        "sha256_checksums": {
            str(p.relative_to(output_dir)): sha256_file(p)
            for p in files_to_hash
            if p.exists()
        },
    }
    manifest_path = output_dir / "run_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[OK] Saved run manifest -> {manifest_path}")


def assert_no_test_data(df: pd.DataFrame, filepath: str) -> None:
    if "test" in str(filepath).lower():
        raise ValueError(f"FORBIDDEN: Attempted to load test file: {filepath}")
    for col in ["split", "partition", "subset"]:
        if col in df.columns:
            vals = df[col].astype(str).str.lower().unique()
            if any("test" in v for v in vals):
                raise ValueError(f"FORBIDDEN: Test split rows detected in {filepath}!")


def standardize_predictions_df(
    df: pd.DataFrame,
    filepath: str = "",
    preferred_uncertainty_col: str | None = "predictive_entropy_nats",
) -> tuple[pd.DataFrame, dict]:
    assert_no_test_data(df, filepath)
    out = df.copy()
    mapping = {}

    for c in ["Image Index", "image_id", "img_id", "filename"]:
        if c in out.columns:
            out["image_id"] = out[c].astype(str)
            mapping["image_id"] = c
            break

    for c in ["Patient ID", "patient_id", "patient"]:
        if c in out.columns:
            out["patient_id"] = out[c].astype(str)
            mapping["patient_id"] = c
            break

    for c in ["binary_target", "y_true", "label", "target"]:
        if c in out.columns:
            out["y_true"] = out[c].astype(int)
            mapping["y_true"] = c
            break

    for c in ["predicted_class", "y_pred", "pred"]:
        if c in out.columns:
            out["y_pred"] = out[c].astype(int)
            mapping["y_pred"] = c
            break

    for c in ["condition_id", "condition"]:
        if c in out.columns:
            out["condition"] = out[c].astype(str)
            mapping["condition"] = c
            break

    if preferred_uncertainty_col and preferred_uncertainty_col in out.columns:
        out["uncertainty_score"] = out[preferred_uncertainty_col].astype(float)
        mapping["uncertainty_score"] = preferred_uncertainty_col
    else:
        for c in ["predictive_entropy_nats", "confidence_uncertainty", "uncertainty_score"]:
            if c in out.columns:
                out["uncertainty_score"] = out[c].astype(float)
                mapping["uncertainty_score"] = c
                break

    return out, mapping
