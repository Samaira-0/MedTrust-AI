import json
from pathlib import Path
import numpy as np
import pandas as pd
from manifest_utils import get_git_sha, standardize_predictions_df, write_run_manifest

CLEAN_VAL_CSV = Path("experiments/EXP-DN121-BASE-S42/failure_detection_val_v1/val_failure_detection_scores.csv")
OUTPUT_DIR = Path("experiments/EXP-RELIABILITY-V1")


def find_clean_val_file() -> Path:
    return CLEAN_VAL_CSV


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(CLEAN_VAL_CSV)
    df, col_map = standardize_predictions_df(raw_df, str(CLEAN_VAL_CSV), "predictive_entropy_nats")

    assert len(df) == 3078, f"Expected 3078 validation rows, got {len(df)}"
    assert df["image_id"].is_unique, "Duplicate image_ids found!"
    scores = df["uncertainty_score"].to_numpy(dtype=float)
    assert not np.isnan(scores).any(), "NaN values found!"

    target_specs = [
        ("cov_90", 0.90, "prespecified"),
        ("cov_80", 0.80, "prespecified"),
        ("cov_70", 0.70, "exploratory"),
    ]

    policies = {}
    for name, cov, status in target_specs:
        threshold = float(np.quantile(scores, cov, method="higher"))
        accepted = scores <= threshold
        policies[name] = {
            "target_clean_coverage": cov,
            "threshold": threshold,
            "observed_clean_coverage": float(accepted.mean()),
            "accepted_count": int(accepted.sum()),
            "rejected_count": int((~accepted).sum()),
            "status": status,
        }

    policy_artifact = {
        "policy_version": "v1",
        "source_file": str(CLEAN_VAL_CSV),
        "column_mapping": col_map,
        "tie_breaking_rule": "accept_if_score_leq_threshold",
        "n_clean_validation": int(len(df)),
        "git_sha": get_git_sha(),
        "test_set_accessed": False,
        "policies": policies,
    }

    policy_path = OUTPUT_DIR / "rejection_policy_v1.json"
    with open(policy_path, "w", encoding="utf-8") as f:
        json.dump(policy_artifact, f, indent=2)

    print(f"[OK] Frozen policy saved -> {policy_path}")
    write_run_manifest(OUTPUT_DIR, {"source_file": str(CLEAN_VAL_CSV), "column_mapping": col_map, "seed": 42}, [policy_path])


if __name__ == "__main__":
    main()
