import json
from pathlib import Path
import numpy as np
import pandas as pd
from manifest_utils import standardize_predictions_df, write_run_manifest

CLEAN_VAL_CSV = Path("experiments/EXP-DN121-BASE-S42/failure_detection_val_v1/val_failure_detection_scores.csv")
MANIFEST_CSV = Path("manifests/nih_effusion_vs_nofinding_v1.csv")
OUTPUT_DIR = Path("experiments/EXP-RELIABILITY-V1")
SPARSE_THRESHOLD_N = 30


def classify_co_label(label_str: str) -> str:
    s = str(label_str)
    if "Effusion" not in s:
        return "No Finding"
    parts = [p.strip() for p in s.split("|") if p.strip()]
    if parts == ["Effusion"]:
        return "Isolated Effusion"
    return "Effusion + Comorbidities"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    policy_path = OUTPUT_DIR / "rejection_policy_v1.json"
    with open(policy_path, "r", encoding="utf-8") as f:
        policy_data = json.load(f)

    raw_preds = pd.read_csv(CLEAN_VAL_CSV)
    preds, _ = standardize_predictions_df(raw_preds, str(CLEAN_VAL_CSV), "predictive_entropy_nats")
    meta = pd.read_csv(MANIFEST_CSV)
    meta["image_id"] = meta["Image Index"].astype(str)

    df = preds.merge(meta, on="image_id", how="inner", suffixes=("", "_meta"))
    assert len(df) == len(preds), f"Row count changed after merge ({len(df)} vs {len(preds)})!"

    df["patient_id_clean"] = df["Patient ID"].astype(str)
    df["view_group"] = df["View Position"].fillna("Unknown").astype(str)
    df["sex_group"] = df["Patient Sex"].fillna("Unknown").astype(str)
    ages = pd.to_numeric(df["Patient Age"], errors="coerce")
    df["age_band"] = pd.cut(ages, bins=[0, 30, 50, 70, 130], labels=["<30", "30-49", "50-69", "70+"], right=False).astype(str)
    df["co_label_group"] = df["Finding Labels"].apply(classify_co_label)
    df["is_error"] = (df["y_true"] != df["y_pred"]).astype(int)

    subgroup_axes = [
        ("View Position (AP/PA)", "view_group"),
        ("Sex", "sex_group"),
        ("Age Band", "age_band"),
        ("Effusion Co-Label Group", "co_label_group"),
    ]

    rows = []
    for pol_name in ["cov_90", "cov_80"]:
        thresh = policy_data["policies"][pol_name]["threshold"]
        df["accepted"] = df["uncertainty_score"] <= thresh

        for axis_label, col in subgroup_axes:
            for val, grp in df.groupby(col, dropna=False):
                n_img = len(grp)
                n_pat = int(grp["patient_id_clean"].nunique())
                n_acc = int(grp["accepted"].sum())
                acc_err = float(grp.loc[grp["accepted"], "is_error"].mean()) if n_acc > 0 else np.nan

                rows.append({
                    "policy": pol_name,
                    "subgroup_axis": axis_label,
                    "subgroup_value": str(val),
                    "n_images": n_img,
                    "n_unique_patients": n_pat,
                    "sparse_stratum_flag": bool(n_img < SPARSE_THRESHOLD_N),
                    "baseline_accuracy": float(1.0 - grp["is_error"].mean()),
                    "baseline_error_rate": float(grp["is_error"].mean()),
                    "n_accepted": n_acc,
                    "observed_coverage": n_acc / n_img if n_img > 0 else np.nan,
                    "accepted_error_rate": acc_err,
                })

    out_csv = OUTPUT_DIR / "subgroup_metrics.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[OK] Saved subgroup metrics -> {out_csv}")
    write_run_manifest(OUTPUT_DIR, {"manifest": str(MANIFEST_CSV)}, [out_csv])


if __name__ == "__main__":
    main()
