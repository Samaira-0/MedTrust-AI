import json
from pathlib import Path
import pandas as pd
from manifest_utils import standardize_predictions_df

CLEAN_VAL_CSV = Path("experiments/EXP-DN121-BASE-S42/failure_detection_val_v1/val_failure_detection_scores.csv")
OUTPUT_DIR = Path("experiments/EXP-RELIABILITY-V1")


def main():
    policy_path = OUTPUT_DIR / "rejection_policy_v1.json"
    with open(policy_path, "r", encoding="utf-8") as f:
        policy_data = json.load(f)

    thresh_80 = policy_data["policies"]["cov_80"]["threshold"]
    raw_df = pd.read_csv(CLEAN_VAL_CSV)
    df, _ = standardize_predictions_df(raw_df, str(CLEAN_VAL_CSV), "predictive_entropy_nats")
    df["is_error"] = (df["y_true"] != df["y_pred"]).astype(int)
    df["accepted_cov80"] = df["uncertainty_score"] <= thresh_80

    cat1 = df[(df["is_error"] == 1) & (~df["accepted_cov80"])].sort_values("uncertainty_score", ascending=False).head(3).copy()
    cat1["case_type"] = "Correctly_Rejected_Error"

    cat2 = df[(df["is_error"] == 1) & (df["accepted_cov80"])].sort_values("uncertainty_score", ascending=True).head(3).copy()
    cat2["case_type"] = "High_Confidence_Silent_Failure"

    cat3 = df[(df["is_error"] == 0) & (~df["accepted_cov80"])].sort_values("uncertainty_score", ascending=False).head(3).copy()
    cat3["case_type"] = "Unnecessary_Rejection_Correct_Pred"

    selected = pd.concat([cat1, cat2, cat3], ignore_index=True)
    safe_cols = ["case_type", "image_id", "y_true", "y_pred", "uncertainty_score", "accepted_cov80"]
    out_csv = OUTPUT_DIR / "qualitative_error_cases.csv"
    selected[safe_cols].to_csv(out_csv, index=False)
    print(f"[OK] Saved anonymized qualitative cases -> {out_csv}")


if __name__ == "__main__":
    main()
