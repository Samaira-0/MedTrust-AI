"""M3.2 - Error-target audit and corrected uncertainty-score table.

Two failure targets are defined (see docs/statistics/error_target_definitions.md):

Target A  fixed deterministic error  (``target_A_det_failure``)
    1 when the deterministic, temperature-scaled DenseNet prediction
    (p >= 0.5) disagrees with the label. Every uncertainty score - whether
    deterministic or MC Dropout - is scored against this SAME label vector.
    Use: "which uncertainty score ranks the same mistakes better?"

Target B  each system's own errors  (``target_B_own_failure``)
    The deterministic score is scored against deterministic errors, the MC
    scores against errors of the MC mean prediction (mc_mean_probability
    >= 0.5). Use: "which complete system (prediction + uncertainty) is
    better?" The label vectors differ, so this is a system comparison, not a
    pure score comparison.

The stored ``shift_mc_dropout_metrics.csv`` is recomputed under both targets
to show which target each stored column used.

Outputs (experiments/EXP-DN121-BASE-S42/patient_statistics_v1/):
    aligned_error_targets.csv      per (image, condition): IDs, label, both
                                   targets, all uncertainty scores
    corrected_score_table.csv      per condition x score x target metrics
    stored_mc_metric_target_check.csv  which target reproduces each stored value
    target_disagreement_by_condition.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.statistics import metrics as M  # noqa: E402
from src.statistics.alignment import KEY_CONDITION  # noqa: E402
from src.statistics.inputs import (  # noqa: E402
    DEFAULT_CONFIG, input_path, load_config, load_joined, output_dir,
    read_csv, write_csv)

SCORES = {
    # score column           : (system, role)
    "confidence_uncertainty": ("deterministic", "primary"),
    "mc_predictive_entropy_nats": ("mc_dropout", "primary"),
    "mc_probability_variance": ("mc_dropout", "exploratory"),
    "mc_mutual_information_nats": ("mc_dropout", "exploratory"),
}

ALIGNED_COLUMNS = [
    "Image Index", "Patient ID", "split", "binary_target", "condition_id",
    "shift_family", "severity", "calibrated_probability", "predicted_class",
    "mc_mean_probability", "mc_predicted_class", "target_A_det_failure",
    "target_B_mc_own_failure", "confidence_uncertainty",
    "predictive_entropy_nats", "mc_predictive_entropy_nats",
    "mc_probability_variance", "mc_mutual_information_nats",
]


def build_aligned(joined: pd.DataFrame) -> pd.DataFrame:
    a = joined.copy()
    a["mc_predicted_class"] = (a["mc_mean_probability"] >= 0.5).astype(int)
    a["target_A_det_failure"] = a["failure"].astype(int)
    a["target_B_mc_own_failure"] = a["mc_failure"].astype(int)
    return a[ALIGNED_COLUMNS]


def target_vector(g: pd.DataFrame, score: str, target: str) -> np.ndarray:
    if target == "A_fixed_deterministic":
        return g["target_A_det_failure"].to_numpy()
    system = SCORES[score][0]
    col = "target_A_det_failure" if system == "deterministic" \
        else "target_B_mc_own_failure"
    return g[col].to_numpy()


def score_metrics(f: np.ndarray, u: np.ndarray) -> dict:
    prevalence = float(f.mean())
    ap = M.average_precision(f, u)
    return {
        "n_images": int(f.size),
        "n_failures": int(f.sum()),
        "failure_rate": prevalence,
        "fd_auroc": M.auroc(f, u),
        "fd_auprc": ap,
        "auprc_random_baseline": prevalence,
        "auprc_lift_over_random": ap / prevalence if prevalence else np.nan,
        "auprc_normalized": (ap - prevalence) / (1 - prevalence)
        if prevalence < 1 else np.nan,
        "aurc": M.aurc(f, u),
        "oracle_aurc": M.oracle_aurc(f),
        "excess_aurc": M.excess_aurc(f, u),
        "risk_at_90pct_coverage": M.risk_at_coverage(f, u, 0.9),
        "risk_at_80pct_coverage": M.risk_at_coverage(f, u, 0.8),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = output_dir(cfg)

    aligned = build_aligned(load_joined(cfg))
    # full precision for the shared input contract file
    aligned.to_csv(out / "aligned_error_targets.csv", index=False,
                   lineterminator="\n")

    rows, disagreement = [], []
    for cond, g in aligned.groupby(KEY_CONDITION, sort=False):
        a = g["target_A_det_failure"].to_numpy()
        b = g["target_B_mc_own_failure"].to_numpy()
        disagreement.append({
            "condition_id": cond,
            "n_images": len(g),
            "det_failures": int(a.sum()),
            "mc_failures": int(b.sum()),
            "det_wrong_mc_right": int(((a == 1) & (b == 0)).sum()),
            "det_right_mc_wrong": int(((a == 0) & (b == 1)).sum()),
            "label_disagreements": int((a != b).sum()),
            "label_disagreement_rate": float((a != b).mean()),
        })
        for score, (system, role) in SCORES.items():
            u = g[score].to_numpy()
            for target in ("A_fixed_deterministic", "B_each_system_own"):
                if target == "B_each_system_own" and role == "exploratory" \
                        and False:
                    continue
                f = target_vector(g, score, target)
                rows.append({"condition_id": cond, "score": score,
                             "system": system, "score_role": role,
                             "target": target,
                             "target_column": "target_A_det_failure"
                             if (target.startswith("A")
                                 or system == "deterministic")
                             else "target_B_mc_own_failure",
                             **score_metrics(f, u)})
    table = pd.DataFrame(rows)
    write_csv(out / "corrected_score_table.csv", table)
    write_csv(out / "target_disagreement_by_condition.csv",
              pd.DataFrame(disagreement))

    # which target did the stored MC metrics use?
    stored = read_csv(input_path(cfg, "mc_metrics")).set_index(KEY_CONDITION)
    mapping = {
        "deterministic_failure_detection_auroc":
            ("confidence_uncertainty", "fd_auroc"),
        "deterministic_failure_detection_auprc":
            ("confidence_uncertainty", "fd_auprc"),
        "mc_predictive_entropy_auroc": ("mc_predictive_entropy_nats",
                                        "fd_auroc"),
        "mc_predictive_entropy_auprc": ("mc_predictive_entropy_nats",
                                        "fd_auprc"),
        "mc_variance_auroc": ("mc_probability_variance", "fd_auroc"),
        "mc_variance_auprc": ("mc_probability_variance", "fd_auprc"),
        "mc_mutual_information_auroc": ("mc_mutual_information_nats",
                                        "fd_auroc"),
        "mc_mutual_information_auprc": ("mc_mutual_information_nats",
                                        "fd_auprc"),
    }
    t = table.set_index(["condition_id", "score", "target"])
    check = []
    for cond in stored.index:
        for col, (score, metric) in mapping.items():
            va = t.loc[(cond, score, "A_fixed_deterministic"), metric]
            # Target B for an MC score uses MC's own errors
            mc_own = aligned.loc[aligned.condition_id == cond]
            vb = score_metrics(mc_own["target_B_mc_own_failure"].to_numpy(),
                               mc_own[score].to_numpy())[metric]
            s = float(stored.loc[cond, col])
            check.append({
                "condition_id": cond, "stored_column": col, "stored": s,
                "recomputed_with_det_failure": va,
                "recomputed_with_mc_failure": vb,
                "matches": "det_failure" if abs(s - va) < 1e-9 else
                ("mc_failure" if abs(s - vb) < 1e-9 else "neither")})
    chk = pd.DataFrame(check)
    write_csv(out / "stored_mc_metric_target_check.csv", chk)
    summary = chk.groupby("stored_column")["matches"].agg(
        lambda s: ",".join(sorted(set(s))))
    print(summary.to_string())


if __name__ == "__main__":
    main()
