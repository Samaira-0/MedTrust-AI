"""M3.4 + M3.5 - Paired patient-level bootstrap confidence intervals.

One set of 2,000 patient-cluster bootstrap replicates (seed 42) is drawn and
applied to all 16 conditions and every score, so every difference below is
paired (same resampled patients and images on both sides).

M3.4  paired_shift_ci.csv
    Deterministic DenseNet-121, each of the 15 shifted conditions vs clean:
    delta = metric(shifted) - metric(clean) for accuracy, failure-detection
    (FD) AUROC, AURC and excess AURC (Target A = deterministic errors, which
    for the deterministic system are its own errors).

M3.5  paired_uncertainty_ci.csv
    Within each condition, MC Dropout score minus deterministic
    confidence-uncertainty on the SAME labels (Target A): FD AUROC, FD AUPRC,
    AURC, excess AURC. The declared confirmatory family is
    (mc_predictive_entropy_nats, fd_auroc) over the 16 conditions with Holm
    adjustment; all other rows are exploratory.

    paired_system_ci.csv (exploratory, Target B)
    MC Dropout system (MC mean prediction + MC entropy, own errors) minus
    deterministic system (deterministic prediction + confidence uncertainty,
    own errors): accuracy, FD AUROC, AURC, excess AURC.

Sign conventions: for AUROC/AUPRC/accuracy, positive delta = higher value in
the first-named arm; for AURC/excess AURC lower is better, so a NEGATIVE
delta favours the first-named arm (MC in M3.5; the shifted condition in M3.4).

Usage:
    python scripts/run_paired_bootstrap.py [--config ...] [--iterations N]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.statistics import metrics as M  # noqa: E402
from src.statistics.patient_bootstrap import (  # noqa: E402
    PatientBootstrap, holm_adjust, summarize_bootstrap)
from src.statistics.inputs import (  # noqa: E402
    DEFAULT_CONFIG, input_path, load_config, output_dir, read_csv, write_csv)

DET = "confidence_uncertainty"
MC_SCORES = ["mc_predictive_entropy_nats", "mc_probability_variance",
             "mc_mutual_information_nats"]
CONFIRMATORY = ("mc_predictive_entropy_nats", "fd_auroc")
FD_METRICS = ["fd_auroc", "fd_auprc", "aurc", "excess_aurc"]
SHIFT_METRICS = ["accuracy", "fd_auroc", "aurc", "excess_aurc"]
SYSTEM_METRICS = ["accuracy", "fd_auroc", "aurc", "excess_aurc"]


def fd_metric(name: str, f: np.ndarray, u: np.ndarray) -> float:
    if name == "fd_auroc":
        return M.auroc(f, u)
    if name == "fd_auprc":
        return M.average_precision(f, u)
    if name == "aurc":
        return M.aurc(f, u)
    if name == "excess_aurc":
        return M.excess_aurc(f, u)
    raise KeyError(name)


class ConditionArrays:
    """Arrays of one condition, rows in the shared image order."""

    def __init__(self, g: pd.DataFrame):
        self.y = g["binary_target"].to_numpy()
        self.det_pred = g["predicted_class"].to_numpy()
        self.mc_pred = g["mc_predicted_class"].to_numpy()
        self.f_det = g["target_A_det_failure"].to_numpy()
        self.f_mc = g["target_B_mc_own_failure"].to_numpy()
        self.scores = {s: g[s].to_numpy(dtype=float) for s in [DET] + MC_SCORES}


def evaluate(c: ConditionArrays, idx: np.ndarray) -> dict:
    """All quantities needed for M3.4/M3.5 on rows ``idx`` of a condition."""
    y, fA, fB = c.y[idx], c.f_det[idx], c.f_mc[idx]
    out = {("det", "accuracy"): M.accuracy(y, c.det_pred[idx]),
           ("mc_system", "accuracy"): M.accuracy(y, c.mc_pred[idx])}
    for s in [DET] + MC_SCORES:
        u = c.scores[s][idx]
        for m in FD_METRICS:
            out[(f"A:{s}", m)] = fd_metric(m, fA, u)
    u = c.scores["mc_predictive_entropy_nats"][idx]
    for m in ("fd_auroc", "aurc", "excess_aurc"):
        out[("B:mc_system", m)] = fd_metric(m, fB, u)
    return out


def summarize_rows(rows: list[dict], point_a: dict, point_b: dict,
                   reps_a: list[dict], reps_b: list[dict], key_a, key_b,
                   confidence: float, base: dict) -> dict:
    est_a, est_b = point_a[key_a], point_b[key_b]
    delta_reps = np.array([ra[key_a] - rb[key_b]
                           for ra, rb in zip(reps_a, reps_b)])
    a_reps = np.array([ra[key_a] for ra in reps_a])
    s = summarize_bootstrap(est_a - est_b, delta_reps, confidence)
    sa = summarize_bootstrap(est_a, a_reps, confidence)
    row = {**base, "estimate_first": est_a, "estimate_second": est_b,
           "first_ci_low": sa.ci_low, "first_ci_high": sa.ci_high,
           "delta": s.estimate, "delta_ci_low": s.ci_low,
           "delta_ci_high": s.ci_high, "delta_se": s.se,
           "n_boot_requested": len(delta_reps), "n_boot_valid": s.n_valid,
           "n_boot_excluded_degenerate": s.n_excluded,
           "p_boot_two_sided": s.p_value,
           "ci_excludes_zero": bool(s.ci_low > 0 or s.ci_high < 0)
           if np.isfinite(s.ci_low) else False}
    rows.append(row)
    return row


def add_holm(df: pd.DataFrame, family_cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    df["p_holm_within_family"] = np.nan
    for _, idx in df.groupby(family_cols, sort=False).groups.items():
        df.loc[idx, "p_holm_within_family"] = holm_adjust(
            df.loc[idx, "p_boot_two_sided"].to_numpy())
    df["family_size"] = df.groupby(family_cols, sort=False)[
        "p_boot_two_sided"].transform("count")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--iterations", type=int, default=None,
                    help="override (testing only); default from config")
    ap.add_argument("--output-dir", default=None,
                    help="override output directory (testing only)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    bcfg = cfg["bootstrap"]
    n_iter = args.iterations or int(bcfg["n_iterations"])
    seed = int(bcfg["seed"])
    conf = float(bcfg["confidence_level"])
    alpha = float(cfg["inference"]["alpha"])
    out = Path(args.output_dir) if args.output_dir else output_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)

    aligned = pd.read_csv(output_dir(cfg) / "aligned_error_targets.csv",
                          dtype={"Image Index": str})
    registry = read_csv(input_path(cfg, "condition_registry"))
    conditions = registry["condition_id"].tolist()
    reg = registry.set_index("condition_id")

    blocks = {}
    ref_ids = ref_pid = None
    for cond in conditions:
        g = aligned[aligned["condition_id"] == cond].sort_values(
            "Image Index", kind="mergesort")
        if ref_ids is None:
            ref_ids = g["Image Index"].to_numpy()
            ref_pid = g["Patient ID"].to_numpy()
        elif not (np.array_equal(ref_ids, g["Image Index"].to_numpy())
                  and np.array_equal(ref_pid, g["Patient ID"].to_numpy())):
            raise RuntimeError(f"{cond}: image order differs from clean")
        blocks[cond] = ConditionArrays(g)

    boot = PatientBootstrap(ref_pid, n_iter, seed)
    draws_sha = hashlib.sha256(boot._draws.tobytes()).hexdigest()
    full = np.arange(len(ref_ids))
    point = {c: evaluate(blocks[c], full) for c in conditions}
    reps = {c: [] for c in conditions}
    sizes = []
    t0 = time.time()
    for b in range(n_iter):
        idx = boot.indices(b)
        sizes.append(idx.size)
        for c in conditions:
            reps[c].append(evaluate(blocks[c], idx))
        if (b + 1) % 250 == 0:
            print(f"  replicate {b + 1}/{n_iter} ({time.time() - t0:.0f}s)",
                  flush=True)

    # ---- M3.4 clean vs shift (deterministic system) ----
    rows = []
    for cond in conditions[1:]:
        for m in SHIFT_METRICS:
            key = ("det", "accuracy") if m == "accuracy" else (f"A:{DET}", m)
            summarize_rows(rows, point[cond], point["clean"], reps[cond],
                           reps["clean"], key, key, conf, {
                               "comparison": "shift_minus_clean",
                               "condition_id": cond,
                               "shift_family": reg.loc[cond, "shift_family"],
                               "severity": reg.loc[cond, "severity"],
                               "metric": m,
                               "system": "deterministic_densenet121",
                               "uncertainty_score": "" if m == "accuracy"
                               else DET,
                               "failure_target": "" if m == "accuracy"
                               else "A_fixed_deterministic",
                               "better_direction": "lower" if "aurc" in m
                               else "higher"})
    shift = add_holm(pd.DataFrame(rows), ["metric"])
    shift["analysis_status"] = "exploratory_estimation"
    shift["reject_h0_holm_alpha"] = shift["p_holm_within_family"] < alpha
    write_csv(out / "paired_shift_ci.csv", shift)

    # ---- M3.5 MC score minus deterministic score, same labels ----
    rows = []
    for cond in conditions:
        for s in MC_SCORES:
            for m in FD_METRICS:
                key_a, key_b = (f"A:{s}", m), (f"A:{DET}", m)
                status = "confirmatory_declared" if (s, m) == CONFIRMATORY \
                    else "exploratory"
                summarize_rows(rows, point[cond], point[cond], reps[cond],
                               reps[cond], key_a, key_b, conf, {
                                   "comparison": "mc_score_minus_deterministic",
                                   "condition_id": cond,
                                   "shift_family": reg.loc[cond,
                                                           "shift_family"],
                                   "severity": reg.loc[cond, "severity"],
                                   "metric": m, "first_score": s,
                                   "second_score": DET,
                                   "failure_target": "A_fixed_deterministic",
                                   "better_direction": "lower" if "aurc" in m
                                   else "higher",
                                   "analysis_status": status})
    unc = add_holm(pd.DataFrame(rows), ["first_score", "metric"])
    unc["reject_h0_holm_alpha"] = unc["p_holm_within_family"] < alpha
    write_csv(out / "paired_uncertainty_ci.csv", unc)

    # ---- exploratory system comparison, each system's own errors ----
    rows = []
    for cond in conditions:
        for m in SYSTEM_METRICS:
            key_a = ("mc_system", "accuracy") if m == "accuracy" \
                else ("B:mc_system", m)
            key_b = ("det", "accuracy") if m == "accuracy" else (f"A:{DET}", m)
            summarize_rows(rows, point[cond], point[cond], reps[cond],
                           reps[cond], key_a, key_b, conf, {
                               "comparison": "mc_system_minus_det_system",
                               "condition_id": cond,
                               "shift_family": reg.loc[cond, "shift_family"],
                               "severity": reg.loc[cond, "severity"],
                               "metric": m,
                               "first_system": "mc_mean_prediction + "
                               "mc_predictive_entropy_nats",
                               "second_system": "deterministic_prediction + "
                               "confidence_uncertainty",
                               "failure_target": "B_each_system_own",
                               "better_direction": "lower" if "aurc" in m
                               else "higher",
                               "analysis_status": "exploratory"})
    system = add_holm(pd.DataFrame(rows), ["metric"])
    system["reject_h0_holm_alpha"] = system["p_holm_within_family"] < alpha
    write_csv(out / "paired_system_ci.csv", system)

    bootstrap_info = {
        "unit": "patient", "n_iterations": n_iter, "seed": seed,
        "rng": "numpy.random.default_rng (PCG64)",
        "confidence_level": conf, "interval": "percentile",
        "n_patients": int(boot.n_patients), "n_images": int(len(ref_ids)),
        "replicate_images_min": int(min(sizes)),
        "replicate_images_max": int(max(sizes)),
        "replicate_images_mean": float(np.mean(sizes)),
        "patient_draws_sha256": draws_sha,
        "degenerate_replicates_total": {
            "paired_shift_ci": int(shift["n_boot_excluded_degenerate"].sum()),
            "paired_uncertainty_ci":
                int(unc["n_boot_excluded_degenerate"].sum()),
            "paired_system_ci":
                int(system["n_boot_excluded_degenerate"].sum())},
    }
    import json
    with open(out / "bootstrap_run_info.json", "w", encoding="utf-8",
              newline="\n") as fh:
        json.dump(bootstrap_info, fh, indent=2)
        fh.write("\n")
    conf_rows = unc[unc["analysis_status"] == "confirmatory_declared"]
    print(conf_rows[["condition_id", "estimate_first", "estimate_second",
                     "delta", "delta_ci_low", "delta_ci_high",
                     "p_boot_two_sided", "p_holm_within_family"]]
          .to_string(index=False))
    print(json.dumps(bootstrap_info, indent=2))
    print(f"runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
