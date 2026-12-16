import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from manifest_utils import standardize_predictions_df, write_run_manifest

SHIFTED_CSV = Path("experiments/EXP-DN121-BASE-S42/shift_validation_deterministic_v1/shift_all_predictions.csv")
OUTPUT_DIR = Path("experiments/EXP-RELIABILITY-V1")


def compute_risk_coverage_curve(errors: np.ndarray, uncertainties: np.ndarray):
    order = np.argsort(uncertainties, kind="mergesort")
    sorted_errors = errors[order]
    n = len(sorted_errors)
    coverages = np.arange(1, n + 1) / n
    cum_risks = np.cumsum(sorted_errors) / np.arange(1, n + 1)
    aurc = float(np.trapezoid(cum_risks, coverages)) if hasattr(np, "trapezoid") else float(np.trapz(cum_risks, coverages))
    return coverages, cum_risks, aurc


def main():
    fig_dir = OUTPUT_DIR / "risk_coverage_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    policy_path = OUTPUT_DIR / "rejection_policy_v1.json"
    with open(policy_path, "r", encoding="utf-8") as f:
        policy_data = json.load(f)
    policies = policy_data["policies"]

    raw_df = pd.read_csv(SHIFTED_CSV)
    df, _ = standardize_predictions_df(raw_df, str(SHIFTED_CSV), "predictive_entropy_nats")
    df["is_error"] = (df["y_true"] != df["y_pred"]).astype(int)

    rows = []
    generated_files = []
    severe_curves = {}

    for cond, grp in df.groupby("condition", sort=True):
        assert grp["image_id"].is_unique, f"Duplicate image_ids in condition: {cond}"
        scores = grp["uncertainty_score"].to_numpy(dtype=float)
        errors = grp["is_error"].to_numpy(dtype=int)
        n_total = len(grp)
        baseline_err = float(errors.mean())
        shift_fam = str(grp["shift_family"].iloc[0]) if "shift_family" in grp.columns else ""
        sev = str(grp["severity"].iloc[0]) if "severity" in grp.columns else ""

        cov_curve, risk_curve, aurc = compute_risk_coverage_curve(errors, scores)

        plt.figure(figsize=(7, 5))
        plt.plot(cov_curve * 100, risk_curve * 100, label=f"Retrospective RC (AURC={aurc:.4f})", color="#1f4e78", linewidth=2)
        plt.axhline(baseline_err * 100, linestyle="--", color="gray", label=f"No-rejection baseline ({baseline_err*100:.2f}%)")

        cond_points = []
        for pol_name, pol_info in policies.items():
            thresh = pol_info["threshold"]
            accepted = scores <= thresh
            n_acc = int(accepted.sum())
            n_rej = int((~accepted).sum())
            obs_cov = n_acc / n_total
            acc_err = float(errors[accepted].mean()) if n_acc > 0 else np.nan

            rows.append({
                "condition": cond,
                "shift_family": shift_fam,
                "severity": sev,
                "policy": pol_name,
                "policy_status": pol_info["status"],
                "frozen_threshold": thresh,
                "target_clean_coverage": pol_info["target_clean_coverage"],
                "n_total": n_total,
                "n_accepted": n_acc,
                "n_rejected": n_rej,
                "observed_coverage": obs_cov,
                "coverage_drift": obs_cov - pol_info["target_clean_coverage"],
                "baseline_error_rate": baseline_err,
                "accepted_error_rate": acc_err,
                "error_reduction_abs": (baseline_err - acc_err) if not np.isnan(acc_err) else np.nan,
                "retrospective_aurc": aurc,
            })

            if n_acc > 0 and pol_info["status"] == "prespecified":
                plt.scatter(
                    obs_cov * 100, acc_err * 100, s=75, zorder=5,
                    label=f"Frozen {pol_name} (cov={obs_cov*100:.1f}%, err={acc_err*100:.2f}%)",
                )
                cond_points.append((pol_name, obs_cov * 100, acc_err * 100))

        if "clean" in cond.lower() or "severe" in cond.lower():
            severe_curves[cond] = (cov_curve * 100, risk_curve * 100, cond_points)

        plt.title(f"Risk–Coverage vs. Frozen Policy: {cond}")
        plt.xlabel("Coverage (%)")
        plt.ylabel("Accepted Error Rate (%)")
        plt.legend(fontsize=8)
        plt.grid(alpha=0.3)
        safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(cond))
        fig_path = fig_dir / f"rc_{safe_name}.png"
        plt.tight_layout()
        plt.savefig(fig_path, dpi=200)
        plt.close()
        generated_files.append(fig_path)

    if severe_curves:
        plt.figure(figsize=(8.5, 5.5))
        for cond, (cx, cy, pts) in severe_curves.items():
            line, = plt.plot(cx, cy, linewidth=1.8, label=cond)
            for pol_name, px, py in pts:
                marker = "o" if pol_name == "cov_80" else "^"
                plt.scatter(px, py, color=line.get_color(), marker=marker, s=65, zorder=5)
        plt.title("Frozen Policy Operating Points (o=80%, ^=90%) on Risk–Coverage Curves")
        plt.xlabel("Coverage (%)")
        plt.ylabel("Accepted Error Rate (%)")
        plt.legend(fontsize=8)
        plt.grid(alpha=0.3)
        summary_fig = fig_dir / "summary_clean_vs_severe_rc.png"
        plt.tight_layout()
        plt.savefig(summary_fig, dpi=220)
        plt.close()
        generated_files.append(summary_fig)

    res_df = pd.DataFrame(rows)
    res_csv = OUTPUT_DIR / "fixed_policy_shift_results.csv"
    res_df.to_csv(res_csv, index=False)
    generated_files.append(res_csv)

    print(f"[OK] Saved shift results -> {res_csv}")
    write_run_manifest(OUTPUT_DIR, {"shifted_file": str(SHIFTED_CSV)}, generated_files)


if __name__ == "__main__":
    main()
