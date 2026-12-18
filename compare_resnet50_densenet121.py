"""Matched-row ResNet-50 vs DenseNet-121 comparison on VALIDATION (M2.6).

Rows are joined on (Image Index, condition_id) - never by row order - and
Patient ID / binary_target must agree for every pair. Both models' metrics are
recomputed with the same code from their per-image predictions. Results are
DESCRIPTIVE: no statistical superiority is claimed here; patient-level
bootstrap CIs are produced separately (M3 workstream).
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.provenance import git_info, sha256_file, write_sha256sums
from src.evaluation.metrics import METRIC_COLUMNS, all_condition_metrics

DN_DIR = ROOT / "experiments/EXP-DN121-BASE-S42"
RN_DIR = ROOT / "experiments/EXP-RN50-BASE-S42"
KEYS = ["Image Index", "condition_id"]
FAMILIES = ["brightness", "contrast", "gaussian_noise", "gaussian_blur", "resolution_degradation"]
SEVERITIES = ["clean", "mild", "moderate", "severe"]
COLORS = {"DenseNet-121": "#257de0", "ResNet-50": "#f47230"}  # validated categorical slots 1-2
TEXT, MUTED = "#191919", "#666666"
COMPARED = ["auroc", "auprc", "accuracy", "sensitivity", "specificity", "f1", "bce_nll",
            "brier_score", "ece_15", "failure_rate", "failure_detection_auroc",
            "failure_detection_auprc", "aurc", "risk_at_90pct_coverage", "risk_at_80pct_coverage",
            "risk_at_70pct_coverage", "risk_at_50pct_coverage"]
LOWER_IS_BETTER = {"bce_nll", "brier_score", "ece_15", "failure_rate", "aurc",
                   "risk_at_90pct_coverage", "risk_at_80pct_coverage",
                   "risk_at_70pct_coverage", "risk_at_50pct_coverage"}


def load_predictions(directory):
    path = directory / "shift_validation_deterministic_v1/shift_all_predictions.csv"
    frame = pd.read_csv(path)
    assert frame["split"].eq("val").all(), f"Non-validation rows in {path}"
    assert not frame.duplicated(KEYS).any(), f"Duplicate keys in {path}"
    return frame, path


def match(dn, rn, allow_subset=False):
    dn_keys = set(map(tuple, dn[KEYS].to_numpy()))
    rn_keys = set(map(tuple, rn[KEYS].to_numpy()))
    audit = {"densenet_rows": len(dn), "resnet_rows": len(rn),
             "only_in_densenet": len(dn_keys - rn_keys), "only_in_resnet": len(rn_keys - dn_keys)}
    if not allow_subset:
        assert dn_keys == rn_keys, f"Unmatched rows: {audit}"
    assert not (rn_keys - dn_keys), f"ResNet rows absent from DenseNet: {audit}"
    merged = dn.merge(rn, on=KEYS, how="inner", suffixes=("_dn", "_rn"), validate="one_to_one")
    for column in ("Patient ID", "binary_target", "split", "shift_family", "severity"):
        mismatched = merged[f"{column}_dn"] != merged[f"{column}_rn"]
        assert not mismatched.any(), f"{column} disagrees on {int(mismatched.sum())} matched rows"
    audit["matched_rows"] = len(merged)
    audit["conditions"] = int(merged["condition_id"].nunique())
    return merged, audit


def side(merged, suffix):
    shared = {"Image Index": "Image Index", "condition_id": "condition_id"}
    columns = {c: c[: -len(suffix)] for c in merged.columns if c.endswith(suffix)}
    return merged[list(shared) + list(columns)].rename(columns=columns)


def agreement(merged, order):
    rows = []
    for cid in order:
        g = merged[merged["condition_id"].eq(cid)]
        f_dn, f_rn = g["failure_dn"].astype(bool), g["failure_rn"].astype(bool)
        union = (f_dn | f_rn).sum()
        rows.append({
            "condition_id": cid, "shift_family": g["shift_family_dn"].iloc[0],
            "severity": g["severity_dn"].iloc[0], "matched_images": len(g),
            "both_correct": int((~f_dn & ~f_rn).sum()), "densenet_only_wrong": int((f_dn & ~f_rn).sum()),
            "resnet_only_wrong": int((~f_dn & f_rn).sum()), "both_wrong": int((f_dn & f_rn).sum()),
            "prediction_agreement": float((g["predicted_class_dn"] == g["predicted_class_rn"]).mean()),
            "failure_jaccard": float((f_dn & f_rn).sum() / union) if union else np.nan,
            "probability_pearson_r": float(np.corrcoef(g["calibrated_probability_dn"],
                                                       g["calibrated_probability_rn"])[0, 1]),
            "uncertainty_spearman_rho": float(g["confidence_uncertainty_dn"].rank().corr(
                g["confidence_uncertainty_rn"].rank())),
            "resnet_fn": int(((g["predicted_class_rn"] == 0) & (g["binary_target_rn"] == 1)).sum()),
            "resnet_fp": int(((g["predicted_class_rn"] == 1) & (g["binary_target_rn"] == 0)).sum()),
            "densenet_fn": int(((g["predicted_class_dn"] == 0) & (g["binary_target_dn"] == 1)).sum()),
            "densenet_fp": int(((g["predicted_class_dn"] == 1) & (g["binary_target_dn"] == 0)).sum()),
        })
    return pd.DataFrame(rows)


def style(ax):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def severity_figure(metrics, metric, label, path, note):
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.2), sharey=True)
    for ax, family in zip(axes, FAMILIES):
        style(ax)
        for model, color in COLORS.items():
            m = metrics[metrics["model"].eq(model)].set_index("condition_id")
            ids = ["clean"] + [f"{family}__{s}" for s in SEVERITIES[1:]]
            ax.plot(range(4), m.loc[ids, metric], color=color, linewidth=2, marker="o",
                    markersize=5, markeredgecolor="white", markeredgewidth=1, label=model)
        ax.set_xticks(range(4), SEVERITIES, rotation=0)
        ax.set_title(family.replace("_", " "), fontsize=9, color=TEXT)
    axes[0].set_ylabel(label, color=TEXT, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle(f"{label} by shift severity (validation, matched rows)", fontsize=11, color=TEXT,
                 x=0.01, ha="left")
    fig.text(0.01, -0.02, note, fontsize=7.5, color=MUTED, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def agreement_figure(agree, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    parts = [("both_wrong", "Both wrong", "#257de0"), ("densenet_only_wrong", "DenseNet-121 only wrong", "#f47230"),
             ("resnet_only_wrong", "ResNet-50 only wrong", "#00b894")]
    y = np.arange(len(agree))[::-1]
    left = np.zeros(len(agree))
    for column, label, color in parts:
        values = agree[column].to_numpy() / agree["matched_images"].to_numpy()
        ax.barh(y, values, left=left, color=color, edgecolor="white", linewidth=2, height=0.7, label=label)
        left += values
    ax.set_yticks(y, agree["condition_id"].str.replace("__", " / "), fontsize=8)
    ax.set_xlabel("Share of matched validation images", fontsize=9, color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.08), ncol=3)
    ax.set_title("Where the two models fail (validation, matched rows)", fontsize=11, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fmt(x, digits=4):
    return "n/a" if pd.isna(x) else f"{x:.{digits}f}"


def write_report(path, audit, metrics, wide, agree, comp, provenance):
    dn = metrics[metrics["model"].eq("DenseNet-121")].set_index("condition_id")
    rn = metrics[metrics["model"].eq("ResNet-50")].set_index("condition_id")
    order = list(dn.index)
    lines = [
        "# ResNet-50 vs DenseNet-121: matched validation comparison",
        "",
        f"_Auto-generated by `scripts/compare_resnet50_densenet121.py` on {provenance['created_at_utc']}._",
        "",
        "> **Scope.** Validation-only development analysis. All numbers are descriptive point",
        f"> estimates on the same {audit['matched_rows'] // max(audit['conditions'], 1):,} validation images under the same "
        f"{audit['conditions']} frozen conditions.",
        "> **No claim of statistical superiority is made here.** Patient-level bootstrap",
        "> confidence intervals belong to the statistics workstream (M3). No test-set record was accessed.",
        "",
        "## 1. Row matching audit",
        "",
        f"- DenseNet-121 rows: {audit['densenet_rows']:,}; ResNet-50 rows: {audit['resnet_rows']:,}",
        f"- Matched on (Image Index, condition_id): **{audit['matched_rows']:,}** rows, "
        f"{audit['conditions']} conditions",
        f"- Unmatched: {audit['only_in_densenet']} DenseNet-only, {audit['only_in_resnet']} ResNet-only",
        "- Patient ID, binary_target, split, shift_family and severity agree on every matched pair.",
        f"- Recomputed DenseNet metrics vs its committed `shift_condition_metrics.csv`: max abs difference "
        f"{provenance['densenet_recompute_max_abs_diff']:.1e}"
        " (same metric code for both models).",
        "",
        "## 2. Training and computation",
        "",
        "| | DenseNet-121 | ResNet-50 |",
        "|---|---|---|",
    ]
    for key, label in (("trainable_parameters", "Trainable parameters"), ("best_epoch", "Best epoch (val AUROC)"),
                       ("best_val_auroc", "Best val AUROC"), ("completed_epochs", "Epochs run"),
                       ("mean_epoch_seconds", "Mean seconds / epoch"), ("device", "Device"),
                       ("temperature", "Clean-val temperature")):
        a, b = comp["DenseNet-121"].get(key), comp["ResNet-50"].get(key)
        f = (lambda v: f"{v:,}" if isinstance(v, int) else fmt(v) if isinstance(v, float) else str(v))
        lines.append(f"| {label} | {f(a) if a is not None else 'not recorded'} | {f(b) if b is not None else 'not recorded'} |")
    lines += ["", "Approximate inference cost at 224x224 (torchvision reference figures): "
              "DenseNet-121 about 2.8 GFLOPs, ResNet-50 about 4.1 GFLOPs. Epoch timings depend on the GPU "
              "and are only comparable when both runs used the same hardware.", "",
              "## 3. Clean validation", "", "| Metric | DenseNet-121 | ResNet-50 | ResNet - DenseNet |", "|---|---|---|---|"]
    for metric in COMPARED:
        lines.append(f"| {metric} | {fmt(dn.at['clean', metric])} | {fmt(rn.at['clean', metric])} | "
                     f"{fmt(rn.at['clean', metric] - dn.at['clean', metric])} |")
    lines += ["", "## 4. All 16 conditions (key metrics)", "",
              "| Condition | Acc DN | Acc RN | AUROC DN | AUROC RN | FD-AUROC DN | FD-AUROC RN | AURC DN | AURC RN | ECE DN | ECE RN |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cid in order:
        lines.append("| " + " | ".join([cid] + [fmt(m.at[cid, k]) for k in
                     ("accuracy", "auroc", "failure_detection_auroc", "aurc", "ece_15") for m in (dn, rn)]) + " |")
    lines += ["", "Full table: `comparison_vs_dn121_v1/matched_condition_metrics_long.csv` and `..._wide.csv`.", "",
              "## 5. Direction counts across the 16 conditions (descriptive only)", "",
              "Counts of conditions where ResNet-50's point estimate is better / worse / tied. "
              "These are not significance tests.", "", "| Metric | ResNet better | ResNet worse | Tied |", "|---|---|---|---|"]
    for metric in ("accuracy", "auroc", "auprc", "ece_15", "failure_detection_auroc", "aurc", "risk_at_80pct_coverage"):
        delta = (rn.loc[order, metric] - dn.loc[order, metric]).to_numpy()
        if metric in LOWER_IS_BETTER:
            delta = -delta
        lines.append(f"| {metric} | {int((delta > 1e-12).sum())} | {int((delta < -1e-12).sum())} | "
                     f"{int((np.abs(delta) <= 1e-12).sum())} |")
    lines += ["", "## 6. Degradation from clean to severe", "",
              "| Family | Acc drop DN | Acc drop RN | FD-AUROC change DN | FD-AUROC change RN |", "|---|---|---|---|---|"]
    for family in FAMILIES:
        sev = f"{family}__severe"
        lines.append(f"| {family} | {fmt(dn.at['clean','accuracy'] - dn.at[sev,'accuracy'])} | "
                     f"{fmt(rn.at['clean','accuracy'] - rn.at[sev,'accuracy'])} | "
                     f"{fmt(dn.at[sev,'failure_detection_auroc'] - dn.at['clean','failure_detection_auroc'])} | "
                     f"{fmt(rn.at[sev,'failure_detection_auroc'] - rn.at['clean','failure_detection_auroc'])} |")
    lines += ["", "## 7. Failure modes and error overlap", "",
              "| Condition | Both wrong | DN only wrong | RN only wrong | Failure Jaccard | Pred. agreement | RN FN / FP | DN FN / FP |",
              "|---|---|---|---|---|---|---|---|"]
    for row in agree.itertuples(index=False):
        lines.append(f"| {row.condition_id} | {row.both_wrong} | {row.densenet_only_wrong} | {row.resnet_only_wrong} | "
                     f"{fmt(row.failure_jaccard, 3)} | {fmt(row.prediction_agreement, 3)} | "
                     f"{row.resnet_fn} / {row.resnet_fp} | {row.densenet_fn} / {row.densenet_fp} |")
    lines += ["", "FN = Effusion present predicted No Finding; FP = No Finding predicted Effusion. "
              "A shift in the FN/FP balance under a family (for example more FP under blur) is a failure "
              "mode even when accuracy changes little.", "",
              "## 8. Figures", "",
              "- `figures/accuracy_by_severity.png`", "- `figures/auroc_by_severity.png`",
              "- `figures/failure_detection_auroc_by_severity.png`", "- `figures/aurc_by_severity.png`",
              "- `figures/error_overlap.png`", "",
              "## 9. Deviations and limitations", "",
              "- Same cohort, patient splits, labels, preprocessing, augmentation, loss, optimiser, scheduler, "
              "early stopping, seed, checkpoint criterion (val AUROC), temperature-scaling procedure, threshold "
              "and metric code. Only the backbone differs (see `docs/resnet50_methods.md`).",
              "- The DenseNet shift-generation script is not in the repository; shifts were re-implemented from "
              "`shift_protocol_v1.json`. Two details are not fully specified by the protocol (Gaussian-noise "
              "per-image seed derivation and uint8 rounding). Noise draws therefore differ from DenseNet's at the "
              "pixel level although sigma and family are identical. Flagged for research-lead review.",
              "- One seed per architecture: differences may be within seed-to-seed variation.",
              "- Temperature fitted on the same validation set that is evaluated; calibration metrics are optimistic.",
              "- Labels are report-derived (NIH ChestX-ray14), not radiologist-confirmed.",
              "- Validation was used for checkpoint selection, so absolute validation numbers are optimistic for both models.",
              "- Results are development findings, not independent test conclusions.", "",
              "## 10. Provenance", "", "```json", json.dumps(provenance, indent=2), "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def computation_summary(directory):
    meta_path = directory / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    temp_path = directory / "calibration_temperature_v1/temperature_scaling.json"
    seconds = meta.get("epoch_seconds")
    return {"trainable_parameters": meta.get("trainable_parameters"), "best_epoch": meta.get("best_epoch"),
            "best_val_auroc": meta.get("best_val_auroc"), "completed_epochs": meta.get("completed_epochs"),
            "mean_epoch_seconds": float(np.mean(seconds)) if seconds else None,
            "device": meta.get("gpu_name") or meta.get("device"),
            "temperature": json.loads(temp_path.read_text())["temperature"] if temp_path.is_file() else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--densenet-dir", type=Path, default=DN_DIR)
    parser.add_argument("--resnet-dir", type=Path, default=RN_DIR)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/resnet50_comparison.md")
    parser.add_argument("--allow-subset", action="store_true", help="Testing only")
    args = parser.parse_args(argv)
    out = args.resnet_dir / "comparison_vs_dn121_v1"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite: {out}")
    (out / "figures").mkdir(parents=True, exist_ok=True)

    dn, dn_path = load_predictions(args.densenet_dir)
    rn, rn_path = load_predictions(args.resnet_dir)
    merged, audit = match(dn, rn, args.allow_subset)
    registry = pd.read_csv(args.densenet_dir / "distribution_shift_protocol_v1/shift_condition_registry.csv")
    order = [c for c in registry["condition_id"] if c in set(merged["condition_id"])]

    frames = []
    for model, suffix in (("DenseNet-121", "_dn"), ("ResNet-50", "_rn")):
        m = all_condition_metrics(side(merged, suffix), order)
        m.insert(0, "model", model)
        frames.append(m)
    metrics = pd.concat(frames, ignore_index=True)
    reference = pd.read_csv(args.densenet_dir / "shift_validation_deterministic_v1/shift_condition_metrics.csv")
    ref = reference.set_index("condition_id").loc[order, COMPARED]
    mine = metrics[metrics["model"].eq("DenseNet-121")].set_index("condition_id").loc[order, COMPARED]
    recompute_diff = float(np.nanmax(np.abs(ref.to_numpy(float) - mine.to_numpy(float))))
    if not args.allow_subset:
        assert recompute_diff < 1e-9, f"DenseNet metric recomputation drifted: {recompute_diff}"

    wide = metrics[metrics["model"].eq("DenseNet-121")][["condition_id", "shift_family", "severity"]].reset_index(drop=True)
    for metric in COMPARED:
        a = metrics[metrics["model"].eq("DenseNet-121")][metric].to_numpy()
        b = metrics[metrics["model"].eq("ResNet-50")][metric].to_numpy()
        wide[f"{metric}_densenet121"], wide[f"{metric}_resnet50"], wide[f"{metric}_delta_rn_minus_dn"] = a, b, b - a
    agree = agreement(merged, order)

    metrics.to_csv(out / "matched_condition_metrics_long.csv", index=False)
    wide.to_csv(out / "matched_condition_metrics_wide.csv", index=False)
    agree.to_csv(out / "matched_error_overlap.csv", index=False)
    note = "Descriptive point estimates; one seed per model; no confidence intervals. Clean is repeated at severity 0 in every panel."
    if len(order) == 16:
        for metric, label in (("accuracy", "Accuracy"), ("auroc", "Classification AUROC"),
                              ("failure_detection_auroc", "Failure-detection AUROC"), ("aurc", "AURC (lower is better)")):
            severity_figure(metrics, metric, label, out / "figures" / f"{metric}_by_severity.png", note)
    agreement_figure(agree, out / "figures/error_overlap.png")

    provenance = {"created_at_utc": datetime.now(timezone.utc).isoformat(), **git_info(),
                  "densenet_predictions_sha256": sha256_file(dn_path),
                  "resnet_predictions_sha256": sha256_file(rn_path),
                  "densenet_recompute_max_abs_diff": recompute_diff,
                  "matching_audit": audit, "subset_for_testing_only": bool(args.allow_subset),
                  "test_samples_accessed": 0}
    (out / "comparison_metadata.json").write_text(json.dumps(provenance, indent=2) + "\n")
    comp = {"DenseNet-121": computation_summary(args.densenet_dir), "ResNet-50": computation_summary(args.resnet_dir)}
    if comp["DenseNet-121"]["trainable_parameters"] is None:
        from torchvision.models import densenet121
        from torch import nn
        model = densenet121(weights=None)
        model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.classifier.in_features, 1))
        comp["DenseNet-121"]["trainable_parameters"] = sum(p.numel() for p in model.parameters())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_report(args.report, audit, metrics, wide, agree, comp, provenance)
    write_sha256sums(out)
    print(f"Wrote {out} and {args.report}")


if __name__ == "__main__":
    main()
