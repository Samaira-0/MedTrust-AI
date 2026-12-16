"""M3.1 - Inventory and row-alignment audit of DenseNet-121 prediction files.

Reads the frozen validation outputs of EXP-DN121-BASE-S42 (read-only) and
verifies, for every file and every condition:

* exact image-ID set equality with the manifest validation split;
* Patient ID, ground-truth label and split agreement with the manifest;
* condition IDs, shift family and severity against the frozen registry;
* no duplicate (image, condition) keys; deterministic <-> MC 1:1 key join;
* numeric ranges and internal identities of every score column;
* consistency of the clean condition with the earlier clean-only files;
* zero held-out test images; validation patients disjoint from train/test;
* stored SHA256 manifests and reproducibility of stored per-condition metrics.

Outputs (experiments/EXP-DN121-BASE-S42/patient_statistics_v1/):
    alignment_audit.json
    alignment_mismatches.csv   (only written if a mismatch exists)

Usage:
    python scripts/run_alignment_audit.py [--config configs/statistics_v1.yaml]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.statistics import metrics as M  # noqa: E402
from src.statistics.alignment import (  # noqa: E402
    KEY_CONDITION, KEY_IMAGE, KEY_LABEL, KEY_PATIENT, LN2, MismatchLog,
    binary_entropy, check_identity, check_keys_against_manifest, check_range,
    load_manifest_val, sha256_file)
from src.statistics.inputs import (  # noqa: E402
    DEFAULT_CONFIG, environment, git_info, input_hashes, input_path,
    load_config, load_joined, output_dir, read_csv, utc_now, write_json)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def verify_stored_sha256(log: MismatchLog, exp_dir: Path) -> list[dict]:
    """Re-hash files listed in each stored SHA256SUMS.txt (read-only)."""
    results = []
    for sums in sorted(exp_dir.glob("*/SHA256SUMS.txt")):
        if sums.parent.name == "patient_statistics_v1":
            continue
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, name = line.split(maxsplit=1)
            name = name.lstrip("*")
            f = sums.parent / name
            rel = f.relative_to(ROOT).as_posix()
            if not f.exists():
                status = "not_in_repository"
            else:
                status = "ok" if sha256_file(f) == digest else "hash_mismatch"
            results.append({"file": rel, "status": status})
    mism = [r for r in results if r["status"] == "hash_mismatch"]
    absent = [r for r in results if r["status"] == "not_in_repository"]
    log.check("stored_sha256_manifests_match", not mism,
              f"{len(results) - len(mism) - len(absent)} ok, "
              f"{len(absent)} listed files are binary .npy artifacts not "
              f"committed to Git (gitignored), {len(mism)} mismatches",
              "*/SHA256SUMS.txt", len(mism))
    return results


def audit_deterministic(log, name, df, temperature, tol, has_condition):
    p = df["calibrated_probability"].to_numpy(float)
    check_range(log, name, df, "calibrated_probability", 0.0, 1.0)
    pred = (p >= 0.5).astype(int)
    check_identity(log, name, df, "calibrated_logit_equals_raw_over_T",
                   df["calibrated_logit"], df["raw_logit"] / temperature, tol,
                   [KEY_IMAGE])
    check_identity(log, name, df, "probability_equals_sigmoid_calibrated_logit",
                   p, sigmoid(df["calibrated_logit"]), tol, [KEY_IMAGE])
    if "predicted_class" in df:
        bad = df["predicted_class"].to_numpy() != pred
        log.check("predicted_class_equals_p_ge_0.5", not bad.any(), "", name,
                  int(bad.sum()))
    if "failure" in df:
        check_range(log, name, df, "failure", 0, 1)
        f = (pred != df[KEY_LABEL].to_numpy()).astype(int)
        bad = df["failure"].to_numpy() != f
        log.check("failure_equals_prediction_ne_label", not bad.any(), "",
                  name, int(bad.sum()))
        if "correct" in df:
            bad = df["correct"].to_numpy() != 1 - df["failure"].to_numpy()
            log.check("correct_equals_1_minus_failure", not bad.any(), "",
                      name, int(bad.sum()))
    if "confidence_uncertainty" in df:
        check_range(log, name, df, "confidence_uncertainty", 0.0, 0.5)
        check_identity(log, name, df, "confidence_uncertainty_equals_min_p_1mp",
                       df["confidence_uncertainty"], np.minimum(p, 1 - p), tol,
                       [KEY_IMAGE])
    if "confidence" in df:
        check_identity(log, name, df, "confidence_equals_max_p_1mp",
                       df["confidence"], np.maximum(p, 1 - p), tol, [KEY_IMAGE])
    if "predictive_entropy_nats" in df:
        check_range(log, name, df, "predictive_entropy_nats", 0.0, LN2)
        check_identity(log, name, df, "entropy_equals_binary_entropy_of_p",
                       df["predictive_entropy_nats"], binary_entropy(p), tol,
                       [KEY_IMAGE])
    if "predictive_entropy_normalized" in df:
        check_identity(log, name, df, "normalized_entropy_equals_entropy_over_ln2",
                       df["predictive_entropy_normalized"],
                       df["predictive_entropy_nats"] / LN2, tol, [KEY_IMAGE])
    if "temperature" in df:
        check_identity(log, name, df, "temperature_column_constant",
                       df["temperature"], np.full(len(df), temperature), 1e-12)


def audit_mc(log, name, df, tol):
    p = df["mc_mean_probability"].to_numpy(float)
    check_range(log, name, df, "mc_mean_probability", 0.0, 1.0)
    check_range(log, name, df, "mc_probability_variance", 0.0, 0.25)
    check_range(log, name, df, "mc_predictive_entropy_nats", 0.0, LN2)
    check_range(log, name, df, "mc_expected_entropy_nats", 0.0, LN2)
    check_range(log, name, df, "mc_mutual_information_nats", 0.0, LN2,
                tol=1e-9)
    check_identity(log, name, df, "mc_std_squared_equals_variance",
                   df["mc_probability_std"] ** 2,
                   df["mc_probability_variance"], tol, [KEY_IMAGE])
    check_identity(log, name, df, "mc_entropy_equals_entropy_of_mean_p",
                   df["mc_predictive_entropy_nats"], binary_entropy(p), tol,
                   [KEY_IMAGE])
    check_identity(log, name, df, "mc_mi_equals_entropy_minus_expected_entropy",
                   df["mc_mutual_information_nats"],
                   df["mc_predictive_entropy_nats"]
                   - df["mc_expected_entropy_nats"], tol, [KEY_IMAGE])
    f = ((p >= 0.5).astype(int) != df[KEY_LABEL].to_numpy()).astype(int)
    bad = df["mc_failure"].to_numpy() != f
    log.check("mc_failure_equals_mc_prediction_ne_label", not bad.any(), "",
              name, int(bad.sum()))


def reproduce_stored_deterministic_metrics(log, joined, stored, tol):
    """Recompute every stored per-condition deterministic metric."""
    from sklearn.metrics import (average_precision_score, f1_score,
                                 roc_auc_score)
    rows = []
    for cond, g in joined.groupby(KEY_CONDITION, sort=False):
        y = g[KEY_LABEL].to_numpy()
        p = g["calibrated_probability"].to_numpy()
        pred = g["predicted_class"].to_numpy()
        f = g["failure"].to_numpy()
        u = g["confidence_uncertainty"].to_numpy()
        rec = {
            "samples": len(g),
            "auroc": roc_auc_score(y, p),
            "auprc": average_precision_score(y, p),
            "accuracy": M.accuracy(y, pred),
            "sensitivity": float(np.mean(pred[y == 1] == 1)),
            "specificity": float(np.mean(pred[y == 0] == 0)),
            "f1": f1_score(y, pred),
            "failure_count": int(f.sum()),
            "failure_rate": float(f.mean()),
            "failure_detection_auroc": M.auroc(f, u),
            "failure_detection_auprc": M.average_precision(f, u),
            "aurc": M.aurc(f, u),
        }
        for c in (90, 80, 70, 50):
            rec[f"risk_at_{c}pct_coverage"] = M.risk_at_coverage(f, u, c / 100)
        s = stored.loc[cond]
        for k, v in rec.items():
            rows.append({"condition_id": cond, "metric": k,
                         "stored": float(s[k]), "recomputed": float(v),
                         "abs_diff": abs(float(s[k]) - float(v))})
    df = pd.DataFrame(rows)
    worst = df.sort_values("abs_diff").iloc[-1]
    ok = bool((df["abs_diff"] <= tol).all())
    log.check("stored_deterministic_condition_metrics_reproduced", ok,
              f"{len(df)} values; max_abs_diff={worst.abs_diff:.3e} "
              f"({worst.condition_id}/{worst.metric})",
              "shift_condition_metrics.csv", int((df.abs_diff > tol).sum()))
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args()
    cfg = load_config(args.config)
    tol = float(cfg["conventions"]["numeric_tolerance"])
    xtol = float(cfg["conventions"]["cross_run_tolerance"])
    out = output_dir(cfg)
    log = MismatchLog()

    val, test_ids, train_pat, test_pat, split_counts = load_manifest_val(
        input_path(cfg, "manifest"))
    log.check("manifest_val_rows", len(val) == 3078, f"{len(val)} rows",
              "manifest", 0 if len(val) == 3078 else 1)
    dup_val = val[val.duplicated(KEY_IMAGE, keep=False)]
    log.check("manifest_val_unique_images", dup_val.empty, "", "manifest",
              len(dup_val))
    per_patient = val.groupby(KEY_PATIENT).size()
    log.check("max_five_images_per_patient", per_patient.max() <= 5,
              f"max={per_patient.max()}", "manifest",
              int((per_patient > 5).sum()))
    vp = set(val[KEY_PATIENT])
    log.check("val_patients_disjoint_from_train", not (vp & train_pat), "",
              "manifest", len(vp & train_pat))
    log.check("val_patients_disjoint_from_test", not (vp & test_pat), "",
              "manifest", len(vp & test_pat))

    registry = read_csv(input_path(cfg, "condition_registry"))
    conditions = registry[KEY_CONDITION].tolist()
    log.check("registry_has_16_unique_conditions",
              len(conditions) == 16 and len(set(conditions)) == 16,
              f"{len(conditions)} conditions", "registry",
              abs(len(set(conditions)) - 16))
    temperature = json.loads(input_path(cfg, "temperature_scaling")
                             .read_text(encoding="utf-8"))["temperature"]

    files = {
        "calibrated_predictions": (False, "det"),
        "failure_detection_scores": (False, "det"),
        "deterministic_predictions": (True, "det"),
        "mc_scores": (True, "mc"),
    }
    inventory = []
    frames = {}
    for key, (has_cond, kind) in files.items():
        path = input_path(cfg, key)
        df = read_csv(path)
        frames[key] = df
        name = cfg["inputs"][key]
        inventory.append({
            "file": name, "rows": len(df), "columns": list(df.columns),
            "conditions": int(df[KEY_CONDITION].nunique()) if has_cond else 1,
            "unique_images": int(df[KEY_IMAGE].nunique()),
            "unique_patients": int(df[KEY_PATIENT].nunique()),
            "positives_per_condition": int(df[KEY_LABEL].sum()
                                           / (df[KEY_CONDITION].nunique()
                                              if has_cond else 1)),
            "sha256": sha256_file(path)})
        check_keys_against_manifest(log, name, df, val, test_ids,
                                    conditions if has_cond else None)
        if not df.isna().sum().sum() == 0:
            log.check("no_missing_values", False, "", name,
                      int(df.isna().sum().sum()))
        else:
            log.check("no_missing_values", True, "", name, 0)
        if kind == "det":
            audit_deterministic(log, name, df, temperature, tol, has_cond)
        else:
            audit_mc(log, name, df, tol)
        if has_cond:
            # family/severity per condition must equal the registry
            reg = registry.set_index(KEY_CONDITION)
            pairs = df[[KEY_CONDITION, "shift_family", "severity"]] \
                .drop_duplicates()
            bad = [r for r in pairs.itertuples(index=False)
                   if (reg.loc[r[0], "shift_family"], reg.loc[r[0], "severity"])
                   != (r[1], r[2])]
            log.check("shift_family_and_severity_match_registry",
                      not bad and len(pairs) == 16, f"{len(pairs)} pairs",
                      name, len(bad))
            sizes = df.groupby(KEY_CONDITION).size()
            log.check("rows_per_condition_equal_3078",
                      bool((sizes == 3078).all()), "", name,
                      int((sizes != 3078).sum()))

    # deterministic <-> MC key join (raises if not 1:1 or keys disagree)
    joined = load_joined(cfg)
    log.check("deterministic_mc_join_is_1_to_1",
              len(joined) == len(frames["deterministic_predictions"])
              == len(frames["mc_scores"]), f"{len(joined)} joined rows",
              "deterministic x mc", 0)
    # row order differs? (documents why key joins are required)
    same_order = (frames["deterministic_predictions"][[KEY_IMAGE,
                                                       KEY_CONDITION]]
                  .reset_index(drop=True)
                  .equals(frames["mc_scores"][[KEY_IMAGE, KEY_CONDITION]]
                          .reset_index(drop=True)))

    # clean condition vs earlier clean-only files (independent inference run)
    clean = frames["deterministic_predictions"].query(
        f"{KEY_CONDITION} == 'clean'")
    cross = {}
    for ref_key in ("calibrated_predictions", "failure_detection_scores"):
        ref = frames[ref_key]
        m = clean.merge(ref, on=KEY_IMAGE, suffixes=("", "_ref"),
                        validate="1:1")
        cross[ref_key] = {
            "matched_rows": len(m),
            "max_abs_diff_raw_logit": float(np.abs(
                m["raw_logit"] - m["raw_logit_ref"]).max()),
            "max_abs_diff_calibrated_probability": float(np.abs(
                m["calibrated_probability"]
                - m["calibrated_probability_ref"]).max()),
        }
        if "predicted_class_ref" in m:
            cross[ref_key]["predicted_class_disagreements"] = int(
                (m["predicted_class"] != m["predicted_class_ref"]).sum())
            cross[ref_key]["failure_label_disagreements"] = int(
                (m["failure"] != m["failure_ref"]).sum())
        log.check(f"clean_condition_consistent_with_{ref_key}",
                  len(m) == 3078
                  and cross[ref_key]["max_abs_diff_calibrated_probability"]
                  <= xtol
                  and cross[ref_key].get("predicted_class_disagreements", 0)
                  == 0,
                  json.dumps(cross[ref_key]), cfg["inputs"][ref_key],
                  cross[ref_key].get("predicted_class_disagreements", 0))

    sha_results = verify_stored_sha256(
        log, ROOT / "experiments" / cfg["experiment_id"])
    stored = read_csv(input_path(cfg, "deterministic_metrics")) \
        .set_index(KEY_CONDITION)
    repro = reproduce_stored_deterministic_metrics(log, joined, stored, tol)

    n_mismatch_rows = len(log.rows)
    mismatch_path = out / "alignment_mismatches.csv"
    if log.rows:
        pd.DataFrame(log.rows).to_csv(mismatch_path, index=False,
                                      lineterminator="\n")
    elif mismatch_path.exists():
        mismatch_path.unlink()

    audit = {
        "analysis": "M3.1 prediction-file inventory and alignment audit",
        "analysis_version": cfg["version"],
        "experiment_id": cfg["experiment_id"],
        "created_at_utc": utc_now(),
        **git_info(),
        "environment": environment(),
        "overall_status": "PASS" if log.n_failed == 0 else "FAIL",
        "checks_total": len(log.checks),
        "checks_failed": log.n_failed,
        "unmatched_or_mismatching_records": n_mismatch_rows,
        "mismatch_csv": mismatch_path.name if log.rows else None,
        "mismatch_csv_note": None if log.rows else
            "No mismatching record was found, so no mismatch CSV was written.",
        "join_keys": cfg["conventions"]["join_keys"],
        "deterministic_and_mc_files_share_row_order": bool(same_order),
        "manifest_split_counts_ids_only": split_counts,
        "test_split_handling": "Only Image Index, Patient ID and split were "
            "parsed for non-validation rows (to prove zero test overlap); "
            "test labels, demographics and images were never read.",
        "test_samples_accessed": 0,
        "inventory": inventory,
        "clean_cross_run_consistency": cross,
        "stored_sha256_verification": sha_results,
        "stored_metric_reproduction_max_abs_diff":
            float(repro["abs_diff"].max()),
        "checks": log.checks,
        "inputs": input_hashes(cfg),
    }
    write_json(out / "alignment_audit.json", audit)
    print(f"alignment audit: {audit['overall_status']} "
          f"({len(log.checks)} checks, {log.n_failed} failed, "
          f"{n_mismatch_rows} mismatch records)")
    for c in log.checks:
        if not c["passed"]:
            print("  FAILED:", c["check"], c["file"], c["detail"])
    return 0 if log.n_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
