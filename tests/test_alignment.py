"""Tests that the alignment checks catch every planted defect, and that the
real repository inputs pass."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.statistics.alignment import (  # noqa: E402
    MismatchLog, check_keys_against_manifest, check_range, load_manifest_val)

VAL = pd.DataFrame({"Image Index": ["a.png", "b.png", "c.png"],
                    "Patient ID": [1, 1, 2], "binary_target": [0, 1, 1],
                    "split": ["val"] * 3})
CONDS = ["clean", "blur"]


def good_frame():
    rows = []
    for c in CONDS:
        for r in VAL.itertuples(index=False):
            rows.append({"Image Index": r[0], "Patient ID": r[1],
                         "binary_target": r[2], "split": "val",
                         "condition_id": c, "p": 0.3})
    return pd.DataFrame(rows)


def run(df, test_ids=frozenset()):
    log = MismatchLog()
    check_keys_against_manifest(log, "f", df, VAL, set(test_ids), CONDS)
    return {c["check"]: c["passed"] for c in log.checks}, log


def test_clean_frame_passes():
    res, log = run(good_frame())
    assert all(res.values()) and not log.rows


def test_detects_label_patient_duplicate_missing_and_test_leak():
    df = good_frame()
    df.loc[0, "binary_target"] = 1
    assert not run(df)[0]["label_matches_manifest"]
    df = good_frame()
    df.loc[1, "Patient ID"] = 99
    assert not run(df)[0]["patient_id_matches_manifest"]
    df = pd.concat([good_frame(), good_frame().iloc[[0]]])
    assert not run(df)[0]["no_duplicate_row_keys"]
    df = good_frame().drop(index=2)
    res, log = run(df)
    assert not res["image_id_set_equals_manifest_val_per_condition"]
    assert any(r["check"] == "missing_image" for r in log.rows)
    df = good_frame()
    df.loc[0, "Image Index"] = "t.png"
    res, _ = run(df, {"t.png"})
    assert not res["zero_test_image_ids"]
    df = good_frame()
    df.loc[0, "split"] = "test"
    assert not run(df)[0]["split_is_val_only"]
    df = good_frame()
    df.loc[df.condition_id == "blur", "condition_id"] = "noise"
    assert not run(df)[0]["condition_ids_match_registry"]


def test_range_check():
    log = MismatchLog()
    check_range(log, "f", pd.DataFrame({"Image Index": ["a"], "p": [1.2]}),
                "p", 0, 1)
    assert not log.checks[0]["passed"]


def test_manifest_loader_never_returns_test_labels(tmp_path):
    m = pd.DataFrame({"Image Index": ["v1", "t1", "v2", "tr"],
                      "Patient ID": [1, 2, 3, 4],
                      "binary_target": [0, 1, 1, 0],
                      "split": ["val", "test", "val", "train"]})
    path = tmp_path / "m.csv"
    m.to_csv(path, index=False)
    val, test_ids, train_p, test_p, counts = load_manifest_val(path)
    assert list(val["Image Index"]) == ["v1", "v2"]
    assert set(val["split"]) == {"val"}
    assert test_ids == {"t1"} and test_p == {2} and train_p == {4}
    assert counts == {"val": 2, "test": 1, "train": 1}


def test_repository_audit_output_passes():
    import json
    audit = ROOT / "experiments/EXP-DN121-BASE-S42/patient_statistics_v1" \
        / "alignment_audit.json"
    a = json.loads(audit.read_text(encoding="utf-8"))
    assert a["overall_status"] == "PASS"
    assert a["checks_failed"] == 0
    assert a["unmatched_or_mismatching_records"] == 0
    assert a["test_samples_accessed"] == 0


def test_error_targets_semantics():
    t = pd.read_csv(ROOT / "experiments/EXP-DN121-BASE-S42/"
                    "patient_statistics_v1/aligned_error_targets.csv")
    assert len(t) == 16 * 3078
    det = (t.predicted_class != t.binary_target).astype(int)
    mc = ((t.mc_mean_probability >= 0.5).astype(int)
          != t.binary_target).astype(int)
    assert np.array_equal(det, t.target_A_det_failure)
    assert np.array_equal(mc, t.target_B_mc_own_failure)
    assert not t.duplicated(["Image Index", "condition_id"]).any()
