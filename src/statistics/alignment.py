"""Loading and row-alignment checks for DenseNet-121 prediction files (M3.1).

Every comparison in the M3 workstream joins files by explicit keys
(``Image Index`` + ``condition_id``), never by row order. This module
loads the frozen inputs, validates them, and records every discrepancy as a
row of a mismatch table so that nothing is silently dropped.

Held-out test protection
    The cohort manifest also lists test images. :func:`load_manifest_val`
    parses only the identifier and split columns for all rows (needed to prove
    that no test image appears in any prediction file). It parses labels and
    demographics *only* for validation rows, so test labels are never read.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

KEY_IMAGE = "Image Index"
KEY_PATIENT = "Patient ID"
KEY_LABEL = "binary_target"
KEY_SPLIT = "split"
KEY_CONDITION = "condition_id"
ROW_KEY = [KEY_IMAGE, KEY_CONDITION]

LN2 = float(np.log(2.0))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest_val(path: Path):
    """Return (validation rows with labels, set of test image IDs, split counts).

    Test-split labels are never parsed: the label column is read with a
    ``skiprows`` filter that keeps only validation rows.
    """
    ids = pd.read_csv(path, usecols=[KEY_IMAGE, KEY_PATIENT, KEY_SPLIT],
                      dtype={KEY_IMAGE: str, KEY_SPLIT: str})
    split_counts = ids[KEY_SPLIT].value_counts().to_dict()
    val_mask = ids[KEY_SPLIT].eq("val").to_numpy()
    keep_lines = set((np.where(val_mask)[0] + 1).tolist())  # +1 for header
    val = pd.read_csv(
        path,
        skiprows=lambda i: i != 0 and i not in keep_lines,
        dtype={KEY_IMAGE: str, KEY_SPLIT: str},
    )
    if not val[KEY_SPLIT].eq("val").all():
        raise RuntimeError("validation filter failed")
    test_ids = set(ids.loc[ids[KEY_SPLIT].eq("test"), KEY_IMAGE])
    train_patients = set(ids.loc[ids[KEY_SPLIT].eq("train"), KEY_PATIENT])
    test_patients = set(ids.loc[ids[KEY_SPLIT].eq("test"), KEY_PATIENT])
    return val, test_ids, train_patients, test_patients, split_counts


class MismatchLog:
    """Collects check results and individual mismatching records."""

    def __init__(self):
        self.checks: list[dict] = []
        self.rows: list[dict] = []

    def check(self, name: str, passed: bool, detail="", file="",
              n_violations: int = 0):
        self.checks.append({"check": name, "file": file,
                            "passed": bool(passed),
                            "n_violations": int(n_violations),
                            "detail": detail})
        return passed

    def add_rows(self, file: str, check: str, frame: pd.DataFrame,
                 limit: int = 1000):
        for rec in frame.head(limit).to_dict(orient="records"):
            self.rows.append({"file": file, "check": check,
                              "record": repr(rec)})

    @property
    def n_failed(self) -> int:
        return sum(1 for c in self.checks if not c["passed"])


def check_keys_against_manifest(log: MismatchLog, name: str, df: pd.DataFrame,
                                val: pd.DataFrame, test_ids: set,
                                conditions: list[str] | None):
    """Image/patient/label/split agreement with the manifest per condition."""
    # duplicates
    key = ROW_KEY if conditions is not None else [KEY_IMAGE]
    dup = df[df.duplicated(key, keep=False)]
    log.check("no_duplicate_row_keys", dup.empty,
              f"key={key}", name, len(dup))
    if not dup.empty:
        log.add_rows(name, "duplicate_row_key", dup[key])

    # split column
    bad_split = df[df[KEY_SPLIT] != "val"]
    log.check("split_is_val_only", bad_split.empty, "", name, len(bad_split))

    # test leakage
    leaked = df[df[KEY_IMAGE].isin(test_ids)]
    log.check("zero_test_image_ids", leaked.empty, "", name, len(leaked))
    if not leaked.empty:
        log.add_rows(name, "test_image_present", leaked[[KEY_IMAGE]])

    # image-ID set equality per condition
    val_ids = set(val[KEY_IMAGE])
    groups = df.groupby(KEY_CONDITION, sort=False) if conditions is not None \
        else [("(single)", df)]
    n_bad_sets = 0
    for cond, g in groups:
        ids = set(g[KEY_IMAGE])
        missing = sorted(val_ids - ids)
        extra = sorted(ids - val_ids)
        if missing or extra:
            n_bad_sets += 1
            for i in missing[:200]:
                log.rows.append({"file": name, "check": "missing_image",
                                 "record": f"{cond}:{i}"})
            for i in extra[:200]:
                log.rows.append({"file": name, "check": "unexpected_image",
                                 "record": f"{cond}:{i}"})
    log.check("image_id_set_equals_manifest_val_per_condition",
              n_bad_sets == 0, f"{len(val_ids)} validation images expected",
              name, n_bad_sets)

    if conditions is not None:
        got = list(dict.fromkeys(df[KEY_CONDITION]))
        log.check("condition_ids_match_registry",
                  sorted(got) == sorted(conditions),
                  f"observed={len(got)} registry={len(conditions)}", name,
                  len(set(got) ^ set(conditions)))

    # patient and label agreement via key join
    ref = val[[KEY_IMAGE, KEY_PATIENT, KEY_LABEL]]
    j = df[[KEY_IMAGE, KEY_PATIENT, KEY_LABEL]].merge(
        ref, on=KEY_IMAGE, how="left", suffixes=("", "_manifest"),
        indicator=True)
    unmatched = j[j["_merge"] != "both"]
    log.check("all_rows_match_manifest", unmatched.empty, "", name,
              len(unmatched))
    bad_pid = j[(j["_merge"] == "both") &
                (j[KEY_PATIENT] != j[f"{KEY_PATIENT}_manifest"])]
    log.check("patient_id_matches_manifest", bad_pid.empty, "", name,
              len(bad_pid))
    if not bad_pid.empty:
        log.add_rows(name, "patient_id_mismatch", bad_pid)
    bad_lab = j[(j["_merge"] == "both") &
                (j[KEY_LABEL] != j[f"{KEY_LABEL}_manifest"])]
    log.check("label_matches_manifest", bad_lab.empty, "", name, len(bad_lab))
    if not bad_lab.empty:
        log.add_rows(name, "label_mismatch", bad_lab)


def check_range(log: MismatchLog, name: str, df: pd.DataFrame, col: str,
                lo: float, hi: float, tol: float = 1e-12):
    v = df[col].to_numpy(dtype=float)
    bad = ~np.isfinite(v) | (v < lo - tol) | (v > hi + tol)
    log.check(f"range_{col}", not bad.any(),
              f"expected [{lo}, {hi}]; observed [{np.nanmin(v):.6g}, "
              f"{np.nanmax(v):.6g}]", name, int(bad.sum()))
    if bad.any():
        log.add_rows(name, f"range_{col}", df.loc[bad, ROW_KEY[:1] + [col]])


def check_identity(log: MismatchLog, name: str, df: pd.DataFrame,
                   check: str, lhs, rhs, tol: float, cols=None):
    """Record max absolute difference between two derived quantities."""
    lhs = np.asarray(lhs, dtype=float)
    rhs = np.asarray(rhs, dtype=float)
    diff = np.abs(lhs - rhs)
    bad = diff > tol
    log.check(check, not bad.any(),
              f"max_abs_diff={diff.max():.3e} tol={tol:g}", name,
              int(bad.sum()))
    if bad.any() and cols:
        log.add_rows(name, check, df.loc[bad, cols])
    return float(diff.max())


def binary_entropy(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))
