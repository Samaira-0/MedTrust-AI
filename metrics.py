"""Metric definitions identical to the DenseNet shift analysis.

tests/test_metrics_match_densenet.py recomputes every column of
EXP-DN121-BASE-S42/shift_validation_deterministic_v1/shift_condition_metrics.csv
from its committed per-image predictions, so these functions are verified to
match the baseline definitions exactly.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, roc_auc_score)

THRESHOLD = 0.5
_TRAPEZOID = getattr(np, "trapezoid", None) or np.trapz  # numpy<2 fallback
COVERAGES = {"risk_at_90pct_coverage": 0.9, "risk_at_80pct_coverage": 0.8,
             "risk_at_70pct_coverage": 0.7, "risk_at_50pct_coverage": 0.5}
PREDICTION_COLUMNS = ["Image Index", "Patient ID", "split", "binary_target", "condition_id",
                      "shift_family", "severity", "raw_logit", "calibrated_logit",
                      "calibrated_probability", "predicted_class", "failure",
                      "confidence_uncertainty", "predictive_entropy_nats"]
METRIC_COLUMNS = ["condition_id", "shift_family", "severity", "samples", "auroc", "auprc",
                  "accuracy", "sensitivity", "specificity", "f1", "bce_nll", "brier_score",
                  "ece_15", "failure_count", "failure_rate", "failure_detection_auroc",
                  "failure_detection_auprc", "aurc", *COVERAGES]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def fit_temperature(logits, targets):
    """Binary NLL temperature scaling, T = exp(log_t), fitted with minimize_scalar."""
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)

    def nll(log_t):
        z = logits / np.exp(log_t)
        # Stable BCE-with-logits.
        return float(np.mean(np.maximum(z, 0) - z * targets + np.log1p(np.exp(-np.abs(z)))))

    result = minimize_scalar(nll)
    assert result.success
    return float(np.exp(result.x))


def binary_entropy(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return -p * np.log(p) - (1 - p) * np.log(1 - p)


def per_image_columns(raw_logits, targets, temperature):
    raw_logits = np.asarray(raw_logits, dtype=np.float64)
    targets = np.asarray(targets).astype(int)
    calibrated_logit = raw_logits / temperature
    p = sigmoid(calibrated_logit)
    predicted = (p >= THRESHOLD).astype(int)
    return {
        "raw_logit": raw_logits, "calibrated_logit": calibrated_logit,
        "calibrated_probability": p, "predicted_class": predicted,
        "failure": (predicted != targets).astype(int),
        "confidence_uncertainty": 1.0 - np.maximum(p, 1 - p),
        "predictive_entropy_nats": binary_entropy(p),
    }


def ece_equal_width(targets, p, bins=15):
    """ECE over 15 equal-width confidence bins on [0, 1], confidence = max(p, 1-p)."""
    targets = np.asarray(targets).astype(int)
    p = np.asarray(p, dtype=np.float64)
    confidence = np.maximum(p, 1 - p)
    correct = ((p >= THRESHOLD).astype(int) == targets)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        if i == 0:
            mask = (confidence >= edges[i]) & (confidence <= edges[i + 1])
        else:
            mask = (confidence > edges[i]) & (confidence <= edges[i + 1])
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def risk_coverage(uncertainty, failure):
    """Accept from lowest to highest uncertainty (stable sort). Returns (coverage, risk)."""
    order = np.argsort(np.asarray(uncertainty), kind="mergesort")
    failures = np.asarray(failure)[order]
    n = len(failures)
    accepted = np.arange(1, n + 1)
    return accepted / n, np.cumsum(failures) / accepted


def aurc(uncertainty, failure):
    coverage, risk = risk_coverage(uncertainty, failure)
    return float(_TRAPEZOID(risk, coverage))


def risk_at_coverage(uncertainty, failure, coverage):
    n = int(np.floor(coverage * len(failure)))
    order = np.argsort(np.asarray(uncertainty), kind="mergesort")
    return float(np.asarray(failure)[order][:n].mean())


def condition_metrics(frame):
    """frame: per-image rows of ONE condition with PREDICTION_COLUMNS."""
    y = frame["binary_target"].to_numpy().astype(int)
    p = frame["calibrated_probability"].to_numpy(dtype=np.float64)
    pred = frame["predicted_class"].to_numpy().astype(int)
    fail = frame["failure"].to_numpy().astype(int)
    unc = frame["confidence_uncertainty"].to_numpy(dtype=np.float64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    pc = np.clip(p, 1e-12, 1 - 1e-12)
    out = {
        "condition_id": frame["condition_id"].iloc[0], "shift_family": frame["shift_family"].iloc[0],
        "severity": frame["severity"].iloc[0], "samples": len(frame),
        "auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
        "accuracy": accuracy_score(y, pred), "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp), "f1": f1_score(y, pred, zero_division=0),
        "bce_nll": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
        "brier_score": float(np.mean((p - y) ** 2)), "ece_15": ece_equal_width(y, p),
        "failure_count": int(fail.sum()), "failure_rate": float(fail.mean()),
        "failure_detection_auroc": roc_auc_score(fail, unc) if 0 < fail.sum() < len(fail) else np.nan,
        "failure_detection_auprc": average_precision_score(fail, unc) if fail.sum() > 0 else np.nan,
        "aurc": aurc(unc, fail),
    }
    for column, coverage in COVERAGES.items():
        out[column] = risk_at_coverage(unc, fail, coverage)
    return out


def all_condition_metrics(predictions, condition_order):
    rows = [condition_metrics(predictions[predictions["condition_id"].eq(cid)])
            for cid in condition_order]
    return pd.DataFrame(rows, columns=METRIC_COLUMNS)
