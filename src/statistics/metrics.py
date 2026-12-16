"""Evaluation metrics used by the MedTrust-AI patient-aware statistics (M3).

All functions are plain NumPy so that they can be called thousands of times
inside a bootstrap loop. Each function is validated against scikit-learn
and against the stored EXP-DN121-BASE-S42 outputs in ``tests/``.

Conventions (identical to the stored research-lead analyses):

* Failure-detection (FD) metrics treat ``failure == 1`` as the positive class
  and use an *uncertainty* score where a higher value means "more likely to be
  wrong".
* AUPRC is the non-interpolated average precision (same as
  ``sklearn.metrics.average_precision_score``).
* AURC is the trapezoidal area under the risk-coverage curve, where samples
  are accepted from lowest to highest uncertainty with a stable sort, and the
  curve has one point per accepted-sample count k = 1..n
  (coverage = k/n, risk = errors among the k accepted / k).
* A metric that is undefined for the given sample (for example AUROC when
  every sample is a failure) returns ``nan``. Callers count these as
  degenerate samples instead of silently dropping them.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

__all__ = [
    "accuracy",
    "auroc",
    "average_precision",
    "aurc",
    "oracle_aurc",
    "excess_aurc",
    "risk_at_coverage",
    "risk_coverage_curve",
]


def _as_arrays(y, score=None):
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if score is None:
        return y, None
    score = np.asarray(score, dtype=float)
    if score.shape != y.shape:
        raise ValueError("labels and scores must have the same shape")
    if not np.all(np.isfinite(score)):
        raise ValueError("scores must be finite")
    return y, score


def accuracy(y_true, y_pred) -> float:
    """Fraction of predictions equal to the ground-truth label."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and equal-shaped")
    return float(np.mean(y_true == y_pred))


def auroc(y, score) -> float:
    """Area under the ROC curve (Mann-Whitney form, ties count one half).

    Returns ``nan`` if ``y`` contains only one class.
    """
    y, score = _as_arrays(y, score)
    y = y.astype(bool)
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score, method="average")
    rank_sum_pos = float(ranks[y].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision(y, score) -> float:
    """Non-interpolated average precision (AUPRC), as in scikit-learn.

    Thresholds are placed at every distinct score value, so tied scores are
    handled exactly like ``sklearn.metrics.average_precision_score``.
    Returns ``nan`` if ``y`` has no positive sample.
    """
    y, score = _as_arrays(y, score)
    y = y.astype(float)
    n_pos = y.sum()
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    s_sorted = score[order]
    y_sorted = y[order]
    # last index of every group of tied scores
    distinct = np.r_[np.where(np.diff(s_sorted))[0], s_sorted.size - 1]
    tps = np.cumsum(y_sorted)[distinct]
    fps = (distinct + 1) - tps
    precision = tps / (tps + fps)
    recall = tps / n_pos
    recall_step = np.diff(np.r_[0.0, recall])
    return float(np.sum(recall_step * precision))


def risk_coverage_curve(failure, uncertainty):
    """Return (coverage, risk) arrays for k = 1..n accepted samples."""
    failure, uncertainty = _as_arrays(failure, uncertainty)
    n = failure.size
    if n == 0:
        raise ValueError("empty input")
    order = np.argsort(uncertainty, kind="mergesort")
    errors = np.cumsum(failure[order].astype(float))
    k = np.arange(1, n + 1, dtype=float)
    return k / n, errors / k


def _trapezoid(y, x) -> float:
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))


def aurc(failure, uncertainty) -> float:
    """Trapezoidal area under the risk-coverage curve (lower is better)."""
    coverage, risk = risk_coverage_curve(failure, uncertainty)
    if coverage.size == 1:
        return float(risk[0])
    return _trapezoid(risk, coverage)


def oracle_aurc(failure) -> float:
    """AURC of a perfect ranking that accepts every correct case first."""
    failure = np.asarray(failure).astype(float)
    return aurc(failure, failure)


def excess_aurc(failure, uncertainty) -> float:
    """AURC minus the oracle AURC for the same failure labels.

    Raw AURC mixes ranking quality with the base error rate. Excess AURC
    removes the part that no ranking could avoid, so it isolates the ranking
    quality of the uncertainty score.
    """
    return aurc(failure, uncertainty) - oracle_aurc(failure)


def risk_at_coverage(failure, uncertainty, coverage: float) -> float:
    """Risk among the floor(coverage * n) least-uncertain samples."""
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    cov, risk = risk_coverage_curve(failure, uncertainty)
    k = int(np.floor(coverage * cov.size + 1e-9))
    if k < 1:
        return float("nan")
    return float(risk[k - 1])
