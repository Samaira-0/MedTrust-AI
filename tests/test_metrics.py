"""Unit tests for src/statistics/metrics.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.statistics import metrics as M  # noqa: E402

EXP = ROOT / "experiments" / "EXP-DN121-BASE-S42"


@pytest.mark.parametrize("seed", range(5))
def test_auroc_and_ap_match_sklearn_with_ties(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.random(500), 2)  # many ties
    assert M.auroc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert M.average_precision(y, s) == pytest.approx(
        average_precision_score(y, s), abs=1e-12)


def test_single_class_is_nan_not_error():
    assert np.isnan(M.auroc(np.zeros(10), np.arange(10)))
    assert np.isnan(M.auroc(np.ones(10), np.arange(10)))
    assert np.isnan(M.average_precision(np.zeros(10), np.arange(10)))


def test_hand_computed_aurc_and_oracle():
    # accepted order by uncertainty: f = [0, 1, 0, 1]
    f = np.array([0, 1, 0, 1])
    u = np.array([0.1, 0.2, 0.3, 0.4])
    cov, risk = M.risk_coverage_curve(f, u)
    np.testing.assert_allclose(risk, [0, 0.5, 1 / 3, 0.5])
    expected = 0.25 * ((0 + 0.5) + (0.5 + 1 / 3) + (1 / 3 + 0.5)) / 2
    assert M.aurc(f, u) == pytest.approx(expected)
    # oracle accepts the two correct cases first: risk [0, 0, 1/3, 1/2]
    assert M.oracle_aurc(f) == pytest.approx(0.25 * ((0 + 0) + (0 + 1 / 3)
                                                     + (1 / 3 + .5)) / 2)
    assert M.excess_aurc(f, u) >= 0


def test_perfect_score_has_zero_excess_aurc():
    rng = np.random.default_rng(0)
    f = rng.integers(0, 2, 200)
    assert M.excess_aurc(f, f + rng.random(200) * 0.1) == pytest.approx(0)
    assert M.auroc(f, f.astype(float)) == 1.0


def test_risk_at_coverage_uses_floor():
    f = np.array([0, 0, 1, 1, 1])
    u = np.arange(5.0)
    assert M.risk_at_coverage(f, u, 0.5) == 0.0  # floor(2.5) = 2 accepted
    assert M.risk_at_coverage(f, u, 1.0) == pytest.approx(0.6)


def test_input_validation():
    with pytest.raises(ValueError):
        M.auroc([0, 1], [0.1])
    with pytest.raises(ValueError):
        M.auroc([0, 1], [0.1, np.nan])
    with pytest.raises(ValueError):
        M.risk_at_coverage([0, 1], [0.1, 0.2], 0)


def test_reproduces_stored_clean_validation_metrics():
    """Stored values of the research-lead analyses are reproduced exactly."""
    d = pd.read_csv(EXP / "shift_validation_deterministic_v1"
                    / "shift_all_predictions.csv")
    stored = pd.read_csv(EXP / "shift_validation_deterministic_v1"
                         / "shift_condition_metrics.csv"
                         ).set_index("condition_id")
    for cond in ("clean", "gaussian_blur__severe"):
        g = d[d.condition_id == cond]
        f, u = g.failure.to_numpy(), g.confidence_uncertainty.to_numpy()
        s = stored.loc[cond]
        assert M.auroc(f, u) == pytest.approx(s.failure_detection_auroc,
                                              abs=1e-12)
        assert M.average_precision(f, u) == pytest.approx(
            s.failure_detection_auprc, abs=1e-12)
        assert M.aurc(f, u) == pytest.approx(s.aurc, abs=1e-12)
        assert M.risk_at_coverage(f, u, 0.9) == pytest.approx(
            s.risk_at_90pct_coverage, abs=1e-12)
    sel = pd.read_json(EXP / "selective_prediction_val_v1"
                       / "selective_prediction_metrics.json", typ="series")
    fd = pd.read_csv(EXP / "failure_detection_val_v1"
                     / "val_failure_detection_scores.csv")
    assert M.oracle_aurc(fd.failure.to_numpy()) == pytest.approx(
        sel["oracle_aurc"], abs=1e-12)
    assert M.aurc(fd.failure.to_numpy(),
                  fd.confidence_uncertainty.to_numpy()) == pytest.approx(
        sel["methods"]["deterministic_confidence_uncertainty"]["aurc"],
        abs=1e-12)
