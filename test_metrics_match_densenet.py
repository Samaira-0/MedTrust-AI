"""Metric code must reproduce the committed DenseNet shift metrics exactly."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (METRIC_COLUMNS, PREDICTION_COLUMNS, all_condition_metrics,
                                    fit_temperature, per_image_columns)
from train_resnet50_baseline import ROOT

DN = ROOT / "experiments/EXP-DN121-BASE-S42"


@pytest.fixture(scope="module")
def predictions():
    return pd.read_csv(DN / "shift_validation_deterministic_v1/shift_all_predictions.csv")


def test_prediction_columns_identical(predictions):
    assert list(predictions.columns) == PREDICTION_COLUMNS


def test_condition_metrics_reproduce_densenet(predictions):
    reference = pd.read_csv(DN / "shift_validation_deterministic_v1/shift_condition_metrics.csv")
    assert list(reference.columns) == METRIC_COLUMNS
    mine = all_condition_metrics(predictions, list(reference["condition_id"]))
    numeric = [c for c in METRIC_COLUMNS if c not in ("condition_id", "shift_family", "severity")]
    np.testing.assert_allclose(mine[numeric].to_numpy(float), reference[numeric].to_numpy(float),
                               rtol=0, atol=1e-10)


def test_per_image_columns_reproduce_densenet(predictions):
    clean = predictions[predictions["condition_id"].eq("clean")]
    cols = per_image_columns(clean["raw_logit"], clean["binary_target"], 1.001632441236401)
    for name, values in cols.items():
        np.testing.assert_allclose(values, clean[name].to_numpy(float), atol=1e-9, err_msg=name)


def test_temperature_fit_reproduces_densenet():
    calib = pd.read_csv(DN / "calibration_temperature_v1/val_calibrated_predictions.csv")
    t = fit_temperature(calib["raw_logit"], calib["binary_target"])
    assert t == pytest.approx(1.001632441236401, abs=1e-4)
