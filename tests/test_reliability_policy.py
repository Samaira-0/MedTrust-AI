import numpy as np
import pandas as pd
import pytest
from src.reliability.manifest_utils import assert_no_test_data


def apply_frozen_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    return scores <= threshold


def test_threshold_tie_breaking_inclusive():
    scores = np.array([0.10, 0.25, 0.25, 0.60])
    accepted = apply_frozen_threshold(scores, threshold=0.25)
    assert accepted.tolist() == [True, True, True, False]


def test_counts_and_coverage_conservation():
    scores = np.array([0.05, 0.12, 0.35, 0.70, 0.90])
    errors = np.array([0, 0, 1, 1, 1])
    accepted = apply_frozen_threshold(scores, threshold=0.20)
    assert int(accepted.sum()) + int((~accepted).sum()) == len(scores)
    assert np.isclose(accepted.mean(), 0.40)
    assert np.isclose(errors[accepted].mean(), 0.0)


def test_id_merge_ignores_row_order():
    preds = pd.DataFrame({"image_id": ["img_b", "img_a"], "uncertainty_score": [0.8, 0.1]})
    meta = pd.DataFrame({"image_id": ["img_a", "img_b"], "view": ["PA", "AP"]})
    merged = preds.merge(meta, on="image_id", how="inner")
    row_a = merged.loc[merged["image_id"] == "img_a"].iloc[0]
    assert row_a["uncertainty_score"] == 0.1 and row_a["view"] == "PA"


def test_blocks_test_set_access():
    df = pd.DataFrame({"split": ["test"], "image_id": ["x1"]})
    with pytest.raises(ValueError):
        assert_no_test_data(df, "val_clean.csv")
    with pytest.raises(ValueError):
        assert_no_test_data(pd.DataFrame({"image_id": ["x1"]}), "held_out_test.csv")
