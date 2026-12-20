"""Unit tests for src/statistics/patient_bootstrap.py."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.statistics import metrics as M  # noqa: E402
from src.statistics.patient_bootstrap import (  # noqa: E402
    PatientBootstrap, holm_adjust, summarize_bootstrap)

# 6 patients with 1-5 images each, deliberately interleaved row order
PIDS = np.array([3, 1, 3, 2, 5, 1, 3, 4, 4, 6, 3, 5, 3, 2, 6])


def test_patients_are_kept_whole():
    boot = PatientBootstrap(PIDS, n_iterations=200, seed=1)
    rows_of = {p: set(np.where(PIDS == p)[0]) for p in np.unique(PIDS)}
    for b in range(boot.n_iterations):
        idx = boot.indices(b)
        drawn = Counter(boot.patients[boot.patient_draws(b)].tolist())
        # every drawn patient contributes ALL its rows, once per draw
        got = Counter(idx.tolist())
        for p, k in drawn.items():
            for r in rows_of[p]:
                assert got[r] == k
        # rows of undrawn patients never appear
        for p in set(rows_of) - set(drawn):
            assert not rows_of[p] & set(idx.tolist())
        assert idx.size == sum(len(rows_of[p]) * k for p, k in drawn.items())


def test_resamples_patients_not_images():
    boot = PatientBootstrap(PIDS, n_iterations=50, seed=0)
    assert boot.n_patients == 6
    assert boot.patient_draws(0).size == 6  # draws = number of patients
    sizes = {boot.indices(b).size for b in range(50)}
    assert len(sizes) > 1  # replicate size varies with cluster sizes


def test_fixed_seed_is_reproducible_and_seed_matters():
    a = PatientBootstrap(PIDS, 30, seed=42)
    b = PatientBootstrap(PIDS, 30, seed=42)
    c = PatientBootstrap(PIDS, 30, seed=43)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not all(np.array_equal(x, y) for x, y in zip(a, c))


def test_invariant_to_input_row_order():
    perm = np.random.default_rng(0).permutation(PIDS.size)
    a = PatientBootstrap(PIDS, 20, seed=7)
    b = PatientBootstrap(PIDS[perm], 20, seed=7)
    for x, y in zip(a, b):
        # same patients drawn -> same multiset of patient IDs
        assert Counter(PIDS[x].tolist()) == Counter(PIDS[perm][y].tolist())


def test_degenerate_replicates_are_counted_not_dropped_silently():
    reps = np.array([0.1, np.nan, 0.2, 0.3, np.nan])
    s = summarize_bootstrap(0.2, reps)
    assert s.n_valid == 3 and s.n_excluded == 2
    assert s.ci_low <= 0.2 <= s.ci_high
    empty = summarize_bootstrap(0.0, np.array([np.nan, np.nan]))
    assert empty.n_valid == 0 and np.isnan(empty.ci_low)


def test_degenerate_auroc_replicate_detected():
    # patient 1 holds the only failure; replicates without it are degenerate
    pids = np.array([1, 2, 3, 4])
    f = np.array([1, 0, 0, 0])
    u = np.array([0.9, 0.1, 0.2, 0.3])
    boot = PatientBootstrap(pids, 500, seed=0)
    reps = boot.run(lambda idx: M.auroc(f[idx], u[idx]))
    s = summarize_bootstrap(M.auroc(f, u), reps)
    assert s.n_excluded > 0
    assert s.n_excluded + s.n_valid == 500
    # expected share of replicates missing patient 1: (3/4)^4
    assert s.n_excluded / 500 == pytest.approx(0.75 ** 4, abs=0.06)


def test_percentile_interval_and_pvalue():
    reps = np.linspace(-1, 3, 4001)
    s = summarize_bootstrap(1.0, reps, confidence=0.95)
    assert s.ci_low == pytest.approx(np.quantile(reps, 0.025))
    assert s.ci_high == pytest.approx(np.quantile(reps, 0.975))
    # 1001 of 4001 replicates <= 0 -> p = 2 * 1002 / 4002
    assert s.p_value == pytest.approx(2 * 1002 / 4002)
    assert summarize_bootstrap(5, np.full(100, 5.0)).p_value == \
        pytest.approx(2 / 101)


def test_cluster_ci_wider_than_image_ci_for_correlated_data():
    rng = np.random.default_rng(3)
    n_pat = 300
    pat_effect = rng.normal(size=n_pat)
    pids = np.repeat(np.arange(n_pat), 5)
    x = pat_effect[pids] + 0.1 * rng.normal(size=pids.size)
    cl = PatientBootstrap(pids, 400, seed=0).run(lambda i: x[i].mean())
    im = PatientBootstrap(np.arange(pids.size), 400, seed=0).run(
        lambda i: x[i].mean())
    assert np.std(cl) > 1.8 * np.std(im)


def test_holm_matches_hand_calculation():
    p = [0.01, 0.04, 0.03, 0.005]
    # sorted 0.005,0.01,0.03,0.04 -> 0.02,0.03,0.06,0.06
    np.testing.assert_allclose(holm_adjust(p), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(holm_adjust([0.5, np.nan, 0.6]),
                               [1.0, np.nan, 1.0])


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        PatientBootstrap([], 10, 0)
    with pytest.raises(ValueError):
        PatientBootstrap([1, 2], 0, 0)
