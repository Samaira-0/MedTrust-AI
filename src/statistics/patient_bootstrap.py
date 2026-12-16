"""Patient-level (cluster) bootstrap for MedTrust-AI (M3.3).

Why a *patient* bootstrap?
    One patient can contribute up to five validation images. Images of the
    same patient are correlated, so resampling individual images pretends we
    have more independent information than we do and makes confidence
    intervals too narrow. Here the unit of resampling is the patient: each
    replicate draws patients with replacement and keeps *all* images of every
    drawn patient (a patient drawn twice contributes all images twice).

Why *paired*?
    All 16 evaluation conditions contain exactly the same 3,078 validation
    images. Each replicate's row indices are generated once and then applied
    to every condition and every score, so differences between conditions or
    between scores are always computed on the same resampled patients.

Degenerate replicates
    A replicate can make a metric undefined (for example a failure-detection
    AUROC when the replicate has no failures). Such replicates are returned
    as ``nan``, excluded from the interval, and counted in the summary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

__all__ = [
    "PatientBootstrap",
    "BootstrapSummary",
    "summarize_bootstrap",
    "holm_adjust",
]


class PatientBootstrap:
    """Generate reproducible patient-cluster bootstrap replicates.

    Parameters
    ----------
    patient_ids:
        Patient identifier for every row of the (aligned) analysis table.
        Row order defines the indices returned by :meth:`indices`.
    n_iterations:
        Number of bootstrap replicates (prespecified; 2,000 for this study).
    seed:
        Seed of the NumPy ``default_rng`` generator.
    """

    def __init__(self, patient_ids: Sequence, n_iterations: int, seed: int):
        if n_iterations < 1:
            raise ValueError("n_iterations must be >= 1")
        patient_ids = np.asarray(patient_ids)
        if patient_ids.ndim != 1 or patient_ids.size == 0:
            raise ValueError("patient_ids must be a non-empty 1-D array")
        self.n_iterations = int(n_iterations)
        self.seed = int(seed)
        self.n_rows = patient_ids.size
        # sorted unique patients -> independent of input row order
        self.patients, inverse = np.unique(patient_ids, return_inverse=True)
        self.n_patients = self.patients.size
        order = np.argsort(inverse, kind="mergesort")
        counts = np.bincount(inverse, minlength=self.n_patients)
        self._rows_sorted = order
        self._starts = np.r_[0, np.cumsum(counts)[:-1]]
        self._counts = counts
        rng = np.random.default_rng(self.seed)
        # one row of patient draws per replicate, generated up front so the
        # same replicate is reproduced regardless of how it is consumed
        self._draws = rng.integers(0, self.n_patients,
                                   size=(self.n_iterations, self.n_patients))

    def patient_draws(self, b: int) -> np.ndarray:
        """Indices (into ``self.patients``) of patients drawn in replicate b."""
        return self._draws[b]

    def indices(self, b: int) -> np.ndarray:
        """Row indices of replicate ``b`` (all images of drawn patients)."""
        drawn = self._draws[b]
        counts = self._counts[drawn]
        starts = self._starts[drawn]
        total = int(counts.sum())
        # vectorised concatenation of the row blocks of every drawn patient
        offsets = np.repeat(starts - np.r_[0, np.cumsum(counts)[:-1]], counts)
        positions = np.arange(total) + offsets
        return self._rows_sorted[positions]

    def __iter__(self):
        for b in range(self.n_iterations):
            yield self.indices(b)

    def run(self, statistic: Callable[[np.ndarray], float]) -> np.ndarray:
        """Evaluate ``statistic(row_indices)`` on every replicate."""
        return np.array([statistic(idx) for idx in self], dtype=float)


@dataclass(frozen=True)
class BootstrapSummary:
    estimate: float
    ci_low: float
    ci_high: float
    se: float
    n_valid: int
    n_excluded: int
    p_value: float

    def as_dict(self, prefix: str = "") -> dict:
        return {f"{prefix}{k}": v for k, v in self.__dict__.items()}


def summarize_bootstrap(point_estimate: float, replicates: np.ndarray,
                        confidence: float = 0.95,
                        null_value: float = 0.0) -> BootstrapSummary:
    """Percentile confidence interval, bootstrap SE and two-sided p-value.

    * Degenerate (``nan``) replicates are excluded and counted.
    * The p-value tests ``H0: parameter == null_value`` by inverting the
      percentile interval: p = 2 * min(P*(theta <= null), P*(theta >= null))
      with the standard +1 correction, ``(1 + count) / (1 + n_valid)``, so
      a p-value is never reported as exactly zero.
    """
    replicates = np.asarray(replicates, dtype=float)
    valid = replicates[np.isfinite(replicates)]
    n_valid = int(valid.size)
    n_excluded = int(replicates.size - n_valid)
    if n_valid == 0:
        nan = float("nan")
        return BootstrapSummary(float(point_estimate), nan, nan, nan, 0,
                                n_excluded, nan)
    alpha = 1.0 - confidence
    lo, hi = np.quantile(valid, [alpha / 2.0, 1.0 - alpha / 2.0])
    se = float(np.std(valid, ddof=1)) if n_valid > 1 else float("nan")
    below = int(np.sum(valid <= null_value))
    above = int(np.sum(valid >= null_value))
    p = min(1.0, 2.0 * (1 + min(below, above)) / (1 + n_valid))
    return BootstrapSummary(float(point_estimate), float(lo), float(hi), se,
                            n_valid, n_excluded, float(p))


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (family-wise error).

    ``nan`` entries are ignored (kept as ``nan``) and do not count towards
    the family size.
    """
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.where(np.isfinite(p))[0]
    m = ok.size
    if m == 0:
        return out
    order = ok[np.argsort(p[ok], kind="mergesort")]
    adjusted = np.minimum(1.0, (m - np.arange(m)) * p[order])
    adjusted = np.maximum.accumulate(adjusted)
    out[order] = adjusted
    return out
