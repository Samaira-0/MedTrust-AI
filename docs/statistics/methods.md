# Statistical methods: patient-aware paired inference (M3.3–M3.5)

Owner: Sharmin Akter Badhon · Experiment: `EXP-DN121-BASE-S42` · Split: validation only
Configuration: `configs/statistics_v1.yaml` (version 1.0)

## 1. Data and unit of analysis

- 3,078 validation images from 1,660 patients (1–5 images per patient), each
  evaluated under 16 conditions (clean + 5 shift families × 3 severities),
  from `aligned_error_targets.csv`.
- Rows are joined by `Image Index` + `condition_id` (never by row order). The
  bootstrap script stops if any condition does not contain exactly the clean
  condition's images and patients in the same sorted order.
- **The independent unit is the patient.** Images from one patient are
  correlated, so all resampling is done at patient level.
- Held-out test data is never read (see `alignment_audit.json`).

## 2. Metrics

Defined in `src/statistics/metrics.py` and validated against scikit-learn and
the stored outputs (`tests/test_metrics.py`).

| Metric | Definition |
|---|---|
| Accuracy | mean(prediction == label), with prediction = 1[p ≥ 0.5] |
| FD AUROC | Mann–Whitney AUROC with failure = positive and uncertainty as score; ties count ½ |
| FD AUPRC | non-interpolated average precision (= `sklearn.average_precision_score`); random baseline = failure prevalence |
| AURC | trapezoidal area under risk vs coverage, accepted from lowest uncertainty (stable sort), points k = 1..n (reproduces stored values exactly) |
| Oracle AURC | AURC when all correct cases are accepted first |
| Excess AURC | AURC − oracle AURC |

The failure target for every failure-detection metric is stated explicitly
(`docs/statistics/error_target_definitions.md`).

## 3. Patient cluster bootstrap (`src/statistics/patient_bootstrap.py`)

1. List the P = 1,660 unique validation patients.
2. For replicate b = 1..B (B = 2,000, prespecified in Execution Guide v1.1),
   draw P patients with replacement using
   `numpy.random.default_rng(42)`. All B × P draws are generated once, up
   front.
3. The replicate contains **every image of every drawn patient**. A patient
   drawn k times contributes all of their images k times. Replicate sizes
   vary (see `bootstrap_run_info.json`).
4. **Pairing:** the same replicate rows are applied to every condition and
   every score, so each difference (shift − clean, MC − deterministic) is
   computed on identical resampled patients.
5. **Degenerate replicates:** if a metric is undefined in a replicate (for
   example no failure or no correct case for an AUROC), the value is `NaN`.
   It is excluded from that statistic's interval and counted in
   `n_boot_excluded_degenerate`. For a difference, a replicate is degenerate
   if either side is undefined.
6. **Interval:** 95% percentile interval (2.5th and 97.5th percentiles of
   valid replicates). The standard error is the SD of the valid replicates.
7. **Bootstrap p-value** for H0: Δ = 0:
   p = min(1, 2·(1 + min(#{Δ* ≤ 0}, #{Δ* ≥ 0})) / (1 + B_valid)).
   The +1 correction prevents reporting p = 0. The smallest attainable p is
   about 0.001.
8. The point estimate is always the metric on the original (non-resampled)
   data.

A fingerprint of the patient draws (`patient_draws_sha256`) is stored, so a
re-run can be checked for identical resampling.

## 4. Comparisons

### 4.1 M3.4: clean vs shift (`paired_shift_ci.csv`)
Deterministic DenseNet-121 with confidence uncertainty, on its own
(deterministic) errors. For each of the 15 shifted conditions:
Δ = metric(shift) − metric(clean) for accuracy, FD AUROC, AURC and excess
AURC. Holm adjustment is applied within each metric over the 15 shifts.
Status: **exploratory estimation**. The shifts were already known to reduce
performance, and the purpose is to quantify the effect with honest
uncertainty.

### 4.2 M3.5: uncertainty scores on identical labels (`paired_uncertainty_ci.csv`)
Within each condition, Δ = metric(MC score) − metric(deterministic confidence
uncertainty), with both scored on **Target A** (fixed deterministic errors).
MC scores: predictive entropy, probability variance, mutual information.
Metrics: FD AUROC, FD AUPRC, AURC, excess AURC.

**Declared confirmatory family:** MC predictive entropy vs deterministic
confidence uncertainty, FD AUROC, Target A, all 16 conditions (m = 16),
Holm–Bonferroni at family-wise α = 0.05.

All other (score, metric) combinations are **exploratory**. Holm adjustment
is reported within each (score, metric) family of 16 for reference only.

### 4.3 Exploratory system comparison (`paired_system_ci.csv`)
**Target B (each system's own errors):** MC system (MC mean prediction + MC
entropy, scored on MC errors) minus deterministic system (deterministic
prediction + confidence uncertainty, scored on deterministic errors).
Metrics: accuracy, FD AUROC, AURC, excess AURC. Holm is applied within each
metric. Because the two arms use different label vectors, these differences
mix prediction changes with ranking quality.

Sign convention: for AUROC, AUPRC and accuracy, a positive Δ favours the
first-named arm. For AURC and excess AURC lower is better, so a negative Δ
favours the first-named arm.

## 5. Preregistration status

The validation outputs of EXP-DN121-BASE-S42 had already been produced and
summarised before this analysis plan was written. The confirmatory family is
therefore **declared, not prospectively preregistered**, and must not be
described as preregistered. All findings are validation-set development
findings. Confirmatory evidence requires the held-out test set, after
supervisor approval and the integration gate.

## 6. Reproducibility

```
pip install -r requirements-statistics.txt
python scripts/run_alignment_audit.py
python scripts/build_error_targets.py
python scripts/run_paired_bootstrap.py
python scripts/write_statistics_manifest.py
python -m pytest -q tests
```

All CSV outputs are byte-identical across runs (fixed seed, deterministic
code). `analysis_metadata.json` and `alignment_audit.json` additionally record
the time, Git revision and environment. Checksums are in `SHA256SUMS.txt`.
