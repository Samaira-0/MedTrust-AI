# Statistical audit report: prediction integrity and patient-aware statistics (M3.6)

Owner: Sharmin Akter Badhon (branch `sharminakterbadhon`)
Experiment: `EXP-DN121-BASE-S42` (DenseNet-121, seed 42) · **Validation split only**
Outputs: `experiments/EXP-DN121-BASE-S42/patient_statistics_v1/`
Methods: `docs/statistics/methods.md` · Targets: `docs/statistics/error_target_definitions.md`

> **Test-set statement.** No held-out test image, label or prediction was
> accessed. For test rows of the manifest only `Image Index`, `Patient ID` and
> `split` were parsed, to prove that zero test images appear in any analysed
> file. Test labels are filtered out when the file is read. No model inference
> was rerun and no original output file was modified.

## 1. Summary

1. **Row integrity: PASS.** 86 checks, 0 failures and 0 unmatched or
   mismatching records across the 4 prediction/score files (49,248 rows per
   shift file). All 256 stored per-condition deterministic metrics were
   reproduced from per-image rows (max abs difference 1.1e-16).
2. **Error-target finding.** The stored MC Dropout failure-detection metrics
   used **MC's own errors**, while the deterministic metrics used
   **deterministic errors**. The stored "MC better 5/16, worse 11/16"
   comparison therefore compares systems on different label vectors. It is
   now separated into Target A (same labels, score comparison) and Target B
   (own errors, system comparison).
3. **Confirmatory result (null).** On identical labels (Target A), MC
   predictive entropy and deterministic confidence uncertainty do **not**
   differ in failure-detection AUROC in any of the 16 conditions after Holm
   adjustment (0/16). Point differences range from −0.0019 to +0.0007. All
   95% patient-bootstrap CIs lie within −0.0035 to +0.0027.
4. **Shift effects (exploratory estimation).** Paired, Holm-adjusted within
   metric (15 shifts), the following changes are significant:

   | Metric | Shifts with a significant change | Notes |
   |---|---|---|
   | Accuracy | 7/15 (decrease) | The severe drops are largest: blur −0.148 [−0.166, −0.130], noise −0.114, resolution −0.098 |
   | FD AUROC | 3/15 (decrease) | Severe noise −0.054, blur −0.047, resolution −0.056 |
   | AURC | 10/15 (increase) | |
   | Excess AURC | 7/15 (increase) | |

5. **Prevalence and AURC caveats** (Section 5) change how several existing
   headline numbers should be read.

## 2. Inventory and alignment (M3.1)

`alignment_audit.json` records the file inventory (rows, columns, conditions,
images, patients, SHA256) and every check. Key results:

| Check | Result |
|---|---|
| Image-ID set = manifest validation set, per condition (16 × 3,078) | pass, all files |
| Patient ID / label / split agree with manifest | pass, 0 mismatches |
| Condition IDs, family, severity = frozen registry (16) | pass |
| Duplicate (image, condition) keys | none |
| Deterministic ↔ MC join on (image, condition) | exactly 1:1 (49,248) |
| Ranges: p ∈ [0,1], entropy ≤ ln 2, confidence uncertainty ≤ 0.5, MC variance ∈ [0, 0.25], MI ≥ 0 | pass |
| Identities: pred = 1[p ≥ 0.5]; failure = pred ≠ label; u = min(p,1−p); H(p); logit/T; MI = H − E[H]; std² = var | pass (max error ≤ 2.4e-7) |
| Clean shift-run vs earlier clean files | max \|Δp\| 1.35e-6; 0 class and 0 failure-label disagreements |
| Test image IDs present | 0 |
| Validation patients in train/test | 0 / 0 |
| Stored SHA256SUMS | all committed files match; 5 listed `.npy` artifacts are intentionally not in Git |

No mismatch CSV was produced because there was nothing to report.

## 3. Error-target audit (M3.2)

See `error_target_definitions.md` for the full definitions.

- Deterministic and MC predictions disagree on 6–45 of 3,078 images per
  condition (0.19%–1.46%, `target_disagreement_by_condition.csv`), so the two
  failure vectors are similar but not identical.
- `stored_mc_metric_target_check.csv` shows that every stored
  `mc_*_auroc/auprc` value is reproduced exactly with `mc_failure` and not
  with the deterministic `failure`.
- Mixing targets exaggerated the gap and changed its sign in some conditions.
  At clean the stored Δ is −0.0028 and the same-target Δ is +0.0004. Under
  severe blur the stored Δ is −0.0072 and the same-target Δ is −0.0012.
- **Correction delivered:** `corrected_score_table.csv` gives every score under
  both targets. `aligned_error_targets.csv` is the shared input contract.

## 4. Paired inference results

### 4.1 Confirmatory: MC entropy vs deterministic, FD AUROC, Target A (`paired_uncertainty_ci.csv`)

| Condition | Det. | MC entropy | Δ [95% CI] | p | p (Holm, m=16) |
|---|---|---|---|---|---|
| clean | 0.7781 | 0.7784 | +0.0004 [−0.0007, 0.0014] | 0.488 | 1.000 |
| gaussian_noise__moderate | 0.7733 | 0.7714 | −0.0019 [−0.0034, −0.0004] | 0.017 | 0.272 |
| resolution_degradation__severe | 0.7220 | 0.7207 | −0.0013 [−0.0027, 0.0000] | 0.055 | 0.825 |
| gaussian_blur__severe | 0.7315 | 0.7303 | −0.0012 [−0.0025, 0.0001] | 0.083 | 1.000 |
| *(all 16 rows in the CSV)* | | | | | |

**0 of 16 comparisons are significant after Holm adjustment.** One comparison
(moderate Gaussian noise) has an unadjusted CI that excludes zero, but its
adjusted p is 0.27. This is consistent with the 1–2 chance findings expected
among 16 tests. Interpretation: on this validation data, there is no evidence
that MC Dropout predictive entropy ranks deterministic failures differently
from deterministic confidence. The CIs rule out differences larger than about
0.0035 AUROC. This is a **null result** and must be reported as such. It
does not show that the two methods are equivalent, because no equivalence
margin was prespecified.

### 4.2 Exploratory score comparisons (Target A)

- MC entropy, FD AUPRC: higher in 11/16 conditions (Δ −0.006 to +0.009),
  0/16 significant. AURC and excess AURC: lower in 4/16, 0/16 significant.
- **MC probability variance** and **MC mutual information** have
  significantly lower FD AUROC than deterministic confidence in all 16
  conditions (Δ −0.022 to −0.108 and −0.065 to −0.206 respectively), and
  significantly higher AURC in 16/16. These are clear negative results for
  those two scores as stand-alone failure detectors.

### 4.3 Exploratory system comparison (Target B, `paired_system_ci.csv`)

The MC system and the deterministic system do not differ significantly in
accuracy in any condition (Holm). The FD AUROC of the MC system on its own
errors is lower only under moderate contrast (Δ −0.0070 [−0.0119, −0.0023],
Holm p 0.032). This matches the stored mixed-target value (−0.0070), and
there it reflects a system difference, not a score difference.

### 4.4 Clean vs shift (`paired_shift_ci.csv`)

- Accuracy decreases monotonically with severity in all five families.
  AURC increases monotonically in every family except contrast. FD AUROC
  decreases monotonically for brightness, blur and resolution. For Gaussian
  noise, the mild and moderate changes are small and not significant, and
  only the severe change is large. For contrast, FD AUROC changes are small,
  positive and not significant (+0.002 to +0.012).
- Severe brightness reduces FD AUROC by −0.024 (unadjusted CI
  [−0.044, −0.003]) but is not significant after Holm (p 0.23). Report it as
  suggestive only.
- With B = 2,000 the smallest attainable bootstrap p is 2/2001 ≈ 0.0010, so
  the smallest Holm-adjusted p is 0.015 for 15 tests (0.016 for 16). Many
  rows sit at this floor, which means "p ≤ 0.015", not an exact value.

## 5. Review of definitions and metrics

### 5.1 Uncertainty definitions
- `confidence_uncertainty = 1 − max(p, 1−p)` and binary predictive entropy are
  strictly increasing functions of each other. They always produce identical
  rankings, hence identical FD AUROC, AUPRC and AURC (as the stored
  `failure_detection_metrics.json` shows). **They must be reported as one
  method, not two.**
- MC quantities are internally consistent (entropy of the mean, expected
  entropy, MI = difference, std² = variance). The 20-pass shift analysis and
  the earlier 30-pass clean analysis are different MC runs and must not be
  mixed.

### 5.2 Prevalence-sensitive AUPRC
The random-ranking baseline of FD AUPRC equals the failure rate, which rises
under shift (clean 0.144 → severe blur 0.291). Raw FD AUPRC therefore **rises**
from 0.374 to 0.481 even though ranking skill falls. The lift over random
falls from 2.60 to 1.65. Recommendation: report FD AUPRC with its prevalence
baseline and lift (`corrected_score_table.csv`: `auprc_random_baseline`,
`auprc_lift_over_random`, `auprc_normalized`), and do not compare raw AUPRC
across conditions as if it were prevalence-free.

### 5.3 Raw vs excess AURC
Raw AURC rises with the error rate even for a perfect ranking: oracle AURC goes
from 0.011 (clean) to 0.047 (severe blur). Excess AURC (AURC − oracle)
isolates ranking quality. Under severe blur, raw AURC rises by +0.090 and
excess AURC by +0.054, so about 40% of the raw increase is due to the higher
error rate alone. Under moderate brightness, mild noise and mild blur, raw
AURC increases significantly but excess AURC does not (Holm), so those
increases are mainly explained by more errors, not worse ranking. Recommendation: report both.

### 5.4 Score-to-outcome alignment
- Every failure-detection metric must name its target. Score comparisons use
  Target A, and system comparisons use Target B, labelled exploratory.
- The deterministic failure label is defined at a fixed threshold of 0.5 on
  temperature-scaled probabilities. Because T ≈ 1.0016, calibration does not
  change any predicted class here.
- Labels are report-derived. "Failure" means disagreement with a noisy label,
  not a confirmed clinical error.

### 5.5 Patient-level resampling
All intervals resample the 1,660 patients (1–5 images each) and keep all
images of every sampled patient. A unit test shows that, for correlated
clustered data, image-level resampling underestimates the SD. Replicate sizes
range from 2,895 to 3,260 images. No degenerate replicate occurred in any
table (0 exclusions). The mechanism is still implemented and tested.

## 6. Limitations

- Validation-only development findings. Temperature was fitted on the same
  validation set. The analysis was planned after validation results were
  inspected and is **not prospectively preregistered**. Independent
  conclusions require the held-out test set after supervisor approval.
- One architecture, one training seed, synthetic shifts, report-derived
  labels.
- The bootstrap captures patient sampling variability only. It does not
  capture training-seed or MC-sampling variability.
- Percentile intervals, with p-value resolution limited by B = 2,000.
- No equivalence margin was prespecified, so the null confirmatory result
  cannot be stated as equivalence.
- Holm controls the family-wise error within each declared family only. The
  exploratory families are not adjusted across families.

## 7. Recommendations for the integration gate

1. Relabel the stored MC comparison (`shift_mc_dropout_metrics.csv`,
   `shift_summary.json` "mc_dropout_comparison") as a Target B system
   comparison, or replace it with the Target A results here.
2. Report deterministic confidence and entropy as one method.
3. Report FD AUPRC with its prevalence baseline, and AURC with excess AURC.
4. Shawlin's fixed-policy analysis should use `aligned_error_targets.csv` and
   the target rules in `error_target_definitions.md`.
5. Pre-specify the test-set confirmatory family, and ideally an equivalence
   margin, before the test set is unlocked.
