# Error-target definitions (M3.2)

Owner: Sharmin Akter Badhon · Experiment: `EXP-DN121-BASE-S42` · Split: validation only
Status: development analysis, version 1.0. Produced by `scripts/build_error_targets.py`.

## Why this document exists

A failure-detection metric (FD AUROC, FD AUPRC, AURC) always answers *"how well
does score **u** rank the cases in label vector **f**?"*. Comparing two scores
is fair only if both are evaluated on the same **f**. If each score gets a
different **f**, the comparison changes the question being asked as well as
the score.

## Shared conventions (all files, all members)

| Item | Convention |
|---|---|
| Row key | `Image Index` + `condition_id`. Never join or compare by row order. |
| Patient key | `Patient ID` (integer, from the frozen manifest) |
| Ground truth | `binary_target` (1 = Effusion present, 0 = No Finding; report-derived NIH label) |
| Split | `split == "val"` for every row. Test rows are never used. |
| Conditions | 16 `condition_id` values from `distribution_shift_protocol_v1/shift_condition_registry.csv` |
| Decision threshold | predicted class = 1 if probability ≥ 0.5 |
| Uncertainty direction | higher score = more uncertain = more likely to be a failure |

## The two targets

### Target A: fixed deterministic error (`target_A_det_failure`)

`target_A_det_failure = 1` if `predicted_class != binary_target`, where
`predicted_class = 1[calibrated_probability ≥ 0.5]` from the deterministic
(dropout off), temperature-scaled DenseNet-121 prediction. It equals the
stored column `failure` in `shift_all_predictions.csv`.

**Use:** comparing *uncertainty scores*. Deterministic confidence uncertainty,
MC predictive entropy, MC variance and MC mutual information are **all**
scored against this same label vector. This answers: *"Given the mistakes
our deployed deterministic model makes, which score flags them better?"*
This is the target of the confirmatory comparison in `methods.md`.

### Target B: each system's own errors (`target_B_mc_own_failure` for MC)

The deterministic system is scored against its own errors (= Target A). The MC
Dropout system is scored against the errors of its own prediction:
`mc_predicted_class = 1[mc_mean_probability ≥ 0.5]` and
`target_B_mc_own_failure = 1[mc_predicted_class != binary_target]` (equal to
the stored `mc_failure`).

**Use:** comparing whole *systems* (prediction + its uncertainty). This
answers: *"If we deployed MC Dropout instead (its mean prediction and its
entropy), would it detect its own mistakes better?"* The two arms then have
different labels, different failure counts and different prevalences, so the
difference mixes prediction changes with ranking quality. All Target B
results are **exploratory**.

## What the audit found

`stored_mc_metric_target_check.csv` recomputes every column of the stored
`shift_mc_dropout_metrics.csv` under both targets:

| Stored column | Target that reproduces it |
|---|---|
| `deterministic_failure_detection_auroc/auprc` | deterministic errors (Target A) |
| `mc_predictive_entropy_auroc/auprc` | **MC's own errors (Target B)** |
| `mc_variance_auroc/auprc` | **MC's own errors (Target B)** |
| `mc_mutual_information_auroc/auprc` | **MC's own errors (Target B)** |

So the stored column `entropy_auroc_minus_deterministic`, and the summary
"MC entropy FD AUROC better in 5/16, worse in 11/16"
(`shift_summary_v1/shift_summary.json`), subtract metrics computed on
**different label vectors**. This is a valid *system* comparison (Target B),
but it is **not** a like-for-like uncertainty-score comparison. Nothing in the
stored files is wrong numerically. The issue is what the comparison means,
and it needs to be labelled.

How different are the labels? (`target_disagreement_by_condition.csv`)
Deterministic and MC predictions disagree on 6 to 45 of 3,078 images per
condition (0.19%–1.46%). The most disagreement is under severe Gaussian noise
(45) and severe blur (38).

### Corrected same-target comparison (point estimates)

Under Target A, MC predictive entropy minus deterministic confidence
uncertainty in FD AUROC ranges from −0.0019 to +0.0007 across the 16
conditions. MC entropy is higher in 6/16 conditions and lower in 10/16. The
stored mixed-target differences ranged from −0.0072 to +0.0033. The
mixed-target comparison therefore exaggerated the size of the gap. For
example, at the clean condition the stored difference is −0.0028, but the
same-target difference is +0.0004, which has the opposite sign. The bootstrap
confidence intervals and adjusted tests for these differences are in
`paired_uncertainty_ci.csv` and are interpreted in
`statistical_audit_report.md`.

MC variance and MC mutual information have lower FD AUROC than deterministic
confidence uncertainty in all 16 conditions under both targets.

## Rules for downstream analyses (input contract)

1. To compare **uncertainty scores**, use `target_A_det_failure` for every
   score.
2. To compare **systems**, use each system's own failure column and label
   the analysis "each-system-own-errors (Target B), exploratory".
3. Never subtract a Target A metric from a Target B metric without saying so.
4. `confidence_uncertainty` and `predictive_entropy_nats` are strictly
   monotone functions of each other for a binary classifier, so they give
   identical rankings (identical FD AUROC/AUPRC/AURC). Report one of them
   (`confidence_uncertainty`), not both as independent methods.
5. Use `aligned_error_targets.csv` (one row per image × condition, both
   targets, all scores, full float precision) as the single shared input.
