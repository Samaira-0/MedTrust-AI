# ResNet-50 architecture comparator: methods (M2.1)

Owner: Shakirin Hoque Himi · Branch: `shakirin-hoque-himi` · Experiment: `EXP-RN50-BASE-S42`
Status: validation-only development. No held-out test image or label is accessed at any step.

## 1. Inputs read before implementation

| Source | What was taken from it |
|---|---|
| `PROTOCOL.md` | Reproducibility list (experiment ID, cohort/fold/preprocessing versions, config, seed, Git commit, checkpoint, history, IDs, raw logits, probabilities, calibration parameters, environment); no member-specific cohorts, splits, preprocessing or shifts; negative results kept. |
| `manifests/nih_effusion_vs_nofinding_v1.csv` (SHA256 `09bc7a4e…0369`) | Frozen cohort v1.0: 19,326 images / 10,490 patients; train 12,384, val 3,078, test 3,864; balanced; patient-disjoint; max 5 images per patient. `binary_target` 1 = Effusion present, 0 = No Finding. |
| `configs/preprocessing_v1.yaml` (frozen) | 224×224 grayscale "L" → replicate to 3 channels → ToTensor ([0,1]) → ImageNet mean/std. No CLAHE, equalisation, denoising or sharpening. |
| `configs/augmentation_v1.yaml` (frozen) | Training only: RandomAffine ±7°, translate 5%, bilinear, fill 0. No flips, crops, intensity, blur, noise or resolution augmentation. |
| `configs/densenet121_baseline_v1.yaml`, `scripts/train_densenet121_baseline.py` | AdamW lr 1e-4, wd 1e-4, batch 32, ≤20 epochs, BCEWithLogitsLoss, no class weights, ReduceLROnPlateau(val AUROC, factor 0.5, patience 2), early stopping (val AUROC, patience 5), best checkpoint by val AUROC, seed 42 with deterministic algorithms, num_workers 0, threshold 0.5 descriptive. |
| `experiments/EXP-DN121-BASE-S42/distribution_shift_protocol_v1/` | Frozen shifts_v1: clean + 5 families × 3 severities = 16 conditions; one shift at a time on the 224×224 grayscale image before preprocessing; no retraining, finetuning or per-shift recalibration; clean-validation temperature reused; threshold 0.5. |
| `.../calibration_temperature_v1/`, `.../shift_validation_deterministic_v1/` | Temperature-scaling procedure (binary NLL, `minimize_scalar` on log T) and the exact per-image columns and 22 condition-metric columns. |

## 2. How matching is enforced in code

* **Data path is imported, not copied.** `scripts/train_resnet50_baseline.py` imports `load_manifest`, `build_pipelines`, `CohortDataset`, `seed_everything`, `evaluate_validation` and `rng_state` from the committed DenseNet trainer. Same manifest checks, transforms, patient partitions, loader order, seed handling and validation metrics by construction. `CohortDataset` raises on `split="test"`.
* **Config is checked against DenseNet.** `load_configs()` asserts the `task`, `input`, `training`, `selection` and `reproducibility` sections of `configs/resnet50_baseline_v1.yaml` equal the DenseNet config, and that `model` differs only in `architecture` (+ the weights tag).
* **Metrics are verified against the baseline.** `tests/test_metrics_match_densenet.py` recomputes every column of DenseNet's committed `shift_condition_metrics.csv` from its per-image predictions with `src/evaluation/metrics.py` (max abs difference < 1e-10), and re-fits its temperature (1.00163).
* **Shifts come from the frozen JSON/registry.** `src/shifts/shift_protocol_v1.py` reads parameters from `shift_protocol_v1.json`, cross-checks each against `shift_condition_registry.csv`, and refuses unknown versions/statuses.
* **Rows are matched by ID.** All outputs carry `Image Index`, `Patient ID`, `split`, `binary_target`, `condition_id`. The comparison joins on (`Image Index`, `condition_id`) and asserts identical patient IDs and labels; it never relies on row order.

## 3. Unavoidable or documented model-specific differences

1. **Backbone.** torchvision ResNet-50 with `ResNet50_Weights.IMAGENET1K_V1` (the original torchvision recipe, chosen as the closest analogue of `DenseNet121_Weights.IMAGENET1K_V1`; V2 weights come from a different, heavily-augmented recipe). About 23.5 M trainable parameters vs about 7.0 M for DenseNet-121; about 4.1 vs 2.8 GFLOPs at 224×224.
2. **Head.** The 1000-way `fc` is replaced by `Dropout(0.2) → Linear(2048, 1)`, mirroring DenseNet's `Dropout(0.2) → Linear(1024, 1)`. The feature width (2048 vs 1024) is inherent to the architecture. Dropout placement matches so later MC Dropout comparisons are like for like.
3. **Batch normalisation.** ResNet-50 has BN layers like DenseNet-121; both train in `model.train()` and evaluate in `model.eval()`. No change to BN behaviour.
4. **Shift re-implementation.** The script that generated DenseNet's shifted images is not in the repository, so shifts were re-implemented from the frozen JSON. Two details the protocol leaves open:
   * *Gaussian-noise seed.* The protocol says "global seed + image identifier + severity". Implemented as `sha256("42|<Image Index>|<severity>")[:8]` (little-endian) mod 2³² → `numpy.random.default_rng`. Noise is deterministic and has the specified sigma, but the exact pixel draws may differ from DenseNet's.
   * *uint8 conversion.* Brightness, contrast and noise outputs use `np.rint` then clip to [0,255]. If the original used truncation, pixel values may differ by at most 1 grey level.
   * Blur uses `PIL.ImageFilter.GaussianBlur(radius)`; resolution degradation uses PIL bilinear down/up-sampling; contrast uses the per-image mean.
   **Action requested from the research lead:** confirm or share the original shift code; if it differs, only `src/shifts/shift_protocol_v1.py` changes and shift inference is re-run (training is unaffected).
5. **Temperature.** Re-fitted for ResNet-50 on clean validation logits with the DenseNet procedure, then reused unchanged for all 15 shifted conditions. A model-specific temperature is required because logits differ between models; this mirrors, rather than deviates from, the baseline procedure.
6. **Provenance while uncommitted.** Until the code is pushed, the checkout is "dirty". `metadata.json` therefore records the base commit, `git status`, and a SHA256 of every source/config file used (`source_sha256`).
7. **Resume support.** The trainer adds an optional `--resume` (restores model, optimiser, scheduler, RNG and loader-generator state from `checkpoint_last.pt`) because Colab sessions can disconnect. It does not change any training setting. Any resume is logged in `metadata.json` (`resumed_at_epochs`). Bit-exact equality with an uninterrupted run is not guaranteed on GPU.
8. **Hardware.** DenseNet was trained on a Kaggle GPU; ResNet-50 runs on a Colab GPU. Timing comparisons are only indicative.

## 4. Test-set safeguards

* Training builds only train/val datasets; the test split raises `ValueError`.
* Shift evaluation reads only `split == "val"` rows (`ShiftedValidationDataset` raises otherwise).
* The smoke test intercepts `PIL.Image.open` and asserts no test filename is ever opened.
* Every metadata file records `test_samples_accessed: 0` / `test_images_loaded: 0`.

## 5. Outputs

```
logs/smoke_test.txt                                     M2.3
experiments/EXP-RN50-BASE-S42/                          M2.4
  checkpoint_best.pt, checkpoint_last.pt (not for Git; keep on Drive)
  training_history.csv, config_snapshot.yaml, metadata.json,
  val_predictions.csv, val_logits.npy, SHA256SUMS.txt
  calibration_temperature_v1/                           M2.5
  shift_validation_deterministic_v1/                    M2.5
    shift_all_predictions.csv, shift_condition_metrics.csv,
    analysis_metadata.json, SHA256SUMS.txt
  comparison_vs_dn121_v1/  (tables, figures/)           M2.6
docs/resnet50_comparison.md                             M2.6
```
