
# MedTrust-AI

## Failure Detection and Selective Prediction for Chest X-Ray Classification Under Distribution Shift

MedTrust-AI is a controlled research project investigating the reliability of chest X-ray classifiers under progressively increasing distribution shift.

The project studies whether confidence and uncertainty measures can identify prediction failures and whether selective prediction can reduce prediction risk by abstaining on unreliable cases.

## Run the Project

### Quick Review — Recorded Experimental Results

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Samaira-0/MedTrust-AI/blob/main/notebooks/MedTrust_AI_Review.ipynb)

Review recorded NIH ChestX-ray14 validation results, regenerate visualizations, and explore preliminary model reliability under distribution shift.

No GPU training is required.

### Full Experimental Reproduction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Samaira-0/MedTrust-AI/blob/main/notebooks/MedTrust_AI_Reproduce.ipynb)

Reproduce the existing DenseNet-121 experimental pipeline, including model training, temperature scaling, uncertainty estimation, distribution-shift evaluation, and selective prediction.

Requirements:

- GPU-enabled runtime
- Access to the original frozen dataset
- Required Python dependencies
- Authorized repository and dataset access, where applicable

The full reproduction workflow is based on the existing NIH experiments. End-to-end Colab execution requires further verification.

## Primary Research Question

How reliably do confidence- and uncertainty-based methods identify prediction failures as chest X-ray data progressively shifts away from the training distribution, and how does this affect selective-prediction performance?

## Dataset Status

### Existing Experimental Dataset

NIH ChestX-ray14 — Effusion vs No Finding.

- Total images: 19,326
- Training: 12,384
- Validation: 3,078
- Held-out test: 3,864
- Patient-disjoint partitions

### Planned Primary Dataset

RSNA Pneumonia Detection Challenge.

The final dataset selection, cohort definition, and biological patient grouping require confirmation and protocol freezing before primary experimentation.

## Reliability Methods

- Maximum prediction confidence
- Predictive entropy
- Monte Carlo Dropout
- Temperature scaling
- Selective prediction

## Distribution Shifts

- Gaussian blur
- Gaussian noise
- Contrast shift
- Illumination shift
- Resolution degradation

Each shift is assessed at progressive severity levels in the existing NIH validation experiments.

Final primary-study shift parameters and severity levels remain subject to protocol approval.

## Evaluation

- Classification performance
- Calibration
- Prediction-failure detection
- Selective prediction
- Risk-coverage analysis
- External validation
- Distribution-distance analysis

## Reproducibility Policy

All primary experiments must use the frozen master cohort, biological patient-group assignments, preprocessing pipeline, and evaluation protocol.

No team member may independently modify patient assignments, primary labels, preprocessing, primary distribution-shift definitions, or final evaluation procedures.

Any protocol modification must be versioned and documented before use.

The held-out test set must remain locked until the final evaluation protocol has been approved.

## Research Disclaimer

MedTrust-AI is an academic research project and is not a clinically validated diagnostic system.
