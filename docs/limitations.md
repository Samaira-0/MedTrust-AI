# M4.5 Limitations & Methodological Caveats

1. **Sparse Subgroup Strata:** Subgroups with `n_images < 30` (`sparse_stratum_flag == True`) have wide sampling uncertainty; no strong reliability claims are made for sparse strata.
2. **Label Provenance:** NIH ChestX-ray14 labels are NLP-extracted from radiology reports rather than radiologist-confirmed clinical gold standards.
3. **Validation Scope:** All experiments were run exclusively on the balanced validation split (`n = 3,078`). External hospital generalization and held-out test results remain unestablished.
4. **Statistical Dependencies:** Final comparative CIs depend on Sharmin Akter Badhon's patient-clustered bootstrap contract.