from pathlib import Path
import pandas as pd
try:
    from manifest_utils import get_git_sha
except ImportError:
    from src.reliability.manifest_utils import get_git_sha

OUT_DIR = Path("experiments/EXP-RELIABILITY-V1")
DOCS_DIR = Path("docs")


def main():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    shift_df = pd.read_csv(OUT_DIR / "fixed_policy_shift_results.csv")
    sub_df = pd.read_csv(OUT_DIR / "subgroup_metrics.csv")
    qual_df = pd.read_csv(OUT_DIR / "qualitative_error_cases.csv")

    cov80_df = shift_df[shift_df["policy"] == "cov_80"].copy()
    print("=== SUMMARY: FROZEN COV_80 ACROSS CONDITIONS ===")
    print(cov80_df[["condition", "observed_coverage", "baseline_error_rate", "accepted_error_rate"]].to_string(index=False))

    interp_text = "\n".join([
        "# M4.4 Interpretation: Frozen-Threshold Abstention vs. Retrospective Risk–Coverage",
        "",
        "## 1. Frozen-Policy Transfer Across Conditions (`cov_80`)",
        "The table below summarizes how the clean-frozen 80%-coverage threshold transfers without retuning:",
        "",
        cov80_df[["condition", "n_accepted", "n_rejected", "observed_coverage", "baseline_error_rate", "accepted_error_rate", "retrospective_aurc"]].to_markdown(index=False),
        "",
        "## 2. Methodological Distinction",
        "- **Retrospective Risk–Coverage Curves** re-rank samples *within* each shifted dataset, measuring theoretical ranking capability (AURC).",
        "- **Frozen-Threshold Evaluation** fixes the uncertainty cutoff strictly on clean development validation data. Under severe shifts (e.g., Gaussian blur or noise), uncertainty scores shift upward, causing **coverage drift** (rejecting more scans than the nominal 20% budget) while keeping accepted-case error lower than the no-rejection baseline.",
    ])
    (DOCS_DIR / "interpretation.md").write_text(interp_text, encoding="utf-8")

    lim_text = "\n".join([
        "# M4.5 Limitations & Methodological Caveats",
        "",
        "1. **Sparse Subgroup Strata:** Subgroups with `n_images < 30` (`sparse_stratum_flag == True`) have wide sampling uncertainty; no strong reliability claims are made for sparse strata.",
        "2. **Label Provenance:** NIH ChestX-ray14 labels are NLP-extracted from radiology reports rather than radiologist-confirmed clinical gold standards.",
        "3. **Validation Scope:** All experiments were run exclusively on the balanced validation split (`n = 3,078`). External hospital generalization and held-out test results remain unestablished.",
        "4. **Statistical Dependencies:** Final comparative CIs depend on Sharmin Akter Badhon's patient-clustered bootstrap contract.",
    ])
    (DOCS_DIR / "limitations.md").write_text(lim_text, encoding="utf-8")

    findings_text = "\n".join([
        "# M4.6 Reliability Findings: Frozen-Policy Abstention & Subgroup Analysis",
        "",
        f"- **Git Revision:** `{get_git_sha()}`",
        "- **Test-Set Access Statement:** Zero held-out test images or labels (`n = 3,864`) were accessed.",
        "",
        "## 1. Fixed-Policy Shift Results (`cov_80` & `cov_90`)",
        shift_df[["condition", "policy", "observed_coverage", "baseline_error_rate", "accepted_error_rate"]].to_markdown(index=False),
        "",
        "## 2. Subgroup Reliability Breakdown",
        sub_df.to_markdown(index=False),
        "",
        "## 3. Anonymized Qualitative Error Cases (`cov_80`)",
        qual_df.to_markdown(index=False),
    ])
    (DOCS_DIR / "reliability_findings.md").write_text(findings_text, encoding="utf-8")
    print("\n[OK] Generated docs/interpretation.md, docs/limitations.md, and docs/reliability_findings.md")


if __name__ == "__main__":
    main()
