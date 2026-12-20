import glob
from pathlib import Path
import pandas as pd
try:
    from manifest_utils import assert_no_test_data, get_git_sha
except ImportError:
    from src.reliability.manifest_utils import assert_no_test_data, get_git_sha


def main():
    exp_dir = Path("experiments/EXP-DN121-BASE-S42")
    manifest_path = Path("manifests/nih_effusion_vs_nofinding_v1.csv")

    print("=== SCANNING VALIDATION PREDICTION FILES ===")
    csv_files = sorted(glob.glob(str(exp_dir / "**" / "*.csv"), recursive=True))
    valid_files = []

    for f in csv_files:
        if "test" in f.lower():
            print(f"[SKIPPED - TEST] {f}")
            continue
        df = pd.read_csv(f)
        assert_no_test_data(df, f)
        print(f"File: {f} | Rows: {len(df)} | Cols: {list(df.columns)}")
        valid_files.append((f, len(df), list(df.columns)))

    mdf = pd.read_csv(manifest_path) if manifest_path.exists() else None
    if mdf is not None:
        print(f"\nManifest: {manifest_path} | Rows: {len(mdf)} | Cols: {list(mdf.columns)}")

    docs_dir = Path("docs")
    docs_dir.mkdir(parents=True, exist_ok=True)
    contract_path = docs_dir / "input_contract.md"

    lines = [
        "# M4.1 Input Contract & Data Inventory",
        "",
        f"- **Generated at Git SHA:** `{get_git_sha()}`",
        "- **Held-out test set accessed:** `False` (0 test rows loaded)",
        "- **Error-label contract:** Aligned with Sharmin Akter Badhon's deterministic error definition (`is_error = int(y_true != y_pred)`).",
        "",
        "## Discovered Validation Artifacts (`experiments/EXP-DN121-BASE-S42/`)",
        "",
        "| File Path | Row Count | Columns |",
        "| :--- | :---: | :--- |",
    ]
    for f, nrows, cols in valid_files:
        lines.append(f"| `{f}` | {nrows} | `{', '.join(cols)}` |")

    lines.extend([
        "",
        "## Cohort Manifest (`manifests/nih_effusion_vs_nofinding_v1.csv`)",
        f"- Columns available for subgroup stratification: `{', '.join(mdf.columns) if mdf is not None else 'N/A'}`",
        "- Merge key: `image_id` (strict relational join; row-order matching strictly prohibited).",
    ])

    contract_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[OK] Generated {contract_path}")


if __name__ == "__main__":
    main()
