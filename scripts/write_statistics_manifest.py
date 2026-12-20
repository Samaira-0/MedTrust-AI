"""Write provenance for patient_statistics_v1: analysis_metadata.json and
SHA256SUMS.txt (run last, after the audit, error-target and bootstrap steps).

Usage:
    python scripts/write_statistics_manifest.py [--config ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.statistics.alignment import sha256_file  # noqa: E402
from src.statistics.inputs import (  # noqa: E402
    DEFAULT_CONFIG, environment, git_info, input_hashes, load_config,
    output_dir, write_json)

OUTPUTS = {
    "alignment_audit.json": "M3.1 inventory and alignment audit",
    "corrected_score_table.csv": "M3.2 metrics per condition x score x target",
    "stored_mc_metric_target_check.csv":
        "M3.2 which target reproduces each stored MC metric",
    "target_disagreement_by_condition.csv":
        "M3.2 deterministic vs MC failure-label disagreement counts",
    "aligned_error_targets.csv":
        "M3.2 shared input contract: both targets and all scores per row",
    "paired_shift_ci.csv": "M3.4 paired clean-vs-shift effects with 95% CIs",
    "paired_uncertainty_ci.csv":
        "M3.5 paired MC-vs-deterministic score comparison (Target A)",
    "paired_system_ci.csv":
        "M3.5 exploratory system comparison (Target B, own errors)",
    "bootstrap_run_info.json": "M3.3 bootstrap settings and replicate stats",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = output_dir(cfg)
    missing = [f for f in OUTPUTS if not (out / f).exists()]
    if missing:
        raise SystemExit(f"missing outputs: {missing}")
    boot = json.loads((out / "bootstrap_run_info.json").read_text("utf-8"))
    meta = {
        "experiment_id": cfg["experiment_id"],
        "analysis": "patient-aware prediction-alignment and paired statistics "
                    "(workstream M3)",
        "analysis_version": cfg["version"],
        "owner": "Sharmin Akter Badhon (branch sharminakterbadhon)",
        "split": "validation",
        "conditions": 16,
        "validation_images_per_condition": 3078,
        "validation_patients": boot["n_patients"],
        "config": "configs/statistics_v1.yaml",
        "config_sha256": sha256_file(ROOT / "configs" / "statistics_v1.yaml"),
        "seed": cfg["bootstrap"]["seed"],
        "bootstrap": boot,
        "code_revision_note": "git_commit is the revision checked out when "
                              "this manifest was written; the scripts that "
                              "produced the tables are committed in it.",
        **git_info(),
        "environment": environment(),
        "inputs": input_hashes(cfg),
        "outputs": OUTPUTS,
        "preregistration": cfg["inference"]["note"].strip(),
        "model_inference_rerun": False,
        "original_outputs_modified": False,
        "test_samples_accessed": 0,
    }
    write_json(out / "analysis_metadata.json", meta)
    lines = [f"{sha256_file(out / f)}  {f}"
             for f in sorted(list(OUTPUTS) + ["analysis_metadata.json"])]
    (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n",
                                        encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
