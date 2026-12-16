"""Shared configuration, input loading and provenance helpers for M3 scripts."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .alignment import KEY_CONDITION, KEY_IMAGE, sha256_file

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "statistics_v1.yaml"


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def input_path(cfg: dict, name: str) -> Path:
    return ROOT / cfg["inputs"][name]


def output_dir(cfg: dict) -> Path:
    out = ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    return out


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={KEY_IMAGE: str, "split": str,
                                    KEY_CONDITION: str})


def condition_order(cfg: dict) -> list[str]:
    reg = read_csv(input_path(cfg, "condition_registry"))
    return reg[KEY_CONDITION].tolist()


def load_joined(cfg: dict) -> pd.DataFrame:
    """Deterministic and MC rows joined by (image, condition), 1:1 enforced.

    Rows are sorted by registry condition order then image ID, so within
    every condition the image order is identical (required for paired
    bootstrap indices).
    """
    det = read_csv(input_path(cfg, "deterministic_predictions"))
    mc = read_csv(input_path(cfg, "mc_scores"))
    mc_cols = [c for c in mc.columns
               if c.startswith("mc_")] + [KEY_IMAGE, KEY_CONDITION,
                                          "Patient ID", "binary_target"]
    j = det.merge(mc[mc_cols], on=[KEY_IMAGE, KEY_CONDITION],
                  how="inner", suffixes=("", "_mcfile"), validate="1:1")
    if len(j) != len(det) or len(j) != len(mc):
        raise RuntimeError("deterministic and MC files do not align 1:1")
    for c in ["Patient ID", "binary_target"]:
        if not (j[c] == j[f"{c}_mcfile"]).all():
            raise RuntimeError(f"{c} disagrees between deterministic and MC")
        j = j.drop(columns=f"{c}_mcfile")
    order = {c: i for i, c in enumerate(condition_order(cfg))}
    j["_cond_order"] = j[KEY_CONDITION].map(order)
    if j["_cond_order"].isna().any():
        raise RuntimeError("condition not in registry")
    j = j.sort_values(["_cond_order", KEY_IMAGE], kind="mergesort")
    return j.drop(columns="_cond_order").reset_index(drop=True)


def git_info() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:  # pragma: no cover - git missing
            return None
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": run("rev-parse", "HEAD"),
            "git_branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty_tracked_files": bool(status)}


def environment() -> dict:
    import scipy
    import sklearn
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "PyYAML": yaml.__version__}


def input_hashes(cfg: dict) -> dict:
    return {k: {"path": v, "sha256": sha256_file(ROOT / v)}
            for k, v in cfg["inputs"].items()}


def write_json(path: Path, obj) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, default=default, allow_nan=True)
        fh.write("\n")


def write_csv(path: Path, df: pd.DataFrame) -> None:
    df.to_csv(path, index=False, lineterminator="\n", float_format="%.10g")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
