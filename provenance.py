"""Provenance helpers: Git SHA, environment, SHA256 manifests."""

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRACKED_SOURCES = [
    "src/models/resnet50_binary.py", "src/shifts/shift_protocol_v1.py",
    "src/evaluation/metrics.py", "src/common/provenance.py",
    "scripts/train_resnet50_baseline.py", "scripts/evaluate_resnet50_shifts.py",
    "scripts/smoke_test_resnet50.py", "scripts/compare_resnet50_densenet121.py",
    "scripts/fetch_trainval_images_s3.py",
    "configs/resnet50_baseline_v1.yaml", "configs/preprocessing_v1.yaml",
    "configs/augmentation_v1.yaml", "manifests/nih_effusion_vs_nofinding_v1.csv",
    "experiments/EXP-DN121-BASE-S42/distribution_shift_protocol_v1/shift_protocol_v1.json",
    "experiments/EXP-DN121-BASE-S42/distribution_shift_protocol_v1/shift_condition_registry.csv",
    "scripts/train_densenet121_baseline.py",
]


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def git_info(root=ROOT):
    def run(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=root, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
    status = run("status", "--porcelain")
    return {"git_commit": run("rev-parse", "HEAD"), "git_branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty": bool(status) if status is not None else None,
            "git_status_porcelain": status.splitlines() if status else []}


def source_hashes(root=ROOT):
    """SHA256 of every source/config file this experiment depends on.

    While the code is not yet committed the checkout is 'dirty'; these hashes
    pin the exact source revision that produced the outputs.
    """
    return {rel: sha256_file(root / rel) for rel in TRACKED_SOURCES if (root / rel).is_file()}


def software_versions():
    import numpy, pandas, PIL, sklearn, torch, torchvision, yaml, scipy
    return {"python": sys.version, "torch": torch.__version__, "torchvision": torchvision.__version__,
            "cuda": torch.version.cuda, "numpy": numpy.__version__, "pandas": pandas.__version__,
            "sklearn": sklearn.__version__, "scipy": scipy.__version__, "Pillow": PIL.__version__,
            "PyYAML": yaml.__version__}


def write_sha256sums(directory, exclude=("SHA256SUMS.txt",)):
    directory = Path(directory)
    lines = [f"{sha256_file(path)}  {path.relative_to(directory).as_posix()}"
             for path in sorted(directory.rglob("*"))
             if path.is_file() and path.name not in exclude]
    (directory / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines
