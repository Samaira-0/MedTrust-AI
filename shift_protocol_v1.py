"""Implementation of the frozen distribution_shift_protocol_v1.

The protocol JSON and condition registry are read from the DenseNet experiment
directory and never modified. Each shift is applied to the original 224x224
grayscale ("L") image, one family at a time, BEFORE the frozen preprocessing
(replicate to 3 channels -> ToTensor -> ImageNet normalisation).
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_DIR = ROOT / "experiments/EXP-DN121-BASE-S42/distribution_shift_protocol_v1"
PROTOCOL_JSON = PROTOCOL_DIR / "shift_protocol_v1.json"
REGISTRY_CSV = PROTOCOL_DIR / "shift_condition_registry.csv"
FAMILIES = ("brightness", "contrast", "gaussian_noise", "gaussian_blur", "resolution_degradation")
SEVERITIES = ("mild", "moderate", "severe")


def load_protocol(path=PROTOCOL_JSON):
    protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    assert protocol["version"] == "1.0"
    assert protocol["status"] == "frozen_before_shifted_evaluation"
    assert protocol["evaluation_rules"]["one_shift_at_a_time"] is True
    assert protocol["evaluation_rules"]["combined_shifts"] is False
    assert tuple(protocol["shift_families"]) == FAMILIES
    return protocol


def load_conditions(protocol=None, registry_path=REGISTRY_CSV):
    """Return the 16 frozen conditions (clean + 15 shifts) in registry order."""
    protocol = protocol or load_protocol()
    registry = pd.read_csv(registry_path, dtype=str)
    assert len(registry) == 16 and registry["condition_id"].is_unique
    conditions = []
    for row in registry.itertuples(index=False):
        if row.condition_id == "clean":
            conditions.append({"condition_id": "clean", "shift_family": "clean",
                               "severity": "clean", "params": {}})
            continue
        assert row.condition_id == f"{row.shift_family}__{row.severity}"
        params = protocol["shift_families"][row.shift_family]["severity"][row.severity]
        # Cross-check the registry value against the protocol JSON.
        assert row.parameter in params, (row.condition_id, row.parameter)
        assert json.loads(row.value) == params[row.parameter], row.condition_id
        conditions.append({"condition_id": row.condition_id, "shift_family": row.shift_family,
                           "severity": row.severity, "params": dict(params)})
    assert sum(c["shift_family"] != "clean" for c in conditions) == 15
    return conditions


def noise_seed(global_seed, image_id, severity):
    """Deterministic per-image seed from global seed + image identifier + severity."""
    digest = hashlib.sha256(f"{global_seed}|{image_id}|{severity}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 32)


def _to_uint8(array):
    return Image.fromarray(np.clip(np.rint(array), 0, 255).astype(np.uint8), mode="L")


def apply_shift(image, condition, image_id, global_seed=42):
    """Apply one frozen condition to a 224x224 'L' PIL image; returns a new 'L' image."""
    assert image.mode == "L" and image.size == (224, 224)
    family, params = condition["shift_family"], condition["params"]
    if family == "clean":
        return image.copy()
    pixels = np.asarray(image, dtype=np.float64)
    if family == "brightness":
        return _to_uint8(pixels * params["factor"])
    if family == "contrast":
        mean = pixels.mean()
        return _to_uint8((pixels - mean) * params["factor"] + mean)
    if family == "gaussian_noise":
        rng = np.random.default_rng(noise_seed(global_seed, image_id, condition["severity"]))
        return _to_uint8(pixels + rng.normal(0.0, params["sigma"], size=pixels.shape))
    if family == "gaussian_blur":
        return image.filter(ImageFilter.GaussianBlur(radius=params["radius"]))
    if family == "resolution_degradation":
        width, height = params["downsample_size"]
        small = image.resize((width, height), resample=Image.BILINEAR)
        return small.resize((224, 224), resample=Image.BILINEAR)
    raise ValueError(f"Unknown shift family: {family}")
