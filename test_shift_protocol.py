import numpy as np
import pytest
from PIL import Image, ImageFilter

from src.shifts.shift_protocol_v1 import apply_shift, load_conditions, load_protocol, noise_seed


@pytest.fixture(scope="module")
def conditions():
    return {c["condition_id"]: c for c in load_conditions(load_protocol())}


@pytest.fixture
def image():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(30, 220, (224, 224), dtype=np.uint8), mode="L")


def test_sixteen_frozen_conditions(conditions):
    assert len(conditions) == 16
    assert list(conditions)[0] == "clean"
    assert conditions["gaussian_noise__severe"]["params"] == {"sigma": 20.0}
    assert conditions["resolution_degradation__mild"]["params"] == {"downsample_size": [160, 160]}


def test_clean_is_identity(conditions, image):
    assert np.array_equal(np.asarray(apply_shift(image, conditions["clean"], "x.png")), np.asarray(image))


def test_brightness_formula(conditions, image):
    out = np.asarray(apply_shift(image, conditions["brightness__severe"], "x.png"), dtype=float)
    expected = np.clip(np.rint(np.asarray(image, dtype=float) * 0.55), 0, 255)
    assert np.array_equal(out, expected)


def test_contrast_preserves_mean_and_shrinks_spread(conditions, image):
    src = np.asarray(image, dtype=float)
    out = np.asarray(apply_shift(image, conditions["contrast__severe"], "x.png"), dtype=float)
    assert abs(out.mean() - src.mean()) < 0.6
    assert out.std() == pytest.approx(0.4 * src.std(), rel=0.02)


def test_noise_deterministic_per_image_and_severity(conditions, image):
    c = conditions["gaussian_noise__moderate"]
    a = np.asarray(apply_shift(image, c, "a.png"))
    assert np.array_equal(a, np.asarray(apply_shift(image, c, "a.png")))
    assert not np.array_equal(a, np.asarray(apply_shift(image, c, "b.png")))
    assert noise_seed(42, "a.png", "mild") != noise_seed(42, "a.png", "moderate")
    resid = a.astype(float) - np.asarray(image, dtype=float)
    assert resid.std() == pytest.approx(10.0, rel=0.05)


def test_blur_uses_pil_gaussian_radius(conditions, image):
    out = apply_shift(image, conditions["gaussian_blur__moderate"], "x.png")
    assert np.array_equal(np.asarray(out), np.asarray(image.filter(ImageFilter.GaussianBlur(radius=1.4))))


def test_resolution_degradation_round_trip(conditions, image):
    out = apply_shift(image, conditions["resolution_degradation__severe"], "x.png")
    expected = image.resize((64, 64), Image.BILINEAR).resize((224, 224), Image.BILINEAR)
    assert out.size == (224, 224) and np.array_equal(np.asarray(out), np.asarray(expected))


def test_rejects_wrong_input(conditions):
    with pytest.raises(AssertionError):
        apply_shift(Image.new("RGB", (224, 224)), conditions["clean"], "x.png")
