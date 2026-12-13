"""Tests for ohmsight.train.augment: color-safe augmentations."""

import colorsys
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from ohmsight.train import augment as aug
from ohmsight.train.common import ConfigError, from_mapping, load_config

CONFIG_FILE = Path(__file__).resolve().parents[2] / "configs" / "augment.yaml"
EVERYTHING = aug.AugmentConfig(**{f"{name}_p": 1.0 for name in aug.AUGMENTATIONS})
NOTHING = aug.AugmentConfig(**{f"{name}_p": 0.0 for name in aug.AUGMENTATIONS})


def image(height=37, width=23, seed=0):
    """A random RGB image, not square, so swapped axes would show."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def uniform(rgb, height=20, width=16):
    return np.tile(np.array(rgb, dtype=np.uint8), (height, width, 1))


def hsv_hue(rgb):
    return colorsys.rgb_to_hsv(*(np.asarray(rgb, dtype=float) / 255))[0]


def hue_distance(first, second):
    turn = abs(first - second) % 1.0
    return min(turn, 1 - turn)


# --- Color spaces -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rgb", "lab"),
    [
        ((1, 0, 0), (53.2408, 80.0925, 67.2032)),
        ((0, 1, 0), (87.7347, -86.1827, 83.1793)),
        ((0, 0, 1), (32.2970, 79.1875, -107.8602)),
        ((1, 1, 1), (100, 0, 0)),
        ((0, 0, 0), (0, 0, 0)),
        ((0.5, 0.5, 0.5), (53.3890, 0, 0)),
    ],
)
def test_rgb_to_lab_matches_reference_values(rgb, lab):
    assert aug.rgb_to_lab(rgb) == pytest.approx(lab, abs=1e-3)


def test_lab_round_trip_returns_the_colors():
    colors = np.random.default_rng(1).random((500, 3))
    assert np.allclose(aug.lab_to_rgb(aug.rgb_to_lab(colors)), colors, atol=1e-9)


def test_rgb_to_hsv_matches_colorsys_and_round_trips():
    rng = np.random.default_rng(2)
    colors = np.concatenate([rng.random((500, 3)), [[0.3, 0.3, 0.3], [0, 0, 0]]])
    expected = np.array([colorsys.rgb_to_hsv(*color) for color in colors])
    hsv = aug.rgb_to_hsv(colors)
    assert np.allclose(hsv, expected, atol=1e-12)
    assert np.allclose(aug.hsv_to_rgb(hsv), colors, atol=1e-12)


# --- Shape, dtype and neutral settings ----------------------------------------------

OPS = {
    "warp": lambda img: aug.warp(
        img, aug.geometry_matrix(23, 37, 12, 1.1, np.zeros((4, 2)))
    ),
    "lab_cast": lambda img: aug.lab_cast(img, 1.05, 2, -2),
    "brightness": lambda img: aug.adjust_brightness(img, 1.1),
    "contrast": lambda img: aug.adjust_contrast(img, 0.9),
    "hue": lambda img: aug.shift_hue(img, 0.01),
    "blur": lambda img: aug.gaussian_blur(img, 1.0),
    "noise": lambda img: aug.gaussian_noise(img, 4.0, np.random.default_rng(0)),
    "jpeg": lambda img: aug.jpeg_compress(img, 60),
    "augment": lambda img: aug.augment(img, EVERYTHING, np.random.default_rng(0)),
}


@pytest.mark.parametrize("name", OPS)
def test_every_augmentation_keeps_shape_and_dtype(name):
    original = image()
    out = OPS[name](original)
    assert out.shape == original.shape
    assert out.dtype == np.uint8
    assert not np.shares_memory(out, original)


@pytest.mark.parametrize(
    "op",
    [
        lambda img: aug.warp(img, np.eye(3)),
        lambda img: aug.lab_cast(img, 1.0, 0.0, 0.0),
        lambda img: aug.adjust_brightness(img, 1.0),
        lambda img: aug.adjust_contrast(img, 1.0),
        lambda img: aug.shift_hue(img, 0.0),
        lambda img: aug.gaussian_noise(img, 0.0, np.random.default_rng(0)),
        lambda img: aug.augment(img, NOTHING, np.random.default_rng(0)),
    ],
)
def test_neutral_settings_change_nothing(op):
    original = image()
    assert np.array_equal(op(original), original)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((8, 8, 3), dtype=np.float32),
        np.zeros((8, 8), dtype=np.uint8),
        np.zeros((8, 8, 4), dtype=np.uint8),
        np.zeros((0, 8, 3), dtype=np.uint8),
        [[[0, 0, 0]]],
    ],
)
def test_anything_but_an_rgb_uint8_image_is_refused(bad):
    with pytest.raises(ValueError, match="RGB uint8"):
        aug.augment(bad, EVERYTHING, np.random.default_rng(0))


# --- The hue cap --------------------------------------------------------------------


def test_the_hue_cap_is_the_briefs_limit():
    assert aug.HUE_CAP == 0.01


@pytest.mark.parametrize("shift", [0.0101, -0.0101, 0.5, math.nan])
def test_shift_hue_refuses_a_shift_beyond_the_cap(shift):
    with pytest.raises(ValueError, match="hue cap"):
        aug.shift_hue(image(), shift)


@pytest.mark.parametrize("hue_shift", [0.0101, 0.1, -0.001])
def test_the_config_refuses_hue_jitter_beyond_the_cap(hue_shift):
    with pytest.raises(ValueError, match="hue cap"):
        aug.AugmentConfig(hue_shift=hue_shift)
    with pytest.raises(ConfigError, match="hue cap"):
        from_mapping(aug.AugmentConfig, {"hue_shift": hue_shift})


@settings(max_examples=60, deadline=None)
@given(
    rgb=st.tuples(*[st.integers(0, 255)] * 3).filter(
        lambda c: max(c) >= 128 and max(c) - min(c) >= 96
    ),
    seed=st.integers(0, 2**32 - 1),
)
def test_augmented_hue_moves_at_most_the_cap(rgb, seed):
    # Only the hue jitter, at the cap: the HSV hue of a saturated color moves
    # by at most 0.01, plus a little for rounding to whole numbers.
    config = dataclasses.replace(NOTHING, hue_shift=aug.HUE_CAP, hue_p=1.0)
    out = aug.augment(uniform(rgb), config, np.random.default_rng(seed))
    assert np.all(out == out[0, 0])
    assert hue_distance(hsv_hue(out[0, 0]), hsv_hue(rgb)) <= aug.HUE_CAP + 0.004


def test_no_augmentation_swaps_channels():
    # Every augmentation at once, many times: a red patch stays red-dominant.
    red = uniform((192, 38, 36))
    rng = np.random.default_rng(3)
    for _ in range(50):
        mean = aug.augment(red, EVERYTHING, rng).reshape(-1, 3).mean(axis=0)
        assert mean[0] > 2 * mean[1]
        assert mean[0] > 2 * mean[2]


# --- Seeds --------------------------------------------------------------------------


def test_the_same_seed_gives_the_same_output():
    original = image(64, 48)
    first = aug.augment(original, EVERYTHING, np.random.default_rng(42))
    second = aug.augment(original, EVERYTHING, np.random.default_rng(42))
    other = aug.augment(original, EVERYTHING, np.random.default_rng(43))
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_chances_do_not_change_the_other_draws():
    # Without noise, the generator ends in the same state whatever is applied.
    quiet = dataclasses.replace(EVERYTHING, noise_p=0.0)
    first, second = np.random.default_rng(5), np.random.default_rng(5)
    aug.augment(image(), NOTHING, first)
    aug.augment(image(), quiet, second)
    assert first.random() == second.random()


# --- Single augmentations -------------------------------------------------------------


def test_geometry_matrix_without_change_is_the_identity():
    assert np.allclose(aug.geometry_matrix(40, 30, 0, 1, np.zeros((4, 2))), np.eye(3))


def test_geometry_matrix_turns_and_scales_about_the_centre():
    matrix = aug.geometry_matrix(40, 30, 33, 1.2, np.zeros((4, 2)))
    assert np.allclose(aug.apply(matrix, np.array([[20.0, 15.0]])), [[20, 15]])
    corner = aug.apply(matrix, np.array([[40.0, 15.0]]))[0]
    assert math.dist(corner, (20, 15)) == pytest.approx(20 * 1.2)


@pytest.mark.parametrize(
    ("rotation", "scale", "shift"), [(30, 1.0, 0.0), (0, 0.6, 0.0), (-8, 0.9, 0.15)]
)
def test_warp_mirrors_edges_so_no_black_corners_appear(rotation, scale, shift):
    gray = uniform((120, 130, 140), 30, 40)
    shifts = np.full((4, 2), shift) * [[1, 1], [-1, 1], [-1, -1], [1, -1]]
    out = aug.warp(gray, aug.geometry_matrix(40, 30, rotation, scale, -shifts))
    assert np.all(out == (120, 130, 140))


def test_lab_cast_moves_lightness_and_tint():
    patch = uniform((150, 120, 90))
    before = aug.rgb_to_lab(patch[0, 0] / 255)
    after = aug.rgb_to_lab(aug.lab_cast(patch, 0.9, 3.0, -2.0)[0, 0] / 255)
    assert after == pytest.approx(
        [before[0] * 0.9, before[1] + 3.0, before[2] - 2.0], abs=0.6
    )


def test_brightness_and_contrast_keep_the_hue():
    patch = uniform((60, 110, 170))
    for out in (
        aug.adjust_brightness(patch, 0.8),
        aug.adjust_brightness(patch, 1.2),
        aug.adjust_contrast(patch, 0.85),
    ):
        assert hue_distance(hsv_hue(out[0, 0]), hsv_hue(patch[0, 0])) < 0.003


def test_contrast_moves_colors_from_the_mean_gray():
    half = np.concatenate(
        [uniform((40, 40, 40), 10, 10), uniform((200, 200, 200), 10, 10)]
    )
    out = aug.adjust_contrast(half, 1.2)
    assert out[0, 0, 0] < 40 and out[-1, 0, 0] > 200


def test_blur_noise_and_jpeg_behave_like_a_camera():
    noisy = image(64, 64)
    assert aug.gaussian_blur(noisy, 1.5).std() < noisy.std()
    gray = uniform((128, 128, 128), 64, 64)
    grainy = aug.gaussian_noise(gray, 5.0, np.random.default_rng(0))
    assert grainy.std() == pytest.approx(5.0, rel=0.1)
    assert abs(grainy.mean() - 128) < 0.5
    smooth = aug.gaussian_blur(image(64, 64, seed=4), 3.0)
    assert np.abs(aug.jpeg_compress(smooth, 90).astype(int) - smooth).mean() < 3


# --- The config -----------------------------------------------------------------------


def test_the_shipped_config_sets_every_setting_to_the_defaults():
    data = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    assert set(data) == {item.name for item in dataclasses.fields(aug.AugmentConfig)}
    assert load_config(CONFIG_FILE, aug.AugmentConfig) == aug.AugmentConfig()


def test_every_augmentation_has_a_chance_setting():
    names = {item.name for item in dataclasses.fields(aug.AugmentConfig)}
    assert {f"{name}_p" for name in aug.AUGMENTATIONS} <= names


@pytest.mark.parametrize(
    ("setting", "value", "message"),
    [
        ("rotation_p", 1.5, "rotation_p must lie within 0 to 1"),
        ("rotation", (-200.0, 0.0), "rotation must lie within -180 to 180"),
        ("scale", (1.2, 0.9), r"scale must be \[low, high\]"),
        ("lab_ab_shift", 11.0, "lab_ab_shift must lie within 0 to 10"),
        ("jpeg_quality", (0, 90), "jpeg_quality must lie within 1 to 100"),
    ],
)
def test_the_config_refuses_settings_beyond_their_limits(setting, value, message):
    with pytest.raises(ValueError, match=message):
        aug.AugmentConfig(**{setting: value})
