"""Tests for ohmsight.color.whitebalance: gray-world gains and applying them."""

import numpy as np
import pytest

from ohmsight.color.whitebalance import (
    GAIN_LIMITS,
    NO_GAINS,
    apply_gains,
    gains_for,
    gray_world,
    gray_world_gains,
)


def solid(rgb, size=(8, 10)):
    return np.full((*size, 3), rgb, dtype=np.uint8)


@pytest.mark.parametrize("level", [0, 1, 37, 128, 254, 255])
def test_a_gray_image_is_left_exactly_as_it_is(level):
    image = solid((level, level, level))
    assert gray_world_gains(image) == NO_GAINS
    balanced = gray_world(image)
    assert np.array_equal(balanced, image)
    assert np.array_equal(gray_world(balanced), balanced)  # idempotent


def test_a_gray_scene_with_parts_of_every_color_is_left_as_it_is():
    # Equal channel means: the scene averages to gray, so nothing changes.
    image = np.concatenate(
        [solid((200, 50, 50)), solid((50, 200, 50)), solid((50, 50, 200))], axis=1
    )
    assert gray_world_gains(image) == pytest.approx(NO_GAINS)
    assert np.array_equal(gray_world(image), image)


def test_a_warm_cast_is_removed():
    gray = solid((120, 120, 120))
    warm = apply_gains(gray, (1.25, 1.0, 0.75))  # a lamp: red up, blue down
    assert warm[0, 0].tolist() == [150, 120, 90]
    # The means are 150, 120 and 90; their mean is 120.
    assert gray_world_gains(warm) == pytest.approx((0.8, 1.0, 4 / 3))
    balanced = gray_world(warm)
    assert np.abs(balanced.astype(int) - 120).max() <= 1
    # Balancing twice changes nothing more than rounding.
    assert np.abs(gray_world(balanced).astype(int) - balanced).max() <= 1


def test_gains_stay_within_limits():
    image = solid((250, 10, 10))  # almost all red
    gains = gray_world_gains(image)
    assert min(gains) >= GAIN_LIMITS[0]
    assert max(gains) <= GAIN_LIMITS[1]


def test_a_black_channel_gets_no_gains():
    assert gray_world_gains(solid((10, 20, 0))) == NO_GAINS


def test_gains_are_applied_with_rounding_and_clipping():
    image = solid((100, 200, 3), size=(1, 1))
    out = apply_gains(image, (1.5, 1.5, 0.5))
    assert out.tolist() == [[[150, 255, 2]]]
    assert out.dtype == np.uint8


def test_no_gains_return_a_copy():
    image = solid((1, 2, 3))
    out = apply_gains(image, NO_GAINS)
    assert np.array_equal(out, image)
    assert out is not image


def test_gains_for_each_setting():
    warm = solid((150, 120, 90))
    assert gains_for("none", warm) == NO_GAINS
    assert gains_for("gray_world", warm) == gray_world_gains(warm)
    with pytest.raises(ValueError, match="white_balance must be one of"):
        gains_for("retinex", warm)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((4, 4), dtype=np.uint8),
        np.zeros((4, 4, 4), dtype=np.uint8),
        np.zeros((4, 4, 3), dtype=np.float64),
    ],
)
def test_only_rgb_uint8_images_are_taken(bad):
    with pytest.raises(ValueError, match="RGB uint8"):
        gray_world_gains(bad)


@pytest.mark.parametrize("gains", [(1, 1), (1, 0, 1), (1, float("nan"), 1)])
def test_bad_gains_are_refused(gains):
    with pytest.raises(ValueError, match="three positive numbers"):
        apply_gains(solid((1, 2, 3)), gains)
