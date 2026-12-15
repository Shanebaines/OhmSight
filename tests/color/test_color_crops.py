"""Tests for ohmsight.color.crops: the band window and the 64 x 64 band crop."""

import numpy as np
import pytest
from PIL import Image

from ohmsight.color.crops import CONTEXT, SIZE, band_window, cut_band


def test_the_window_keeps_half_a_band_of_body_on_each_side():
    assert CONTEXT == 0.5
    assert band_window((40, 5, 60, 35), (200, 40)) == (30.0, 5.0, 70.0, 35.0)


def test_the_window_is_clipped_to_the_level_crop():
    assert band_window((2, -3, 12, 50), (100, 40)) == (0.0, 0.0, 17.0, 40.0)
    assert band_window((90, 0, 100, 40), (100, 40)) == (85.0, 0.0, 100.0, 40.0)


@pytest.mark.parametrize("box", [(150, 5, 160, 35), (10, 5, 10, 35), (10, 60, 20, 80)])
def test_a_band_outside_the_crop_is_refused(box):
    with pytest.raises(ValueError, match="no area inside"):
        band_window(box, (100, 40))


def test_a_band_crop_is_square_with_the_band_in_the_middle_half():
    level = np.full((40, 200, 3), (210, 180, 140), dtype=np.uint8)
    level[:, 40:60] = (200, 30, 30)  # a red band, 20 px wide
    crop = cut_band(Image.fromarray(level), (40, 0, 60, 40))
    assert crop.size == (SIZE, SIZE)
    assert crop.mode == "RGB"
    pixels = np.asarray(crop).astype(int)
    middle = pixels[:, SIZE // 4 + 2 : 3 * SIZE // 4 - 2]
    sides = np.concatenate([pixels[:, : SIZE // 4 - 2], pixels[:, -SIZE // 4 + 2 :]], 1)
    assert np.abs(middle - (200, 30, 30)).max() <= 2
    assert np.abs(sides - (210, 180, 140)).max() <= 2


def test_any_image_mode_gives_an_rgb_crop():
    level = Image.new("L", (100, 30), 128)
    assert cut_band(level, (40, 0, 50, 30), size=32).mode == "RGB"
    assert cut_band(level, (40, 0, 50, 30), size=32).size == (32, 32)
