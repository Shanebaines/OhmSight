"""Tests for ohmsight.vision.bands: order along the axis, gaps, color patches."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ohmsight.decode import ObservedBand, Orientation, decode
from ohmsight.vision.bands import (
    PATCH,
    axis_order,
    band_patch,
    gaps_before,
    locate_bands,
    read_bands,
)
from ohmsight.vision.crop import Axis, CropTransform, LevelCrop, crop_matrix

BODY = (210, 180, 130)
COLORS = {
    "yellow": (240, 200, 20),
    "violet": (130, 50, 170),
    "red": (200, 30, 30),
    "gold": (190, 150, 40),
}
# 4.7 kOhm 5 %: yellow violet red, then gold after a wider gap. The body runs
# from x = 10 to x = 190 (length 180); bands are 12 px wide.
BANDS = (("yellow", 40), ("violet", 64), ("red", 88), ("gold", 136))


def level(image, body=(10.0, 190.0)):
    """A level crop of ``image`` placed upright (turned 90 degrees) in a photo."""
    size = image.size
    matrix = crop_matrix((300.0, 200.0), 90.0, size)
    axis = Axis((300.0, 200.0), 90.0, body[1] - body[0], 30.0, "mask", 4.0)
    return LevelCrop(image, CropTransform(tuple(matrix.ravel())), axis, body)


def striped(bands=BANDS, mirror=False):
    image = Image.new("RGB", (200, 40), BODY)
    draw = ImageDraw.Draw(image)
    boxes = []
    for name, left in bands:
        x = 200 - left - 12 if mirror else left
        draw.rectangle((x, 4, x + 11, 35), fill=COLORS[name])
        boxes.append((float(x), 4.0, float(x + 12), 36.0))
    return image, boxes


def test_axis_order_sorts_by_center_and_keeps_ties():
    boxes = [(50, 0, 60, 9), (10, 0, 20, 9), (30, 0, 40, 9), (28, 0, 42, 9)]
    assert axis_order(boxes) == [1, 2, 3, 0]
    assert axis_order(np.empty((0, 4))) == []


def test_gaps_are_shares_of_the_body_and_never_negative():
    boxes = [(10, 0, 20, 9), (25, 0, 35, 9), (45, 0, 55, 9), (50, 0, 60, 9)]
    assert gaps_before(boxes, 100.0) == [None, 0.05, 0.1, 0.0]
    assert gaps_before([], 100.0) == []


@pytest.mark.parametrize("length", [0.0, -3.0, float("nan"), float("inf")])
def test_gaps_need_a_body_length(length):
    with pytest.raises(ValueError, match="body_length"):
        gaps_before([(0, 0, 1, 1)], length)


def test_the_patch_is_the_middle_of_the_band():
    image = Image.new("RGB", (100, 40))
    patch = band_patch(image, (20.0, 0.0, 40.0, 40.0))
    assert patch.size == (round(PATCH[0] * 20), round(PATCH[1] * 40))


def test_a_tiny_or_edge_box_still_gives_a_pixel_inside_the_crop():
    image = Image.new("RGB", (100, 40))
    assert band_patch(image, (50.0, 20.0, 50.2, 20.2)).size == (1, 1)
    assert band_patch(image, (99.5, 39.5, 104.0, 44.0)).size == (1, 1)


def test_read_bands_orders_measures_and_maps_the_bands():
    image, boxes = striped()
    order = [2, 0, 3, 1]  # the localizer's order is arbitrary
    scores = [0.9, 0.8, 0.7, 0.6]
    crop = level(image)
    bands = read_bands(crop, [boxes[i] for i in order], [scores[i] for i in order])
    assert [band.box for band in bands] == boxes
    assert [band.score for band in bands] == scores  # each box keeps its score
    assert [band.gap_before for band in bands] == pytest.approx(
        [None, 12 / 180, 12 / 180, 36 / 180]
    )
    for band, (name, _) in zip(bands, BANDS, strict=True):
        assert band.mean_color == pytest.approx(COLORS[name], abs=0.5)
        assert band.center == ((band.box[0] + band.box[2]) / 2, 20.0)
        expected = crop.transform.to_image([band.center])[0]
        assert band.image_center == pytest.approx(tuple(expected))
    # Turned 90 degrees: the crop's x axis runs down the photo.
    assert bands[0].image_center[0] == pytest.approx(300.0)
    assert bands[0].image_center[1] < bands[-1].image_center[1]


def test_low_scores_are_left_out():
    image, boxes = striped()
    bands = read_bands(level(image), boxes, [0.9, 0.2, 0.9, 0.9], min_score=0.5)
    assert len(bands) == 3
    assert bands[1].gap_before == pytest.approx(36 / 180)  # yellow to red


def test_no_boxes_give_no_bands():
    assert read_bands(level(Image.new("RGB", (200, 40))), np.empty((0, 4)), []) == []


def test_boxes_and_scores_must_match():
    with pytest.raises(ValueError, match="2 boxes but 1 scores"):
        read_bands(level(Image.new("RGB", (200, 40))), [(0, 0, 1, 1)] * 2, [0.5])


def nearest_color(rgb):
    return min(COLORS, key=lambda name: np.linalg.norm(np.subtract(rgb, COLORS[name])))


@pytest.mark.parametrize(
    ("mirror", "orientation"),
    [(False, Orientation.FORWARD), (True, Orientation.REVERSED)],
)
def test_bands_and_gaps_feed_the_decoder_either_way_round(mirror, orientation):
    image, boxes = striped(mirror=mirror)
    bands = read_bands(level(image), boxes, [0.9] * 4)
    observed = [
        ObservedBand({nearest_color(band.mean_color): 1.0}, band.gap_before)
        for band in bands
    ]
    result = decode(observed)
    assert result.text == "4.7 kΩ ±5%"
    assert result.orientation is orientation


def test_locate_bands_runs_the_predictor_on_the_crop():
    image, boxes = striped()
    seen = []

    class Stub:
        def predict(self, crop_image):
            seen.append(crop_image)
            return np.array(boxes[::-1]), np.array([0.9, 0.9, 0.1, 0.9])

    crop = level(image)
    bands = locate_bands(crop, Stub(), min_score=0.5)
    assert seen == [crop.image]
    assert [band.box for band in bands] == [boxes[0], boxes[2], boxes[3]]
