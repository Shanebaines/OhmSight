"""Tests for ohmsight.vision.crop: the resistor's axis, the level crop, the transform.

The resistors are drawn: a beige body with bands and thin leads on a plain
background, turned by a known angle, with the body's box as the detector
gives it. A second test uses the synthetic renderer, whose scenes have
shading, perspective and photo backgrounds.
"""

import io
import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ohmsight.synth import SynthConfig, render_sample
from ohmsight.vision.crop import (
    FILL,
    MARGIN,
    CropTransform,
    box_size,
    checked_box,
    crop_matrix,
    estimate_axis,
    level_crop,
    otsu_threshold,
)

GROUND = (40, 90, 60)
BODY = (210, 180, 130)
BANDS = ((200, 30, 30), (20, 20, 20), (240, 200, 20), (190, 150, 40))
LEAD = (170, 170, 175)


def angle_difference(a, b):
    """Smallest difference between two axis directions, in degrees."""
    return abs((a - b + 90) % 180 - 90)


def drawn_resistor(angle, *, size=(240, 200), center=(120, 100), length=120, width=36):
    """Draw a resistor turned by ``angle``; return the photo, its box and geometry."""
    image = Image.new("RGB", size, GROUND)
    draw = ImageDraw.Draw(image)
    d = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    n = np.array([-d[1], d[0]])
    c = np.array(center, dtype=float)

    def quad(start, end, half):
        corners = [c + start * d - half * n, c + end * d - half * n]
        corners += [c + end * d + half * n, c + start * d + half * n]
        return [tuple(p) for p in corners]

    for sign in (-1, 1):  # leads, thin, along the axis
        tip = c + sign * (length / 2 + 40) * d
        draw.line([tuple(c + sign * length / 2 * d), tuple(tip)], fill=LEAD, width=2)
    body = quad(-length / 2, length / 2, width / 2)
    draw.polygon(body, fill=BODY)
    band_centers = []
    for offset, color in zip((-0.3, -0.15, 0.0, 0.33), BANDS, strict=True):
        start = offset * length - 0.04 * length
        draw.polygon(quad(start, start + 0.08 * length, width / 2), fill=color)
        band_centers.append(c + (start + 0.04 * length) * d)
    xs, ys = [p[0] for p in body], [p[1] for p in body]
    box = (min(xs), min(ys), max(xs), max(ys))
    ends = (c - length / 2 * d, c + length / 2 * d)
    return image, box, ends, np.array(band_centers)


@pytest.mark.parametrize("angle", [0, 10, 30, 45, 60, 89, 90, 120, 150, 179, -20])
def test_a_turned_resistor_is_cut_out_level(angle):
    image, box, ends, band_centers = drawn_resistor(angle)
    crop = level_crop(image, box)
    assert crop.axis.source == "mask"
    assert angle_difference(crop.axis.angle, angle) <= 2
    assert -90 < crop.axis.angle <= 90
    width, height = crop.image.size
    assert width > 2 * height
    assert crop.body_length == pytest.approx(120, rel=0.08)
    assert crop.axis.width == pytest.approx(36, rel=0.15)
    middle = crop.transform.to_image([(width / 2, height / 2)])[0]
    assert np.hypot(*(middle - (120, 100))) <= 2
    # The body's ends map back to the drawn ends, in one order or the other.
    mapped = crop.transform.to_image([(x, height / 2) for x in crop.body])
    forward = max(np.hypot(*(mapped[i] - ends[i])) for i in (0, 1))
    backward = max(np.hypot(*(mapped[i] - ends[1 - i])) for i in (0, 1))
    assert min(forward, backward) <= 4
    # The bands lie across the middle of the crop, in order along x, and the
    # crop shows their colors there.
    in_crop = crop.transform.to_crop(band_centers)
    assert np.all(np.abs(in_crop[:, 1] - height / 2) <= 2)
    steps = np.diff(in_crop[:, 0])
    assert np.all(steps > 0) or np.all(steps < 0)
    pixels = np.asarray(crop.image, dtype=float)
    for (x, y), color in zip(in_crop, BANDS, strict=True):
        assert np.abs(pixels[int(y), int(x)] - color).max() <= 40


def test_the_margin_leaves_background_around_the_body():
    image, box, _, _ = drawn_resistor(30)
    crop = level_crop(image, box)
    width, height = crop.image.size
    assert width == pytest.approx(crop.axis.length * (1 + 2 * MARGIN[0]), abs=1)
    assert height == pytest.approx(crop.axis.width * (1 + 2 * MARGIN[1]), abs=1)
    pixels = np.asarray(crop.image, dtype=float)
    assert np.abs(pixels[1, width // 2] - GROUND).max() <= 40  # above the body


def test_renderer_scenes_are_found_within_a_few_degrees():
    config = SynthConfig(image_size=(320, 240))
    errors = []
    for index in range(40):
        sample = render_sample(config, index)
        image = Image.open(io.BytesIO(sample.jpeg))
        axis = estimate_axis(image, tuple(sample.resistor_box))
        # The true direction: the band crop's x axis, mapped into the scene.
        m = np.array(sample.crop_to_image).reshape(3, 3)
        p = np.array([[0.0, 0.0, 1.0], [100.0, 0.0, 1.0]]) @ m.T
        p = p[:, :2] / p[:, 2:]
        true = math.degrees(math.atan2(p[1, 1] - p[0, 1], p[1, 0] - p[0, 0]))
        errors.append(angle_difference(axis.angle, true))
    assert np.median(errors) <= 1.5
    assert np.percentile(errors, 90) <= 5
    assert max(errors) <= 15


@pytest.mark.parametrize("angle", [0.0, 20.0, -30.0, 70.0, 90.0])
def test_a_partial_mask_is_made_whole_by_the_tight_box(angle):
    # A 120 x 36 body; the mask saw only half of it.
    c, s = abs(math.cos(math.radians(angle))), abs(math.sin(math.radians(angle)))
    size = (120 * c + 36 * s, 120 * s + 36 * c)
    assert box_size(size, angle, 60.0, 18.0) == pytest.approx((120.0, 36.0))


def test_near_a_diagonal_the_mask_width_is_kept():
    size = ((120 + 36) / math.sqrt(2), (120 + 36) / math.sqrt(2))
    assert box_size(size, 45.0, 100.0, 36.0) == pytest.approx((120.0, 36.0))
    # The mask's own length wins when it is longer than the box suggests.
    assert box_size(size, 45.0, 130.0, 36.0) == pytest.approx((130.0, 36.0))


def test_crop_pixels_come_from_where_the_transform_points():
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (30, 40, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    size = (10, 6)
    matrix = crop_matrix((20.0, 15.0), 90.0, size)
    crop = image.transform(
        size,
        Image.Transform.AFFINE,
        tuple(matrix[:2].ravel()),
        Image.Resampling.NEAREST,
    )
    transform = CropTransform(tuple(matrix.ravel()))
    got = np.asarray(crop)
    for v in range(size[1]):
        for u in range(size[0]):
            x, y = transform.to_image([(u + 0.5, v + 0.5)])[0]
            assert (got[v, u] == pixels[math.floor(y), math.floor(x)]).all()


def test_the_transform_goes_both_ways_and_keeps_distances():
    transform = CropTransform(tuple(crop_matrix((50.0, 40.0), 33.0, (80, 20)).ravel()))
    points = np.array([[0.0, 0.0], [80.0, 20.0], [12.5, 7.25]])
    assert transform.to_crop(transform.to_image(points)) == pytest.approx(points)
    corners = transform.box_to_image((10.0, 5.0, 40.0, 15.0))
    sides = np.hypot(*(np.roll(corners, -1, axis=0) - corners).T)
    assert sides == pytest.approx([30.0, 10.0, 30.0, 10.0])
    assert transform.to_image([(40.0, 10.0)])[0] == pytest.approx((50.0, 40.0))


@pytest.mark.parametrize(
    ("size", "box", "angle"),
    [
        ((200, 100), (40.0, 30.0, 160.0, 70.0), 0.0),
        ((100, 200), (30.0, 40.0, 70.0, 160.0), 90.0),
    ],
)
def test_a_plain_photo_falls_back_to_the_boxs_longer_side(size, box, angle):
    crop = level_crop(Image.new("RGB", size, BODY), box)
    assert crop.axis.source == "box"
    assert crop.axis.angle == angle
    assert crop.axis.length == 120
    assert crop.axis.width == 40
    assert crop.body_length == 120


def test_faint_noise_is_not_taken_for_a_body():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 1.5, (100, 200, 3)) + BODY
    image = Image.fromarray(np.clip(noise, 0, 255).astype(np.uint8))
    assert estimate_axis(image, (40.0, 30.0, 160.0, 70.0)).source == "box"


def test_a_thin_line_alone_is_wiped_out_like_a_lead():
    image = Image.new("RGB", (200, 160), GROUND)
    ImageDraw.Draw(image).line([(50, 50), (150, 110)], fill=LEAD, width=1)
    axis = estimate_axis(image, (50.0, 50.0, 150.0, 110.0))
    assert axis.source == "box"
    assert axis.angle == 0.0


def test_a_round_blob_shows_no_direction():
    image = Image.new("RGB", (200, 200), GROUND)
    ImageDraw.Draw(image).ellipse((60, 60, 140, 140), fill=BODY)
    axis = estimate_axis(image, (55.0, 50.0, 145.0, 150.0))
    assert axis.source == "box"
    assert axis.angle == 90.0  # the box is taller than wide


def test_a_box_that_fills_the_photo_has_no_ring_to_learn_from():
    image, _, _, _ = drawn_resistor(45, size=(240, 200))
    axis = estimate_axis(image, (0.0, 0.0, 240.0, 200.0))
    assert axis.source == "box"


def test_crop_pixels_outside_the_photo_are_grey():
    # The body starts 2 px from the photo's left edge; the crop's margin
    # reaches past it.
    image, box, _, _ = drawn_resistor(0, size=(150, 200), center=(62, 100), length=120)
    crop = level_crop(image, box)
    assert crop.transform.to_image([(0.5, 0.0)])[0][0] < 0
    assert crop.image.getpixel((0, crop.image.height // 2)) == FILL


@pytest.mark.parametrize("mode", ["RGBA", "L"])
def test_other_image_modes_are_read_as_rgb(mode):
    image, box, _, _ = drawn_resistor(30)
    crop = level_crop(image.convert(mode), box)
    assert crop.image.mode == "RGB"
    assert angle_difference(crop.axis.angle, 30) <= 3


def test_boxes_are_clipped_to_the_photo():
    assert checked_box((-5.0, 2.0, 50.0, 300.0), (100, 80)) == (0.0, 2.0, 50.0, 80.0)


@pytest.mark.parametrize(
    "box",
    [(10.0, 10.0, 10.5, 40.0), (120.0, 10.0, 150.0, 40.0), (math.nan, 0.0, 5.0, 5.0)],
)
def test_bad_boxes_are_refused(box):
    with pytest.raises(ValueError, match="box"):
        level_crop(Image.new("RGB", (100, 80)), box)


def test_otsu_splits_two_groups_and_needs_two():
    values = np.concatenate([np.full(50, 2.0), np.full(30, 20.0)])
    threshold = otsu_threshold(values)
    assert threshold is not None
    assert 2.0 < threshold <= 20.0
    assert otsu_threshold(np.full(10, 3.0)) is None
