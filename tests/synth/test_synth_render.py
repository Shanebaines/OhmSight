"""Tests for the synthetic renderer: resistor, backgrounds and whole images."""

import colorsys
import io
import math
from itertools import pairwise

import numpy as np
import pytest
from PIL import Image

from ohmsight.decode import Color, ObservedBand, Orientation, decode
from ohmsight.splits import is_synthetic
from ohmsight.synth import SynthConfig, render_sample, synthetic_id
from ohmsight.synth.background import PROCEDURAL, background, fractal_noise
from ohmsight.synth.resistor import (
    PAINT,
    PAINT_HUE_JITTER,
    Body,
    Light,
    band_layout,
    jitter,
    lead_path,
    lead_paths,
    paint_body,
    random_body,
)
from ohmsight.synth.scene import apply, cast_gains, homography, kelvin_rgb

# Small images keep the tests fast; every setting else is the default.
SMALL = SynthConfig(image_size=(160, 120))
NO_PHOTOS = (("solid", 1.0), ("noise", 1.0), ("grid", 1.0), ("wood", 1.0))


def rng(seed=0):
    return np.random.default_rng(seed)


def crop_png(sample):
    buffer = io.BytesIO()
    sample.band_crop.save(buffer, format="PNG")
    return buffer.getvalue()


def observed(sample):
    """The rendered ground-truth bands as the decoder takes them: one color each,
    and the gap before each band measured between its box and the previous one."""
    bands = []
    for number, (box, color) in enumerate(
        zip(sample.band_boxes, sample.crop_colors, strict=True)
    ):
        gap = None if number == 0 else box.left - sample.band_boxes[number - 1].right
        bands.append(ObservedBand({color: 1.0}, gap))
    return bands


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "datasets-0123456789ab.jpg"
    pixels = rng().integers(0, 255, (300, 400, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path, quality=90)
    return path


# --- Whole images -----------------------------------------------------------------


def test_the_same_seed_gives_the_same_image_and_labels():
    first, second = render_sample(SMALL, 5), render_sample(SMALL, 5)
    assert first.jpeg == second.jpeg
    assert crop_png(first) == crop_png(second)
    assert first.resistor_box == second.resistor_box
    assert first.band_boxes == second.band_boxes
    assert first.value == second.value
    assert first.facts == second.facts


def test_another_seed_or_index_gives_another_image():
    base = render_sample(SMALL, 5)
    assert (
        render_sample(SynthConfig(image_size=(160, 120), seed=1), 5).jpeg != base.jpeg
    )
    assert render_sample(SMALL, 6).jpeg != base.jpeg


def test_an_image_does_not_depend_on_the_count():
    assert (
        render_sample(SMALL, 3).jpeg
        == render_sample(SynthConfig(image_size=(160, 120), count=10_000), 3).jpeg
    )


def test_label_boxes_lie_inside_the_image():
    for index in range(40):
        sample = render_sample(SMALL, index)
        width, height = sample.size
        with Image.open(io.BytesIO(sample.jpeg)) as image:
            assert image.size == (width, height) == (160, 120)
            assert image.format == "JPEG"
        box = sample.resistor_box
        assert 0 <= box.left < box.right <= width
        assert 0 <= box.top < box.bottom <= height
        assert box.right - box.left >= 1 and box.bottom - box.top >= 1
        crop = sample.band_crop
        assert len(sample.band_boxes) == len(sample.value.bands)
        for left_box, right_box in pairwise(sample.band_boxes):
            assert left_box.right < right_box.left  # left to right, apart
        for band in sample.band_boxes:
            assert 0 <= band.left < band.right <= crop.width
            assert 0 <= band.top < band.bottom <= crop.height


def test_decoding_the_rendered_ground_truth_bands_returns_the_value():
    orientations = set()
    for index in range(60):
        sample = render_sample(SMALL, index)
        result = decode(observed(sample))
        assert (result.ohms, result.tolerance) == (
            sample.value.ohms,
            sample.value.tolerance,
        ), sample.image_id
        assert result.orientation is sample.crop_orientation
        assert result.bands == sample.value.bands
        assert not result.unsure
        orientations.add(sample.crop_orientation)
    assert orientations == {Orientation.FORWARD, Orientation.REVERSED}


@pytest.mark.parametrize(
    ("degrees", "orientation"),
    [(0, Orientation.FORWARD), (180, Orientation.REVERSED)],
)
def test_the_band_crop_is_level_and_turned_by_the_resistor_direction(
    degrees, orientation
):
    config = SynthConfig(image_size=(160, 120), rotation=(degrees, degrees))
    sample = render_sample(config, 0)
    assert sample.crop_orientation is orientation
    expected = sample.value.bands
    if orientation is Orientation.REVERSED:
        expected = expected[::-1]
    assert sample.crop_colors == expected
    assert decode(observed(sample)).ohms == sample.value.ohms


def test_crop_to_image_is_the_matrix_the_band_crop_was_cut_with():
    for index in range(10):
        sample = render_sample(SMALL, index)
        matrix = np.array(sample.crop_to_image).reshape(3, 3)
        assert matrix[2, 2] == 1.0
        with Image.open(io.BytesIO(sample.jpeg)) as decoded:
            again = decoded.convert("RGB").transform(
                sample.band_crop.size,
                Image.Transform.PERSPECTIVE,
                tuple(matrix.ravel()[:8]),
                Image.Resampling.BICUBIC,
            )
        assert again.tobytes() == sample.band_crop.tobytes()
        box = sample.resistor_box
        for band in sample.band_boxes:
            center = np.array(
                [[(band.left + band.right) / 2, (band.top + band.bottom) / 2]]
            )
            x, y = apply(matrix, center)[0]
            assert box.left <= x <= box.right, sample.image_id
            assert box.top <= y <= box.bottom, sample.image_id


def test_ids_name_synthetic_images():
    assert synthetic_id(0, 42) == "synthetic-0-000042"
    assert render_sample(SMALL, 42).image_id == "synthetic-0-000042"
    assert is_synthetic(synthetic_id(7, 0))


def test_facts_describe_the_image():
    sample = render_sample(SMALL, 0)
    facts = sample.facts
    assert facts["series"] == sample.value.series.value
    assert facts["background"] in {"solid", "noise", "grid", "wood"}
    assert facts["background_image"] == ""
    assert 2700 <= int(facts["color_temperature"]) <= 7500
    assert 50 <= int(facts["jpeg_quality"]) <= 95
    assert 0 <= float(facts["rotation"]) < 360


def test_a_photo_background_crops_one_of_the_photos(photo):
    config = SynthConfig(image_size=(160, 120), backgrounds=(("photo", 1.0),))
    sample = render_sample(config, 0, [photo])
    assert sample.facts["background"] == "photo"
    assert sample.facts["background_image"] == "datasets-0123456789ab"


def test_without_photos_the_photo_background_is_skipped():
    config = SynthConfig(
        image_size=(160, 120), backgrounds=(("photo", 9.0), ("wood", 1.0))
    )
    for index in range(5):
        assert render_sample(config, index).facts["background"] == "wood"


def test_only_photo_backgrounds_and_no_photos_is_an_error():
    config = SynthConfig(image_size=(160, 120), backgrounds=(("photo", 1.0),))
    with pytest.raises(ValueError, match="only photo backgrounds have weight"):
        render_sample(config, 0)


# --- Resistor ---------------------------------------------------------------------


def test_paint_jitter_keeps_the_hue_within_the_projects_limit():
    assert PAINT_HUE_JITTER == 0.01
    generator = rng()
    for color in (Color.RED, Color.ORANGE, Color.YELLOW, Color.GREEN, Color.BLUE):
        hue = colorsys.rgb_to_hsv(*(c / 255 for c in PAINT[color]))[0]
        for _ in range(50):
            varied = jitter(
                PAINT[color], generator, PAINT_HUE_JITTER, (0.88, 1.08), (0.88, 1.08)
            )
            change = abs(colorsys.rgb_to_hsv(*varied)[0] - hue)
            assert min(change, 1 - change) <= PAINT_HUE_JITTER + 1e-9
            assert np.all((varied >= 0) & (varied <= 1))


def test_the_body_is_a_dog_bone_closed_at_both_ends():
    body = Body(length=100, radius=10, waist=0.85, cap=0.2, dome=6)
    r = body.radius_at(np.array([-1.0, 0.0, 3.0, 10.0, 50.0, 90.0, 100.0, 101.0]))
    assert r[0] == r[1] == r[-2] == r[-1] == 0
    assert 0 < r[2] < 10
    assert r[3] == pytest.approx(10)  # on the cap
    assert r[4] == pytest.approx(8.5)  # the waist
    assert r[5] == pytest.approx(10)
    outline = body.outline()
    assert outline[:, 0].min() == 0 and outline[:, 0].max() == 100
    assert outline[:, 1].min() == pytest.approx(-10) and outline[
        :, 1
    ].max() == pytest.approx(10)


@pytest.mark.parametrize("band_count", [4, 5])
def test_bands_sit_on_the_body_with_a_wider_gap_before_the_tolerance_band(band_count):
    for seed in range(50):
        bands = band_layout(rng(seed), band_count, 200.0)
        assert len(bands) == band_count
        assert bands[0][0] >= 0.1 * 200
        assert bands[-1][1] <= 0.92 * 200 + 1e-9
        widths = [end - start for start, end in bands]
        gaps = [b[0] - a[1] for a, b in pairwise(bands)]
        assert all(width > 0 for width in widths)
        # 1.8 to 3 times the digit gaps, which vary by 6%: always over the
        # decoder's 1.5, so the decoder can tell the ends apart.
        assert gaps[-1] > 1.6 * max(gaps[:-1])
        assert max(widths) / min(widths) < 1.15


def test_the_light_turns_with_the_frame():
    light = Light(1.0, 0.0, 0.0)
    turned = light.rotated(90)
    assert turned.x == pytest.approx(0) and turned.y == pytest.approx(-1)
    assert turned.z == 0


def test_the_painted_body_is_opaque_inside_and_shows_the_band_colors():
    generator = rng()
    body = random_body(generator, 120.0)
    bands = ((30.0, 40.0), (60.0, 70.0))
    sprite = paint_body(
        generator, body, bands, (Color.BLACK, Color.WHITE), "tan", Light(0, 0, 1)
    )
    left, top = sprite.origin
    assert sprite.alpha[round(-top), round(60 - left)] == 1  # on the axis
    assert sprite.alpha[0, 0] == 0
    inside = sprite.alpha == 1

    def band_mean(start, end):
        columns = slice(round(start - left) + 1, round(end - left) - 1)
        return sprite.color[:, columns][inside[:, columns]].mean()

    # The glossy highlight brightens a stripe of every band, black too, so
    # compare the bands over the body's whole height.
    assert band_mean(30, 40) < 0.3 < 0.6 < band_mean(60, 70)
    assert np.all(sprite.color <= sprite.alpha[:, :, None] + 1e-9)  # premultiplied


@pytest.mark.parametrize(
    ("shape", "low", "high"),
    [("straight", 0, 4), ("bent", 70, 100), ("curved", 15, 50)],
)
def test_lead_shapes_turn_by_their_angle(shape, low, high):
    for seed in range(20):
        path = lead_path(rng(seed), shape, (0.0, 0.0), 0.0, 300.0, 1.0)
        assert path[0].tolist() == [0.0, 0.0]
        steps = np.diff(path, axis=0)
        assert np.allclose(np.hypot(*steps.T), 300 / 100)  # 3 px apart, 300 px long
        end = math.degrees(math.atan2(*steps[-1][::-1]))
        assert low - 1e-6 <= abs(end) <= high + 1e-6


def test_bent_leads_bend_to_the_same_side():
    body = Body(length=100, radius=10, waist=0.85, cap=0.2, dome=6)
    for seed in range(10):
        first, second = lead_paths(rng(seed), "bent", body)
        assert first[0, 0] < second[0, 0]
        # Both wire ends are on the same side of the body's axis.
        assert np.sign(first[-1, 1]) == np.sign(second[-1, 1]) != 0


# --- Backgrounds and camera ------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(PROCEDURAL))
def test_procedural_backgrounds_fill_the_image(kind):
    image, photo_id = background(kind, rng(), 64, 48, [])
    assert image.shape == (48, 64, 3)
    assert image.min() >= 0 and image.max() <= 1
    assert photo_id == ""
    assert image.std() > 0 or kind == "solid"


def test_a_photo_background_has_the_image_size(photo):
    image, photo_id = background("photo", rng(), 64, 48, [photo])
    assert image.shape == (48, 64, 3)
    assert photo_id == photo.stem


def test_fractal_noise_spans_zero_to_one():
    noise = fractal_noise(rng(), 50, 30, 4)
    assert noise.shape == (30, 50)
    assert noise.min() == 0 and noise.max() == pytest.approx(1)


def test_color_temperature_sets_the_cast():
    assert kelvin_rgb(6600) == pytest.approx([1, 1, 1], abs=0.01)
    warm, cool = kelvin_rgb(2700), kelvin_rgb(9000)
    assert warm[0] > warm[1] > warm[2]
    assert cool[2] > cool[1] > cool[0]
    assert cast_gains(2700, 0) == pytest.approx([1, 1, 1])
    gains = cast_gains(2700, 1)
    assert gains[0] > 1 > gains[2]
    assert gains @ [0.2126, 0.7152, 0.0722] == pytest.approx(1)  # same brightness


def test_homography_maps_the_four_points():
    source = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    target = np.array([[1, 1], [9, 0], [10, 9], [0, 10]], dtype=float)
    assert apply(homography(source, target), source) == pytest.approx(target)
