"""Tests for ohmsight.pipeline with stand-in models on drawn photos.

The stand-ins find what the test drew. The detector returns the drawn body's
box, scaled to the image it is shown. The band localizer returns boxes where
the drawn bands lie on the level crop. The color classifier names the color
nearest the middle of each band crop. So the geometry runs for real: EXIF
orientation, shrinking, the level crop, the band crops, and the mapping back
to the photo. Only the learned parts are stood in for.
test_pipeline_models.py runs the exported models on the fixture photos.
"""

import io
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from decimal import Decimal

import numpy as np
import pytest
from PIL import Image, ImageDraw

import ohmsight.paths
from ohmsight import pipeline as pl
from ohmsight.color import CLASSES
from ohmsight.color.whitebalance import NO_GAINS, gray_world_gains
from ohmsight.decode import Color
from ohmsight.runtime import onnx_models as om
from ohmsight.synth.resistor import band_layout
from ohmsight.vision.crop import MARGIN

GROUND = (60, 90, 70)  # dark green
BODY = (215, 185, 140)  # tan
RGB = {
    Color.BLACK: (20, 20, 20),
    Color.BROWN: (110, 60, 20),
    Color.RED: (200, 30, 30),
    Color.ORANGE: (240, 130, 20),
    Color.YELLOW: (235, 210, 40),
    Color.GREEN: (40, 150, 60),
    Color.BLUE: (40, 80, 200),
    Color.VIOLET: (140, 60, 170),
    Color.GREY: (128, 128, 128),
    Color.WHITE: (245, 245, 245),
    Color.GOLD: (200, 160, 60),
    Color.SILVER: (190, 190, 200),
}
# Where the bands lie along the body, as shares of its length, from the end
# drawn first. The last band is set apart, as a tolerance band is.
SPANS = ((0.15, 0.23), (0.30, 0.38), (0.45, 0.53), (0.75, 0.83))
GAPS = (0.07, 0.07, 0.22)
YVRG = (Color.YELLOW, Color.VIOLET, Color.RED, Color.GOLD)  # 4.7 kΩ ±5%


def resistor_photo(
    size=(400, 240),
    center=(200.0, 120.0),
    length=200.0,
    width=50.0,
    angle=0.0,
    colors=YVRG,
    spans=SPANS,
):
    """A tan body with bands on dark green; returns the photo and the body's box."""
    image = Image.new("RGB", size, GROUND)
    draw = ImageDraw.Draw(image)
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))

    def quad(start, end):
        points = []
        for along, across in ((start, -0.5), (end, -0.5), (end, 0.5), (start, 0.5)):
            x, y = (along - 0.5) * length, across * width
            points.append(
                (center[0] + x * cos - y * sin, center[1] + x * sin + y * cos)
            )
        return points

    body = quad(0.0, 1.0)
    draw.polygon(body, fill=BODY)
    for color, (start, end) in zip(colors, spans, strict=True):
        draw.polygon(quad(start, end), fill=RGB[color])
    xs, ys = zip(*body, strict=True)
    return image, (min(xs), min(ys), max(xs), max(ys))


class FakeDetector:
    """Finds fixed boxes, kept as shares of the photo's size."""

    def __init__(self, found, size):
        width, height = size
        self.shares = [
            np.array(box) / [width, height, width, height] for box, _ in found
        ]
        self.scores = [score for _, score in found]
        self.shapes = []

    def predict(self, image):
        self.shapes.append(image.shape)
        height, width = image.shape[:2]
        boxes = np.array([s * [width, height, width, height] for s in self.shares])
        return boxes.reshape(-1, 4), np.array(self.scores, dtype=float)


class FakeBands:
    """Boxes where the drawn bands lie on the level crop.

    The level crop has the body in its middle and MARGIN[0] of its length on
    each side, so share s of the body is at
    x = width / 2 + (s - 0.5) * width / (1 + 2 MARGIN[0]).
    """

    def __init__(self, spans=SPANS, scores=None, reverse=False):
        self.spans = [(1 - b, 1 - a) for a, b in spans] if reverse else list(spans)
        self.scores = [0.9] * len(spans) if scores is None else list(scores)

    def predict(self, image):
        width, height = image.size
        length = width / (1 + 2 * MARGIN[0])
        boxes = [
            (
                width / 2 + (a - 0.5) * length,
                0.3 * height,
                width / 2 + (b - 0.5) * length,
                0.7 * height,
            )
            for a, b in self.spans
        ]
        return np.array(boxes, dtype=float).reshape(-1, 4), np.array(self.scores)


def one_hot(color, p=0.9):
    row = np.full(len(CLASSES), (1 - p) / (len(CLASSES) - 1))
    row[CLASSES.index(color)] = p
    return row


class PaletteColor:
    """Names the color nearest the middle pixel of each band crop."""

    def __init__(self, white_balance="none", p=0.9):
        self.white_balance = white_balance
        self.p = p
        self.calls = []

    def probabilities(self, crops, gains):
        self.calls.append(([crop.size for crop in crops], gains))
        rows = []
        for crop in crops:
            middle = np.asarray(crop.convert("RGB"), dtype=float)[
                crop.height // 2, crop.width // 2
            ]
            nearest = min(CLASSES, key=lambda c: float(((middle - RGB[c]) ** 2).sum()))
            rows.append(one_hot(nearest, self.p))
        return np.array(rows).reshape(-1, len(CLASSES))


class ScriptedColor:
    """Gives fixed probabilities, whatever the crops show."""

    white_balance = "none"

    def __init__(self, rows):
        self.rows = np.array(rows, dtype=float)

    def probabilities(self, crops, gains):
        return self.rows[: len(crops)]


def pipeline_for(
    image,
    box,
    *,
    score=0.9,
    extras=(),
    bands=None,
    color=None,
    settings=None,
):
    return pl.OhmSightPipeline(
        FakeDetector([(box, score), *extras], image.size),
        bands or FakeBands(),
        color or PaletteColor(),
        settings or pl.PipelineSettings(),
    )


def assert_on_bands(result, image):
    """Each band's middle, mapped back to the photo, is on its drawn color."""
    pixels = np.asarray(image.convert("RGB"))
    for band in result.bands:
        x, y = band.center
        assert tuple(pixels[int(y), int(x)]) == RGB[band.color]


# --- A whole read ---------------------------------------------------------------------


def test_a_photo_is_read_from_end_to_end():
    image, box = resistor_photo()
    extra = ((10.0, 10.0, 40.0, 30.0), 0.5)
    pipeline = pipeline_for(image, box, extras=[extra])
    result = pipeline.predict(image)

    assert result.ok
    assert result.failure is None
    assert result.message == result.decoded.text == "4.7 kΩ ±5%"
    assert result.decoded.ohms == Decimal(4700)
    assert result.decoded.tolerance == Decimal(5)
    assert result.decoded.orientation == "forward"
    assert [step.color for step in result.decoded.steps] == list(YVRG)
    assert result.image_size == (400, 240)
    assert result.box == pytest.approx(box)
    assert result.detection_confidence == 0.9
    assert result.rotation == pytest.approx(0.0, abs=1.0)
    assert len(result.extras) == 1
    assert result.extras[0].box == pytest.approx(extra[0])
    assert result.extras[0].confidence == 0.5

    assert [band.color for band in result.bands] == list(YVRG)
    for band in result.bands:
        assert band.probabilities[band.color] == pytest.approx(0.9)
        assert sum(band.probabilities.values()) == pytest.approx(1.0)
        assert band.score == 0.9
        for x, y in band.corners:
            assert box[0] <= x <= box[2]
            assert box[1] <= y <= box[3]
    assert result.bands[0].gap is None
    assert [band.gap for band in result.bands[1:]] == pytest.approx(GAPS, abs=0.02)
    assert_on_bands(result, image)

    confidence = result.confidence
    assert confidence.detector == 0.9
    assert confidence.bands == pytest.approx(0.9)
    assert confidence.decoder == result.decoded.confidence
    assert confidence.overall == pytest.approx(
        0.9**0.25 * 0.9**0.25 * confidence.decoder**0.5
    )

    assert set(result.timings) == {*pl.STAGES, "total"}
    assert all(ms >= 0 for ms in result.timings.values())
    assert result.timings["total"] >= sum(result.timings[s] for s in pl.STAGES)


@pytest.mark.parametrize(
    ("angle", "reverse"),
    [(30.0, False), (-60.0, False), (90.0, False), (120.0, True), (180.0, True)],
)
def test_a_turned_resistor_is_turned_level_and_read(angle, reverse):
    image, box = resistor_photo(size=(360, 360), center=(180.0, 180.0), angle=angle)
    pipeline = pipeline_for(image, box, bands=FakeBands(reverse=reverse))
    result = pipeline.predict(image)
    assert result.decoded.text == "4.7 kΩ ±5%"
    expected = angle - 180 if reverse else angle
    assert result.rotation == pytest.approx(expected, abs=2.0)
    assert result.decoded.orientation == ("reversed" if reverse else "forward")
    colors = [band.color for band in result.bands]
    assert colors == (list(YVRG)[::-1] if reverse else list(YVRG))
    assert_on_bands(result, image)


def test_the_input_is_left_unchanged_and_the_pipeline_cannot_change():
    image, box = resistor_photo()
    before = image.tobytes()
    pipeline = pipeline_for(image, box)
    pipeline.predict(image)
    assert image.tobytes() == before
    with pytest.raises(FrozenInstanceError):
        pipeline.settings = pl.PipelineSettings(min_confidence=0.0)


def test_one_pipeline_serves_many_threads():
    values = [
        (YVRG, "4.7 kΩ ±5%"),
        ((Color.BROWN, Color.BLACK, Color.RED, Color.GOLD), "1 kΩ ±5%"),
        ((Color.RED, Color.RED, Color.ORANGE, Color.GOLD), "22 kΩ ±5%"),
        ((Color.GREEN, Color.BLUE, Color.BROWN, Color.GOLD), "560 Ω ±5%"),
    ]
    photos = []
    for colors, _ in values:
        image, box = resistor_photo(colors=colors)
        photos.append(image)
    pipeline = pipeline_for(photos[0], box)  # the same body in every photo
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(pipeline.predict, photos * 10))
    assert [r.decoded.text for r in results] == [text for _, text in values] * 10


# --- Preparing the image --------------------------------------------------------------


def test_a_large_photo_is_shrunk_and_coordinates_come_back_full_size():
    image, box = resistor_photo(
        size=(4000, 2400), center=(2000.0, 1200.0), length=2000.0, width=500.0
    )
    pipeline = pipeline_for(image, box, settings=pl.PipelineSettings(max_side=800))
    result = pipeline.predict(image)
    assert pipeline.detector.shapes == [(480, 800, 3)]
    assert result.image_size == (4000, 2400)
    assert result.decoded.text == "4.7 kΩ ±5%"
    assert result.box == pytest.approx(box, abs=1.0)
    assert_on_bands(result, image)


def test_photos_above_max_side_are_shrunk_by_default():
    prepared = pl.prepare(Image.new("RGB", (8192, 100), (10, 20, 30)))
    assert prepared.image.size == (4096, 50)
    assert prepared.size == (8192, 100)
    assert prepared.to_photo([(4096, 50)]).tolist() == [[8192.0, 100.0]]
    assert not prepared.gray


@pytest.mark.parametrize(
    ("orientation", "stored"),
    [
        (3, Image.Transpose.ROTATE_180),
        (6, Image.Transpose.ROTATE_90),
        (8, Image.Transpose.ROTATE_270),
    ],
)
def test_the_exif_orientation_is_applied(orientation, stored):
    upright, box = resistor_photo()
    exif = Image.Exif()
    exif[0x0112] = orientation  # Orientation
    buffer = io.BytesIO()
    upright.transpose(stored).save(buffer, "PNG", exif=exif)
    photo = Image.open(buffer)

    pipeline = pipeline_for(upright, box)
    result = pipeline.predict(photo)
    assert pipeline.detector.shapes == [(240, 400, 3)]
    assert result.image_size == (400, 240)
    assert result.box == pytest.approx(box)
    assert result.decoded.text == "4.7 kΩ ±5%"
    assert photo.getexif()[0x0112] == orientation  # the input is unchanged


def test_transparent_pixels_are_laid_onto_white():
    rgba = Image.new("RGBA", (3, 1), (255, 0, 255, 0))
    rgba.putpixel((0, 0), (10, 20, 30, 255))
    rgba.putpixel((1, 0), (0, 0, 0, 128))
    pixels = pl.prepare(rgba).pixels
    assert pixels[0, 0].tolist() == [10, 20, 30]
    assert pixels[0, 1].tolist() == [127, 127, 127]
    assert pixels[0, 2].tolist() == [255, 255, 255]


def test_a_palette_with_a_transparent_color_is_laid_onto_white():
    palette = Image.new("P", (2, 1), 0)
    palette.putpalette([255, 0, 255, 10, 20, 30])
    palette.putpixel((1, 0), 1)
    palette.info["transparency"] = 0
    assert pl.prepare(palette).pixels.tolist() == [[[255, 255, 255], [10, 20, 30]]]


@pytest.mark.parametrize("mode", ["RGBA", "PA", "CMYK", "YCbCr"])
def test_other_color_modes_are_read(mode):
    image, box = resistor_photo()
    converted = (
        image.convert("RGBA").convert(mode) if mode == "PA" else image.convert(mode)
    )
    result = pipeline_for(image, box).predict(converted)
    assert result.decoded.text == "4.7 kΩ ±5%"


def test_arrays_are_read_like_images():
    image, box = resistor_photo()
    rgb = np.asarray(image)
    rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, dtype=np.uint8)])
    fortran = np.asfortranarray(rgb)  # not C-contiguous
    assert not fortran.flags.c_contiguous
    for array in (rgb, rgba, fortran):
        assert pipeline_for(image, box).predict(array).decoded.text == "4.7 kΩ ±5%"


@pytest.mark.parametrize(
    ("array", "message"),
    [
        (np.zeros((4, 4, 3), dtype=np.float32), "must be uint8"),
        (np.zeros((4, 4, 2), dtype=np.uint8), r"shape \(height, width\)"),
        (np.zeros((4,), dtype=np.uint8), r"shape \(height, width\)"),
        (np.zeros((0, 4, 3), dtype=np.uint8), "the image is empty"),
    ],
)
def test_an_unreadable_array_is_refused(array, message):
    with pytest.raises(ValueError, match=message):
        pl.prepare(array)


def test_an_empty_image_is_refused():
    with pytest.raises(ValueError, match="the image is empty: 0 x 0"):
        pl.prepare(Image.new("RGB", (0, 0)))


def test_sixteen_bit_gray_keeps_its_top_eight_bits():
    image = Image.fromarray(np.array([[0, 65535, 32896]], dtype=np.uint16))
    assert image.mode.startswith("I;16")
    prepared = pl.prepare(image)
    assert prepared.pixels[0, :, 0].tolist() == [0, 255, 128]
    assert prepared.gray


# --- Failures -------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["L", "LA", "1", "I", "I;16", "F", "RGB-gray"])
def test_a_photo_without_color_cannot_be_read(mode):
    image, box = resistor_photo()
    gray = image.convert("L")
    converted = gray.convert("RGB") if mode == "RGB-gray" else gray.convert(mode)
    color = PaletteColor()
    result = pipeline_for(image, box, color=color).predict(converted)
    assert result.failure == pl.Failure.NO_COLOR
    assert result.message.startswith("no color in the image")
    assert result.box == pytest.approx(box)  # the resistor was found
    assert result.bands == ()
    assert result.decoded is None
    assert color.calls == []
    assert set(result.timings) == {"prepare", "detect", "total"}


def test_a_gray_array_cannot_be_read():
    image, box = resistor_photo()
    for array in (
        np.asarray(image.convert("L")),
        np.asarray(image.convert("L"))[..., None],
    ):
        result = pipeline_for(image, box).predict(array)
        assert result.failure == pl.Failure.NO_COLOR


def test_a_blank_image_has_no_resistor():
    blank = Image.new("RGB", (640, 480), (128, 128, 128))
    pipeline = pl.OhmSightPipeline(
        FakeDetector([], blank.size), FakeBands(), PaletteColor()
    )
    result = pipeline.predict(blank)
    assert result.failure == pl.Failure.NO_RESISTOR
    assert not result.ok
    assert result.message == "no resistor found: no box scored 0.25 or more"
    assert result.box is None
    assert result.decoded is None
    assert set(result.timings) == {"prepare", "detect", "total"}


@pytest.mark.parametrize(
    "found",
    [
        [((100.0, 95.0, 300.0, 145.0), 0.2)],  # below the threshold
        [((100.0, 95.0, 101.5, 145.0), 0.9)],  # narrower than MIN_BOX_PX
        [((np.nan, 95.0, 300.0, 145.0), 0.9)],  # not finite
    ],
)
def test_boxes_that_cannot_be_a_resistor_are_ignored(found):
    image, _ = resistor_photo()
    pipeline = pl.OhmSightPipeline(
        FakeDetector(found, image.size), FakeBands(), PaletteColor()
    )
    assert pipeline.predict(image).failure == pl.Failure.NO_RESISTOR


def test_a_one_pixel_image_has_no_resistor():
    tiny = Image.new("RGB", (1, 1), (200, 30, 30))
    pipeline = pl.OhmSightPipeline(
        FakeDetector([((0.0, 0.0, 1.0, 1.0), 0.9)], tiny.size),
        FakeBands(),
        PaletteColor(),
    )
    assert pipeline.predict(tiny).failure == pl.Failure.NO_RESISTOR


def test_a_resistor_too_small_to_show_its_bands_is_not_read():
    image, box = resistor_photo(
        size=(40, 24), center=(20.0, 12.0), length=30.0, width=8.0
    )
    color = PaletteColor()
    result = pipeline_for(image, box, color=color).predict(image)
    assert result.failure == pl.Failure.TOO_SMALL
    assert result.message == (
        "resistor too small: its body is 30 px long, reading its bands needs at"
        " least 32"
    )
    assert result.image_size == (40, 24)
    assert result.box == pytest.approx(box)
    assert result.rotation is not None
    assert result.bands == ()
    assert color.calls == []
    assert set(result.timings) == {"prepare", "detect", "crop", "total"}


def test_a_very_small_photo_runs_through_when_allowed():
    image, box = resistor_photo(
        size=(40, 24), center=(20.0, 12.0), length=30.0, width=8.0
    )
    settings = pl.PipelineSettings(min_body_px=0)
    result = pipeline_for(image, box, settings=settings).predict(image)
    assert len(result.bands) == 4
    assert set(result.timings) == {*pl.STAGES, "total"}


def test_the_minimum_body_keeps_the_narrowest_bands_two_pixels_wide():
    # The renderer's band layouts (4 and 5 bands), on a body 1 long: at the
    # minimum length, 95% of its bands are at least 2 pixels wide.
    rng = np.random.default_rng(0)
    shares = [
        end - start
        for count in (4, 5)
        for _ in range(2000)
        for start, end in band_layout(rng, count, 1.0)
    ]
    assert pl.MIN_BODY_PX * np.percentile(shares, 5) >= 2


def test_too_few_bands_are_not_classified():
    image, box = resistor_photo()
    spans = (*SPANS[:2], SPANS[2], (0.6, 0.6))
    bands = FakeBands(spans, scores=[0.9, 0.9, 0.1, 0.9])  # one weak, one without width
    color = PaletteColor()
    result = pipeline_for(image, box, bands=bands, color=color).predict(image)
    assert result.failure == pl.Failure.TOO_FEW_BANDS
    assert result.message == (
        "too few bands: found 2 on the resistor, a reading needs at least 3"
    )
    assert len(result.bands) == 2
    assert all(band.color is None and band.probabilities == {} for band in result.bands)
    assert result.rotation is not None
    assert color.calls == []
    assert "color" not in result.timings


def test_too_many_bands_cannot_be_read():
    image, box = resistor_photo()
    spans = [(0.05 + 0.11 * i, 0.1 + 0.11 * i) for i in range(8)]
    rows = [one_hot(c) for c in CLASSES[:8]]
    result = pipeline_for(
        image, box, bands=FakeBands(spans), color=ScriptedColor(rows)
    ).predict(image)
    assert result.failure == pl.Failure.TOO_MANY_BANDS
    assert result.message == (
        "too many bands: found 8 on the resistor, a reading has at most 6"
    )
    assert len(result.bands) == 8
    assert result.decoded is None
    assert result.confidence is None


def test_bands_with_no_valid_reading():
    image, box = resistor_photo()
    gold = np.zeros(len(CLASSES))
    gold[CLASSES.index(Color.GOLD)] = 1.0
    result = pipeline_for(image, box, color=ScriptedColor([gold] * 4)).predict(image)
    assert result.failure == pl.Failure.NO_VALID_READING
    assert result.message.startswith("no valid reading: no valid reading: in every")
    assert result.decoded is None


def test_a_low_overall_confidence_gives_a_best_guess():
    image, box = resistor_photo()
    settings = pl.PipelineSettings(min_confidence=0.9)
    bands = FakeBands(scores=[0.5] * 4)
    result = pipeline_for(
        image, box, score=0.5, bands=bands, settings=settings
    ).predict(image)
    assert result.failure == pl.Failure.LOW_CONFIDENCE
    assert not result.ok
    assert result.decoded.text == "4.7 kΩ ±5%"
    overall = result.confidence.overall
    assert overall == pytest.approx(0.5**0.5 * result.decoded.confidence**0.5)
    assert result.message == (
        f"low confidence: best guess 4.7 kΩ ±5%; overall confidence {overall:.2f}"
        " is below 0.90"
    )


def test_an_unsure_decoder_gives_a_best_guess():
    image, box = resistor_photo()
    red_or_orange = np.full(len(CLASSES), 0.1 / 10)
    red_or_orange[CLASSES.index(Color.RED)] = 0.45
    red_or_orange[CLASSES.index(Color.ORANGE)] = 0.45
    rows = [
        one_hot(Color.YELLOW),
        one_hot(Color.VIOLET),
        red_or_orange,
        one_hot(Color.GOLD),
    ]
    result = pipeline_for(image, box, color=ScriptedColor(rows)).predict(image)
    assert result.failure == pl.Failure.LOW_CONFIDENCE
    assert result.decoded.unsure
    assert result.confidence.overall >= 0.5  # the decoder alone flags it
    assert result.message == (
        "low confidence: best guess 4.7 kΩ ±5%; the decoder is unsure: 44% for"
        " this value, 44% for 47 kΩ ±5%"
    )


def test_a_dropped_band_does_not_count_in_the_band_quality():
    image, box = resistor_photo()
    spans = (*SPANS[:3], (0.6, 0.65), SPANS[3])
    rows = [
        one_hot(Color.YELLOW),
        one_hot(Color.VIOLET),
        one_hot(Color.RED),
        np.full(len(CLASSES), 1 / len(CLASSES)),
        one_hot(Color.GOLD),
    ]
    bands = FakeBands(spans, scores=[0.9, 0.9, 0.9, 0.3, 0.9])
    result = pipeline_for(image, box, bands=bands, color=ScriptedColor(rows)).predict(
        image
    )
    assert result.decoded.text == "4.7 kΩ ±5%"
    assert result.decoded.dropped_band == 3
    assert result.confidence.bands == pytest.approx(0.9)
    assert len(result.bands) == 5


def test_no_band_is_dropped_unless_allowed():
    image, box = resistor_photo()
    spans = (*SPANS[:3], (0.6, 0.65), SPANS[3])
    rows = [one_hot(c) for c in YVRG[:3]] + [
        np.full(len(CLASSES), 1 / len(CLASSES)),
        one_hot(Color.GOLD),
    ]
    settings = pl.PipelineSettings(allow_drop=False)
    result = pipeline_for(
        image, box, bands=FakeBands(spans), color=ScriptedColor(rows), settings=settings
    ).predict(image)
    assert result.decoded.dropped_band is None
    assert result.decoded.band_count == 5


def test_the_e_series_prior_can_be_left_out():
    image, box = resistor_photo()
    # red red brown gold, the second band 55% brown: 210 Ω is not standard.
    second = np.zeros(len(CLASSES))
    second[CLASSES.index(Color.BROWN)] = 0.55
    second[CLASSES.index(Color.RED)] = 0.45
    rows = [one_hot(Color.RED, 1.0), second, one_hot(Color.BROWN, 1.0)]
    rows.append(one_hot(Color.GOLD, 1.0))

    def read(prior):
        settings = pl.PipelineSettings(e_series_prior=prior)
        color = ScriptedColor(rows)
        return pipeline_for(image, box, color=color, settings=settings).predict(image)

    assert read(True).decoded.text == "220 Ω ±5%"
    assert read(False).decoded.text == "210 Ω ±5%"


# --- The color stage ------------------------------------------------------------------


def test_band_crops_are_64_pixels_square_without_gains():
    image, box = resistor_photo()
    color = PaletteColor()
    pipeline_for(image, box, color=color).predict(image)
    ((sizes, gains),) = color.calls
    assert sizes == [(64, 64)] * 4
    assert gains == NO_GAINS


def test_gray_world_gains_come_from_the_whole_photo():
    image, box = resistor_photo()
    color = PaletteColor(white_balance="gray_world")
    pipeline_for(image, box, color=color).predict(image)
    ((_, gains),) = color.calls
    assert gains == gray_world_gains(np.asarray(image))
    assert gains != NO_GAINS


# --- Parts ----------------------------------------------------------------------------


def test_the_confidence_is_a_weighted_geometric_mean():
    assert pl.compose_confidence(0.8, 0.8, 0.8) == pytest.approx(0.8)
    assert pl.compose_confidence(1.0, 1.0, 0.0) == 0.0
    assert pl.compose_confidence(0.0, 1.0, 1.0) == 0.0
    assert pl.compose_confidence(0.9, 0.6, 0.5) == pytest.approx(
        0.9**0.25 * 0.6**0.25 * 0.5**0.5
    )
    assert pl.DETECTOR_WEIGHT + pl.BANDS_WEIGHT + pl.DECODER_WEIGHT == 1.0


@pytest.mark.parametrize("parts", [(1.1, 1, 1), (1, -0.1, 1), (1, 1, float("nan"))])
def test_the_confidence_parts_must_be_from_0_to_1(parts):
    with pytest.raises(ValueError, match="must be from 0 to 1"):
        pl.compose_confidence(*parts)


def test_band_quality_is_the_geometric_mean_of_the_scores():
    assert pl.band_quality([0.9, 0.9, 0.9]) == pytest.approx(0.9)
    assert pl.band_quality([1.0, 0.25]) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="at least one score"):
        pl.band_quality([])
    with pytest.raises(ValueError, match="band score must be from 0 to 1"):
        pl.band_quality([0.5, 1.5])


def test_detections_are_kept_by_score_size_and_sorted():
    boxes = [(0, 0, 10, 10), (0, 0, 1, 10), (5, 5, 50, 50), (0, 0, 10, 10)]
    found = pl.detections(boxes, [0.5, 0.9, 0.8, 0.5], 0.25)
    assert [(d.box, d.confidence) for d in found] == [
        ((5.0, 5.0, 50.0, 50.0), 0.8),
        ((0.0, 0.0, 10.0, 10.0), 0.5),
        ((0.0, 0.0, 10.0, 10.0), 0.5),
    ]
    assert pl.detections(np.zeros((0, 4)), np.zeros(0), 0.25) == []
    with pytest.raises(ValueError, match="2 boxes but 1 scores"):
        pl.detections(boxes[:2], [0.5], 0.25)


def test_band_boxes_need_a_score_and_an_area():
    boxes, scores = pl.usable_bands(
        [(0, 0, 4, 9), (5, 0, 5, 9), (6, 0, 9, 9), (np.inf, 0, 9, 9)],
        [0.9, 0.9, 0.1, 0.9],
        0.25,
    )
    assert boxes.tolist() == [[0, 0, 4, 9]]
    assert scores.tolist() == [0.9]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"detector_confidence": -0.1}, "detector_confidence must be from 0 to 1"),
        ({"band_confidence": 1.5}, "band_confidence must be from 0 to 1"),
        ({"min_confidence": float("nan")}, "min_confidence must be from 0 to 1"),
        ({"max_side": 0}, "max_side must be a positive whole number"),
        ({"max_side": 1.5}, "max_side must be a positive whole number"),
        ({"max_side": True}, "max_side must be a positive whole number"),
        ({"min_body_px": -1}, "min_body_px must be a number of at least 0"),
        ({"min_body_px": float("nan")}, "min_body_px must be a number of at least 0"),
        ({"min_body_px": float("inf")}, "min_body_px must be a number of at least 0"),
    ],
)
def test_bad_settings_are_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        pl.PipelineSettings(**changes)


# --- Loading the models ---------------------------------------------------------------


class StubSession:
    def run(self, names, feed):  # pragma: no cover - never run here
        raise AssertionError("not run in these tests")


def write_models(folder):
    yolo = {
        "kind": "yolo",
        "version": "run",
        "precision": "float32",
        "input": {"name": "images", "shape": [1, 3, 64, 64]},
        "output": {"name": "output0", "shape": [1, 5, 84]},
        "classes": ["x"],
    }
    color = {
        "kind": "color",
        "version": "run",
        "precision": "float32",
        "input": {"name": "images", "shape": ["batch", 3, 8, 8]},
        "output": {"name": "logits", "shape": ["batch", 12]},
        "classes": [str(c) for c in CLASSES],
        "temperature": 1.5,
        "white_balance": "none",
        "normalize": {"mean": [0.5] * 3, "std": [0.25] * 3},
    }
    models = {
        "detector": {**yolo, "file": "detector.onnx"},
        "bands": {**yolo, "file": "bands.onnx"},
        "color": {**color, "file": "color.onnx"},
    }
    for name, entry in models.items():
        path = folder / entry["file"]
        path.write_bytes(name.encode())
        entry["sha256"] = om.sha256(path)
    record = {"format": om.MANIFEST_FORMAT, "models": models}
    (folder / om.MANIFEST_FILE).write_text(json.dumps(record), encoding="utf-8")


def test_load_opens_each_model_once_with_the_thresholds(tmp_path, monkeypatch):
    write_models(tmp_path)
    opened = []
    monkeypatch.setattr(
        om, "open_session", lambda path: opened.append(path.name) or StubSession()
    )
    settings = pl.PipelineSettings(detector_confidence=0.4, band_confidence=0.3)
    pipeline = pl.OhmSightPipeline.load(tmp_path, settings)
    assert sorted(opened) == ["bands.onnx", "color.onnx", "detector.onnx"]
    assert pipeline.detector.confidence == 0.4
    assert pipeline.bands.confidence == 0.3
    assert pipeline.color.white_balance == "none"
    assert pipeline.settings is settings


def test_load_reads_the_working_folders_models_by_default(tmp_path, monkeypatch):
    write_models(tmp_path)
    monkeypatch.setattr(ohmsight.paths, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(om, "open_session", lambda path: StubSession())
    pipeline = pl.OhmSightPipeline.load()
    assert pipeline.detector.info.path == tmp_path / "detector.onnx"
    assert pipeline.settings == pl.PipelineSettings()


def test_load_says_what_to_do_without_models(tmp_path):
    with pytest.raises(om.ModelError, match="make export-onnx"):
        pl.OhmSightPipeline.load(tmp_path)
