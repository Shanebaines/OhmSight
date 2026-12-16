"""Smoke test: the exported models, through the pipeline, on the fixture photos.

The fixtures are five small synthetic photos with known values
(tests/fixtures/pipeline/, made by make_fixtures.py there; the models never
saw them). On the three clean ones the pipeline must give the exact value.
On the two hard ones it must never be confidently wrong: either it gives the
right value or it gives a failure reason.

**The detector is stood in for on the fixtures.** It is trained on real
photos only (``synthetic: false`` in configs/detector.yaml), so it does not
find the resistor in a rendered photo. The real photos with known values
cannot be committed (their license is unknown, DATA_LICENSES.md). So the
fixture tests give the pipeline each photo's labelled box, scaled to the
image the detector is shown. Everything after the box runs on the real
models: the level crop, the band localizer, the color classifier and the
decoder. The real detector is tested here where it applies: on a blank
image, a photo without a resistor and a grayscale photo. With real fixture
photos, ``labelled`` can give way to the whole pipeline.

These tests need ONNX Runtime (the train group) and the models that
``make export-onnx`` writes; without them they skip and say why.
"""

import csv
import io
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ohmsight import predict
from ohmsight.paths import MODELS_DIR
from ohmsight.pipeline import Failure, OhmSightPipeline
from ohmsight.runtime import onnx_models as om
from ohmsight.synth.background import background

FIXTURES = Path(__file__).parent / "fixtures" / "pipeline"
FIXTURE_SIZE = (640, 480)
with (FIXTURES / "labels.csv").open(encoding="utf-8", newline="") as file:
    LABELS = list(csv.DictReader(file))
CLEAN = [label for label in LABELS if label["kind"] == "clean"]
HARD = [label for label in LABELS if label["kind"] == "hard"]
STAND_IN_SCORE = 0.9
"""The stand-in detector's score: the detector part of the overall confidence."""


@pytest.fixture(scope="module")
def pipeline():
    """The pipeline on the exported models, or a skip that says what is missing."""
    if find_spec("onnxruntime") is None:
        pytest.skip(
            "the pipeline needs onnxruntime: install it with `make setup-train`"
        )
    if not (MODELS_DIR / om.MANIFEST_FILE).is_file():
        pytest.skip(
            f"no exported models in {MODELS_DIR}: train the models, then"
            " `make export-onnx` (docs/models.md)"
        )
    return OhmSightPipeline.load()


def photo(label):
    with Image.open(FIXTURES / label["file"]) as image:
        image.load()
        return image.copy()


def box_of(label):
    return tuple(float(v) for v in label["box"].split())


class LabelledBox:
    """The detector's stand-in: a fixture's labelled box, scaled to the image."""

    def __init__(self, label):
        width, height = FIXTURE_SIZE
        self.shares = np.array(box_of(label)) / [width, height, width, height]

    def predict(self, image):
        height, width = image.shape[:2]
        box = self.shares * [width, height, width, height]
        return box[None], np.array([STAND_IN_SCORE])


def labelled(pipeline, label):
    """The pipeline with the stand-in detector and the real other models."""
    return OhmSightPipeline(
        LabelledBox(label), pipeline.bands, pipeline.color, pipeline.settings
    )


def iou(a, b):
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def test_the_fixtures_are_the_five_photos_described():
    assert len(CLEAN) == 3
    assert len(HARD) == 2
    for label in LABELS:
        assert photo(label).size == FIXTURE_SIZE


@pytest.mark.parametrize("label", CLEAN, ids=[label["file"] for label in CLEAN])
def test_a_clean_photo_gives_its_exact_value(pipeline, label):
    result = labelled(pipeline, label).predict(photo(label))
    assert result.ok, result.message
    assert result.decoded.text == label["value"]
    assert result.decoded.ohms == Decimal(label["ohms"])
    assert result.decoded.tolerance == Decimal(label["tolerance"])
    assert [str(step.color) for step in result.decoded.steps] == label["bands"].split()
    assert result.box == pytest.approx(box_of(label))


@pytest.mark.parametrize("label", HARD, ids=[label["file"] for label in HARD])
def test_a_hard_photo_is_never_confidently_wrong(pipeline, label):
    result = labelled(pipeline, label).predict(photo(label))
    if result.ok:
        assert result.decoded.text == label["value"]
    else:
        assert result.failure in Failure
        assert result.message


def test_a_blank_image_has_no_resistor(pipeline):
    result = pipeline.predict(Image.new("RGB", (640, 480), (128, 128, 128)))
    assert result.failure == Failure.NO_RESISTOR
    assert result.box is None


def test_a_photo_without_a_resistor_has_no_resistor(pipeline):
    scene, _ = background("wood", np.random.default_rng(7), 640, 480, ())
    image = Image.fromarray((scene * 255).round().astype(np.uint8))
    assert pipeline.predict(image).failure == Failure.NO_RESISTOR


def test_a_grayscale_photo_gives_no_value(pipeline):
    gray = photo(CLEAN[0]).convert("L")
    for reader in (pipeline, labelled(pipeline, CLEAN[0])):
        result = reader.predict(gray)
        assert result.failure in (Failure.NO_COLOR, Failure.NO_RESISTOR)
        assert result.decoded is None
    assert result.failure == Failure.NO_COLOR  # given the box, gray is the reason


def test_an_exif_turned_photo_gives_the_same_value(pipeline):
    label = CLEAN[0]
    exif = Image.Exif()
    exif[0x0112] = 6  # stored turned a quarter turn; shown upright
    buffer = io.BytesIO()
    stored = photo(label).transpose(Image.Transpose.ROTATE_90)
    stored.save(buffer, "JPEG", quality=95, exif=exif)
    result = labelled(pipeline, label).predict(Image.open(buffer))
    assert result.image_size == FIXTURE_SIZE
    assert result.decoded.text == label["value"]


def test_an_rgba_photo_gives_the_same_value(pipeline):
    label = CLEAN[0]
    result = labelled(pipeline, label).predict(photo(label).convert("RGBA"))
    assert result.decoded.text == label["value"]


def test_a_very_large_photo_gives_the_same_value(pipeline):
    label = CLEAN[0]
    large = photo(label).resize((5120, 3840), Image.Resampling.BICUBIC)
    result = labelled(pipeline, label).predict(large)
    assert result.image_size == (5120, 3840)
    assert result.decoded.text == label["value"]
    expected = tuple(v * 8 for v in box_of(label))
    assert iou(result.box, expected) >= 0.95


def test_a_very_small_photo_is_never_confidently_wrong(pipeline):
    label = CLEAN[0]
    small = photo(label).resize((40, 30), Image.Resampling.BOX)
    for reader in (pipeline, labelled(pipeline, label)):
        result = reader.predict(small)
        assert result.image_size == (40, 30)
        assert not result.ok or result.decoded.text == label["value"]
    # Given the box, the body is about 15 px long: too short to show its bands.
    assert result.failure == Failure.TOO_SMALL


def test_a_small_photo_with_a_readable_body_gives_the_same_value(pipeline):
    label = CLEAN[0]
    small = photo(label).resize((160, 120), Image.Resampling.BOX)
    result = labelled(pipeline, label).predict(small)
    assert result.decoded.text == label["value"]


def test_threads_get_the_same_results_as_one_thread(pipeline):
    jobs = [(labelled(pipeline, label), photo(label)) for label in LABELS] * 3
    alone = [reader.predict(image) for reader, image in jobs]
    with ThreadPoolExecutor(max_workers=4) as pool:
        together = list(pool.map(lambda job: job[0].predict(job[1]), jobs))

    def summary(results):
        return [(r.failure, r.decoded and r.decoded.text) for r in results]

    assert summary(together) == summary(alone)


def test_the_command_line_prints_the_decode_steps(pipeline, monkeypatch, capsys):
    label = CLEAN[0]
    monkeypatch.setattr(
        OhmSightPipeline,
        "load",
        staticmethod(lambda folder=None: labelled(pipeline, label)),
    )
    assert predict.main([str(FIXTURES / label["file"])]) == 0
    out = capsys.readouterr().out
    assert f"Value: {label['value']}" in out
    assert "Decode steps (4 bands" in out
