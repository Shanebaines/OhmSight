"""Parity: the exported ONNX models give the outputs of their PyTorch weights.

These tests need what ``make export-onnx`` writes into ``models/``, the
PyTorch weights its manifest names, and the train group (PyTorch,
Ultralytics, ONNX Runtime). Without them they skip and say why. Run them
alone with ``make parity``.

Each model gets 10 fixture inputs from the seeded renderer
(``ohmsight.synth``): 10 photos for the detector, the level crop of each for
the band localizer, and one band crop of each for the color classifier.
Both sides get the same input tensor, so the tests measure what the export
changed:

- **YOLO models.** The raw outputs agree for every anchor: box coordinates
  within ``BOX_PX`` (1 pixel of the image), scores within ``SCORE`` (1e-3).
  And every detection of the whole ONNX pipeline (``YoloModel.predict``:
  letterbox, model, NMS, back to image pixels) is one of PyTorch's
  candidate boxes, within the same tolerances.

  PyTorch computes each output twice, with the same weights: as exported
  and as Ultralytics predicts (Conv and BatchNorm fused), and unfused. The
  two differ only by float32 rounding. Each ONNX value must be within the
  tolerance of the range those two span. With well-conditioned weights they
  agree far more closely than the tolerance, so this is the stated
  tolerance. An under-trained network can amplify rounding beyond it on
  some inputs, and the export cannot be held closer to PyTorch than
  PyTorch is to itself.

  The two lists after NMS are not compared box for box. When overlapping
  candidates score within the tolerance of each other, NMS may keep either,
  so two correct implementations can return different lists, and so can
  one implementation on outputs a millionth apart. Under-trained weights
  have hundreds of scores of exactly 1.0 per image, where this happens
  every time. ``ohmsight.runtime``'s NMS is compared with Ultralytics' and
  torchvision's on tie-free data in test_runtime_onnx_models.py.
- **The color classifier.** Calibrated probabilities agree within
  ``PROBABILITY`` (1e-3). PyTorch's come from ``ColorClassifier`` and its
  temperature, after training's own preprocessing (``load_band`` steps);
  ONNX's from ``ColorModel``, which does its own.
- **color_int8**, if exported: int8 weights are meant to differ a little,
  so probabilities within ``INT8_PROBABILITY`` (0.05), and the same top
  color wherever the float model's top two are further apart than that.

The letterbox against Ultralytics' is in test_runtime_onnx_models.py.
"""

import io
from importlib.util import find_spec

import numpy as np
import pytest
from PIL import Image

from ohmsight.color.calibration import softmax
from ohmsight.color.crops import cut_band
from ohmsight.color.whitebalance import apply_gains, gray_world_gains
from ohmsight.runtime import onnx_models as om
from ohmsight.synth import SynthConfig, render_sample
from ohmsight.train.common import REPO_ROOT
from ohmsight.vision.crop import level_crop

pytestmark = pytest.mark.parity

MODELS_DIR = REPO_ROOT / "models"
FIXTURES = 10
SEED = 2026  # the fixture images' seed
BOX_PX = 1.0  # image pixels
SCORE = 1e-3
PROBABILITY = 1e-3
INT8_PROBABILITY = 0.05


@pytest.fixture(scope="module")
def manifest():
    """The exported models, or a skip that says what is missing."""
    missing = [m for m in ("torch", "ultralytics", "onnxruntime") if not find_spec(m)]
    if missing:
        pytest.skip(
            f"parity needs {', '.join(missing)}: install the train group with"
            " `make setup-train`"
        )
    if not (MODELS_DIR / om.MANIFEST_FILE).is_file():
        pytest.skip(
            f"no exported models in {MODELS_DIR}: train the models, then"
            " `make export-onnx` (parity compares the ONNX files with the PyTorch"
            " weights they came from)"
        )
    return om.read_manifest(MODELS_DIR)


def model(manifest, name):
    """Model ``name`` and its PyTorch weights, or a skip saying which is missing."""
    if name not in manifest:
        pytest.skip(f"{name} was not exported (make export-onnx)")
    info = manifest[name]
    weights = REPO_ROOT / str(info.training.get("weights", ""))
    if not weights.is_file():
        pytest.skip(
            f"the PyTorch weights of {info.path.name}, {weights}, are not here:"
            " parity compares the two"
        )
    return info, weights


@pytest.fixture(scope="module")
def samples():
    config = SynthConfig(seed=SEED)
    return [render_sample(config, index) for index in range(FIXTURES)]


@pytest.fixture(scope="module")
def photos(samples):
    return [Image.open(io.BytesIO(s.jpeg)).convert("RGB") for s in samples]


@pytest.fixture(scope="module")
def level_crops(samples, photos):
    return [
        level_crop(photo, tuple(s.resistor_box)).image
        for s, photo in zip(samples, photos, strict=True)
    ]


@pytest.fixture(scope="module")
def band_crops(samples, photos):
    """One band crop per sample, with its photo's gray-world gains."""
    return [
        (
            cut_band(s.band_crop, s.band_boxes[index % len(s.band_boxes)]),
            gray_world_gains(np.asarray(photo)),
        )
        for index, (s, photo) in enumerate(zip(samples, photos, strict=True))
    ]


# --- YOLO ----------------------------------------------------------------------------


def torch_yolo(weights):
    """The network as exported and as Ultralytics predicts (Conv and BatchNorm
    fused), and the same weights unfused, to measure PyTorch's own noise."""
    from ultralytics.models import YOLO

    from ohmsight.train.yolo import disable_analytics

    disable_analytics()
    fused = YOLO(str(weights)).model.float().fuse(verbose=False).eval()
    return fused, YOLO(str(weights)).model.float().eval()


def torch_raw(network, tensor):
    import torch

    with torch.no_grad():
        output = network(torch.from_numpy(tensor[None]))
    return (output[0] if isinstance(output, list | tuple) else output).numpy()


def beyond(raw, fused, unfused, box):
    """How far ONNX's values fall outside the range of PyTorch's two computations.

    Returns:
        The largest distance for a box coordinate, in image pixels, and for
        a score; 0 where ONNX is inside the range.
    """
    low, high = np.minimum(fused, unfused), np.maximum(fused, unfused)
    outside = np.maximum(low - raw, raw - high).clip(min=0)[0]
    # Coordinates are in input pixels; divided by the scale, in image pixels.
    scale = np.tile([box.resized[0] / box.source[0], box.resized[1] / box.source[1]], 2)
    return float((outside[:4] / scale[:, None]).max()), float(outside[4:].max())


def assert_detections_are_candidates(detections, raw, box, box_px, score):
    """Every detection is one of PyTorch's candidates, within the tolerances.

    ``raw`` is PyTorch's output for the same input; its candidates are the
    anchors whose best score is above the confidence threshold, with their
    boxes mapped to image pixels.
    """
    scores = raw[0, 4:].max(axis=0)
    chosen = scores > om.CONFIDENCE - score
    center, half = raw[0, :2, chosen], raw[0, 2:4, chosen] / 2
    candidates = box.to_source(np.concatenate([center - half, center + half], axis=1))
    for found, found_score in zip(*detections, strict=True):
        close = (np.abs(candidates - found).max(axis=1) <= box_px) & (
            np.abs(scores[chosen] - found_score) <= score
        )
        assert close.any(), f"PyTorch has no candidate like {found}, {found_score:.4f}"


def check_yolo(manifest, name, images):
    _, weights = model(manifest, name)
    fused, unfused = torch_yolo(weights)
    onnx_model = om.YoloModel.load(MODELS_DIR, name)
    for image in images:
        tensor, box = om.letterbox(image, onnx_model.size)
        expected, other = torch_raw(fused, tensor), torch_raw(unfused, tensor)
        raw = onnx_model.raw(tensor[None])
        assert raw.shape == expected.shape
        error_px, error_score = beyond(raw, expected, other, box)
        assert error_px <= BOX_PX, f"boxes differ by {error_px:.3f} px"
        assert error_score <= SCORE, f"scores differ by {error_score:.2e}"
        # The detections: PyTorch's candidates, up to the tolerance plus
        # PyTorch's own spread on this input.
        noise_px, noise_score = beyond(other, expected, expected, box)
        assert_detections_are_candidates(
            onnx_model.predict(image),
            expected,
            box,
            BOX_PX + noise_px,
            SCORE + noise_score,
        )


def test_the_detector_matches_its_pytorch_weights(manifest, photos):
    check_yolo(manifest, "detector", photos)


def test_the_band_localizer_matches_its_pytorch_weights(manifest, level_crops):
    check_yolo(manifest, "bands", level_crops)


# --- Color ---------------------------------------------------------------------------


def torch_probabilities(weights, band_crops):
    """Training's own path: load_band's steps, ColorClassifier, its temperature."""
    from ohmsight.train.color import load_classifier

    classifier = load_classifier(weights, "cpu")
    images = []
    for crop, gains in band_crops:
        pixels = np.asarray(crop.convert("RGB"))
        if pixels.shape[:2] != (classifier.imgsz, classifier.imgsz):
            resized = crop.resize((classifier.imgsz,) * 2, Image.Resampling.BICUBIC)
            pixels = np.asarray(resized)
        balanced = classifier.white_balance == "gray_world"
        images.append(apply_gains(pixels, gains if balanced else (1.0, 1.0, 1.0)))
    assert classifier.calibration is not None
    return softmax(classifier.logits(images), classifier.calibration.temperature)


def onnx_probabilities(name, band_crops):
    color = om.ColorModel.load(MODELS_DIR, name)
    rows = [color.probabilities([crop], gains) for crop, gains in band_crops]
    return np.concatenate(rows)


def test_the_color_classifier_matches_its_pytorch_weights(manifest, band_crops):
    _, weights = model(manifest, "color")
    expected = torch_probabilities(weights, band_crops)
    found = onnx_probabilities("color", band_crops)
    assert found.shape == (FIXTURES, 12)
    assert np.allclose(found.sum(axis=1), 1.0)
    assert np.abs(found - expected).max() <= PROBABILITY


def test_the_int8_color_classifier_stays_close(manifest, band_crops):
    _, weights = model(manifest, "color_int8")
    expected = torch_probabilities(weights, band_crops)
    found = onnx_probabilities("color_int8", band_crops)
    assert np.abs(found - expected).max() <= INT8_PROBABILITY
    top_two = np.sort(expected, axis=1)[:, -2:]
    clear = top_two[:, 1] - top_two[:, 0] > INT8_PROBABILITY
    assert np.array_equal(found.argmax(1)[clear], expected.argmax(1)[clear])
