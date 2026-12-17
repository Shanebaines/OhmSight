"""Drawn photos and stand-in models for the service's tests.

The pipeline is the real ``OhmSightPipeline`` with stand-in models, on drawn
photos: a tan resistor body with colored bands on a dark green ground. The
detector finds the tan pixels, the band localizer returns boxes where the
bands were drawn on the level crop, and the color classifier names the color
nearest each band crop's middle. Everything else runs for real.
"""

import io
import threading

import numpy as np
from PIL import Image, ImageDraw

from ohmsight.api.settings import ServiceSettings
from ohmsight.color import CLASSES
from ohmsight.decode import Color
from ohmsight.pipeline import OhmSightPipeline, PipelineSettings
from ohmsight.vision.crop import MARGIN

GROUND = (40, 70, 50)  # dark green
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
SPANS = ((0.15, 0.23), (0.30, 0.38), (0.45, 0.53), (0.75, 0.83))
YVRG = (Color.YELLOW, Color.VIOLET, Color.RED, Color.GOLD)  # 4.7 kΩ ±5%
SIZE = (400, 240)
BODY_BOX = (100, 95, 300, 145)  # left, top, right, bottom

MANIFEST = {
    "format": "ohmsight-models-1",
    "models": {
        "detector": {"file": "detector.onnx", "version": "20261216T171304Z"},
        "bands": {"file": "bands.onnx", "version": "20261216T174328Z"},
        "color": {"file": "color.onnx", "version": "20261216T180645Z"},
    },
}
METRICS = {
    "format": "ohmsight-web-metrics-1",
    "models": [
        {
            "stage": "Resistor detector",
            "file": "detector.onnx",
            "version": "20261216T171304Z",
        },
        {
            "stage": "Band localizer",
            "file": "bands.onnx",
            "version": "20261216T174328Z",
        },
        {
            "stage": "Color classifier",
            "file": "color.onnx",
            "version": "20261216T180645Z",
        },
    ],
    "headline": [],
}


# --- Drawn photos ---------------------------------------------------------------------


def drawn(colors=YVRG, size=SIZE, noise=False):
    """A level tan body with bands on a dark ground (noisy if asked)."""
    if noise:
        rng = np.random.default_rng(0)
        pixels = rng.integers(0, 90, (size[1], size[0], 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
    else:
        image = Image.new("RGB", size, GROUND)
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = BODY_BOX
    draw.rectangle((left, top, right - 1, bottom - 1), fill=BODY)
    length = right - left
    for color, (start, end) in zip(colors, SPANS, strict=True):
        draw.rectangle(
            (left + start * length, top, left + end * length - 1, bottom - 1),
            fill=RGB[color],
        )
    return image


def encoded(image, fmt="JPEG", **options):
    buffer = io.BytesIO()
    if fmt == "JPEG":
        options = {"quality": 95, "subsampling": 0, **options}
    image.save(buffer, fmt, **options)
    return buffer.getvalue()


# --- Stand-in models ------------------------------------------------------------------


class TanDetector:
    """Finds the box of the tan pixels: the drawn body."""

    def predict(self, image):
        near = np.abs(image.astype(int) - BODY).sum(axis=2) < 60
        ys, xs = np.nonzero(near)
        if len(xs) == 0:
            return np.zeros((0, 4)), np.zeros(0)
        box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
        return np.array([box], dtype=float), np.array([0.9])


class SpanBands:
    """Boxes where the drawn bands lie on the level crop (see test_pipeline.py)."""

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
            for a, b in SPANS
        ]
        return np.array(boxes, dtype=float), np.full(len(boxes), 0.9)


class PaletteColor:
    """Names the color nearest each band crop's middle pixel."""

    white_balance = "none"

    def probabilities(self, crops, gains):
        rows = []
        for crop in crops:
            middle = np.asarray(crop.convert("RGB"), dtype=float)[
                crop.height // 2, crop.width // 2
            ]
            nearest = min(CLASSES, key=lambda c: float(((middle - RGB[c]) ** 2).sum()))
            row = np.full(len(CLASSES), 0.1 / (len(CLASSES) - 1))
            row[CLASSES.index(nearest)] = 0.9
            rows.append(row)
        return np.array(rows).reshape(-1, len(CLASSES))


def stand_in(settings=None):
    return OhmSightPipeline(
        TanDetector(), SpanBands(), PaletteColor(), settings or PipelineSettings()
    )


class Failing:
    """A pipeline that raises ``error`` on every photo."""

    def __init__(self, error):
        self.error = error

    def predict(self, image):
        raise self.error


class Gated:
    """A pipeline that holds each photo until the test opens its gate.

    ``started`` is set when a photo reaches it; ``gate.set()`` lets it (and
    every later photo) through to ``inner``.
    """

    def __init__(self, inner):
        self.inner = inner
        self.started = threading.Event()
        self.gate = threading.Event()

    def predict(self, image):
        self.started.set()
        assert self.gate.wait(10), "the test never opened the gate"
        return self.inner.predict(image)


def settings_for(workspace, **changes):
    return ServiceSettings(
        models_dir=workspace / "models",
        metrics_file=workspace / "reports" / "model_metrics_for_web.json",
        **changes,
    )
