"""The whole cascade, from a photo to a resistor value: ``OhmSightPipeline``.

``OhmSightPipeline.load()`` opens the three exported models once
(``make export-onnx``, docs/models.md). ``predict(image)`` then runs the
stages in order and times each one:

1. **prepare**: the photo turned upright as its EXIF orientation says,
   converted to RGB (transparent pixels onto white, 16-bit gray to 8-bit),
   and shrunk to ``max_side`` pixels across if it is larger.
2. **detect**: the resistor detector. The highest-scoring box is read; the
   other boxes are returned as extras. A photo without color (all channels
   equal) stops here: band colors cannot be read from gray.
3. **crop**: that box cut out and turned level (``ohmsight.vision.crop``).
   A body too short to show its bands (``min_body_px``) stops here.
4. **bands**: the band localizer on the level crop, then the bands in order
   along the resistor with the gap before each (``ohmsight.vision.bands``).
5. **color**: each band cut out as for training (``ohmsight.color.crops``)
   and classified, with calibrated probabilities.
6. **decode**: the probabilistic decoder (``ohmsight.decode``): value,
   tolerance, steps and alternatives.

Coordinates in the result are pixels of the image as given, at its full
size, with its EXIF orientation applied: the image as a viewer shows it.
The overall confidence combines the detector's score, the band localizer's
scores and the decoder's confidence (``compose_confidence``;
docs/decisions/0020-confidence-composition.md).

The pipeline holds its three models and its settings and nothing else, and
``predict`` changes neither: everything else lives in local variables. ONNX
Runtime lets several threads run one session at once, so one pipeline can
serve many threads.
"""

import math
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageOps

from ohmsight.color.calibration import decoder_probabilities
from ohmsight.color.crops import cut_band
from ohmsight.color.whitebalance import Gains, WhiteBalance, gains_for
from ohmsight.decode import (
    Color,
    DecodeResult,
    InvalidBandsError,
    ObservedBand,
    decode,
)
from ohmsight.decode.value import BAND_LAYOUTS
from ohmsight.runtime.onnx_models import CONFIDENCE, ColorModel, YoloModel
from ohmsight.vision.bands import Band, BandPredictor, read_bands
from ohmsight.vision.crop import BoxTuple, LevelCrop, level_crop

FloatArray = npt.NDArray[np.float64]
UInt8Image = npt.NDArray[np.uint8]
ImageInput = Image.Image | UInt8Image
"""A Pillow image of any mode, or a uint8 array: (height, width) gray,
(height, width, 1) gray, (height, width, 3) RGB or (height, width, 4) RGBA."""
Point = tuple[float, float]
Corners = tuple[Point, Point, Point, Point]

MAX_SIDE: Final = 4096
"""Photos larger than this on their longer side are shrunk to it first. The
detector sees 640 pixels anyway; 4096 keeps a resistor a tenth of the photo
wide at about 400 pixels for the level crop, and bounds time and memory."""
BACKGROUND: Final = (255, 255, 255)
"""Transparent pixels are laid onto white, as a viewer shows them."""
MIN_BOX_PX: Final = 2.0
"""A resistor box narrower or lower than this, in pixels, cannot hold bands."""
MIN_BODY_PX: Final = 32.0
"""A body shorter than this, in pixels of the image as read, is not read: its
narrow bands would be under 2 pixels wide, too few to show a color. At this
length, 95% of the bands the renderer lays out are at least 2 pixels wide
(tests/test_pipeline.py checks it). A starting value: tune it on the
validation split."""
MIN_BANDS: Final = min(BAND_LAYOUTS)
MAX_BANDS: Final = max(BAND_LAYOUTS)
MIN_CONFIDENCE: Final = 0.5
"""A value whose overall confidence is below this is reported as low confidence."""

DETECTOR_WEIGHT: Final = 0.25
BANDS_WEIGHT: Final = 0.25
DECODER_WEIGHT: Final = 0.5
"""Weights of the weighted geometric mean in ``compose_confidence``. They add
up to 1, so three equal parts give that same number back. Starting values:
tune them on the validation split, never on the test split."""

STAGES: Final = ("prepare", "detect", "crop", "bands", "color", "decode")
"""The timed stages, in order. ``PipelineResult.timings`` also has ``total``."""

_GRAY_MODES: Final = frozenset(
    {"1", "L", "LA", "La", "I", "I;16", "I;16L", "I;16B", "I;16N", "F"}
)
_ALPHA_MODES: Final = frozenset({"RGBA", "RGBa", "PA"})


class Failure(StrEnum):
    """Why the pipeline gives no value, or one that should not be trusted."""

    NO_COLOR = "no color in the image"
    NO_RESISTOR = "no resistor found"
    TOO_SMALL = "resistor too small"
    TOO_FEW_BANDS = "too few bands"
    TOO_MANY_BANDS = "too many bands"
    NO_VALID_READING = "no valid reading"
    LOW_CONFIDENCE = "low confidence"


class Detector(Protocol):
    """Anything that finds resistor boxes in a photo, such as ``YoloModel``."""

    def predict(self, image: UInt8Image) -> tuple[FloatArray, FloatArray]:
        """Find resistors in an RGB photo.

        Returns:
            The boxes, shape (n, 4) as left, top, right, bottom in photo
            pixels, and their scores, shape (n,).
        """
        ...  # pragma: no cover


class ColorClassifier(Protocol):
    """Anything that gives band crops calibrated color probabilities."""

    @property
    def white_balance(self) -> WhiteBalance:
        """The white balance the classifier was trained with."""
        ...  # pragma: no cover

    def probabilities(self, crops: Sequence[Image.Image], gains: Gains) -> FloatArray:
        """Return probabilities, shape (n, 12), in ``CLASSES`` order."""
        ...  # pragma: no cover


def _unit(name: str, value: float) -> None:
    if not 0 <= value <= 1:  # also refuses NaN
        raise ValueError(f"{name} must be from 0 to 1, got {value!r}")


@dataclass(frozen=True)
class PipelineSettings:
    """The pipeline's thresholds.

    Starting values, not tuned ones: tune them on the validation split,
    never on the test split.

    Attributes:
        detector_confidence: Resistor boxes scoring below this are ignored.
        band_confidence: Band boxes scoring below this are ignored.
        min_confidence: A value whose overall confidence is below this is
            reported as ``low confidence``.
        allow_drop: Let the decoder leave out one band whose color is
            uncertain: a likely false detection.
        max_side: Photos larger than this on their longer side are shrunk to
            it first.
        min_body_px: A resistor whose body is shorter than this, in pixels of
            the image as read, is reported as ``resistor too small``.
        e_series_prior: Let the decoder weigh values by their E-series prior.
            Always True in use; False is the evaluation's ablation.
    """

    detector_confidence: float = CONFIDENCE
    band_confidence: float = CONFIDENCE
    min_confidence: float = MIN_CONFIDENCE
    allow_drop: bool = True
    max_side: int = MAX_SIDE
    min_body_px: float = MIN_BODY_PX
    e_series_prior: bool = True

    def __post_init__(self) -> None:
        """Check the settings.

        Raises:
            ValueError: If a threshold is not from 0 to 1, ``max_side`` is not
                a positive whole number, or ``min_body_px`` is negative.
        """
        _unit("detector_confidence", self.detector_confidence)
        _unit("band_confidence", self.band_confidence)
        _unit("min_confidence", self.min_confidence)
        if not 0 <= self.min_body_px < math.inf:  # also refuses NaN
            raise ValueError(
                f"min_body_px must be a number of at least 0, got {self.min_body_px!r}"
            )
        if isinstance(self.max_side, bool) or not (
            isinstance(self.max_side, int) and self.max_side >= 1
        ):
            raise ValueError(
                f"max_side must be a positive whole number, got {self.max_side!r}"
            )


@dataclass(frozen=True)
class Detection:
    """A resistor box.

    Attributes:
        box: Left, top, right and bottom, in image pixels.
        confidence: The detector's score, 0 to 1.
    """

    box: BoxTuple
    confidence: float


@dataclass(frozen=True)
class BandResult:
    """One band found on the resistor.

    Attributes:
        corners: The band's box on the level crop, in image pixels: four
            points, turned with the resistor, in the order top-left,
            top-right, bottom-right, bottom-left of the level crop.
        center: The band's middle, in image pixels.
        score: The band localizer's confidence, 0 to 1.
        gap: Space from the previous band (toward the level crop's left end)
            as a share of the body's length; None for the first band.
        color: The most probable color; None if colors were not classified.
        probabilities: The calibrated probability of each color; empty if
            colors were not classified.
    """

    corners: Corners
    center: Point
    score: float
    gap: float | None
    color: Color | None = None
    probabilities: Mapping[Color, float] = field(
        default_factory=lambda: MappingProxyType({})
    )


@dataclass(frozen=True)
class Confidence:
    """The overall confidence and its three parts, each 0 to 1.

    Attributes:
        overall: ``compose_confidence`` of the three parts.
        detector: The detector's score for the resistor read.
        bands: Geometric mean of the localizer's scores of the bands read
            (a band the decoder left out does not count).
        decoder: The decoder's confidence: the value's share of the score of
            every reading.
    """

    overall: float
    detector: float
    bands: float
    decoder: float


@dataclass(frozen=True)
class PipelineResult:
    """What the pipeline found in one image.

    Attributes:
        failure: Why there is no value, or why it should not be trusted;
            None if the value was read with enough confidence.
        message: The value as text, or the failure explained in a sentence.
        image_size: Width and height of the image, upright, in pixels.
        box: The resistor read, as left, top, right, bottom in image pixels.
        detection_confidence: The detector's score for that box.
        rotation: Direction of the resistor's long axis in degrees from the
            image's x axis, clockwise on screen, above -90 and at most 90.
        bands: The bands found, from the level crop's left end; the decoder
            reads them from either end (``decoded.orientation``).
        decoded: The decoder's result: value, steps and alternatives. Also
            given with ``low confidence``, as a best guess.
        confidence: The overall confidence and its parts, once decoded.
        extras: The other resistor boxes, highest score first.
        timings: Milliseconds per stage (``STAGES``) that ran, and ``total``.
    """

    failure: Failure | None
    message: str
    image_size: tuple[int, int]
    box: BoxTuple | None = None
    detection_confidence: float | None = None
    rotation: float | None = None
    bands: tuple[BandResult, ...] = ()
    decoded: DecodeResult | None = None
    confidence: Confidence | None = None
    extras: tuple[Detection, ...] = ()
    timings: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def ok(self) -> bool:
        """True if a value was read with enough confidence."""
        return self.failure is None


# --- Preparing the image --------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Prepared:
    """A photo ready for the models.

    Attributes:
        image: The photo, upright and RGB, at most ``max_side`` across.
        pixels: The same as an array, shape (height, width, 3).
        size: The upright photo's width and height before shrinking: the
            result's coordinates refer to it.
        gray: True if the photo has no color (all channels equal).
    """

    image: Image.Image
    pixels: UInt8Image
    size: tuple[int, int]
    gray: bool

    def to_photo(self, points: npt.ArrayLike) -> FloatArray:
        """Map points, shape (n, 2), from ``image`` to the photo's full size."""
        scale = np.array(
            [self.size[0] / self.image.width, self.size[1] / self.image.height]
        )
        return np.asarray(
            np.asarray(points, dtype=np.float64).reshape(-1, 2) * scale,
            dtype=np.float64,
        )

    def box_to_photo(self, box: BoxTuple) -> BoxTuple:
        """Map a box from ``image`` to the photo's full size."""
        (left, top), (right, bottom) = self.to_photo([box[:2], box[2:]])
        return float(left), float(top), float(right), float(bottom)


def _upright(image: ImageInput) -> Image.Image:
    """The image as Pillow, with its EXIF orientation applied."""
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image)
    pixels = np.asarray(image)
    if pixels.dtype != np.uint8:
        raise ValueError(f"an image array must be uint8, got {pixels.dtype}")
    if pixels.ndim == 3 and pixels.shape[2] == 1:
        pixels = pixels[:, :, 0]
    if not (pixels.ndim == 2 or (pixels.ndim == 3 and pixels.shape[2] in (3, 4))):
        raise ValueError(
            "an image array must have shape (height, width) or (height, width,"
            f" 1, 3 or 4), got {pixels.shape}"
        )
    if pixels.shape[0] < 1 or pixels.shape[1] < 1:
        raise ValueError(f"the image is empty: shape {pixels.shape}")
    return Image.fromarray(np.ascontiguousarray(pixels))


def _rgb(image: Image.Image) -> Image.Image:
    """The image in RGB; transparent pixels laid onto ``BACKGROUND``."""
    if image.mode.startswith("I;16"):  # 16-bit gray: keep the top 8 bits
        image = Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))
    if image.mode in _GRAY_MODES:
        return image.convert("L").convert("RGB")
    if image.mode in _ALPHA_MODES or "transparency" in image.info:
        rgba = image.convert("RGBA")
        ground = Image.new("RGBA", rgba.size, (*BACKGROUND, 255))
        return Image.alpha_composite(ground, rgba).convert("RGB")
    return image.convert("RGB")


def _shrunk(image: Image.Image, max_side: int) -> Image.Image:
    """The image at most ``max_side`` across, averaged down (no color halos)."""
    longer = max(image.size)
    if longer <= max_side:
        return image
    scale = max_side / longer
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.Resampling.BOX)


def prepare(image: ImageInput, max_side: int = MAX_SIDE) -> Prepared:
    """Turn an image upright, into RGB and at most ``max_side`` across.

    Args:
        image: A Pillow image of any mode (its EXIF orientation is applied),
            or a uint8 array (``ImageInput``).
        max_side: Longest side, in pixels, after shrinking.

    Returns:
        The prepared image, its upright size and whether it has color.

    Raises:
        ValueError: If an array is not uint8 or has another shape, the image
            is empty, or Pillow cannot convert its mode to RGB.
    """
    upright = _upright(image)
    if upright.width < 1 or upright.height < 1:
        raise ValueError(f"the image is empty: {upright.width} x {upright.height}")
    shrunk = _shrunk(_rgb(upright), max_side)
    pixels = np.asarray(shrunk)
    gray = bool(
        np.array_equal(pixels[:, :, 0], pixels[:, :, 1])
        and np.array_equal(pixels[:, :, 1], pixels[:, :, 2])
    )
    return Prepared(shrunk, pixels, upright.size, gray)


# --- Confidence -----------------------------------------------------------------------


def compose_confidence(detector: float, bands: float, decoder: float) -> float:
    """Combine the three stages' confidences into one.

    A weighted geometric mean: ``detector^0.25 x bands^0.25 x decoder^0.5``.
    It is 0 to 1, equals x when all three equal x, and is 0 when any part is
    0, so one failed stage cannot hide behind two confident ones. The
    decoder's part weighs as much as the other two together: it is the only
    calibrated one, and it carries the color evidence the value comes from.
    Why: docs/decisions/0020-confidence-composition.md.

    Raises:
        ValueError: If a part is not from 0 to 1.
    """
    _unit("detector", detector)
    _unit("bands", bands)
    _unit("decoder", decoder)
    return float(
        detector**DETECTOR_WEIGHT * bands**BANDS_WEIGHT * decoder**DECODER_WEIGHT
    )


def band_quality(scores: Sequence[float]) -> float:
    """Return the geometric mean of band scores: one weak band pulls it down.

    Raises:
        ValueError: If there are no scores, or one is not from 0 to 1.
    """
    if not scores:
        raise ValueError("band_quality needs at least one score")
    for score in scores:
        _unit("band score", score)
    return float(math.prod(scores) ** (1 / len(scores)))


# --- Stages ---------------------------------------------------------------------------


class _Timer:
    """Milliseconds per stage, for one call of ``predict``."""

    def __init__(self) -> None:
        self.ms: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.ms[name] = (time.perf_counter() - start) * 1000


def _arrays(
    boxes: npt.ArrayLike, scores: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    box_array = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    score_array = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(box_array) != len(score_array):
        raise ValueError(f"{len(box_array)} boxes but {len(score_array)} scores")
    return box_array, score_array


def detections(
    boxes: npt.ArrayLike, scores: npt.ArrayLike, threshold: float
) -> list[Detection]:
    """Keep the usable resistor boxes, highest score first.

    A box is kept if its score is at least ``threshold`` and it is at least
    ``MIN_BOX_PX`` wide and high, all numbers finite. Equal scores keep the
    model's order.
    """
    box_array, score_array = _arrays(boxes, scores)
    sizes = box_array[:, 2:] - box_array[:, :2]
    keep = (
        np.isfinite(box_array).all(axis=1)
        & (score_array >= threshold)
        & (sizes >= MIN_BOX_PX).all(axis=1)
    )
    kept_boxes, kept_scores = box_array[keep], score_array[keep]
    order = np.argsort(-kept_scores, kind="stable")
    return [
        Detection(
            (
                float(kept_boxes[i, 0]),
                float(kept_boxes[i, 1]),
                float(kept_boxes[i, 2]),
                float(kept_boxes[i, 3]),
            ),
            float(kept_scores[i]),
        )
        for i in order
    ]


def usable_bands(
    boxes: npt.ArrayLike, scores: npt.ArrayLike, threshold: float
) -> tuple[FloatArray, FloatArray]:
    """Keep the band boxes scoring at least ``threshold`` that have an area."""
    box_array, score_array = _arrays(boxes, scores)
    sizes = box_array[:, 2:] - box_array[:, :2]
    keep = (
        np.isfinite(box_array).all(axis=1)
        & (score_array >= threshold)
        & (sizes > 0).all(axis=1)
    )
    return box_array[keep], score_array[keep]


def _located(band: Band, crop: LevelCrop, prepared: Prepared) -> BandResult:
    """A band found on the level crop, placed in the photo; not yet classified."""
    points = prepared.to_photo(crop.transform.box_to_image(band.box))
    corners = [(float(x), float(y)) for x, y in points]
    (center,) = prepared.to_photo([band.image_center])
    return BandResult(
        corners=(corners[0], corners[1], corners[2], corners[3]),
        center=(float(center[0]), float(center[1])),
        score=band.score,
        gap=band.gap_before,
    )


def _unreadable(
    result: PipelineResult, count: int, error: InvalidBandsError
) -> PipelineResult:
    """The result when no reading of the bands is a valid color code."""
    if count > MAX_BANDS:
        return replace(
            result,
            failure=Failure.TOO_MANY_BANDS,
            message=f"too many bands: found {count} on the resistor, a reading"
            f" has at most {MAX_BANDS}",
        )
    return replace(
        result, failure=Failure.NO_VALID_READING, message=f"no valid reading: {error}"
    )


def _low_confidence(decoded: DecodeResult, overall: float, minimum: float) -> str:
    """Say why a decoded value is not trusted."""
    reasons = []
    if overall < minimum:
        reasons.append(f"overall confidence {overall:.2f} is below {minimum:.2f}")
    if decoded.unsure:
        # An unsure result always has a runner-up: alone, a value has it all.
        runner_up = decoded.alternatives[0]
        reasons.append(
            f"the decoder is unsure: {decoded.confidence:.0%} for this value,"
            f" {runner_up.score:.0%} for {runner_up.text}"
        )
    return f"low confidence: best guess {decoded.text}; {'; '.join(reasons)}"


@dataclass(frozen=True)
class OhmSightPipeline:
    """Detector, band localizer, color classifier and decoder, in one call.

    Build it once with ``load`` (or from any objects with the same methods,
    for tests) and call ``predict`` for each image, from any thread.

    Attributes:
        detector: Finds resistors in a photo (``YoloModel`` ``detector``).
        bands: Finds bands on a level crop (``YoloModel`` ``bands``).
        color: Classifies band crops (``ColorModel``).
        settings: The thresholds.
    """

    detector: Detector
    bands: BandPredictor
    color: ColorClassifier
    settings: PipelineSettings = field(default_factory=PipelineSettings)

    @classmethod
    def load(
        cls, folder: Path | None = None, settings: PipelineSettings | None = None
    ) -> "OhmSightPipeline":
        """Open the exported models in ``folder`` once.

        Args:
            folder: The folder with ``model_manifest.json``; by default
                ``models/`` in the working folder (``ohmsight.paths``).
            settings: The thresholds; the defaults if None.

        Raises:
            ModelError: If a model is missing, changed or wrongly described,
                or ONNX Runtime is not installed.
        """
        if folder is None:
            from ohmsight.paths import MODELS_DIR

            folder = MODELS_DIR
        settings = settings or PipelineSettings()
        return cls(
            detector=YoloModel.load(
                folder, "detector", confidence=settings.detector_confidence
            ),
            bands=YoloModel.load(folder, "bands", confidence=settings.band_confidence),
            color=ColorModel.load(folder, "color"),
            settings=settings,
        )

    def predict(self, image: ImageInput) -> PipelineResult:
        """Read the resistor in an image.

        Args:
            image: A Pillow image of any mode, or a uint8 array
                (``ImageInput``). It is not changed.

        Returns:
            The result: a value, or a failure reason with whatever was found
            before the failure. Always with timings.

        Raises:
            ValueError: If the image cannot be read (``prepare``).
        """
        timer = _Timer()
        start = time.perf_counter()
        result = self._run(image, timer)
        timer.ms["total"] = (time.perf_counter() - start) * 1000
        return replace(result, timings=MappingProxyType(dict(timer.ms)))

    def _run(self, image: ImageInput, timer: _Timer) -> PipelineResult:
        settings = self.settings
        with timer.stage("prepare"):
            prepared = prepare(image, settings.max_side)
        result = PipelineResult(None, "", prepared.size)

        with timer.stage("detect"):
            boxes, scores = self.detector.predict(prepared.pixels)
            found = detections(boxes, scores, settings.detector_confidence)
        if not found:
            return replace(
                result,
                failure=Failure.NO_RESISTOR,
                message="no resistor found: no box scored"
                f" {settings.detector_confidence:.2f} or more",
            )
        chosen = found[0]
        result = replace(
            result,
            box=prepared.box_to_photo(chosen.box),
            detection_confidence=chosen.confidence,
            extras=tuple(
                Detection(prepared.box_to_photo(d.box), d.confidence) for d in found[1:]
            ),
        )
        if prepared.gray:
            return replace(
                result,
                failure=Failure.NO_COLOR,
                message="no color in the image: it is grayscale, so the band"
                " colors cannot be read",
            )

        with timer.stage("crop"):
            crop = level_crop(prepared.image, chosen.box)
        result = replace(result, rotation=crop.axis.angle)
        if crop.body_length < settings.min_body_px:
            return replace(
                result,
                failure=Failure.TOO_SMALL,
                message=f"resistor too small: its body is {crop.body_length:.0f} px"
                f" long, reading its bands needs at least {settings.min_body_px:.0f}",
            )

        with timer.stage("bands"):
            band_boxes, band_scores = usable_bands(
                *self.bands.predict(crop.image), settings.band_confidence
            )
            bands = read_bands(crop, band_boxes, band_scores)
        located = [_located(band, crop, prepared) for band in bands]
        result = replace(result, bands=tuple(located))
        if len(bands) < MIN_BANDS:
            return replace(
                result,
                failure=Failure.TOO_FEW_BANDS,
                message=f"too few bands: found {len(bands)} on the resistor, a"
                f" reading needs at least {MIN_BANDS}",
            )

        with timer.stage("color"):
            gains = gains_for(self.color.white_balance, prepared.pixels)
            crops = [cut_band(crop.image, band.box) for band in bands]
            rows = [
                decoder_probabilities(row)
                for row in self.color.probabilities(crops, gains)
            ]
        result = replace(
            result,
            bands=tuple(
                replace(
                    band,
                    # The first color of the highest probability, in CLASSES order.
                    color=max(row, key=row.__getitem__),
                    probabilities=MappingProxyType(row),
                )
                for band, row in zip(located, rows, strict=True)
            ),
        )

        with timer.stage("decode"):
            observed = [
                ObservedBand(row, band.gap_before)
                for row, band in zip(rows, bands, strict=True)
            ]
            try:
                decoded = decode(
                    observed,
                    allow_drop=settings.allow_drop,
                    e_series_prior=settings.e_series_prior,
                )
            except InvalidBandsError as error:
                return _unreadable(result, len(bands), error)

        read = [
            band.score
            for index, band in enumerate(bands)
            if index != decoded.dropped_band
        ]
        parts = (chosen.confidence, band_quality(read), decoded.confidence)
        confidence = Confidence(compose_confidence(*parts), *parts)
        result = replace(result, decoded=decoded, confidence=confidence)
        if confidence.overall < settings.min_confidence or decoded.unsure:
            return replace(
                result,
                failure=Failure.LOW_CONFIDENCE,
                message=_low_confidence(
                    decoded, confidence.overall, settings.min_confidence
                ),
            )
        return replace(result, message=decoded.text)
