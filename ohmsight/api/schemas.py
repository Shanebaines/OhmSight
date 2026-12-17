"""The service's answers as Pydantic models, and ``predict_response``.

Coordinates are pixels of the photo as a viewer shows it: full size, with
its EXIF orientation applied. Probabilities and scores are from 0 to 1.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field

from ohmsight.api.errors import FAILURE_CODES, ErrorCode
from ohmsight.decode import Color, Orientation, Role
from ohmsight.pipeline import BandResult, PipelineResult
from ohmsight.vision.crop import BoxTuple


class Point(BaseModel):
    """A point, in pixels of the photo."""

    x: float
    y: float


class Box(BaseModel):
    """An upright box, in pixels of the photo."""

    left: float
    top: float
    right: float
    bottom: float

    @classmethod
    def of(cls, box: BoxTuple) -> "Box":
        """Make a box from left, top, right and bottom."""
        left, top, right, bottom = box
        return cls(left=left, top=top, right=right, bottom=bottom)


class ImageSize(BaseModel):
    """The photo's size, upright, in pixels."""

    width: int
    height: int


class ErrorInfo(BaseModel):
    """Why there is no trusted value: a stable code and a sentence."""

    code: ErrorCode = Field(description="Stable: programs can rely on it.")
    message: str = Field(description="For people; the wording may change.")


class Resistor(BaseModel):
    """The resistor read: the detector's best box."""

    box: Box
    score: float = Field(description="The detector's score.")
    rotation_degrees: float | None = Field(
        description="Direction of the resistor's long axis, in degrees clockwise"
        " from the photo's x axis, above -90 and at most 90; null if the"
        " pipeline stopped before measuring it."
    )


class OtherResistor(BaseModel):
    """Another resistor the detector found; not read."""

    box: Box
    score: float = Field(description="The detector's score.")


class Band(BaseModel):
    """One band found on the resistor, in order along it."""

    color: Color | None = Field(
        description="The most probable color; null if colors were not"
        " classified (the pipeline stopped before)."
    )
    probabilities: dict[Color, float] = Field(
        description="The calibrated probability of each of the 12 colors; empty"
        " if colors were not classified."
    )
    corners: list[Point] = Field(
        description="The band's box, as four corners turned with the resistor:"
        " top-left, top-right, bottom-right, bottom-left of the resistor laid"
        " level."
    )
    center: Point
    score: float = Field(description="The band localizer's score.")
    gap: float | None = Field(
        description="Space from the previous band, as a share of the body's"
        " length; null for the first band."
    )


class Step(BaseModel):
    """How one band adds to the value."""

    band: int = Field(description="The band's index in bands.")
    color: Color
    role: Role
    probability: float = Field(description="The probability of this color.")
    meaning: str = Field(description='For example "digit 4", "× 100" or "±5%".')
    equation: str = Field(description='The value so far, such as "47".')


class Alternative(BaseModel):
    """A runner-up value."""

    ohms: float
    text: str = Field(description='For example "47 kΩ ±5%".')
    tolerance_percent: float
    tempco_ppm_per_k: int | None = Field(
        description="Temperature coefficient (6 bands only)."
    )
    score: float = Field(description="Its share of the decoder's total score.")


class Value(BaseModel):
    """The decoded value, with how it was found."""

    ohms: float
    text: str = Field(description='The value as text, such as "4.7 kΩ ±5%".')
    tolerance_percent: float
    tempco_ppm_per_k: int | None = Field(
        description="Temperature coefficient (6 bands only)."
    )
    band_count: int = Field(description="Bands in the reading, 3 to 6.")
    orientation: Orientation = Field(
        description="forward: read from the first band in bands; reversed:"
        " from the last."
    )
    colors: list[Color] = Field(description="The colors, in reading order.")
    dropped_band: int | None = Field(
        description="Index in bands of a band left out as a likely false"
        " detection; null if none."
    )
    confidence: float = Field(
        description="The decoder's confidence: this value's share of the score"
        " of every reading."
    )
    unsure: bool = Field(
        description="True if the decoder's confidence is low or a runner-up is"
        " close behind."
    )
    steps: list[Step] = Field(description="One per band read, in reading order.")
    alternatives: list[Alternative] = Field(description="Up to 3, best first.")


class Confidence(BaseModel):
    """The overall confidence and its three parts.

    ``overall`` is detector^0.25 x bands^0.25 x decoder^0.5
    (docs/decisions/0020-confidence-composition.md).
    """

    overall: float
    detector: float
    bands: float = Field(description="Geometric mean of the band scores read.")
    decoder: float


class PredictResponse(BaseModel):
    """What the service read in a photo.

    ``ok`` is true when a value was read with enough confidence. Otherwise
    ``error`` says why, and the other fields hold what was found before the
    pipeline stopped; with ``low_confidence``, ``value`` is the best guess.
    """

    request_id: str
    ok: bool
    error: ErrorInfo | None
    image: ImageSize
    resistor: Resistor | None
    other_resistors: list[OtherResistor]
    bands: list[Band] = Field(
        description="From the left end of the resistor laid level; the"
        " decoder reads them from either end (value.orientation)."
    )
    value: Value | None
    confidence: Confidence | None
    timings_ms: dict[str, float] = Field(
        description="Milliseconds per stage that ran: read (decoding the"
        " upload), then the pipeline's prepare, detect, crop, bands, color and"
        " decode. total is read plus the pipeline's whole time."
    )


class ErrorResponse(BaseModel):
    """A refused request: no result, only why."""

    request_id: str
    ok: Literal[False] = False
    error: ErrorInfo


class HealthResponse(BaseModel):
    """The service is up and its models are loaded."""

    status: Literal["ok"] = "ok"
    uptime_seconds: float


class ModelInfoResponse(BaseModel):
    """The models served, and the metrics the evaluation measured."""

    manifest: dict[str, Any] = Field(
        description="models/model_manifest.json of the models loaded, as"
        " written by make export-onnx."
    )
    metrics: dict[str, Any] | None = Field(
        description="reports/model_metrics_for_web.json, as written by make"
        " eval; null if it is missing."
    )
    metrics_missing: str | None = Field(description="Why metrics is null.")
    metrics_match_models: bool | None = Field(
        description="True if the metrics were measured on the model versions"
        " loaded; null without metrics."
    )


def _band(band: BandResult) -> Band:
    return Band(
        color=band.color,
        probabilities=dict(band.probabilities),
        corners=[Point(x=x, y=y) for x, y in band.corners],
        center=Point(x=band.center[0], y=band.center[1]),
        score=band.score,
        gap=band.gap,
    )


def predict_response(
    result: PipelineResult, request_id: str, read_ms: float
) -> PredictResponse:
    """Turn the pipeline's result into the service's answer.

    Args:
        result: What the pipeline found.
        request_id: The request's ID.
        read_ms: Milliseconds spent decoding the upload, before the pipeline.

    Returns:
        The answer, with every part the pipeline got to.
    """
    error = (
        None
        if result.failure is None
        else ErrorInfo(code=FAILURE_CODES[result.failure], message=result.message)
    )
    resistor = None
    if result.box is not None and result.detection_confidence is not None:
        resistor = Resistor(
            box=Box.of(result.box),
            score=result.detection_confidence,
            rotation_degrees=result.rotation,
        )
    decoded = result.decoded
    value = None
    if decoded is not None:
        value = Value(
            ohms=float(decoded.ohms),
            text=decoded.text,
            tolerance_percent=float(decoded.tolerance),
            tempco_ppm_per_k=decoded.tempco,
            band_count=decoded.band_count,
            orientation=decoded.orientation,
            colors=list(decoded.bands),
            dropped_band=decoded.dropped_band,
            confidence=decoded.confidence,
            unsure=decoded.unsure,
            steps=[
                Step(
                    band=step.band,
                    color=step.color,
                    role=step.role,
                    probability=step.probability,
                    meaning=step.meaning,
                    equation=step.equation,
                )
                for step in decoded.steps
            ],
            alternatives=[
                Alternative(
                    ohms=float(alt.ohms),
                    text=alt.text,
                    tolerance_percent=float(alt.tolerance),
                    tempco_ppm_per_k=alt.tempco,
                    score=alt.score,
                )
                for alt in decoded.alternatives
            ],
        )
    confidence = None
    if result.confidence is not None:
        c = result.confidence
        confidence = Confidence(
            overall=c.overall, detector=c.detector, bands=c.bands, decoder=c.decoder
        )
    stages = {name: ms for name, ms in result.timings.items() if name != "total"}
    return PredictResponse(
        request_id=request_id,
        ok=result.ok,
        error=error,
        image=ImageSize(width=result.image_size[0], height=result.image_size[1]),
        resistor=resistor,
        other_resistors=[
            OtherResistor(box=Box.of(extra.box), score=extra.confidence)
            for extra in result.extras
        ],
        bands=[_band(band) for band in result.bands],
        value=value,
        confidence=confidence,
        timings_ms={
            "read": read_ms,
            **stages,
            "total": read_ms + result.timings.get("total", 0.0),
        },
    )
