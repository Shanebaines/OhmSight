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


class SmoothingState(BaseModel):
    """A stream's steadied reading, from ``ohmsight.smoothing``."""

    value: str | None = Field(
        description="The voted value: while locked, the locked value; else the"
        " value with the largest confidence-weighted vote in the window. null"
        " if no reading in the window has a value."
    )
    support: float = Field(
        description="The value's total vote weight divided by the readings in"
        " the window, 0 to 1."
    )
    votes: int = Field(description="Readings in the window that gave the value.")
    window: int = Field(description="Readings the vote looks at.")
    locked: bool = Field(
        description="True once the last lock_after readings all gave the same"
        " value: the readout can stay still."
    )
    streak: int = Field(
        description="Readings in a row, up to the latest, that gave the latest"
        " one's value."
    )
    lock_after: int = Field(description="Readings in a row that lock the stream.")
    lock_progress: float = Field(
        description="streak / lock_after, at most 1: how close the stream is to"
        " locking."
    )


class FrameCounts(BaseModel):
    """What became of the frames a stream has sent so far."""

    received: int = Field(description="Binary messages received.")
    read: int = Field(description="Frames the pipeline read.")
    dropped: int = Field(
        description="Frames replaced by a newer one before the pipeline got to"
        " them (latest frame wins)."
    )
    over_rate: int = Field(description="Frames dropped for coming too fast.")
    rejected: int = Field(
        description="Frames answered with an error: not a JPEG, damaged, too"
        " many pixels or too large."
    )


class StreamResult(PredictResponse):
    """A stream's answer to one frame: ``POST /api/predict``'s answer, and more."""

    type: Literal["result"] = "result"
    frame_id: int = Field(
        description="The frame's number: 1 for the first binary message of the"
        " connection, 2 for the next, and so on."
    )
    waited_ms: float = Field(
        description="Milliseconds the frame waited for the pipeline after it"
        " arrived; not part of timings_ms."
    )
    smoothing: SmoothingState
    frames: FrameCounts


class StreamAck(BaseModel):
    """A stream's answer to a command."""

    type: Literal["ack"] = "ack"
    request_id: str
    command: Literal["reset", "settings"]
    smoothing: SmoothingState
    frames: FrameCounts


class StreamError(BaseModel):
    """A stream's answer to a frame or command it refuses."""

    type: Literal["error"] = "error"
    request_id: str
    frame_id: int | None = Field(
        description="The frame refused; null for a refused command."
    )
    ok: Literal[False] = False
    error: ErrorInfo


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
