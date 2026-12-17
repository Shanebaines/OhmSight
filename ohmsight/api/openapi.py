"""The API docs (``/api/docs``): description, request body and examples.

Every example is made by the code that makes real answers. The value, steps
and alternatives come from the real decoder, results go through
``predict_response``, and errors come from the service's own error helpers,
so the examples cannot drift from what the service sends. Their inputs
(boxes, scores, probabilities, times) are illustrative, not measurements;
the measured metrics are in ``GET /api/model-info``.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Final

from ohmsight.api.errors import ApiError, internal_error
from ohmsight.api.schemas import ErrorInfo, ErrorResponse, predict_response
from ohmsight.api.settings import ServiceSettings
from ohmsight.api.upload import (
    FIELD,
    JPEG,
    MEDIA_TYPES,
    damaged,
    megabytes,
    no_field,
    too_large,
    too_many_pixels,
    wrong_type,
)
from ohmsight.decode import Color, ObservedBand, decode
from ohmsight.pipeline import (
    MIN_CONFIDENCE,
    BandResult,
    Confidence,
    Failure,
    PipelineResult,
    _low_confidence,
    compose_confidence,
)
from ohmsight.runtime.onnx_models import CONFIDENCE

REQUEST_ID: Final = "3f2b9c1e8d7a4f60b5c4d3e2f1a09b8c"
SIZE: Final = (1600, 1200)
BOX: Final = (560.0, 560.0, 1040.0, 640.0)
SCORE: Final = 0.9
SPANS: Final = ((0.15, 0.23), (0.30, 0.38), (0.45, 0.53), (0.75, 0.83))
GAPS: Final = (None, 0.07, 0.07, 0.22)
TIMES: Final = {
    "prepare": 10.0,
    "detect": 160.0,
    "crop": 20.0,
    "bands": 35.0,
    "color": 5.0,
    "decode": 1.0,
}
READ_MS: Final = 15.0
ILLUSTRATIVE: Final = "Illustrative numbers, not measurements."


def description(settings: ServiceSettings) -> str:
    """The API's description for the docs, with the configured limits."""
    limit = (
        f"{megabytes(settings.max_upload_bytes)} and"
        f" {settings.max_megapixels:g} megapixels"
    )
    stream_limit = megabytes(settings.stream_max_frame_bytes)
    return f"""
Reads the value of a through-hole resistor from a photo. It finds the
resistor, finds its color bands, classifies each band's color and decodes the
color code (IEC 60062): for example yellow, violet, red, gold = 4.7 kΩ ±5%.

**Privacy.** Photos and stream frames are read in memory and are never
written to disk, stored or logged. The service has no option to save them
for improving the model: it is not implemented, so it is off. A log line
holds the request ID, the outcome and the photo's size in pixels and bytes:
never the photo, its name or its EXIF data.

**Answers.** `POST /api/predict` answers **HTTP 200 whenever the photo was
read**, with or without a value. `ok` is true when a value was read with
enough confidence. Otherwise `error.code` says why, and the answer holds what
was found before the pipeline stopped. A refused upload gets a 4xx status and
only an `error`. Every answer carries a `request_id`, also sent as the
`X-Request-ID` header.

| `error.code` | HTTP | Meaning |
| --- | --- | --- |
| `invalid_image` | 400, 415 | Not a complete JPEG, PNG or WebP photo |
| `too_large` | 413 | Larger than {limit} |
| `no_resistor` | 200 | No resistor found |
| `no_color` | 200 | A grayscale photo: band colors cannot be read |
| `too_small` | 200 | The resistor is too small in the photo to show its bands |
| `too_few_bands` | 200 | Fewer than 3 bands found |
| `too_many_bands` | 200 | More than 6 bands found |
| `no_valid_reading` | 200 | The colors read are not a valid color code |
| `low_confidence` | 200 | A best guess, in `value`, not to be trusted |
| `internal_error` | 500 | The service itself failed |
| `invalid_command` | WS | A text message of the stream that is not a command |

**Coordinates** are pixels of the photo as a viewer shows it: at full size,
with its EXIF orientation applied.

**Live stream: `WS /api/stream`** (not listed below: OpenAPI does not
describe WebSockets).

- **Frames.** Send each webcam frame as a binary message holding a JPEG, at
  most {stream_limit}. For each frame read, the answer is a JSON text
  message: the same as `POST /api/predict`, plus `type: "result"`,
  `frame_id` (1 for the first frame, 2 for the next, ...), `waited_ms`,
  `smoothing` (the voted `value`, `locked` and `lock_progress`) and `frames`
  (frames received, read, dropped, over the rate limit and rejected).
- **Latest frame wins.** A frame that arrives while the previous one is
  being read replaces any frame already waiting. The replaced frame is
  counted in `frames.dropped` and never read, so the delay never grows.
  Frames over {settings.stream_max_fps:g} a second are dropped and counted
  in `frames.over_rate`.
- **Commands** are text messages: `reset`, or
  `{{"type": "settings", "lock_after": n}}` with n from 2 to 30. Each is
  answered with `{{"type": "ack"}}`.
- **Errors.** A frame or command that is refused gets
  `{{"type": "error", "frame_id": ..., "error": {{"code", "message"}}}}`.
- **Close codes.** 1000: idle for {settings.stream_idle_seconds:g} s. 1008:
  origin not allowed. 1009: frame too large. 1011: the service failed. 1013:
  more than {settings.max_streams} streams at once.

**Examples** below use illustrative numbers, not measurements. The measured
accuracy and speed are in `GET /api/model-info`.

**License.** OhmSight's code is MIT-licensed. Its detector and band
localizer are trained with Ultralytics YOLO, which is licensed under
AGPL-3.0, and those terms apply to running them as a network service (see
the README).
"""


def request_body(settings: ServiceSettings) -> dict[str, Any]:
    """The predict route's request body, for ``openapi_extra``.

    The route reads its body itself (``ohmsight.api.upload``), so FastAPI
    cannot describe it from the function's parameters.
    """
    return {
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": [FIELD],
                        "properties": {
                            FIELD: {
                                "type": "string",
                                "format": "binary",
                                "description": f"The photo ({MEDIA_TYPES}), at"
                                f" most {megabytes(settings.max_upload_bytes)}"
                                f" and {settings.max_megapixels:g} megapixels.",
                            }
                        },
                    }
                }
            },
        }
    }


def _probabilities(
    color: Color, top: float, runner_up: Color | None = None
) -> dict[Color, float]:
    """``top`` for ``color``; the rest shared out, most of it to ``runner_up``."""
    rest = 1.0 - top
    if runner_up is None:
        return {c: top if c is color else rest / (len(Color) - 1) for c in Color}
    small = rest * 0.1 / (len(Color) - 2)
    return {
        c: top if c is color else rest * 0.9 if c is runner_up else small for c in Color
    }


def _bands(rows: Sequence[Mapping[Color, float]]) -> tuple[BandResult, ...]:
    """Bands lying across a level resistor in ``BOX``."""
    left, top, right, bottom = BOX
    length = right - left
    bands = []
    for (start, end), gap, row in zip(SPANS, GAPS, rows, strict=True):
        x0, x1 = left + start * length, left + end * length
        bands.append(
            BandResult(
                corners=((x0, top), (x1, top), (x1, bottom), (x0, bottom)),
                center=((x0 + x1) / 2, (top + bottom) / 2),
                score=SCORE,
                gap=gap,
                color=max(row, key=row.__getitem__),
                probabilities=MappingProxyType(dict(row)),
            )
        )
    return tuple(bands)


def _timings(stages: Sequence[str]) -> Mapping[str, float]:
    times = {stage: TIMES[stage] for stage in stages}
    return MappingProxyType({**times, "total": sum(times.values())})


def _read(rows: Sequence[Mapping[Color, float]]) -> PipelineResult:
    """A photo read to the end, with the decoder's real answer for ``rows``."""
    decoded = decode(
        [ObservedBand(row, gap) for row, gap in zip(rows, GAPS, strict=True)]
    )
    parts = (SCORE, SCORE, decoded.confidence)
    return PipelineResult(
        failure=None,
        message=decoded.text,
        image_size=SIZE,
        box=BOX,
        detection_confidence=SCORE,
        rotation=0.0,
        bands=_bands(rows),
        decoded=decoded,
        confidence=Confidence(compose_confidence(*parts), *parts),
        timings=_timings(tuple(TIMES)),
    )


def _example(summary: str, result: PipelineResult) -> dict[str, Any]:
    answer = predict_response(result, REQUEST_ID, READ_MS)
    return {"summary": summary, "value": answer.model_dump(mode="json")}


def predict_examples() -> dict[str, dict[str, Any]]:
    """Examples of the predict route's HTTP 200 answers, by name."""
    clear = [
        _probabilities(Color.YELLOW, 0.95),
        _probabilities(Color.VIOLET, 0.95),
        _probabilities(Color.RED, 0.95),
        _probabilities(Color.GOLD, 0.95),
    ]
    read = _read(clear)
    # The multiplier band could be red or orange: 4.7 kΩ or 47 kΩ.
    doubtful = [*clear[:2], _probabilities(Color.RED, 0.55, Color.ORANGE), clear[3]]
    guess = _read(doubtful)
    assert guess.decoded is not None and guess.confidence is not None
    unsure = replace(
        guess,
        failure=Failure.LOW_CONFIDENCE,
        # The pipeline's own wording, so the example says what it would say.
        message=_low_confidence(
            guess.decoded, guess.confidence.overall, MIN_CONFIDENCE
        ),
    )
    nothing = PipelineResult(
        failure=Failure.NO_RESISTOR,
        message=f"no resistor found: no box scored {CONFIDENCE:.2f} or more",
        image_size=SIZE,
        timings=_timings(("prepare", "detect")),
    )
    return {
        "value": _example(f"A value read. {ILLUSTRATIVE}", read),
        "low_confidence": _example(
            f"A best guess: the third band could be red or orange. {ILLUSTRATIVE}",
            unsure,
        ),
        "no_resistor": _example(f"No resistor in the photo. {ILLUSTRATIVE}", nothing),
    }


def _error(summary: str, error: ApiError) -> dict[str, Any]:
    body = ErrorResponse(
        request_id=REQUEST_ID, error=ErrorInfo(code=error.code, message=error.message)
    )
    return {"summary": summary, "value": body.model_dump(mode="json")}


def _error_response(description: str, **examples: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": ErrorResponse,
        "description": description,
        "content": {"application/json": {"examples": examples}},
    }


def responses(settings: ServiceSettings) -> dict[int | str, dict[str, Any]]:
    """The predict route's answers for the docs, with examples."""
    return {
        200: {
            "description": "The photo was read: a value, or why there is none.",
            "content": {"application/json": {"examples": predict_examples()}},
        },
        400: _error_response(
            "invalid_image: the upload is not a complete photo.",
            damaged=_error("A damaged JPEG file", damaged(JPEG)),
            no_field=_error("No image field in the form", no_field()),
        ),
        413: _error_response(
            "too_large: too many bytes or pixels.",
            bytes=_error("Too many bytes", too_large(settings.max_upload_bytes)),
            pixels=_error(
                "Too many pixels",
                too_many_pixels((12000, 9000), settings.max_pixels),
            ),
        ),
        415: _error_response(
            "invalid_image: not a JPEG, PNG or WebP photo.",
            wrong_type=_error("A text file", wrong_type("text/plain")),
        ),
        500: _error_response(
            "internal_error: the service itself failed.",
            internal=_error("The service failed", internal_error()),
        ),
    }
