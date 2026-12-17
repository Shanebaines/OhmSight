"""The service's error codes, and the error it raises to refuse a request.

Every answer that is not a value carries ``{"code": ..., "message": ...}``:
a code from ``ErrorCode`` that programs can rely on, and a sentence for
people. Two kinds of answers carry one:

- **The upload is refused** (``invalid_image``, ``too_large``): HTTP 400, 413
  or 415, raised as ``ApiError``. No result.
- **The photo was read, but gave no trusted value**: HTTP 200 with the
  pipeline's result, and the code of its failure (``FAILURE_CODES``). For
  ``low_confidence`` the result also carries the best guess.

``internal_error`` (HTTP 500) means the service itself failed.
``invalid_command`` answers a text message of ``WS /api/stream`` that is not
a command it knows.
"""

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Final

from ohmsight.pipeline import Failure


class ErrorCode(StrEnum):
    """Why a request gave no trusted value. The values never change."""

    INVALID_IMAGE = "invalid_image"
    TOO_LARGE = "too_large"
    NO_RESISTOR = "no_resistor"
    NO_COLOR = "no_color"
    TOO_SMALL = "too_small"
    TOO_FEW_BANDS = "too_few_bands"
    TOO_MANY_BANDS = "too_many_bands"
    NO_VALID_READING = "no_valid_reading"
    LOW_CONFIDENCE = "low_confidence"
    INTERNAL_ERROR = "internal_error"
    INVALID_COMMAND = "invalid_command"


FAILURE_CODES: Final[Mapping[Failure, ErrorCode]] = MappingProxyType(
    {
        Failure.NO_RESISTOR: ErrorCode.NO_RESISTOR,
        Failure.NO_COLOR: ErrorCode.NO_COLOR,
        Failure.TOO_SMALL: ErrorCode.TOO_SMALL,
        Failure.TOO_FEW_BANDS: ErrorCode.TOO_FEW_BANDS,
        Failure.TOO_MANY_BANDS: ErrorCode.TOO_MANY_BANDS,
        Failure.NO_VALID_READING: ErrorCode.NO_VALID_READING,
        Failure.LOW_CONFIDENCE: ErrorCode.LOW_CONFIDENCE,
    }
)
"""The code of each of the pipeline's failure reasons."""


class ApiError(Exception):
    """A request the service refuses: an HTTP status, a code and a sentence.

    Attributes:
        status: The HTTP status code.
        code: The error code.
        message: What went wrong and what to do, for people.
    """

    def __init__(self, status: int, code: ErrorCode, message: str) -> None:
        """Make the error."""
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def internal_error() -> ApiError:
    """The error for a failure of the service itself (HTTP 500)."""
    return ApiError(
        500,
        ErrorCode.INTERNAL_ERROR,
        "the service failed while reading this photo; its logs have the details"
        " under this request ID",
    )
