"""Reading one photo: decode it, then run the pipeline on it.

``read_photo`` is what ``POST /api/predict`` and each frame of
``WS /api/stream`` share. It does CPU work: call it in a worker thread
(``run_in_threadpool``), never on the event loop. ONNX Runtime releases
Python's lock while a model runs, so other requests go on meanwhile.
"""

import time
from dataclasses import dataclass
from typing import Protocol

from ohmsight.api.errors import ApiError, ErrorCode, internal_error
from ohmsight.api.logs import LOGGER
from ohmsight.api.upload import ImageKind, Upload, open_image
from ohmsight.pipeline import ImageInput, PipelineResult


class Reader(Protocol):
    """What the service needs of the pipeline: ``OhmSightPipeline``, or a stand-in."""

    def predict(self, image: ImageInput) -> PipelineResult:
        """Read the resistor in an image."""
        ...  # pragma: no cover


@dataclass(frozen=True)
class Read:
    """A photo read by the pipeline.

    Attributes:
        result: What the pipeline found.
        read_ms: Milliseconds spent decoding the photo, before the pipeline.
        size: The photo's width and height, upright, in pixels.
    """

    result: PipelineResult
    read_ms: float
    size: tuple[int, int]


def read_photo(
    pipeline: Reader, upload: Upload, kind: ImageKind, max_pixels: int
) -> Read:
    """Decode the photo and run the pipeline on it.

    Args:
        pipeline: The pipeline.
        upload: The photo, in memory.
        kind: Its format, from its magic bytes.
        max_pixels: The most pixels accepted.

    Returns:
        The pipeline's result, with the decoding time and the photo's size.

    Raises:
        ApiError: ``invalid_image`` (400) if the photo cannot be decoded or
            used, ``too_large`` (413) if it has too many pixels,
            ``internal_error`` (500) if the pipeline itself failed; that
            failure is logged with its traceback.
    """
    start = time.perf_counter()
    image = open_image(upload, kind, max_pixels)
    read_ms = (time.perf_counter() - start) * 1000
    try:
        result = pipeline.predict(image)
    except ValueError as error:  # the pipeline cannot use this image
        raise ApiError(
            400, ErrorCode.INVALID_IMAGE, f"the photo cannot be read: {error}"
        ) from error
    except Exception as error:
        LOGGER.exception("the pipeline failed")
        raise internal_error() from error
    finally:
        image.close()
    return Read(result, read_ms, image.size)
