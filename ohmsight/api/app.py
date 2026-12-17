"""The OhmSight inference service: ``create_app`` builds the FastAPI app.

``make serve`` runs it with uvicorn, reloading on code changes; the API docs
are then at http://127.0.0.1:8000/api/docs. Routes:

- ``POST /api/predict``: a photo in, the resistor's value out.
- ``GET /api/health``: the service is up, and for how long.
- ``GET /api/model-info``: the models served and their measured metrics.

The models are opened once, when the app starts (its lifespan). Without them
the app does not start, and its error says which file is missing and how to
get it. Photos are read in memory only (``ohmsight.api.upload``) and are
never written to disk, stored or logged. Each request gets an ID: the
caller's ``X-Request-ID`` if it is a safe one, else a new one. The ID is sent
back in that header and in the body, and is written in every log line about
the request. Settings come from ``OHMSIGHT_API_*`` environment variables
(``ohmsight.api.settings``). Why it is built this way:
docs/decisions/0023-inference-service.md.
"""

import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Protocol

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ohmsight import __version__
from ohmsight.api import openapi
from ohmsight.api.errors import ApiError, ErrorCode, internal_error
from ohmsight.api.schemas import (
    ErrorInfo,
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
    predict_response,
)
from ohmsight.api.settings import ENV_PREFIX, ServiceSettings
from ohmsight.api.upload import ImageKind, Upload, check_type, open_image, read_upload
from ohmsight.pipeline import ImageInput, OhmSightPipeline, PipelineResult
from ohmsight.runtime.onnx_models import MANIFEST_FILE, ModelError

LOGGER: Final = logging.getLogger("ohmsight.api")
REQUEST_ID_HEADER: Final = "X-Request-ID"
NO_REQUEST: Final = "-"
"""The request ID in log lines written outside a request, such as at startup."""
REQUEST_ID: ContextVar[str] = ContextVar("ohmsight_request_id", default=NO_REQUEST)
"""The ID of the request being answered. Threads the pipeline runs in get a
copy, so their log lines carry it too."""
_SAFE_ID: Final = re.compile(r"[A-Za-z0-9._-]{1,64}")
"""A caller's request ID is kept only if it matches: it goes into the logs."""
LOG_FORMAT: Final = "%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s"


class Reader(Protocol):
    """What the service needs of the pipeline: ``OhmSightPipeline``, or a stand-in."""

    def predict(self, image: ImageInput) -> PipelineResult:
        """Read the resistor in an image."""
        ...  # pragma: no cover


Loader = Callable[[ServiceSettings], Reader]


def load_pipeline(settings: ServiceSettings) -> Reader:
    """Open the exported models in ``settings.models_dir``.

    Raises:
        ModelError: If a model is missing, changed or wrongly described, or
            ONNX Runtime is not installed.
    """
    return OhmSightPipeline.load(settings.models_dir)


class StartupError(RuntimeError):
    """The service cannot start; the message says why and what to do."""


class _RequestIdFilter(logging.Filter):
    """Adds the current request's ID to each log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = REQUEST_ID.get()
        return True


def configure_logging(level: str) -> None:
    """Log the service's lines to stderr, each with its request ID.

    Safe to call more than once: the filter and handler are added once.
    """
    LOGGER.setLevel(level)
    if not any(isinstance(item, _RequestIdFilter) for item in LOGGER.filters):
        LOGGER.addFilter(_RequestIdFilter())
    if not LOGGER.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        LOGGER.addHandler(handler)


class RequestIdMiddleware:
    """Give each HTTP request an ID, send it back, and log the request with it.

    The log line has the method, path, status and time: no query string,
    body, client address or file name.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap ``app``."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Answer one ASGI connection."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        given = Headers(scope=scope).get(REQUEST_ID_HEADER, "")
        request_id = given if _SAFE_ID.fullmatch(given) else uuid.uuid4().hex
        token = REQUEST_ID.set(request_id)
        start = time.perf_counter()
        status = 500  # if the app fails before it answers

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message).append(REQUEST_ID_HEADER, request_id)
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            LOGGER.info(
                "%s %s -> %d in %.0f ms",
                scope["method"],
                scope["path"],
                status,
                (time.perf_counter() - start) * 1000,
            )
            REQUEST_ID.reset(token)


@dataclass(eq=False)
class _Service:
    """What the app holds while it runs: set by its lifespan."""

    pipeline: Reader | None = None
    manifest: dict[str, Any] = field(default_factory=dict)
    started: float = 0.0


def _start(settings: ServiceSettings, loader: Loader) -> tuple[Reader, dict[str, Any]]:
    """Open the models and read their manifest.

    Raises:
        StartupError: If either fails; the message says why and what to do.
    """
    start = time.perf_counter()
    folder = settings.models_dir
    try:
        pipeline = loader(settings)
        manifest = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ModelError(f"{folder / MANIFEST_FILE} is not a JSON object")
    except (ModelError, OSError, ValueError) as error:
        message = (
            f"cannot start the OhmSight API: {error} (models folder: {folder};"
            f" set {ENV_PREFIX}MODELS_DIR to use another)"
        )
        LOGGER.error("%s", message)
        raise StartupError(message) from error
    LOGGER.info(
        "models loaded from %s in %.0f ms", folder, (time.perf_counter() - start) * 1000
    )
    return pipeline, manifest


def read_metrics(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Read the evaluation's metrics for the web app.

    Returns:
        The metrics, or None and the reason they cannot be read. The reason
        names the file only, not the folders it is in.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, f"{path.name} not found: run make eval"
    except (OSError, ValueError) as error:
        return None, f"{path.name} cannot be read ({type(error).__name__})"
    if not isinstance(data, dict):
        return None, f"{path.name} is not a JSON object"
    return data, None


def metrics_match(metrics: dict[str, Any], manifest: dict[str, Any]) -> bool | None:
    """Whether the metrics were measured on the model files and versions served.

    Returns:
        True if both list the same files at the same versions, False if they
        differ, None if either lists no models.
    """
    measured, served = metrics.get("models"), manifest.get("models")
    if not isinstance(measured, list) or not isinstance(served, dict):
        return None
    return {
        (str(m.get("file")), str(m.get("version")))
        for m in measured
        if isinstance(m, dict)
    } == {
        (str(m.get("file")), str(m.get("version")))
        for m in served.values()
        if isinstance(m, dict)
    }


def _read(
    pipeline: Reader, upload: Upload, kind: ImageKind, max_pixels: int
) -> PredictResponse:
    """Decode the photo and run the pipeline on it (in a worker thread)."""
    start = time.perf_counter()
    image = open_image(upload, kind, max_pixels)
    read_ms = (time.perf_counter() - start) * 1000
    width, height = image.size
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
    answer = predict_response(result, REQUEST_ID.get(), read_ms)
    LOGGER.info(
        "read a %s photo of %d x %d px, %d bytes: %s",
        kind.name,
        width,
        height,
        upload.size,
        "value read" if answer.error is None else answer.error.code,
    )
    return answer


def create_app(
    settings: ServiceSettings | None = None, *, loader: Loader = load_pipeline
) -> FastAPI:
    """Build the service.

    Args:
        settings: How it runs; by default from ``OHMSIGHT_API_*`` environment
            variables.
        loader: Opens the pipeline when the app starts; tests pass stand-ins.

    Returns:
        The app. Its models are opened when it starts, not here.
    """
    settings = settings or ServiceSettings()
    configure_logging(settings.log_level)
    service = _Service()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        service.pipeline, service.manifest = _start(settings, loader)
        service.started = time.monotonic()
        yield
        service.pipeline = None

    app = FastAPI(
        title="OhmSight API",
        summary="Read a resistor's value from a photo.",
        description=openapi.description(settings),
        version=__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
        openapi_tags=[
            {"name": "read", "description": "Read a resistor in a photo."},
            {"name": "service", "description": "The service and its models."},
        ],
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", REQUEST_ID_HEADER],
        expose_headers=[REQUEST_ID_HEADER],
    )
    app.add_middleware(RequestIdMiddleware)  # outermost: every answer gets an ID

    @app.exception_handler(ApiError)
    async def refused(_: Request, error: ApiError) -> JSONResponse:
        LOGGER.info("refused, %s: %s", error.code, error.message)
        body = ErrorResponse(
            request_id=REQUEST_ID.get(),
            error=ErrorInfo(code=error.code, message=error.message),
        )
        return JSONResponse(body.model_dump(mode="json"), status_code=error.status)

    @app.post(
        "/api/predict",
        response_model=PredictResponse,
        tags=["read"],
        summary="Read a resistor's value from a photo",
        description="Send the photo as `multipart/form-data` in a field named"
        " `image`. The answer has the resistor's box, its bands with their"
        " color probabilities, the decoded value with its steps and"
        " alternatives, the confidence and the time per stage.",
        responses=openapi.responses(settings),
        openapi_extra=openapi.request_body(settings),
    )
    async def predict(request: Request) -> PredictResponse:
        upload = await read_upload(request, settings.max_upload_bytes)
        kind = check_type(upload)
        assert service.pipeline is not None  # opened by the lifespan
        return await run_in_threadpool(
            _read, service.pipeline, upload, kind, settings.max_pixels
        )

    @app.get(
        "/api/health",
        response_model=HealthResponse,
        tags=["service"],
        summary="Whether the service is up",
    )
    def health() -> HealthResponse:
        return HealthResponse(uptime_seconds=time.monotonic() - service.started)

    @app.get(
        "/api/model-info",
        response_model=ModelInfoResponse,
        tags=["service"],
        summary="The models served and their measured metrics",
        description="The manifest of the models loaded at startup, and the"
        " evaluation's metrics for the web app's Model & performance page, read"
        " from the file at each request.",
    )
    def model_info() -> ModelInfoResponse:
        metrics, missing = read_metrics(settings.metrics_file)
        return ModelInfoResponse(
            manifest=service.manifest,
            metrics=metrics,
            metrics_missing=missing,
            metrics_match_models=None
            if metrics is None
            else metrics_match(metrics, service.manifest),
        )

    return app
