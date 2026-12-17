"""The OhmSight inference service: ``create_app`` builds the FastAPI app.

``make serve`` runs it with uvicorn, reloading on code changes; the API docs
are then at http://127.0.0.1:8000/api/docs. Routes:

- ``POST /api/predict``: a photo in, the resistor's value out.
- ``GET /api/health``: the service is up, and for how long.
- ``GET /api/model-info``: the models served and their measured metrics.
- ``WS /api/stream``: live webcam frames in, a steadied reading out
  (``ohmsight.api.stream``).

The models are opened once, when the app starts (its lifespan). Without them
the app does not start, and its error says which file is missing and how to
get it. Photos are read in memory only (``ohmsight.api.upload``) and are
never written to disk, stored or logged. Each request gets an ID
(``ohmsight.api.logs``): it is sent back in the ``X-Request-ID`` header and
in the body, and is written in every log line about the request. Settings
come from ``OHMSIGHT_API_*`` environment variables (``ohmsight.api.settings``).
Why it is built this way: docs/decisions/0023-inference-service.md and
0024-websocket-frame-dropping.md.
"""

import json
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from ohmsight import __version__
from ohmsight.api import openapi
from ohmsight.api.errors import ApiError
from ohmsight.api.inference import Reader, read_photo
from ohmsight.api.logs import (
    LOGGER,
    REQUEST_ID,
    REQUEST_ID_HEADER,
    RequestIdMiddleware,
    configure_logging,
)
from ohmsight.api.schemas import (
    ErrorInfo,
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
    predict_response,
)
from ohmsight.api.settings import ENV_PREFIX, ServiceSettings
from ohmsight.api.stream import StreamLimits, Streams
from ohmsight.api.upload import check_type, read_upload
from ohmsight.pipeline import OhmSightPipeline
from ohmsight.runtime.onnx_models import MANIFEST_FILE, ModelError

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
    streams = Streams(StreamLimits.of(settings))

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
        read = await run_in_threadpool(
            read_photo, service.pipeline, upload, kind, settings.max_pixels
        )
        answer = predict_response(read.result, REQUEST_ID.get(), read.read_ms)
        LOGGER.info(
            "read a %s photo of %d x %d px, %d bytes: %s",
            kind.name,
            *read.size,
            upload.size,
            "value read" if answer.error is None else answer.error.code,
        )
        return answer

    @app.websocket("/api/stream")
    async def stream(websocket: WebSocket) -> None:
        assert service.pipeline is not None  # opened by the lifespan
        await streams.serve(websocket, service.pipeline)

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
