"""The service's settings, from ``OHMSIGHT_API_*`` environment variables.

=================================  ==========================================
Variable                           Meaning (default)
=================================  ==========================================
``OHMSIGHT_API_MODELS_DIR``        Folder with ``model_manifest.json`` and the
                                   ONNX models (``models/`` of the working
                                   folder, ``ohmsight.paths``)
``OHMSIGHT_API_METRICS_FILE``      ``model_metrics_for_web.json`` from
                                   ``make eval`` (``reports/``)
``OHMSIGHT_API_MAX_UPLOAD_MB``     Largest photo, in MB of 1024 x 1024 bytes
                                   (8)
``OHMSIGHT_API_MAX_MEGAPIXELS``    Most pixels in a photo, in millions (40)
``OHMSIGHT_API_CORS_ORIGINS``      Comma-separated web origins allowed to call
                                   the API from a browser (the Vite dev
                                   server: ``http://localhost:5173`` and
                                   ``http://127.0.0.1:5173``); empty for none
``OHMSIGHT_API_LOG_LEVEL``         DEBUG, INFO, WARNING or ERROR (INFO)
=================================  ==========================================

The pixel limit is checked from the image's header, before its pixels are
decoded. 40 megapixels lets through a 12-megapixel phone photo and a 4K
webcam frame with room to spare, and bounds the decoded image at about
120 MB of memory. A photo that large is shrunk to 4096 pixels across before
the models see it anyway (``ohmsight.pipeline.MAX_SIDE``).
"""

import re
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from ohmsight.paths import MODELS_DIR, REPORTS_DIR

ENV_PREFIX: Final = "OHMSIGHT_API_"
MEBIBYTE: Final = 1024 * 1024
MEGAPIXEL: Final = 1_000_000
DEFAULT_ORIGINS: Final = ("http://localhost:5173", "http://127.0.0.1:5173")
"""The Vite dev server, where the web app runs during development."""
_ORIGIN: Final = re.compile(r"https?://[^\s/?#*,]+")
"""An origin: scheme, host and port, nothing after them, no wildcard."""

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class ServiceSettings(BaseSettings):
    """How the service runs; each field is read from ``OHMSIGHT_API_<FIELD>``.

    Attributes:
        models_dir: Folder with ``model_manifest.json`` and the ONNX models.
        metrics_file: The evaluation's metrics for the web app.
        max_upload_mb: Largest photo accepted, in MB of 1024 x 1024 bytes.
        max_megapixels: Most pixels accepted, in millions.
        cors_origins: Web origins allowed to call the API from a browser.
        log_level: The service's log level.
    """

    model_config = SettingsConfigDict(env_prefix=ENV_PREFIX, frozen=True)

    models_dir: Path = MODELS_DIR
    metrics_file: Path = REPORTS_DIR / "model_metrics_for_web.json"
    max_upload_mb: float = Field(default=8.0, gt=0, allow_inf_nan=False)
    max_megapixels: float = Field(default=40.0, gt=0, allow_inf_nan=False)
    cors_origins: Annotated[tuple[str, ...], NoDecode] = DEFAULT_ORIGINS
    log_level: LogLevel = "INFO"

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        """Read ``a,b`` from the environment as two origins."""
        if isinstance(value, str):
            return tuple(part.strip() for part in value.split(",") if part.strip())
        return value

    @field_validator("cors_origins")
    @classmethod
    def _check_origins(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse anything but plain origins: no paths, no ``*``."""
        origins = tuple(origin.rstrip("/") for origin in value)
        for origin in origins:
            if not _ORIGIN.fullmatch(origin):
                raise ValueError(
                    f"{origin!r} is not a web origin such as http://localhost:5173:"
                    " give the scheme, host and port only; '*' is not allowed,"
                    " because the API only answers the origins it is told"
                )
        return origins

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_level(cls, value: object) -> object:
        """Accept ``info`` as well as ``INFO``."""
        return value.upper() if isinstance(value, str) else value

    @property
    def max_upload_bytes(self) -> int:
        """The largest photo accepted, in bytes."""
        return int(self.max_upload_mb * MEBIBYTE)

    @property
    def max_pixels(self) -> int:
        """The most pixels accepted in a photo."""
        return int(self.max_megapixels * MEGAPIXEL)
