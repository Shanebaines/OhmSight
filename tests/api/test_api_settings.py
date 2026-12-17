"""Tests for ohmsight.api.settings: the service's environment variables."""

import os

import pytest
from pydantic import ValidationError

from ohmsight.api.settings import DEFAULT_ORIGINS, ServiceSettings
from ohmsight.paths import MODELS_DIR, REPORTS_DIR


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.startswith("OHMSIGHT_API_"):
            monkeypatch.delenv(name)


def test_the_defaults():
    settings = ServiceSettings()

    assert settings.models_dir == MODELS_DIR
    assert settings.metrics_file == REPORTS_DIR / "model_metrics_for_web.json"
    assert settings.max_upload_bytes == 8 * 1024 * 1024
    assert settings.max_pixels == 40_000_000
    assert settings.cors_origins == DEFAULT_ORIGINS
    assert DEFAULT_ORIGINS == ("http://localhost:5173", "http://127.0.0.1:5173")
    assert settings.log_level == "INFO"


def test_settings_come_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("OHMSIGHT_API_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("OHMSIGHT_API_METRICS_FILE", str(tmp_path / "m.json"))
    monkeypatch.setenv("OHMSIGHT_API_MAX_UPLOAD_MB", "2.5")
    monkeypatch.setenv("OHMSIGHT_API_MAX_MEGAPIXELS", "12")
    monkeypatch.setenv(
        "OHMSIGHT_API_CORS_ORIGINS", " https://ohmsight.example/ ,http://localhost:8080"
    )
    monkeypatch.setenv("OHMSIGHT_API_LOG_LEVEL", "debug")

    settings = ServiceSettings()

    assert settings.models_dir == tmp_path / "models"
    assert settings.metrics_file == tmp_path / "m.json"
    assert settings.max_upload_bytes == int(2.5 * 1024 * 1024)
    assert settings.max_pixels == 12_000_000
    assert settings.cors_origins == (
        "https://ohmsight.example",
        "http://localhost:8080",
    )
    assert settings.log_level == "DEBUG"


def test_an_empty_origin_list_allows_no_browser_origin(monkeypatch):
    monkeypatch.setenv("OHMSIGHT_API_CORS_ORIGINS", "")

    assert ServiceSettings().cors_origins == ()


@pytest.mark.parametrize(
    "origin",
    ["*", "http://*.example", "localhost:5173", "http://example.com/app", "ftp://x"],
)
def test_only_plain_origins_are_allowed(monkeypatch, origin):
    monkeypatch.setenv("OHMSIGHT_API_CORS_ORIGINS", origin)

    with pytest.raises(ValidationError, match="is not a web origin"):
        ServiceSettings()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("MAX_UPLOAD_MB", "0"),
        ("MAX_UPLOAD_MB", "-1"),
        ("MAX_UPLOAD_MB", "inf"),
        ("MAX_MEGAPIXELS", "nan"),
        ("LOG_LEVEL", "LOUD"),
    ],
)
def test_bad_values_are_refused(monkeypatch, name, value):
    monkeypatch.setenv(f"OHMSIGHT_API_{name}", value)

    with pytest.raises(ValidationError):
        ServiceSettings()


def test_settings_cannot_change_while_the_service_runs():
    settings = ServiceSettings()

    with pytest.raises(ValidationError):
        settings.max_upload_mb = 100  # type: ignore[misc]
