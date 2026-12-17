"""Fixtures shared by the service's tests."""

import json
import os
import sys

import pytest
from fastapi.testclient import TestClient
from standins import MANIFEST, METRICS, settings_for, stand_in

from ohmsight.api.app import create_app

# Files opened for writing, and temporary files made, while recording.
_RECORDED: list | None = None
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def _audit(event, args):
    if _RECORDED is None:
        return
    if event == "open":
        path, mode, flags = args
        writes = isinstance(mode, str) and any(c in mode for c in "wax+")
        if writes or (isinstance(flags, int) and flags & _WRITE_FLAGS):
            _RECORDED.append((event, path))
    elif event in ("tempfile.mkstemp", "tempfile.mkdtemp", "os.mkdir"):
        _RECORDED.append((event, args))


# An audit hook stays for the whole test run; this one is inert unless recording.
sys.addaudithook(_audit)


@pytest.fixture
def file_writes():
    """Every file opened for writing during the test, in any thread."""
    global _RECORDED
    _RECORDED = []
    try:
        yield _RECORDED
    finally:
        _RECORDED = None


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """No OHMSIGHT_API_* setting of the machine leaks into a test."""
    for name in list(os.environ):
        if name.startswith("OHMSIGHT_API_"):
            monkeypatch.delenv(name)


@pytest.fixture
def workspace(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    (models / "model_manifest.json").write_text(json.dumps(MANIFEST), encoding="utf-8")
    reports = tmp_path / "reports"
    reports.mkdir()
    metrics = reports / "model_metrics_for_web.json"
    metrics.write_text(json.dumps(METRICS), encoding="utf-8")
    return tmp_path


@pytest.fixture
def make_client(workspace):
    """Start the service on the workspace; returns a TestClient in use."""
    clients = []

    def make(pipeline=None, **changes):
        app = create_app(
            settings_for(workspace, **changes),
            loader=lambda _: pipeline or stand_in(),
        )
        client = TestClient(app, raise_server_exceptions=False)
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()
