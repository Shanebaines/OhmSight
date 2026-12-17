"""Tests for scripts/export_openapi.py: the web app's API document."""

import json

import pytest

import export_openapi as eo


def test_the_committed_document_is_up_to_date():
    committed = eo.DEFAULT_OUTPUT.read_text(encoding="utf-8")

    assert committed == eo.render(eo.document()), (
        "web/src/api/openapi.json is out of date with the service: run"
        " make api-types and commit web/src/api/openapi.json and schema.ts"
    )


def test_the_document_has_the_routes_and_the_streams_messages():
    openapi = eo.document()
    schemas = openapi["components"]["schemas"]

    assert set(openapi["paths"]) == {"/api/predict", "/api/health", "/api/model-info"}
    for name, kind in [
        ("StreamResult", "result"),
        ("StreamAck", "ack"),
        ("StreamError", "error"),
    ]:
        assert schemas[name]["properties"]["type"]["const"] == kind
    assert {"SmoothingState", "FrameCounts"} <= set(schemas)
    assert list(schemas) == sorted(schemas)
    assert "description" not in openapi["info"]


def test_the_document_ignores_the_machines_settings(monkeypatch):
    before = eo.render(eo.document())
    monkeypatch.setenv("OHMSIGHT_API_MAX_UPLOAD_MB", "1")
    monkeypatch.setenv("OHMSIGHT_API_STREAM_MAX_FPS", "5")

    assert eo.render(eo.document()) == before


def test_a_stream_schema_that_clashes_with_a_route_schema_is_refused(monkeypatch):
    monkeypatch.setattr(eo, "stream_schemas", lambda: {"Value": {"type": "string"}})

    with pytest.raises(ValueError, match="stream's schema Value differs"):
        eo.document()


def test_main_writes_the_document(tmp_path, capsys):
    output = tmp_path / "api" / "openapi.json"

    assert eo.main(["--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8")) == eo.document()
    assert output.read_bytes().endswith(b"}\n")
    assert capsys.readouterr().out.startswith("wrote ")
