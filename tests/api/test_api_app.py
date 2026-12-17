"""Tests for the inference service, through FastAPI's TestClient.

The pipeline is the real ``OhmSightPipeline`` with stand-in models, on drawn
photos: a tan resistor body with colored bands on a dark green ground. The
detector finds the tan pixels, the band localizer returns boxes where the
bands were drawn on the level crop, and the color classifier names the color
nearest each band crop's middle. Everything else runs for real: reading the
upload, the EXIF orientation, the level crop, the decoder and the answer.
"""

import io
import json
import logging
import os
import struct
import sys
import zlib

import numpy as np
import pytest
from fastapi import FastAPI, UploadFile
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from ohmsight.api import app as service
from ohmsight.api.app import REQUEST_ID_HEADER, StartupError, create_app
from ohmsight.api.errors import FAILURE_CODES, ErrorCode
from ohmsight.api.openapi import predict_examples
from ohmsight.api.schemas import ErrorResponse, PredictResponse
from ohmsight.api.settings import ServiceSettings
from ohmsight.api.upload import FORM_OVERHEAD, sniff
from ohmsight.color import CLASSES
from ohmsight.decode import Color
from ohmsight.pipeline import Failure, OhmSightPipeline, PipelineSettings
from ohmsight.vision.crop import MARGIN

GROUND = (40, 70, 50)  # dark green
BODY = (215, 185, 140)  # tan
RGB = {
    Color.BLACK: (20, 20, 20),
    Color.BROWN: (110, 60, 20),
    Color.RED: (200, 30, 30),
    Color.ORANGE: (240, 130, 20),
    Color.YELLOW: (235, 210, 40),
    Color.GREEN: (40, 150, 60),
    Color.BLUE: (40, 80, 200),
    Color.VIOLET: (140, 60, 170),
    Color.GREY: (128, 128, 128),
    Color.WHITE: (245, 245, 245),
    Color.GOLD: (200, 160, 60),
    Color.SILVER: (190, 190, 200),
}
SPANS = ((0.15, 0.23), (0.30, 0.38), (0.45, 0.53), (0.75, 0.83))
YVRG = (Color.YELLOW, Color.VIOLET, Color.RED, Color.GOLD)  # 4.7 kΩ ±5%
SIZE = (400, 240)
BODY_BOX = (100, 95, 300, 145)  # left, top, right, bottom

MANIFEST = {
    "format": "ohmsight-models-1",
    "models": {
        "detector": {"file": "detector.onnx", "version": "20261216T171304Z"},
        "bands": {"file": "bands.onnx", "version": "20261216T174328Z"},
        "color": {"file": "color.onnx", "version": "20261216T180645Z"},
    },
}
METRICS = {
    "format": "ohmsight-web-metrics-1",
    "models": [
        {
            "stage": "Resistor detector",
            "file": "detector.onnx",
            "version": "20261216T171304Z",
        },
        {
            "stage": "Band localizer",
            "file": "bands.onnx",
            "version": "20261216T174328Z",
        },
        {
            "stage": "Color classifier",
            "file": "color.onnx",
            "version": "20261216T180645Z",
        },
    ],
    "headline": [],
}


# --- Drawn photos ---------------------------------------------------------------------


def drawn(colors=YVRG, size=SIZE, noise=False):
    """A level tan body with bands on a dark ground (noisy if asked)."""
    if noise:
        rng = np.random.default_rng(0)
        pixels = rng.integers(0, 90, (size[1], size[0], 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
    else:
        image = Image.new("RGB", size, GROUND)
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = BODY_BOX
    draw.rectangle((left, top, right - 1, bottom - 1), fill=BODY)
    length = right - left
    for color, (start, end) in zip(colors, SPANS, strict=True):
        draw.rectangle(
            (left + start * length, top, left + end * length - 1, bottom - 1),
            fill=RGB[color],
        )
    return image


def encoded(image, fmt="JPEG", **options):
    buffer = io.BytesIO()
    if fmt == "JPEG":
        options = {"quality": 95, "subsampling": 0, **options}
    image.save(buffer, fmt, **options)
    return buffer.getvalue()


def noise_png(width, height):
    """A PNG of random pixels: it hardly compresses, so its size is known."""
    pixels = np.random.default_rng(1).integers(0, 256, (height, width, 3), np.uint8)
    return encoded(Image.fromarray(pixels), "PNG")


def png_header(width, height):
    """A PNG that is only a header claiming width x height pixels."""

    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


# --- Stand-in models ------------------------------------------------------------------


class TanDetector:
    """Finds the box of the tan pixels: the drawn body."""

    def predict(self, image):
        near = np.abs(image.astype(int) - BODY).sum(axis=2) < 60
        ys, xs = np.nonzero(near)
        if len(xs) == 0:
            return np.zeros((0, 4)), np.zeros(0)
        box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
        return np.array([box], dtype=float), np.array([0.9])


class SpanBands:
    """Boxes where the drawn bands lie on the level crop (see test_pipeline.py)."""

    def predict(self, image):
        width, height = image.size
        length = width / (1 + 2 * MARGIN[0])
        boxes = [
            (
                width / 2 + (a - 0.5) * length,
                0.3 * height,
                width / 2 + (b - 0.5) * length,
                0.7 * height,
            )
            for a, b in SPANS
        ]
        return np.array(boxes, dtype=float), np.full(len(boxes), 0.9)


class PaletteColor:
    """Names the color nearest each band crop's middle pixel."""

    white_balance = "none"

    def probabilities(self, crops, gains):
        rows = []
        for crop in crops:
            middle = np.asarray(crop.convert("RGB"), dtype=float)[
                crop.height // 2, crop.width // 2
            ]
            nearest = min(CLASSES, key=lambda c: float(((middle - RGB[c]) ** 2).sum()))
            row = np.full(len(CLASSES), 0.1 / (len(CLASSES) - 1))
            row[CLASSES.index(nearest)] = 0.9
            rows.append(row)
        return np.array(rows).reshape(-1, len(CLASSES))


def stand_in(settings=None):
    return OhmSightPipeline(
        TanDetector(), SpanBands(), PaletteColor(), settings or PipelineSettings()
    )


class Failing:
    """A pipeline that raises ``error`` on every photo."""

    def __init__(self, error):
        self.error = error

    def predict(self, image):
        raise self.error


# --- The service ----------------------------------------------------------------------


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


def settings_for(workspace, **changes):
    return ServiceSettings(
        models_dir=workspace / "models",
        metrics_file=workspace / "reports" / "model_metrics_for_web.json",
        **changes,
    )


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


def post_image(client, data, name="photo.jpg", content_type="image/jpeg", **kwargs):
    return client.post(
        "/api/predict", files={"image": (name, data, content_type)}, **kwargs
    )


def assert_refused(response, status, code):
    assert response.status_code == status, response.text
    body = ErrorResponse.model_validate(response.json())
    assert body.ok is False
    assert body.error.code == code
    assert body.request_id == response.headers[REQUEST_ID_HEADER]
    return body.error.message


# --- A valid photo --------------------------------------------------------------------


def test_a_valid_photo_is_read(client):
    response = post_image(client, encoded(drawn()))

    assert response.status_code == 200
    body = PredictResponse.model_validate(response.json())
    assert body.ok and body.error is None
    assert body.request_id == response.headers[REQUEST_ID_HEADER]
    assert (body.image.width, body.image.height) == SIZE
    box = body.resistor.box
    assert (box.left, box.top, box.right, box.bottom) == pytest.approx(BODY_BOX, abs=2)
    assert body.resistor.score == pytest.approx(0.9)
    assert body.resistor.rotation_degrees == pytest.approx(0.0, abs=0.5)
    assert [band.color for band in body.bands] == list(YVRG)
    first = body.bands[0]
    assert len(first.probabilities) == 12
    assert first.probabilities[Color.YELLOW] == pytest.approx(0.9)
    assert len(first.corners) == 4
    assert first.gap is None and body.bands[1].gap > 0
    value = body.value
    assert value.text == "4.7 kΩ ±5%"
    assert value.ohms == 4700
    assert value.tolerance_percent == 5
    assert value.tempco_ppm_per_k is None
    assert value.band_count == 4
    assert value.unsure is False
    assert [step.meaning for step in value.steps] == [
        "digit 4",
        "digit 7",
        "× 100",
        "±5%",
    ]
    assert value.alternatives and value.alternatives[0].score < value.confidence
    assert 0 < body.confidence.overall <= 1
    assert body.confidence.detector == pytest.approx(0.9)
    stages = ["read", "prepare", "detect", "crop", "bands", "color", "decode", "total"]
    assert list(body.timings_ms) == stages
    assert body.timings_ms["total"] >= body.timings_ms["read"]


@pytest.mark.parametrize(
    ("fmt", "content_type", "options"),
    [
        ("PNG", "image/png", {}),
        ("WEBP", "image/webp", {"lossless": True}),
        # The bytes, not the declared type, choose the decoder.
        ("JPEG", "image/png", {}),
    ],
)
def test_png_and_webp_photos_are_read(client, fmt, content_type, options):
    response = post_image(
        client, encoded(drawn(), fmt, **options), content_type=content_type
    )

    assert response.status_code == 200
    assert response.json()["value"]["text"] == "4.7 kΩ ±5%"


def test_the_exif_orientation_is_applied(client):
    upright = drawn()
    exif = Image.Exif()
    exif[0x0112] = 6  # stored turned: shown after turning 90 degrees clockwise
    stored = encoded(upright.transpose(Image.Transpose.ROTATE_90), exif=exif.tobytes())

    body = post_image(client, stored).json()

    assert (body["image"]["width"], body["image"]["height"]) == SIZE
    box = body["resistor"]["box"]
    assert [box[k] for k in ("left", "top", "right", "bottom")] == pytest.approx(
        BODY_BOX, abs=2
    )
    assert body["value"]["text"] == "4.7 kΩ ±5%"


# --- Photos read without a trusted value ----------------------------------------------


def test_a_photo_without_a_resistor(client):
    response = post_image(client, encoded(Image.new("RGB", SIZE, GROUND)))

    assert response.status_code == 200
    body = PredictResponse.model_validate(response.json())
    assert body.ok is False
    assert body.error.code == ErrorCode.NO_RESISTOR
    assert body.error.message.startswith("no resistor found")
    assert body.resistor is None and body.bands == [] and body.value is None
    assert body.confidence is None
    assert list(body.timings_ms) == ["read", "prepare", "detect", "total"]


def test_a_low_confidence_reading_comes_with_its_best_guess(make_client):
    client = make_client(stand_in(PipelineSettings(min_confidence=0.99)))

    body = PredictResponse.model_validate(post_image(client, encoded(drawn())).json())

    assert body.ok is False
    assert body.error.code == ErrorCode.LOW_CONFIDENCE
    assert body.value.text == "4.7 kΩ ±5%"
    assert body.confidence.overall < 0.99


def test_every_failure_of_the_pipeline_has_its_own_code():
    assert set(FAILURE_CODES) == set(Failure)
    assert len(set(FAILURE_CODES.values())) == len(Failure)
    assert ErrorCode.INVALID_IMAGE not in FAILURE_CODES.values()
    assert ErrorCode.TOO_LARGE not in FAILURE_CODES.values()


# --- Refused uploads ------------------------------------------------------------------


def test_a_corrupt_file_is_refused(client):
    corrupt = b"\xff\xd8\xff\xe0" + bytes(range(256)) * 8

    message = assert_refused(post_image(client, corrupt), 400, "invalid_image")
    assert "cannot be read as a JPEG image" in message


def test_a_photo_cut_short_is_refused(client):
    whole = encoded(drawn(noise=True))

    message = assert_refused(
        post_image(client, whole[: len(whole) // 2]), 400, "invalid_image"
    )
    assert "damaged or cut short" in message


@pytest.mark.parametrize(
    ("data", "content_type", "says"),
    [
        (b"just some text", "text/plain", "sent as 'text/plain'"),
        (b"%PDF-1.7 not a photo", "application/pdf", "sent as 'application/pdf'"),
        (b"\xff\xd8\xff a jpeg", "", "sent as no type"),
        # Declared as a photo, but its first bytes are not one.
        (b"%PDF-1.7 not a photo", "image/jpeg", "does not start like one"),
        (b"GIF89a" + bytes(64), "image/png", "does not start like one"),
    ],
)
def test_a_file_of_the_wrong_type_is_refused(client, data, content_type, says):
    response = post_image(client, data, name="photo", content_type=content_type)

    message = assert_refused(response, 415, "invalid_image")
    assert says in message


def test_a_body_that_is_not_a_form_is_refused(client):
    response = client.post(
        "/api/predict",
        content=encoded(drawn()),
        headers={"content-type": "image/jpeg"},
    )

    message = assert_refused(response, 415, "invalid_image")
    assert "multipart/form-data" in message


def test_a_form_without_a_boundary_is_refused(client):
    response = client.post(
        "/api/predict", content=b"x", headers={"content-type": "multipart/form-data"}
    )

    assert_refused(response, 415, "invalid_image")


@pytest.mark.parametrize(
    ("kwargs", "says"),
    [
        (
            {
                "data": {"note": "hello"},
                "files": {"other": ("p.jpg", b"x", "image/jpeg")},
            },
            "no image field",
        ),
        (
            {
                "files": [
                    ("image", ("a.jpg", b"\xff\xd8\xff", "image/jpeg")),
                    ("image", ("b.jpg", b"\xff\xd8\xff", "image/jpeg")),
                ]
            },
            "more than one image field",
        ),
        ({"files": {"image": ("a.jpg", b"", "image/jpeg")}}, "the photo is empty"),
    ],
)
def test_a_form_without_one_photo_is_refused(client, kwargs, says):
    message = assert_refused(
        client.post("/api/predict", **kwargs), 400, "invalid_image"
    )
    assert says in message


@pytest.mark.parametrize(
    ("body", "says"),
    [
        (b"garbage, not a form", "not valid multipart/form-data"),
        (
            b'--b\r\nContent-Disposition: form-data; name="image"\r\n\r\n\xff\xd8\xff',
            "the form ends early",
        ),
    ],
)
def test_a_broken_form_is_refused(client, body, says):
    response = client.post(
        "/api/predict",
        content=body,
        headers={"content-type": "multipart/form-data; boundary=b"},
    )

    assert says in assert_refused(response, 400, "invalid_image")


def test_a_photo_over_the_size_limit_is_refused(make_client):
    client = make_client(max_upload_mb=0.01)  # 10,485 bytes
    photo = noise_png(80, 60)
    assert 10_485 < len(photo) < 10_485 + FORM_OVERHEAD  # caught in the image field

    message = assert_refused(
        post_image(client, photo, content_type="image/png"), 413, "too_large"
    )
    assert "larger than 0.01 MB" in message


def test_a_body_over_the_limit_is_refused_by_its_declared_length(make_client):
    client = make_client(max_upload_mb=0.01)
    photo = noise_png(300, 200)
    assert len(photo) > 10_485 + FORM_OVERHEAD

    assert_refused(
        post_image(client, photo, content_type="image/png"), 413, "too_large"
    )


def test_a_streamed_body_over_the_limit_is_refused_while_it_streams(make_client):
    client = make_client(max_upload_mb=0.01)
    head = b'--b\r\nContent-Disposition: form-data; name="note"\r\n\r\n'

    def chunks():  # sent chunked: there is no Content-Length to check first
        yield head
        for _ in range(100):
            yield b"x" * 1024

    response = client.post(
        "/api/predict",
        content=chunks(),
        headers={"content-type": "multipart/form-data; boundary=b"},
    )

    assert_refused(response, 413, "too_large")


def test_a_photo_over_the_pixel_limit_is_refused_before_it_is_decoded(client):
    header = png_header(10_000, 5_000)  # 50 megapixels in 45 bytes

    message = assert_refused(
        post_image(client, header, content_type="image/png"), 413, "too_large"
    )
    assert "10000 x 5000 pixels; the limit is 40 megapixels" in message


def test_a_decompression_bomb_is_refused(client):
    header = png_header(100_000, 100_000)  # Pillow itself refuses to open it

    message = assert_refused(
        post_image(client, header, content_type="image/png"), 413, "too_large"
    )
    assert "far too many pixels" in message


def test_the_pixel_limit_can_be_set(make_client):
    client = make_client(max_megapixels=0.05)

    message = assert_refused(post_image(client, encoded(drawn())), 413, "too_large")
    assert "400 x 240 pixels; the limit is 0.05 megapixels" in message


# --- Failures of the pipeline ---------------------------------------------------------


def test_an_image_the_pipeline_cannot_use_is_refused(make_client):
    client = make_client(Failing(ValueError("cannot convert this mode")))

    message = assert_refused(post_image(client, encoded(drawn())), 400, "invalid_image")
    assert message == "the photo cannot be read: cannot convert this mode"


def test_a_failure_of_the_service_is_an_internal_error(make_client, caplog):
    client = make_client(Failing(RuntimeError("boom")))

    with caplog.at_level(logging.INFO, logger="ohmsight.api"):
        response = post_image(client, encoded(drawn()))

    assert_refused(response, 500, "internal_error")
    failed = [r for r in caplog.records if r.message == "the pipeline failed"]
    assert len(failed) == 1
    assert failed[0].exc_info[1].args == ("boom",)
    assert failed[0].request_id == response.headers[REQUEST_ID_HEADER]


# --- Health and model info ------------------------------------------------------------


def test_health(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert 0 <= body["uptime_seconds"] < 60


def test_model_info_reads_the_manifest_and_the_metrics(client):
    body = client.get("/api/model-info").json()

    assert body["manifest"] == MANIFEST
    assert body["metrics"] == METRICS
    assert body["metrics_missing"] is None
    assert body["metrics_match_models"] is True


def test_model_info_reads_the_metrics_at_each_request(client, workspace):
    metrics = workspace / "reports" / "model_metrics_for_web.json"
    changed = {**METRICS, "models": [{**METRICS["models"][0], "version": "older"}]}
    metrics.write_text(json.dumps(changed), encoding="utf-8")

    body = client.get("/api/model-info").json()

    assert body["metrics"] == changed
    assert body["metrics_match_models"] is False


@pytest.mark.parametrize(
    ("content", "missing"),
    [
        (None, "model_metrics_for_web.json not found: run make eval"),
        ("{not json", "model_metrics_for_web.json cannot be read (JSONDecodeError)"),
        ("[1, 2]", "model_metrics_for_web.json is not a JSON object"),
    ],
)
def test_model_info_without_usable_metrics(client, workspace, content, missing):
    metrics = workspace / "reports" / "model_metrics_for_web.json"
    if content is None:
        metrics.unlink()
    else:
        metrics.write_text(content, encoding="utf-8")

    body = client.get("/api/model-info").json()

    assert body["manifest"] == MANIFEST
    assert body["metrics"] is None
    assert body["metrics_missing"] == missing
    assert body["metrics_match_models"] is None


def test_metrics_without_models_cannot_be_matched(client, workspace):
    metrics = workspace / "reports" / "model_metrics_for_web.json"
    metrics.write_text(
        json.dumps({"format": "ohmsight-web-metrics-1"}), encoding="utf-8"
    )

    assert client.get("/api/model-info").json()["metrics_match_models"] is None


def test_metrics_match_compares_files_and_versions():
    served = {"models": {"a": {"file": "a.onnx", "version": "1"}, "b": "odd"}}

    assert service.metrics_match(
        {"models": [{"file": "a.onnx", "version": "1"}, 3]}, served
    )
    assert not service.metrics_match(
        {"models": [{"file": "a.onnx", "version": "2"}]}, served
    )
    assert service.metrics_match({"models": []}, {"models": []}) is None


# --- Starting -------------------------------------------------------------------------


def test_the_service_does_not_start_without_its_models(tmp_path, caplog):
    app = create_app(ServiceSettings(models_dir=tmp_path / "nowhere"))

    with (
        caplog.at_level(logging.ERROR, logger="ohmsight.api"),
        pytest.raises(StartupError) as raised,
        TestClient(app),
    ):
        pass  # pragma: no cover - never reached

    message = str(raised.value)
    assert message.startswith("cannot start the OhmSight API:")
    assert (
        "model_manifest.json not found: export the models with `make export-onnx`"
        in message
    )
    assert "set OHMSIGHT_API_MODELS_DIR to use another" in message
    assert [r.message for r in caplog.records if r.levelno == logging.ERROR] == [
        message
    ]


def test_the_service_does_not_start_with_a_broken_manifest(workspace):
    (workspace / "models" / "model_manifest.json").write_text("[]", encoding="utf-8")
    app = create_app(settings_for(workspace), loader=lambda _: stand_in())

    with pytest.raises(StartupError, match="is not a JSON object"), TestClient(app):
        pass  # pragma: no cover - never reached


def test_the_models_are_loaded_once_at_startup(workspace):
    loads = []

    def loader(settings):
        loads.append(settings.models_dir)
        return stand_in()

    with TestClient(create_app(settings_for(workspace), loader=loader)) as client:
        assert loads == [workspace / "models"]
        for _ in range(3):
            assert post_image(client, encoded(drawn())).status_code == 200
        client.get("/api/health")

    assert loads == [workspace / "models"]


# --- Request IDs, logs and privacy ----------------------------------------------------


def test_a_safe_request_id_of_the_caller_is_kept(client):
    response = client.get("/api/health", headers={REQUEST_ID_HEADER: "web-app.42_x"})

    assert response.headers[REQUEST_ID_HEADER] == "web-app.42_x"


@pytest.mark.parametrize("given", ["has space", "x" * 65, "semi;colon", ""])
def test_an_unsafe_request_id_is_replaced(client, given):
    response = client.get("/api/health", headers={REQUEST_ID_HEADER: given})

    new = response.headers[REQUEST_ID_HEADER]
    assert new != given and len(new) == 32 and int(new, 16) >= 0


def test_logs_carry_the_request_id_and_no_image_data(client, caplog):
    photo = encoded(drawn())
    with caplog.at_level(logging.INFO, logger="ohmsight.api"):
        response = post_image(client, photo, name="Jane-Doe-kitchen.jpg")

    request_id = response.headers[REQUEST_ID_HEADER]
    lines = [r for r in caplog.records if r.name == "ohmsight.api"]
    assert [r.request_id for r in lines] == [request_id, request_id]
    assert lines[0].getMessage() == (
        f"read a JPEG photo of 400 x 240 px, {len(photo)} bytes: value read"
    )
    assert lines[1].getMessage().startswith("POST /api/predict -> 200 in ")
    text = caplog.text
    assert "Jane-Doe" not in text
    assert photo[:64].hex() not in text and repr(photo[:16])[2:-1] not in text
    assert all(len(r.getMessage()) < 200 for r in lines)


def test_refusals_are_logged_with_their_code(client, caplog):
    with caplog.at_level(logging.INFO, logger="ohmsight.api"):
        post_image(client, b"some text", content_type="text/plain")

    refused = [
        r.getMessage() for r in caplog.records if r.getMessage().startswith("refused")
    ]
    # The type the client declared is quoted with repr(): one line, whatever it holds.
    assert refused == [
        "refused, invalid_image: the photo is sent as 'text/plain': send a JPEG,"
        " PNG or WebP image (image/jpeg, image/png, image/webp)"
    ]


def test_log_lines_outside_a_request_have_no_id(workspace, caplog):
    with (
        caplog.at_level(logging.INFO, logger="ohmsight.api"),
        TestClient(create_app(settings_for(workspace), loader=lambda _: stand_in())),
    ):
        pass

    loaded = [r for r in caplog.records if r.getMessage().startswith("models loaded")]
    assert [r.request_id for r in loaded] == ["-"]


def test_logging_is_set_up_once(workspace):
    create_app(settings_for(workspace))
    create_app(settings_for(workspace, log_level="WARNING"))

    logger = logging.getLogger("ohmsight.api")
    assert len(logger.handlers) == 1
    assert (
        len([f for f in logger.filters if isinstance(f, service._RequestIdFilter)]) == 1
    )
    assert logger.level == logging.WARNING
    logger.setLevel(logging.INFO)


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


sys.addaudithook(
    _audit
)  # audit hooks stay for the whole test run: inert unless recording


@pytest.fixture
def file_writes():
    """Every file opened for writing during the test (all threads)."""
    global _RECORDED
    _RECORDED = []
    try:
        yield _RECORDED
    finally:
        _RECORDED = None


def test_the_check_for_written_files_works(file_writes):
    # Starlette's own UploadFile spools a form file over 1 MiB to disk: the
    # very thing the service avoids. The check must see it.
    plain = FastAPI()

    @plain.post("/upload")
    async def upload(image: UploadFile):
        return {"size": len(await image.read())}

    big = os.urandom(2 * 1024 * 1024)
    with TestClient(plain) as client:
        assert client.post("/upload", files={"image": ("a.bin", big)}).json() == {
            "size": len(big)
        }

    assert file_writes  # the temporary file Starlette wrote the upload to


def test_no_file_is_written_while_a_photo_is_read(client, file_writes):
    photo = encoded(drawn(size=(1000, 800), noise=True), "PNG")
    assert len(photo) > 1024 * 1024  # larger than Starlette's in-memory spool

    response = post_image(client, photo, content_type="image/png")

    assert response.status_code == 200
    assert response.json()["value"]["text"] == "4.7 kΩ ±5%"
    assert file_writes == []


def test_no_file_is_written_when_a_photo_is_refused(client, file_writes):
    responses = [
        post_image(client, b"\xff\xd8\xff" + os.urandom(2 * 1024 * 1024)),
        post_image(client, os.urandom(9 * 1024 * 1024)),
    ]

    assert [r.status_code for r in responses] == [400, 413]
    assert file_writes == []


# --- CORS -----------------------------------------------------------------------------


def test_cors_answers_the_configured_origins_only(client):
    allowed = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    other = client.get("/api/health", headers={"Origin": "http://evil.example"})

    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "x-request-id" in allowed.headers["access-control-expose-headers"].lower()
    assert "access-control-allow-origin" not in other.headers


def test_cors_preflight(client):
    def preflight(origin):
        return client.options(
            "/api/predict",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )

    allowed, other = (
        preflight("http://127.0.0.1:5173"),
        preflight("http://evil.example"),
    )

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"
    assert other.status_code == 400
    assert "access-control-allow-origin" not in other.headers


def test_no_origin_is_allowed_when_none_is_configured(make_client):
    client = make_client(cors_origins=())

    response = client.get("/api/health", headers={"Origin": "http://localhost:5173"})

    assert "access-control-allow-origin" not in response.headers


# --- The API docs ---------------------------------------------------------------------


def test_the_api_docs(client):
    schema = client.get("/api/openapi.json").json()

    assert schema["info"]["title"] == "OhmSight API"
    assert schema["info"]["version"]
    description = schema["info"]["description"]
    for code in ErrorCode:
        assert f"`{code}`" in description
    assert "8 MB and 40 megapixels" in description
    predict = schema["paths"]["/api/predict"]["post"]
    form = predict["requestBody"]["content"]["multipart/form-data"]["schema"]
    assert form["required"] == ["image"]
    assert form["properties"]["image"]["format"] == "binary"
    assert set(predict["responses"]) == {"200", "400", "413", "415", "500"}
    examples = predict["responses"]["200"]["content"]["application/json"]["examples"]
    assert set(examples) == {"value", "low_confidence", "no_resistor"}
    for status in ("400", "413", "415", "500"):
        content = predict["responses"][status]["content"]["application/json"]
        for example in content["examples"].values():
            ErrorResponse.model_validate(example["value"])
    assert client.get("/api/docs").status_code == 200
    assert client.get("/api/redoc").status_code == 200


def test_the_examples_are_answers_the_service_could_send():
    examples = predict_examples()

    answers = {
        name: PredictResponse.model_validate(e["value"]) for name, e in examples.items()
    }
    assert answers["value"].ok and answers["value"].value.text == "4.7 kΩ ±5%"
    guess = answers["low_confidence"]
    assert guess.error.code == ErrorCode.LOW_CONFIDENCE
    assert guess.value.unsure and guess.value.alternatives[0].text == "47 kΩ ±5%"
    assert guess.error.message.startswith("low confidence: best guess 4.7 kΩ ±5%")
    assert answers["no_resistor"].error.code == ErrorCode.NO_RESISTOR
    assert all("not measurements" in e["summary"] for e in examples.values())


def test_magic_bytes():
    assert sniff(b"\xff\xd8\xff\xe0").name == "JPEG"
    assert sniff(b"\x89PNG\r\n\x1a\n").name == "PNG"
    assert sniff(b"RIFF\x00\x00\x00\x00WEBPVP8 ").name == "WebP"
    assert sniff(b"RIFF\x00\x00\x00\x00WAVEfmt ") is None
    assert sniff(b"") is None
