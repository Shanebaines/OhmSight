"""scripts/stream_client.py against the service running in uvicorn.

The service runs in a thread on a free port, with the stand-in pipeline
(standins.py), so the client talks real WebSockets to it.
"""

import socket
import threading
import time

import numpy as np
import pytest
import uvicorn
from PIL import Image
from standins import Gated, drawn, encoded, settings_for, stand_in

import stream_client as sc
from ohmsight.api.app import create_app
from ohmsight.api.logs import configure_logging


@pytest.fixture(autouse=True)
def service_logs():
    """Make the service's stderr log handler before capsys swaps stderr.

    The server thread can log after a test ends: its handler must not hold
    that test's captured stream, which is closed by then.
    """
    configure_logging("INFO")


@pytest.fixture
def serve(workspace):
    """Start the service in uvicorn; returns the stream's URL."""
    running = []

    def start(pipeline=None, **changes):
        app = create_app(
            settings_for(workspace, **changes),
            loader=lambda _: pipeline or stand_in(),
        )
        server = uvicorn.Server(
            uvicorn.Config(app, log_config=None, log_level="info", lifespan="on")
        )
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        running.append((server, thread, sock))
        deadline = time.monotonic() + 10
        while not server.started:
            assert time.monotonic() < deadline, "the service did not start"
            time.sleep(0.01)
        return f"ws://127.0.0.1:{sock.getsockname()[1]}/api/stream"

    yield start
    for server, thread, sock in running:
        server.should_exit = True
        thread.join(10)
        sock.close()


def client_errors(err):
    """The client's own lines on stderr (the service logs there too)."""
    return [line for line in err.splitlines() if line.startswith("error: ")]


@pytest.fixture
def photos(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    (folder / "a.jpg").write_bytes(encoded(drawn()))
    drawn().save(folder / "b.png")  # turned into a JPEG in memory
    return folder


def test_the_client_streams_a_folder_and_sees_the_lock(serve, photos, capsys, caplog):
    url = serve(stream_max_fps=120)
    status = sc.main(
        [str(photos), "--url", url, "--fps", "20", "--loops", "4", "--lock-after", "3"]
    )
    out, err = capsys.readouterr()
    lines = out.splitlines()

    assert (status, client_errors(err)) == (0, [])
    assert lines[0] == f"streaming 2 photos x 4 to {url} at 20 frames a second"
    assert lines[1] == "settings acknowledged: lock after 3, 0 frames received so far"
    results = [line for line in lines if line.startswith("frame ")]
    assert results and all("4.7 kΩ ±5%" in line for line in results)
    assert any("LOCKED" in line for line in results)
    assert any(line.startswith("first locked at frame ") for line in lines)
    assert "settings acknowledged: lock after 3, 8 frames received so far" in lines
    summary = next(line for line in lines if line.startswith("sent "))
    assert summary.startswith("sent 8 of 8 frames in ")
    assert lines[-1].startswith("at the end: 4.7 kΩ ±5%, locked (votes ")
    # The log has the service's line about the stream, not uvicorn's handshake
    # line with the client's address.
    logged = [(r.name, r.getMessage()) for r in caplog.records]
    assert ("uvicorn.error", "Application startup complete.") in logged
    assert not [m for name, m in logged if "127.0.0.1" in m]
    assert any(
        m.startswith("WS /api/stream -> closed by the client") for _, m in logged
    )


def test_the_client_tells_why_the_service_closed_the_stream(serve, tmp_path, capsys):
    url = serve(stream_max_frame_mb=0.01)
    folder = tmp_path / "big"
    folder.mkdir()
    pixels = np.random.default_rng(3).integers(0, 256, (200, 200, 3), np.uint8)
    (folder / "noise.jpg").write_bytes(encoded(Image.fromarray(pixels)))

    status = sc.main([str(folder), "--url", url])
    out, err = capsys.readouterr()

    assert status == 1
    assert (
        "frame    1  refused: too_large: frame 1 is larger than 0.01 MB: send"
        " smaller frames (a lower resolution or JPEG quality)"
    ) in out.splitlines()
    assert client_errors(err) == [
        "error: the service closed the stream with code 1009:"
        " frame 1 is larger than 0.01 MB"
    ]


def test_the_client_stops_when_the_service_refuses_the_settings(serve, photos, capsys):
    url = serve()
    status = sc.main([str(photos), "--url", url, "--lock-after", "50"])
    out, err = capsys.readouterr()

    assert status == 1
    assert "refused: invalid_command: not a command (settings.lock_after: " in out
    assert "sent " not in out  # no frame was sent: no summary
    assert client_errors(err) == ["error: the service refused the settings"]


def test_the_client_gives_up_when_no_answer_comes(serve, photos, capsys):
    gated = Gated(stand_in())
    url = serve(gated)
    try:
        status = sc.main([str(photos), "--url", url, "--wait", "0.5"])
    finally:
        gated.gate.set()
    out, err = capsys.readouterr()

    assert status == 1
    assert "sent 2 of 2 frames" in out
    assert client_errors(err) == [
        "error: no answer for 0.5 s; 0 of 2 frames accounted for"
    ]


def test_the_client_tells_when_there_is_no_service(photos, capsys):
    with socket.socket() as sock:  # a port nothing listens on
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"ws://127.0.0.1:{port}/api/stream"

    status = sc.main([str(photos), "--url", url, "--wait", "2"])
    out, err = capsys.readouterr()

    assert status == 1
    [line] = client_errors(err)
    assert line.startswith(f"error: cannot open a stream at {url}: ")
    assert out == f"streaming 2 photos x 1 to {url} at 15 frames a second\n"
