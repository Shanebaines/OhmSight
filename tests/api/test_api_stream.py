"""Tests for WS /api/stream: live frames, smoothing, frame dropping and limits.

The pipeline is the real ``OhmSightPipeline`` with stand-in models on drawn
frames (standins.py). ``Gated`` holds a frame in the pipeline until the test
lets it go: that is how a pipeline slower than the frames is simulated.
"""

import json
import logging

import numpy as np
import pytest
from PIL import Image
from standins import GROUND, SIZE, Failing, Gated, drawn, encoded, stand_in
from starlette.websockets import WebSocketDisconnect

from ohmsight.api import logs
from ohmsight.api.errors import ApiError
from ohmsight.api.logs import REQUEST_ID_HEADER
from ohmsight.api.schemas import StreamAck, StreamError, StreamResult
from ohmsight.api.stream import RateLimit, ResetCommand, parse_command

FRAME = encoded(drawn())  # 4.7 kΩ ±5%
BLANK = encoded(Image.new("RGB", SIZE, GROUND))  # no resistor
VALUE = "4.7 kΩ ±5%"


def open_stream(client, **headers):
    return client.websocket_connect("/api/stream", headers=headers)


def result(ws):
    return StreamResult.model_validate(ws.receive_json())


def ack(ws):
    return StreamAck.model_validate(ws.receive_json())


def error(ws):
    return StreamError.model_validate(ws.receive_json())


def settings(ws, lock_after):
    ws.send_text(json.dumps({"type": "settings", "lock_after": lock_after}))
    return ack(ws)


def closed(ws):
    """The code and reason the service closed the stream with."""
    with pytest.raises(WebSocketDisconnect) as raised:
        ws.receive_json()
    return raised.value.code, raised.value.reason


# --- Results --------------------------------------------------------------------------


def test_each_frame_gets_a_result_with_its_id(client):
    with open_stream(client) as ws:
        answers = []
        for _ in range(3):
            ws.send_bytes(FRAME)
            answers.append(result(ws))

    assert [a.frame_id for a in answers] == [1, 2, 3]
    first = answers[0]
    # The same answer as POST /api/predict ...
    assert first.ok and first.error is None
    assert first.value.text == VALUE
    assert [band.color for band in first.bands] == ["yellow", "violet", "red", "gold"]
    assert set(first.timings_ms) >= {"read", "detect", "decode", "total"}
    # ... plus the frame, the smoothing and the counts.
    assert first.type == "result"
    assert first.waited_ms >= 0
    assert first.smoothing.value == VALUE
    assert answers[-1].frames.model_dump() == {
        "received": 3,
        "read": 3,
        "dropped": 0,
        "over_rate": 0,
        "rejected": 0,
    }


def test_the_request_id_is_the_streams_own(client):
    with open_stream(client, **{REQUEST_ID_HEADER: "cam-7"}) as ws:
        headers = {k.decode().lower(): v.decode() for k, v in ws.extra_headers}
        ws.send_bytes(FRAME)
        first = result(ws)
        ws.send_text("reset")
        acked = ack(ws)

    assert headers[REQUEST_ID_HEADER.lower()] == "cam-7"
    assert first.request_id == acked.request_id == "cam-7"


# --- Smoothing and the lock -----------------------------------------------------------


def test_the_stream_locks_after_k_consistent_frames(client):
    with open_stream(client) as ws:
        assert settings(ws, 3).smoothing.lock_after == 3
        states = []
        for frame in (FRAME, FRAME, FRAME, FRAME, BLANK):
            ws.send_bytes(frame)
            states.append(result(ws).smoothing)

    assert [s.locked for s in states] == [False, False, True, True, False]
    assert [s.streak for s in states] == [1, 2, 3, 4, 0]
    assert [s.lock_progress for s in states] == pytest.approx([1 / 3, 2 / 3, 1, 1, 0])
    assert [s.value for s in states] == [VALUE] * 5  # the vote outlasts one blank
    assert [s.votes for s in states] == [1, 2, 3, 4, 4]
    assert states[3].support > states[4].support > 0  # the blank weighs nothing


def test_reset_starts_the_smoothing_again(client):
    with open_stream(client) as ws:
        settings(ws, 2)
        for _ in range(2):
            ws.send_bytes(FRAME)
            locked = result(ws).smoothing
        ws.send_text(json.dumps({"type": "reset"}))
        after_reset = ack(ws)
        ws.send_bytes(FRAME)
        again = result(ws).smoothing

    assert locked.locked
    assert after_reset.command == "reset"
    assert after_reset.smoothing.value is None
    assert not after_reset.smoothing.locked and after_reset.smoothing.streak == 0
    assert after_reset.smoothing.lock_after == 2  # settings outlast a reset
    assert again.streak == 1 and not again.locked and again.value == VALUE


def test_frames_received_before_a_reset_do_not_vote(make_client):
    gated = Gated(stand_in())
    client = make_client(gated)
    with open_stream(client) as ws:
        ws.send_bytes(FRAME)
        assert gated.started.wait(5)
        ws.send_text("reset")  # while frame 1 is in the pipeline
        ack(ws)
        gated.gate.set()
        late = result(ws)
        ws.send_bytes(FRAME)
        fresh = result(ws)

    assert late.frame_id == 1 and late.value.text == VALUE
    assert late.smoothing.value is None and late.smoothing.streak == 0
    assert fresh.smoothing.value == VALUE and fresh.smoothing.streak == 1


# --- Latest frame wins ----------------------------------------------------------------


def test_the_latest_frame_wins_when_the_pipeline_is_slower(make_client):
    gated = Gated(stand_in())
    client = make_client(gated)
    with open_stream(client) as ws:
        ws.send_bytes(FRAME)
        assert gated.started.wait(5)  # frame 1 is in the pipeline, held
        for _ in range(8):  # frames 2 to 9 arrive meanwhile
            ws.send_bytes(FRAME)
        # The answer to a command comes after the frames before it are taken.
        waiting = settings(ws, 8).frames
        gated.gate.set()
        first, latest = result(ws), result(ws)

    # Each new frame replaced the one waiting: 2 to 8 were never read.
    assert waiting.received == 9 and waiting.dropped == 7 and waiting.read == 0
    assert [first.frame_id, latest.frame_id] == [1, 9]
    assert latest.frames.model_dump() == {
        "received": 9,
        "read": 2,
        "dropped": 7,
        "over_rate": 0,
        "rejected": 0,
    }
    assert latest.waited_ms > 0  # it waited for frame 1, and only for frame 1


def test_frames_over_the_rate_are_dropped(make_client):
    client = make_client(stream_max_fps=0.1)  # one frame, then one per 10 s
    with open_stream(client) as ws:
        for _ in range(3):
            ws.send_bytes(FRAME)
        ws.send_text("reset")
        messages = [ws.receive_json(), ws.receive_json()]  # in either order

    answers = {m["type"]: m for m in messages}
    assert answers["result"]["frame_id"] == 1
    assert answers["ack"]["frames"]["over_rate"] == 2
    assert answers["ack"]["frames"]["received"] == 3


def test_the_rate_limit_is_a_token_bucket():
    now = [0.0]
    limit = RateLimit(2.0, clock=lambda: now[0])

    assert [limit.allow() for _ in range(3)] == [True, True, False]  # a burst of 2
    now[0] = 0.4  # 0.8 of a token back
    assert not limit.allow()
    now[0] = 0.5  # a whole token
    assert limit.allow()
    now[0] = 100.0  # tokens never pile up beyond a second's worth
    assert [limit.allow() for _ in range(3)] == [True, True, False]
    slow = RateLimit(0.5, clock=lambda: now[0])
    assert slow.allow() and not slow.allow()  # a slow rate still lets one through


# --- Refused frames -------------------------------------------------------------------


def test_an_oversized_frame_is_refused_and_closes_the_stream(make_client):
    client = make_client(stream_max_frame_mb=0.01)  # 10,485 bytes
    pixels = np.random.default_rng(2).integers(0, 256, (200, 200, 3), np.uint8)
    big = encoded(Image.fromarray(pixels))
    assert len(big) > 10_485

    with open_stream(client) as ws:
        ws.send_bytes(big)
        refused = error(ws)
        code, reason = closed(ws)

    assert refused.frame_id == 1
    assert refused.error.code == "too_large"
    assert "larger than 0.01 MB" in refused.error.message
    assert code == 1009
    assert reason == "frame 1 is larger than 0.01 MB"


@pytest.mark.parametrize(
    ("frame", "says"),
    [
        (encoded(drawn(), "PNG"), "frame 1 is not a JPEG"),
        (b"\xff\xd8\xff\xe0" + bytes(range(256)) * 4, "damaged or cut short"),
    ],
)
def test_a_frame_that_cannot_be_read_is_refused_and_the_stream_goes_on(
    client, frame, says
):
    with open_stream(client) as ws:
        ws.send_bytes(frame)
        refused = error(ws)
        ws.send_bytes(FRAME)
        then = result(ws)

    assert refused.frame_id == 1 and refused.error.code == "invalid_image"
    assert says in refused.error.message
    assert then.frame_id == 2 and then.ok
    assert then.frames.rejected == 1 and then.frames.read == 1


def test_a_frame_with_too_many_pixels_is_refused(make_client):
    client = make_client(max_megapixels=0.05)
    with open_stream(client) as ws:
        ws.send_bytes(FRAME)  # 400 x 240 = 0.096 megapixels
        refused = error(ws)

    assert refused.error.code == "too_large"
    assert "400 x 240 pixels" in refused.error.message


def test_a_frame_the_pipeline_cannot_use_is_refused(make_client):
    client = make_client(Failing(ValueError("cannot convert")))
    with open_stream(client) as ws:
        ws.send_bytes(FRAME)
        refused = error(ws)
        ws.send_text("reset")
        assert ack(ws).frames.rejected == 1  # still open

    assert refused.error.message == "the photo cannot be read: cannot convert"


def test_a_failure_of_the_service_closes_the_stream(make_client, caplog):
    client = make_client(Failing(RuntimeError("boom")))
    with (
        caplog.at_level(logging.INFO, logger="ohmsight.api"),
        open_stream(client) as ws,
    ):
        ws.send_bytes(FRAME)
        refused = error(ws)
        code, reason = closed(ws)

    assert refused.error.code == "internal_error"
    assert (code, reason) == (1011, "the service failed")
    assert any(
        r.message == "the pipeline failed" and r.exc_info for r in caplog.records
    )


# --- Commands -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("hello", "Invalid JSON"),
        (
            '{"type": "settings", "lock_after": 1}',
            "lock_after: Input should be greater",
        ),
        ('{"type": "settings", "lock_after": 31}', "lock_after: Input should be less"),
        (
            '{"type": "settings", "lock_after": "5"}',
            "lock_after: Input should be a valid",
        ),
        ('{"type": "settings"}', "lock_after: Field required"),
        ('{"type": "jump"}', "does not match any of the expected tags"),
        ('{"type": "reset", "now": true}', "now: Extra inputs are not permitted"),
        ("[1]", "Input should be an object"),
        ("reset " * 300, "longer than 1024 characters"),
    ],
)
def test_a_bad_command_is_answered_with_an_error(client, text, says):
    with open_stream(client) as ws:
        ws.send_text(text)
        refused = error(ws)
        ws.send_text(" reset\n")  # the stream is still open
        assert ack(ws).command == "reset"

    assert refused.frame_id is None
    assert refused.error.code == "invalid_command"
    assert says in refused.error.message
    assert refused.error.message.endswith(
        'send reset, or {"type": "settings", "lock_after": n} with n from 2 to 30'
    )


def test_commands_parse():
    assert parse_command("reset") == ResetCommand(type="reset")
    assert parse_command('{"type": "settings", "lock_after": 30}').lock_after == 30
    with pytest.raises(ApiError):
        parse_command('{"type": "settings", "lock_after": 4.0}')


# --- Connections ----------------------------------------------------------------------


def test_an_idle_stream_is_closed(make_client):
    client = make_client(stream_idle_seconds=0.2)
    with open_stream(client) as ws:
        assert closed(ws) == (1000, "idle: no message for 0.2 s")


def test_streams_past_the_limit_are_turned_away(make_client):
    client = make_client(max_streams=1)
    with open_stream(client) as first:
        with open_stream(client) as second:
            code, reason = closed(second)
        first.send_bytes(FRAME)
        assert result(first).ok  # the open one is not disturbed
    with open_stream(client) as later:  # the first one closed: room again
        later.send_bytes(FRAME)
        assert result(later).ok

    assert code == 1013
    assert reason == "too many streams: at most 1 at once; try again later"


def test_pages_of_other_origins_are_refused(client):
    with open_stream(client, origin="http://localhost:5173") as ws:  # allowed
        ws.send_bytes(FRAME)
        assert result(ws).ok
    with (
        pytest.raises(WebSocketDisconnect) as raised,
        open_stream(client, origin="http://evil.example"),
    ):
        pass  # pragma: no cover - never reached

    assert raised.value.code == 1008


# --- Privacy and logs -----------------------------------------------------------------


def test_no_file_is_written_during_a_stream(client, file_writes):
    with open_stream(client) as ws:
        for _ in range(3):
            ws.send_bytes(FRAME)
            assert result(ws).ok

    assert file_writes == []


def test_uvicorns_handshake_lines_are_kept_out_of_the_log(client):
    uvicorn_log = logging.getLogger(logs.UVICORN_LOGGER)

    def record(msg, *args):
        return uvicorn_log.makeRecord(
            uvicorn_log.name, logging.INFO, __file__, 1, msg, args, None
        )

    for line in ("[accepted]", "403", "%d"):
        handshake = record(f'%s - "WebSocket %s" {line}', "10.0.0.7:5100", "/api/s")
        assert not uvicorn_log.filter(handshake)
    assert uvicorn_log.filter(record("Uvicorn running on %s", "http://127.0.0.1"))
    logs.configure_logging("INFO")  # again: the filter is added once
    handshake_filters = [
        item for item in uvicorn_log.filters if isinstance(item, logs._HandshakeFilter)
    ]
    assert len(handshake_filters) == 1


def test_a_stream_is_logged_with_its_id_and_counts(client, caplog):
    with caplog.at_level(logging.INFO, logger="ohmsight.api"):
        with open_stream(client, **{REQUEST_ID_HEADER: "cam-9"}) as ws:
            ws.send_bytes(FRAME)
            result(ws)
            ws.send_bytes(b"not a jpeg")
            error(ws)
        with (
            pytest.raises(WebSocketDisconnect),
            open_stream(client, origin="http://evil.example"),
        ):
            pass  # pragma: no cover - never reached
    lines = [(r.request_id, r.getMessage()) for r in caplog.records]

    assert (
        "cam-9",
        "stream refused invalid_image: frame 2 is not a JPEG: send each"
        " frame as a binary message holding a JPEG",
    ) in lines
    assert (
        "cam-9",
        "stream ended (the client closed it): 2 frames received, 1 read,"
        " 0 dropped, 0 over the rate, 1 rejected",
    ) in lines
    ended = [m for i, m in lines if i == "cam-9" and m.startswith("WS /api/stream")]
    assert len(ended) == 1 and ended[0].startswith(
        "WS /api/stream -> closed by the client"
    )
    refused = [m for _, m in lines if m.startswith("stream refused: origin")]
    assert refused == ["stream refused: origin 'http://evil.example' is not allowed"]
    assert any(m.startswith("WS /api/stream -> 1008") for _, m in lines)
