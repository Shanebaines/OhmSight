"""Tests for scripts/stream_client.py's parts, without a service.

tests/api/test_api_stream_client.py runs the whole client against the
service in uvicorn.
"""

import io
import threading

import pytest
from PIL import Image
from websockets.exceptions import ConnectionClosed
from websockets.frames import Close

import stream_client as sc


def jpeg(size=(32, 24), color=(200, 30, 30)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "JPEG")
    return buffer.getvalue()


def result(frame_id=1, value="4.7 kΩ ±5%", error=None, locked=False, streak=1):
    return {
        "type": "result",
        "frame_id": frame_id,
        "value": None if value is None else {"text": value},
        "error": error,
        "smoothing": {
            "value": value,
            "votes": 1,
            "window": 12,
            "locked": locked,
            "streak": streak,
            "lock_after": 3,
        },
        "frames": {
            "received": frame_id,
            "read": frame_id,
            "dropped": 0,
            "over_rate": 0,
            "rejected": 0,
        },
    }


# --- Frames ---------------------------------------------------------------------------


def test_the_photos_of_a_folder_are_listed_by_name(tmp_path):
    for name in ("b.JPG", "a.png", "c.webp", "notes.txt", "d.bmp", "e.jpeg"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "sub.jpg").mkdir()

    assert [p.name for p in sc.image_files(tmp_path)] == [
        "a.png",
        "b.JPG",
        "c.webp",
        "d.bmp",
        "e.jpeg",
    ]


def test_a_folder_without_photos_is_refused(tmp_path):
    (tmp_path / "notes.txt").write_text("x")

    with pytest.raises(sc.ClientError, match="holds no photo"):
        sc.image_files(tmp_path)
    with pytest.raises(sc.ClientError, match="is not a folder"):
        sc.image_files(tmp_path / "notes.txt")


def test_a_jpeg_is_sent_as_it_is(tmp_path):
    path = tmp_path / "a.png"  # the bytes decide, not the name
    path.write_bytes(jpeg())

    assert sc.jpeg_frame(path) == jpeg()


def test_other_photos_become_jpegs_in_memory(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGBA", (40, 30), (10, 200, 10, 128)).save(path)
    exif = Image.Exif()
    exif[0x0112] = 6  # turned: shown upright, it is 30 x 40
    turned = tmp_path / "b.webp"
    Image.new("RGB", (40, 30)).save(turned, exif=exif)

    frame = sc.jpeg_frame(path)
    with Image.open(io.BytesIO(frame)) as image:
        assert image.format == "JPEG" and image.size == (40, 30)
    with Image.open(io.BytesIO(sc.jpeg_frame(turned))) as image:
        assert image.size == (30, 40)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.png", "b.webp"]


def test_a_file_that_is_not_an_image_is_refused(tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(b"not an image")

    with pytest.raises(sc.ClientError, match=r"a\.png cannot be read as an image"):
        sc.jpeg_frame(path)


# --- Sending --------------------------------------------------------------------------


class Recorder:
    def __init__(self, fail_after=None):
        self.sent = []
        self.fail_after = fail_after

    def send(self, message):
        if self.fail_after is not None and len(self.sent) >= self.fail_after:
            raise ConnectionClosed(Close(1009, "too big"), None)
        self.sent.append(message)


def test_the_frames_are_sent_loops_times_then_the_settings():
    connection, times = Recorder(), sc.SendTimes()

    sc.send_frames(connection, [b"a", b"b"], 3, 1000.0, 5, times, threading.Event())

    assert connection.sent == [b"a", b"b"] * 3 + [sc.settings_command(5)]
    assert sc.settings_command(5) == '{"type": "settings", "lock_after": 5}'
    assert [times.sent_at(i) is not None for i in range(1, 8)] == [True] * 6 + [False]
    assert times.span()[0] == 6


def test_the_frames_are_paced_at_the_rate():
    now = [0.0]
    pauses = []

    class Stop(threading.Event):
        def wait(self, timeout=None):
            pauses.append(timeout)
            now[0] += timeout
            return False

    times = sc.SendTimes()
    sc.send_frames(Recorder(), [b"a"], 4, 2.0, 5, times, Stop(), clock=lambda: now[0])

    assert pauses == [0.0, 0.5, 0.5, 0.5]
    assert times.span() == (4, 1.5)


def test_sending_stops_when_asked_or_when_the_stream_closes():
    stop = threading.Event()
    stop.set()
    connection = Recorder()
    sc.send_frames(connection, [b"a"], 3, 1000.0, 5, sc.SendTimes(), stop)
    closing = Recorder(fail_after=1)
    sc.send_frames(closing, [b"a"], 3, 1000.0, 5, sc.SendTimes(), threading.Event())

    assert connection.sent == []
    assert closing.sent == [b"a"]


def test_no_frame_sent_spans_nothing():
    assert sc.SendTimes().span() == (0, 0.0)


# --- Receiving ------------------------------------------------------------------------


def test_the_tally_follows_the_counts_and_the_lock():
    tally = sc.Tally(total=3)
    tally.add(result(1, streak=1), 120.0)
    tally.add(result(3, locked=True, streak=3), None)
    tally.add({"type": "ack", "frames": {**result(2)["frames"], "dropped": 1}}, None)
    late = result(2, locked=True, streak=2)  # passed by frame 3's
    tally.add(late, 90.0)

    assert tally.latencies_ms == [120.0, 90.0]
    assert tally.first_lock == 3
    assert tally.counts == {
        "received": 3,
        "read": 3,
        "dropped": 1,
        "over_rate": 0,
        "rejected": 0,
    }
    assert tally.accounted == 4 and tally.settled


def test_the_tally_is_settled_only_when_every_frame_is_accounted_for():
    tally = sc.Tally(total=3)
    tally.add({"type": "error", "frame_id": 1, "error": {"code": "x"}}, None)
    assert not tally.settled
    tally.add(result(2), 10.0)  # 2 received, 2 read
    assert not tally.settled and tally.smoothing is not None
    tally.add({"type": "ack", "frames": {**result(3)["frames"], "read": 2}}, None)
    assert not tally.settled  # frame 3 is still in the pipeline
    tally.add(result(3), 10.0)
    assert tally.settled


@pytest.mark.parametrize(
    ("message", "latency", "line"),
    [
        (
            result(12, locked=True, streak=4),
            612.4,
            "frame   12  4.7 kΩ ±5%        vote 4.7 kΩ ±5%        LOCKED"
            "        612 ms  dropped 0, over the rate 0",
        ),
        (
            result(3, streak=1),
            None,
            "frame    3  4.7 kΩ ±5%        vote 4.7 kΩ ±5%        lock 1/3"
            "        ? ms  dropped 0, over the rate 0",
        ),
        (
            result(4, value=None, error={"code": "no_resistor"}, streak=0),
            50.0,
            "frame    4  no_resistor       vote -                 lock 0/3"
            "       50 ms  dropped 0, over the rate 0",
        ),
        (
            result(5, error={"code": "low_confidence"}),
            50.0,
            "frame    5  4.7 kΩ ±5% ?      vote 4.7 kΩ ±5%        lock 1/3"
            "       50 ms  dropped 0, over the rate 0",
        ),
        (
            {**result(6, value=None), "error": None},
            50.0,
            "frame    6  -                 vote -                 lock 1/3"
            "       50 ms  dropped 0, over the rate 0",
        ),
        (
            {**result(8), "type": "ack", "command": "settings"},
            None,
            "settings acknowledged: lock after 3, 8 frames received so far",
        ),
        (
            {
                "type": "error",
                "frame_id": 2,
                "error": {"code": "invalid_image", "message": "not a JPEG"},
            },
            None,
            "frame    2  refused: invalid_image: not a JPEG",
        ),
        (
            {
                "type": "error",
                "frame_id": None,
                "error": {"code": "invalid_command", "message": "no"},
            },
            None,
            "command     refused: invalid_command: no",
        ),
        ({"type": "news"}, None, 'unexpected message: {"type": "news"}'),
    ],
)
def test_each_message_is_described_on_one_line(message, latency, line):
    assert sc.describe(message, latency) == line


def test_how_the_stream_closed_is_told():
    assert sc.closed_reason(ConnectionClosed(None, None)) == "the connection was lost"
    assert (
        sc.closed_reason(ConnectionClosed(Close(1009, "frame 1 is large"), None))
        == "the service closed the stream with code 1009: frame 1 is large"
    )
    assert (
        sc.closed_reason(ConnectionClosed(Close(1013, ""), None))
        == "the service closed the stream with code 1013"
    )


def test_the_summary_tells_the_counts_the_latency_and_the_lock():
    times = sc.SendTimes()
    for frame_id in range(1, 6):
        times.record(frame_id, frame_id * 0.25)
    tally = sc.Tally(total=5)
    for frame_id, latency in zip((1, 3, 5), (100.0, 200.0, 400.0), strict=True):
        tally.add(result(frame_id, locked=frame_id >= 3, streak=frame_id), latency)
    tally.counts["dropped"] = 2

    assert sc.summary(tally, times) == [
        "sent 5 of 5 frames in 1.0 s (4.0 a second): 5 read, 2 dropped,"
        " 0 over the rate, 0 refused",
        "latency from sending a frame to its result, over 3 frames:"
        " median 200 ms, 95th percentile 380 ms, max 400 ms",
        "first locked at frame 3",
        "at the end: 4.7 kΩ ±5%, locked (votes 1, window 12)",
    ]


def test_the_summary_of_a_stream_that_never_locked():
    times = sc.SendTimes()
    times.record(1, 0.0)
    tally = sc.Tally(total=2)
    tally.add(result(1, value=None, error={"code": "no_resistor"}, streak=0), None)

    assert sc.summary(tally, times) == [
        "sent 1 of 2 frames in 0.0 s: 1 read, 0 dropped, 0 over the rate, 0 refused",
        "never locked: it takes 3 readings in a row of one value",
        "at the end: no value, not locked (votes 1, window 12)",
    ]
    assert sc.summary(sc.Tally(total=1), sc.SendTimes()) == [
        "sent 0 of 1 frames in 0.0 s: 0 read, 0 dropped, 0 over the rate, 0 refused"
    ]


# --- Command line ---------------------------------------------------------------------


def test_a_folder_without_photos_stops_the_client(tmp_path, capsys):
    assert sc.main([str(tmp_path)]) == 2
    assert capsys.readouterr().err == f"error: {tmp_path} holds no photo" + (
        " (.jpg, .jpeg, .png, .webp, .bmp)\n"
    )


@pytest.mark.parametrize(
    ("option", "says"),
    [
        (["--fps", "0"], "--fps: must be more than 0, got 0"),
        (["--wait", "-1"], "--wait: must be more than 0, got -1"),
        (["--loops", "0"], "--loops: must be 1 or more, got 0"),
    ],
)
def test_bad_options_are_refused(tmp_path, capsys, option, says):
    with pytest.raises(SystemExit) as stopped:
        sc.main([str(tmp_path), *option])

    assert stopped.value.code == 2
    assert says in capsys.readouterr().err
