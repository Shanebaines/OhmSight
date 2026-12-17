"""Stream a folder of photos to ``WS /api/stream`` and show the lock.

A small test client for the live stream (ohmsight/api/stream.py, and why it
works so: docs/decisions/0024-websocket-frame-dropping.md). One thread sends
the folder's photos as binary JPEG frames, ``--fps`` a second and
``--loops`` times over, as a webcam would. The main thread prints the
service's answer to each frame as it comes::

    frame   12  4.7 kΩ ±5%        vote 4.7 kΩ ±5%        LOCKED      612 ms  ...

that is the frame's own reading, the voted value, the lock (``lock 3/8``
until it locks), the latency from sending the frame to its result, and the
frames the service has dropped so far (a newer frame came while the pipeline
was busy) or let go as over its rate. Those frames get no answer. After the
last frame the client sends the lock setting again: its answer counts every
frame the service received, so the client knows when nothing more will come.
Then it prints a summary: frames sent, read, dropped, over the rate and
refused, the latency's median, 95th percentile and maximum, and the frame
that first locked.

JPEG files are sent as they are; other photos (PNG, WebP, BMP) are turned
into JPEGs in memory. Nothing is written to disk.

Usage (start the service first: ``make serve``):
    uv run python scripts/stream_client.py <folder>
    uv run python scripts/stream_client.py <folder> --loops 20 --lock-after 5

It exits with 0 when every frame sent is accounted for, 1 when the service
cannot be reached, refuses the settings, goes quiet or closes the stream, and
2 for a folder without photos.
"""

import argparse
import io
import json
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from PIL import Image, ImageOps
from websockets.exceptions import ConnectionClosed, InvalidHandshake
from websockets.sync.client import ClientConnection, connect

from ohmsight.eval.latency import latency_stats
from ohmsight.smoothing import LOCK_AFTER

DEFAULT_URL: Final = "ws://127.0.0.1:8000/api/stream"
DEFAULT_FPS: Final = 15.0
"""The service's own limit (``OHMSIGHT_API_STREAM_MAX_FPS``)."""
DEFAULT_WAIT: Final = 10.0
"""Seconds to wait for an answer before giving up."""
EXTENSIONS: Final = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
JPEG_START: Final = b"\xff\xd8\xff"
JPEG_QUALITY: Final = 90
COUNTS: Final = ("received", "read", "dropped", "over_rate", "rejected")
"""The service's frame counts; each frame ends up in one of the last four."""

Message = dict[str, Any]
Print = Callable[[str], None]


class ClientError(RuntimeError):
    """The client cannot go on; the message says why."""


# --- Frames ---------------------------------------------------------------------------


def image_files(folder: Path) -> list[Path]:
    """List the folder's photos, sorted by name.

    Raises:
        ClientError: If it is not a folder or holds no photo.
    """
    if not folder.is_dir():
        raise ClientError(f"{folder} is not a folder")
    files = sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    )
    if not files:
        raise ClientError(f"{folder} holds no photo ({', '.join(EXTENSIONS)})")
    return files


def jpeg_frame(path: Path) -> bytes:
    """Return a photo as a JPEG frame.

    A JPEG file is sent as it is; any other photo is turned upright (EXIF)
    and into a JPEG, in memory.

    Raises:
        ClientError: If the file cannot be read as an image.
    """
    data = path.read_bytes()
    if data.startswith(JPEG_START):
        return data
    try:
        with Image.open(io.BytesIO(data)) as image:
            upright = ImageOps.exif_transpose(image).convert("RGB")
    except OSError as error:
        raise ClientError(f"{path.name} cannot be read as an image: {error}") from error
    buffer = io.BytesIO()
    upright.save(buffer, "JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


def settings_command(lock_after: int) -> str:
    """Return the command that sets the lock threshold."""
    return json.dumps({"type": "settings", "lock_after": lock_after})


# --- Sending --------------------------------------------------------------------------


class SendTimes:
    """When each frame was sent, by frame id (1 for the first frame).

    The sender thread writes; the main thread reads.
    """

    def __init__(self) -> None:
        """Start with no frame sent."""
        self._lock = threading.Lock()
        self._times: dict[int, float] = {}

    def record(self, frame_id: int, at: float) -> None:
        """Note that frame ``frame_id`` was sent at ``at`` (seconds)."""
        with self._lock:
            self._times[frame_id] = at

    def sent_at(self, frame_id: int) -> float | None:
        """Return when frame ``frame_id`` was sent; None if it was not."""
        with self._lock:
            return self._times.get(frame_id)

    def span(self) -> tuple[int, float]:
        """Return the frames sent and the seconds from the first to the last."""
        with self._lock:
            if not self._times:
                return 0, 0.0
            return len(self._times), max(self._times.values()) - min(
                self._times.values()
            )


def send_frames(
    connection: ClientConnection,
    frames: Sequence[bytes],
    loops: int,
    fps: float,
    lock_after: int,
    times: SendTimes,
    stop: threading.Event,
    clock: Callable[[], float] = time.perf_counter,
) -> None:
    """Send the frames ``loops`` times over at ``fps`` a second, then the settings.

    The settings sent again after the last frame are answered with the
    service's counts of every frame. Returns early when ``stop`` is set or
    the stream is closed (the receiver reports why).
    """
    start = clock()
    try:
        for index in range(len(frames) * loops):
            pause = start + index / fps - clock()
            if stop.wait(max(0.0, pause)):
                return
            times.record(index + 1, clock())
            connection.send(frames[index % len(frames)])
        connection.send(settings_command(lock_after))
    except ConnectionClosed:
        return


# --- Receiving ------------------------------------------------------------------------


@dataclass
class Tally:
    """What the client has seen of the stream.

    Attributes:
        total: Frames it sends.
        counts: The service's latest frame counts.
        latencies_ms: Per frame read, the milliseconds from sending it to
            its result.
        smoothing: The smoothing state in the latest result.
        first_lock: The frame whose result first said locked.
        problem: Why the stream ended early, if it did.
    """

    total: int
    counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(COUNTS, 0))
    latencies_ms: list[float] = field(default_factory=list)
    smoothing: Message | None = None
    first_lock: int | None = None
    problem: str | None = None

    @property
    def accounted(self) -> int:
        """Frames the service read, dropped, let go over the rate or refused."""
        return sum(self.counts[key] for key in COUNTS[1:])

    @property
    def settled(self) -> bool:
        """True once the service has accounted for every frame sent."""
        return self.counts["received"] >= self.total and self.accounted >= self.total

    def add(self, message: Message, latency_ms: float | None) -> None:
        """Take in one message of the service."""
        frames = message.get("frames")
        if isinstance(frames, dict):
            for key in COUNTS:  # messages can pass each other: keep the highest
                self.counts[key] = max(self.counts[key], int(frames.get(key, 0)))
        if message.get("type") != "result":
            return
        if latency_ms is not None:
            self.latencies_ms.append(latency_ms)
        self.smoothing = message["smoothing"]
        if self.smoothing["locked"] and self.first_lock is None:
            self.first_lock = message["frame_id"]


def describe(message: Message, latency_ms: float | None) -> str:
    """Describe one message of the service on one line."""
    kind = message.get("type")
    if kind == "result":
        value, error = message.get("value"), message.get("error")
        reading = value["text"] if value else (error["code"] if error else "-")
        if value and error:  # a best guess, such as low confidence
            reading += " ?"
        smoothing, frames = message["smoothing"], message["frames"]
        lock = (
            "LOCKED"
            if smoothing["locked"]
            else f"lock {smoothing['streak']}/{smoothing['lock_after']}"
        )
        took = "     ?" if latency_ms is None else f"{latency_ms:6.0f}"
        return (
            f"frame {message['frame_id']:>4}  {reading:<16}"
            f"  vote {smoothing['value'] or '-':<16}  {lock:<10} {took} ms"
            f"  dropped {frames['dropped']}, over the rate {frames['over_rate']}"
        )
    if kind == "ack":
        return (
            f"{message['command']} acknowledged: lock after"
            f" {message['smoothing']['lock_after']},"
            f" {message['frames']['received']} frames received so far"
        )
    if kind == "error":
        frame = message.get("frame_id")
        where = "command   " if frame is None else f"frame {frame:>4}"
        return (
            f"{where}  refused: {message['error']['code']}:"
            f" {message['error']['message']}"
        )
    return f"unexpected message: {json.dumps(message)[:200]}"


def receive(
    connection: ClientConnection,
    tally: Tally,
    times: SendTimes,
    wait: float,
    out: Print,
    clock: Callable[[], float] = time.perf_counter,
) -> None:
    """Print the service's answers until every frame sent is accounted for.

    Raises:
        ClientError: If no answer comes for ``wait`` seconds.
        ConnectionClosed: If the stream closes first.
    """
    while not tally.settled:
        try:
            text = connection.recv(timeout=wait)
        except TimeoutError as error:
            raise ClientError(
                f"no answer for {wait:g} s; {tally.accounted} of {tally.total}"
                " frames accounted for"
            ) from error
        now = clock()
        message: Message = json.loads(text)
        sent_at = (
            times.sent_at(message["frame_id"])
            if message.get("type") == "result"
            else None
        )
        latency_ms = None if sent_at is None else (now - sent_at) * 1000
        tally.add(message, latency_ms)
        out(describe(message, latency_ms))


def closed_reason(closed: ConnectionClosed) -> str:
    """Say how the service closed the stream."""
    if closed.rcvd is None:
        return "the connection was lost"
    reason = f": {closed.rcvd.reason}" if closed.rcvd.reason else ""
    return f"the service closed the stream with code {closed.rcvd.code}{reason}"


def stream(
    url: str,
    frames: Sequence[bytes],
    loops: int,
    fps: float,
    lock_after: int,
    wait: float = DEFAULT_WAIT,
    out: Print = print,
) -> tuple[Tally, SendTimes]:
    """Stream the frames to the service and print its answers.

    Returns:
        What the client saw (``Tally.problem`` says why it ended early, if
        it did) and when it sent each frame.
    """
    tally = Tally(total=len(frames) * loops)
    times = SendTimes()
    stop = threading.Event()
    try:
        with connect(url, open_timeout=wait) as connection:
            connection.send(settings_command(lock_after))
            first: Message = json.loads(connection.recv(timeout=wait))
            out(describe(first, None))
            if first.get("type") != "ack":
                raise ClientError("the service refused the settings")
            sender = threading.Thread(
                target=send_frames,
                args=(connection, frames, loops, fps, lock_after, times, stop),
                name="stream-sender",
                daemon=True,
            )
            sender.start()
            try:
                receive(connection, tally, times, wait, out)
            finally:
                stop.set()
                sender.join(wait)
    except ClientError as error:
        tally.problem = str(error)
    except ConnectionClosed as closed:
        tally.problem = closed_reason(closed)
    except (OSError, InvalidHandshake) as error:  # TimeoutError is an OSError
        tally.problem = f"cannot open a stream at {url}: {error}"
    return tally, times


def summary(tally: Tally, times: SendTimes) -> list[str]:
    """Sum the stream up in a few lines."""
    sent, seconds = times.span()
    rate = f" ({(sent - 1) / seconds:.1f} a second)" if seconds > 0 else ""
    counts = tally.counts
    lines = [
        f"sent {sent} of {tally.total} frames in {seconds:.1f} s{rate}:"
        f" {counts['read']} read, {counts['dropped']} dropped,"
        f" {counts['over_rate']} over the rate, {counts['rejected']} refused"
    ]
    if tally.latencies_ms:
        stats = latency_stats(tally.latencies_ms)
        lines.append(
            f"latency from sending a frame to its result, over {stats.runs} frames:"
            f" median {stats.median_ms:.0f} ms, 95th percentile"
            f" {stats.p95_ms:.0f} ms, max {stats.max_ms:.0f} ms"
        )
    state = tally.smoothing
    if state is not None:
        if tally.first_lock is not None:
            lines.append(f"first locked at frame {tally.first_lock}")
        else:
            lines.append(
                f"never locked: it takes {state['lock_after']} readings in a row"
                " of one value"
            )
        shown = state["value"] or "no value"
        lock = "locked" if state["locked"] else "not locked"
        lines.append(
            f"at the end: {shown}, {lock}"
            f" (votes {state['votes']}, window {state['window']})"
        )
    return lines


# --- Command line ---------------------------------------------------------------------


def _positive(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be more than 0, got {text}")
    return value


def _count(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, got {text}")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return the exit status."""
    parser = argparse.ArgumentParser(
        prog="python scripts/stream_client.py",
        description="Stream a folder of photos to WS /api/stream and show the lock.",
    )
    parser.add_argument("folder", type=Path, help="folder of photos (JPEG, PNG, ...)")
    parser.add_argument(
        "--url", default=DEFAULT_URL, help=f"the stream (default {DEFAULT_URL})"
    )
    parser.add_argument(
        "--fps",
        type=_positive,
        default=DEFAULT_FPS,
        help=f"frames sent a second (default {DEFAULT_FPS:g}, the service's limit)",
    )
    parser.add_argument(
        "--loops",
        type=_count,
        default=1,
        help="times to send the folder (default 1)",
    )
    parser.add_argument(
        "--lock-after",
        type=int,
        default=LOCK_AFTER,
        help="readings in a row of one value that lock the stream; the service"
        f" takes 2 to 30 (default {LOCK_AFTER})",
    )
    parser.add_argument(
        "--wait",
        type=_positive,
        default=DEFAULT_WAIT,
        help=f"seconds to wait for an answer (default {DEFAULT_WAIT:g})",
    )
    args = parser.parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        # A console or pipe that cannot show "Ω" gets "?", not a crash.
        sys.stdout.reconfigure(errors="replace")
    try:
        frames = [jpeg_frame(path) for path in image_files(args.folder)]
    except ClientError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(
        f"streaming {len(frames)} photos x {args.loops} to {args.url}"
        f" at {args.fps:g} frames a second"
    )
    tally, times = stream(
        args.url, frames, args.loops, args.fps, args.lock_after, args.wait
    )
    if times.span()[0]:
        for line in summary(tally, times):
            print(line)
    if tally.problem is not None:
        print(f"error: {tally.problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
