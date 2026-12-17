"""``WS /api/stream``: live webcam frames in, a steadied reading out.

**Messages.** The client opens ``ws://<host>/api/stream`` and sends each
frame as a binary message holding a JPEG. For each frame the pipeline reads,
the service sends a text message holding JSON (``StreamResult``): the same
answer as ``POST /api/predict``, plus ``type: "result"``, the ``frame_id``
(1 for the connection's first binary message, 2 for the next, ...),
``waited_ms``, the ``smoothing`` state (the voted value, the ``locked`` flag
and the lock progress) and the ``frames`` counts.

**Latest frame wins.** The pipeline reads one frame of a connection at a
time, in a worker thread, so the event loop is never blocked. A frame that
arrives while it is busy waits in a slot that holds one frame. A newer frame
replaces it, and the replaced one is counted in ``frames.dropped`` and never
read. So a frame waits for at most one other, the delay does not grow when
frames come faster than the pipeline reads them, and a connection holds at
most two frames. Why: docs/decisions/0024-websocket-frame-dropping.md.

**Commands** are text messages:

- ``reset`` (or ``{"type": "reset"}``): start the smoothing again. Frames
  received before it do not vote, even if their result comes after it.
- ``{"type": "settings", "lock_after": n}``: readings in a row of one value
  that lock the stream, ``LOCK_AFTER_MIN`` to ``LOCK_AFTER_MAX`` (default
  ``ohmsight.smoothing.LOCK_AFTER``). It applies from the next frame.

Each is answered with ``{"type": "ack"}`` (``StreamAck``); anything else with
``{"type": "error"}`` (``StreamError``), code ``invalid_command``.

**Limits** (``ohmsight.api.settings``): frame size, frames a second (a token
bucket: more are dropped and counted in ``frames.over_rate``), idle time and
streams open at once. A frame that is not a JPEG, is damaged or has too many
pixels gets an error message, and the stream goes on.

**Close codes:**

======  =====================================================================
1000    Idle: no message for ``stream_idle_seconds``
1008    The page's origin is not allowed (refused before the handshake ends,
        so the browser sees HTTP 403)
1009    A frame larger than ``stream_max_frame_mb`` (after an error message)
1011    The service itself failed (after an error message)
1013    Too many streams open: try again later
======  =====================================================================

**Privacy.** Frames are read in memory and let go once their result is sent:
never written to disk, stored or logged. The service has no way to save them:
a "save for improving the model" option is not implemented, so it is off.
"""

import io
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Annotated, Final, Literal

import anyio
from anyio.abc import TaskGroup
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.status import (
    WS_1000_NORMAL_CLOSURE,
    WS_1008_POLICY_VIOLATION,
    WS_1009_MESSAGE_TOO_BIG,
    WS_1011_INTERNAL_ERROR,
    WS_1013_TRY_AGAIN_LATER,
)
from starlette.websockets import WebSocket, WebSocketDisconnect

from ohmsight.api.errors import ApiError, ErrorCode
from ohmsight.api.inference import Reader, read_photo
from ohmsight.api.logs import LOGGER, REQUEST_ID
from ohmsight.api.schemas import (
    ErrorInfo,
    FrameCounts,
    SmoothingState,
    StreamAck,
    StreamError,
    StreamResult,
    predict_response,
)
from ohmsight.api.settings import ServiceSettings
from ohmsight.api.upload import JPEG, Upload, megabytes, sniff
from ohmsight.smoothing import Reading, Smoothed, Smoothing, smooth

LOCK_AFTER_MIN: Final = 2
"""Fewer would lock on a single frame: no smoothing at all."""
LOCK_AFTER_MAX: Final = 30
"""Two seconds of frames at 15 a second; more and a reading barely locks."""
MAX_COMMAND_CHARS: Final = 1024
"""A command is a few words; a longer text message is refused."""


@dataclass(frozen=True)
class StreamLimits:
    """The limits every stream of the service keeps to.

    Attributes:
        max_frame_bytes: Largest frame, in bytes.
        max_fps: Frames a second a stream may send, on average.
        idle_seconds: Seconds without a message before a stream is closed.
        max_streams: Streams open at once.
        max_pixels: Most pixels in a frame.
        origins: Web origins whose pages may open a stream.
    """

    max_frame_bytes: int
    max_fps: float
    idle_seconds: float
    max_streams: int
    max_pixels: int
    origins: tuple[str, ...]

    @classmethod
    def of(cls, settings: ServiceSettings) -> "StreamLimits":
        """Take the limits from the service's settings."""
        return cls(
            max_frame_bytes=settings.stream_max_frame_bytes,
            max_fps=settings.stream_max_fps,
            idle_seconds=settings.stream_idle_seconds,
            max_streams=settings.max_streams,
            max_pixels=settings.max_pixels,
            origins=settings.cors_origins,
        )


class RateLimit:
    """A token bucket: at most ``rate`` frames a second on average.

    It holds up to a second's worth of tokens (at least one), so a short
    burst after a pause passes, and each frame takes one. A frame finding
    the bucket empty is over the rate.
    """

    def __init__(self, rate: float, clock: Callable[[], float] = time.monotonic):
        """Start with a full bucket.

        Args:
            rate: Frames a second.
            clock: Seconds, as ``time.monotonic``; tests pass their own.
        """
        self.rate = rate
        self.capacity = max(1.0, rate)
        self.tokens = self.capacity
        self.clock = clock
        self.last = clock()

    def allow(self) -> bool:
        """Take a token for one frame; False if there is none."""
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now
        if self.tokens < 1:
            return False
        self.tokens -= 1
        return True


class ResetCommand(BaseModel):
    """``{"type": "reset"}``: start the smoothing again."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["reset"]


class SettingsCommand(BaseModel):
    """``{"type": "settings", "lock_after": n}``: change the lock threshold."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["settings"]
    lock_after: int = Field(ge=LOCK_AFTER_MIN, le=LOCK_AFTER_MAX, strict=True)


Command = Annotated[ResetCommand | SettingsCommand, Field(discriminator="type")]
_COMMAND: Final = TypeAdapter(Command)
_USAGE: Final = (
    'send reset, or {"type": "settings", "lock_after": n} with n from'
    f" {LOCK_AFTER_MIN} to {LOCK_AFTER_MAX}"
)


def parse_command(text: str) -> ResetCommand | SettingsCommand:
    """Read a text message of the stream as a command.

    Raises:
        ApiError: ``invalid_command``, saying what is wrong and what to send.
    """
    if len(text) > MAX_COMMAND_CHARS:
        raise ApiError(
            400,
            ErrorCode.INVALID_COMMAND,
            f"the command is longer than {MAX_COMMAND_CHARS} characters: {_USAGE}",
        )
    if text.strip() == "reset":
        return ResetCommand(type="reset")
    try:
        return _COMMAND.validate_json(text)
    except ValidationError as error:
        problem = error.errors()[0]
        where = ".".join(str(part) for part in problem["loc"])
        detail = f"{where}: {problem['msg']}" if where else problem["msg"]
        raise ApiError(
            400, ErrorCode.INVALID_COMMAND, f"not a command ({detail}): {_USAGE}"
        ) from error


def smoothing_state(state: Smoothed, settings: Smoothing) -> SmoothingState:
    """Describe a stream's smoothing for its messages."""
    return SmoothingState(
        value=state.value,
        support=state.support,
        votes=state.votes,
        window=settings.window,
        locked=state.locked,
        streak=state.streak,
        lock_after=settings.lock_after,
        lock_progress=min(1.0, state.streak / settings.lock_after),
    )


@dataclass(frozen=True)
class Close:
    """How the service ends a stream: a WebSocket close code and a reason."""

    code: int
    reason: str


@dataclass(frozen=True)
class _Frame:
    """A frame waiting for the pipeline."""

    id: int
    data: bytes
    generation: int  # of the smoothing when it arrived: a reset starts a new one
    arrived: float  # time.perf_counter()


@dataclass(eq=False)
class _Counts:
    received: int = 0
    read: int = 0
    dropped: int = 0
    over_rate: int = 0
    rejected: int = 0

    def model(self) -> FrameCounts:
        return FrameCounts(
            received=self.received,
            read=self.read,
            dropped=self.dropped,
            over_rate=self.over_rate,
            rejected=self.rejected,
        )


class _Session:
    """One open stream: a receiver and a worker sharing a one-frame slot.

    Both run on the event loop, so they share the slot, the smoothing and
    the counts without locks; only the pipeline runs in a worker thread, on
    a frame nothing else touches.
    """

    def __init__(self, websocket: WebSocket, pipeline: Reader, limits: StreamLimits):
        self.websocket = websocket
        self.pipeline = pipeline
        self.limits = limits
        self.request_id = REQUEST_ID.get()
        self.settings = Smoothing()
        self.state = Smoothed()
        self.generation = 0
        self.counts = _Counts()
        self.rate = RateLimit(limits.max_fps)
        self.waiting: _Frame | None = None
        self.ready = anyio.Event()
        self.sending = anyio.Lock()
        self.outcome: Close | None = None

    async def run(self) -> Close | None:
        """Serve the stream until it ends.

        Returns:
            How the service closes it; None if the client closed it.
        """
        async with anyio.create_task_group() as group:
            group.start_soon(self._first_to_end, group, self._receive)
            group.start_soon(self._first_to_end, group, self._work)
        return self.outcome

    async def _first_to_end(
        self, group: TaskGroup, part: Callable[[], Awaitable[Close | None]]
    ) -> None:
        self.outcome = await part()
        group.cancel_scope.cancel()  # the other part stops too

    # --- Receiving ---------------------------------------------------------

    async def _receive(self) -> Close | None:
        """Take messages until the client leaves, idles or breaks a limit."""
        while True:
            with anyio.move_on_after(self.limits.idle_seconds) as idle:
                message = await self.websocket.receive()
            if idle.cancelled_caught:
                return Close(
                    WS_1000_NORMAL_CLOSURE,
                    f"idle: no message for {self.limits.idle_seconds:g} s",
                )
            if message["type"] == "websocket.disconnect":
                return None
            if message.get("bytes") is not None:
                close = await self._frame(message["bytes"])
                if close is not None:
                    return close
            else:  # ASGI: a message holds exactly one of bytes and text
                await self._command(message["text"])

    async def _frame(self, data: bytes) -> Close | None:
        """Put a frame in the slot, or refuse it."""
        self.counts.received += 1
        frame_id = self.counts.received
        limit = self.limits.max_frame_bytes
        if len(data) > limit:
            self.counts.rejected += 1
            await self._error(
                frame_id,
                ApiError(
                    413,
                    ErrorCode.TOO_LARGE,
                    f"frame {frame_id} is larger than {megabytes(limit)}: send"
                    " smaller frames (a lower resolution or JPEG quality)",
                ),
            )
            return Close(
                WS_1009_MESSAGE_TOO_BIG,
                f"frame {frame_id} is larger than {megabytes(limit)}",
            )
        if not self.rate.allow():
            self.counts.over_rate += 1
            return None
        if sniff(data[:12]) is not JPEG:
            self.counts.rejected += 1
            await self._error(
                frame_id,
                ApiError(
                    415,
                    ErrorCode.INVALID_IMAGE,
                    f"frame {frame_id} is not a JPEG: send each frame as a binary"
                    " message holding a JPEG",
                ),
            )
            return None
        if self.waiting is not None:
            self.counts.dropped += 1  # the latest frame wins
        self.waiting = _Frame(frame_id, data, self.generation, time.perf_counter())
        self.ready.set()
        return None

    async def _command(self, text: str) -> None:
        """Carry out a command, and answer it."""
        try:
            command = parse_command(text)
        except ApiError as error:
            await self._error(None, error)
            return
        if isinstance(command, SettingsCommand):
            self.settings = Smoothing(self.settings.window, command.lock_after)
        else:
            self.generation += 1
            self.state = Smoothed()
        await self._send(
            StreamAck(
                request_id=self.request_id,
                command=command.type,
                smoothing=smoothing_state(self.state, self.settings),
                frames=self.counts.model(),
            )
        )

    # --- Reading -----------------------------------------------------------

    async def _work(self) -> Close | None:
        """Read the frame in the slot whenever there is one."""
        while True:
            await self.ready.wait()
            frame, self.waiting = self.waiting, None
            self.ready = anyio.Event()
            assert frame is not None  # the slot is filled before ready is set
            close = await self._read(frame)
            if close is not None:
                return close

    async def _read(self, frame: _Frame) -> Close | None:
        """Read one frame and send its result."""
        waited_ms = (time.perf_counter() - frame.arrived) * 1000
        upload = Upload(io.BytesIO(frame.data), len(frame.data), JPEG.media_type)
        try:
            read = await run_in_threadpool(
                read_photo, self.pipeline, upload, JPEG, self.limits.max_pixels
            )
        except ApiError as error:
            self.counts.rejected += 1
            await self._error(frame.id, error)
            if error.code is ErrorCode.INTERNAL_ERROR:
                return Close(WS_1011_INTERNAL_ERROR, "the service failed")
            return None
        self.counts.read += 1
        if frame.generation == self.generation:
            self.state = smooth(self.state, Reading.of(read.result), self.settings)
        answer = predict_response(read.result, self.request_id, read.read_ms)
        LOGGER.debug(
            "frame %d: %s",
            frame.id,
            "value read" if answer.error is None else answer.error.code,
        )
        await self._send(
            StreamResult(
                **dict(answer),
                frame_id=frame.id,
                waited_ms=waited_ms,
                smoothing=smoothing_state(self.state, self.settings),
                frames=self.counts.model(),
            )
        )
        return None

    # --- Sending -----------------------------------------------------------

    async def _send(self, message: BaseModel) -> None:
        # If the client has gone, the receiver hears of it next.
        async with self.sending:
            with suppress(WebSocketDisconnect):
                await self.websocket.send_text(message.model_dump_json())

    async def _error(self, frame_id: int | None, error: ApiError) -> None:
        LOGGER.info("stream refused %s: %s", error.code, error.message)
        await self._send(
            StreamError(
                request_id=self.request_id,
                frame_id=frame_id,
                error=ErrorInfo(code=error.code, message=error.message),
            )
        )


class Streams:
    """The service's open streams: who may open one, and how many at once."""

    def __init__(self, limits: StreamLimits) -> None:
        """Start with no stream open."""
        self.limits = limits
        self.open = 0

    async def serve(self, websocket: WebSocket, pipeline: Reader) -> None:
        """Serve one WebSocket connection from its handshake to its close.

        A browser page from an origin that is not allowed is refused before
        the handshake ends. Past ``max_streams`` open at once, the stream is
        accepted and closed at once with code 1013, saying why.
        """
        origin = websocket.headers.get("origin")
        if origin is not None and origin not in self.limits.origins:
            LOGGER.info("stream refused: origin %r is not allowed", origin[:100])
            await websocket.close(WS_1008_POLICY_VIOLATION)
            return
        await websocket.accept()
        if self.open >= self.limits.max_streams:
            LOGGER.info("stream refused: %d streams are open", self.open)
            await websocket.close(
                WS_1013_TRY_AGAIN_LATER,
                f"too many streams: at most {self.limits.max_streams} at once;"
                " try again later",
            )
            return
        self.open += 1
        session = _Session(websocket, pipeline, self.limits)
        try:
            outcome = await session.run()
        finally:
            self.open -= 1
        counts = session.counts
        LOGGER.info(
            "stream ended (%s): %d frames received, %d read, %d dropped,"
            " %d over the rate, %d rejected",
            "the client closed it" if outcome is None else outcome.reason,
            counts.received,
            counts.read,
            counts.dropped,
            counts.over_rate,
            counts.rejected,
        )
        if outcome is not None:
            with suppress(WebSocketDisconnect):  # the client may have gone meanwhile
                await websocket.close(outcome.code, outcome.reason)
