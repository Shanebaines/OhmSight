"""The service's log: one logger, and an ID on every line about a request.

Each HTTP request and each WebSocket connection gets an ID: the caller's
``X-Request-ID`` if it is a safe one, else a new one. It is sent back in that
header (for a WebSocket, in the handshake's answer) and written in every log
line about the request, including lines from the worker threads that run
the pipeline. Log lines never hold image data, file names, EXIF data or the
client's address. Uvicorn's own WebSocket handshake lines hold the address,
so they are dropped (``_HandshakeFilter``); the service's ``WS`` line about
each stream replaces them.
"""

import logging
import re
import time
import uuid
from contextvars import ContextVar
from typing import Final

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

LOGGER: Final = logging.getLogger("ohmsight.api")
REQUEST_ID_HEADER: Final = "X-Request-ID"
NO_REQUEST: Final = "-"
"""The request ID in log lines written outside a request, such as at startup."""
REQUEST_ID: ContextVar[str] = ContextVar("ohmsight_request_id", default=NO_REQUEST)
"""The ID of the request being answered. Threads the pipeline runs in get a
copy, so their log lines carry it too."""
_SAFE_ID: Final = re.compile(r"[A-Za-z0-9._-]{1,64}")
"""A caller's request ID is kept only if it matches: it goes into the logs."""
LOG_FORMAT: Final = "%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s"
UVICORN_LOGGER: Final = "uvicorn.error"
"""Where uvicorn logs WebSocket handshakes (and its startup lines)."""
_HANDSHAKE_LINE: Final = '%s - "WebSocket %s"'
"""How uvicorn's handshake lines start: the client's address, then the path
with its query string."""


class _RequestIdFilter(logging.Filter):
    """Adds the current request's ID to each log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = REQUEST_ID.get()
        return True


class _HandshakeFilter(logging.Filter):
    """Drops uvicorn's WebSocket handshake lines: they hold the client's address.

    ``--no-access-log`` turns off uvicorn's HTTP access lines only.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return not (
            isinstance(record.msg, str) and record.msg.startswith(_HANDSHAKE_LINE)
        )


def configure_logging(level: str) -> None:
    """Log the service's lines to stderr, each with its request ID.

    It also keeps uvicorn's WebSocket handshake lines, which hold the
    client's address, out of the log. Safe to call more than once: the
    filters and handler are added once.
    """
    LOGGER.setLevel(level)
    if not any(isinstance(item, _RequestIdFilter) for item in LOGGER.filters):
        LOGGER.addFilter(_RequestIdFilter())
    uvicorn = logging.getLogger(UVICORN_LOGGER)
    if not any(isinstance(item, _HandshakeFilter) for item in uvicorn.filters):
        uvicorn.addFilter(_HandshakeFilter())
    if not LOGGER.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        LOGGER.addHandler(handler)


class RequestIdMiddleware:
    """Give each request an ID, send it back, and log the request with it.

    For an HTTP request the log line has the method, path, status and time;
    for a WebSocket, ``WS``, the path, the close code the service sent (or
    ``closed by the client``) and how long it was open. No query string,
    body, client address or file name.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap ``app``."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Answer one ASGI connection."""
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        given = Headers(scope=scope).get(REQUEST_ID_HEADER, "")
        request_id = given if _SAFE_ID.fullmatch(given) else uuid.uuid4().hex
        token = REQUEST_ID.set(request_id)
        start = time.perf_counter()
        # If the app fails before it answers, or the client closes first.
        outcome = "500" if scope["type"] == "http" else "closed by the client"

        async def send_with_id(message: Message) -> None:
            nonlocal outcome
            if message["type"] in ("http.response.start", "websocket.accept"):
                message.setdefault("headers", [])
                MutableHeaders(scope=message).append(REQUEST_ID_HEADER, request_id)
            if message["type"] == "http.response.start":
                outcome = str(message["status"])
            elif message["type"] == "websocket.close":
                outcome = str(message.get("code", 1000))
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            LOGGER.info(
                "%s %s -> %s in %.0f ms",
                scope["method"] if scope["type"] == "http" else "WS",
                scope["path"],
                outcome,
                (time.perf_counter() - start) * 1000,
            )
            REQUEST_ID.reset(token)
