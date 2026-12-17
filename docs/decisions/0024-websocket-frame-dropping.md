# 0024: The live stream reads the latest frame and drops the ones it cannot keep up with

- Date: 2026-12-17
- Status: accepted

## What

`WS /api/stream` (`ohmsight/api/stream.py`) takes webcam frames as binary
JPEG messages. It answers each frame it reads with the `POST /api/predict`
answer plus the `frame_id`, the smoothing state (voted value, `locked`, lock
progress) and the frame counts.

- **Latest frame wins.** Each connection has a receiver and a worker. They
  share a slot that holds one frame.
  - The worker reads one frame at a time, in a worker thread.
  - A frame that arrives while the worker is busy waits in the slot.
  - A newer frame replaces it, and the replaced frame is counted in
    `frames.dropped`. It is never read and gets no answer.
- **Smoothing per connection.** Each connection has its own
  `ohmsight.smoothing` state.
  - The text command `reset` starts the state again. Frames received before
    a reset do not vote, even if their result comes after it.
  - `{"type": "settings", "lock_after": n}` changes the lock threshold, for
    n from 2 to 30.
  - Any other text gets an `invalid_command` error, and the stream goes on.
- **Limits.** Each limit is a setting (`OHMSIGHT_API_*`):

  | Limit | Default | What happens past it |
  |---|---|---|
  | Frame size | 2 MB | An error message, then close code 1009 |
  | Frame rate | 15 a second (token bucket) | The frame is counted in `frames.over_rate` and not read |
  | Idle time | 30 s without a message | Close code 1000 |
  | Streams open at once | 4 | Accepted, then closed with code 1013 |

  - A frame that is not a JPEG, is damaged or has too many pixels gets an
    error message, and the stream goes on.
  - A failure of the service itself gets an `internal_error` message, then
    close code 1011.
  - A page from an origin that is not in `cors_origins` is refused with code
    1008 before the handshake ends.
- **Frames are never stored.** Frames are read in memory and let go once
  their result is sent. A "save for improving the model" option is not
  implemented, so it is off.

## Why

- **A queue would make the reading lag further and further behind.**
  - The pipeline takes a median of 233 ms per photo on this machine's CPU
    ([reports/evaluation.md](../../reports/evaluation.md)). That is about 4
    photos a second.
  - A webcam sends 15 to 30 frames a second.
  - If every frame waited its turn, each answer would be for an older and
    older frame, and the lag would grow for as long as the stream runs.
  - With the slot, a frame waits for at most one other frame (the one being
    read), however fast frames come. A connection holds at most two frames
    in memory.
  - The user needs the reading of what the camera sees now. A skipped frame
    costs nothing, because the next one shows nearly the same scene.
- **Dropped frames are counted, not hidden.** Each answer carries
  `received`, `read`, `dropped`, `over_rate` and `rejected`, and each frame
  ends up in exactly one of the last four. The client can see how much the
  service keeps up, and can lower its frame rate.
- **The event loop is never blocked.** The pipeline runs in Starlette's
  thread pool (`run_in_threadpool`), the same path as `POST /api/predict`
  (`ohmsight/api/inference.py`). While one frame is being read, the receiver
  keeps taking messages: it drops frames, answers commands, and notices when
  the client leaves.
- **A reset must mean "from now on".** A frame already being read when
  `reset` arrives shows the old scene. Each frame carries the smoothing
  generation it arrived in, and only frames of the current generation vote.
- **Each limit has a clear end.** Every refusal is an error message with a
  stable code, followed by a standard close code when the stream cannot go
  on:
  - 1009 means "message too big";
  - 1013 means "try again later";
  - 1008 means "policy violation". For an origin that is not allowed, the
    service closes before the handshake ends, so the browser sees HTTP 403.
    RFC 6455 suggests 403 for an origin the server does not accept.
  - An over-rate frame is only counted, not answered: a webcam that sends a
    little too fast should not flood itself with error messages.
- **Commands are validated like any input.** pydantic checks them, with
  extra fields forbidden and `lock_after` a strict whole number from 2 to 30:
  - fewer than 2 would lock on a single frame;
  - 30 is two seconds at 15 frames a second.
  - Text longer than 1024 characters is refused before it is parsed.
- **Browsers cannot be trusted to check the origin.** Browsers do not apply
  CORS to WebSockets, so any website could open a stream from a visitor's
  browser. The service checks the `Origin` header itself, against the same
  list as CORS. Clients that are not browsers send no `Origin` and are
  allowed, as for the HTTP routes.

## Alternatives rejected

- **Read every frame, in a queue**: the lag grows without limit, as shown
  above.
- **A bounded queue of several frames**: the lag is still several frames
  long, and the older frames show an older scene. One waiting frame is the
  least that keeps the pipeline busy.
- **Drop the new frame instead of the waiting one**: the frame read would be
  the older one. The newest frame is the one that shows the scene now.
- **A process pool for the pipeline**: each process would load its own
  models and use more memory, and every frame would be copied between
  processes. ONNX Runtime releases Python's lock while a model runs, so
  threads keep the event loop free. A pool can be added later if profiling
  shows the Python parts of the pipeline holding the lock too long.
- **Close the stream when frames come too fast**: webcams vary their frame
  rate, and a brief burst over the limit should not end the stream.
  Counting and skipping such frames is enough.
- **Send the frame size or rate errors as HTTP errors**: after the handshake
  there is no HTTP status, only messages and close codes.
- **Save frames when the user opts in**: the step asks for this to be off
  and not implemented on the server by default. If it is wanted later, it
  needs its own decision (consent, where frames go, how long they are kept).

## Consequences

- The client must handle frames that get no answer. It should show the
  latest answer and the smoothing state, not wait for every `frame_id`.
- `scripts/stream_client.py` streams a folder of photos and prints each
  answer, the latency and the lock. It is a way to check a running service
  by hand.
- uvicorn serves WebSockets with the `websockets` package, which is now in
  the `serve` group. The client script uses it too.
- uvicorn logs each WebSocket handshake with the client's address and the
  query string, even with `--no-access-log`. Decision 0023 keeps the
  client's address out of the logs, so `ohmsight.api.logs` drops those
  lines. The service's own line about each stream (`WS /api/stream -> code`,
  with the request ID and the frame counts) replaces them.
- Each open stream can keep one worker thread busy. With the default of 4
  streams and Starlette's thread pool of 40 threads, streams cannot starve
  `POST /api/predict`.
- The service's limits keep one connection's memory bounded: at most two
  frames of 2 MB each, plus one decoded photo.
