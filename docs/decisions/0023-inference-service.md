# 0023: The inference service reads photos in memory and answers with stable codes

- Date: 2026-12-17
- Status: accepted

## What

`ohmsight/api/` is a FastAPI service around `OhmSightPipeline`, run by `make
serve` (uvicorn). It has three routes: `POST /api/predict`, `GET /api/health`
and `GET /api/model-info`.

- **Models.** It opens the models once, when the app starts (its lifespan).
  Without them it does not start, and its error names the missing file.
- **Uploads.** It reads the uploaded photo itself, streaming the request body
  into memory. It does not use FastAPI's `UploadFile`.
- **Checks.** It checks the photo in this order: size, declared type, magic
  bytes, then pixel count from the header. Only after all four pass does it
  decode the photo.
- **Answers.** Two kinds of answer carry an `error` of the form
  `{code, message}`:
  - A refused upload gets HTTP 400, 413 or 415. Its code is `invalid_image`
    or `too_large`.
  - A photo that was read but gave no trusted value gets HTTP 200. The code
    is the pipeline's failure reason.

## Why

- **Photos must never be written to disk (CLAUDE.md), and `UploadFile` writes
  them.**
  - Starlette's form parser keeps an uploaded file in memory only up to
    `MultiPartParser.spool_max_size`, which is 1 MiB. Above that, it moves
    the file to a temporary file on disk.
  - A phone photo is often larger than that, and the limit is 8 MB.
  - `tests/api/test_api_app.py` shows both sides:
    - `test_the_check_for_written_files_works`: a plain FastAPI route with
      `UploadFile` writes a temporary file for a 2 MiB upload.
    - `test_no_file_is_written_while_a_photo_is_read`: the service writes
      nothing for a photo over 1 MiB, nor for refused uploads.
  - The service streams the body into a `BytesIO` and splits the form with
    python-multipart's parser, the one Starlette itself uses.
- **Limits are checked before the work they protect.**
  - **Bytes.** The body is refused by its Content-Length before it is read,
    and again while it streams if it has no Content-Length.
  - **Pixels.** The pixel count is read from the image header, before any
    pixel is decoded. A 45-byte PNG can claim 50 megapixels; the tests send
    one.
  - **Decoder.** The magic bytes choose Pillow's decoder, and Pillow tries no
    other, so a file cannot reach a decoder that was not meant for it.
  - **Defaults.** 8 MB and 40 megapixels. That leaves room for a
    12-megapixel phone photo and a 4K webcam frame, and keeps one decoded
    photo under about 120 MB (40 million pixels × 3 bytes).
- **A photo without a value is still a successful request.**
  - The upload was valid and the service did its job. "No resistor" or "too
    few bands" is a result for the web app to show, not an error in the
    request.
  - So these answers are HTTP 200, with `ok: false`, the code, and whatever
    the pipeline found before it stopped. For `low_confidence`, that includes
    the best guess in `value`.
  - 4xx is kept for uploads the service refuses.
- **One code per failure reason.** The step named four codes: `no_resistor`,
  `low_confidence`, `invalid_image` and `too_large`.
  - The pipeline has five more reasons: no color, too small, too few bands,
    too many bands, and no valid reading.
  - Folding them into the four would tell the web app something false. "Too
    few bands" is not "low confidence".
  - So each reason has its own code (`FAILURE_CODES`), and a test checks that
    every `Failure` has one.
  - `internal_error` (HTTP 500) covers a failure of the service itself.
- **Request IDs without personal data in logs.**
  - The service takes the caller's `X-Request-ID`, if it is at most 64
    characters from `A-Z a-z 0-9 . _ -`; otherwise it makes a new one.
  - It sends the ID back in the header and in the body, and puts it on every
    log line about the request, including lines from the worker thread that
    runs the pipeline.
  - A log line holds the method, path, status, time, outcome, and the photo's
    size in pixels and bytes. It never holds the photo, its file name, its
    EXIF data or the client's address.
  - Uvicorn's own access log (`--no-access-log`) is turned off because it
    has the client's address and no request ID.
- **CORS only for the configured origins.** The default is the Vite dev
  server. `*` is refused as a setting, because it would let any website send
  photos to the service from a visitor's browser.
- **The docs examples cannot drift from real answers.**
  - Each example is built by the code that builds real answers: the real
    decoder, `predict_response`, and the error helpers.
  - The tests check that each example validates against the response models.
  - Its numbers are labelled as illustrative, not measurements.
- **Dependencies.**
  - The `serve` group has FastAPI, uvicorn, python-multipart, pydantic and
    pydantic-settings, as the step asked.
  - It also has two packages the service cannot run without:
    - `onnxruntime`, which runs the models; until now only the train group
      had it.
    - PyYAML, which `ohmsight.paths` uses to read `configs/paths.yaml`.
  - `dev` includes `serve`, because the tests and mypy check the service.
    `httpx`, which FastAPI's TestClient uses, is in `dev` alone.

## Alternatives rejected

- **`UploadFile` with a larger `MultiPartParser.spool_max_size`**: this
  changes a class attribute for the whole process. Starlette would also parse
  the whole body before the route could check its size, so a huge upload
  would be held in memory first.
- **HTTP 422 for no resistor, too few bands, and the like**: these answers
  carry useful results, such as the box found and the best guess. Clients
  tend to treat 4xx as "nothing to show".
- **Only the four codes named in the step**: shown above to be misleading.
- **Opening the models on the first request**: the first user waits, and a
  missing model shows up as a failed request instead of a service that will
  not start.
- **A wildcard CORS origin**: it defeats "restricted to configured origins".
- **`serve` in `default-groups` instead of in `dev`**: the effect is the
  same, but `include-group` says why: the development tools test the service.
- **`uvicorn[standard]`**: it adds uvloop, httptools and watchfiles, which
  this service does not need. Reloading works with uvicorn's built-in file
  polling, limited to `ohmsight/`.

## Consequences

- `make setup` and CI now install onnxruntime and the service's packages.
- A server needs only the package and the `serve` group:
  `uv sync --locked --no-default-groups --group serve`.
- Running the service for others is running Ultralytics-trained models as a
  network service, so the AGPL-3.0 terms apply. See the README's License
  section, which the API description also points to.
- The pipeline's thresholds (`PipelineSettings`) keep their defaults. They
  are not service settings.
- There is no limit yet on requests processed at once. Each can hold up to
  one 40-megapixel photo in memory. Before a public deployment, add a limit
  in front of the service (a reverse proxy) or in it.
- The web app reads `/api/model-info`. Its `metrics_match_models` field says
  whether the metrics shown were measured on the models being served.
