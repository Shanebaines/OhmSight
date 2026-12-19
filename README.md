# OhmSight

[![CI](https://github.com/Shanebaines/OhmSight/actions/workflows/ci.yml/badge.svg)](https://github.com/Shanebaines/OhmSight/actions/workflows/ci.yml)

OhmSight reads the color bands on a resistor from a photo or webcam frame and
tells you its value. It works as a cascade, so each stage can be tested on its
own: a detector finds the resistor, a band model locates and classifies each
color band, and a pure-Python decoder turns the colors into a value, for
example yellow, violet, red, gold = 4.7 kΩ ±5%. The project will provide
trained models, the decoding engine, an evaluation report, a FastAPI service
and a React web app.

**Status: work in progress.** Nothing is ready to use yet.

## How it works

_To be written._ The stages are put together in
[`ohmsight/pipeline.py`](ohmsight/pipeline.py). Once the models are exported,
`uv run python -m ohmsight.predict photo.jpg` reads one photo and prints the
decode steps ([docs/models.md](docs/models.md)).

## Getting started

Prerequisites: Python 3.11+, [uv](https://docs.astral.sh/uv/) and GNU Make;
Node.js 22.22+ for the web app ([Web app](#web-app)).

```sh
make setup      # create .venv from uv.lock and install the git hooks
make setup-train  # also install the training libraries (PyTorch, Ultralytics, MLflow)
make lint       # ruff lint and format check
make format     # apply ruff fixes and formatting
make typecheck  # mypy on the ohmsight package
make test       # pytest with coverage
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the same
checks on Python 3.11 and 3.12 for every push and pull request. A separate
job runs the web app's lint, tests and build on Node.js 22
([Web app](#web-app)); it does not take screenshots.

## Project layout

| Path         | Contents                                                   |
| ------------ | ---------------------------------------------------------- |
| `ohmsight/`  | Python package; `ohmsight/decode/` is the decoder, `ohmsight/api/` the service |
| `configs/`   | Training and evaluation configs                            |
| `scripts/`   | Command-line entry points                                  |
| `data/`      | Working copies of the dataset (git-ignored)                |
| `models/`    | Trained weights (git-ignored)                              |
| `runs/`      | Training runs: weights, logs, plots (git-ignored)          |
| `reports/`   | Metrics and figures produced by scripts (committed)        |
| `docs/`      | Documentation; `docs/decisions/` records design decisions  |
| `web/`       | React web app                                              |
| `tests/`     | pytest suite                                               |

## Dataset

_To be written._

## Training

_To be written._ Training needs the `train` dependency group
(`make setup-train`).

- **On your own PC** (the main way): [docs/local_training.md](docs/local_training.md).
  - Profiles sized to a 4 GB NVIDIA GPU or to the CPU.
  - A benchmark that estimates the training time.
  - A working folder (`OHMSIGHT_WORKDIR`) that keeps `data/`, `runs/`,
    `mlruns/` and `models/` on a drive with room.
  - `make train-local`, which trains the three models one after another
    and can be stopped and resumed.
- **The results as CSV.** `make csv` writes the per-epoch curves and a
  summary of each model to `reports/csv/`. The columns are explained in
  [docs/reports_csv.md](docs/reports_csv.md).
- **Elsewhere (optional).** Train on a free Colab or Kaggle GPU:
  [docs/colab.md](docs/colab.md).
- **Exporting the trained models to ONNX**, and getting them without
  training: [docs/models.md](docs/models.md).

## Evaluation

`make eval` runs the exported models on the frozen test split and the
real-world set, and writes the report
[reports/evaluation.md](reports/evaluation.md), its numbers in
`reports/metrics.json`, the worst failures in
[reports/failures.md](reports/failures.md) and the metrics of the
[model card](docs/MODEL_CARD.md). It tunes nothing, and says what it cannot
measure yet and what is needed. Method:
[decision 0021](docs/decisions/0021-evaluation.md).

## API

`make serve` runs the inference service ([`ohmsight/api/`](ohmsight/api/))
on http://127.0.0.1:8000. It reloads when code in `ohmsight/` changes. It
needs the exported models ([docs/models.md](docs/models.md)); without them
it does not start, and says which file is missing. The interactive docs,
with example answers, are at http://127.0.0.1:8000/api/docs.

```sh
make serve                      # HOST=<address> PORT=<n> to change the address
curl -F "image=@photo.jpg" http://127.0.0.1:8000/api/predict
```

| Route | Answer |
| --- | --- |
| `POST /api/predict` | Send a photo as the multipart field `image` (JPEG, PNG or WebP). The answer has the resistor's box and rotation, each band with its color probabilities, the value with its tolerance, steps and alternatives, the confidence, and the time per stage. |
| `GET /api/health` | `status` and `uptime_seconds` |
| `GET /api/model-info` | The models served (`models/model_manifest.json`) and the metrics measured by `make eval` (`reports/model_metrics_for_web.json`) |
| `WS /api/stream` | Live webcam frames: see [Live stream](#live-stream) |

- **Reading the answer.** `POST /api/predict` answers HTTP 200 whenever the
  photo was read. `ok` is true when a value was read with enough confidence.
  Otherwise `error.code` says why: `no_resistor`, `too_few_bands` or
  `low_confidence`, for example. With `low_confidence`, `value` holds the best
  guess. A refused upload gets an `error` only: 400 or 415 `invalid_image`,
  or 413 `too_large`.
- **Request IDs.** Every answer has a `request_id`, also sent in the
  `X-Request-ID` header, and the service's log lines carry it.
- **Privacy.** Photos and stream frames are read in memory and never written
  to disk, stored or logged. The service has no option to save frames for
  improving the model: it is not implemented, so it is off.
- **Design.** [Decision 0023](docs/decisions/0023-inference-service.md) and,
  for the stream, [decision 0024](docs/decisions/0024-websocket-frame-dropping.md).

### Live stream

`WS /api/stream` reads webcam frames as they come:

- **Frames.** Send each frame as a binary message holding a JPEG. The
  service answers each frame it reads with a text message holding JSON:
  the `POST /api/predict` answer plus `type: "result"`, the `frame_id` (1 for
  the first binary message, then 2, ...), the `smoothing` state (the voted
  value, `locked` and `lock_progress`) and the `frames` counts.
- **Latest frame wins.** A frame that arrives while the pipeline is busy
  waits. A newer one replaces it, and the replaced frame is counted in
  `frames.dropped` and gets no answer. So the delay does not grow when frames
  come faster than the pipeline reads them.
- **Commands** are text messages. `reset` starts the smoothing again.
  `{"type": "settings", "lock_after": n}`, for n from 2 to 30, sets how many
  readings in a row of one value lock the stream (default 8). Each command is
  answered with `type: "ack"`.
- **Limits.** A frame larger than the limit gets an error message, then the
  stream is closed with code 1009. Frames beyond the rate limit are counted
  in `frames.over_rate` and not read. A stream idle for too long is closed
  with code 1000. Past the number of streams allowed at once, a new stream is
  closed with code 1013. A page from an origin that is not allowed is
  refused (code 1008, HTTP 403). A frame that cannot be read gets an error
  message, and the stream goes on.

`scripts/stream_client.py` streams a folder of photos as frames. It prints
each answer, with its latency and the lock, then a summary:

```sh
make serve                                          # in one terminal
uv run python scripts/stream_client.py <folder> --loops 10 --lock-after 5
```

Settings are environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `OHMSIGHT_API_MODELS_DIR` | `models/` of the working folder | Folder with `model_manifest.json` |
| `OHMSIGHT_API_METRICS_FILE` | `reports/model_metrics_for_web.json` | Metrics shown by `/api/model-info` |
| `OHMSIGHT_API_MAX_UPLOAD_MB` | `8` | Largest photo, in MB of 1024 × 1024 bytes |
| `OHMSIGHT_API_MAX_MEGAPIXELS` | `40` | Most pixels in a photo, in millions |
| `OHMSIGHT_API_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173` | Comma-separated web origins allowed to call the API from a browser (the Vite dev server and `vite preview`); `*` is refused |
| `OHMSIGHT_API_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `OHMSIGHT_API_STREAM_MAX_FRAME_MB` | `2` | Largest stream frame, in MB of 1024 × 1024 bytes |
| `OHMSIGHT_API_STREAM_MAX_FPS` | `15` | Frames a second a stream may send, on average |
| `OHMSIGHT_API_STREAM_IDLE_SECONDS` | `30` | Seconds without a message before a stream is closed |
| `OHMSIGHT_API_MAX_STREAMS` | `4` | Streams open at once |

`make setup` installs the service's packages, which are in the `serve`
dependency group. A server needs only that group:
`uv sync --locked --no-default-groups --group serve`. The detector and band
localizer are trained with Ultralytics, so running the service for others
falls under AGPL-3.0: see [License](#license).

## Web app

`web/` is the browser app: React, TypeScript, Vite and Tailwind CSS, with
React Router. It holds the design foundation (tokens, light and dark
themes, components) and the Scan page, with its upload and live camera
modes. Why it is built this way:
[decision 0025](docs/decisions/0025-web-design-foundation.md),
[decision 0026](docs/decisions/0026-scan-upload.md),
[decision 0027](docs/decisions/0027-live-camera.md) and
[decision 0028](docs/decisions/0028-live-picture.md).

It needs Node.js 22.22 or later. Install its packages once, from
`web/package-lock.json`:

```sh
make web-setup          # cd web && npm ci
```

Run it beside the service:

```sh
make serve              # in one terminal: the API on http://127.0.0.1:8000
make web                # in another: the app on http://localhost:5173
```

The dev server forwards `/api`, the `WS /api/stream` included, to the
service, so the page and the API share one origin. Set `OHMSIGHT_API_URL`
to forward to a service elsewhere. A built app served from another origin
calls the API at `VITE_API_BASE`, and that origin must be in
`OHMSIGHT_API_CORS_ORIGINS`.

### Scan page

The Scan page, <http://localhost:5173/>, reads a resistor from a photo
(**Upload**) or from a webcam (**Live camera**, below). In Upload mode:

- **Choose a photo.** Drop it on the page, pick it with "Choose a photo",
  paste it (Ctrl+V, or ⌘V on a Mac), or try a built-in sample. The
  browser checks the type (JPEG, PNG or WebP) and size (up to 8 MB, the
  service's default) before sending anything.
- **Privacy.** The photo goes to the service, is read in memory and is not
  stored.
- **The result.** It shows:
  - the value with its tolerance and a confidence meter, and a button that
    copies the value;
  - the runner-up values;
  - the photo with copper corners on the resistor found;
  - a level close-up with a line from each band to its color;
  - each decode step and the equation, such as `523 × 10 = 5,230 Ω`.
- **Problems.** An unsure reading is shown as a best guess, under an "Unsure"
  banner with tips for a better photo. "No resistor found", an unreadable
  resistor, a refused photo, a service that is not answering and being
  offline each have their own message.

Screenshots, taken with the real service:
[loading](docs/screenshots/scan-loading.png),
[a reading](docs/screenshots/scan-success.png) and
[an unsure reading](docs/screenshots/scan-unsure.png).

**The samples** in `web/src/scan/samples/` are synthetic renders from
OhmSight's own generator (`ohmsight.synth`, seed 2029, drawn backgrounds
only), so they hold no third-party content. Each comes with its true value.
`uv run python scripts/make_web_samples.py` makes them again, with
`samples.json`. They were **picked, not typical**: the current detector was
trained on real photos and finds no resistor in most renders. These three
were chosen because the current models give one outcome each: a correct
reading, an unsure reading and no resistor found.

The page's tests mock the service with answers recorded from it for these
samples, in `web/src/scan/fixtures/`. The README there says how to record
them again after the models or the API change.

### Live camera

Choose **Live camera** on the Scan page and press **Start camera**. The
browser asks once for the camera. Hold one resistor up to it, side on, in
good light. The page sends small frames to `WS /api/stream` to find the
resistor, then takes one picture and reads it in full.

- **While it looks.**
  - Copper corners follow the resistor.
  - Each band gets a chip with its color in words and a line to the band.
  - A preview of the value shows in a corner of the picture and in the Live
    reading panel.
  - A meter, "Finding the resistor", counts the frames in a row with the
    resistor in the same place.
- **The picture.** When the resistor stays in place for 8 frames in a row
  (about a second), the stream stops and the camera takes a picture of that
  frame. The picture is sent at the camera's full size (up to 1920 pixels
  across) as a lossless PNG to `POST /api/predict`, the same reading as an
  upload. The result shows as in Upload mode: the value, the close-up with
  the bands, the decode steps and the runner-ups, or what went wrong. Then
  you can:
  - copy the value;
  - press **Capture snapshot**, which downloads a PNG of the picture with
    the reading drawn on it;
  - press **Scan again**, which starts looking again;
  - press **Stop camera**; the result stays on screen.
- **Why a picture, and why PNG.** The live frames are shrunk to 640 pixels
  and sent as JPEG, which keeps the stream quick. Encoding a photo as JPEG
  again can change what the models read in it:
  [reports/encoding_check.md](reports/encoding_check.md) (`make
  encoding-check`) reads each sample photo as its original file, as PNG and
  as JPEG at six qualities. The PNG read the same as the original for all
  three samples; JPEG changed the reading of two of them at some qualities.
  Why it is built this way:
  [decision 0028](docs/decisions/0028-live-picture.md).
- **Settings.**
  - Which camera, when there is more than one.
  - Frames a second: 4, 8 (the default), 12 or 15.
  - **Mirror the view.** This flips only the picture on screen; frames and
    the picture are sent as the camera sees them.
  - **Show performance.** This shows the round trip, the frames the service
    reads a second and the sending limit.
- **Tips.** "More light" appears when the picture is dark, and "Hold
  steady" when the value keeps changing.
- **Privacy.** Frames and the picture go to the service, are read in
  memory and are not saved. Only Capture snapshot saves a picture, and only
  to your own downloads.
- **Leaving.** Leaving the page releases the camera. A hidden tab pauses
  the stream at once and releases the camera after 30 seconds.
- **Problems.** Each of these gets a help card with steps:
  - a blocked camera;
  - no camera;
  - a camera in use by another app;
  - a page that is not secure (browsers allow cameras only on `https` or
    `localhost`);
  - a browser without camera support;
  - a camera that stops.

  A badge shows the connection. When the service stops answering, it says
  so and tries again, waiting longer each time, up to 10 seconds.

It was tried in Microsoft Edge, with a real webcam and with Chromium's fake
camera. Firefox and Safari have not been tried.

Screenshots, taken with the real service and Chromium's fake camera playing
the sample `seed2029-345`, so no webcam picture is in the repository:
[looking](docs/screenshots/live-reading.png),
[the picture's result](docs/screenshots/live-picture.png) and
[camera blocked](docs/screenshots/live-blocked.png).

**They show a misreading.** That sample's true value is 5.23 kΩ, and the
Upload mode reads it correctly. Through the fake camera, the picture is read
with 4 of its 5 bands, as 1.3 kΩ ±0.5 %. The fake camera does not hand on
the file's own pixels, and this sample's reading flips with small changes
to its pixels ([reports/encoding_check.md](reports/encoding_check.md)).
With a real webcam, the picture also has more pixels than a stream frame.
Reading a real resistor this way has not been tried yet.

### Design page

Every component, with a small demo, is on the design page,
<http://localhost:5173/design>. Screenshots:
[light](docs/screenshots/design-light.png) and
[dark](docs/screenshots/design-dark.png).

### How it is built

- **Themes.** Light, dark or system. The theme toggle keeps the choice in
  the browser (`localStorage`). A small script in `web/index.html` applies
  it before the first paint, so the page never flashes the other theme.
- **Fonts.** Inter and DM Mono come from npm (Fontsource) and are served
  with the app; no font is fetched from another site.
- **Contrast.** `web/src/design/contrastPairs.ts` lists each text, control
  and focus color pair. The tests compute their WCAG contrast from
  `web/src/styles/tokens.css` in both themes, and fail below 4.5:1 for text
  or 3:1 for controls. The ratios are in
  [reports/web_contrast.md](reports/web_contrast.md).
- **API types.** `web/src/api/schema.ts` is generated from the API's OpenAPI
  document, saved as `web/src/api/openapi.json`. After a change to the
  API's models, run `make api-types`. Tests in Python and in the web app
  fail while either file is out of date.

Checks, in `web/`:

```sh
npm run lint            # ESLint (with jsx-a11y) and Prettier
npm run test            # Vitest
npm run build           # type-check, then build into web/dist/
npm run contrast        # rewrite reports/web_contrast.json and .md
npm run screenshots     # after a build, with make serve: rewrite docs/screenshots/
```

`npm run screenshots` drives the Microsoft Edge installed on the computer
(set `OHMSIGHT_BROWSER=chrome` for Chrome), so it downloads no browser. The
Scan pictures read samples with the real service, so start it first
(`make serve`). The live pictures use Chromium's fake camera, which plays a
sample render, so they need no webcam.

## License

OhmSight's own code is released under the [MIT License](LICENSE).

The detector and band localizer are trained with
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is
licensed under **AGPL-3.0**. If you distribute OhmSight together with
Ultralytics or its trained models, or run it as a network service, the
AGPL-3.0 terms apply to that combined work. Read them before you do either.
Their ONNX exports (`models/detector.onnx`, `models/bands.onnx`) are trained
models too.
The decoder in `ohmsight/decode/` does not depend on Ultralytics.

The training data has its own licenses and required credits; see
[DATA_LICENSES.md](DATA_LICENSES.md).
