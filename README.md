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

Prerequisites: Python 3.11+, [uv](https://docs.astral.sh/uv/) and GNU Make.

```sh
make setup      # create .venv from uv.lock and install the git hooks
make setup-train  # also install the training libraries (PyTorch, Ultralytics, MLflow)
make lint       # ruff lint and format check
make format     # apply ruff fixes and formatting
make typecheck  # mypy on the ohmsight package
make test       # pytest with coverage
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the same
checks on Python 3.11 and 3.12 for every push and pull request.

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

- **Reading the answer.** `POST /api/predict` answers HTTP 200 whenever the
  photo was read. `ok` is true when a value was read with enough confidence.
  Otherwise `error.code` says why: `no_resistor`, `too_few_bands` or
  `low_confidence`, for example. With `low_confidence`, `value` holds the best
  guess. A refused upload gets an `error` only: 400 or 415 `invalid_image`,
  or 413 `too_large`.
- **Request IDs.** Every answer has a `request_id`, also sent in the
  `X-Request-ID` header, and the service's log lines carry it.
- **Privacy.** Photos are read in memory and never written to disk, stored
  or logged.
- **Design.** [Decision 0023](docs/decisions/0023-inference-service.md).

Settings are environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `OHMSIGHT_API_MODELS_DIR` | `models/` of the working folder | Folder with `model_manifest.json` |
| `OHMSIGHT_API_METRICS_FILE` | `reports/model_metrics_for_web.json` | Metrics shown by `/api/model-info` |
| `OHMSIGHT_API_MAX_UPLOAD_MB` | `8` | Largest photo, in MB of 1024 × 1024 bytes |
| `OHMSIGHT_API_MAX_MEGAPIXELS` | `40` | Most pixels in a photo, in millions |
| `OHMSIGHT_API_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated web origins allowed to call the API from a browser; `*` is refused |
| `OHMSIGHT_API_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |

`make setup` installs the service's packages, which are in the `serve`
dependency group. A server needs only that group:
`uv sync --locked --no-default-groups --group serve`. The detector and band
localizer are trained with Ultralytics, so running the service for others
falls under AGPL-3.0: see [License](#license).

## Web app

_To be written._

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
