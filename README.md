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

_To be written._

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
| `ohmsight/`  | Python package; `ohmsight/decode/` is the decoder          |
| `configs/`   | Training and evaluation configs                            |
| `scripts/`   | Command-line entry points                                  |
| `data/`      | Working copies of the dataset (git-ignored)                |
| `models/`    | Trained weights (git-ignored)                              |
| `reports/`   | Metrics and figures produced by scripts (committed)        |
| `docs/`      | Documentation; `docs/decisions/` records design decisions  |
| `web/`       | React web app                                              |
| `tests/`     | pytest suite                                               |

## Dataset

_To be written._

## Training

_To be written._ Training needs the `train` dependency group
(`make setup-train`). With no local GPU, train on a free Colab or Kaggle GPU:
[docs/colab.md](docs/colab.md).

## Evaluation

_To be written._

## API

_To be written._

## Web app

_To be written._

## License

OhmSight's own code is released under the [MIT License](LICENSE).

The detector and band localizer are trained with
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is
licensed under **AGPL-3.0**. If you distribute OhmSight together with
Ultralytics or its trained models, or run it as a network service, the
AGPL-3.0 terms apply to that combined work. Read them before you do either.
The decoder in `ohmsight/decode/` does not depend on Ultralytics.

The training data has its own licenses and required credits; see
[DATA_LICENSES.md](DATA_LICENSES.md).
