# 0014: Shared training infrastructure, with MLflow in a local SQLite file

- Date: 2026-12-14
- Status: accepted

## What

- **The `train` dependency group**: torch, torchvision, ultralytics, mlflow,
  scikit-learn, onnx, onnxruntime and pyyaml, pinned in `uv.lock`. It is not
  installed by default: `make setup-train` (`uv sync --locked --group train`)
  installs it. CI does not install it.
- **`ohmsight/train/common.py`**, used by every training script:
  - `seed_everything(seed)`: seeds Python, NumPy and PyTorch, and makes
    PyTorch choose deterministic GPU algorithms.
  - `select_device("auto" | "cpu" | "cuda" | "mps")`: a CUDA GPU if there is
    one, else Apple's MPS, else the CPU. It never fails for want of a GPU:
    it falls back to the CPU and says why (no PyTorch, a CPU-only PyTorch
    build, or no GPU found).
  - `load_config(name, Schema)`: reads `configs/<name>.yaml` and checks it
    against a dataclass. The dataclass's type hints say what each setting
    must be; its `__post_init__` checks ranges. Errors name the file and the
    setting.
  - `make_run_dir(name, config)`: makes `runs/<name>/<UTC time>/`, as
    `runs/color/20261214T021300Z/`, with `config.yaml` (every setting,
    defaults filled in) and `run.json` (the git commit, and whether files
    differed from it).
  - `mlflow_run(...)` and `log_metrics(...)`: log a run's settings, commit and
    metrics to MLflow in `mlruns/mlflow.db` (SQLite), with artifacts in
    `mlruns/artifacts/`.
- The module imports without PyTorch and MLflow; only the functions that need
  them import them.

## Why

- **MLflow's file store is closing.** The step asked for MLflow with a local
  file store (`./mlruns`). MLflow 3.18.1, the version in `uv.lock`, refuses
  it: it raises an error saying the file store is in maintenance mode and
  will not get updates, and asks for a database such as
  `sqlite:///mlflow.db`. Setting `MLFLOW_ALLOW_FILE_STORE=true` turns the
  error off. A SQLite file is still one local file, needs no server, and is
  what MLflow recommends, so the store is `mlruns/mlflow.db`. `mlruns/` is
  already git-ignored.
- **The GPU may not be local.** PyPI's PyTorch wheels for Windows are
  CPU-only, so on Windows the `train` group trains on the CPU even with an
  NVIDIA card. Linux wheels include CUDA, so the same lock trains on the GPU
  of a free Colab or Kaggle notebook (`docs/colab.md`). Code that picks the
  device and says why keeps one script for both.
- **CI and everyday work stay light.** PyTorch alone is gigabytes. Imports
  inside functions keep `ohmsight.train` importable, and its tests running,
  without the `train` group. The tests stand in for PyTorch and MLflow, and
  also run against the real libraries when they are installed.
- **A run can be repeated.** The resolved config and the commit are saved
  next to its results. A run from uncommitted code says so (`git_dirty`).
- **UTC folder names** sort by time and mean the same on a laptop and on
  Colab.
- **Dataclass configs** keep each setting's default, type, limits and
  documentation in one place, with no extra library.

## Alternatives rejected

- **MLflow's file store with `MLFLOW_ALLOW_FILE_STORE=true`.** It works today,
  but every process would need the variable, and MLflow says the store will
  get no further updates.
- **Installing PyTorch's CUDA build on Windows** (from PyTorch's own package
  index). A download of several gigabytes, and the lock would need a second
  package index for one platform. It can be added later if local GPU training is
  wanted.
- **Hydra, OmegaConf or pydantic for configs.** More to learn and to pin;
  dataclasses do what is needed.
- **Weights & Biases.** Needs an online account and sends run data out.
- **TensorBoard alone.** It plots metrics but does not keep settings and
  artifacts with each run.
- **Installing the `train` group by default.** Every `make setup` and every
  CI run would download PyTorch.

## Consequences

- On a machine that trains, run `make setup-train`, not `make setup`:
  `make setup` syncs exactly the default groups and so removes the `train`
  group again. `uv run` does not remove it.
- View the runs with
  `uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.
- mypy treats `torch` and `mlflow` as untyped when they are not installed
  and checks them when they are; the code passes both ways.
- Training scripts in later steps start with `load_config`,
  `seed_everything`, `select_device`, `make_run_dir` and `mlflow_run`.
