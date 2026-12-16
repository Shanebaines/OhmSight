# 0019: Training on the student's PC: CUDA PyTorch, a working folder, profiles, train-local

- Date: 2026-12-16
- Status: accepted

## What

- **CUDA PyTorch on Windows.** On Windows, `torch` and `torchvision` come
  from PyTorch's CUDA 13.2 index (`[tool.uv.sources]` in `pyproject.toml`).
  They are pinned in `uv.lock`, at the same versions as before, in their GPU
  build. Linux and macOS keep PyPI's builds.
- **A working folder** (`ohmsight/paths.py`). The large, git-ignored folders
  `data/`, `runs/`, `mlruns/` and `models/` live in it. It is set by
  `OHMSIGHT_WORKDIR`, else `workdir:` in `configs/paths.yaml`, else the
  repository. Two exceptions stay in the repository: `data/splits/` and
  `data/real_world/`, because git tracks files in them.
- **A disk plan** (`scripts/disk_plan.py`, `make disk`). For each stage it
  prints where it writes, an estimate of its need, and the free space of each
  drive. Estimates are measured from existing files when there are some. It
  fails when a drive is short.
- **Local profiles** (`configs/local/gpu/`, `configs/local/cpu/`). One config
  per model, sized to the hardware.
  - A profile may change only the hardware settings: `device`, `amp`,
    `epochs`, `patience`, `imgsz`, `batch`, `workers`.
  - `ohmsight.train.local.load_profile` refuses anything else, so the
    color-safe settings stay those of the base configs.
  - Mixed precision only on the GPU, `workers: 0` on Windows, seed 0.
- **A benchmark** (`make benchmark-local`). It prepares the data if needed,
  then trains each model for one epoch. It extrapolates the longest full
  training and writes the timings to `reports/csv/benchmark_<profile>.csv`.
- **`make train-local`** (`python -m ohmsight.train.local run`). It runs
  four stages one after another: data, detector, bands, color.
  - Each stage runs in a child process (`... local stage <name>`). The parent
    copies its output to the console and to
    `runs/local/<profile>/logs/<stage>.log`.
  - `runs/local/<profile>/state.json` records each stage's status and run
    folder. It is written atomically.
  - Re-running skips the stages that are done and resumes the stopped one.
    The YOLO models resume from Ultralytics' `weights/last.pt`. The color
    classifier resumes from a new `weights/resume.pt`: weights, optimizer,
    schedule, gradient scaler, shuffle order, random states, history and
    early-stopping state, saved after every epoch.
  - A resumed run keeps its own `config.yaml`. A finished run is never
    trained again.
  - On Windows the run asks the system not to sleep while it trains.
- **`make csv`** (`scripts/export_training_csv.py`). It reads each model's
  run folder and writes plain CSV files to `reports/csv/`:
  - one file per model, with a row per epoch;
  - `final_summary.csv`, with a row per model: validation metrics only.

  The columns are in `docs/reports_csv.md`.

## Why

- The student trains on their own PC, which has an NVIDIA GPU (RTX 2050,
  4 GB). PyPI's Windows wheels of PyTorch are CPU-only, so without the CUDA
  index the GPU sat unused.
- The system drive is nearly full, and a training stack writes gigabytes. A
  working folder lets the large files move to another drive without moving
  the repository. The disk plan shows the need before a long run fails
  halfway.
- Profiles keep hardware choices out of the base configs, which Colab and
  CI still use. The equality check means a profile can't quietly break the
  brief's color rules.
- A one-epoch benchmark measures this machine instead of guessing. Writing it
  to `reports/` keeps the rule that every number comes from a saved run.
- Training takes about an hour on this GPU, and much longer on the CPU. A
  laptop that sleeps, a Windows Update restart or a Ctrl+C must not cost the
  finished epochs. Resuming from the last epoch keeps the loss to one epoch
  at most.
- **Why the color classifier saves its whole state.** Saving only the
  weights would restart the cosine schedule and the optimizer's moments.
  Saving the whole state makes a resumed run train as if it had never
  stopped. A test checks this: a run stopped in epoch 2 and resumed gives
  the same results as one that never stopped.
- **Why a child process per stage.** Each model starts with an empty GPU,
  and a crash in one stage cannot take the others down. The parent can also
  log everything the stage prints, from Ultralytics and the data scripts too.
- **Why CSV files.** Plain CSV opens anywhere and diffs well in git. The
  rule that every number comes from a saved script output also covers the
  training curves.

## Alternatives rejected

- **A CPU/CUDA choice as two conflicting dependency groups.** That is more
  setup and two lockfile forks to keep. The CUDA build also runs on the CPU,
  so one build serves both.
- **Installing CUDA PyTorch by hand outside the lockfile.** `make
  setup-train` would silently put the CPU build back, and the environment
  would no longer be reproducible.
- **Moving every folder, `data/splits/` included.** The frozen test split
  works because its lists and checksum are committed. Moving them would
  break that.
- **A workdir inside the repository.** Only `/data/*` is ignored at the
  root, so a manifest in `work/data/` would show up in git.
- **Ultralytics' AutoBatch** (`batch: -1`). It changes the batch from run to
  run. A fixed batch checked by the benchmark's peak GPU memory is
  repeatable.
- **Running the stages in one process.** It is simpler, but GPU memory and
  Ultralytics' global state would carry over between models. Its output
  could also not be logged as a whole.
- **Ultralytics' `save_period` or `time` limits for resuming.** These save
  extra copies or stop at a fixed time. `last.pt` already holds what a
  resume needs.
- **Picking runs from the state file in `make csv`.** The exporter reads the
  run folders, so it also works for runs from `make train-<model>` and on
  Colab. It takes each model's newest run, and the console and the summary
  name the run used.
- **Hashing the parsed config instead of `config.yaml`.** The file's SHA-256
  is what `make export-onnx` records, so the two can be matched.

## Consequences

- On Windows, `make setup-train` downloads the CUDA build (about 2.1 GB).
  Moving uv's cache with `UV_CACHE_DIR` keeps it off a full system drive.
- Training run folders now record the hardware in `run.json`. The color
  classifier's `results.csv` has a `time` column (seconds since training
  started), like Ultralytics'.
- The detector and band localizer configs say `amp: true` and the color
  config `amp: false`. That is what they did before, now written down.
- Ultralytics starts its `time` column from 0 when a run resumes. `make csv`
  adds the parts up, so `elapsed_seconds` is the whole training time.
- A color run folder now also holds `weights/resume.pt`, three times the
  size of `best.pt` (the weights plus the optimizer's two moments; 18.6 MB
  against 6.2 MB for MobileNetV3-small).
- The first epoch in a new process can be much slower than the next, while
  the images are read from disk for the first time. The benchmark times one
  epoch, so the real training can take a few minutes more or less than its
  estimate.
