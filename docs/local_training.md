# Training on your own PC

This guide trains the three models (detector, band localizer, color
classifier) on your own computer; Colab is not needed. Why it works this
way: [decision 0019](decisions/0019-local-training.md).

In short:

```powershell
make setup-train                # once (section 1)
make disk                       # room for the large files (section 2)
make benchmark-local            # how long it will take (section 4)
make train-local PROFILE=gpu    # train the three models (sections 5 and 6)
make csv                        # the results as CSV files (section 7)
```

## 1. Install the training libraries (once)

On Windows, the project takes PyTorch from PyTorch's own CUDA 13.2 index,
because PyPI only has CPU builds for Windows. The same build also runs on a PC
without an NVIDIA GPU, on the CPU. The download is about 2.1 GB, and uv keeps
about 3 GB in its cache. That cache is on `C:` unless you move it. If `C:` is
short of room, point uv's cache at another drive **before** installing:

```powershell
setx UV_CACHE_DIR D:\uv-cache
```

Open a new terminal (setx applies to new ones), then:

```powershell
make setup-train
uv run python -c "import torch; print(torch.cuda.is_available())"
```

`True` means PyTorch sees your NVIDIA GPU. `False` with an NVIDIA GPU usually
means an old driver: install the current one from NVIDIA. Without a GPU,
use the `cpu` profile below.

## 2. Choose where the large files go

The repository holds the code, the configs and the small reports. The large,
git-ignored files go to the **working folder**:

| Folder | What |
| --- | --- |
| `data/` | working copies of the datasets, synthetic images, crops, your band labels |
| `runs/` | training runs: weights, logs, plots |
| `mlruns/` | MLflow's record of the runs |
| `models/` | pretrained weights and the exported ONNX models |

By default the working folder is the repository itself. To use another drive,
set **one** of these (the first one set wins):

1. the environment variable `OHMSIGHT_WORKDIR`, for example
   `setx OHMSIGHT_WORKDIR D:\ohmsight-work`;
2. `workdir:` in [configs/paths.yaml](../configs/paths.yaml) (the config key
   `paths.workdir`).

Rules:

- **Outside the repository.** The working folder must be the repository
  itself or a folder outside it. Inside it, git would see the files, so it is
  refused.
- **Two data folders never move.** `data/splits/` (the split lists and the
  frozen test checksum) and `data/real_world/` stay in the repository: git
  tracks files in them.
- **Moving existing files.** To move existing work, copy `data/` (without
  `splits/` and `real_world/`), `runs/`, `mlruns/` and `models/` into the
  new working folder.

Then check the room:

```powershell
make disk
```

It prints:

- the working folder;
- the free space of every drive;
- an estimate for each stage, measured from the files already there when
  possible:
  - data;
  - each training run;
  - logs;
  - the ONNX export;
  - PyTorch, if it is not installed yet.

It stops with an error (exit code 1) when a drive is short. It then says where
to move the files, or how much to free. It also tells you when another drive
has more room than the one your files go to.

## 3. Profiles: training sized to your hardware

A profile is a folder of three configs in [configs/local/](../configs/local):

| Profile | Device | Detector | Band localizer | Color classifier |
| --- | --- | --- | --- | --- |
| `gpu` | NVIDIA GPU, 4 GB | 640 px, batch 16, at most 150 epochs | 320 px, batch 32, at most 100 epochs | batch 256, at most 60 epochs |
| `cpu` | the processor | 416 px, batch 16, at most 100 epochs | 256 px, batch 32, at most 60 epochs | batch 128, at most 40 epochs |

What a profile may and may not change:

- **Only hardware settings change.** A profile changes only `device`, `amp`,
  `epochs`, `patience`, `imgsz`, `batch` and `workers` from the base configs
  (`configs/detector.yaml`, `bands.yaml`, `color.yaml`). A profile that
  changes anything else is refused, so the color-safe augmentation can't
  drift:
  - hue at most 0.01;
  - no channel swaps;
  - no mixup.
- **Fixed seeds.** Every config uses seed 0.
- **Mixed precision only on the GPU.** `amp: true` only in `gpu`. Even
  then, the trainers use it only on a CUDA device.
- **`workers: 0` on Windows.** Images load in the training process.
  Windows starts worker processes slowly and Ultralytics' workers misbehave
  there.
- **Epochs are a cap.** Early stopping (`patience`) usually ends training
  sooner.

The band localizer's crops are at most about 280 px wide. At 320 px no crop
shrinks; at 256 px only the widest shrink a little.

## 4. Benchmark: how long will it take?

```powershell
make benchmark-local PROFILE=gpu
```

This:

1. **Makes missing data.** If the synthetic images or the crops are missing
   or stale, it makes them first: `configs/synth.yaml` asks for 2000 images.
2. **Trains one epoch of each model** with the profile's settings, into
   `runs/benchmark/gpu/`. These are not real training runs.
3. **Estimates the full training.** Each model's longest time is the setup
   time plus every epoch up to the cap. Early stopping can only make it
   shorter. The benchmark epoch keeps mosaic on, as most detector epochs do.
4. **Saves and prints the timings** to `reports/csv/benchmark_gpu.csv`. The
   output includes the peak GPU memory, which shows whether the batch fits
   in 4 GB.

If the total is over 12 hours, choose a smaller plan before training:

- smaller images (`imgsz`);
- fewer epochs;
- a smaller model;
- or train the detector elsewhere (Colab, [docs/colab.md](colab.md)).

## 5. Train: `make train-local`

Run it in a terminal window of its own, not in an editor or a chat session:
the training then keeps going if those close. In PowerShell:

```powershell
cd D:\Ohmsight
$env:UV_CACHE_DIR = "D:\uv-cache"   # not needed once you ran setx (section 1)
make train-local PROFILE=gpu
```

Without `make`, the same command is
`uv run python -m ohmsight.train.local run --profile gpu`.

It runs four stages, one after another:

1. `data`: makes the synthetic images and crops if they are missing or
   stale, as the benchmark does;
2. `detector`, 3. `bands`, 4. `color`: trains each model with the profile,
   into `runs/<model>/<UTC time>/`, as `make train-<model>` does.

While it runs:

- **Progress.** The console shows each stage's output as it comes: the
  epoch, the losses, and a progress bar per epoch. A line `=== [2/4] detector
  ...` starts each stage, and `done in ...` ends it.
- **Logs.** Each stage also writes `runs/local/<profile>/logs/<stage>.log`
  in the working folder: the same text, without colors and progress-bar
  redraws. To follow a log from another window:
  `Get-Content D:\Ohmsight\runs\local\gpu\logs\detector.log -Wait -Tail 20`.
- **The test split is never used.** Each model trains on its train data and
  chooses its best epoch on validation data.

### Stopping and going on

- **Ctrl+C is safe.** The stage stops, and every finished epoch is already
  saved. Press Ctrl+C a second time only if it does not stop within a few
  minutes: that kills it at once.
- **Run the same command again to go on.** Stages that are done are
  skipped. The stopped stage goes on from its last finished epoch, with the
  run's own settings, in the same run folder. Only the epoch that was cut
  short is trained again. This also works after a crash, a closed window or
  a restart.
- **The state file.** `runs/local/<profile>/state.json` records each stage's
  status, attempts, time and run folder. To train everything again from the
  start, delete it. The old runs stay in `runs/`.
- **A failed stage.** A stage that fails (for example, out of GPU memory)
  stops the run with exit code 1. The message names its log; the end of the
  log says why. Fix the cause and run the command again.

When all stages are done, it prints the time of each stage, the three
`best.pt` files, and the commands for sections 7 and 8.

## 6. Keep the PC awake

Training takes about an hour on the GPU (the benchmark's estimate) and longer
on the CPU. A PC that sleeps pauses it. Windows Update can restart the PC
and stop it.

- **Automatic.** While `make train-local` runs, it asks Windows not to sleep
  (`SetThreadExecutionState`). The screen may still turn off. That is fine.
- **Plug the charger in.** On battery, Windows slows the GPU and may sleep
  anyway.
- **Closing the lid still sleeps** unless you change what the lid does:
  Control Panel > Power Options > *Choose what closing the lid does* > *When
  plugged in: Do nothing*. Or keep the lid open.
- **Sleep or shut down from the Start menu still stops it.** Don't.
- **Windows Update.** Pause updates for the day: Settings > Windows Update >
  *Pause updates*.
- **To be extra safe**, turn off sleep on the charger for the run:

  ```powershell
  powercfg /change standby-timeout-ac 0
  ```

  Before that, note your current setting in Settings > System > Power &
  battery > *Screen, sleep & hibernate timeouts*. Afterwards, put it back,
  for example for 30 minutes:

  ```powershell
  powercfg /change standby-timeout-ac 30
  ```

If the PC sleeps or restarts anyway, run the command again: it goes on from
the last finished epoch.

## 7. The results as CSV files

```powershell
make csv
```

This writes plain CSV files to [reports/csv/](../reports/csv), small enough
to commit:

- `training_detector.csv`, `training_bands.csv`, `training_color.csv`: one
  row per epoch, with:
  - the train and validation loss;
  - the main validation metrics;
  - the learning rate;
  - the training time so far.
- `final_summary.csv`: one row per model, with:
  - the run, its config hash, git commit and hardware;
  - the training time and the epochs trained;
  - the best epoch and its validation metrics.

It uses each model's newest run in `runs/`; `DETECTOR=`, `BANDS=` and `COLOR=`
pick others. Every column is explained in
[docs/reports_csv.md](reports_csv.md). Commit these CSV files. Never commit
the weights or the data: git ignores them.

## 8. Export and check the models

The end of `make train-local` prints these commands with your runs' paths:

```powershell
make export-onnx DETECTOR="runs/detector/<time>/weights/best.pt" BANDS="runs/bands/<time>/weights/best.pt" COLOR="runs/color/<time>/weights/best.pt"
make parity
```

`make export-onnx` writes the ONNX files and `models/model_manifest.json`.
`make parity` checks the ONNX files against the PyTorch weights. Both are
described in [docs/models.md](models.md).
