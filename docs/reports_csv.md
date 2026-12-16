# The CSV result files in reports/csv/

The training results are kept as plain CSV files in
[reports/csv/](../reports/csv), small enough to commit. Any spreadsheet or
`pandas.read_csv` opens them.

| File | Made by | One row per |
| --- | --- | --- |
| `training_detector.csv` | `make csv` | epoch of the detector's run |
| `training_bands.csv` | `make csv` | epoch of the band localizer's run |
| `training_color.csv` | `make csv` | epoch of the color classifier's run |
| `final_summary.csv` | `make csv` | model |
| `benchmark_<profile>.csv` | `make benchmark-local` | model, timed for one epoch |

## How the files are written

- **Format.** UTF-8, comma separated, one header row, no index column, one
  line per row. A field with a comma in it is in double quotes, as CSV does.
- **Numbers.** A whole number is written as one (`3`). Other numbers have
  six significant digits (`0.901601`, `0.000791239`). Small numbers may use
  exponent notation (`1e-07`), which CSV readers understand.
- **Empty cells** mean the column does not apply to that model, for example
  `best_val_accuracy` for the detector.
- **Validation only.** Every metric is measured on the validation data. The
  test split is never read in training, and nothing here comes from it.
- **Which runs.** `make csv` reads each model's newest run folder in `runs/`
  that has a `results.csv`. To use other runs, give `DETECTOR=`, `BANDS=` or
  `COLOR=`: a run folder or its `weights/best.pt`. The console names the run
  used for each model, and `final_summary.csv` records it in `run_id`.

`make csv` reads only what training wrote into each run folder:

- `results.csv`: one row per epoch, from Ultralytics for the detector and
  the band localizer, and from the color trainer for the color classifier;
- `run.json`: the git commit and the hardware;
- `config.yaml`: every setting of the run.

## training_detector.csv and training_bands.csv

Both YOLO models have the same columns. They come from Ultralytics'
`results.csv` (Ultralytics 8.4).

| Column | Meaning |
| --- | --- |
| `epoch` | The epoch, from 1. |
| `train_loss` | Training loss: the sum of Ultralytics' `train/box_loss`, `train/cls_loss` and `train/dfl_loss`. Each term is already multiplied by its gain (Ultralytics' defaults: `box` 7.5, `cls` 0.5, `dfl` 1.5). It is the mean over the epoch's batches, on augmented images, while the weights change. |
| `val_loss` | The same sum on the validation images (`val/box_loss` + `val/cls_loss` + `val/dfl_loss`), not augmented. |
| `val_precision` | Box precision on val, `metrics/precision(B)`. |
| `val_recall` | Box recall on val, `metrics/recall(B)`. |
| `val_map50` | Box mAP at IoU 0.5 on val, `metrics/mAP50(B)`. |
| `val_map50_95` | Box mAP averaged over IoU 0.5 to 0.95 on val, `metrics/mAP50-95(B)`. Ultralytics keeps the epoch with the highest value as `best.pt`. |
| `lr` | Learning rate of the last batch of the epoch, `lr/pg0`. During the warmup epochs it rises; then it falls. All of Ultralytics' parameter groups have this same rate here: with `optimizer: auto` (the default), Ultralytics chooses AdamW and starts the bias warmup at 0 too. |
| `elapsed_seconds` | Seconds of training so far, at the end of this epoch, validation included. See [Time over a stop](#time-over-a-stop). |

## training_color.csv

From the color trainer's `results.csv` (`ohmsight.train.color`).

| Column | Meaning |
| --- | --- |
| `epoch` | The epoch, from 1. |
| `train_loss` | Training loss: the cross-entropy the network was trained on, with label smoothing 0.1 and class weights (rare colors weigh more). It is the mean over the epoch's augmented crops, while the weights change. |
| `val_loss` | Mean negative log-likelihood on the validation crops, without label smoothing or class weights. It measures something a little different from `train_loss`, so compare the trend of each curve, not their levels. |
| `val_accuracy` | Fraction of val crops whose color is right. |
| `val_balanced_accuracy` | Mean recall over the colors present in val, so each color counts the same however many crops it has. The epoch with the highest value is kept as `best.pt`. |
| `lr` | Learning rate at the start of the epoch. It follows a cosine curve towards 0. |
| `elapsed_seconds` | Seconds of training so far, at the end of this epoch, validation included. See [Time over a stop](#time-over-a-stop). |

## final_summary.csv

One row per model: `detector`, `bands`, `color`.

| Column | Meaning |
| --- | --- |
| `model` | `detector`, `bands` or `color`. |
| `run_id` | The run: `<model>/<UTC start time>`, its folder under `runs/`. |
| `config_sha256` | SHA-256 of the run's `config.yaml`, every setting of the run. Two runs with the same value had the same settings. `make export-onnx` records the same hash in `models/model_manifest.json`. |
| `git_commit` | The commit of the code when the run started, from `run.json`. |
| `git_dirty` | `true` if files differed from that commit when the run started. Then the commit alone does not give back the exact code. |
| `device` | What trained: `cuda:0` (the first GPU) or `cpu`. |
| `hardware` | That device: the GPU's name and memory, or the processor. |
| `cpu` | The processor's name. |
| `os` | The operating system. |
| `total_training_seconds` | `elapsed_seconds` of the last epoch: the whole training time, over every resume. |
| `epochs_trained` | Epochs with a result. Fewer than the config's `epochs` when early stopping ended training sooner. |
| `best_epoch` | The epoch whose weights are `best.pt`: the first epoch with the highest `best_by` metric. It is worked out from `results.csv`, the way the trainer chose it. |
| `best_by` | The val metric that chose the best epoch: `val_map50_95` for the YOLO models, `val_balanced_accuracy` for the color classifier. |
| `best_val_loss` | `val_loss` at the best epoch. |
| `best_val_precision` | `val_precision` at the best epoch (YOLO models). |
| `best_val_recall` | `val_recall` at the best epoch (YOLO models). |
| `best_val_map50` | `val_map50` at the best epoch (YOLO models). |
| `best_val_map50_95` | `val_map50_95` at the best epoch (YOLO models). |
| `best_val_accuracy` | `val_accuracy` at the best epoch (color classifier). |
| `best_val_balanced_accuracy` | `val_balanced_accuracy` at the best epoch (color classifier). |

## Time over a stop

`make train-local` can be stopped and run again. It goes on from the last
saved epoch.

- **The time adds up.** `elapsed_seconds` is the sum of the time of each
  part. Ultralytics starts its own `time` column from 0 when a run resumes,
  so `make csv` adds the time before the stop. The color trainer already
  goes on from where it was.
- **What is not counted:**
  - the time while training was stopped;
  - the part of an epoch that a stop cut short. That epoch is trained again,
    and that second time counts.
- **One row per epoch.** A stop just after an epoch's row was written, but
  before its checkpoint was saved, makes the trainer redo that epoch. Then
  `make csv` keeps the later row.

## benchmark_<profile>.csv

Written by `make benchmark-local PROFILE=<profile>`
([docs/local_training.md](local_training.md)). It trains each model for one
epoch with the profile's settings and predicts the full training.

| Column | Meaning |
| --- | --- |
| `profile` | `gpu` or `cpu`, the profile in `configs/local/`. |
| `model` | `detector`, `bands` or `color`. |
| `device` | What trained: the GPU's name and memory, or the processor. |
| `imgsz` | Image size in pixels: the long side for the YOLO models, the crop side for the color classifier. |
| `batch` | Images per batch. |
| `amp` | `true` if mixed precision was on (GPU only). |
| `workers` | Data-loading processes. 0 means images load in the training process, as on Windows. |
| `epochs` | The profile's epoch cap for the full training. |
| `patience` | Epochs without improvement before early stopping. |
| `setup_seconds` | The one-epoch run's time outside its epoch: loading, the final validation, plots. |
| `epoch_seconds` | The epoch itself, training and validation (the run's `time` column). |
| `peak_gpu_memory_gib` | The most GPU memory PyTorch held during the run, in GiB. Empty on the CPU. |
| `estimated_hours` | `setup_seconds + epochs × epoch_seconds`, in hours. This is the longest the full training can take, with no early stop. |
| `run_id` | The benchmark run: `<model>/<UTC start time>` under `runs/benchmark/<profile>/`. |

The first epoch in a new process can be slower than the next ones, because
the images are read from disk for the first time.
