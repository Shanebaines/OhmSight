# Training on a free GPU: Google Colab or Kaggle

**Colab is optional.** The three models train on your own PC with
`make train-local`, with an NVIDIA GPU or on the CPU, and the run can be
stopped and resumed: see [docs/local_training.md](local_training.md). Use
this guide only if your PC has no GPU and the CPU estimate of `make
benchmark-local` is too long, or if you want to train somewhere else.

On Linux, `uv.lock` installs PyTorch's CUDA build from PyPI, so a free Colab
or Kaggle notebook trains on its GPU with no change to the code. (On Windows,
the lock takes the CUDA build from PyTorch's own index; see
[decision 0019](decisions/0019-local-training.md).)

The plan for each session: get a GPU, clone the repository, install the
`train` group, bring the data, run the `make` targets, and take the results
home before the session ends.

`make train-detector`, `make train-bands` and `make train-color` work now.

## 1. Get a GPU

- **Colab** (<https://colab.research.google.com>): New notebook, then
  *Runtime > Change runtime type > T4 GPU*.
- **Kaggle** (<https://www.kaggle.com/code>): New notebook, then in the
  *Settings* panel set *Accelerator* to a GPU and turn *Internet* on (Kaggle
  asks for a verified phone number for both).

Free GPU time is limited, and the limits change. Check them on each site,
and plan for a session that can end without warning.

## 2. Clone and install

In a notebook cell, `!` runs a shell command and `%cd` changes the folder for
the cells that follow:

```text
!git clone https://github.com/Shanebaines/OhmSight.git
%cd OhmSight
!git checkout dev
!pip install uv==0.13.15
!make setup-train
```

`make setup-train` installs the exact versions in `uv.lock`, the `train`
group included, into `.venv/` (with the Python version in `.python-version`,
which uv downloads if the notebook lacks it). Do not run `make setup` afterwards: it installs only the
default groups and removes the training libraries again.

If the repository is private, Colab cannot clone it anonymously. Either
clone with a GitHub fine-grained token that can only read this repository
(paste it at the prompt, never into the notebook text), or upload a zip of
the repository as with the data below.

Check that the GPU is found:

```text
!uv run python -c "from ohmsight.train.common import select_device; print(select_device().summary())"
```

It prints `Device: cuda:0` with the GPU's name and memory, or the reason it
fell back to the CPU.

## 3. Bring the data

`data/` is git-ignored, so the clone has only the committed parts:
`data/splits/` (the split lists and the frozen test checksum) and the
`data/real_world/` README. Bring a copy of the working data, never the
original dataset folder.

On your computer, zip what training needs from `data/`, for example in
PowerShell (the zip holds `canonical/` and `manifest.csv` at its top):

```powershell
Compress-Archive -Path data\canonical, data\manifest.csv -DestinationPath ohmsight-data.zip
```

Synthetic images need no upload: `make synthetic` makes the same images from
the same seed on the notebook. Neither do the band localizer's crops: `make
band-crops` cuts them from `data/canonical/` and `data/synthetic/`. Labelled
real band crops and their colors ([band_labels.md](band_labels.md)) do
need it: add `data\band_labels` to the zip once you have some.

**Colab:** upload `ohmsight-data.zip` to Google Drive once, then in each
session:

```python
from google.colab import drive

drive.mount("/content/drive")
```

```text
!unzip -q /content/drive/MyDrive/ohmsight-data.zip -d data
!make verify-split
```

**Kaggle:** upload `ohmsight-data.zip` as a private dataset (*Datasets >
New Dataset*) and add it to the notebook (*Add Input*). Kaggle unpacks the
zip on upload and mounts it read-only, so copy its files into `data/`:

```text
!cp -r /kaggle/input/<your-dataset>/* data/
!make verify-split
```

`make verify-split` checks that the test split is still the frozen one
before anything trains.

## 4. Train

```text
!make check-augmentation
!make train-detector
```

`make check-augmentation` is a quick test that the setup works. Each
training target writes its run to `runs/<name>/<time>/` (with the exact
config and git commit) and logs to MLflow in `mlruns/`. Starting weights
are downloaded to `models/pretrained/`.

`make train-detector` ends by printing where its best weights are,
`runs/detector/<time>/weights/best.pt`, and the command that scores them on
the val split:

```text
!make eval-detector WEIGHTS=runs/detector/<time>/weights/best.pt
```

It writes `reports/detector_metrics.json`, `reports/detector_pr_curve.png`
and `reports/detector_samples.png`. Add `SPLIT=test` only once, for the final
model: the test split is never used to choose anything.

The band localizer trains on level crops of the synthetic resistors (and
any real crops you labelled):

```text
!make synthetic
!make band-crops
!make train-bands
!make eval-bands WEIGHTS=runs/bands/<time>/weights/best.pt DATA=synthetic
```

`DATA=synthetic` scores the weights on the synthetic holdout and writes
`runs/bands/<time>/eval/bands_metrics.json`: numbers about the renderer,
kept out of `reports/`. Real numbers need labelled real val crops; then
`make eval-bands WEIGHTS=…` without `DATA` writes
`reports/bands_metrics.json` ([band_labels.md](band_labels.md)).

The color classifier trains on one crop per band, cut from those level
crops. Train it once per white-balance setting, then score both with the
classical baseline:

```text
!make color-crops
!make train-color
!make train-color WB=gray_world
!make eval-color WEIGHTS="runs/color/<time 1>/weights/best.pt runs/color/<time 2>/weights/best.pt" DATA=synthetic
```

Each training run saves `best.pt` and, beside it, `temperature.json`: the
temperature fitted on val. `DATA=synthetic` writes
`runs/color/eval/<time>/color_metrics.json` and `color_confusion.png`, kept
out of `reports/`. Real numbers need band colors in
`data/band_labels/colors.csv` ([band_labels.md](band_labels.md)).

Once the three models are trained, export them to ONNX and check them
against their PyTorch weights ([models.md](models.md)):

```text
!make export-onnx DETECTOR=runs/detector/<time>/weights/best.pt BANDS=runs/bands/<time>/weights/best.pt COLOR=runs/color/<time>/weights/best.pt
!make parity
```

The files go to `models/`, which the next section copies home.

## 5. Take the results home

The notebook's disk is wiped when the session ends. Copy the results out
first.

**Colab**, to Drive:

```text
!mkdir -p /content/drive/MyDrive/ohmsight-results
!cp -r runs mlruns models reports /content/drive/MyDrive/ohmsight-results/
```

or as a download:

```text
!zip -qr results.zip runs mlruns models reports
```

```python
from google.colab import files

files.download("results.zip")
```

**Kaggle:** copy the folders to `/kaggle/working/`, then *Save Version*; the
files appear under the notebook's *Output*, ready to download.

Unzip the results into your local clone. Small metric files and figures
under `reports/` are committed; `runs/`, `mlruns/` and `models/` stay
git-ignored.

MLflow records each run's artifact folder as an absolute path on the
notebook (under `/content/` or `/kaggle/`). Metrics and settings show
anywhere, with
`uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`, but
artifact links open only on the notebook. The same `config.yaml` and
`run.json` are in each run's folder under `runs/`.

## Good to know

- Results on Colab and on your computer can differ slightly even with the
  same seed: GPU and CPU arithmetic differ.
- The trained models carry the Ultralytics AGPL-3.0 terms; see the license
  section of the README.
- Why training works this way: `docs/decisions/0014-training-infrastructure.md`.
- Why the detector trains this way: `docs/decisions/0015-resistor-detector.md`.
- Why the band localizer works this way:
  `docs/decisions/0016-band-localizer.md`.
- Why the color classifiers work this way:
  `docs/decisions/0017-color-classifier.md`.
- Why the models are exported this way: `docs/decisions/0018-onnx-export.md`.
