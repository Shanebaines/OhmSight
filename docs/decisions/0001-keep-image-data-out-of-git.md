# 0001: Keep image data out of git

- Date: 2026-12-13
- Status: accepted

## What

`.gitignore` ignores images and videos by file extension (`*.jpg`, `*.png`,
`*.mp4`, ...), plus `data/`, `models/`, `runs/`, `mlruns/` and model weight
files (`*.pt`, `*.onnx`, ...).

What is committed: code, configs, the band lookup tables
(`4-band/4-band.json`, `5-band/5-band.json`), and small reports. Images under
`reports/` and `docs/` are re-included with `!` rules, because figures belong
in the repo.

## Why

- The original dataset is about 280 MB (1,398 images in `4-band/`, `5-band/`
  and `train/`). Anything committed to git stays in its history even after
  you delete it, so every clone would download all of it forever.
- Images are binary. Git cannot show a useful diff of a photo, so storing
  them in git adds weight and gives none of git's usual benefits.
- Ignoring by extension is a safety net: a new folder of photos added
  anywhere in the repo is ignored without anyone remembering to add a rule.

## Alternatives rejected

- **Ignore the dataset folders by name** (`/train/`, `/4-band/*/`, ...):
  works today, but the next new photo folder would be committed by accident.
- **Git LFS**: keeps large files out of the normal history, but GitHub's free
  LFS quota is limited and we do not need image history in git.
- **DVC (Data Version Control)**: versions datasets properly, but adds a tool
  and a storage backend. Worth revisiting if we need to track dataset versions.

## Consequences

- A fresh clone has no images. Before training is possible, the student must
  decide how to share the dataset (for example a cloud drive or a release
  archive) and document it in the README.
- When the web app is added, its static images need their own `!` rule in
  `.gitignore`.
