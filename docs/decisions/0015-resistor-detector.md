# 0015: The resistor detector: YOLO11 with color-safe settings, scored by our own metrics

- Date: 2026-12-14
- Status: accepted

## What

- `make train-detector` (`ohmsight/train/detector.py`) trains Ultralytics
  YOLO11n, or YOLO11s (`model:` in `configs/detector.yaml`), for one class,
  `resistor`. It starts from Ultralytics' COCO-pretrained weights, which are
  downloaded once to `models/pretrained/`.
- **Train** is the train split of `data/canonical/detection/`. That includes
  the images labelled with no resistor (other components, such as
  capacitors), kept as hard negatives: 99 in train
  ([split report](../../reports/split_report.md)). `exclude:` leaves out
  the four of them that do show a resistor
  ([0012](0012-synthetic-images.md)). With `synthetic: true` (off by
  default), `data/synthetic/detection/` joins train. **Val** is the val
  split. The run's `data.yaml` has no test entry.
- **Early stopping** after 20 epochs without a better val score. **Seed** 0,
  with Ultralytics' `deterministic` on.
- **Color-safe augmentation**, set with Ultralytics' own settings:
  - `hsv_h` 0.005; at most 1/180 is accepted.
  - `hsv_s` and `hsv_v` 0.3.
  - Flips both ways, no rotation.
  - Mosaic on, then off for the last 10 epochs.
  - `bgr`, `mixup`, `cutmix` and `copy_paste` are fixed at 0 in the code
    and cannot be configured.
- `make eval-detector WEIGHTS=…` (`scripts/eval_detector.py`) scores the
  weights on **val**, or on **test** only with `SPLIT=test`. It writes
  precision, recall, mAP@50 and mAP@50-95 to `reports/detector_metrics.json`,
  with a PR curve and sample predictions. The metrics come from
  `ohmsight/eval/detection.py`:
  - COCO's matching, by score, to the best free box at or above an IoU;
  - 101-point AP, averaged over IoU 0.50 to 0.95;
  - precision and recall at the score threshold with the best F1, at
    IoU 0.5.
- Ultralytics' usage analytics are off, in this process only. Our config
  goes to MLflow as params named `config.<setting>`.

## Why

- **YOLO11n first.** It is the decided architecture, and the nano model is
  small enough for a CPU smoke test. YOLO11s is one setting away for a GPU
  run, if val recall falls short.
- **Pretrained weights.** A few hundred train images are too few to learn
  image features from scratch.
- **Hard negatives.** At inference the detector sees capacitors and other
  parts on breadboards. Ultralytics treats an empty label file as
  background, so these images teach it not to fire on other parts. The four
  that show a resistor would teach it to miss resistors instead.
- **No test in `data.yaml`.** Training cannot reach the frozen test split,
  even by mistake.
- **`hsv_h` at most 1/180, not 0.01.** Ultralytics' `RandomHSV`
  (`ultralytics/data/augment.py`) builds its hue table as
  `((x + r * 180) % 180).astype(uint8)`, with `r` drawn from
  `[-hsv_h, hsv_h]`. Hue moves in whole OpenCV steps of 1/180, and the cast
  rounds down. So a gain of 0.01 (1.8 steps) turns some hues by 2 steps,
  0.011 of the circle, which is over the brief's cap of 0.01. A gain of at
  most 1/180 turns hue by one step at most. The tests check both.
- **`hsv_s` 0.3, not Ultralytics' 0.7.** At 0.7 a beige body can come out
  grey or garish. The detector should learn on colors a real photo has.
- **The color rules live in code.** A config cannot turn on a channel swap
  or image mixing: the config loader refuses those settings as unknown.
- **Flips but no rotation.** A resistor in a photo has no up or down. Rotating
  an image makes its axis-aligned boxes loose around thin diagonal parts.
- **Our own metrics.** Ultralytics' validator needs a trained model, so a
  report built on it could only be checked by training. Ours is about 100
  lines and is tested on a worked example, and the script is tested with a
  stub model. Ultralytics' printout during training can differ slightly
  from ours, and the report uses ours. Ultralytics matches predictions to
  boxes by overlap, largest first, where COCO matches by score. It also keeps
  up to 300 boxes per image; we keep 100, as COCO does.
- **Precision and recall at the best F1.** This is one stated operating
  point, not an arbitrary threshold. The threshold is saved for the app to
  use.
- **Analytics off.** Ultralytics sends anonymous usage events to Google
  Analytics by default. OhmSight sends nothing it does not need to.
- **The `config.` prefix.** Ultralytics' MLflow callback logs its own
  arguments into the same run, and MLflow refuses a param logged twice with
  two values. Our `device: auto` would clash with its `device: cpu`, for
  example.

## Alternatives rejected

- **Ultralytics' `model.val()` for the report.** It cannot be tested without
  a trained model. It still runs during training, for early stopping.
- **pycocotools or torchmetrics.** Either is one more pinned dependency, for
  about 100 lines of code.
- **`hsv_h` 0.01, the brief's cap.** Ultralytics would apply up to 0.011.
- **Ultralytics' default augmentation.** It uses `hsv_h` 0.015 and
  `hsv_s` 0.7.
- **`yolo settings sync=False`.** It turns analytics off, but by changing the
  user's global Ultralytics settings for every project on the machine.
- **Relabelling the four images.** That changes the data; leaving them out is
  reversible and needs no new labels.
- **Synthetic images on by default.** Whether they help detection is an
  experiment to judge on val; the flag makes it a one-line change.

## Consequences

- Full training is for a GPU ([Colab or Kaggle](../colab.md)). The CPU is
  for the smoke test: `make train-detector EPOCHS=1 DEVICE=cpu`.
- A 1-epoch run has no warm-up: Ultralytics caps warm-up at `epochs - 1`, so
  it trains at the full learning rate from the first step. The smoke test
  proves the pipeline, not the model.
- The best weights are in `runs/detector/<time>/weights/best.pt`, which is
  git-ignored. Only `reports/detector_*` is committed.
- Keep `albumentations` out of the `train` group. When it is installed,
  Ultralytics adds its own Albumentations step, which turns a share of the
  images grey.
- The val and test negatives were not checked by eye. If one shows a
  resistor, a correct detection on it counts as a false positive.
- The trained weights come from Ultralytics' AGPL-3.0 weights; see the
  README.
