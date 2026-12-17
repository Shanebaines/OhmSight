# OhmSight model card

OhmSight reads the value of a through-hole resistor from a photo. Three
models run one after the other: a detector finds the resistor, a band
localizer finds its color bands, and a color classifier names each band's
color. A decoder written in plain Python then turns the colors into a value
(IEC 60062).

The text of this card is written by hand. The block under **Measured** is
written by `make eval` (`scripts/evaluate.py`) from `reports/metrics.json`
each time it runs. Do not type numbers into this card.

## Models

| Stage | Model | Input | Output |
|---|---|---|---|
| Detector | YOLO11n, one class `resistor` | the photo, letterboxed to 640 x 640 | resistor boxes with scores |
| Band localizer | YOLO11n, one class `band` | the resistor cropped, turned level, letterboxed to 320 x 320 | band boxes with scores |
| Color classifier | MobileNetV3-small, 12 colors | one 64 x 64 crop per band | color probabilities, calibrated by temperature scaling |
| Decoder | Python, no machine learning | the band probabilities and gaps | value, tolerance, confidence, alternatives and the steps |

All three run as ONNX files with ONNX Runtime on the CPU (`models/`,
[docs/models.md](models.md)). The pipeline that joins them is
`ohmsight/pipeline.py`. Its overall confidence is explained in
[decision 0020](decisions/0020-confidence-composition.md).

## Intended use

- Reading the value of a through-hole resistor with color bands (3 to 6
  bands) from a phone photo or a webcam frame, one resistor at a time.
- Learning and teaching the resistor color code: the app shows every
  decoding step, so a person can check it.

## Out of scope

- SMD resistors, which have printed digits instead of bands.
- Decisions where a wrong value could hurt someone or damage equipment
  without a check. Check the value with a multimeter before you rely on it.
- Sorting resistors with no person checking the results.

## Training data

- **Detector:** photos of resistors from one public dataset (Roboflow COCO
  export, CC BY 4.0; author and source still UNKNOWN, see
  [DATA_LICENSES.md](../DATA_LICENSES.md)). Photos that contain no resistor
  are used as negative examples. The split is made by group, so no near-copy
  of a photo is in two splits
  ([decision 0010](decisions/0010-group-split-no-leakage.md)). The test split
  is frozen and is never used for training or tuning.
- **Band localizer and color classifier:** synthetic resistors only, made by
  `make synthetic` ([decision 0012](decisions/0012-synthetic-images.md)). No
  real band boxes or band colors are labelled yet
  ([docs/band_labels.md](band_labels.md)). Their validation numbers so far
  are therefore measured on synthetic images, not on photos.
- Two source folders of resistor photos (`4-band`, `5-band`) are left out
  because their license is unknown.
- Pretrained starting weights: Ultralytics YOLO11n (AGPL-3.0) and
  torchvision's MobileNetV3-small trained on ImageNet.

## Measured

<!-- metrics:start (written by make eval; do not edit) -->

From `reports/metrics.json` (2026-12-17T06:28:12+00:00, commit `11db0f6`).

**Training data, as counted by `make eval`:**

- Detector photos (one public dataset, CC BY 4.0): train 322, val 69, frozen test 69.
- Band and color crops: synthetic holdout: 915, synthetic train: 8168.
- Synthetic resistors by band count (train): 4 bands: 782, 5 bands: 1008.
- Labelled real band crops: train: 0, val: 0, test: 0.

**Metrics** (full report: [reports/evaluation.md](../reports/evaluation.md)):

| Metric | Test split | Real-world set |
| --- | --- | --- |
| Resistor detection | mAP@50 0.982, mAP@50-95 0.701 | boxes not labelled |
| Detection at the pipeline's threshold | precision 0.959, recall 0.992 at score >= 0.25 | not measurable: no real-world photos yet (docs/capture_guide.md) |
| Band count accuracy (pipeline) | not measurable | not measurable |
| Color accuracy (pipeline bands) | not measurable | not measurable |
| Exact match: value and tolerance | not measurable | not measurable |
| Within one E-series step | not measurable | not measurable |
| Confidently wrong | not measurable | not measurable |
| Answered with a confident value | 28 of 46 (60.9%) | n/a |
| False alarms (photos without a resistor) | 2 of 23 (8.7%) | n/a |

Latency on this machine: 233 ms median, 274 ms p95 (CPU).

<!-- metrics:end -->

How each number is defined, and what could not be measured yet and why:
[reports/evaluation.md](../reports/evaluation.md). The worst failures:
[reports/failures.md](../reports/failures.md).

## Limitations

- **SMD resistors** are not supported.
- **Colored lighting** (warm bulbs, colored LEDs) shifts every band's color,
  and neighboring colors such as brown, red and orange are easy to confuse.
  The color classifier has not been measured under such light. The optional
  gray-world white balance is meant to help; the evaluation compares it.
- **Worn, dirty or discolored bands**, and bodies close in color to a band
  (blue bodies of metal-film resistors, for example), can be misread.
- **6-band resistors (temperature coefficient) and 3-band resistors** are
  not in the training data: the synthetic images have 4 and 5 bands only
  (counted in the block above). The decoder handles them, but the models
  have never been checked on them.
- **One detection dataset.** The detector has seen one dataset's cameras,
  lighting and backgrounds. How it does on other photos is unknown until the
  real-world test set exists ([docs/capture_guide.md](capture_guide.md)).
- **Overconfident colors.** On the synthetic holdout the color classifier's
  temperature hit the lower end of its range, so its probabilities are close
  to 0 or 1. The decoder's confidence then says little when a color is wrong
  ([decision 0020](decisions/0020-confidence-composition.md)).

## Ethical and privacy notes

- **Photos stay with the user.** The pipeline reads images in memory and
  writes nothing. The service and web app must keep webcam and uploaded
  frames in memory and store none unless the user opts in (a project rule in
  CLAUDE.md).
- **A wrong value can do harm.** A misread resistor can damage a circuit. The
  app flags readings it is unsure of, shows alternatives and the steps, and
  says when no value could be read. It should still be checked with a
  multimeter where it matters.
- **Licenses.** Ultralytics YOLO is AGPL-3.0: distributing OhmSight with
  it, or running it as a network service, brings the AGPL terms with it (see
  the [README](../README.md#license)). The detection photos are CC BY 4.0
  and need a credit that is not complete yet (DATA_LICENSES.md).
- **No people.** The models are trained on images of electronic parts only.
