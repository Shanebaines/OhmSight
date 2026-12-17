# 0021: How the whole system is evaluated

- Date: 2026-12-17
- Status: accepted

## What

`make eval` (`scripts/evaluate.py`) runs the exported models through the
app's own pipeline on two sets: the frozen test split and the real-world
set. It writes only generated files: `reports/metrics.json`,
`reports/evaluation.md`, `reports/failures.md`, `reports/failures.png`,
`reports/model_metrics_for_web.json`, and the block between the markers of
`docs/MODEL_CARD.md`. It measures every metric the labels allow. For the
rest, it writes "not measurable" and what is missing. The rules:

- **Fixed thresholds.** Every threshold is the pipeline's default
  (`PipelineSettings`). Detection precision and recall are given at the
  pipeline's detector threshold, not at the best F1 of the test labels: that
  would choose a threshold on the test split. mAP needs no threshold.
- **Nothing fitted on the evaluated sets.** The classical baseline is fitted
  on train crops. Its temperature is fitted on the same val crops as the
  CNN's: real val crops if there are any, else the synthetic holdout.
- **End-to-end outcomes** (`ohmsight/eval/endtoend.py`). Each photo is right,
  right but flagged low confidence, wrong, wrong but flagged, a box on
  something else, no value, a false alarm, a correct "no resistor", or not
  verifiable. **Exact match** needs the value and the tolerance. A
  low-confidence best guess counts, because the app shows it, with a
  warning. **Within one E-series step** rounds both values to the E series
  of the true tolerance and allows a neighbor. **Confidently wrong** (a
  wrong value with no warning) is reported apart from these, because it is
  the error that misleads a user. **Answered** and **false alarms** need no
  value labels, so they are measured today.
- **Truth on the test split** comes from the band colors in
  `data/band_labels/colors.csv`. Those colors are labelled left to right,
  not in reading order. When both directions are valid color codes, either
  reading is accepted. The resistor read is the labelled box with the
  highest IoU with the box read, if that IoU is at least 0.5.
- **Colors two ways.** The stage alone runs on your labelled band crops. The
  bands the pipeline found are compared with the true colors when the band
  count is right, in whichever direction matches better. That direction can
  only flatter the color classifier, by at most the photos it reads
  backwards.
- **Ablations** are separate runs of the pipeline on the same photos, with
  only one part changed: classical baseline vs CNN, gray-world white balance
  on vs off, the E-series prior on vs off (a decoder switch for this only),
  and the detector with vs without synthetic images. The last one, and a CNN
  with gray world, need a training run first. The report gives the exact
  commands; their exports go into `models/ablations/`. 4-band vs 5-band
  compares the two subsets of the same photos. Ablations describe; they
  never choose. A change they suggest is a proposed next experiment, decided
  on val.
- **Latency.** 10 warm-up runs, then 200 timed runs cycling through 20
  photos with a resistor, held in memory. Each stage's median and 95th
  percentile are taken over the runs it ran in. The GPU is reported as not
  measured: the pipeline runs ONNX Runtime on the CPU
  ([decision 0018](0018-onnx-export.md)).
- **Failures.** They are ranked worst first: confidently wrong, box on
  something else, false alarm, wrong but flagged, then no value; within each,
  the higher confidence first. The diagnosis is written by rules from
  counts. Those counts are where the cascade stops, the bands found, box
  sizes, scores, and the colors mixed up. Its sentences only state those
  counts.

## Why

- The test split has resistor boxes only, and the real-world set has no
  photos yet (`reports/evaluation.md`, "What could be measured"). A report
  that skips what it cannot measure looks complete when it is not. Writing
  "not measurable: <what is missing>" shows the student what to label next.
- Choosing a threshold, a temperature or a variant on the test split makes
  its numbers optimistic, and the split is frozen to prevent that
  ([decision 0010](0010-group-split-no-leakage.md)).
- A wrong value shown with confidence is worse than no value. Exact match
  alone hides the difference.
- Running the real pipeline, not each model's own evaluation, measures what
  the app does: the crops, the thresholds, the decoder and the failure
  reasons included.

## Alternatives rejected

- **Report synthetic-holdout numbers in place of the missing ones**: they
  measure the renderer, not photos, and the synthetic holdout chose the band
  and color models' best epochs. They stay in `runs/`
  ([decision 0017](0017-color-classifier.md)).
- **Precision and recall at the best-F1 threshold of the test split**: that
  tunes on the test split.
- **Count low-confidence best guesses as wrong**: the app shows them, so
  users read them. Confidently wrong and answered are reported separately,
  so the warning still counts.
- **Label the test photos' values from the app's own reading**: a label
  copied from the model can only agree with it.
- **Retrain without synthetic data for the band and color models**: there
  are no real band labels to train on yet.

## Consequences

- `make eval` needs the exported models and ONNX Runtime (`make
  setup-train`). It takes a few minutes on the CPU.
- As labels and photos arrive (`docs/band_labels.md`,
  `docs/capture_guide.md`), the same command fills in the missing numbers.
  Nothing has to be rewritten.
- The decoder and the pipeline have an `e_series_prior` switch, used only
  by the ablation. The classical baseline can stand in for the CNN in the
  pipeline (`BaselineClassifier`).
- `reports/model_metrics_for_web.json` is what the web app reads. Each
  headline says whether it was measured, so the page never shows a number
  that was not.
