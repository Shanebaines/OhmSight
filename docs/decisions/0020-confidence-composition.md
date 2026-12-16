# 0020: One confidence for the whole pipeline

- Date: 2026-12-16
- Status: accepted

## What

`OhmSightPipeline` (`ohmsight/pipeline.py`) runs detector, band localizer,
color classifier and decoder on one photo. It reports one overall confidence,
a weighted geometric mean of three parts:

```text
overall = detector^0.25 × bands^0.25 × decoder^0.5
```

- **detector**: the detector's score for the resistor read (the
  highest-scoring box).
- **bands**: the geometric mean of the band localizer's scores for the bands
  the decoder read. A band the decoder left out does not count.
- **decoder**: the decoder's confidence, the value's share of the score of
  all readings (0007). It comes from probabilities calibrated by temperature
  scaling on val (0017).

A value is reported as **low confidence** when `overall` is below 0.5 *or*
the decoder flags it `unsure` (0007: below 0.7, or a runner-up at a quarter
of the best or more). The value is still returned, as a best guess with its
alternatives.

The other failure reasons, in the order the stages meet them:

1. **no resistor found**: no box scores 0.25 or more.
2. **no color in the image**: a resistor was found, but all three channels
   are equal (a grayscale photo).
3. **resistor too small**: the body is shorter than 32 pixels in the image
   as read (`min_body_px`). Below that, the narrow bands are under 2 pixels
   wide; a test checks this against the renderer's band layouts.
4. **too few bands**: fewer than 3 bands.
5. **too many bands**: more than 6 bands, and the decoder cannot leave one out.
6. **no valid reading**: no reading is a valid color code (for example gold
   at both ends).

The weights and thresholds are named constants (`DETECTOR_WEIGHT`,
`BANDS_WEIGHT`, `DECODER_WEIGHT`, `MIN_CONFIDENCE`) and settings
(`PipelineSettings`). Like the decoder's, they are starting values, not
tuned ones.

This note was asked for as 0005, but 0005 is the color-code note, so it takes
the next free number.

## Why

- **A geometric mean cannot hide a failed stage.** If any part is 0, the
  overall confidence is 0. A wrong box, spurious bands or a coin-flip color
  each make the value wrong, whatever the other stages say.
- **It stays on the parts' scale.** Three parts of 0.8 give 0.8, so the
  number is readable next to its parts. The weights add up to 1.
- **The decoder weighs as much as the other two together.** Its part is the
  only calibrated one, and it carries the color evidence the value is made
  of: band probabilities, the E-series prior and the orientation clues. The
  detector's and localizer's scores are uncalibrated YOLO confidences. They
  say whether the right object and the right bands were found, not how
  likely the value is.
- **The decoder's own doubt is enough to warn.** When two values are close
  (4.7 kΩ against 47 kΩ when the multiplier is red or orange), a confident
  detector and localizer cannot settle it. 0007 meant `unsure` to make the
  UI ask for another photo instead of showing a wrong value, so it counts as
  low confidence.
- **A failure is a reason, not just a low number.** "Too few bands" or "no
  color in the image" tells the user what to change: move closer, or use a
  color photo.

## Alternatives rejected

- **Plain product** (`detector × bands × decoder`): reads as "every stage is
  right" only if each part is a probability. The YOLO scores are not. A
  correct detection often scores 0.6 to 0.9, so the product would call most
  good reads low confidence.
- **Arithmetic mean**: one failed stage hides behind two confident ones.
  1, 1 and 0 average to 0.67 for a value that is certainly wrong.
- **Minimum of the three**: ignores everything but the weakest stage, so two
  weak stages count no more than one.
- **A learned combination** (for example logistic regression on val, which
  predicts whether the value is right): the best choice once there are
  enough labelled validation photos run through the whole pipeline. It is
  the natural follow-up, fitted on val only. Until then it would be fitted on
  too few examples to trust.
- **The decoder's confidence alone**: a confident reading of spurious bands,
  or of the wrong object, would look certain.

## Consequences

- `PipelineResult.confidence` gives the overall number and its three parts,
  so the UI can show which stage is unsure.
- The stream smoothing (`ohmsight/smoothing.py`) weighs each frame's vote by
  the overall confidence. Its defaults: a vote over the last 12 frames, and a
  lock after 8 frames in a row with the same value.
- Tune the weights, `MIN_CONFIDENCE` and the box thresholds on the
  validation split, never on the test split, and save the results under
  `reports/`. A reliability curve of the overall confidence on val (is it
  right 80% of the time at 0.8?) is the test of this choice.
- **Known problem: the decoder's part is only as good as the color
  calibration.** The color model trained on 2026-12-16 is fitted on a
  synthetic holdout it classifies without a single error. On such data a
  sharper softmax always scores better, so the temperature fit stopped at the
  lowest temperature it allows (0.05, `TEMPERATURE_RANGE`). Its probabilities
  are then all but one-hot, the decoder's confidence is about 1 for every
  reading, and the overall confidence cannot flag a doubtful reading. The
  pipeline smoke test showed it: on a resistor about 15 pixels long, a
  spurious fifth band gave a wrong value at full confidence (now stopped by
  `resistor too small`). Fix the calibration on its own (for example: keep
  the temperature at 1 when the fit hits its bound, and calibrate on labelled
  real val crops once there are some) before tuning anything here.
