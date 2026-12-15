# 0017: Band colors: a k-NN baseline, a small CNN, temperature scaling

- Date: 2026-12-15
- Status: accepted

## What

- **Band crops** (`ohmsight/color/crops.py`, `make color-crops`). Each band
  box on a level crop is widened by half a band width on each side, clipped
  to the crop, and resized to 64 × 64 px (bicubic). The crops are derived
  data in `data/derived/colors/` (`scripts/make_color_crops.py`), marked
  by a `DERIVED.md` file:
  - **Synthetic.** Every band of every synthetic level crop of
    `make band-crops`, with its color from the renderer's manifest. The
    holdout is the same every-tenth images as for the band localizer
    ([0016](0016-band-localizer.md)).
  - **Real.** Every band of the labelled real crops that has a row in
    `data/band_labels/colors.csv`: the crop id and its colors from left to
    right ([band_labels.md](../band_labels.md)). Each band is in its
    photo's split.
- **The baseline** (`ohmsight/color/baseline.py`), the control for the
  report:
  - Features from the central strip of the crop (the middle 25 % of its
    width, 60 % of its height): the median CIELAB L, a and b, and the spread
    of L (90th minus 10th percentile).
  - Features are standardized. A k-nearest-neighbour vote (k = 7), weighted
    by inverse distance. Each color also gets a pseudo-vote of 0.1, so no
    probability is ever 0.
  - numpy only. `make eval-color` fits it on the train crops in seconds, so
    it has no saved model.
- **The CNN** (`ohmsight/train/color.py`, `configs/color.yaml`,
  `make train-color`):
  - torchvision MobileNetV3-small, or EfficientNet-B0 with
    `model: efficientnet_b0`. Both start from ImageNet weights (downloaded
    to `models/pretrained/`, hash-checked), with a new 12-color last layer.
  - Input: the 64 × 64 crop, ImageNet-normalized.
  - Loss: cross-entropy with label smoothing 0.1 and class weights
    `n / (k · n_c)`, so each color present weighs the same in total.
  - AdamW with a cosine learning-rate curve over all the steps.
  - Augmentation: the color-safe settings of `configs/augment.yaml`
    ([0013](0013-color-safe-augmentation.md)). Hue moves by at most 0.01.
    There are no channel swaps and no mixup.
  - The best epoch is the one with the highest val *balanced* accuracy.
    Training stops after 15 epochs without a better one.
- **Calibration** (`ohmsight/color/calibration.py`):
  - One temperature T, fitted on the val crops only by minimizing the
    negative log likelihood (golden-section search on 1/T, T from 0.05 to
    20).
  - The expected calibration error (ECE, 15 equal-width bins) is measured
    before and after.
  - Training saves T as `temperature.json` beside `best.pt`, and
    `load_classifier` reads it back.
  - `decoder_probabilities` turns a row of calibrated probabilities into
    the `{color: probability}` mapping of the decoder's `ObservedBand`.
- **White balance** (`ohmsight/color/whitebalance.py`): optional gray-world
  correction. `make color-crops` measures the gains on the whole photo,
  clipped to 0.5–2, and stores them with each band crop. With
  `white_balance: gray_world` (`make train-color WB=gray_world`), the crops
  are scaled by those gains. It is off by default.
- **Evaluation** (`scripts/eval_color.py`, `ohmsight/eval/color.py`):
  - Both models, each under both white-balance settings.
  - Metrics: accuracy, balanced accuracy, precision and recall per color,
    the confusion matrix, and the share of mix-ups within the confusable
    groups (brown/red/orange, green/blue/violet, grey/white, yellow/gold).
    Also the ECE and NLL before and after temperature scaling.
  - Output: `color_metrics.json` and the figure `color_confusion.png`.
  - Real labelled crops go to `reports/`: the val split, or the test split
    only with `SPLIT=test`. Synthetic crops go to
    `runs/color/eval/<time>/`, never to `reports/`.

## Why

- **Crops with context, cut from `crop.py`'s level crops.** At inference
  the band boxes come from the localizer on those crops, with edges a few
  pixels off. Training crops cut the same way, with some body on each side,
  teach the CNN what it will see. The body's color also helps judge the
  band's color under the photo's light.
- **CIELAB, the median and an L spread for the baseline.** CIELAB separates
  lightness from color, so a, b and L are features a person can reason
  about. The median ignores glare and shadow pixels. Gold and silver are
  metallic: their highlights make L spread far more than paint does.
- **k-NN in numpy, not scikit-learn.** Four features need no library. The
  package's runtime dependencies stay numpy and Pillow, and the API can run
  the baseline. A k-NN has nothing to tune but k, which makes it a fair
  control.
- **MobileNetV3-small.** It is small enough for a CPU smoke test and for
  serving, and it is pretrained. EfficientNet-B0 is one config line away if
  the GPU numbers say it is worth its size.
- **Class weights and balanced accuracy.** The colors are not equally
  common: the first digit is never black, and only some tolerances are
  usual. Without the weights, the rare colors barely shape the loss. Plain accuracy would
  hide a model that never says grey, so balanced accuracy picks the best
  epoch.
- **Label smoothing.** Some band colors are honestly ambiguous on a photo
  (brown against red, gold against yellow). Smoothing keeps the CNN from
  pushing those to probability 1. The decoder needs graded probabilities
  to weigh alternatives against its E-series prior.
- **Temperature scaling on val only.** One number fitted on held-out crops
  changes how confident the model is, never which color it picks, so
  accuracy is unchanged. Fitting it on train would measure confidence on
  data the model has memorized.
- **A precise likelihood for the fit.** When a model is confident and
  right, a probability of 1 − 10⁻²⁰ rounds to 1 and its log to 0. The fit
  then sees no gain from sharpening, and a test showed T drifting the wrong
  way. Computing log(1 + x) directly fixed it.
- **Gray-world on the whole photo.** A band crop is mostly band and body,
  so gray-world on the crop itself would cancel the band's own color. The
  whole photo is closer to the scene's average. The CNN can also learn the
  light from the body around the band, so whether white balance helps is
  an experiment, hence the flag and both settings in the evaluation.
- **Synthetic validation for now, real colors later.** No real band has a
  color label yet. The synthetic holdout is enough to pick the epoch and to
  run the pipeline end to end. Its numbers measure the renderer, so they
  stay out of `reports/`, as for the band localizer
  ([0016](0016-band-localizer.md)).
- **The confusion figure.** Rows are true colors, columns predicted, with
  counts in the cells. Shading is the share of the row, in one navy ramp
  that keeps the ink numbers above 4.5:1 contrast. The display order puts
  each confusable group in one block, outlined in ink and copper and named
  in the key, so the groups do not rely on color alone.

## Alternatives rejected

- **Gradient boosting or scikit-learn's k-NN.** One more large runtime
  dependency for four features.
- **The mean color of the whole band.** Glare and shadow pull it, and it
  cannot tell gold from yellow.
- **Hand-set hue thresholds.** They break with every light source. The
  k-NN learns its boundaries from the data.
- **Crops of exactly the band box.** Box edges are a few pixels off at
  inference, and the crop would lose the body around the band.
- **Focal loss or oversampling.** Class weights do the same job with no
  extra setting, and they are easy to test.
- **Vector, matrix or Platt scaling.** More parameters to fit on a small
  val set, and they can change the predicted color.
- **A color-checker card.** Every photo would need one, and users will not
  have it.
- **Synthetic numbers in `reports/`.** They would read as model quality on
  real resistors.

## Consequences

- There are no real color metrics until real crops have their colors in
  `colors.csv` ([band_labels.md](../band_labels.md)). Then set `val: real`
  in `configs/color.yaml` and train again, so the best epoch and the
  temperature come from real crops.
- On synthetic data, val and the scored crops are the same holdout. The
  calibrated ECE there is measured where T was fitted, so it flatters it.
  The metrics file marks this with `temperature_fitted_on_these_crops`.
- If `crop.py`, the band boxes or `crops.py` change, run `make color-crops`
  again and retrain: the crops change with them.
- Full training is for a GPU ([Colab or Kaggle](../colab.md)). The CPU is
  for the smoke test: `make train-color EPOCHS=1 DEVICE=cpu`.
