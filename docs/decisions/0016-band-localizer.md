# 0016: The band localizer: level crops, YOLO11 band boxes, synthetic first

- Date: 2026-12-15
- Status: accepted

## What

- **Level crops** (`ohmsight/vision/crop.py`). Given the detector's box
  around a resistor, it finds the resistor's axis, turns it level and cuts
  it out. It returns the crop and the 3 × 3 matrix that maps crop points
  back to the photo. The steps:
  1. The background color is the median CIELAB color of a ring just outside
     the box.
  2. The mask is every pixel far enough from that color (Otsu's threshold),
     opened to remove specks, inside the box only.
  3. The angle is the main axis of the mask (PCA), weighted toward the box
     center.
  4. It falls back to the box's longer side when the mask is unreliable:
     too little contrast, too small, or not elongated.
  5. The crop is centered on the box center. Its length and width are the
     larger of what the box implies at that angle and what the mask
     covers, plus a margin.
- **Band read-out** (`ohmsight/vision/bands.py`). Bands are sorted along
  the crop's x axis. Each has:
  - its box and score;
  - its center in the crop and in the photo;
  - the mean color of its middle patch;
  - `gap_before`: the gap to the previous band divided by the body length,
    which is the decoder's `ObservedBand.gap_before`.
- **The model**: Ultralytics YOLO11n *detection*, one class `band`, on level
  crops at 320 px (`configs/bands.yaml`, `make train-bands`). The training
  code the detector and the band localizer share moved to
  `ohmsight/train/yolo.py`. The detector trains exactly as before.
- **The data** (`make band-crops`, `scripts/make_band_crops.py`) is derived
  data in `data/derived/bands/`, marked by a `DERIVED.md` file:
  - **Synthetic crops.** Each synthetic photo's resistor is cut by
    `crop.py` from its detector box, as at inference. The renderer's band
    boxes are mapped into that crop through a new manifest column,
    `crop_to_image` (`make synthetic`; the images are unchanged). Every
    tenth image is held out.
  - **Real crops.** Each labelled resistor of the real photos is cut the
    same way, without band boxes, for the student to label
    ([band_labels.md](../band_labels.md)). Labelled copies live in
    `data/band_labels/`. Each crop belongs to its photo's split.
- **Validation.** The synthetic holdout is used until real val crops are
  labelled; then `val: real`.
- **Metrics** (`make eval-bands`, `ohmsight/eval/bands.py`) are measured per
  crop, at one score threshold:
  - **count accuracy**: the share of crops with as many bands found as
    labelled;
  - **localization**: mAP@50 and mAP@50-95, and the mean IoU of each
    labelled band with its best match;
  - **order accuracy**: the share of crops where the k-th band found
    overlaps the k-th labelled band (IoU 0.5), for every k.

  Real val numbers go to `reports/bands_metrics.json`. Synthetic numbers go
  to the run folder only. On test, the threshold must be the one chosen on
  val.

## Why

- **Detection, not segmentation.** On a level crop a band is close to an
  upright rectangle. A box gives its center, width and the gaps, which is
  all the color classifier and the decoder use. Band outlines cost more to
  draw by hand, and no source has any
  ([0009](0009-canonical-dataset.md)).
- **PCA on a mask, not a minimum-area rectangle.** Both need the mask.
  PCA is a few lines of numpy. Weighting it toward the box center keeps
  leads and neighboring parts from tilting the axis. A minimum-area
  rectangle needs OpenCV, or a convex hull written by hand, and one stray
  pixel moves it.
- **Center and size from the box as well as the mask.** A beige body on a
  pale bench gives a partial mask. The mask's center and length are then
  wrong, and bands fell outside the crop. The detector's box is tight
  around the body, so its center is reliable. The length it implies at the
  found angle is a floor.
- **numpy and Pillow only.** They are the package's runtime dependencies,
  and the API will run this code. OpenCV or SciPy would be one more large
  pinned dependency for a few functions.
- **Training crops cut by `crop.py`, not taken from the renderer.** The
  renderer's band crop is cut at the true angle. At inference the angle is
  estimated, with small errors and margins of its own. Cutting training
  crops the same way teaches the localizer what it will see. This is why
  the manifest needed the renderer's crop-to-photo matrix.
- **Derived data in its own marked folder.** The originals are never
  touched, `make band-crops` makes the same crops again, and the script
  refuses to clear a folder it did not make. Labels go on copies in
  `data/band_labels/`, because the derived folder is rewritten.
- **Synthetic validation for now.** The real photos have resistor boxes
  only, so there is nothing real to validate on until the student labels
  crops. The synthetic holdout drives early stopping only. It measures the
  renderer, so its numbers never go to `reports/`.
- **Augmentation:**
  - Hue, saturation and value limits as for the detector
    ([0015](0015-resistor-detector.md)).
  - No rotation: the crop is level already, and its leftover errors are in
    the data.
  - Flips both ways: band order is read in either direction, and the
    decoder finds which.
  - No mosaic: one resistor per crop, and four crops in one image would
    shrink each band to a few pixels.
- **Order accuracy.** The count can be right with a band in the wrong
  place, and mAP can be high with one band missing. The decoder needs the
  whole sequence, in order, so this metric is closest to what matters.
- **Gaps divided by the body length.** That makes them independent of the
  photo's scale. The body length is what `crop.py` found, so a margin does
  not count.

## Alternatives rejected

- **YOLO11-seg.** It needs band outlines, and the outlines would add nothing
  the decoder uses.
- **Oriented boxes (YOLO11-obb) on the whole photo.** The detector's labels
  and the real labels are upright boxes. Bands a few pixels wide in a whole
  photo are also hard to label and to find.
- **Training on the renderer's band crops.** They are cut at the true angle,
  which inference never knows.
- **A minimum-area rectangle** (`cv2.minAreaRect`): OpenCV as a dependency.
- **Labelling bands on the whole photos.** Labelling them on the level crop
  is easier and matches what the model sees.
- **A random synthetic holdout.** Every tenth image is simpler, needs no
  seed, and is just as independent: the images are separate renders.

## Consequences

- There is no real band metric until real val crops are labelled
  ([band_labels.md](../band_labels.md)). Only then is
  `reports/bands_metrics.json` written.
- A synthetic set made before this change lacks `crop_to_image`: run
  `make synthetic` again (the images come out the same), then
  `make band-crops`.
- Labels belong to crops. If `crop.py` changes later, the crops change and
  the labels no longer fit them: relabel, or regenerate and check them by
  eye. The real manifest records each crop's sha256 to make this visible.
- When the mask is unreliable, the box fallback assumes the resistor lies
  along the box's longer side. A diagonal resistor the same color as its
  background can come out tilted. The `angle_source` column of the
  manifests shows which crops used the fallback (`box`).
- Full training is for a GPU ([Colab or Kaggle](../colab.md)). The CPU is
  for the smoke test: `make train-bands EPOCHS=1 DEVICE=cpu`.
- The trained weights come from Ultralytics' AGPL-3.0 weights; see the
  README.
