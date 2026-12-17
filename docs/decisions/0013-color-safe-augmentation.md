# 0013: Color-safe augmentation, checked by measuring band colors

- Date: 2026-12-14
- Status: accepted

## What

`ohmsight/train/augment.py` augments training images with what a camera and
its light change, never the paint. It uses only numpy and Pillow, takes and
returns RGB uint8 arrays, and draws all randomness from the generator passed
in. In order:

1. **Geometry**: rotation, scale and a slight perspective tilt, done as one
   warp. The image is mirrored at its edges, so no black corners appear.
2. **Light**: an illumination cast in CIELAB (lightness L scaled; a and b
   moved together by at most `lab_ab_shift` in any direction), brightness,
   contrast, and a hue jitter.
3. **Camera**: Gaussian blur, Gaussian noise, and JPEG compression through
   Pillow's real JPEG codec.

There is no channel swap, no grayscale, no mixup and no hue jitter beyond
`HUE_CAP` = 0.01 of the HSV hue circle. The cap is enforced twice:
`AugmentConfig` refuses a larger `hue_shift` (so a bad `configs/augment.yaml`
fails when it is loaded), and `shift_hue` refuses a larger shift.

`scripts/check_augmentation.py` (`make check-augmentation`) measures the
result. It paints band crops of all 12 colors, applies **every augmentation
at once** to each (every chance set to 1), and compares the mean CIELAB color
of the middle of each crop before and after:

- Chromatic colors (brown, red, orange, yellow, green, blue, violet, gold):
  the hue angle may move at most **10°**.
- Achromatic colors (black, grey, white, silver): the chroma may grow by at
  most **10**.

It fails if any one crop breaks its limit, and writes
[`reports/augmentation_check.png`](../../reports/augmentation_check.png) (24
crops, original beside augmented) and
[`reports/augmentation_check.md`](../../reports/augmentation_check.md) (the
measurements and the paint colors).

## Why

- **The color is the label.** An augmentation that changes a band's paint
  changes its label without saying so. Only changes a real photo could show
  keep the label true.
- **The tolerances come from the paints.** Red and orange are the two band
  colors closest in hue that differ mainly in hue: 20.8° apart in CIELAB
  (`reports/augmentation_check.md`). A shift of at most half that keeps a red
  band nearer to red than to orange. Brown, orange and gold share hues and
  differ in lightness and chroma, so hue alone does not separate them. The
  achromatic paints have chroma under 4, the least saturated chromatic paint
  (brown) 31.5, so a gain of 10 still reads as gray.
- **Every augmentation at once is the hardest case.** Each one alone is
  mild; colors drift when they stack. Checking the stack bounds every image
  that training can produce with these ranges.
- **The defaults were set by the check.** Brown has the least chroma, so
  any tint or hue jitter turns its hue the most. With the hue jitter at the
  full 0.01, brown sits right at the 10° limit and fails in larger runs
  (`--crops 16 --repeats 16`). So the default `hue_shift` is 0.005, half the
  cap, and the tint is small (`lab_ab_shift` 1.5). Brightening is limited to
  ×1.05: brightening clips the bright channel of yellow, orange and gold, and
  the shine on gold, which turns their hue. Darkening clips nothing, so it
  may go further (×0.8).
- **The tint is a disk, not a box.** Moving a and b each by up to 1.5 would
  allow 2.1 on the diagonals; a step of at most 1.5 in any direction is the
  same limit for every tint color.
- **Mirrored edges.** Black corners after a rotation could look like a black
  band.
- **numpy and Pillow only.** CI does not install PyTorch (the `train` group is
  optional), so code that needs it cannot be tested there. These functions
  run, and are tested, everywhere.

## Alternatives rejected

- **Albumentations.** Its last MIT release, 2.0.8 (May 2025), is no longer
  maintained; its successor, AlbumentationsX, is AGPL-3.0. Also, when
  albumentations is installed, Ultralytics adds its own Albumentations steps
  to detector training, including `ToGray` (p = 0.01), which removes color.
  Not installing it avoids that.
- **Kornia** (Apache-2.0, augments batches on the GPU). It needs PyTorch, so
  CI could not test it, and its JPEG is a differentiable approximation, not
  the real codec. Worth a look if loading data on the CPU becomes the
  bottleneck.
- **torchvision.transforms.v2.** Also needs PyTorch, and offers nothing these
  few functions need.
- **Keeping the hue of clipped colors** (moving out-of-range pixels toward
  gray in sRGB, or reducing only their CIELAB chroma). Tried: it did not
  reduce gold's hue change, which comes from its metallic shine, and it is
  more code. Plain clipping, as a camera does, with milder brightening, was
  kept.
- **Hue jitter in CIELAB instead of HSV.** The brief's 0.01 is read in the
  usual HSV units (as in torchvision's `ColorJitter` and Ultralytics'
  `hsv_h`), so the cap means what a reader expects.

## Consequences

- Training code calls `augment(image, config, rng)` per image, with `config`
  from `load_config("augment", AugmentConfig)` and `rng` from the run's seed.
- After any change to `configs/augment.yaml`, run `make check-augmentation`
  and commit both reports.
- Ultralytics trains the detector and band localizer with its own
  augmentation. Those steps must set `hsv_h` to at most 0.01 (its default is
  0.015) and keep `bgr: 0.0` and `mixup: 0.0`, and albumentations stays
  uninstalled.
- The color classifier is trained with this module, not with Ultralytics'
  classification pipeline, whose default `auto_augment: randaugment` changes
  colors.
- The conversions to CIELAB and HSV work on every pixel, so these
  augmentations suit band crops more than full photos.
