# 0012: Synthetic training images, rendered from the color code

- Date: 2026-12-14
- Status: accepted

## What

`scripts/make_synthetic.py` (`make synthetic`) uses `ohmsight/synth/` to draw
images of one resistor each, with known labels, into `data/synthetic/`:

- **Value.** A random E24 or E96 value (`configs/synth.yaml` sets the mix and
  the decades). Its bands come from `values_to_bands`, the decoder's own color
  code. E24 values get 4 bands (gold ±5%, or silver ±10% for E12 values) or
  5 bands; E96 values always get 5 bands (brown, red, green, blue or violet
  tolerance). Every value is standard for its tolerance, as on real resistors.
- **Resistor.** A dog-bone body (end caps, thinner waist, rounded ends) in
  tan, beige or light blue; bands of about equal width and gap, with the gap
  before the tolerance band 1.8 to 3 times the others; cylinder shading with
  a glossy highlight, broader and tinted for gold and silver; straight, bent
  or curved leads in three metal tones; a soft shadow.
- **Background.** A plain surface, mottled noise, a cutting-mat grid, wood
  grain, or a random crop of a *train* image labelled with no resistor.
  Four such images do show a resistor (checked by eye on 2026-12-14), so
  `photo_exclude` in the config leaves them out.
- **Camera.** Rotation, a slight perspective tilt, size from far to close,
  the light's color cast (2700 K to 7500 K) left partly by white balance,
  exposure, blur, sensor noise and JPEG quality.
- **Labels.** The same layout as `data/canonical/`. `detection/` holds the
  image and the body's box. `band/` holds the body cut out of the final JPEG
  and turned level, with a box per band. `colors/<color>/` holds one crop per
  band box. `manifest.csv` gives the exact value, the bands and how each image
  was made. `reports/synthetic_samples.png` draws the first 12 images with
  their labels, read back from the files.
- **Deterministic.** Image `i` draws everything from one generator seeded with
  `(seed, i)`. The same config, seed and photos give the same bytes, and more
  images keep the first ones unchanged.
- **Training only.** Ids are `synthetic-<seed>-<index>`, and the manifest has
  `source` = `synthetic` and `split` = `train`. The images have their own
  folder and manifest, so `make split` and its frozen test never see them.
  `read_split` refuses a val or test list with a synthetic id, and
  `tests/test_synthetic_guard.py` fails if the committed val or test list (or
  a local synthetic manifest) puts one there.

## Why

- **Labels the real data lacks.** The licensed data has detection boxes only
  (`reports/conversion_summary.md`). Band boxes and color crops wait on the
  licenses of the 4-band and 5-band folders. Synthetic images give every
  color, in every band position, with exact labels.
- **One color code.** The bands come from `values_to_bands`, and a test
  decodes each image's band labels with `decode` and gets the value back. So
  the renderer, the labels and the decoder cannot disagree.
- **Labels like the real ones.** Real resistor boxes cover the body without
  the leads (`make crop-samples TASK=detection`), so synthetic boxes do too.
  The band crop is cut from the final JPEG, as the cascade will cut it from
  the detector's box.
- **The decoder's orientation rule holds.** The tolerance gap is at least 1.8
  times the digit gaps, above the decoder's 1.5 (docs/decisions/0007).
- **The color rule.** Band paint varies by at most 0.01 in hue (the brief's
  limit); saturation and brightness vary more. The color cast is not
  per-crop jitter: it is the light of the whole scene, on body and
  background as well, as in a photo under a warm lamp. The real-world test
  set has warm and cool light too (docs/decisions/0011). By default at most
  half the cast is left after white balance; `cast: [0, 0]` turns it off.
- **No leak through backgrounds.** Photo crops come from train images only,
  so no val or test pixel reaches training.
- **Boring tools.** numpy and Pillow are already dependencies, run on a CPU,
  and give the same bytes for the same inputs.

## Alternatives rejected

- **3-D rendering (Blender, BlenderProc).** More realistic light, but a large
  extra program, slower, hard to make byte for byte deterministic, and more
  for a student to maintain.
- **Generative models (GAN, diffusion).** They cannot promise the exact band
  colors, so the labels could be wrong.
- **Pasting real resistor crops.** It needs band labels the licensed data
  does not have yet, and cannot show new values.
- **Adding synthetic images to `data/manifest.csv` and `make split`.** They
  would be grouped and split like photos, and some would land in val or test.
- **Marking them only in a manifest column.** A split list holds bare ids;
  the `synthetic-` prefix makes each id show what it is wherever it ends up.
- **Several resistors per image.** It would help the detector, but one
  resistor keeps one exact value per manifest row. It can be added later if
  validation shows the need.

## Consequences

- Training scripts may add `data/synthetic/` as extra train data; it has the
  canonical layout. Whether it helps, and how much to mix in, is measured on
  the real val split, never on test.
- Synthetic images still look synthetic: procedural surfaces and ideal shapes.
  Real data stays the reference.
- Crops of the photo backgrounds come from CC BY 4.0 images, so their credit
  applies to anything published from them; `background_image` in the
  manifest says which photo each image used.
- The four train negatives that show a resistor are also wrong as detector
  negatives in the real training data. Fixing that is a label change for a
  later step.
- `make synthetic` rebuilds the folder (it refuses a folder it did not make),
  and `reports/synthetic_samples.png` is committed.
