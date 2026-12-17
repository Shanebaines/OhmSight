# Labelling band boxes on real crops

The band localizer trains on synthetic crops, because the real photos have
resistor boxes but no band boxes. Real numbers for it (count, order and
localization on real resistors) need real crops with their bands boxed by
hand. This guide says how to make them. Why it works this way:
[decision 0016](decisions/0016-band-localizer.md). Real numbers for the
color classifiers also need each band's color: section 5.

Label the **val** crops first: they give the first real metrics, and with
them the localizer can validate on real crops (`val: real`). Label the
**test** crops later, for the final evaluation. **Train** crops are
optional: any you label are added to training.

## 1. Make the crops

```text
make synthetic
make band-crops
```

`make band-crops` cuts every labelled resistor of the train, val and test
photos out of `data/canonical/`, turned level, into
`data/derived/bands/real/images/<photo id>-r<n>.png`. Resistor `n` of a
photo is `-r0`, `-r1`, and so on. `data/derived/bands/real/manifest.csv`
lists each crop with its photo's split. It prints how many crops each split
has.

Do not label in `data/derived/`: `make band-crops` rewrites it. Copy the
crops you will label to `data/band_labels/images/`. In PowerShell, from the
repository folder, this copies the val crops:

```powershell
New-Item -ItemType Directory -Force data\band_labels\images, data\band_labels\labels
Import-Csv data\derived\bands\real\manifest.csv | Where-Object split -eq 'val' | ForEach-Object { Copy-Item "data\derived\bands\real\images\$($_.crop_id).png" data\band_labels\images\ }
```

For the test crops, change `'val'` to `'test'`.

Keep each file's name exactly as it is. The name says which photo the crop
comes from, and so which split it belongs to.

## 2. Draw the boxes

Use any labelling tool that saves **YOLO detection labels**, run on your own
computer, for example Label Studio or CVAT. Do not upload the crops to an
online service. Use one class, `band` (class number 0).

For each crop, draw one box per band:

- **Width:** from the band's left edge to its right edge, where its color
  starts and stops.
- **Height:** from the top of the body to the bottom, as far as the paint
  shows. Do not include the leads.
- **Every band**, the tolerance band (often gold or silver) included, and
  the single black band of a 0 Ω resistor.
- **Two bands that touch** get two boxes, split where the color changes.
- **Not** the end caps, the leads, glare or shadows.

The crops are small, so zoom in. Draw the boxes from what you see, never
from a model's predictions: a label copied from the model can only agree
with it.

Leave a crop out (delete its copy from `data/band_labels/images/`) only if
you cannot tell where every band is: the bands are hidden, blurred, or cut
off by the crop. Write each crop you leave out, and why, on its own line in
`data/band_labels/skipped.txt`. Those crops count against the system in the
final report, so it needs the list.

## 3. Save the labels

Each crop needs a label file with the same name in
`data/band_labels/labels/`, for example `labels/datasets-02ccae5c99f0-r0.txt`
for `images/datasets-02ccae5c99f0-r0.png`. Each line is one band:

```text
0 <x center> <y center> <width> <height>
```

The four numbers are shares of the crop's width and height, from 0 to 1.
YOLO export writes it this way.

Check the folder:

```text
uv run python -c "from ohmsight.train.bands import labelled_crops; print({split: len(crops) for split, crops in labelled_crops().by_split.items()})"
```

It prints how many labelled crops each split has. If a crop has no label
file, or a name that is not `<photo id>-r<n>`, it says which one. Until
every crop in `images/` has its label file, `make train-bands` and
`make eval-bands` stop with the same message. So copy a batch, label it
whole, then copy the next.

## 4. Use them

Once there are labelled val crops:

1. Set `val: real` in `configs/bands.yaml`, then `make train-bands`.
   Labelled train crops are added to training whatever `val` says.
2. Score the weights on the real val crops:

   ```text
   make eval-bands WEIGHTS=runs/bands/<time>/weights/best.pt
   ```

   This writes `reports/bands_metrics.json`. Its `score_threshold` is the
   threshold chosen on val.
3. Only once, for the final model, score them on test with that threshold:

   ```text
   make eval-bands WEIGHTS=runs/bands/<time>/weights/best.pt SPLIT=test THRESHOLD=<score_threshold from val>
   ```

   Nothing is ever tuned on the test result.

## 5. Add the band colors

The color classifiers need each band's color as well as its box. Once a
crop has its label file, add one row for it to
`data/band_labels/colors.csv`:

```text
crop_id,colors
datasets-02ccae5c99f0-r0,yellow violet red gold
```

- **`crop_id`** is the crop's file name without `.png`.
- **`colors`** are the band colors as you see them on the crop, from
  **left to right**, separated by spaces. Do not reorder them into reading
  order: the decoder finds the direction.
- Give one color per band box, so as many colors as lines in the label
  file.
- Use these names: black, brown, red, orange, yellow, green, blue, violet,
  grey, white, gold, silver.

Name each color from the crop, never from the value printed on a bag or
from a model's prediction. If you cannot tell one band's color, leave the
crop's row out and write the crop, and why, in
`data/band_labels/skipped.txt`.

Then cut one crop per band:

```text
make color-crops
```

It prints how many band crops each split has, and how many labelled crops
it skipped because they have no row in `colors.csv`. It stops with a
message if a row names a crop without a label file, an unknown color, or
the wrong number of colors.

Once there are real val bands:

1. Set `val: real` in `configs/color.yaml`, then `make train-color` (and
   `make train-color WB=gray_world` for the other white-balance setting).
2. Score both, and the baseline, on the real val bands:

   ```text
   make eval-color WEIGHTS="runs/color/<time 1>/weights/best.pt runs/color/<time 2>/weights/best.pt"
   ```

   This writes `reports/color_metrics.json` and
   `reports/color_confusion.png`.
3. Only once, for the final models, add `SPLIT=test`.

Why: [decision 0017](decisions/0017-color-classifier.md).

## Good to know

- Never move a crop to another split. Never rename a crop, and never copy a
  crop of one photo under another photo's name.
- Labels fit the crops they were drawn on. If `ohmsight/vision/crop.py`
  changes later, the new crops will not match the old labels. Decision 0016
  says what to do then.
- `data/` is git-ignored, labels included. Keep a backup of
  `data/band_labels/`: the labels are hours of your work.
