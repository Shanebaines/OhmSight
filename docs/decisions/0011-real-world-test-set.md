# 0011: A real-world test set of my own photos, never trained on

- Date: 2026-12-13
- Status: accepted

## What

- **The set.** The final test is at least 100 photos of at least 20 of the
  student's own resistors, each a different value: at least 8 with 4 bands
  and at least 8 with 5. They are taken under 3 lightings (`day`, `warm`,
  `cool`), with 2 cameras (`phone`, `webcam`), on at least 3 backgrounds, at
  several distances and slight angles. `docs/capture_guide.md` gives the
  steps and a plan in which every resistor is shot under every lighting with
  both cameras.
- **Names and labels.** Photos are named
  `rw_<value>_<tolerance>_<light>_<cam>_<nn>.jpg`, with the value as an
  RKM code (`4K7`) and `p` for a decimal point in the tolerance (`0p5`).
  `data/real_world/labels.csv` has one row per photo, with the columns
  `filename`, `value_ohms`, `tolerance_percent`, `band_count`, `lighting`,
  `camera` and `background`.
- **True values.** The student reads the bands by eye and checks them with
  a multimeter. The label is the value the bands stand for, written before
  the app sees the photo and never changed to match the app.
- **Validation.** `scripts/validate_real_world.py` (`make
  validate-real-world`) checks the folder.
  - *Errors*:
    - a name that breaks the convention, or disagrees with its row;
    - a photo without a row, a row without a photo, or a repeated row;
    - an invalid value, or a value that no band colors can show;
    - a photo that cannot be decoded;
    - two identical files.
  - *Warnings*, to check by eye:
    - two photos within 8 bits of pHash, the threshold of 0010;
    - a value outside the E series its tolerance implies.
  - It prints the counts per lighting and camera, background and band
    count, and which targets of the guide are met. Unmet targets are not
    errors, so the set can be checked while it is taken.
- **Never trained on.** A train or val image counts as a real-world photo if
  any of these holds:
  - it has the sha256 of a photo in `data/real_world/`;
  - its original file name starts with `rw_`;
  - its pHash is within 8 bits of such a photo's.

  The check runs in two places:
  - in `make split`, as a seventh leakage check, so a split with such an
    image is never written;
  - in `make validate-real-world`, which catches a photo added after the
    split.
- **In git.** Only `data/real_world/README.md` and `labels.csv.template` are
  committed. The photos and `labels.csv` stay on the student's computer.

## Why

- **The frozen test split is not enough.** It comes from the same sources
  as training: the Roboflow export and the student's photo albums. A model
  can do well there and still fail with a new camera, lamp or background.
  OhmSight is meant to work on a phone or webcam on a desk, and only photos
  taken that way measure it.
- **Every resistor under every condition.** Then accuracy per lighting or
  per camera compares the same resistors. A difference comes from the
  condition, not from which resistors happened to be photographed in it.
- **Different values.** Each value is a different color code. The same
  value twice tests the same code twice.
- **Labels from the bands and a multimeter, before the app.** If labels
  came from the app, its mistakes would count as right answers. The meter
  catches misread bands. The label is the nominal value, because that is
  what the app decodes.
- **Near duplicates: an error across sets, a warning inside the set.**
  - Between a real-world photo and a train or val image, a near duplicate
    may be the same scene in training, which the rule forbids, so it fails.
    If it is a false alarm, retaking one test photo on another background is
    cheaper than weakening the check.
  - Inside the set, different resistors on one plain background can hash
    alike (0010 saw this on white paper), and a real duplicate there only
    adds weight to one photo. So it is a warning.
- **Two places for the check.** `make split` is the only script that writes
  train and val, so a leaking split is never written. But photos taken after
  the split would not be checked until the next split; the validator checks
  them against the current lists.
- **RKM codes in names.** They are the IEC 60062 notation printed on parts
  lists, with no decimal point in the file name. The validator compares the
  name with `value_ohms`, so a typo in either one is caught.
- **Fixed words for lighting and camera, free words for backgrounds.**
  Lighting and camera are the conditions the evaluation compares, so a typo
  must not create a new one. Backgrounds depend on what is at hand. Their
  counts are printed, so a typo still shows.

## Alternatives rejected

- **Holding out a source of the existing data as the real-world test**: it
  is taken the same way as the training data, so it does not test the
  student's setup.
- **Photos without a plan**: the conditions would be unbalanced, and
  results per lighting or camera could not be compared.
- **Labels from the app, corrected by hand**: people tend to accept the
  answer they are shown.
- **The meter reading as the label**: a 4.7 kΩ ±5% resistor that measures
  4.63 kΩ is still 4.7 kΩ, and that is what the app should answer.
- **Matching real-world photos by name only**: it misses copies that were
  renamed, and resized copies have another sha256.
- **The check inside `ohmsight.splits.read_split`**: it sees only image
  ids, not files or hashes.
- **Committing the photos**: images stay out of git (0001), and photos
  taken at home can show private things.

## Consequences

- Only the student can take the photos and find the true values. Until
  then, the set is empty, and `make validate-real-world` reports the
  missing `labels.csv`.
- The set is the final test. Results on it are reported per model version
  and never used to choose a model, threshold or setting. The evaluation
  step will report accuracy per lighting and per camera from `labels.csv`.
- `labels.csv` is not in git either, so it and the photos need a backup
  elsewhere. Committing `labels.csv` later would need a new note.
- `make split` now also reads every photo in `data/real_world/`.
- 6-band rows are only checked against the E series. `labels.csv` has no
  temperature coefficient, which the band check needs.
