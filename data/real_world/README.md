# Real-world test set

Photos of your own resistors, for the final test of OhmSight. These photos
are **only ever tested on**. Never train, tune or pick settings on them.
How to take and label them: [docs/capture_guide.md](../../docs/capture_guide.md).
Why: [docs/decisions/0011-real-world-test-set.md](../../docs/decisions/0011-real-world-test-set.md).

## What goes here

- The photos, directly in this folder (no subfolders), named
  `rw_<value>_<tolerance>_<light>_<cam>_<nn>.jpg`, such as
  `rw_4K7_5_day_phone_01.jpg`.
- `labels.csv`: one row per photo. Start it by copying `labels.csv.template`.

## What git keeps

Only this README and `labels.csv.template`. The photos and `labels.csv`
are git-ignored: they stay on your computer, so **back up this folder**
somewhere else (a cloud drive or a USB stick).

## Check it

```
make validate-real-world
```

It checks the names, the labels, unreadable files and duplicates. It also
checks that no photo is in the train or val split. Then it prints the photo
counts per lighting and camera and which targets of the capture guide are
met. Run it after every capture session. Errors must be fixed; warnings
must be checked by eye.

## Rules

- Never copy these photos, or other shots from the same sessions, into the
  original dataset folder, Roboflow or `data/canonical/`. `make split` and
  `make validate-real-world` fail if a train or val image is a real-world
  photo, but only for copies they can recognize.
- Do not edit, crop or filter the photos.
- Fill `labels.csv` from your own band reading and a multimeter, never from
  the app's answer.
