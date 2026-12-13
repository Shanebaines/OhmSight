# 0010: Remove duplicates and split by group, with a frozen test set

- Date: 2026-12-13
- Status: accepted

## What

- `scripts/dedupe_and_split.py` (`make split`, with `SEED=<n>` or
  `REFREEZE=1`; `make verify-split` only checks) reads `data/manifest.csv`
  and `data/canonical/`. It writes:
  - `data/splits/{train,val,test}.txt` and `data/splits/test.sha256`;
  - six columns in the manifest: `phash`, `duplicate_of`, `duplicate_kind`,
    `duplicate_distance`, `group_id`, `split`;
  - `reports/split_report.md` and `reports/dedupe_examples.png`.
- **Duplicates.**
  - *Exact*: the same sha256.
  - *Near*: the perceptual hashes (pHash) differ in at most **8 of 64
    bits** (`THRESHOLD`, `--threshold`). pHash works like this: the image is
    turned upright as its EXIF says, made grey and 32 x 32 pixels, and put
    through a 2-D DCT. The 8 x 8 lowest frequencies give one bit each: 1 if
    the frequency is above their median. This is the algorithm of
    `imagehash.phash`, written with numpy.
  - *Removal*: images are visited in keep order:
    1. frozen test images;
    2. then the most labelled objects;
    3. then the most pixels;
    4. then the smallest id.

    An image is removed if an image already kept is its duplicate. So every
    removed image is within 8 bits of the image kept in its place, and kept
    images are more than 8 bits apart. Removed images get the split
    `removed`, and the manifest records which image they duplicate, how and
    by how many bits.
  - *Clusters*: duplicate pairs joined transitively. A cluster always stays
    in one group.
- **Groups** (`group_id`). Images are in one group if they share any of:
  - a duplicate cluster;
  - a photo group (`photo_group`, from the converter): copies of one
    Roboflow photo, or one value folder;
  - a resistor value (value, tolerance, band count) within one source;
  - a session within one source. A session is the file name up to a date
    followed by a counter (`LINE_ALBUM_-_240526_14` gives
    `LINE_ALBUM_-_240526`), else the folders inside the source other than
    split and layout folders. Names without a date, such as `S__55369802` or
    `227493_0`, have no session.

  A group is named after its value, else its session, else its photo group.
- **Splits**: about 70/15/15 of the kept images, moved group by group. Test
  groups are chosen first, then val groups from the rest; the remainder is
  train.

  Each stage tries 200 random group orders. Each order is seeded with the
  seed, the stage and the try number. Every group that still fits under the
  target size is added, as in `GroupShuffleSplit`. The order with the
  lowest score is kept. The score adds:
  - the relative size error;
  - the total variation distance between the split's source mix and that
    of all kept images;
  - the same distance for the band color mix.

  The same inputs and seed give the same bytes.
- **Frozen test.**
  - The first run writes `test.txt` and its sha256 to `test.sha256`
    (`sha256sum` format).
  - Later runs keep that list. A new image that falls into a test group is
    `excluded`: no split uses it. Other new images go to train or val.
  - A run stops and writes nothing in two cases:
    - the list no longer matches its checksum (`FROZEN TEST SPLIT CHANGED`);
    - a test image has left the manifest (`FROZEN TEST SPLIT BROKEN`).
  - `REFREEZE=1` chooses and freezes a new test split, with a warning.
  - `ohmsight.splits.read_split` checks the frozen list before it returns
    any list, so every later script that reads splits through it stops the
    same way.
- **Leakage check.** It runs after the split, on the manifest's columns and
  the hashes, independently of how the split was made. It checks that no
  group, photo group, session, value or file is in two splits, and that no
  two images in different splits are within the threshold. If any check
  fails, nothing is written. The results open `reports/split_report.md`.
- **In git.** `data/splits/` is an exception to the ignored `data/` folder.
  `.gitattributes` marks it `-text`, so git never changes its line endings:
  this repo uses `core.autocrlf`, which would otherwise break the checksum on
  a Windows checkout.
- **Renamed column.** The converter's column `group_id` is now
  `photo_group`; `group_id` is the split group defined here. This replaces
  the last line of 0009.

## Why

- **The brief's rules.** Split by group, never randomly by image, and never
  tune on the frozen test split. If near-identical photos sit in train and
  test, the test score measures memory, not skill.
- **Why 8 bits.** `reports/dedupe_examples.png` shows the pairs on both sides
  of the threshold:
  - at 8 bits or fewer, the pairs are repeats of one shot (bursts and
    hand-held repeats);
  - at 10 bits, some pairs are different photos (pairs 13 and 18).

  So 8 removes the repeats without removing different photos. Other pairs
  at 10 bits show the same scene from another angle (pair 12). That is a
  session, which grouping should handle; see Consequences.
- **Keep order, not one image per cluster.** A trial run that kept one image
  per transitive cluster removed images further than the threshold from the
  image kept in their place: chains link images the threshold calls
  different. Grouping still uses the transitive clusters. Grouping too much
  only costs split flexibility; grouping too little leaks.
- **Frozen test images first in keep order.** A better copy of a test image
  that is added later is then removed. Otherwise it would remove the test
  image and break the frozen list.
- **Best of many seeded orders.** One random order of a few large groups can
  miss the size or the source mix (the LINE album session alone has 83
  images; see the report's largest groups). Scoring many orders gets close,
  and the seeds make the result repeatable.
- **Commit the lists.** A checksum guards the test list only if the list
  itself is in git, where a changed list can be seen and restored.

## Alternatives rejected

- **The imagehash and scipy packages**: two more dependencies for about ten
  lines of numpy, which the project already uses.
- **scikit-learn's `GroupShuffleSplit`**: its `test_size` is a share of
  groups, not of images, so one large group pushes the sizes far off. It
  does not stratify either. `StratifiedGroupKFold` stratifies one class per
  image, but an image has several band colors. Both would add scikit-learn
  for one function.
- **Matching flipped and rotated copies too**: tried during this step. It
  paired different photos of parts on plain white paper.
- **Freezing the seed instead of the list**: once images are added, the same
  seed gives a different split. Only the list itself stays fixed.
- **Roboflow's own split**: it puts one photo in both train and test
  (`reports/data_audit.md`).
- **A random split by image**: forbidden by the brief.

## Consequences

- Run `make convert`, then `make split`. The converter rewrites the manifest
  without the split columns.
- Training, tuning and evaluation scripts must read lists only through
  `ohmsight.splits.read_split`.
- The test split is frozen with what is licensed today: the Roboflow export,
  for detection. If 4-band and 5-band are added later, their images go only
  to train and val, unless the test split is re-frozen before any model
  uses it. Decide this before the first training run.
- Numbered names have no session, but consecutive numbers may be one
  session. Pair 12 in `reports/dedupe_examples.png` is the same capacitor
  scene in train and test, 10 bits apart. A session rule for numbered runs
  would group such photos. If one is added, re-freeze, because otherwise the
  train images that join a test group would be excluded.
- There are no band color labels yet, so the color part of the score does
  nothing today. It works once bands are annotated. For a frozen test split,
  the color mix can then only be reported, not changed.
