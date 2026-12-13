# 0009: Convert every source to one canonical dataset

- Date: 2026-12-13
- Status: accepted

## What

- `scripts/convert_data.py` (`make convert SRC=<folder>`, `DRY_RUN=1` to
  preview) turns the raw sources into the unified scheme that was approved
  after the audit (0008):
  - detector: class 0 `resistor`;
  - band localizer: class 0 `band`;
  - colors: the 12 colors of `ohmsight.decode.Color`.
  It reads the source folder and never writes to it.
- **`configs/label_map.yaml`** maps each source class name to a target:
  `resistor`, `band`, a color, or `ignore`. `ignore` drops the object but
  keeps the image, so other components remain as hard negatives. The same
  file holds each source's title, author, license, URL and required credit,
  what an image with zero objects means (`empty_images`), and paths to
  exclude. `DATA_LICENSES.md` is generated from it.
- **Licenses.** A source whose license is UNKNOWN, or that is missing from
  the label map, is left out of every output.
- **Label formats** are the ones the audit detects; the converter calls
  `audit_source` so both agree. COCO boxes are used as they are; an object
  with only a polygon gets the box around it. VOC corners are read as pixel
  edges, as CVAT, LabelImg and Roboflow write them. YOLO boxes and polygons
  are read with the class names of the nearest `data.yaml` or `classes.txt`.
  Boxes are clipped to the image.
- **Outputs** under `data/canonical/`, one folder per task:
  - `detection/` and `band/`: `images/`, `labels/` (YOLO) and `classes.txt`;
  - `colors/<color>/`: PNG crops;
  - `full_value/images/`.
  Images are copied byte for byte and named `<source>-<first 12 hex digits
  of the sha256>`, with the extension of their real format.
- **Band colors of value photos** come from the folder value through the
  color code (`values_to_bands`), not from the lookup tables.
- **`data/manifest.csv`** has the requested columns, plus `tolerance` and
  `band_colors`. `group_id` keeps together:
  - copies of one Roboflow photo (`extra.name`, or the name before
    `_jpg.rf.<hash>`);
  - the photos of one value folder;
  - photos with the same value in their file name, in one folder.
  Images with identical bytes are converted once.
- **Skips:** an image is left out, with its reason in
  `reports/conversion_summary.md`, if:
  - it is unreadable;
  - a label cannot be used, or a box has no area inside the image;
  - a class is not mapped;
  - it has boxes and an EXIF rotation.
- **Reruns.** The same inputs give the same bytes, and unchanged files are
  not rewritten. Files a run no longer makes are deleted, but only from a
  folder that holds the `.ohmsight-canonical` marker, so `--out` can never
  clean a folder this script did not make.
- `scripts/crop_samples.py` (`make crop-samples TASK=...`) draws random crops
  with their labels into `reports/crop_samples.png`. It reads the YOLO files
  back from disk, so it also checks the box math by eye.

## Why

- The brief forbids changing the originals and requires a test split that
  is frozen and split by group. One canonical copy with a group id per image
  makes that possible in the next step.
- Unknown licenses are a legal risk for anything published or trained on
  them. Leaving the source out is safe and easy to undo: fill in the license
  and rerun.
- The color code is exact. In `reports/data_audit.md`, every row of both
  lookup tables decodes to its value except row "1" of `4-band.json`, which
  starts with black. Deriving the colors from the value fixes that row
  without editing any copy.
- Lossless PNG crops keep band colors exact ("color is the signal").

## Alternatives rejected

- **Colors from the lookup tables**: needs a corrected copy of each table,
  and a second place where a wrong row can hide.
- **Links to the original images instead of copies**: writing through a hard
  link would change the original, and symbolic links need extra rights on
  Windows.
- **One shared image folder for all tasks**: YOLO finds a label by replacing
  `images/` with `labels/` in the image path, so each task needs its own
  pair of folders.
- **Splitting now**: the split is the next step, and Roboflow's own split
  already puts one photo in both train and test (see
  `reports/data_audit.md`).
- **Segmentation labels**: no source has band outlines, and the detector
  needs boxes only. Polygons stay in the originals if they are needed later.
- **Guessing unmapped classes** (for example by spelling): a wrong guess
  becomes a silent label error. The image is listed instead.
- **JPEG crops**: lossy compression shifts colors.

## Consequences

- With the current licenses, only the Roboflow export is converted, and only
  for detection. 4-band and 5-band return when their licenses are known:
  set `license` in `configs/label_map.yaml` and rerun.
- There are no band boxes yet, so `band/` and `colors/` stay empty until
  bands are annotated. The converter already supports YOLO, COCO and VOC band
  labels with color class names.
- The Roboflow export's author is UNKNOWN. CC BY 4.0 needs it, so it must be
  filled in before anything made from that source is published.
- The split step reads `group_id` from `data/manifest.csv`.
