"""Make the band localizer's data: level crops of resistors (DERIVED DATA).

Everything this script writes is derived from ``data/canonical/`` and
``data/synthetic/``, and is rewritten by every run (``make band-crops``).
It writes only into ``data/derived/bands/``:

- ``DERIVED.md``: says the folder is derived data, from what, and how to
  make it again. It also marks the folder as this script's, so a run never
  clears a folder it did not make.
- ``synthetic/train/`` and ``synthetic/holdout/``, each with ``images/`` and
  ``labels/``: every synthetic image's resistor, cut out by
  ``ohmsight.vision.crop`` from the detection image and its resistor box,
  as at inference. Its band boxes are the renderer's, mapped from the
  renderer's band crop into this crop (``crop_to_image`` in
  ``data/synthetic/manifest.csv``). Every tenth image is held out.
- ``synthetic/manifest.csv``: one row per synthetic crop.
- ``real/images/<image id>-r<n>.png``: resistor ``n`` of every train, val
  and test photo of ``data/canonical/detection/``, cut the same way from its
  labelled box. There are no band labels: the real photos have none. These
  crops are for labelling band boxes (docs/band_labels.md).
- ``real/manifest.csv``: one row per real crop, with the photo, its split,
  the box, the axis found and the crop-to-photo matrix.

A synthetic image whose bands do not fit inside its crop (when the axis was
found badly) is skipped and counted. Why it works this way:
docs/decisions/0016-band-localizer.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from convert_data import REPO_ROOT, Box, yolo_line
from make_synthetic import read_boxes
from ohmsight.paths import DATA_DIR
from ohmsight.splits import SPLITS, FrozenSplitError, read_split
from ohmsight.train.bands import DERIVED_DIR, crop_id, is_holdout
from ohmsight.train.yolo import image_index, label_path
from ohmsight.vision.crop import LevelCrop, level_crop

DEFAULT_CANONICAL = DATA_DIR / "canonical"
DEFAULT_SYNTHETIC = DATA_DIR / "synthetic"
DEFAULT_SPLITS = REPO_ROOT / "data" / "splits"
MARKER = "DERIVED.md"
MARKER_TEXT = """# Derived data: band localizer crops

Everything in this folder is made by `scripts/make_band_crops.py` from
`data/canonical/` and `data/synthetic/`, and `make band-crops` rewrites it.
Do not edit or label files here: label copies in `data/band_labels/` instead
(docs/band_labels.md).

- `synthetic/`: level crops of synthetic resistors with their band boxes,
  for training (`holdout/`: every tenth image, the val set until real band
  crops are labelled).
- `real/`: level crops of the real resistors, without band labels.
"""
OUTPUTS = ("synthetic", "real")
MIN_INSIDE = 0.9
"""Share of a band box's area that must fall inside the crop; the rest is
clipped. Less means the axis was found badly, and the image is skipped."""
SYNTHETIC_COLUMNS = (
    "crop_id",
    "image_id",
    "set",
    "bands",
    "angle",
    "angle_source",
    "elongation",
    "width",
    "height",
    "body_left",
    "body_right",
)
REAL_COLUMNS = (
    "crop_id",
    "image_id",
    "split",
    "box",
    "angle",
    "angle_source",
    "elongation",
    "width",
    "height",
    "body_left",
    "body_right",
    "crop_to_image",
    "sha256",
)


class BandCropError(RuntimeError):
    """The crops cannot be made; the message says why."""


def prepare(
    out: Path, text: str = MARKER_TEXT, outputs: Sequence[str] = OUTPUTS
) -> None:
    """Make ``out`` ready: create it, or clear what an earlier run wrote.

    Args:
        out: The derived-data folder.
        text: What its ``DERIVED.md`` says.
        outputs: The folders and files a run writes there, cleared first.

    Raises:
        BandCropError: If ``out`` exists, is not empty and has no
            ``DERIVED.md``, so a derived-data script did not make it.
    """
    if out.exists() and any(out.iterdir()) and not (out / MARKER).is_file():
        raise BandCropError(
            f"refusing to write into {out}: it is not empty and has no {MARKER},"
            " so this script did not make it. Choose an empty folder."
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text(text, encoding="utf-8")
    for name in outputs:
        if (out / name).is_dir():
            shutil.rmtree(out / name)
        elif (out / name).is_file():
            (out / name).unlink()


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _number(value: float) -> str:
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _crop_facts(crop: LevelCrop) -> list[str]:
    return [
        _number(crop.axis.angle),
        crop.axis.source,
        _number(crop.axis.elongation),
        str(crop.image.width),
        str(crop.image.height),
        _number(crop.body[0]),
        _number(crop.body[1]),
    ]


def _open(path: Path) -> Image.Image:
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def _csv(columns: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return buffer.getvalue()


# --- Synthetic -----------------------------------------------------------------------


def map_band_boxes(
    boxes: Sequence[Box], renderer_matrix: np.ndarray, crop: LevelCrop
) -> list[Box] | None:
    """Map band boxes from the renderer's band crop into a level crop.

    Each box's corners go through the renderer's crop-to-image matrix (with
    its perspective) into the photo, then into the level crop; the new box
    holds them.

    Returns:
        The boxes in the level crop, or None if one falls partly outside it.
    """
    width, height = crop.image.size
    mapped = []
    for box in boxes:
        corners = np.array(
            [
                [box.left, box.top, 1.0],
                [box.right, box.top, 1.0],
                [box.right, box.bottom, 1.0],
                [box.left, box.bottom, 1.0],
            ]
        )
        scene = corners @ renderer_matrix.T
        points = crop.transform.to_crop(scene[:, :2] / scene[:, 2:3])
        low, high = points.min(axis=0), points.max(axis=0)
        whole = Box(float(low[0]), float(low[1]), float(high[0]), float(high[1]))
        inside = whole.clipped(width, height)
        area = (whole.right - whole.left) * (whole.bottom - whole.top)
        kept = (inside.right - inside.left) * (inside.bottom - inside.top)
        if area <= 0 or kept < MIN_INSIDE * area:
            return None
        mapped.append(inside)
    return mapped


@dataclass(frozen=True)
class SyntheticCounts:
    """How many synthetic images became crops."""

    train: int
    holdout: int
    skipped: int


def synthetic_crops(synthetic: Path, out: Path) -> SyntheticCounts:
    """Cut every synthetic resistor out as at inference, with its band boxes.

    Raises:
        BandCropError: If the synthetic data is missing or was made before
            the manifest recorded ``crop_to_image``.
    """
    manifest = synthetic / "manifest.csv"
    if not manifest.is_file():
        raise BandCropError(f"{manifest} not found: run `make synthetic` first")
    with manifest.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if rows and "crop_to_image" not in rows[0]:
        raise BandCropError(
            f"{manifest} has no crop_to_image column: it was made by an older"
            " make_synthetic.py. Run `make synthetic` again (the images stay"
            " the same)."
        )
    for name in ("train", "holdout"):
        (out / name / "images").mkdir(parents=True)
        (out / name / "labels").mkdir(parents=True)
    detection = synthetic / "detection"
    table, skipped, counts = [], 0, {"train": 0, "holdout": 0}
    for row in rows:
        image_id = row["image_id"]
        image = _open(detection / "images" / f"{image_id}.jpg")
        [resistor] = read_boxes(
            detection / "labels" / f"{image_id}.txt", image.width, image.height
        )
        crop = level_crop(
            image, (resistor.left, resistor.top, resistor.right, resistor.bottom)
        )
        with Image.open(synthetic / "band" / "images" / f"{image_id}.png") as band:
            band_size = band.size
        bands = read_boxes(
            synthetic / "band" / "labels" / f"{image_id}.txt", *band_size
        )
        matrix = np.array([float(c) for c in row["crop_to_image"].split()]).reshape(
            3, 3
        )
        mapped = map_band_boxes(bands, matrix, crop)
        if mapped is None:
            skipped += 1
            continue
        name = "holdout" if is_holdout(int(row["index"])) else "train"
        counts[name] += 1
        identity = crop_id(image_id, 0)
        (out / name / "images" / f"{identity}.png").write_bytes(_png(crop.image))
        (out / name / "labels" / f"{identity}.txt").write_text(
            "".join(
                yolo_line(0, box, crop.image.width, crop.image.height) + "\n"
                for box in mapped
            ),
            encoding="utf-8",
        )
        table.append([identity, image_id, name, str(len(mapped)), *_crop_facts(crop)])
    (out / "manifest.csv").write_text(_csv(SYNTHETIC_COLUMNS, table), encoding="utf-8")
    return SyntheticCounts(counts["train"], counts["holdout"], skipped)


# --- Real ----------------------------------------------------------------------------


def real_crops(canonical: Path, splits: Path, out: Path) -> dict[str, int]:
    """Cut every labelled resistor of the split photos out, level, for labelling.

    Returns:
        The number of crops per split.

    Raises:
        FrozenSplitError: If the frozen test list changed.
        BandCropError: If a listed photo is missing.
    """
    images = canonical / "detection" / "images"
    index = image_index(images)
    (out / "images").mkdir(parents=True)
    table, counts = [], {}
    for split in SPLITS:
        counts[split] = 0
        for image_id in read_split(splits, split):
            if image_id not in index:
                raise BandCropError(
                    f"{split} photo {image_id} is not in {images}: run `make"
                    " convert` and `make split` again"
                )
            label = label_path(index[image_id])
            if not label.is_file() or not label.read_text(encoding="utf-8").strip():
                continue
            image = _open(index[image_id])
            for number, box in enumerate(read_boxes(label, image.width, image.height)):
                crop = level_crop(image, (box.left, box.top, box.right, box.bottom))
                identity = crop_id(image_id, number)
                data = _png(crop.image)
                (out / "images" / f"{identity}.png").write_bytes(data)
                table.append(
                    [
                        identity,
                        image_id,
                        split,
                        " ".join(
                            _number(v)
                            for v in (box.left, box.top, box.right, box.bottom)
                        ),
                        *_crop_facts(crop),
                        " ".join(f"{c:.10g}" for c in crop.transform.matrix),
                        hashlib.sha256(data).hexdigest(),
                    ]
                )
                counts[split] += 1
    (out / "manifest.csv").write_text(_csv(REAL_COLUMNS, table), encoding="utf-8")
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    """Make the band crops from the command line.

    Returns:
        0 on success, 1 if the inputs are missing or the test split changed.
    """
    parser = argparse.ArgumentParser(
        description="Cut level resistor crops for the band localizer (derived data)."
    )
    parser.add_argument("--canonical", type=Path, default=DEFAULT_CANONICAL)
    parser.add_argument("--synthetic", type=Path, default=DEFAULT_SYNTHETIC)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--out", type=Path, default=DERIVED_DIR)
    args = parser.parse_args(argv)
    try:
        read_split(args.splits, "test")  # check the frozen test list first
        prepare(args.out)
        synthetic = synthetic_crops(args.synthetic, args.out / "synthetic")
        real = real_crops(args.canonical, args.splits, args.out / "real")
    except (BandCropError, FrozenSplitError, FileNotFoundError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(
        f"Synthetic crops: {synthetic.train} train, {synthetic.holdout} holdout,"
        f" {synthetic.skipped} skipped (bands outside the crop)."
    )
    print(
        "Real crops, unlabelled: "
        + ", ".join(f"{count} {split}" for split, count in real.items())
        + "."
    )
    print(f"Written to {args.out} (derived data; see {MARKER}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
