"""Make the color classifiers' data: one crop per band (DERIVED DATA).

Everything this script writes is derived from ``data/derived/bands/`` (made
by ``make band-crops``), ``data/synthetic/``, ``data/canonical/`` and your
labels in ``data/band_labels/``, and is rewritten by every run
(``make color-crops``). It writes only into ``data/derived/colors/``:

- ``DERIVED.md``: says the folder is derived data, and marks it as this
  script's.
- ``synthetic/<set>/<color>/<band id>.png``: every band of every synthetic
  level crop, cut by ``ohmsight.color.crops.cut_band`` from the band boxes of
  ``make band-crops``. Its color comes from the synthetic manifest
  (``band_colors``, turned by ``crop_orientation``). ``<set>`` is ``train``
  or ``holdout``, as for the level crops.
- ``real/<split>/<color>/<band id>.png``: every band of your labelled real
  crops that has a row in ``data/band_labels/colors.csv``
  (docs/band_labels.md), in the split of its photo.
- ``manifest.csv``: one row per band crop: where it is, its color, the
  level crop and photo it comes from, its position from the left, and the
  photo's gray-world gains (``ohmsight.color.whitebalance``), which training
  applies when ``white_balance`` is ``gray_world``.

A band id is ``<crop id>-b<position>``, position 0 being the band furthest
left on the level crop. Why it works this way:
docs/decisions/0017-color-classifier.md.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from convert_data import REPO_ROOT, Box
from make_band_crops import MARKER, BandCropError, prepare
from make_synthetic import read_boxes
from ohmsight.color.crops import cut_band
from ohmsight.color.whitebalance import Gains, gray_world_gains
from ohmsight.decode.colors import Color
from ohmsight.paths import DATA_DIR
from ohmsight.splits import FrozenSplitError, read_split
from ohmsight.train.bands import (
    DERIVED_DIR as BANDS_DIR,
)
from ohmsight.train.bands import (
    LABELLED_DIR,
    BandsError,
    labelled_crops,
    photo_of,
)
from ohmsight.train.yolo import image_index, label_path

DEFAULT_OUT = DATA_DIR / "derived" / "colors"
DEFAULT_SYNTHETIC = DATA_DIR / "synthetic"
DEFAULT_CANONICAL = DATA_DIR / "canonical"
DEFAULT_SPLITS = REPO_ROOT / "data" / "splits"
COLORS_FILE = "colors.csv"
"""In ``data/band_labels/``: ``crop_id,colors``, the colors left to right."""
MARKER_TEXT = """# Derived data: color classifier band crops

Everything in this folder is made by `scripts/make_color_crops.py` from
`data/derived/bands/`, `data/synthetic/`, `data/canonical/` and the labels in
`data/band_labels/`, and `make color-crops` rewrites it. Do not edit or label
files here (docs/band_labels.md says where labels go).

- `synthetic/`: one crop per band of the synthetic level crops, by color
  (`holdout/`: the val set until real crops have colors).
- `real/`: one crop per band of your labelled real crops that have colors.
- `manifest.csv`: every crop with its color and its photo's gray-world gains.
"""
OUTPUTS = ("synthetic", "real", "manifest.csv")
COLUMNS = (
    "band_id",
    "path",
    "source",
    "split",
    "color",
    "crop_id",
    "image_id",
    "position",
    "bands",
    "box",
    "gains",
)


class ColorCropError(RuntimeError):
    """The band crops cannot be made; the message says why."""


@dataclass(frozen=True)
class Counts:
    """Band crops written per split, and level crops left out."""

    written: dict[str, int]
    skipped: int


def _open(path: Path) -> Image.Image:
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _number(value: float) -> str:
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def left_to_right(boxes: Sequence[Box]) -> list[int]:
    """Return the order of band boxes from left to right on the level crop."""
    return sorted(
        range(len(boxes)),
        key=lambda i: ((boxes[i].left + boxes[i].right) / 2, i),
    )


def write_bands(
    out: Path,
    *,
    source: str,
    split: str,
    crop_id: str,
    image_id: str,
    level: Image.Image,
    boxes: Sequence[Box],
    colors: Sequence[Color],
    gains: Gains,
) -> list[list[str]]:
    """Cut and save every band of one level crop; return their manifest rows.

    ``boxes`` and ``colors`` belong together one to one, in any order; the
    positions are counted from the left.
    """
    rows = []
    for position, index in enumerate(left_to_right(boxes)):
        box, color = boxes[index], colors[index]
        band_id = f"{crop_id}-b{position}"
        relative = Path(source) / split / color / f"{band_id}.png"
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(
            _png(cut_band(level, (box.left, box.top, box.right, box.bottom)))
        )
        rows.append(
            [
                band_id,
                relative.as_posix(),
                source,
                split,
                str(color),
                crop_id,
                image_id,
                str(position),
                str(len(boxes)),
                " ".join(
                    _number(v) for v in (box.left, box.top, box.right, box.bottom)
                ),
                " ".join(f"{g:.6f}" for g in gains),
            ]
        )
    return rows


# --- Synthetic -----------------------------------------------------------------------


def synthetic_bands(
    bands: Path, synthetic: Path, out: Path
) -> tuple[Counts, list[list[str]]]:
    """Cut every band of the synthetic level crops, with its color.

    Raises:
        ColorCropError: If the level crops or the synthetic data are missing,
            or a crop's boxes and colors do not match.
    """
    manifest = bands / "synthetic" / "manifest.csv"
    if not manifest.is_file():
        raise ColorCropError(f"{manifest} not found: run `make band-crops` first")
    source_manifest = synthetic / "manifest.csv"
    if not source_manifest.is_file():
        raise ColorCropError(f"{source_manifest} not found: run `make synthetic`")
    made = {row["image_id"]: row for row in _rows(source_manifest)}
    written: dict[str, int] = {"train": 0, "holdout": 0}
    table: list[list[str]] = []
    for row in _rows(manifest):
        image_id, crop_id, name = row["image_id"], row["crop_id"], row["set"]
        if image_id not in made:
            raise ColorCropError(
                f"{image_id} is in {manifest} but not in {source_manifest}: run"
                " `make band-crops` again"
            )
        reading = [Color(c) for c in made[image_id]["band_colors"].split()]
        # Renderer band boxes are listed left to right on its own band crop;
        # make_band_crops keeps that order.
        colors = (
            reading
            if made[image_id]["crop_orientation"] == "forward"
            else reading[::-1]
        )
        image_path = bands / "synthetic" / name / "images" / f"{crop_id}.png"
        level = _open(image_path)
        boxes = read_boxes(label_path(image_path), *level.size)
        if len(boxes) != len(colors):
            raise ColorCropError(
                f"{crop_id} has {len(boxes)} band boxes but {len(colors)} colors:"
                " run `make synthetic` and `make band-crops` again"
            )
        photo = np.asarray(
            _open(synthetic / "detection" / "images" / f"{image_id}.jpg")
        )
        table += write_bands(
            out,
            source="synthetic",
            split=name,
            crop_id=crop_id,
            image_id=image_id,
            level=level,
            boxes=boxes,
            colors=colors,
            gains=gray_world_gains(photo),
        )
        written[name] += len(boxes)
    return Counts(written, 0), table


# --- Real ----------------------------------------------------------------------------


def read_colors(labelled: Path) -> dict[str, list[Color]]:
    """Read ``colors.csv``: each labelled crop's band colors, left to right.

    Returns:
        Crop id to colors; empty if there is no ``colors.csv``.

    Raises:
        ColorCropError: If a row is malformed, names an unknown color, or
            repeats a crop.
    """
    path = labelled / COLORS_FILE
    if not path.is_file():
        return {}
    found: dict[str, list[Color]] = {}
    rows = _rows(path)
    if rows and set(rows[0]) != {"crop_id", "colors"}:
        raise ColorCropError(f"{path} must have the columns crop_id,colors")
    for number, row in enumerate(rows, start=2):
        crop, names = (row["crop_id"] or "").strip(), (row["colors"] or "").split()
        where = f"{path}, line {number}"
        if not crop or not names:
            raise ColorCropError(f"{where}: give a crop id and its colors")
        if crop in found:
            raise ColorCropError(f"{where}: {crop} is listed twice")
        unknown = [name for name in names if name not in {c.value for c in Color}]
        if unknown:
            raise ColorCropError(
                f"{where}: {unknown[0]!r} is not a color; the colors are "
                + ", ".join(Color)
            )
        found[crop] = [Color(name) for name in names]
    return found


def real_bands(
    labelled: Path, canonical: Path, splits: Path, out: Path
) -> tuple[Counts, list[list[str]]]:
    """Cut every band of your labelled real crops that have colors.

    Raises:
        ColorCropError: If ``colors.csv`` names a crop that is not labelled,
            or a crop's colors do not match its band boxes.
        BandsError: If a labelled crop has a bad name or no label file.
    """
    colors = read_colors(labelled)
    crops = labelled_crops(labelled, splits).by_split
    known = {path.stem for paths in crops.values() for path in paths}
    stray = sorted(set(colors) - known)
    if stray:
        raise ColorCropError(
            f"{labelled / COLORS_FILE} names {stray[0]}, which is not a labelled"
            f" crop in {labelled / 'images'}"
        )
    photos = image_index(canonical / "detection" / "images") if colors else {}
    written, skipped, table = {}, 0, []
    for split, paths in crops.items():
        written[split] = 0
        for path in paths:
            if path.stem not in colors:
                skipped += 1
                continue
            level = _open(path)
            boxes = read_boxes(label_path(path), *level.size)
            order = left_to_right(boxes)
            named = colors[path.stem]
            if len(named) != len(boxes):
                raise ColorCropError(
                    f"{path.stem} has {len(boxes)} band boxes but {len(named)}"
                    f" colors in {COLORS_FILE}"
                )
            # colors.csv lists them left to right: put each with its box.
            by_box = [named[0]] * len(boxes)
            for position, index in enumerate(order):
                by_box[index] = named[position]
            photo_id = photo_of(path.stem)
            if photo_id not in photos:
                raise ColorCropError(
                    f"the photo of {path.stem}, {photo_id}, is not in"
                    f" {canonical / 'detection' / 'images'}"
                )
            table += write_bands(
                out,
                source="real",
                split=split,
                crop_id=path.stem,
                image_id=photo_id,
                level=level,
                boxes=boxes,
                colors=by_box,
                gains=gray_world_gains(np.asarray(_open(photos[photo_id]))),
            )
            written[split] += len(boxes)
    return Counts(written, skipped), table


def main(argv: Sequence[str] | None = None) -> int:
    """Make the band crops of the color classifiers from the command line.

    Returns:
        0 on success, 1 if the inputs are missing or bad, or the test split
        changed.
    """
    parser = argparse.ArgumentParser(
        description="Cut one crop per band for the color classifiers (derived data)."
    )
    parser.add_argument("--bands", type=Path, default=BANDS_DIR)
    parser.add_argument("--synthetic", type=Path, default=DEFAULT_SYNTHETIC)
    parser.add_argument("--labelled", type=Path, default=LABELLED_DIR)
    parser.add_argument("--canonical", type=Path, default=DEFAULT_CANONICAL)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        read_split(args.splits, "test")  # check the frozen test list first
        prepare(args.out, MARKER_TEXT, OUTPUTS)
        synthetic, synthetic_rows = synthetic_bands(
            args.bands, args.synthetic, args.out
        )
        real, real_rows = real_bands(
            args.labelled, args.canonical, args.splits, args.out
        )
    except (
        ColorCropError,
        BandCropError,
        BandsError,
        FrozenSplitError,
        FileNotFoundError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(synthetic_rows + real_rows)
    (args.out / "manifest.csv").write_text(buffer.getvalue(), encoding="utf-8")
    print(
        "Synthetic band crops: "
        + ", ".join(f"{count} {name}" for name, count in synthetic.written.items())
        + "."
    )
    print(
        "Real band crops: "
        + ", ".join(f"{count} {name}" for name, count in real.written.items())
        + f". Labelled crops without colors in {COLORS_FILE}: {real.skipped}."
    )
    print(f"Written to {args.out} (derived data; see {MARKER}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
