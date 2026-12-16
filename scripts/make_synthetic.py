"""Make synthetic training images of resistors, with their labels.

Reads ``configs/synth.yaml`` and, for photo backgrounds, the train images of
``data/canonical/detection/`` that are labelled with no resistor. Writes only
into ``data/synthetic/``:

- ``detection/images/<id>.jpg`` and ``detection/labels/<id>.txt``: the image
  and the resistor body's YOLO box, class 0 ``resistor``.
- ``band/images/<id>.png`` and ``band/labels/<id>.txt``: the body cut out and
  turned level, with a YOLO box per band, class 0 ``band``.
- ``colors/<color>/<id>_<n>.png``: band box ``n`` of the band image, counted
  from the left, from 0.
- ``manifest.csv``: one row per image with ``source`` = ``synthetic``,
  ``split`` = ``train``, the exact value, how the image was made, and
  ``crop_to_image``: the 9 numbers of the matrix that maps a point of the
  band image to the detection image.

It also draws the first images with their labels, read back from those
files, into ``reports/synthetic_samples.png``.

Synthetic images are for training only. Their ids start with ``synthetic-``,
and ``ohmsight.splits.read_split`` refuses val and test lists that hold one;
``tests/test_synthetic_guard.py`` fails if one is in val or test. Photo
backgrounds come from train images only, so no val or test pixel reaches
training through them.

Image ``i`` depends only on the seed, ``i``, the config and the photos, so the
same inputs give the same files. A run replaces the folder's earlier output,
and refuses to write into a folder this script did not make.

Run it with ``make synthetic`` (``COUNT=``, ``SEED=``). Why it works this way:
docs/decisions/0012-synthetic-images.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import shutil
import sys
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont

from convert_data import (
    BAND_CLASSES,
    COLORS,
    DETECTOR_CLASSES,
    REPO_ROOT,
    Box,
    decimal_text,
    yolo_line,
)
from convert_data import DEFAULT_OUT as DEFAULT_CANONICAL
from crop_samples import COPPER, GROUND, INK, NAVY, TILE_FILL, _corners
from ohmsight.decode import format_resistance, format_tolerance
from ohmsight.paths import DATA_DIR
from ohmsight.splits import FROZEN_FILE, FrozenSplitError, read_split
from ohmsight.synth import ConfigError, Sample, SynthConfig, render_sample

DEFAULT_CONFIG = REPO_ROOT / "configs" / "synth.yaml"
DEFAULT_OUT = DATA_DIR / "synthetic"
DEFAULT_SPLITS = REPO_ROOT / "data" / "splits"
DEFAULT_PREVIEW = REPO_ROOT / "reports" / "synthetic_samples.png"
SOURCE = "synthetic"
SPLIT = "train"  # synthetic images are never in val or test
# Marks a folder this script made, so a run never clears another folder.
MARKER = ".ohmsight-synthetic"
MARKER_TEXT = (
    "Made by scripts/make_synthetic.py. Do not edit: every run replaces the"
    " files in this folder. Synthetic images are for training only.\n"
)
OUTPUTS = ("detection", "band", "colors", "manifest.csv")
FACTS = (
    "series",
    "body_color",
    "lead_shape",
    "lead_metal",
    "background",
    "background_image",
    "rotation",
    "body_length",
    "color_temperature",
    "cast",
    "exposure",
    "blur_sigma",
    "noise_sigma",
    "jpeg_quality",
)
MANIFEST_COLUMNS = (
    "image_id",
    "source",
    "split",
    "value_ohms",
    "tolerance",
    "band_count",
    "band_colors",
    "crop_orientation",
    "crop_to_image",
    *FACTS,
    "width",
    "height",
    "sha256",
    "seed",
    "index",
)
PREVIEW_COUNT = 12
COLUMNS = 4
TILE = 240  # px, the square each image is fitted into
PADDING = 8  # px between an image and its tile's edge
STRIP = 72  # px of height for the band crop under each tile
CAPTION = 58  # px of text under the band crop
GAP = 16  # px between tiles
HEADER = 56  # px for the title


class SynthError(RuntimeError):
    """The images cannot be made; nothing was written."""


# --- Inputs -----------------------------------------------------------------------


def load_config(path: Path) -> SynthConfig:
    """Read and check the YAML settings.

    Raises:
        SynthError: If the file is missing, is not YAML or has a bad setting.
    """
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SynthError(f"{path} not found") from error
    except yaml.YAMLError as error:
        raise SynthError(f"{path} is not valid YAML: {error}") from error
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise SynthError(f"{path} must hold settings (name: value), got {data!r}")
    try:
        return SynthConfig.from_mapping(data)
    except ConfigError as error:
        raise SynthError(f"{path}: {error}") from error


def photo_backgrounds(
    splits: Path, canonical: Path, exclude: Collection[str]
) -> list[Path]:
    """Find the photos that ``photo`` backgrounds may crop.

    They are the train images labelled with no resistor (detector
    negatives). Only train images: a val or test image would put its pixels
    into training.

    Args:
        splits: The splits folder, normally ``data/splits``.
        canonical: The canonical folder, normally ``data/canonical``.
        exclude: Image ids to leave out, such as negatives that show a
            resistor after all.

    Returns:
        The image files, sorted by id; none if the splits are not made yet.

    Raises:
        SynthError: If the frozen test list changed.
    """
    if not (splits / FROZEN_FILE).is_file():
        return []
    try:
        train = read_split(splits, "train")
    except FrozenSplitError as error:
        raise SynthError(str(error)) from error
    labels = canonical / "detection" / "labels"
    images = canonical / "detection" / "images"
    found: list[Path] = []
    for image_id in sorted(set(train) - set(exclude)):
        label = labels / f"{image_id}.txt"
        if label.is_file() and not label.read_text(encoding="utf-8").strip():
            found += sorted(images.glob(f"{image_id}.*"))[:1]
    return found


# --- Outputs ----------------------------------------------------------------------


def prepare(out: Path) -> None:
    """Make ``out`` ready: create it, or clear what an earlier run wrote.

    Raises:
        SynthError: If ``out`` exists, is not empty and was not made by this
            script.
    """
    if out.exists() and any(out.iterdir()) and not (out / MARKER).is_file():
        raise SynthError(
            f"refusing to write into {out}: it is not empty and has no {MARKER}"
            " file, so this script did not make it. Choose an empty folder."
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text(MARKER_TEXT, encoding="utf-8")
    for name in OUTPUTS:
        path = out / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.is_file():
            path.unlink()
    for task, classes in (("detection", DETECTOR_CLASSES), ("band", BAND_CLASSES)):
        (out / task / "images").mkdir(parents=True)
        (out / task / "labels").mkdir(parents=True)
        (out / task / "classes.txt").write_text(
            "".join(f"{name}\n" for name in classes), encoding="utf-8"
        )
    for color in COLORS:
        (out / "colors" / color).mkdir(parents=True)


def _png(image: Image.Image) -> bytes:
    """Encode an image as PNG, without metadata, so colors stay exact."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def write_sample(out: Path, sample: Sample, seed: int, index: int) -> list[str]:
    """Write one image's files and return its manifest row."""
    image_id = sample.image_id
    width, height = sample.size
    (out / "detection" / "images" / f"{image_id}.jpg").write_bytes(sample.jpeg)
    (out / "detection" / "labels" / f"{image_id}.txt").write_text(
        yolo_line(0, Box(*sample.resistor_box), width, height) + "\n",
        encoding="utf-8",
    )
    crop = sample.band_crop
    (out / "band" / "images" / f"{image_id}.png").write_bytes(_png(crop))
    boxes = [Box(*box) for box in sample.band_boxes]
    (out / "band" / "labels" / f"{image_id}.txt").write_text(
        "".join(yolo_line(0, box, crop.width, crop.height) + "\n" for box in boxes),
        encoding="utf-8",
    )
    for number, (box, color) in enumerate(zip(boxes, sample.crop_colors, strict=True)):
        path = out / "colors" / color / f"{image_id}_{number}.png"
        path.write_bytes(_png(crop.crop(box.pixels())))
    value = sample.value
    return [
        image_id,
        SOURCE,
        SPLIT,
        decimal_text(value.ohms),
        decimal_text(value.tolerance),
        str(len(value.bands)),
        " ".join(value.bands),
        sample.crop_orientation.value,
        " ".join(f"{c:.10g}" for c in sample.crop_to_image),
        *(sample.facts[fact] for fact in FACTS),
        str(width),
        str(height),
        hashlib.sha256(sample.jpeg).hexdigest(),
        str(seed),
        str(index),
    ]


def manifest_text(rows: Sequence[Sequence[str]]) -> str:
    """Return ``manifest.csv``: the header, then one row per image."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(MANIFEST_COLUMNS)
    writer.writerows(rows)
    return buffer.getvalue()


def read_boxes(label: Path, width: int, height: int) -> list[Box]:
    """Read the boxes of a YOLO label file for an image of the given size."""
    boxes = []
    for line in label.read_text(encoding="utf-8").splitlines():
        _, x, y, w, h = line.split()
        boxes.append(
            Box.from_yolo(float(x), float(y), float(w), float(h), width, height)
        )
    return boxes


def _boxed(path: Path, label: Path, width: int, height: int, color: str) -> Image.Image:
    """Scale an image to fit ``width`` x ``height``, then outline its boxes.

    Boxes are drawn after scaling, so their lines stay 2 pixels wide. Small
    images are enlarged without smoothing, so each pixel keeps its color.
    """
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    boxes = read_boxes(label, rgb.width, rgb.height)
    scale = min(width / rgb.width, height / rgb.height)
    size = (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale)))
    resample = Image.Resampling.NEAREST if scale > 1 else Image.Resampling.LANCZOS
    shown = rgb.resize(size, resample)
    draw = ImageDraw.Draw(shown)
    for box in boxes:
        corners = [box.left, box.top, box.right, box.bottom]
        draw.rectangle([round(c * scale) for c in corners], outline=color, width=2)
    return shown


def draw_preview(out: Path, rows: Sequence[dict[str, str]], title: str) -> Image.Image:
    """Draw images with their labels, read back from the written files.

    Each tile shows the image with its resistor box, the band crop with its
    band boxes under it, then the true value, the bands and the image id.

    Args:
        out: The synthetic folder.
        rows: Manifest rows of the images to draw.
        title: The text at the top of the sheet.

    Returns:
        The sheet as an RGB image.
    """
    lines = max(1, -(-len(rows) // COLUMNS))
    width = GAP + COLUMNS * (TILE + GAP)
    height = HEADER + lines * (TILE + STRIP + CAPTION + GAP)
    sheet = Image.new("RGB", (width, height), GROUND)
    draw = ImageDraw.Draw(sheet)
    title_font = ImageFont.load_default(size=20)
    value_font = ImageFont.load_default(size=17)
    small_font = ImageFont.load_default(size=12)
    draw.text((GAP, GAP), title, fill=INK, font=title_font)
    for number, row in enumerate(rows):
        left = GAP + (number % COLUMNS) * (TILE + GAP)
        top = HEADER + (number // COLUMNS) * (TILE + STRIP + CAPTION + GAP)
        image_id = row["image_id"]
        scene = _boxed(
            out / "detection" / "images" / f"{image_id}.jpg",
            out / "detection" / "labels" / f"{image_id}.txt",
            TILE - 2 * PADDING,
            TILE - 2 * PADDING,
            COPPER,
        )
        strip = _boxed(
            out / "band" / "images" / f"{image_id}.png",
            out / "band" / "labels" / f"{image_id}.txt",
            TILE,
            STRIP - 8,
            NAVY,
        )
        draw.rectangle([left, top, left + TILE - 1, top + TILE - 1], fill=TILE_FILL)
        draw.rectangle([left, top, left + TILE - 1, top + TILE - 1], outline=NAVY)
        sheet.paste(
            scene, (left + (TILE - scene.width) // 2, top + (TILE - scene.height) // 2)
        )
        _corners(draw, left, top, TILE)
        sheet.paste(strip, (left, top + TILE + 6))
        value = (
            f"{format_resistance(Decimal(row['value_ohms']))}"
            f" {format_tolerance(Decimal(row['tolerance']))}"
        )
        text_top = top + TILE + STRIP
        # The default font has no ohm sign.
        draw.text(
            (left, text_top), value.replace("Ω", "ohm"), fill=INK, font=value_font
        )
        draw.text((left, text_top + 22), row["band_colors"], fill=INK, font=small_font)
        draw.text((left, text_top + 38), image_id, fill=INK, font=small_font)
    return sheet


def _write(path: Path, data: bytes) -> None:
    """Write a file through a temporary file, so it is never half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _counts(rows: Sequence[Sequence[str]], column: str) -> str:
    """Count the rows per value of a manifest column, as text."""
    index = MANIFEST_COLUMNS.index(column)
    counts = Counter(row[index] for row in rows)
    return ", ".join(f"{key} {counts[key]}" for key in sorted(counts))


def main(argv: Sequence[str] | None = None) -> int:
    """Make the synthetic images from the command line.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 on success; 1 if the config is bad, the frozen test list changed or
        the output folder is not this script's. Usage errors exit with 2.
    """
    parser = argparse.ArgumentParser(
        description="Make synthetic training images of resistors, with labels."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--count", type=int, help="number of images (default: config)")
    parser.add_argument("--seed", type=int, help="seed of the set (default: config)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--preview", type=Path, default=DEFAULT_PREVIEW)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--canonical", type=Path, default=DEFAULT_CANONICAL)
    args = parser.parse_args(argv)
    if args.count is not None and args.count < 1:
        parser.error("--count must be at least 1")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be 0 or more")
    try:
        config = load_config(args.config)
        config = replace(
            config,
            count=config.count if args.count is None else args.count,
            seed=config.seed if args.seed is None else args.seed,
        )
        photos = photo_backgrounds(args.splits, args.canonical, config.photo_exclude)
        if not photos and not any(w > 0 for k, w in config.backgrounds if k != "photo"):
            raise SynthError(
                "only photo backgrounds have weight, but no train image labelled"
                " with no resistor was found: run `make convert` and `make split`,"
                " or give other backgrounds weight"
            )
        prepare(args.out)
    except SynthError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    rows = []
    for index in range(config.count):
        sample = render_sample(config, index, photos)
        rows.append(write_sample(args.out, sample, config.seed, index))
    _write(args.out / "manifest.csv", manifest_text(rows).encode())

    shown = [dict(zip(MANIFEST_COLUMNS, row, strict=True)) for row in rows]
    shown = shown[:PREVIEW_COUNT]
    title = (
        f"The first {len(shown)} of {len(rows)} synthetic images (seed {config.seed}):"
        " resistor box, band boxes, true value"
    )
    buffer = io.BytesIO()
    draw_preview(args.out, shown, title).save(buffer, format="PNG")
    _write(args.preview, buffer.getvalue())

    print(f"Made {len(rows)} synthetic images in {args.out} (seed {config.seed}).")
    print(f"Band counts: {_counts(rows, 'band_count')}.")
    print(f"Series: {_counts(rows, 'series')}.")
    print(f"Backgrounds: {_counts(rows, 'background')}.")
    excluded = len(config.photo_exclude)
    print(
        f"Photo backgrounds: {_plural(len(photos), 'train image')} labelled with no"
        f" resistor ({_plural(excluded, 'id')} excluded in the config)."
    )
    print(f"Preview: {args.preview}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
