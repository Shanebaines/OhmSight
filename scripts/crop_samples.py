"""Draw random crops from the canonical dataset, each with its label.

Reads ``data/canonical/`` (made by ``scripts/convert_data.py``) and writes
``reports/crop_samples.png``: a grid of crops with their label and image id
under each, so a person can check by eye that labels and pixels agree.

- ``--task color`` (default): the band crops in ``colors/<color>/``.
- ``--task detection`` or ``--task band``: crops cut from the YOLO label
  files in ``detection/`` or ``band/``. They are read back from disk, so the
  picture also checks the box conversion.

The same data and seed pick the same crops. Run it with
``make crop-samples`` (``TASK=detection`` for resistor boxes).
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from convert_data import COLORS, DEFAULT_OUT, REPO_ROOT, Box

DEFAULT_FIGURE = REPO_ROOT / "reports" / "crop_samples.png"
TASKS = ("color", "detection", "band")
COUNT = 12
COLUMNS = 4
TILE = 220  # px, the square each crop is fitted into
PADDING = 10  # px between a crop and its tile's edge
CAPTION = 48  # px of text under each tile
GAP = 16  # px between tiles
HEADER = 56  # px for the title
CORNER = 18  # px, length of the copper viewfinder corners
# Design tokens (light theme): ground, main navy, ink, accent copper.
GROUND = "#EEF1F4"
NAVY = "#12355B"
INK = "#14202E"
COPPER = "#E0762B"
TILE_FILL = "#FFFFFF"


@dataclass(frozen=True)
class Sample:
    """One crop to draw: its label, where it comes from, and its pixels."""

    label: str
    origin: str  # image id, and the box's line number for YOLO crops
    path: Path
    box: tuple[int, int, int, int] | None = None  # None: the whole file

    def load(self) -> Image.Image:
        """Return the crop's pixels as RGB."""
        with Image.open(self.path) as image:
            rgb = image.convert("RGB")
        return rgb if self.box is None else rgb.crop(self.box)


def color_samples(data: Path) -> list[Sample]:
    """List every color crop, by color in color-code order, then by name."""
    return [
        Sample(color, path.stem, path)
        for color in COLORS
        for path in sorted((data / "colors" / color).glob("*.png"))
    ]


def box_samples(data: Path, task: str) -> list[Sample]:
    """List every box in a YOLO task folder as a crop of its image.

    Args:
        data: The canonical folder.
        task: ``detection`` or ``band``.

    Returns:
        One sample per label line, labelled with its class name.
    """
    folder = data / task
    names_file = folder / "classes.txt"
    names = (
        names_file.read_text(encoding="utf-8").split() if names_file.is_file() else []
    )
    images = {p.stem: p for p in sorted((folder / "images").glob("*")) if p.is_file()}
    samples = []
    for label in sorted((folder / "labels").glob("*.txt")):
        image = images.get(label.stem)
        if image is None:
            continue
        with Image.open(image) as opened:
            width, height = opened.size
        lines = label.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, 1):
            class_id, x, y, w, h = line.split()
            index = int(class_id)
            name = names[index] if index < len(names) else class_id
            box = Box.from_yolo(float(x), float(y), float(w), float(h), width, height)
            samples.append(Sample(name, f"{label.stem} #{number}", image, box.pixels()))
    return samples


def _fit(image: Image.Image, size: int) -> Image.Image:
    """Scale an image to fit a square, keeping its shape.

    Small crops are enlarged without smoothing, so each pixel keeps its color.
    """
    scale = min(size / image.width, size / image.height)
    new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    resample = Image.Resampling.NEAREST if scale > 1 else Image.Resampling.LANCZOS
    return image.resize(new_size, resample)


def _corners(draw: ImageDraw.ImageDraw, left: int, top: int, size: int) -> None:
    """Draw copper viewfinder corners around a tile."""
    right, bottom = left + size - 1, top + size - 1
    for x, y, dx, dy in (
        (left, top, 1, 1),
        (right, top, -1, 1),
        (left, bottom, 1, -1),
        (right, bottom, -1, -1),
    ):
        draw.line([(x, y), (x + dx * CORNER, y)], fill=COPPER, width=3)
        draw.line([(x, y), (x, y + dy * CORNER)], fill=COPPER, width=3)


def draw_sheet(samples: Sequence[Sample], title: str) -> Image.Image:
    """Draw crops in a grid, each with its label and origin under it.

    Args:
        samples: The crops, in the order to draw them.
        title: The text at the top of the sheet.

    Returns:
        The sheet as an RGB image.
    """
    rows = max(1, math.ceil(len(samples) / COLUMNS))
    width = GAP + COLUMNS * (TILE + GAP)
    height = HEADER + rows * (TILE + CAPTION + GAP)
    sheet = Image.new("RGB", (width, height), GROUND)
    draw = ImageDraw.Draw(sheet)
    title_font = ImageFont.load_default(size=20)
    label_font = ImageFont.load_default(size=17)
    small_font = ImageFont.load_default(size=12)
    draw.text((GAP, GAP), title, fill=INK, font=title_font)
    for index, sample in enumerate(samples):
        left = GAP + (index % COLUMNS) * (TILE + GAP)
        top = HEADER + (index // COLUMNS) * (TILE + CAPTION + GAP)
        draw.rectangle([left, top, left + TILE - 1, top + TILE - 1], fill=TILE_FILL)
        draw.rectangle([left, top, left + TILE - 1, top + TILE - 1], outline=NAVY)
        crop = _fit(sample.load(), TILE - 2 * PADDING)
        sheet.paste(
            crop, (left + (TILE - crop.width) // 2, top + (TILE - crop.height) // 2)
        )
        _corners(draw, left, top, TILE)
        draw.text((left, top + TILE + 4), sample.label, fill=INK, font=label_font)
        draw.text((left, top + TILE + 26), sample.origin, fill=INK, font=small_font)
    return sheet


def main(argv: Sequence[str] | None = None) -> int:
    """Draw the crop sheet from the command line.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 on success, 1 if the task has no crops.
    """
    parser = argparse.ArgumentParser(
        description="Draw random crops from the canonical dataset with their labels."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--task", choices=TASKS, default="color")
    parser.add_argument("--count", type=int, default=COUNT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_FIGURE)
    args = parser.parse_args(argv)
    if args.count < 1:
        parser.error("--count must be at least 1")
    task_folder = "colors" if args.task == "color" else args.task
    samples = (
        color_samples(args.data)
        if args.task == "color"
        else box_samples(args.data, args.task)
    )
    if not samples:
        print(f"No {args.task} crops in {args.data / task_folder}; nothing drawn.")
        return 1
    chosen = random.Random(args.seed).sample(samples, min(args.count, len(samples)))
    title = (
        f"{len(chosen)} random {args.task} crops of {len(samples)}"
        f" (seed {args.seed}), from {args.data.name}/{task_folder}/"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    draw_sheet(chosen, title).save(args.out, format="PNG")
    print(f"Drew {len(chosen)} of {len(samples)} {args.task} crops: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
