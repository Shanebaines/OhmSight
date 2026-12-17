"""Check that the training augmentation keeps band colors recognizable.

Band crops of all 12 colors are painted with the synthetic resistor painter
(ohmsight/synth/resistor.py), so no data is needed. Each crop is augmented
several times with every augmentation of configs/augment.yaml applied at once
(each chance set to 1, strengths drawn from the config's ranges): the hardest
case the config can give. The mean CIELAB color of the middle of each crop is
measured before and after:

- **Chromatic colors** (brown, red, orange, yellow, green, blue, violet,
  gold): the hue angle may move at most ``HUE_TOLERANCE`` degrees.
- **Achromatic colors** (black, grey, white, silver): the chroma (distance
  from gray) may grow by at most ``CHROMA_TOLERANCE``.

Writes ``reports/augmentation_check.png`` (24 crops, the original beside the
augmented one) and ``reports/augmentation_check.md`` (the measurements), and
prints the measurements. Exit code 1 if a color fails. Why these tolerances:
docs/decisions/0013-color-safe-augmentation.md.

Usage:
    uv run python scripts/check_augmentation.py   # or: make check-augmentation
"""

import argparse
import dataclasses
import io
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from convert_data import REPO_ROOT
from crop_samples import COPPER, GROUND, INK, NAVY, TILE_FILL, _corners, _fit
from ohmsight.decode import Color
from ohmsight.synth.resistor import (
    BODY_PAINT,
    PAINT,
    band_layout,
    paint_body,
    random_body,
    random_light,
)
from ohmsight.train.augment import (
    AUGMENTATIONS,
    AugmentConfig,
    UInt8Image,
    augment,
    rgb_to_lab,
)
from ohmsight.train.common import ConfigError, load_config

DEFAULT_CONFIG = REPO_ROOT / "configs" / "augment.yaml"
DEFAULT_FIGURE = REPO_ROOT / "reports" / "augmentation_check.png"
DEFAULT_TABLE = REPO_ROOT / "reports" / "augmentation_check.md"

HUE_TOLERANCE: Final = 10.0
"""Largest change of a chromatic band's mean CIELAB hue angle, in degrees.

Half the hue gap between the red and orange paints (about 21 degrees, printed
by this script), the two band colors closest in hue that differ mainly in
hue. Brown, orange and gold share hues and differ in lightness and chroma."""

CHROMA_TOLERANCE: Final = 10.0
"""Largest chroma gain of an achromatic band's mean color, in CIELAB units.

The achromatic paints have chroma under 4; the least saturated chromatic
paint, brown, about 31. A gain of 10 still reads as gray."""

ACHROMATIC: Final = frozenset({Color.BLACK, Color.GREY, Color.WHITE, Color.SILVER})
COLORS: Final = tuple(Color)
INNER: Final = 0.5
"""Share of a crop's width and height, around its centre, that is measured:
the band's middle, away from its edges and the body's outline."""

BACKGROUND: Final = 0.5  # gray behind the body's outline, 0 to 1
SHOWN_PER_COLOR = 2  # crops per color in the figure: 24 in all
COLUMNS = 4
TILE = 120  # px, the square each crop is fitted into
PADDING = 8  # px between a crop and its tile's edge
PAIR_GAP = 6  # px between the original and the augmented tile
CAPTION = 44  # px of text under each pair
GAP = 18  # px between pairs
HEADER = 64  # px for the title


@dataclass(frozen=True)
class Shift:
    """How far one augmented crop's mean color moved.

    Attributes:
        color: The band's color.
        delta_e: CIELAB distance between the two mean colors (Delta E 1976).
        delta_l: Change of lightness L.
        delta_hue: Change of hue angle, in degrees, from -180 to 180.
        chroma_gain: Change of chroma (distance from gray).
    """

    color: Color
    delta_e: float
    delta_l: float
    delta_hue: float
    chroma_gain: float

    def passes(self) -> bool:
        """Return whether the color stays within its tolerance."""
        if self.color in ACHROMATIC:
            return self.chroma_gain <= CHROMA_TOLERANCE
        return abs(self.delta_hue) <= HUE_TOLERANCE


@dataclass(frozen=True)
class Summary:
    """The shifts of one color, summed up."""

    color: Color
    count: int
    mean_delta_e: float
    mean_delta_l: float
    mean_abs_hue: float
    max_abs_hue: float
    max_chroma_gain: float
    failures: int


# --- Crops and measurements ----------------------------------------------------------


def band_crop(color: Color, seed: int, number: int) -> UInt8Image:
    """Paint one band of ``color`` on a random body and cut out its box.

    The body is 200 to 260 pixels long (a close shot), lit from a random side,
    and lies level, as the band localizer's crops do. Crop ``number`` of a
    color depends only on the seed, the color and the number.
    """
    rng = np.random.default_rng([seed, COLORS.index(color), number])
    length = rng.uniform(200, 260)
    body = random_body(rng, length)
    bands = band_layout(rng, 4, length)
    body_color = list(BODY_PAINT)[int(rng.integers(len(BODY_PAINT)))]
    sprite = paint_body(rng, body, bands, (color,) * 4, body_color, random_light(rng))
    rgb = sprite.color + (1 - sprite.alpha[:, :, None]) * BACKGROUND
    start, end = bands[int(rng.integers(4))]
    reach = float(np.max(body.radius_at(np.linspace(start, end, 9))))
    left, top = sprite.origin
    middle = -top  # the body's axis, y = 0, in sprite pixels
    box = (
        round(start - left),
        round(middle - reach),
        round(end - left),
        round(middle + reach),
    )
    pixels = np.clip(rgb * 255, 0, 255).round().astype(np.uint8)
    return pixels[box[1] : box[3], box[0] : box[2]]


def mean_lab(image: UInt8Image) -> tuple[float, float, float]:
    """Return the mean CIELAB color of the middle of a crop."""
    height, width = image.shape[:2]
    dy = max(1, round(height * INNER / 2))
    dx = max(1, round(width * INNER / 2))
    middle = image[
        height // 2 - dy : height // 2 + dy, width // 2 - dx : width // 2 + dx
    ]
    lab = rgb_to_lab(middle.reshape(-1, 3) / 255).mean(axis=0)
    return float(lab[0]), float(lab[1]), float(lab[2])


def measure(color: Color, original: UInt8Image, augmented: UInt8Image) -> Shift:
    """Measure how far the augmented crop's mean color moved from the original."""
    l1, a1, b1 = mean_lab(original)
    l2, a2, b2 = mean_lab(augmented)
    turn = math.degrees(math.atan2(b2, a2) - math.atan2(b1, a1))
    return Shift(
        color=color,
        delta_e=math.dist((l1, a1, b1), (l2, a2, b2)),
        delta_l=l2 - l1,
        delta_hue=(turn + 180) % 360 - 180,
        chroma_gain=math.hypot(a2, b2) - math.hypot(a1, b1),
    )


def summarize(color: Color, shifts: Sequence[Shift]) -> Summary:
    """Sum up the shifts of one color."""
    hues = [abs(shift.delta_hue) for shift in shifts]
    return Summary(
        color=color,
        count=len(shifts),
        mean_delta_e=float(np.mean([shift.delta_e for shift in shifts])),
        mean_delta_l=float(np.mean([shift.delta_l for shift in shifts])),
        mean_abs_hue=float(np.mean(hues)),
        max_abs_hue=float(np.max(hues)),
        max_chroma_gain=float(np.max([shift.chroma_gain for shift in shifts])),
        failures=sum(not shift.passes() for shift in shifts),
    )


def paint_hue(color: Color) -> float:
    """Return the CIELAB hue angle of a band paint, in degrees."""
    _, a, b = rgb_to_lab(np.array(PAINT[color]) / 255)
    return math.degrees(math.atan2(b, a)) % 360


def every_augmentation(config: AugmentConfig) -> AugmentConfig:
    """Return ``config`` with every augmentation's chance set to 1."""
    always: dict[str, Any] = {f"{name}_p": 1.0 for name in AUGMENTATIONS}
    return dataclasses.replace(config, **always)


# --- Outputs -------------------------------------------------------------------------


def draw_sheet(
    pairs: Sequence[tuple[UInt8Image, UInt8Image, Shift]], title: str
) -> Image.Image:
    """Draw each original crop beside its augmented copy, with the shift.

    Args:
        pairs: Original, augmented and measured shift, in drawing order.
        title: The text at the top of the sheet.

    Returns:
        The sheet as an RGB image.
    """
    rows = max(1, math.ceil(len(pairs) / COLUMNS))
    pair_width = 2 * TILE + PAIR_GAP
    width = GAP + COLUMNS * (pair_width + GAP)
    height = HEADER + rows * (TILE + CAPTION + GAP)
    sheet = Image.new("RGB", (width, height), GROUND)
    draw = ImageDraw.Draw(sheet)
    title_font = ImageFont.load_default(size=18)
    label_font = ImageFont.load_default(size=15)
    small_font = ImageFont.load_default(size=12)
    draw.text((GAP, GAP), title, fill=INK, font=title_font)
    draw.text(
        (GAP, GAP + 24),
        "Each pair: original (left), augmented (right). Under it, the change of"
        " the mean color of the crop's middle that is judged: hue for chromatic"
        " colors, chroma gain for black, grey, white and silver.",
        fill=NAVY,
        font=small_font,
    )
    for index, (original, augmented, shift) in enumerate(pairs):
        left = GAP + (index % COLUMNS) * (pair_width + GAP)
        top = HEADER + (index // COLUMNS) * (TILE + CAPTION + GAP)
        for offset, image in ((0, original), (TILE + PAIR_GAP, augmented)):
            x = left + offset
            draw.rectangle([x, top, x + TILE - 1, top + TILE - 1], fill=TILE_FILL)
            draw.rectangle([x, top, x + TILE - 1, top + TILE - 1], outline=NAVY)
            crop = _fit(Image.fromarray(image), TILE - 2 * PADDING)
            sheet.paste(
                crop, (x + (TILE - crop.width) // 2, top + (TILE - crop.height) // 2)
            )
        _corners(draw, left + TILE + PAIR_GAP, top, TILE)
        mark = "ok" if shift.passes() else "FAIL"
        draw.text(
            (left, top + TILE + 4),
            f"{shift.color.value}  {mark}",
            fill=INK if shift.passes() else COPPER,
            font=label_font,
        )
        judged = (
            f"chroma gain {shift.chroma_gain:+.1f}"
            if shift.color in ACHROMATIC
            else f"hue {shift.delta_hue:+.1f} deg"
        )
        draw.text(
            (left, top + TILE + 24),
            f"{judged}   (dE {shift.delta_e:.1f}, dL {shift.delta_l:+.1f})",
            fill=INK,
            font=small_font,
        )
    return sheet


def table_text(
    summaries: Sequence[Summary], config_name: str, seed: int, crops: int, repeats: int
) -> str:
    """Return the measurements as a Markdown report."""
    gap = abs(paint_hue(Color.ORANGE) - paint_hue(Color.RED))
    lines = [
        "# Augmentation check",
        "",
        "Made by `scripts/check_augmentation.py` (`make check-augmentation`) with",
        f"`{config_name}`, seed {seed}: {crops} painted band crops per color, each",
        f"augmented {repeats} times with every augmentation applied at once (each",
        "chance set to 1). A shift is the change of the mean CIELAB color of the",
        "middle of a crop. Why these tolerances:",
        "[docs/decisions/0013](../docs/decisions/0013-color-safe-augmentation.md).",
        "",
        f"- Hue tolerance (chromatic colors): {HUE_TOLERANCE:.1f}°, half the red to",
        f"  orange paint hue gap of {gap:.1f}°.",
        "- Chroma tolerance (black, grey, white, silver): a gain of at most",
        f"  {CHROMA_TOLERANCE:.1f}.",
        "",
        "| Color | Kind | Crops | Mean ΔE | Mean ΔL | Mean \\|Δh\\| | Max \\|Δh\\|"
        " | Max chroma gain | Result |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for summary in summaries:
        achromatic = summary.color in ACHROMATIC
        result = "pass" if summary.failures == 0 else f"FAIL ({summary.failures})"
        hues = (
            "n/a | n/a"
            if achromatic
            else f"{summary.mean_abs_hue:.1f}° | {summary.max_abs_hue:.1f}°"
        )
        lines.append(
            f"| {summary.color.value} | {'achromatic' if achromatic else 'chromatic'}"
            f" | {summary.count} | {summary.mean_delta_e:.1f}"
            f" | {summary.mean_delta_l:+.1f} | {hues}"
            f" | {summary.max_chroma_gain:+.1f} | {result} |"
        )
    lines += [
        "",
        "Chromatic colors are judged by hue, achromatic ones by chroma gain. The",
        "hue of a near-gray color swings with any slight tint, so it is not shown.",
        "ΔE is the CIELAB distance (1976) and ΔL the change of lightness.",
        "",
        "## The band paints in CIELAB",
        "",
        "The paints of `ohmsight/synth/resistor.py`, under neutral light, before",
        "shading: lightness L, chroma C (distance from gray) and hue angle h.",
        "",
        "| Color | L | C | h |",
        "| --- | ---: | ---: | ---: |",
    ]
    for color in COLORS:
        lightness, a, b = rgb_to_lab(np.array(PAINT[color]) / 255)
        lines.append(
            f"| {color.value} | {lightness:.1f} | {math.hypot(a, b):.1f}"
            f" | {paint_hue(color):.1f}° |"
        )
    lines.append("")
    return "\n".join(lines)


def _write(path: Path, data: bytes) -> None:
    """Write a file through a temporary file, so it is never half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _display(path: Path) -> str:
    """Return ``path`` relative to the repository if it is inside it."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the check from the command line.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 if every color passes; 1 if a color fails or the config is bad.
        Usage errors exit with 2.
    """
    parser = argparse.ArgumentParser(
        description="Check that augmentation keeps band colors recognizable."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--crops", type=int, default=8, help="crops per color")
    parser.add_argument(
        "--repeats", type=int, default=8, help="augmented copies per crop"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be 0 or more")
    if args.crops < 1 or args.repeats < 1:
        parser.error("--crops and --repeats must be at least 1")
    try:
        config = every_augmentation(load_config(args.config, AugmentConfig))
    except ConfigError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    rng = np.random.default_rng(args.seed)
    summaries, pairs = [], []
    for color in COLORS:
        shifts = []
        for number in range(args.crops):
            original = band_crop(color, args.seed, number)
            for repeat in range(args.repeats):
                augmented = augment(original, config, rng)
                shift = measure(color, original, augmented)
                shifts.append(shift)
                if number < SHOWN_PER_COLOR and repeat == 0:
                    pairs.append((original, augmented, shift))
        summaries.append(summarize(color, shifts))

    gap = abs(paint_hue(Color.ORANGE) - paint_hue(Color.RED))
    print(
        f"Augmentation check ({_display(args.config)}, seed {args.seed}, every"
        f" augmentation on): {args.crops} crops x {args.repeats} copies per color."
    )
    print(
        f"Hue tolerance {HUE_TOLERANCE:.1f} deg (red-orange paint gap {gap:.1f} deg);"
        f" chroma tolerance {CHROMA_TOLERANCE:.1f} for achromatic colors."
    )
    print("color     mean dE  mean dL  mean |dh|  max |dh|  max dC  result")
    for s in summaries:
        result = "pass" if s.failures == 0 else f"FAIL ({s.failures} of {s.count})"
        hues = (
            f"{'-':>9s}  {'-':>8s}"
            if s.color in ACHROMATIC
            else f"{s.mean_abs_hue:9.1f}  {s.max_abs_hue:8.1f}"
        )
        print(
            f"{s.color.value:8s}  {s.mean_delta_e:7.1f}  {s.mean_delta_l:+7.1f}"
            f"  {hues}  {s.max_chroma_gain:+6.1f}  {result}"
        )

    title = (
        f"Augmentation check: {len(pairs)} band crops, every augmentation of"
        f" {args.config.name} on (seed {args.seed})"
    )
    buffer = io.BytesIO()
    draw_sheet(pairs, title).save(buffer, format="PNG")
    _write(args.out, buffer.getvalue())
    table = table_text(
        summaries, _display(args.config), args.seed, args.crops, args.repeats
    )
    _write(args.table, table.encode("utf-8"))
    print(f"Figure: {args.out}")
    print(f"Table: {args.table}")

    failed = [s.color.value for s in summaries if s.failures]
    if failed:
        print(
            f"FAILED: {', '.join(failed)} moved beyond the tolerance;"
            " make the augmentation milder in the config.",
            file=sys.stderr,
        )
        return 1
    print("All 12 band colors stay within tolerance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
