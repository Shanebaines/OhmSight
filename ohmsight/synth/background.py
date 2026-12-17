"""Backgrounds for synthetic images: procedural textures, or crops of photos.

Every background is an array of shape (height, width, 3) with values from 0 to
1. The procedural kinds stand for surfaces resistors are photographed on: a
plain table or paper (``solid``), cloth or mottled paper (``noise``), a
cutting or bench mat (``grid``) and a wooden desk (``wood``). ``photo`` crops
a real photo that shows no resistor, so the detector also sees real clutter.
"""

import colorsys
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from ohmsight.synth.resistor import FloatArray, clip01


def random_color(
    rng: np.random.Generator,
    saturation: tuple[float, float],
    value: tuple[float, float],
    hue: tuple[float, float] = (0.0, 1.0),
) -> FloatArray:
    """Draw a color from HSV ranges; return it as RGB from 0 to 1, shape (3,)."""
    return np.array(
        colorsys.hsv_to_rgb(
            rng.uniform(*hue) % 1.0, rng.uniform(*saturation), rng.uniform(*value)
        )
    )


def fractal_noise(
    rng: np.random.Generator, width: int, height: int, cells: float, octaves: int = 4
) -> FloatArray:
    """Smooth random texture from 0 to 1, shape (height, width).

    Each octave enlarges a coarse grid of random values with bicubic
    interpolation; each next octave has twice the cells and half the weight.

    Args:
        rng: The image's random generator.
        width: Width in pixels.
        height: Height in pixels.
        cells: Grid cells across the longer side in the first octave.
        octaves: Number of octaves.
    """
    total = np.zeros((height, width))
    weight = 1.0
    for _ in range(octaves):
        across = max(1, round(cells * width / max(width, height)))
        down = max(1, round(cells * height / max(width, height)))
        grid = rng.random((down + 1, across + 1)).astype(np.float32)
        enlarged = Image.fromarray(grid).resize(
            (width, height), Image.Resampling.BICUBIC
        )
        total += weight * np.asarray(enlarged, dtype=np.float64)
        weight /= 2
        cells *= 2
    low, high = float(np.min(total)), float(np.max(total))
    return (total - low) / max(high - low, 1e-9)


def _coordinates(width: int, height: int) -> tuple[FloatArray, FloatArray]:
    """Pixel-centre x and y, each of shape (height, width)."""
    x, y = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    return x, y


def solid(rng: np.random.Generator, width: int, height: int) -> FloatArray:
    """A plain surface: one color with a gentle brightness gradient."""
    color = random_color(rng, (0.0, 0.35), (0.35, 0.95))
    x, y = _coordinates(width, height)
    tilt_x, tilt_y = rng.uniform(-0.12, 0.12, 2)
    gradient = 1 + tilt_x * (x / width - 0.5) + tilt_y * (y / height - 0.5)
    return clip01(gradient[:, :, None] * color)


def noise(rng: np.random.Generator, width: int, height: int) -> FloatArray:
    """A mottled surface: two colors mixed by fractal noise."""
    first = random_color(rng, (0.0, 0.5), (0.2, 0.95))
    second = random_color(rng, (0.0, 0.5), (0.2, 0.95))
    mix = fractal_noise(rng, width, height, rng.uniform(3, 10))
    return first + (second - first) * mix[:, :, None]


def _lines(along: FloatArray, spacing: float, width: float) -> FloatArray:
    """Coverage of lines ``width`` pixels wide every ``spacing`` pixels."""
    distance = np.abs(along / spacing - np.round(along / spacing)) * spacing
    return np.clip(width / 2 - distance + 0.5, 0, 1)


def grid(rng: np.random.Generator, width: int, height: int) -> FloatArray:
    """A cutting or bench mat: fine lines, and a strong line every fifth one."""
    mat = random_color(rng, (0.15, 0.7), (0.2, 0.8))
    ink = np.clip(mat + rng.choice([-1, 1]) * rng.uniform(0.15, 0.35), 0, 1)
    spacing = rng.uniform(10, 40)
    angle = np.radians(rng.uniform(0, 90))
    x, y = _coordinates(width, height)
    u = x * np.cos(angle) + y * np.sin(angle)
    v = -x * np.sin(angle) + y * np.cos(angle)
    fine = np.maximum(_lines(u, spacing, 1.0), _lines(v, spacing, 1.0))
    strong = np.maximum(_lines(u, 5 * spacing, 2.0), _lines(v, 5 * spacing, 2.0))
    cover = np.maximum(0.6 * fine, strong)[:, :, None]
    texture = 1 + 0.06 * (fractal_noise(rng, width, height, 8) - 0.5)
    return clip01((mat * (1 - cover) + ink * cover) * texture[:, :, None])


def _streaks(
    rng: np.random.Generator, width: int, height: int, degrees: float
) -> FloatArray:
    """Noise that changes fast across a direction and slowly along it.

    A tall, narrow grid of random values is stretched over a square, turned
    to ``degrees`` (clockwise on screen, like the grain) and cropped.
    """
    side = math.ceil(math.hypot(width, height))
    cells = (int(rng.integers(100, 300)), int(rng.integers(3, 8)))  # rows, columns
    grid = rng.random(cells).astype(np.float32)
    stretched = Image.fromarray(grid).resize((side, side), Image.Resampling.BICUBIC)
    turned = stretched.rotate(-degrees, Image.Resampling.BICUBIC)
    left, top = (side - width) // 2, (side - height) // 2
    crop = turned.crop((left, top, left + width, top + height))
    return clip01(np.asarray(crop, dtype=np.float64))


def wood(rng: np.random.Generator, width: int, height: int) -> FloatArray:
    """A wooden surface: long growth rings, gently bent, and streaky grain."""
    light = random_color(rng, (0.3, 0.55), (0.65, 0.9), hue=(0.06, 0.1))
    dark = light * rng.uniform(0.55, 0.8)
    degrees = rng.uniform(0, 180)  # the grain's direction
    x, y = _coordinates(width, height)
    angle = np.radians(degrees)
    across = -x * np.sin(angle) + y * np.cos(angle)
    warp = fractal_noise(rng, width, height, rng.uniform(1.5, 3)) * rng.uniform(0.3, 1)
    phase = across / rng.uniform(15, 45) + warp
    rings = (0.5 + 0.5 * np.sin(2 * np.pi * phase)) ** rng.uniform(1, 3)
    tone = 0.65 * rings + 0.35 * _streaks(rng, width, height, degrees)
    return clip01(dark + (light - dark) * tone[:, :, None])


def photo(rng: np.random.Generator, width: int, height: int, path: Path) -> FloatArray:
    """A random crop of a photo, in the image's shape, scaled to its size.

    The crop is 30 to 100 percent of the largest crop of that shape.
    """
    with Image.open(path) as opened:
        opened.draft("RGB", (width, height))  # decode a JPEG at reduced size
        image = opened.convert("RGB")
    fit = min(image.width / width, image.height / height)
    scale = fit * rng.uniform(0.3, 1.0)
    crop_width, crop_height = width * scale, height * scale
    left = rng.uniform(0, image.width - crop_width)
    top = rng.uniform(0, image.height - crop_height)
    crop = image.resize(
        (width, height),
        Image.Resampling.BILINEAR,
        box=(left, top, left + crop_width, top + crop_height),
    )
    return np.asarray(crop, dtype=np.float64) / 255


PROCEDURAL = {"solid": solid, "noise": noise, "grid": grid, "wood": wood}
"""The background kinds that need no photo, by name."""


def background(
    kind: str,
    rng: np.random.Generator,
    width: int,
    height: int,
    photos: Sequence[Path],
) -> tuple[FloatArray, str]:
    """Make a background of one kind.

    Args:
        kind: A name in config.BACKGROUNDS.
        rng: The image's random generator.
        width: Width in pixels.
        height: Height in pixels.
        photos: The photos a ``photo`` background may crop; one is drawn.

    Returns:
        The background, and the photo's file stem (its image id) for a
        ``photo`` background, else an empty string.
    """
    if kind == "photo":
        path = photos[int(rng.integers(len(photos)))]
        return photo(rng, width, height, path), path.stem
    return PROCEDURAL[kind](rng, width, height), ""
