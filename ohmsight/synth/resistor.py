"""Shape, paint and shade one axial through-hole resistor.

The resistor lies in its own *local* frame, in pixels: the body runs along the
x axis from ``x = 0`` to ``x = length``, centred on ``y = 0``, and y points
down as in an image. The body is a "dog bone": two wider end caps, a thinner
waist and rounded ends. Bands are painted around it, so seen from above each
band covers an interval of x. The first band is at the small-x end.

Shading treats the body as a cylinder: Lambert diffuse light plus a
Blinn-Phong highlight. Gold and silver bands are metallic: a broader, brighter
highlight tinted by the metal. Sizes and proportions follow a 1/4 W resistor
(about 6.3 mm long and 2.4 mm wide, with 0.6 mm leads), varied per image.
"""

import colorsys
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import numpy as np
import numpy.typing as npt

from ohmsight.decode import Color

FloatArray = npt.NDArray[np.float64]


def clip01(values: npt.ArrayLike) -> FloatArray:
    """Clip values to the range 0 to 1, as a float array."""
    return np.asarray(np.clip(values, 0, 1), dtype=np.float64)


PAINT: Final[Mapping[Color, tuple[int, int, int]]] = MappingProxyType(
    {
        Color.BLACK: (28, 27, 30),
        Color.BROWN: (112, 64, 36),
        Color.RED: (192, 38, 36),
        Color.ORANGE: (232, 112, 32),
        Color.YELLOW: (236, 200, 46),
        Color.GREEN: (36, 134, 66),
        Color.BLUE: (38, 82, 178),
        Color.VIOLET: (124, 62, 152),
        Color.GREY: (130, 130, 132),
        Color.WHITE: (236, 236, 230),
        Color.GOLD: (178, 138, 62),
        Color.SILVER: (186, 186, 192),
    }
)
"""Paint of each band color in sRGB, under neutral light."""

METALLIC: Final = frozenset({Color.GOLD, Color.SILVER})

BODY_PAINT: Final[Mapping[str, tuple[int, int, int]]] = MappingProxyType(
    {
        "tan": (205, 170, 120),  # carbon film
        "beige": (226, 207, 168),
        "light_blue": (125, 172, 212),  # metal film
    }
)
"""Body paint of each body color in sRGB."""

LEAD_METAL: Final[Mapping[str, tuple[int, int, int]]] = MappingProxyType(
    {"bright": (212, 212, 216), "dull": (150, 150, 156), "warm": (202, 190, 162)}
)
"""Lead wire color of each metal tone in sRGB (tinned copper)."""

PAINT_HUE_JITTER: Final = 0.01
"""Largest hue change of a band's paint, as a share of the hue circle.

The project brief allows no hue jitter beyond 0.01 on the color classifier's
data, so the paint of a band never shifts further than that."""


def jitter(
    rgb: tuple[int, int, int],
    rng: np.random.Generator,
    hue: float,
    saturation: tuple[float, float],
    value: tuple[float, float],
) -> FloatArray:
    """Vary a color in HSV and return it as RGB from 0 to 1.

    Args:
        rgb: The color, 0 to 255 per channel.
        rng: The image's random generator.
        hue: Largest hue change, as a share of the hue circle.
        saturation: Range of the saturation factor.
        value: Range of the brightness factor.

    Returns:
        The varied color, shape (3,).
    """
    h, s, v = colorsys.rgb_to_hsv(*(channel / 255 for channel in rgb))
    h = (h + rng.uniform(-hue, hue)) % 1.0
    s = min(1.0, s * rng.uniform(*saturation))
    v = min(1.0, v * rng.uniform(*value))
    return np.array(colorsys.hsv_to_rgb(h, s, v))


@dataclass(frozen=True)
class Body:
    """The body's outline: a dog bone, symmetric about its middle.

    Attributes:
        length: Length in pixels.
        radius: Radius of the end caps in pixels.
        waist: Radius of the middle, as a share of ``radius``.
        cap: Length of each end cap, as a share of ``length``.
        dome: Length of the rounded end, in pixels.
    """

    length: float
    radius: float
    waist: float
    cap: float
    dome: float

    def radius_at(self, x: FloatArray) -> FloatArray:
        """Return the body's radius at each local x; 0 outside the body."""
        end = np.minimum(x, self.length - x)  # distance to the nearer end
        cap = self.cap * self.length
        slope = 0.07 * self.length  # cap to waist
        bulge = 0.5 + 0.5 * np.cos(np.pi * np.clip((end - cap + slope) / slope, 0, 1))
        profile = self.radius * (self.waist + (1 - self.waist) * bulge)
        rounding = np.clip((self.dome - end) / self.dome, 0, 1)
        return profile * np.sqrt(1 - rounding**2)  # 0 at and beyond the ends

    def outline(self, points: int = 64) -> FloatArray:
        """Return points along the outline, shape (2 * points, 2), as (x, y)."""
        x = np.linspace(0, self.length, points)
        r = self.radius_at(x)
        return np.concatenate(
            [np.stack([x, -r], axis=1), np.stack([x[::-1], r[::-1]], axis=1)]
        )


def random_body(rng: np.random.Generator, length: float) -> Body:
    """Draw a body's proportions for a body ``length`` pixels long."""
    radius = length * rng.uniform(0.16, 0.21)
    return Body(
        length=length,
        radius=radius,
        waist=rng.uniform(0.8, 0.92),
        cap=rng.uniform(0.17, 0.25),
        dome=radius * rng.uniform(0.45, 0.7),
    )


def band_layout(
    rng: np.random.Generator, band_count: int, length: float
) -> tuple[tuple[float, float], ...]:
    """Place the bands along the body: each band's x interval, first band first.

    Bands have about equal widths and the digit bands about equal gaps. The
    gap before the tolerance band is 1.8 to 3 times the others, as on real
    resistors; that is how the decoder tells the two ends apart.

    Args:
        rng: The image's random generator.
        band_count: 4 or 5 (3 and 6 work too).
        length: Body length in pixels.

    Returns:
        ``(start, end)`` of each band in local x, in pixels.
    """
    widths = rng.uniform(0.94, 1.06, band_count)
    gaps = rng.uniform(0.6, 1.1) * rng.uniform(0.94, 1.06, band_count - 1)
    gaps[-1] = gaps[:-1].mean() * rng.uniform(1.8, 3.0)
    start = rng.uniform(0.10, 0.20) * length
    end = (1 - rng.uniform(0.08, 0.16)) * length
    scale = (end - start) / (widths.sum() + gaps.sum())
    steps = np.zeros(2 * band_count)  # width, gap, width, gap, ..., width, 0
    steps[0::2] = widths
    steps[1:-1:2] = gaps
    edges = start + scale * np.concatenate([[0.0], np.cumsum(steps)])
    return tuple(
        (float(edges[2 * i]), float(edges[2 * i + 1])) for i in range(band_count)
    )


@dataclass(frozen=True)
class Light:
    """One light, as a unit vector: x and y in the image, z toward the camera."""

    x: float
    y: float
    z: float

    def rotated(self, degrees: float) -> "Light":
        """Return the light as seen from a frame rotated by ``degrees``."""
        angle = np.radians(-degrees)
        cos, sin = np.cos(angle), np.sin(angle)
        return Light(
            float(cos * self.x - sin * self.y),
            float(sin * self.x + cos * self.y),
            self.z,
        )


def random_light(rng: np.random.Generator) -> Light:
    """Draw a light from any side, 35 to 75 degrees above the table."""
    azimuth = rng.uniform(0, 2 * np.pi)
    elevation = np.radians(rng.uniform(35, 75))
    return Light(
        float(np.cos(elevation) * np.cos(azimuth)),
        float(np.cos(elevation) * np.sin(azimuth)),
        float(np.sin(elevation)),
    )


@dataclass(frozen=True)
class Sprite:
    """The painted body, ready to be warped into an image.

    Attributes:
        color: Premultiplied RGB (color times alpha), shape (h, w, 3), 0 to 1.
        alpha: Coverage, shape (h, w), 0 to 1.
        origin: Local (x, y) of the sprite's top-left corner.
    """

    color: FloatArray
    alpha: FloatArray
    origin: tuple[float, float]


def paint_body(
    rng: np.random.Generator,
    body: Body,
    bands: tuple[tuple[float, float], ...],
    colors: tuple[Color, ...],
    body_color: str,
    light: Light,
) -> Sprite:
    """Paint and shade the body with its bands, in the local frame.

    Args:
        rng: The image's random generator.
        body: The body's outline.
        bands: Each band's x interval (from band_layout).
        colors: Each band's color, in the same order.
        body_color: A name in BODY_PAINT.
        light: The light, in the local frame.

    Returns:
        The body as a sprite, 2 pixels of margin around it.
    """
    left, top = -2.0, -body.radius - 2
    width = int(np.ceil(body.length + 4))
    height = int(np.ceil(2 * body.radius + 4))
    x = left + np.arange(width, dtype=np.float64) + 0.5  # pixel centres
    y = top + np.arange(height, dtype=np.float64) + 0.5
    radius = body.radius_at(x)
    alpha = np.clip(radius[None, :] - np.abs(y)[:, None] + 0.5, 0, 1)

    # Paint per column: the body color, and each band where it covers x.
    base = np.tile(
        jitter(BODY_PAINT[body_color], rng, 0.02, (0.85, 1.15), (0.9, 1.08)), (width, 1)
    )
    metal = np.zeros(width)
    for (start, end), color in zip(bands, colors, strict=True):
        cover = np.clip(np.minimum(x + 0.5, end) - np.maximum(x - 0.5, start), 0, 1)
        paint = jitter(PAINT[color], rng, PAINT_HUE_JITTER, (0.88, 1.08), (0.88, 1.08))
        base = base * (1 - cover[:, None]) + paint * cover[:, None]
        metal += cover * (color in METALLIC)
    grain = 1 + 0.04 * (rng.random((height, width)) - 0.5)

    # Surface normal of a cylinder: across is -1 at the top edge, 1 at the bottom.
    across = np.clip(y[:, None] / np.maximum(radius[None, :], 1e-6), -1, 1)
    facing = np.sqrt(1 - across**2)
    diffuse = np.maximum(across * light.y + facing * light.z, 0)
    half = np.array([light.x, light.y, light.z + 1], dtype=float)
    half /= np.linalg.norm(half)
    gloss = np.maximum(across * half[1] + facing * half[2], 0)
    ambient = rng.uniform(0.35, 0.55)
    shade = ambient + (1 - ambient) * diffuse
    paint_shine = rng.uniform(0.15, 0.45) * gloss ** rng.uniform(15, 50)
    metal_shine = rng.uniform(0.5, 0.9) * gloss ** rng.uniform(6, 15)
    m = metal[None, :, None]
    color = (
        base[None, :, :] * grain[:, :, None] * shade[:, :, None] * (1 - 0.3 * m)
        + (1 - m) * paint_shine[:, :, None]
        + m * metal_shine[:, :, None] * (0.6 * base[None, :, :] + 0.4)
    )
    color = np.clip(color, 0, 1)
    return Sprite(color * alpha[:, :, None], alpha, (left, top))


def lead_path(
    rng: np.random.Generator,
    shape: str,
    start: tuple[float, float],
    heading: float,
    length: float,
    turn_sign: float,
) -> FloatArray:
    """Trace one lead wire from where it leaves the body.

    Args:
        rng: The image's random generator.
        shape: ``straight`` (almost), ``bent`` (a 70 to 100 degree bend after
            a short straight part, as when formed for a board) or ``curved``
            (a gentle bow).
        start: Local (x, y) where the wire starts, inside the body's end.
        heading: Direction the wire leaves in, in radians.
        length: Wire length in pixels.
        turn_sign: +1 to turn clockwise in the image, -1 counterclockwise.

    Returns:
        Points along the wire, shape (n, 2), about 3 pixels apart.
    """
    steps = max(2, int(length / 3))  # a point every 3 pixels or so
    step = length / steps
    s = np.arange(steps) * step  # where each step starts
    if shape == "bent":
        straight = rng.uniform(0.05, 0.35) * length
        radius = rng.uniform(0.05, 0.15) * length
        bend = np.radians(rng.uniform(70, 100))
        # Each step turns by the part of it inside the bend, so the turns
        # add up to exactly ``bend``.
        inside = np.minimum(s + step, straight + radius * bend) - np.maximum(
            s, straight
        )
        turn = np.clip(inside, 0, None) / radius
    else:
        degrees = rng.uniform(-4, 4) if shape == "straight" else rng.uniform(15, 50)
        turn = np.full(steps, np.radians(degrees) / steps)
    angle = heading + turn_sign * np.cumsum(turn)
    steps_xy = np.stack([np.cos(angle), np.sin(angle)], axis=1) * step
    path = np.concatenate([[[0.0, 0.0]], np.cumsum(steps_xy, axis=0)])
    return np.asarray(path + start, dtype=np.float64)


def lead_paths(
    rng: np.random.Generator, shape: str, body: Body
) -> tuple[FloatArray, FloatArray]:
    """Trace both leads: from the first-band end, then from the other end.

    Bent leads both bend to the same side, as when formed for a board.
    """
    side = float(rng.choice([-1.0, 1.0]))
    inset = 0.3 * body.dome  # start inside the rounded end, hidden by it
    lengths = rng.uniform(0.4, 2.0, 2) * body.length
    # The first lead heads left, so turning to the same side is the opposite turn.
    turns = [-side, side] if shape == "bent" else rng.choice([-1.0, 1.0], 2).tolist()
    return (
        lead_path(rng, shape, (inset, 0.0), np.pi, lengths[0], turns[0]),
        lead_path(rng, shape, (body.length - inset, 0.0), 0.0, lengths[1], turns[1]),
    )
