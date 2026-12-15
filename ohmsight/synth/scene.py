"""Compose one synthetic image: a resistor on a background, seen by a camera.

Image ``index`` of a set draws everything from one random generator seeded
with ``(seed, index)``, so it does not depend on the other images:

1. Value and bands (values.py); body, band layout, leads and light
   (resistor.py).
2. Placement: size, rotation and position, then a slight perspective tilt.
   The whole body stays inside the image; leads may leave it.
3. Background (background.py), the soft shadow of the resistor, the leads,
   then the body.
4. Camera: the light's color cast left after white balance, exposure, blur,
   sensor noise and JPEG compression.
5. Labels, from the geometry: the body's box in the image (the detector's
   label; the real labels leave out the leads too); the body cut out of the
   final JPEG and turned level (the band localizer's input), with a box per
   band; and the color of each band box.

Geometry uses 3 x 3 matrices on (x, y, 1), in pixels with (0, 0) at an
image's top-left corner, so a pixel's centre is at (i + 0.5, j + 0.5).
"""

import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, NamedTuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ohmsight.decode import Color, Orientation
from ohmsight.splits import SYNTHETIC_PREFIX
from ohmsight.synth.background import background
from ohmsight.synth.config import SynthConfig
from ohmsight.synth.resistor import (
    LEAD_METAL,
    FloatArray,
    Light,
    band_layout,
    clip01,
    jitter,
    lead_paths,
    paint_body,
    random_body,
    random_light,
)
from ohmsight.synth.values import Value, pick, random_value

LUMA: Final = np.array([0.2126, 0.7152, 0.0722])
"""Weights of R, G and B in brightness (Rec. 709)."""

SUPERSAMPLE: Final = 2
"""Leads are drawn this many times larger, then shrunk, to smooth their edges."""

CROP_PAD: Final = (0.04, 0.12)
"""Margin of the band crop around the body: share of its length, of its radius."""


class Box(NamedTuple):
    """An axis-aligned box in pixels, given by its edges."""

    left: float
    top: float
    right: float
    bottom: float


@dataclass(frozen=True)
class Sample:
    """One synthetic image and its labels.

    Attributes:
        image_id: ``synthetic-<seed>-<index>``, so it is never taken for a
            real image (see ohmsight.splits.is_synthetic).
        jpeg: The image, as JPEG bytes.
        size: Width and height of the image in pixels.
        resistor_box: The body's box in the image (leads left out).
        band_crop: The body cut out of the decoded JPEG and turned level.
        band_boxes: Each band's box in ``band_crop``, left to right.
        crop_colors: The color of each band box, left to right.
        crop_orientation: ``forward`` if the first band is on the left of
            ``band_crop``, ``reversed`` if the last band is.
        crop_to_image: The 3 x 3 matrix, row by row, that maps a point of
            ``band_crop`` to the image (pixels, perspective included), so a
            band box can be found in the image.
        value: The value and its bands, from the first band.
        facts: How the image was made, as text, for the manifest.
    """

    image_id: str
    jpeg: bytes
    size: tuple[int, int]
    resistor_box: Box
    band_crop: Image.Image
    band_boxes: tuple[Box, ...]
    crop_colors: tuple[Color, ...]
    crop_orientation: Orientation
    crop_to_image: tuple[float, ...]
    value: Value
    facts: Mapping[str, str]


def synthetic_id(seed: int, index: int) -> str:
    """Return the image id of image ``index`` of the set made with ``seed``."""
    return f"{SYNTHETIC_PREFIX}{seed}-{index:06d}"


# --- Geometry ---------------------------------------------------------------------


def translate(dx: float, dy: float) -> FloatArray:
    """Return the matrix that moves points by (dx, dy)."""
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def rotate(degrees: float) -> FloatArray:
    """Return the matrix that turns points about (0, 0); clockwise on screen."""
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def homography(source: FloatArray, target: FloatArray) -> FloatArray:
    """Return the perspective matrix that maps 4 source points onto 4 targets."""
    rows, right = [], []
    for (x, y), (u, v) in zip(source, target, strict=True):
        rows.append([x, y, 1, 0, 0, 0, -x * u, -y * u])
        rows.append([0, 0, 0, x, y, 1, -x * v, -y * v])
        right += [u, v]
    solution = np.linalg.solve(np.array(rows, dtype=float), np.array(right))
    return np.append(solution, 1.0).reshape(3, 3)


def apply(matrix: FloatArray, points: FloatArray) -> FloatArray:
    """Map points of shape (n, 2) through a matrix."""
    mapped = points @ matrix[:, :2].T + matrix[:, 2]
    return mapped[:, :2] / mapped[:, 2:3]


def _coefficients(matrix: FloatArray) -> tuple[float, ...]:
    """Pillow's PERSPECTIVE data for a matrix from output to input pixels."""
    return tuple(float(c) for c in (matrix / matrix[2, 2]).ravel()[:8])


def _warp(
    channel: FloatArray, to_image: FloatArray, size: tuple[int, int]
) -> FloatArray:
    """Map one float channel into an image of ``size`` through ``to_image``."""
    source = Image.fromarray(channel.astype(np.float32))
    warped = source.transform(
        size,
        Image.Transform.PERSPECTIVE,
        _coefficients(np.linalg.inv(to_image)),
        Image.Resampling.BICUBIC,
    )
    return np.asarray(warped, dtype=np.float64)


# --- Light ------------------------------------------------------------------------


def kelvin_rgb(kelvin: float) -> FloatArray:
    """Approximate sRGB color of light at a color temperature, from 0 to 1.

    Tanner Helland's fit (2012) to blackbody colors; 6600 K is white. Valid
    from 1000 K to 40000 K; the config allows 2000 K to 10000 K.
    """
    t = kelvin / 100
    if t <= 66:
        rgb = (
            255.0,
            99.4708025861 * math.log(t) - 161.1195681661,
            138.5177312231 * math.log(t - 10) - 305.0447927307,
        )
    else:
        rgb = (
            329.698727446 * (t - 60) ** -0.1332047592,
            288.1221695283 * (t - 60) ** -0.0755148492,
            255.0,
        )
    return clip01(np.array(rgb) / 255)


def cast_gains(kelvin: float, cast: float) -> FloatArray:
    """Channel gains of the light's color cast, at equal brightness.

    Args:
        kelvin: Color temperature of the light.
        cast: Share of the cast the white balance leaves, 0 to 1.

    Returns:
        A gain per channel, shape (3,): all 1 when ``cast`` is 0.
    """
    rgb = kelvin_rgb(kelvin)
    gains: FloatArray = (rgb / (rgb @ LUMA)) ** cast
    return gains


def _draw_leads(
    leads: Sequence[FloatArray],
    half_width: float,
    metal: FloatArray,
    light: Light,
    size: tuple[int, int],
) -> tuple[FloatArray, FloatArray]:
    """Draw the lead wires in the image: a shaded wire with a highlight.

    Returns:
        The leads' RGB, shape (h, w, 3), and coverage, shape (h, w).
    """
    big = (size[0] * SUPERSAMPLE, size[1] * SUPERSAMPLE)
    tone = np.clip(metal * 0.65, 0, 1)
    mask = Image.new("L", big, 0)
    paint = Image.new("RGB", big, tuple(int(c) for c in (tone * 255).round()))
    draw_mask, draw_paint = ImageDraw.Draw(mask), ImageDraw.Draw(paint)
    towards = np.array([light.x, light.y]) / max(math.hypot(light.x, light.y), 1e-9)
    wide = SUPERSAMPLE * half_width
    for points in leads:
        scaled = points * SUPERSAMPLE
        tangent = np.gradient(scaled, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
        lit = normal * (normal @ towards)[:, None]  # toward the light, across the wire
        for offset, width, color in (
            (0.0, 2.0, tone),
            (0.15, 1.3, metal),
            (0.45, 0.5, np.clip(metal * 1.25 + 0.2, 0, 1)),
        ):
            line = (scaled + offset * wide * lit).ravel().tolist()
            pixels = max(1, round(width * wide))
            fill = tuple(int(c) for c in (color * 255).round())
            draw_paint.line(line, fill=fill, width=pixels, joint="curve")
        draw_mask.line(
            scaled.ravel().tolist(),
            fill=255,
            width=max(1, round(2 * wide)),
            joint="curve",
        )
    rgb = np.asarray(paint.reduce(SUPERSAMPLE), dtype=np.float64) / 255
    return rgb, np.asarray(mask.reduce(SUPERSAMPLE), dtype=np.float64) / 255


# --- The image ----------------------------------------------------------------------


def render_sample(
    config: SynthConfig, index: int, photos: Sequence[Path] = ()
) -> Sample:
    """Make image ``index`` of the set that ``config`` describes.

    Args:
        config: The settings, including the seed.
        index: The image's number in the set, from 0.
        photos: Photos without a resistor that ``photo`` backgrounds crop.
            Without photos, ``photo`` backgrounds are not used.

    Returns:
        The image and its labels.

    Raises:
        ValueError: If only ``photo`` backgrounds have weight and there are
            no photos.
    """
    rng = np.random.default_rng([config.seed, index])
    width, height = size = config.image_size
    kinds = tuple(
        (kind, w) for kind, w in config.backgrounds if kind != "photo" or photos
    )
    if not any(w > 0 for _, w in kinds):
        raise ValueError("only photo backgrounds have weight, but there are no photos")

    value = random_value(rng, config)
    body_color = pick(rng, config.body_colors)
    lead_shape = pick(rng, config.lead_shapes)
    lead_metal = pick(rng, config.lead_metals)
    kind = pick(rng, kinds)
    length = rng.uniform(*config.body_length) * min(size)
    body = random_body(rng, length)
    bands = band_layout(rng, len(value.bands), length)
    leads = lead_paths(rng, lead_shape, body)
    light = random_light(rng)

    # Placement: the rotated body's half extents keep it inside the image.
    rotation = rng.uniform(*config.rotation)
    cos, sin = (
        abs(math.cos(math.radians(rotation))),
        abs(math.sin(math.radians(rotation))),
    )
    half_x = cos * length / 2 + sin * body.radius
    half_y = sin * length / 2 + cos * body.radius
    centre = (
        rng.uniform(half_x + 2, width - half_x - 2),
        rng.uniform(half_y + 2, height - half_y - 2),
    )
    # A tilt moves each corner inward, so whatever is inside stays inside.
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=float)
    inward = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    tilt = rng.uniform(*config.perspective)
    moved = corners + inward * rng.uniform(0, tilt, (4, 2)) * [width, height]
    to_image = (
        homography(corners, moved)
        @ translate(*centre)
        @ rotate(rotation)
        @ translate(-length / 2, 0)
    )

    # Background, shadow, leads, body.
    scene, photo_id = background(kind, rng, width, height, photos)
    sprite = paint_body(
        rng, body, bands, value.bands, body_color, light.rotated(rotation)
    )
    sprite_to_image = to_image @ translate(*sprite.origin)
    alpha = np.clip(_warp(sprite.alpha, sprite_to_image, size), 0, 1)
    color = np.stack(
        [_warp(sprite.color[:, :, c], sprite_to_image, size) for c in range(3)], axis=2
    )
    color = np.clip(color, 0, alpha[:, :, None])
    metal = jitter(LEAD_METAL[lead_metal], rng, 0.0, (0.9, 1.1), (0.9, 1.08))
    half_width = body.radius * rng.uniform(0.2, 0.28)
    lead_rgb, lead_alpha = _draw_leads(
        [apply(to_image, lead) for lead in leads], half_width, metal, light, size
    )
    shift = -np.array([light.x, light.y]) / light.z * 0.8 * body.radius
    casting = Image.fromarray(
        (np.maximum(alpha, lead_alpha) * 255).round().astype(np.uint8)
    )
    shadow = casting.transform(
        size,
        Image.Transform.AFFINE,
        (1, 0, -shift[0], 0, 1, -shift[1]),
        Image.Resampling.BILINEAR,
    ).filter(ImageFilter.GaussianBlur(0.35 * body.radius))
    darkness = rng.uniform(0.25, 0.5) * np.asarray(shadow, dtype=np.float64) / 255
    scene = scene * (1 - darkness[:, :, None])
    scene = scene * (1 - lead_alpha[:, :, None]) + lead_rgb * lead_alpha[:, :, None]
    scene = scene * (1 - alpha[:, :, None]) + color

    # Camera.
    kelvin = rng.uniform(*config.color_temperature)
    cast = rng.uniform(*config.cast)
    exposure = rng.uniform(*config.exposure)
    scene = np.clip(scene * cast_gains(kelvin, cast) * exposure, 0, 1)
    blur = rng.uniform(*config.blur_sigma)
    blurred = Image.fromarray((scene * 255).round().astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(blur)
    )
    sigma = rng.uniform(*config.noise_sigma)
    noisy = np.asarray(blurred, dtype=np.float64) + rng.normal(0, sigma, scene.shape)
    quality = int(rng.integers(config.jpeg_quality[0], config.jpeg_quality[1] + 1))
    buffer = io.BytesIO()
    Image.fromarray(np.clip(noisy, 0, 255).round().astype(np.uint8)).save(
        buffer, format="JPEG", quality=quality
    )
    jpeg = buffer.getvalue()

    # Labels.
    outline = apply(to_image, body.outline())
    low = np.clip(outline.min(axis=0), 0, size)
    high = np.clip(outline.max(axis=0), 0, size)
    resistor_box = Box(float(low[0]), float(low[1]), float(high[0]), float(high[1]))

    # The level crop shows the body left to right, so a body pointing left in
    # the image (its last band further left) is turned half a turn.
    ends = apply(to_image, np.array([[0.0, 0.0], [length, 0.0]]))
    reversed_ = bool(ends[1, 0] < ends[0, 0])
    pad_x, pad_y = CROP_PAD[0] * length, CROP_PAD[1] * body.radius
    crop_size = (
        math.ceil(length + 2 * pad_x),
        math.ceil(2 * (body.radius + pad_y)),
    )
    crop_to_local = (
        translate(crop_size[0] - pad_x, crop_size[1] / 2) @ np.diag([-1.0, -1.0, 1.0])
        if reversed_
        else translate(-pad_x, -crop_size[1] / 2)
    )
    crop_to_image = to_image @ crop_to_local
    with Image.open(io.BytesIO(jpeg)) as decoded:
        band_crop = decoded.convert("RGB").transform(
            crop_size,
            Image.Transform.PERSPECTIVE,
            _coefficients(crop_to_image),
            Image.Resampling.BICUBIC,
        )
    to_crop = np.linalg.inv(crop_to_local)
    boxes = []
    for start, end in bands:
        u = apply(to_crop, np.array([[start, 0.0], [end, 0.0]]))[:, 0]
        reach = float(np.max(body.radius_at(np.linspace(start, end, 9))))
        middle = crop_size[1] / 2
        boxes.append(
            Box(float(np.min(u)), middle - reach, float(np.max(u)), middle + reach)
        )
    order = sorted(range(len(boxes)), key=lambda i: boxes[i].left)

    facts = {
        "series": value.series.value,
        "body_color": body_color,
        "lead_shape": lead_shape,
        "lead_metal": lead_metal,
        "background": kind,
        "background_image": photo_id,
        "rotation": f"{rotation % 360:.1f}",
        "body_length": f"{length:.1f}",
        "color_temperature": f"{kelvin:.0f}",
        "cast": f"{cast:.2f}",
        "exposure": f"{exposure:.2f}",
        "blur_sigma": f"{blur:.2f}",
        "noise_sigma": f"{sigma:.2f}",
        "jpeg_quality": str(quality),
    }
    return Sample(
        image_id=synthetic_id(config.seed, index),
        jpeg=jpeg,
        size=size,
        resistor_box=resistor_box,
        band_crop=band_crop,
        band_boxes=tuple(boxes[i] for i in order),
        crop_colors=tuple(value.bands[i] for i in order),
        crop_orientation=Orientation.REVERSED if reversed_ else Orientation.FORWARD,
        crop_to_image=tuple(
            float(c) for c in (crop_to_image / crop_to_image[2, 2]).ravel()
        ),
        value=value,
        facts=facts,
    )
