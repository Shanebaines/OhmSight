"""Color-safe image augmentations for training.

Color is the signal: a band's color is its label. So these augmentations
change what a camera and its light change, and never the paint:

- **Geometry**: rotation, scale and a slight perspective tilt, done as one
  warp. Edges are mirrored, so no black corners appear.
- **Light**: an illumination cast in CIELAB (lightness scaled, a small shift of
  a and b), brightness, contrast, and a hue jitter of at most ``HUE_CAP``.
- **Camera**: Gaussian blur, Gaussian noise and JPEG compression.

There is no channel swap, no grayscale, no mixup, and no hue jitter beyond
``HUE_CAP``: ``AugmentConfig`` and ``shift_hue`` refuse a larger one. Every
function takes and returns an RGB image as a uint8 array of shape
(height, width, 3), and all randomness comes from the generator passed in, so
the same seed gives the same output. ``scripts/check_augmentation.py``
measures how far the colors move. Why it works this way:
docs/decisions/0013-color-safe-augmentation.md.
"""

import io
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Final

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageFilter

from ohmsight.synth.scene import apply, homography, rotate, translate

UInt8Image = npt.NDArray[np.uint8]
FloatArray = npt.NDArray[np.float64]

HUE_CAP: Final = 0.01
"""Largest hue jitter, as a share of the hue circle (3.6 degrees).

The project brief allows no hue jitter beyond 0.01 on the color classifier's
data."""

LUMA: Final = np.array([0.2126, 0.7152, 0.0722])
"""Weights of R, G and B in brightness (Rec. 709)."""

# sRGB (linear) to CIE XYZ, for the D65 white point (IEC 61966-2-1).
_SRGB_TO_XYZ: Final = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
_XYZ_TO_SRGB: Final = np.linalg.inv(_SRGB_TO_XYZ)
_WHITE: Final = _SRGB_TO_XYZ.sum(axis=1)  # X, Y, Z of sRGB white (D65)
_DELTA: Final = 6 / 29  # where CIELAB's cube root meets its linear part


# --- Color spaces -------------------------------------------------------------------


def rgb_to_lab(rgb: npt.ArrayLike) -> FloatArray:
    """Convert sRGB colors to CIELAB (D65 white).

    Args:
        rgb: Colors with R, G and B from 0 to 1 in the last axis.

    Returns:
        L (0 to 100), a and b in the last axis, same shape as ``rgb``.
    """
    c = np.asarray(rgb, dtype=np.float64)
    linear = np.where(
        c <= 0.04045, c / 12.92, ((np.maximum(c, 0.04045) + 0.055) / 1.055) ** 2.4
    )
    t = (linear @ _SRGB_TO_XYZ.T) / _WHITE
    f = np.where(t > _DELTA**3, np.cbrt(t), t / (3 * _DELTA**2) + 4 / 29)
    return np.stack(
        [
            116 * f[..., 1] - 16,
            500 * (f[..., 0] - f[..., 1]),
            200 * (f[..., 1] - f[..., 2]),
        ],
        axis=-1,
    )


def lab_to_rgb(lab: npt.ArrayLike) -> FloatArray:
    """Convert CIELAB colors (D65 white) to sRGB, the inverse of ``rgb_to_lab``.

    Args:
        lab: Colors with L, a and b in the last axis.

    Returns:
        R, G and B in the last axis, about 0 to 1. Colors outside sRGB come
        out below 0 or above 1; clip them before use.
    """
    values = np.asarray(lab, dtype=np.float64)
    fy = (values[..., 0] + 16) / 116
    f = np.stack([fy + values[..., 1] / 500, fy, fy - values[..., 2] / 200], axis=-1)
    t = np.where(f > _DELTA, f**3, 3 * _DELTA**2 * (f - 4 / 29))
    linear = (t * _WHITE) @ _XYZ_TO_SRGB.T
    rgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.maximum(linear, 0.0031308) ** (1 / 2.4) - 0.055,
    )
    return np.asarray(rgb, dtype=np.float64)


def rgb_to_hsv(rgb: npt.ArrayLike) -> FloatArray:
    """Convert RGB colors to HSV, like ``colorsys.rgb_to_hsv`` on arrays.

    Args:
        rgb: Colors with R, G and B from 0 to 1 in the last axis.

    Returns:
        Hue (a share of the circle, 0 to 1), saturation and value in the last
        axis. Grays get hue 0.
    """
    c = np.asarray(rgb, dtype=np.float64)
    red, green, blue = c[..., 0], c[..., 1], c[..., 2]
    value = c.max(axis=-1)
    chroma = value - c.min(axis=-1)
    saturation = np.where(value > 0, chroma / np.where(value > 0, value, 1), 0.0)
    safe = np.where(chroma > 0, chroma, 1)
    sector = np.where(
        value == red,
        (green - blue) / safe,
        np.where(value == green, 2 + (blue - red) / safe, 4 + (red - green) / safe),
    )
    hue = np.where(chroma > 0, (sector / 6) % 1.0, 0.0)
    return np.stack([hue, saturation, value], axis=-1)


def hsv_to_rgb(hsv: npt.ArrayLike) -> FloatArray:
    """Convert HSV colors to RGB, the inverse of ``rgb_to_hsv``.

    Args:
        hsv: Hue (share of the circle), saturation and value in the last axis.

    Returns:
        R, G and B from 0 to 1 in the last axis.
    """
    values = np.asarray(hsv, dtype=np.float64)
    hue, saturation, value = values[..., 0] % 1.0, values[..., 1], values[..., 2]
    sector = np.floor(hue * 6)
    part = hue * 6 - sector
    p = value * (1 - saturation)
    q = value * (1 - saturation * part)
    t = value * (1 - saturation * (1 - part))
    index = sector.astype(np.int64) % 6
    rgb = np.stack(
        [
            np.choose(index, [value, q, p, p, t, value]),
            np.choose(index, [t, value, value, q, p, p]),
            np.choose(index, [p, p, t, value, value, q]),
        ],
        axis=-1,
    )
    return np.asarray(rgb, dtype=np.float64)


# --- Single augmentations -----------------------------------------------------------


def check_image(image: UInt8Image) -> None:
    """Check that ``image`` is an RGB uint8 array of shape (height, width, 3).

    Raises:
        ValueError: If it is not.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or 0 in image.shape
    ):
        shape = getattr(image, "shape", None)
        dtype = getattr(image, "dtype", type(image).__name__)
        raise ValueError(
            f"expected an RGB uint8 array of shape (height, width, 3), got {dtype}"
            f" of shape {shape}"
        )


def _to_uint8(rgb: FloatArray) -> UInt8Image:
    """Turn RGB from 0 to 1 into a uint8 image, clipping what is outside."""
    return np.asarray(np.clip(rgb * 255, 0, 255).round(), dtype=np.uint8)


def _corners(width: int, height: int) -> FloatArray:
    return np.array(
        [[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float64
    )


def geometry_matrix(
    width: int,
    height: int,
    rotation: float,
    scale: float,
    corner_shifts: npt.ArrayLike,
) -> FloatArray:
    """Return the matrix from input to output pixels of one geometric change.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        rotation: Turn about the image centre, in degrees; clockwise on screen.
        scale: Zoom about the centre: above 1 enlarges the content.
        corner_shifts: Shape (4, 2): how far each corner (top-left, top-right,
            bottom-right, bottom-left) then moves, as a share of the width and
            height. Unequal shifts tilt the image in perspective.

    Returns:
        A 3 x 3 matrix on (x, y, 1).
    """
    centre = (width / 2, height / 2)
    affine = (
        translate(*centre)
        @ rotate(rotation)
        @ np.diag([scale, scale, 1.0])
        @ translate(-centre[0], -centre[1])
    )
    corners = _corners(width, height)
    shifts = np.asarray(corner_shifts, dtype=np.float64) * [width, height]
    return homography(corners, apply(affine, corners) + shifts)


def warp(image: UInt8Image, matrix: FloatArray) -> UInt8Image:
    """Map an image through a matrix from input to output pixels.

    The output has the input's size. Where the output shows a place outside
    the input, the input is mirrored at its edges, so no black corners appear.

    Args:
        image: RGB uint8 image.
        matrix: 3 x 3 matrix on (x, y, 1), as from ``geometry_matrix``.

    Returns:
        The warped image (bicubic resampling).
    """
    check_image(image)
    height, width = image.shape[:2]
    to_input = np.linalg.inv(matrix)
    reach = apply(to_input, _corners(width, height))  # output corners, in the input
    outside = max(
        0.0,
        float(-np.min(reach)),
        float(np.max(reach[:, 0])) - width,
        float(np.max(reach[:, 1])) - height,
    )
    pad = math.ceil(outside) + 3  # bicubic reads 2 pixels around each point
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="symmetric")
    to_padded = translate(pad, pad) @ to_input
    coefficients = tuple(float(c) for c in (to_padded / to_padded[2, 2]).ravel()[:8])
    warped = Image.fromarray(padded).transform(
        (width, height),
        Image.Transform.PERSPECTIVE,
        coefficients,
        Image.Resampling.BICUBIC,
    )
    return np.asarray(warped, dtype=np.uint8)


def lab_cast(
    image: UInt8Image, l_scale: float, a_shift: float, b_shift: float
) -> UInt8Image:
    """Give an image the color cast of a different light, in CIELAB.

    Args:
        image: RGB uint8 image.
        l_scale: Factor on lightness L.
        a_shift: Added to a (positive is redder, negative greener).
        b_shift: Added to b (positive is yellower, negative bluer).

    Returns:
        The cast image.
    """
    check_image(image)
    lab = rgb_to_lab(image / 255)
    lab[..., 0] *= l_scale
    lab[..., 1] += a_shift
    lab[..., 2] += b_shift
    return _to_uint8(lab_to_rgb(lab))


def adjust_brightness(image: UInt8Image, factor: float) -> UInt8Image:
    """Multiply every channel by ``factor``, like a longer or shorter exposure."""
    check_image(image)
    return _to_uint8(image / 255 * factor)


def adjust_contrast(image: UInt8Image, factor: float) -> UInt8Image:
    """Move every channel away from (above 1) or toward the image's mean gray.

    All channels move toward the same gray, so hue is kept.
    """
    check_image(image)
    rgb = image / 255
    gray = float(np.mean(rgb @ LUMA))
    return _to_uint8(gray + (rgb - gray) * factor)


def shift_hue(image: UInt8Image, shift: float) -> UInt8Image:
    """Turn every pixel's hue by ``shift``, a share of the hue circle.

    Raises:
        ValueError: If ``shift`` is beyond ``HUE_CAP`` either way.
    """
    if not abs(shift) <= HUE_CAP:
        raise ValueError(
            f"a hue shift of {shift} is beyond the hue cap of {HUE_CAP}:"
            " band colors are the labels, so hue may change only slightly"
        )
    check_image(image)
    hsv = rgb_to_hsv(image / 255)
    hsv[..., 0] = (hsv[..., 0] + shift) % 1.0
    return _to_uint8(hsv_to_rgb(hsv))


def gaussian_blur(image: UInt8Image, sigma: float) -> UInt8Image:
    """Blur with a Gaussian of standard deviation ``sigma`` pixels."""
    check_image(image)
    blurred = Image.fromarray(image).filter(ImageFilter.GaussianBlur(sigma))
    return np.asarray(blurred, dtype=np.uint8)


def gaussian_noise(
    image: UInt8Image, sigma: float, rng: np.random.Generator
) -> UInt8Image:
    """Add sensor noise: Gaussian, standard deviation ``sigma`` on 0 to 255."""
    check_image(image)
    noisy = image + rng.normal(0.0, sigma, image.shape)
    return np.asarray(np.clip(noisy, 0, 255).round(), dtype=np.uint8)


def jpeg_compress(image: UInt8Image, quality: int) -> UInt8Image:
    """Save as JPEG at ``quality`` (1 to 100) and read it back."""
    check_image(image)
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    with Image.open(buffer) as decoded:
        return np.asarray(decoded.convert("RGB"), dtype=np.uint8)


# --- The pipeline ---------------------------------------------------------------------


AUGMENTATIONS: Final = (
    "rotation",
    "scale",
    "perspective",
    "lab_cast",
    "brightness",
    "contrast",
    "hue",
    "blur",
    "noise",
    "jpeg",
)
"""The augmentations, in the order their chances are drawn. Each has a chance
setting ``<name>_p`` in ``AugmentConfig``."""


def _limits(low: float, high: float) -> Mapping[str, tuple[float, float]]:
    return MappingProxyType({"limits": (low, high)})


_PROBABILITY: Final = _limits(0, 1)


@dataclass(frozen=True)
class AugmentConfig:
    """Which augmentations to apply, how often and how strongly.

    Each ``*_p`` setting is the chance that its augmentation is applied to an
    image. A range ``(low, high)`` gives the strength: each image draws its
    own value uniformly between the two. ``configs/augment.yaml`` holds the
    values training uses; the defaults here are the same.

    Attributes:
        rotation: Rotation in degrees.
        rotation_p: Chance of a rotation.
        scale: Zoom factor; above 1 enlarges the content.
        scale_p: Chance of a zoom.
        perspective: Largest move of each corner, as a share of the image
            size, for a slight perspective tilt.
        perspective_p: Chance of a tilt.
        lab_l_scale: Factor on CIELAB lightness, for the illumination cast.
        lab_ab_shift: Largest tint of the cast: how far (a, b) may move, in
            CIELAB units, in any direction.
        lab_cast_p: Chance of an illumination cast.
        brightness: Factor on every channel.
        brightness_p: Chance of a brightness change.
        contrast: Factor on the distance from the image's mean gray.
        contrast_p: Chance of a contrast change.
        hue_shift: Largest hue jitter either way, as a share of the hue
            circle. At most ``HUE_CAP``; a larger value is refused.
        hue_p: Chance of a hue jitter.
        blur_sigma: Gaussian blur, standard deviation in pixels.
        blur_p: Chance of a blur.
        noise_sigma: Gaussian noise, standard deviation on 0 to 255.
        noise_p: Chance of noise.
        jpeg_quality: JPEG quality, whole numbers from 1 to 100.
        jpeg_p: Chance of JPEG compression.
    """

    rotation: tuple[float, float] = field(
        default=(-10.0, 10.0), metadata=_limits(-180, 180)
    )
    rotation_p: float = field(default=0.5, metadata=_PROBABILITY)
    scale: tuple[float, float] = field(default=(0.9, 1.1), metadata=_limits(0.5, 2))
    scale_p: float = field(default=0.5, metadata=_PROBABILITY)
    perspective: float = field(default=0.05, metadata=_limits(0, 0.2))
    perspective_p: float = field(default=0.3, metadata=_PROBABILITY)
    lab_l_scale: tuple[float, float] = field(
        default=(0.9, 1.05), metadata=_limits(0.5, 1.5)
    )
    lab_ab_shift: float = field(default=1.5, metadata=_limits(0, 10))
    lab_cast_p: float = field(default=0.5, metadata=_PROBABILITY)
    brightness: tuple[float, float] = field(
        default=(0.8, 1.05), metadata=_limits(0.5, 1.5)
    )
    brightness_p: float = field(default=0.5, metadata=_PROBABILITY)
    contrast: tuple[float, float] = field(
        default=(0.85, 1.1), metadata=_limits(0.5, 1.5)
    )
    contrast_p: float = field(default=0.5, metadata=_PROBABILITY)
    hue_shift: float = field(default=0.005, metadata=_limits(0, HUE_CAP))
    hue_p: float = field(default=0.5, metadata=_PROBABILITY)
    blur_sigma: tuple[float, float] = field(default=(0.3, 1.0), metadata=_limits(0, 5))
    blur_p: float = field(default=0.3, metadata=_PROBABILITY)
    noise_sigma: tuple[float, float] = field(
        default=(2.0, 6.0), metadata=_limits(0, 50)
    )
    noise_p: float = field(default=0.3, metadata=_PROBABILITY)
    jpeg_quality: tuple[int, int] = field(default=(50, 95), metadata=_limits(1, 100))
    jpeg_p: float = field(default=0.3, metadata=_PROBABILITY)

    def __post_init__(self) -> None:
        """Check every setting against its limits.

        Raises:
            ValueError: If a setting is outside its limits, a range is not
                ``(low, high)``, or the hue jitter is beyond ``HUE_CAP``.
        """
        if not 0 <= self.hue_shift <= HUE_CAP:
            raise ValueError(
                f"hue_shift is {self.hue_shift}, but the hue cap is {HUE_CAP}:"
                " band colors are the labels, so hue may change only slightly"
            )
        for item in fields(self):
            low, high = item.metadata["limits"]
            value = getattr(self, item.name)
            values = value if isinstance(value, tuple) else (value,)
            if not all(low <= v <= high for v in values):
                raise ValueError(
                    f"{item.name} must lie within {low:g} to {high:g}, got {value}"
                )
            if len(values) == 2 and values[0] > values[1]:
                raise ValueError(f"{item.name} must be [low, high], got {value}")


def augment(
    image: UInt8Image, config: AugmentConfig, rng: np.random.Generator
) -> UInt8Image:
    """Apply the augmentations of ``config`` to one image.

    Order: geometry (rotation, scale and tilt in one warp), illumination cast,
    brightness, contrast, hue jitter, blur, noise, JPEG: the light first, then
    the camera. Every random value is drawn whether or not its augmentation
    is applied, so changing one chance leaves the other draws unchanged.

    Args:
        image: RGB uint8 image of shape (height, width, 3).
        config: The settings.
        rng: The random generator; the same state gives the same output.

    Returns:
        The augmented image, with the same shape and dtype.
    """
    check_image(image)
    height, width = image.shape[:2]
    draws = rng.random(len(AUGMENTATIONS))
    use = {
        name: bool(draw < getattr(config, f"{name}_p"))
        for name, draw in zip(AUGMENTATIONS, draws, strict=True)
    }
    rotation = rng.uniform(*config.rotation)
    scale = rng.uniform(*config.scale)
    shifts = rng.uniform(-config.perspective, config.perspective, (4, 2))
    l_scale = rng.uniform(*config.lab_l_scale)
    # The cast's tint: a step of at most lab_ab_shift in the a-b plane, in any
    # direction, uniform over the disk.
    tint = config.lab_ab_shift * math.sqrt(rng.random())
    angle = rng.uniform(0, 2 * math.pi)
    brightness = rng.uniform(*config.brightness)
    contrast = rng.uniform(*config.contrast)
    hue = rng.uniform(-config.hue_shift, config.hue_shift)
    sigma = rng.uniform(*config.blur_sigma)
    noise = rng.uniform(*config.noise_sigma)
    quality = int(rng.integers(config.jpeg_quality[0], config.jpeg_quality[1] + 1))

    out = image
    if use["rotation"] or use["scale"] or use["perspective"]:
        matrix = geometry_matrix(
            width,
            height,
            rotation if use["rotation"] else 0.0,
            scale if use["scale"] else 1.0,
            shifts if use["perspective"] else np.zeros((4, 2)),
        )
        out = warp(out, matrix)
    if use["lab_cast"]:
        out = lab_cast(out, l_scale, tint * math.cos(angle), tint * math.sin(angle))
    if use["brightness"]:
        out = adjust_brightness(out, brightness)
    if use["contrast"]:
        out = adjust_contrast(out, contrast)
    if use["hue"]:
        out = shift_hue(out, hue)
    if use["blur"]:
        out = gaussian_blur(out, sigma)
    if use["noise"]:
        out = gaussian_noise(out, noise, rng)  # drawn last: its size varies
    if use["jpeg"]:
        out = jpeg_compress(out, quality)
    return out
