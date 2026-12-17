"""Optional gray-world white balance, applied before color classification.

Gray world assumes the average color of a scene is gray. Each channel is
scaled so that its mean over the whole photo equals the mean of the three
channel means. A warm lamp's cast, which raises red and lowers blue
everywhere, is then mostly removed.

The gains are measured on the **whole photo**, never on one band: a band crop
is mostly one color, and balancing it to gray would erase the very color to
classify. The same gains are then applied to each band crop cut from the
photo. ``none`` leaves the colors as they are. Which one helps is measured by
``scripts/eval_color.py``; the setting is ``white_balance`` in
``configs/color.yaml``. Why: docs/decisions/0017-color-classifier.md.
"""

import typing
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

UInt8Image = npt.NDArray[np.uint8]
Gains = tuple[float, float, float]

WhiteBalance = Literal["none", "gray_world"]
WHITE_BALANCES: Final[tuple[WhiteBalance, ...]] = typing.get_args(WhiteBalance)
NO_GAINS: Final[Gains] = (1.0, 1.0, 1.0)
GAIN_LIMITS: Final = (0.5, 2.0)
"""Lowest and highest gain per channel. A photo that is almost all one color
(a red sheet behind the resistor) would otherwise get extreme gains."""


def _rgb(image: npt.ArrayLike) -> UInt8Image:
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            "expected an RGB uint8 image of shape (height, width, 3), got"
            f" {array.dtype} {array.shape}"
        )
    return array


def gray_world_gains(image: npt.ArrayLike) -> Gains:
    """Measure the gray-world gains of a photo.

    Args:
        image: The whole photo, RGB uint8 of shape (height, width, 3).

    Returns:
        The factor for R, G and B, each within ``GAIN_LIMITS``. A photo with
        a channel that is black everywhere gets ``NO_GAINS``.

    Raises:
        ValueError: If ``image`` is not an RGB uint8 array.
    """
    means = _rgb(image).reshape(-1, 3).mean(axis=0, dtype=np.float64)
    if not np.all(means > 0):
        return NO_GAINS
    gains = np.clip(means.mean() / means, *GAIN_LIMITS)
    return (float(gains[0]), float(gains[1]), float(gains[2]))


def apply_gains(image: npt.ArrayLike, gains: Gains) -> UInt8Image:
    """Scale each channel of an image by its gain, rounding and clipping.

    Args:
        image: RGB uint8 image of shape (height, width, 3), such as a band
            crop.
        gains: The factor for R, G and B.

    Returns:
        The balanced image, same shape and dtype.

    Raises:
        ValueError: If ``image`` is not an RGB uint8 array, or a gain is not
            a positive number.
    """
    rgb = _rgb(image)
    factors = np.asarray(gains, dtype=np.float64)
    if factors.shape != (3,) or not np.all(np.isfinite(factors) & (factors > 0)):
        raise ValueError(f"gains must be three positive numbers, got {gains}")
    if np.all(factors == 1.0):
        return rgb.copy()
    return np.clip(np.rint(rgb * factors), 0, 255).astype(np.uint8)


def gray_world(image: npt.ArrayLike) -> UInt8Image:
    """Balance a whole photo with its own gray-world gains."""
    return apply_gains(image, gray_world_gains(image))


def gains_for(white_balance: WhiteBalance, photo: npt.ArrayLike) -> Gains:
    """Return the gains a white-balance setting applies to a photo's crops.

    Raises:
        ValueError: If ``white_balance`` is not one of ``WHITE_BALANCES``.
    """
    if white_balance == "none":
        return NO_GAINS
    if white_balance == "gray_world":
        return gray_world_gains(photo)
    raise ValueError(
        f"white_balance must be one of {', '.join(WHITE_BALANCES)},"
        f" got {white_balance!r}"
    )
