"""Cut a band out of a level resistor crop, as the color classifiers see it.

The band localizer gives a box around each band on a level crop
(``ohmsight.vision.crop``). The classifiers get that box widened by
``CONTEXT`` band widths on each side, so a strip of the body shows left and
right of the band, resized to ``SIZE`` x ``SIZE`` pixels. The band fills the
middle of the crop; the body beside it shows the light the band is seen in.
Resizing stretches the band, which leaves its colors as they are. Why:
docs/decisions/0017-color-classifier.md.
"""

from collections.abc import Sequence
from typing import Final

from PIL import Image

SIZE: Final = 64
"""Side of a band crop in pixels."""
CONTEXT: Final = 0.5
"""Body kept on each side of the band, in band widths. The band then spans
the middle half of the crop's width (less where the crop meets the edge of
the level crop)."""


def band_window(
    box: Sequence[float], image_size: tuple[int, int], context: float = CONTEXT
) -> tuple[float, float, float, float]:
    """Return the region of a level crop that becomes a band crop.

    Args:
        box: The band's left, top, right and bottom, in level-crop pixels.
        image_size: The level crop's width and height.
        context: Body kept on each side, in band widths.

    Returns:
        Left, top, right and bottom: the box widened by ``context`` on each
        side, then clipped to the level crop.

    Raises:
        ValueError: If the box has no area inside the level crop.
    """
    left, top, right, bottom = (float(v) for v in box)
    width, height = image_size
    margin = context * (right - left)
    window = (
        max(0.0, left - margin),
        max(0.0, top),
        min(float(width), right + margin),
        min(float(height), bottom),
    )
    if window[2] - window[0] <= 0 or window[3] - window[1] <= 0:
        raise ValueError(f"band box {tuple(box)} has no area inside {image_size}")
    return window


def cut_band(image: Image.Image, box: Sequence[float], size: int = SIZE) -> Image.Image:
    """Cut one band out of a level crop and resize it to ``size`` x ``size``.

    Args:
        image: The level crop.
        box: The band's left, top, right and bottom, in level-crop pixels.
        size: Side of the result in pixels.

    Returns:
        An RGB image of ``size`` x ``size``, resampled bicubically from the
        exact (sub-pixel) window.
    """
    window = band_window(box, image.size)
    return image.convert("RGB").resize(
        (size, size), Image.Resampling.BICUBIC, box=window
    )
