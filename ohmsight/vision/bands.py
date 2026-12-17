"""The bands found on a level crop, in order along the resistor.

The band localizer finds band boxes on a level crop (``ohmsight.vision.crop``).
``read_bands`` turns them into what the next steps need, in order along the
resistor's axis (the crop's x axis):

- each band's box and center in the crop, and its center in the photo;
- a patch of the band's middle, for the color classifier, and its mean color;
- the gap from the previous band as a share of the body's length, which the
  decoder's orientation prior reads (``ObservedBand.gap_before``): the
  tolerance band is set apart by a wider gap.

The order runs from the crop's left end; the decoder tries both directions.
Why it works this way: docs/decisions/0016-band-localizer.md.
"""

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt
from PIL import Image

from ohmsight.vision.crop import BoxTuple, LevelCrop

FloatArray = npt.NDArray[np.float64]

PATCH: Final = (0.5, 0.6)
"""Share of a band box's width and height, around its center, that the color
patch takes: the middle, away from the edges where the body color bleeds in."""


@dataclass(frozen=True)
class Band:
    """One band, as found on a level crop.

    Attributes:
        box: left, top, right, bottom in crop pixels.
        score: The localizer's confidence, 0 to 1.
        center: x and y of the box's center in the crop.
        image_center: The same point in the photo.
        patch: The middle of the band (``PATCH``), cut from the crop.
        mean_color: Mean R, G and B of the patch, 0 to 255.
        gap_before: Space from the previous band's right edge to this band's
            left edge, divided by the body's length; 0 if the boxes overlap;
            None for the first band.
    """

    box: BoxTuple
    score: float
    center: tuple[float, float]
    image_center: tuple[float, float]
    patch: Image.Image
    mean_color: tuple[float, float, float]
    gap_before: float | None


class BandPredictor(Protocol):
    """Anything that finds band boxes on a level crop, such as a YOLO model."""

    def predict(self, image: Image.Image) -> tuple[FloatArray, FloatArray]:
        """Find bands on a level crop.

        Returns:
            The boxes, shape (n, 4) as left, top, right, bottom in crop
            pixels, and their scores, shape (n,).
        """
        ...  # pragma: no cover


def axis_order(boxes: npt.ArrayLike) -> list[int]:
    """Return the indexes of boxes sorted along the crop's x axis.

    Boxes are sorted by their center's x; equal centers keep their order.
    """
    array = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    centers = (array[:, 0] + array[:, 2]) / 2
    return [int(i) for i in np.argsort(centers, kind="stable")]


def gaps_before(boxes: npt.ArrayLike, body_length: float) -> list[float | None]:
    """Return each band's gap from the previous one, as a share of the body.

    Args:
        boxes: Band boxes, already in order along the axis.
        body_length: The body's length, in the boxes' pixels.

    Returns:
        None for the first band, then for each band its left edge minus the
        previous band's right edge, over ``body_length``, at least 0.

    Raises:
        ValueError: If ``body_length`` is not a positive number.
    """
    if not (math.isfinite(body_length) and body_length > 0):
        raise ValueError(f"body_length must be a positive number, got {body_length}")
    array = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    gaps: list[float | None] = [None] if len(array) else []
    for previous, current in pairwise(array):
        gaps.append(max(0.0, float(current[0] - previous[2])) / body_length)
    return gaps


def band_patch(image: Image.Image, box: BoxTuple) -> Image.Image:
    """Cut the middle of a band box (``PATCH``) out of a crop.

    The patch is at least one pixel and stays inside the crop.
    """
    left, top, right, bottom = box
    cx, cy = (left + right) / 2, (top + bottom) / 2
    half_w = PATCH[0] * (right - left) / 2
    half_h = PATCH[1] * (bottom - top) / 2
    x0 = min(max(0, math.floor(cx - half_w)), image.width - 1)
    y0 = min(max(0, math.floor(cy - half_h)), image.height - 1)
    x1 = max(x0 + 1, min(image.width, math.ceil(cx + half_w)))
    y1 = max(y0 + 1, min(image.height, math.ceil(cy + half_h)))
    return image.crop((x0, y0, x1, y1))


def read_bands(
    crop: LevelCrop,
    boxes: npt.ArrayLike,
    scores: npt.ArrayLike,
    *,
    min_score: float = 0.0,
) -> list[Band]:
    """Turn the localizer's boxes on a level crop into bands in axis order.

    Args:
        crop: The level crop the boxes were found on.
        boxes: Band boxes, shape (n, 4), in crop pixels.
        scores: Their scores, shape (n,).
        min_score: Boxes scoring below this are left out.

    Returns:
        The bands from the crop's left end to its right end.

    Raises:
        ValueError: If boxes and scores differ in number, or the crop's body
            has no length.
    """
    array = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    score_array = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(array) != len(score_array):
        raise ValueError(f"{len(array)} boxes but {len(score_array)} scores")
    keep = score_array >= min_score
    array, score_array = array[keep], score_array[keep]
    order = axis_order(array)
    ordered = array[order]
    gaps = gaps_before(ordered, crop.body_length)
    centers = np.stack(
        [(ordered[:, 0] + ordered[:, 2]) / 2, (ordered[:, 1] + ordered[:, 3]) / 2],
        axis=1,
    )
    in_photo = crop.transform.to_image(centers)
    bands = []
    for n, index in enumerate(order):
        box = (
            float(ordered[n, 0]),
            float(ordered[n, 1]),
            float(ordered[n, 2]),
            float(ordered[n, 3]),
        )
        patch = band_patch(crop.image, box)
        mean = np.asarray(patch.convert("RGB"), dtype=np.float64).mean(axis=(0, 1))
        bands.append(
            Band(
                box=box,
                score=float(score_array[index]),
                center=(float(centers[n, 0]), float(centers[n, 1])),
                image_center=(float(in_photo[n, 0]), float(in_photo[n, 1])),
                patch=patch,
                mean_color=(float(mean[0]), float(mean[1]), float(mean[2])),
                gap_before=gaps[n],
            )
        )
    return bands


def locate_bands(
    crop: LevelCrop, predictor: BandPredictor, *, min_score: float = 0.0
) -> list[Band]:
    """Run a band localizer on a level crop and return its bands in order."""
    boxes, scores = predictor.predict(crop.image)
    return read_bands(crop, boxes, scores, min_score=min_score)
