"""Cut a detected resistor out of a photo and turn it level.

The detector gives an axis-aligned box around the resistor's body, but the
resistor can lie at any angle inside it. ``level_crop``:

1. Takes the background color: the median CIELAB color of a ring just
   outside the box.
2. Masks the body: inside the box, the pixels clearly unlike the background
   (Otsu's threshold on the color distance), then an opening (erode, then
   dilate) that wipes out thin leads and specks.
3. Finds the axis: the principal axis of the mask (PCA), weighted toward the
   middle of the box, where the resistor is. If the mask is too small, too
   faint or not elongated, the box's longer side is the axis instead.
4. Takes the body's middle from the box, which is tight around the body,
   and its length and width from the box and the angle, or from the mask
   where that is larger (a body much like the background gives a partial
   mask).
5. Cuts out the body plus a margin and turns it so the axis is horizontal.

The crop reads either way: which end holds the first band is left to the
decoder, which tells from the gaps and the colors. ``LevelCrop.transform``
maps points of the crop back to the photo.

All coordinates are in pixels with (0, 0) at the photo's top-left corner and
pixel ``(i, j)`` covering ``[i, i + 1) x [j, j + 1)``, as in YOLO boxes. Pass
the photo as it is shown (after ``ImageOps.exif_transpose``), the one the
detector's box refers to. Why it works this way:
docs/decisions/0016-band-localizer.md.
"""

import math
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageFilter

from ohmsight.train.augment import rgb_to_lab

FloatArray = npt.NDArray[np.float64]
BoxTuple = tuple[float, float, float, float]
"""left, top, right, bottom in pixels."""

RING: Final = 0.25
"""Width of the background ring around the box, as a share of its mean side."""
ANALYSIS_SIZE: Final = 160
"""The box and ring are analysed at most this many pixels across (faster)."""
OPENING: Final = 0.06
"""Size of the opening that removes leads, as a share of the box's longer side."""
MIN_CONTRAST: Final = 5.0
"""Least difference in mean color distance (CIELAB) between the pixels above
and below the threshold: less is noise, not a body."""
MIN_MASK_SHARE: Final = 0.05
"""The mask must cover at least this share of the box."""
MIN_ELONGATION: Final = 1.4
"""Below this, the mask is too round to show a direction."""
CENTER_WEIGHT: Final = 0.5
"""Sigma of the weight toward the box's middle, as a share of its longer side."""
BOX_SOLVE: Final = 0.35
"""The box gives length and width directly while |cos 2 angle| is at least this
(the angle at most about 35 degrees from the box's sides)."""
EXTENT_PERCENTILES: Final = (1.0, 99.0)
"""The body's ends are these percentiles of the mask along and across the axis,
so a few stray pixels do not stretch it."""
MARGIN: Final = (0.06, 0.15)
"""Margin around the body in the crop, per side: share of its length, of its
width. A little background lets the band localizer see where the body ends."""
FILL: Final = (128, 128, 128)
"""Color of crop pixels that fall outside the photo: mid grey, no hue."""


@dataclass(frozen=True)
class Axis:
    """Where a resistor's body lies in a photo.

    Attributes:
        center: x and y of the body's middle, in photo pixels.
        angle: Direction of the long axis, in degrees from the photo's x axis
            toward its y axis (clockwise on screen), above -90 and at most 90.
        length: The body's length along the axis, in pixels.
        width: The body's width across the axis, in pixels.
        source: ``mask`` if found from the body's pixels, ``box`` if the box's
            longer side was taken because the mask showed no direction.
        elongation: Spread along the axis over spread across it; 1 is round.
    """

    center: tuple[float, float]
    angle: float
    length: float
    width: float
    source: Literal["mask", "box"]
    elongation: float


@dataclass(frozen=True)
class CropTransform:
    """The affine map from a level crop to the photo it was cut from.

    Attributes:
        matrix: The 3 x 3 matrix, row by row, that maps a crop point (x, y, 1)
            to the photo.
    """

    matrix: tuple[float, ...]

    def _array(self) -> FloatArray:
        return np.array(self.matrix, dtype=np.float64).reshape(3, 3)

    def to_image(self, points: npt.ArrayLike) -> FloatArray:
        """Map crop points, shape (n, 2), to photo points."""
        m = self._array()
        p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        return np.asarray(p @ m[:2, :2].T + m[:2, 2], dtype=np.float64)

    def to_crop(self, points: npt.ArrayLike) -> FloatArray:
        """Map photo points, shape (n, 2), to crop points."""
        m = np.linalg.inv(self._array())
        p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        return np.asarray(p @ m[:2, :2].T + m[:2, 2], dtype=np.float64)

    def box_to_image(self, box: BoxTuple) -> FloatArray:
        """Map a crop box to the photo: its 4 corners, shape (4, 2).

        The corners go top-left, top-right, bottom-right, bottom-left of the
        crop box; in the photo the box is turned by the crop's angle.
        """
        left, top, right, bottom = box
        corners = [(left, top), (right, top), (right, bottom), (left, bottom)]
        return self.to_image(corners)


@dataclass(frozen=True)
class LevelCrop:
    """A resistor cut out of a photo, its axis horizontal.

    Attributes:
        image: The crop, RGB.
        transform: Maps crop points to the photo.
        axis: Where the body lies in the photo.
        body: x of the body's two ends in the crop, left then right.
    """

    image: Image.Image
    transform: CropTransform
    axis: Axis
    body: tuple[float, float]

    @property
    def body_length(self) -> float:
        """The body's length in crop pixels (the same as in the photo)."""
        return self.body[1] - self.body[0]


def checked_box(box: BoxTuple, size: tuple[int, int]) -> BoxTuple:
    """Return a box clipped to the photo.

    Args:
        box: left, top, right, bottom in pixels.
        size: The photo's width and height.

    Raises:
        ValueError: If a coordinate is not finite or the box has no area
            inside the photo.
    """
    if not all(math.isfinite(value) for value in box):
        raise ValueError(f"box coordinates must be finite numbers, got {box}")
    width, height = size
    left, top = max(box[0], 0.0), max(box[1], 0.0)
    right, bottom = min(box[2], float(width)), min(box[3], float(height))
    if right - left < 1 or bottom - top < 1:
        raise ValueError(
            f"box {box} has less than one pixel of area inside the {width} x"
            f" {height} photo"
        )
    return left, top, right, bottom


def otsu_threshold(values: FloatArray, bins: int = 256) -> float | None:
    """Return Otsu's threshold, which splits values into two tight groups.

    Returns:
        The threshold, or None if all values are (nearly) equal.
    """
    low, high = float(np.min(values)), float(np.max(values))
    if high - low < 1e-9:
        return None
    counts, edges = np.histogram(values, bins=bins, range=(low, high))
    centers = (edges[:-1] + edges[1:]) / 2
    below = np.cumsum(counts)[:-1].astype(np.float64)
    above = counts.sum() - below
    total = float((counts * centers).sum())
    sum_below = np.cumsum(counts * centers)[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_below = sum_below / below
        mean_above = (total - sum_below) / above
        between = below * above * (mean_below - mean_above) ** 2
    between = np.where((below > 0) & (above > 0), between, -1.0)
    return float(edges[int(np.argmax(between)) + 1])


def _box_axis(box: BoxTuple) -> Axis:
    """The fallback: the box's longer side is the axis."""
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    return Axis(
        center=((left + right) / 2, (top + bottom) / 2),
        angle=0.0 if width >= height else 90.0,
        length=max(width, height),
        width=min(width, height),
        source="box",
        elongation=max(width, height) / min(width, height),
    )


def _normalized(angle: float) -> float:
    """Return the same axis direction above -90 and at most 90 degrees."""
    angle = math.fmod(angle, 180.0)
    if angle <= -90.0:
        angle += 180.0
    elif angle > 90.0:
        angle -= 180.0
    return angle


def estimate_axis(image: Image.Image, box: BoxTuple) -> Axis:
    """Find the direction, middle and size of the resistor body in a box.

    Args:
        image: The photo.
        box: The detector's box around the body, in photo pixels.

    Returns:
        The body's axis; from the box itself if the pixels show no direction.

    Raises:
        ValueError: If the box has no area inside the photo.
    """
    box = checked_box(box, image.size)
    left, top, right, bottom = box
    fallback = _box_axis(box)
    ring = RING * ((right - left) + (bottom - top)) / 2
    region = (
        max(0, math.floor(left - ring)),
        max(0, math.floor(top - ring)),
        min(image.width, math.ceil(right + ring)),
        min(image.height, math.ceil(bottom + ring)),
    )
    region_w, region_h = region[2] - region[0], region[3] - region[1]
    scale = min(1.0, ANALYSIS_SIZE / max(region_w, region_h))
    size = (max(1, round(region_w * scale)), max(1, round(region_h * scale)))
    sx, sy = size[0] / region_w, size[1] / region_h
    small = image.convert("RGB").resize(size, Image.Resampling.BOX, box=region)
    lab = rgb_to_lab(np.asarray(small, dtype=np.float64) / 255)
    rows, cols = np.mgrid[0 : size[1], 0 : size[0]]
    px = region[0] + (cols + 0.5) / sx
    py = region[1] + (rows + 0.5) / sy
    inside = (px >= left) & (px <= right) & (py >= top) & (py <= bottom)
    if (~inside).sum() < 8:  # no ring: the box fills the photo
        return fallback
    distance = np.linalg.norm(lab - np.median(lab[~inside], axis=0), axis=-1)
    threshold = otsu_threshold(distance)
    if threshold is None:
        return fallback
    above = distance > threshold
    if distance[above].mean() - distance[~above].mean() < MIN_CONTRAST:
        return fallback
    raw = Image.fromarray((above * 255).astype(np.uint8))
    longer = max((right - left) * sx, (bottom - top) * sy)
    kernel = max(3, 2 * round(OPENING * longer / 2) + 1)
    opened = raw.filter(ImageFilter.MinFilter(kernel)).filter(
        ImageFilter.MaxFilter(kernel)
    )
    mask = (np.asarray(opened) > 127) & inside
    if mask.sum() < max(6, MIN_MASK_SHARE * inside.sum()):
        return fallback

    points = np.stack([px[mask], py[mask]], axis=1)
    middle = np.array([(left + right) / 2, (top + bottom) / 2])
    sigma = CENTER_WEIGHT * max(right - left, bottom - top)
    weights = np.exp(-((points - middle) ** 2).sum(axis=1) / (2 * sigma**2))
    mean = np.average(points, axis=0, weights=weights)
    covariance = np.cov(points.T, aweights=weights)
    values, vectors = np.linalg.eigh(covariance)
    elongation = math.sqrt(values[1] / max(values[0], 1e-12))
    if elongation < MIN_ELONGATION:
        return fallback
    angle = _normalized(math.degrees(math.atan2(vectors[1, 1], vectors[0, 1])))
    direction = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    normal = np.array([-direction[1], direction[0]])
    a_low, a_high = np.percentile((points - mean) @ direction, EXTENT_PERCENTILES)
    c_low, c_high = np.percentile((points - mean) @ normal, EXTENT_PERCENTILES)
    pixel = 1 / min(sx, sy)  # one analysed pixel, in photo pixels
    length, width = box_size(
        (right - left, bottom - top),
        angle,
        float(a_high - a_low + pixel),
        float(c_high - c_low + pixel),
    )
    return Axis(
        center=(float(middle[0]), float(middle[1])),
        angle=angle,
        length=length,
        width=width,
        source="mask",
        elongation=elongation,
    )


def box_size(
    size: tuple[float, float],
    angle: float,
    mask_length: float,
    mask_width: float,
) -> tuple[float, float]:
    """Return the body's length and width from its box, its angle and its mask.

    The box is tight around the body, so a body of length L and width W at
    the angle has a box ``L|cos| + W|sin|`` wide and ``L|sin| + W|cos|`` high.
    Solving that for L and W is reliable unless the angle is near a diagonal;
    there the mask's width is used and L follows from the box. The mask
    alone can miss a body that looks like the background, so the larger of
    each pair is kept: a crop a little too big loses no band.

    Args:
        size: The box's width and height.
        angle: The body's angle, in degrees.
        mask_length: Length measured on the mask.
        mask_width: Width measured on the mask.

    Returns:
        Length and width.
    """
    w, h = size
    c = abs(math.cos(math.radians(angle)))
    s = abs(math.sin(math.radians(angle)))
    cos2 = c * c - s * s
    if abs(cos2) >= BOX_SOLVE:
        length = (w * c - h * s) / cos2
        width = (h * c - w * s) / cos2
    else:
        length = w * c + h * s - mask_width * 2 * c * s
        width = mask_width
    return max(mask_length, length), max(mask_width, width)


def crop_matrix(
    center: tuple[float, float], angle: float, size: tuple[int, int]
) -> FloatArray:
    """Return the matrix from a level crop of ``size`` to the photo.

    The crop's middle lands on ``center`` and its x axis on the direction
    ``angle`` (degrees, clockwise on screen).
    """
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    to_center = np.array([[1.0, 0.0, center[0]], [0.0, 1.0, center[1]], [0, 0, 1]])
    turn = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    from_corner = np.array(
        [[1.0, 0.0, -size[0] / 2], [0.0, 1.0, -size[1] / 2], [0.0, 0.0, 1.0]]
    )
    return np.asarray(to_center @ turn @ from_corner, dtype=np.float64)


def level_crop(image: Image.Image, box: BoxTuple) -> LevelCrop:
    """Cut the resistor in a detector box out of a photo and turn it level.

    Args:
        image: The photo, as shown (EXIF rotation applied).
        box: The detector's box around the body, in photo pixels.

    Returns:
        The level crop, the transform back to the photo, the axis found and
        where the body ends in the crop.

    Raises:
        ValueError: If the box has no area inside the photo.
    """
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    axis = estimate_axis(rgb, box)
    size = (
        max(1, math.ceil(axis.length * (1 + 2 * MARGIN[0]))),
        max(1, math.ceil(axis.width * (1 + 2 * MARGIN[1]))),
    )
    matrix = crop_matrix(axis.center, axis.angle, size)
    crop = rgb.transform(
        size,
        Image.Transform.AFFINE,
        tuple(float(c) for c in matrix[:2].ravel()),
        Image.Resampling.BICUBIC,
        fillcolor=FILL,
    )
    half = axis.length / 2
    return LevelCrop(
        image=crop,
        transform=CropTransform(tuple(float(c) for c in matrix.ravel())),
        axis=axis,
        body=(size[0] / 2 - half, size[0] / 2 + half),
    )
