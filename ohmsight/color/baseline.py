"""The classical color baseline: CIELAB of the band's central strip, k-NN.

This is the control the CNN classifier is compared with in the report. It
reads the middle of each band crop (``STRIP``: the central quarter of the
width, where only the band is, and the middle 60% of the height, away from
the body's shaded edges) and describes it with four numbers:

- the median CIELAB L, a and b of the strip: its color, robust to a glint or
  a speck of dirt;
- the spread of L (90th minus 10th percentile): how uneven the strip's
  lightness is. Gold and silver are metallic, and their shine makes it high.

A ``KnnBaseline`` scales the four numbers by the training set's mean and
standard deviation, then lets the ``k`` nearest training bands vote, each
weighted by the inverse of its distance. A small pseudo-vote for every
color (``SMOOTHING``) keeps every probability above 0, so the log
probabilities can serve as logits for temperature scaling. Only numpy is
used. ``BaselineClassifier`` puts a fitted baseline in the pipeline in place
of the CNN, for the evaluation's classical-vs-CNN ablation. Why:
docs/decisions/0017-color-classifier.md.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

import numpy as np
import numpy.typing as npt
from PIL import Image

from ohmsight.color import CLASSES
from ohmsight.color.calibration import softmax
from ohmsight.color.crops import SIZE
from ohmsight.color.whitebalance import NO_GAINS, Gains, WhiteBalance, apply_gains
from ohmsight.train.augment import rgb_to_lab

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
UInt8Image = npt.NDArray[np.uint8]

STRIP: Final = (0.25, 0.6)
"""Share of the band crop's width and height that is sampled, centered."""
FEATURES: Final = ("L", "a", "b", "L_spread")
K: Final = 7
"""Neighbors that vote."""
SMOOTHING: Final = 0.1
"""Pseudo-votes every color gets, out of ``k`` real ones."""
_CHUNK: Final = 1024  # query rows per distance matrix, to bound memory


def central_strip(image: npt.ArrayLike) -> UInt8Image:
    """Return the sampled middle of a band crop (see ``STRIP``).

    Raises:
        ValueError: If ``image`` is not an RGB uint8 array.
    """
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            "expected an RGB uint8 image of shape (height, width, 3), got"
            f" {array.dtype} {array.shape}"
        )
    height, width = array.shape[:2]
    keep_w = max(1, round(width * STRIP[0]))
    keep_h = max(1, round(height * STRIP[1]))
    left, top = (width - keep_w) // 2, (height - keep_h) // 2
    return array[top : top + keep_h, left : left + keep_w]


def band_features(image: npt.ArrayLike) -> FloatArray:
    """Return the four features of one band crop (see ``FEATURES``)."""
    lab = rgb_to_lab(central_strip(image).reshape(-1, 3) / 255.0)
    median = np.median(lab, axis=0)
    low, high = np.percentile(lab[:, 0], [10, 90])
    return np.array([median[0], median[1], median[2], high - low], dtype=np.float64)


def features_of(images: Sequence[npt.ArrayLike]) -> FloatArray:
    """Return the features of several band crops, shape (n, 4)."""
    rows = [band_features(image) for image in images]
    return np.array(rows, dtype=np.float64).reshape(-1, len(FEATURES))


@dataclass(eq=False)
class KnnBaseline:
    """k nearest neighbors on scaled CIELAB features.

    Attributes:
        k: Neighbors that vote (fewer if the training set is smaller).
        smoothing: Pseudo-votes for every color.
    """

    k: int = K
    smoothing: float = SMOOTHING
    _train: FloatArray = field(init=False, repr=False)
    _labels: IntArray = field(init=False, repr=False)
    _mean: FloatArray = field(init=False, repr=False)
    _scale: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Check the settings.

        Raises:
            ValueError: If ``k`` is below 1 or ``smoothing`` is not above 0.
        """
        if self.k < 1:
            raise ValueError(f"k must be at least 1, got {self.k}")
        if not self.smoothing > 0:
            raise ValueError(f"smoothing must be above 0, got {self.smoothing}")

    def fit(self, features: npt.ArrayLike, labels: npt.ArrayLike) -> "KnnBaseline":
        """Remember the training bands and how to scale features.

        Args:
            features: Shape (n, 4), from ``features_of``.
            labels: The class number of each row, an index into ``CLASSES``.

        Returns:
            This baseline, fitted.

        Raises:
            ValueError: If there is no row, the shapes do not fit, or a label
                is not a class number.
        """
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels)
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != len(FEATURES):
            raise ValueError(f"features must have shape (n, {len(FEATURES)}), n >= 1")
        if y.shape != (x.shape[0],) or not np.issubdtype(y.dtype, np.integer):
            raise ValueError("labels must be one class number per row")
        if y.min() < 0 or y.max() >= len(CLASSES):
            raise ValueError(f"labels must be from 0 to {len(CLASSES) - 1}")
        self._mean = x.mean(axis=0)
        spread = x.std(axis=0)
        self._scale = np.where(spread > 0, spread, 1.0)
        self._train = (x - self._mean) / self._scale
        self._labels = y.astype(np.int64)
        return self

    def probabilities(self, features: npt.ArrayLike) -> FloatArray:
        """Return the probability of each color, shape (n, 12); rows sum to 1.

        Raises:
            RuntimeError: If the baseline is not fitted yet.
            ValueError: If the features do not have shape (n, 4).
        """
        if not hasattr(self, "_train"):
            raise RuntimeError("fit the baseline before predicting")
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(FEATURES):
            raise ValueError(f"features must have shape (n, {len(FEATURES)})")
        scaled = (x - self._mean) / self._scale
        k = min(self.k, len(self._train))
        out = np.empty((len(x), len(CLASSES)), dtype=np.float64)
        for start in range(0, len(x), _CHUNK):
            part = scaled[start : start + _CHUNK]
            distances = np.sqrt(
                ((part[:, None, :] - self._train[None, :, :]) ** 2).sum(axis=2)
            )
            nearest = np.argsort(distances, axis=1, kind="stable")[:, :k]
            weights = 1.0 / (np.take_along_axis(distances, nearest, axis=1) + 1e-9)
            votes = np.zeros((len(part), len(CLASSES)), dtype=np.float64)
            rows = np.repeat(np.arange(len(part)), k)
            np.add.at(votes, (rows, self._labels[nearest].ravel()), weights.ravel())
            share = votes / votes.sum(axis=1, keepdims=True)
            out[start : start + len(part)] = (k * share + self.smoothing) / (
                k + len(CLASSES) * self.smoothing
            )
        return out

    def logits(self, features: npt.ArrayLike) -> FloatArray:
        """Return log probabilities, used as logits for temperature scaling."""
        return np.log(self.probabilities(features))


@dataclass(frozen=True)
class BaselineClassifier:
    """A fitted ``KnnBaseline`` with the methods of the pipeline's color classifier.

    Each crop is read as in training (``ohmsight.train.color.load_band``):
    resized to ``SIZE`` if needed and, under ``gray_world``, balanced with the
    photo's gains. The probabilities are calibrated with the temperature
    fitted on val.

    Attributes:
        model: The fitted baseline.
        temperature: The temperature fitted on val.
        white_balance: ``none`` or ``gray_world``, as the baseline was fitted.
    """

    model: KnnBaseline
    temperature: float = 1.0
    white_balance: WhiteBalance = "none"

    def logits(
        self, crops: Sequence[Image.Image], gains: Gains = NO_GAINS
    ) -> FloatArray:
        """Return the baseline's log probabilities of band crops, shape (n, 12).

        Args:
            crops: Band crops (``ohmsight.color.crops.cut_band``).
            gains: The photo's gray-world gains; ignored under ``none``.
        """
        images = []
        for crop in crops:
            rgb = crop.convert("RGB")
            if rgb.size != (SIZE, SIZE):
                rgb = rgb.resize((SIZE, SIZE), Image.Resampling.BICUBIC)
            pixels = np.asarray(rgb)
            if self.white_balance == "gray_world":
                pixels = apply_gains(pixels, gains)
            images.append(pixels)
        if not images:
            return np.zeros((0, len(CLASSES)), dtype=np.float64)
        return self.model.logits(features_of(images))

    def probabilities(
        self, crops: Sequence[Image.Image], gains: Gains = NO_GAINS
    ) -> FloatArray:
        """Return calibrated probabilities of band crops: softmax(logits / T)."""
        return softmax(self.logits(crops, gains), self.temperature)
