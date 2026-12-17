"""Color classifier metrics: accuracy, per-color scores, confusions, calibration.

For band crops with a known color, from a classifier's logits and the
temperature fitted on val:

- **accuracy** and **balanced accuracy** (the mean recall over the colors
  present, so a rare color counts as much as brown);
- per color: **precision**, **recall**, how many bands have it (support) and
  how many were called it;
- the **confusion matrix**: row = true color, column = predicted color, in
  ``CLASSES`` order;
- **within-group confusion** for the colors people and cameras mix up
  (``CONFUSABLE``): of the bands of a group, the share called another color
  of the same group;
- **calibration**: expected calibration error and negative log likelihood
  before (temperature 1) and after temperature scaling.

Temperature scaling never changes the top color, so accuracy and the
confusions are the same before and after. Why:
docs/decisions/0017-color-classifier.md.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from ohmsight.color import CLASSES
from ohmsight.color.calibration import (
    ECE_BINS,
    expected_calibration_error,
    nll,
    softmax,
)
from ohmsight.decode.colors import Color

IntArray = npt.NDArray[np.int64]

CONFUSABLE: Final[tuple[tuple[Color, ...], ...]] = (
    (Color.BROWN, Color.RED, Color.ORANGE),
    (Color.GREEN, Color.BLUE, Color.VIOLET),
    (Color.GREY, Color.WHITE),
    (Color.YELLOW, Color.GOLD),
)
"""Groups of colors that are easy to mix up, highlighted in the report."""


def group_name(group: tuple[Color, ...]) -> str:
    """Return a group's name, such as ``brown/red/orange``."""
    return "/".join(group)


@dataclass(frozen=True)
class ColorScores:
    """How one color did.

    Attributes:
        precision: Of the bands called this color, the share that are; None
            if none was.
        recall: Of the bands of this color, the share called it; None if
            there are none.
        support: Bands of this color.
        predicted: Bands called this color.
    """

    precision: float | None
    recall: float | None
    support: int
    predicted: int


@dataclass(frozen=True)
class ColorMetrics:
    """How well a color classifier did on a set of band crops.

    Attributes:
        samples: Band crops evaluated.
        accuracy: Share called the right color.
        balanced_accuracy: Mean recall over the colors present.
        per_color: The scores of each color, in ``CLASSES`` order.
        confusion: Counts, shape (12, 12): row = true, column = predicted.
        group_confusion: For each ``CONFUSABLE`` group with bands, the share
            of its bands called another color of the group.
        temperature: The temperature the calibrated numbers use.
        ece: Expected calibration error at temperature 1.
        ece_calibrated: Expected calibration error at ``temperature``.
        nll: Negative log likelihood at temperature 1.
        nll_calibrated: Negative log likelihood at ``temperature``.
    """

    samples: int
    accuracy: float
    balanced_accuracy: float
    per_color: dict[Color, ColorScores]
    confusion: IntArray
    group_confusion: dict[str, float]
    temperature: float
    ece: float
    ece_calibrated: float
    nll: float
    nll_calibrated: float


def confusion_matrix(labels: npt.ArrayLike, predicted: npt.ArrayLike) -> IntArray:
    """Count (true, predicted) pairs, shape (12, 12), in ``CLASSES`` order.

    Raises:
        ValueError: If the two do not have the same length, or a value is not
            a class number.
    """
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(predicted, dtype=np.int64)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("labels and predictions must be two lists of one length")
    classes = len(CLASSES)
    if len(y) and (
        min(np.min(y), np.min(p)) < 0 or max(np.max(y), np.max(p)) >= classes
    ):
        raise ValueError(f"class numbers must be from 0 to {classes - 1}")
    matrix = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(matrix, (y, p), 1)
    return matrix


def per_color_scores(confusion: IntArray) -> dict[Color, ColorScores]:
    """Return precision, recall and counts of each color from a confusion matrix."""
    scores = {}
    for index, color in enumerate(CLASSES):
        hits = int(confusion[index, index])
        support = int(confusion[index].sum())
        called = int(confusion[:, index].sum())
        scores[color] = ColorScores(
            precision=hits / called if called else None,
            recall=hits / support if support else None,
            support=support,
            predicted=called,
        )
    return scores


def group_confusion(confusion: IntArray) -> dict[str, float]:
    """Return, per ``CONFUSABLE`` group with bands, the within-group mix-up share."""
    shares = {}
    for group in CONFUSABLE:
        rows = [CLASSES.index(color) for color in group]
        block = confusion[np.ix_(rows, rows)]
        total = int(confusion[rows].sum())
        if total:
            shares[group_name(group)] = float(block.sum() - np.trace(block)) / total
    return shares


def evaluate_colors(
    logits: npt.ArrayLike,
    labels: npt.ArrayLike,
    temperature: float = 1.0,
    bins: int = ECE_BINS,
) -> ColorMetrics:
    """Score a color classifier from its logits on labelled band crops.

    Args:
        logits: Shape (n, 12), in ``CLASSES`` order.
        labels: The true class number of each band.
        temperature: The temperature fitted on val, for the calibrated numbers.
        bins: Bins of the calibration error.

    Returns:
        The metrics.

    Raises:
        ValueError: If there is no band, the shapes do not fit, a label is not
            a class number, or the temperature is not a positive number.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    if z.ndim != 2 or z.shape[1] != len(CLASSES) or z.shape[0] == 0:
        raise ValueError(f"logits must have shape (n, {len(CLASSES)}), n >= 1")
    before = softmax(z)
    after = softmax(z, temperature)
    confusion = confusion_matrix(y, before.argmax(axis=1))
    scores = per_color_scores(confusion)
    recalls = [s.recall for s in scores.values() if s.recall is not None]
    return ColorMetrics(
        samples=len(z),
        accuracy=float(np.trace(confusion)) / len(z),
        balanced_accuracy=float(np.mean(recalls)),
        per_color=scores,
        confusion=confusion,
        group_confusion=group_confusion(confusion),
        temperature=float(temperature),
        ece=expected_calibration_error(before, y, bins),
        ece_calibrated=expected_calibration_error(after, y, bins),
        nll=nll(z, y),
        nll_calibrated=nll(z, y, temperature),
    )
