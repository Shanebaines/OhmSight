"""Band localizer metrics: band count, localization and order, per crop.

On each level crop, the localizer's boxes scoring at least a threshold are
sorted along the resistor axis, as at inference
(``ohmsight.vision.bands.axis_order``), and compared with the labelled bands,
sorted the same way:

- **count accuracy**: the share of crops with as many bands found as
  labelled, and how far off the others are (``count_errors``);
- **localization**: COCO-style mAP@50 and mAP@50-95 over all crops (from
  ``ohmsight.eval.detection``, at every threshold), and the mean IoU of each
  labelled band with its best-overlapping band found (0 if none);
- **order accuracy**: the share of crops whose whole sequence is right: as
  many bands as labelled, and the k-th found band overlaps the k-th labelled
  band (IoU at least 0.5) for every k. This is what the color classifier and
  the decoder need.

The threshold is the best-F1 score threshold at IoU 0.5 unless one is given;
on the test split it must come from val. Why:
docs/decisions/0016-band-localizer.md.
"""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ohmsight.eval.detection import (
    DetectionMetrics,
    FloatArray,
    ImageBoxes,
    box_iou,
    evaluate,
)
from ohmsight.vision.bands import axis_order

ORDER_IOU = 0.5
"""A found band and a labelled band of the same rank must overlap this much."""


@dataclass(frozen=True)
class BandMetrics:
    """How well the band localizer did on a set of crops.

    Attributes:
        crops: Crops evaluated.
        labelled_bands: Labelled bands over all crops.
        detection: Precision, recall and AP over all crops, at every score.
        threshold: The score threshold of the count, IoU and order numbers;
            None if nothing was predicted at all.
        count_accuracy: Share of crops with the labelled number of bands.
        count_errors: Bands found minus bands labelled, to number of crops.
        mean_iou: Mean over labelled bands of the best IoU with a band found.
        order_accuracy: Share of crops whose band sequence is right.
    """

    crops: int
    labelled_bands: int
    detection: DetectionMetrics
    threshold: float | None
    count_accuracy: float
    count_errors: dict[int, int]
    mean_iou: float
    order_accuracy: float


def sorted_boxes(boxes: FloatArray) -> FloatArray:
    """Return boxes in order along the crop's x axis, as at inference."""
    return boxes[axis_order(boxes)]


def sequence_matches(
    truth: FloatArray, predicted: FloatArray, iou: float = ORDER_IOU
) -> bool:
    """Tell whether two band sequences agree rank by rank.

    Both are sorted along the axis first. They agree if they have the same
    length and each found band overlaps the labelled band of its rank by at
    least ``iou``.
    """
    if len(truth) != len(predicted):
        return False
    if not len(truth):
        return True
    pairs = box_iou(sorted_boxes(truth), sorted_boxes(predicted))
    return bool(np.all(np.diagonal(pairs) >= iou))


def evaluate_bands(
    crops: Sequence[ImageBoxes], threshold: float | None = None
) -> BandMetrics:
    """Score the band localizer on labelled crops.

    Args:
        crops: Per crop: the labelled bands, the bands found and their scores.
        threshold: The score threshold for count, IoU and order; None takes
            the best-F1 threshold at IoU 0.5 from these crops.

    Returns:
        The metrics.

    Raises:
        ValueError: If no crop has a labelled band, or the threshold is not
            a number from 0 to 1.
    """
    detection = evaluate(crops)
    if threshold is None:
        threshold = detection.threshold
    elif not (math.isfinite(threshold) and 0 <= threshold <= 1):
        raise ValueError(f"threshold must be from 0 to 1, got {threshold}")
    counts: Counter[int] = Counter()
    ious: list[float] = []
    ordered = 0
    for crop in crops:
        kept = (
            crop.predicted[crop.scores >= threshold]
            if threshold is not None
            else crop.predicted[:0]
        )
        counts[len(kept) - len(crop.truth)] += 1
        if len(crop.truth):
            overlaps = box_iou(crop.truth, kept)
            best = overlaps.max(axis=1) if len(kept) else np.zeros(len(crop.truth))
            ious.extend(float(value) for value in best)
        ordered += sequence_matches(crop.truth, kept)
    return BandMetrics(
        crops=len(crops),
        labelled_bands=detection.truth_boxes,
        detection=detection,
        threshold=threshold,
        count_accuracy=counts[0] / len(crops),
        count_errors=dict(sorted(counts.items())),
        mean_iou=float(np.mean(ious)),
        order_accuracy=ordered / len(crops),
    )
