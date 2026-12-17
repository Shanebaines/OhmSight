"""Precision, recall and mean average precision of a one-class box detector.

The definitions follow the COCO benchmark, the usual reference:

- **Matching.** In each image, predictions are taken from the highest score
  down. Each one is matched to the labelled box it overlaps most, among
  those not matched yet, if their intersection over union (IoU) is at least
  the threshold. A matched prediction is a true positive; any other is a
  false positive. A labelled box left unmatched is a miss.
- **Average precision (AP)** at one IoU threshold: all predictions of all
  images are ranked by score, which traces precision against recall. The
  precision at each of the 101 recall levels 0, 0.01, ..., 1 is the best
  precision reached at that recall or beyond; AP is their mean.
- **mAP@50** is the AP at IoU 0.5; **mAP@50-95** the mean of the APs at IoU
  0.50, 0.55, ..., 0.95. With one class, mAP and AP are the same.
- **Precision and recall** are reported at one operating point: the score
  threshold, at IoU 0.5, where F1 (their harmonic mean) is highest. On the
  test split that threshold would be chosen on the test labels, so
  ``operating_point`` gives them at a threshold fixed beforehand instead.

Boxes are ``(left, top, right, bottom)`` in pixels.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

IOU_THRESHOLDS: Final = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
"""IoU thresholds of mAP@50-95: 0.50, 0.55, ..., 0.95."""

RECALL_LEVELS: Final = np.linspace(0, 1, 101)
"""The recall levels at which AP samples precision (COCO's 101 points)."""


@dataclass(frozen=True)
class ImageBoxes:
    """The labelled and the predicted boxes of one image.

    Attributes:
        truth: Labelled boxes, shape (n, 4).
        predicted: Predicted boxes, shape (m, 4).
        scores: The score of each predicted box, shape (m,).
    """

    truth: FloatArray
    predicted: FloatArray
    scores: FloatArray

    @classmethod
    def of(
        cls,
        truth: npt.ArrayLike,
        predicted: npt.ArrayLike,
        scores: npt.ArrayLike,
    ) -> "ImageBoxes":
        """Build from lists or arrays; empty inputs become arrays of shape (0, 4).

        Raises:
            ValueError: If the shapes do not fit together.
        """
        boxes = [
            np.asarray(b, dtype=np.float64).reshape(-1, 4) for b in (truth, predicted)
        ]
        score_array = np.asarray(scores, dtype=np.float64).reshape(-1)
        if len(score_array) != len(boxes[1]):
            raise ValueError(
                f"{len(boxes[1])} predicted boxes but {len(score_array)} scores"
            )
        return cls(boxes[0], boxes[1], score_array)


@dataclass(frozen=True)
class DetectionMetrics:
    """The metrics of a detector on a set of images.

    Attributes:
        images: Number of images.
        images_without_truth: Images with no labelled box (negatives).
        truth_boxes: Labelled boxes in all images.
        predictions: Predicted boxes in all images.
        map50: Average precision at IoU 0.5.
        map50_95: Mean of the average precisions at ``IOU_THRESHOLDS``.
        ap_by_iou: Average precision at each threshold of ``IOU_THRESHOLDS``.
        precision: Precision at the operating point (IoU 0.5).
        recall: Recall at the operating point (IoU 0.5).
        f1: F1 at the operating point.
        threshold: Lowest score kept at the operating point; None when there
            are no predictions.
        curve_recall: Recall after each prediction, best score first (IoU 0.5).
        curve_precision: Precision after each prediction (IoU 0.5).
    """

    images: int
    images_without_truth: int
    truth_boxes: int
    predictions: int
    map50: float
    map50_95: float
    ap_by_iou: tuple[float, ...]
    precision: float
    recall: float
    f1: float
    threshold: float | None
    curve_recall: FloatArray
    curve_precision: FloatArray


def box_iou(first: FloatArray, second: FloatArray) -> FloatArray:
    """Return the IoU of every box in ``first`` with every box in ``second``.

    Args:
        first: Boxes, shape (n, 4).
        second: Boxes, shape (m, 4).

    Returns:
        Shape (n, m). A box with no area has IoU 0 with everything.
    """
    left = np.maximum(first[:, None, 0], second[None, :, 0])
    top = np.maximum(first[:, None, 1], second[None, :, 1])
    right = np.minimum(first[:, None, 2], second[None, :, 2])
    bottom = np.minimum(first[:, None, 3], second[None, :, 3])
    overlap = np.clip(right - left, 0, None) * np.clip(bottom - top, 0, None)

    def area(boxes: FloatArray) -> FloatArray:
        widths = np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
        return np.asarray(widths * np.clip(boxes[:, 3] - boxes[:, 1], 0, None))

    union = area(first)[:, None] + area(second)[None, :] - overlap
    iou = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
    return np.asarray(iou, dtype=np.float64)


def match(image: ImageBoxes, threshold: float) -> BoolArray:
    """Tell which predictions of one image are true positives at an IoU threshold.

    Returns:
        One flag per prediction, in the order of ``image.predicted``.
    """
    hits = np.zeros(len(image.predicted), dtype=bool)
    if not len(image.truth) or not len(image.predicted):
        return hits
    overlaps = box_iou(image.predicted, image.truth)
    taken = np.zeros(len(image.truth), dtype=bool)
    for index in np.argsort(-image.scores, kind="stable"):
        candidates = np.where(taken, -1.0, overlaps[index])
        best = int(np.argmax(candidates))
        if candidates[best] >= threshold:
            hits[index] = True
            taken[best] = True
    return hits


def _ranked(
    images: Sequence[ImageBoxes], threshold: float
) -> tuple[FloatArray, BoolArray]:
    """Return every prediction's score and hit flag, best score first."""
    scores = np.concatenate([image.scores for image in images])
    hits = np.concatenate([match(image, threshold) for image in images])
    order = np.argsort(-scores, kind="stable")
    return scores[order], hits[order]


def _curve(hits: BoolArray, truth_boxes: int) -> tuple[FloatArray, FloatArray]:
    """Return recall and precision after each ranked prediction."""
    true_positives = np.cumsum(hits)
    ranks = np.arange(1, len(hits) + 1)
    return true_positives / truth_boxes, true_positives / ranks


def average_precision(recall: FloatArray, precision: FloatArray) -> float:
    """Return the 101-point interpolated average precision of a ranked curve.

    Args:
        recall: Recall after each ranked prediction, never decreasing.
        precision: Precision after each ranked prediction.

    Returns:
        The mean, over ``RECALL_LEVELS``, of the best precision at that
        recall or beyond (0 where the recall is never reached).
    """
    if not len(recall):
        return 0.0
    best_after = np.maximum.accumulate(precision[::-1])[::-1]
    index = np.searchsorted(recall, RECALL_LEVELS, side="left")
    reached = index < len(recall)
    sampled = np.where(reached, best_after[np.minimum(index, len(recall) - 1)], 0.0)
    return float(np.mean(sampled))


def evaluate(images: Sequence[ImageBoxes]) -> DetectionMetrics:
    """Compute the metrics of a detector over a set of images.

    Args:
        images: The labelled and predicted boxes of each image.

    Returns:
        The metrics.

    Raises:
        ValueError: If no image has a labelled box: recall and AP are then
            undefined.
    """
    truth_boxes = sum(len(image.truth) for image in images)
    if not truth_boxes:
        raise ValueError("no labelled boxes: recall and AP are undefined")
    ap_by_iou = []
    for iou in IOU_THRESHOLDS:
        _, hits = _ranked(images, iou)
        ap_by_iou.append(average_precision(*_curve(hits, truth_boxes)))
    scores, hits = _ranked(images, IOU_THRESHOLDS[0])
    recall, precision = _curve(hits, truth_boxes)
    precision_out = recall_out = f1 = 0.0
    threshold: float | None = None
    if len(scores):
        f1s = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(recall),
            where=precision + recall > 0,
        )
        # Every prediction with the chosen score is kept, so the point is
        # taken after the last of any equal scores.
        last_of_score = np.append(scores[1:] != scores[:-1], True)
        best = int(np.argmax(np.where(last_of_score, f1s, -1.0)))
        precision_out, recall_out, f1 = (
            float(precision[best]),
            float(recall[best]),
            float(f1s[best]),
        )
        threshold = float(scores[best])
    return DetectionMetrics(
        images=len(images),
        images_without_truth=sum(not len(image.truth) for image in images),
        truth_boxes=truth_boxes,
        predictions=len(scores),
        map50=ap_by_iou[0],
        map50_95=float(np.mean(ap_by_iou)),
        ap_by_iou=tuple(ap_by_iou),
        precision=precision_out,
        recall=recall_out,
        f1=f1,
        threshold=threshold,
        curve_recall=recall,
        curve_precision=precision,
    )


@dataclass(frozen=True)
class OperatingPoint:
    """Precision and recall at a score threshold fixed beforehand.

    Attributes:
        threshold: Predictions scoring at least this are kept.
        iou: A kept prediction is a true positive if it matches a labelled box
            at this IoU (``match``).
        true_positives: Kept predictions that match a labelled box.
        false_positives: Kept predictions that do not.
        misses: Labelled boxes no kept prediction matches.
        negatives_with_detection: Images without a labelled box that have a
            kept prediction.
        precision: None if nothing is kept.
        recall: None if there is no labelled box.
        f1: None if precision or recall is None.
    """

    threshold: float
    iou: float
    true_positives: int
    false_positives: int
    misses: int
    negatives_with_detection: int
    precision: float | None
    recall: float | None
    f1: float | None


def operating_point(
    images: Sequence[ImageBoxes], threshold: float, iou: float = IOU_THRESHOLDS[0]
) -> OperatingPoint:
    """Count hits, false positives and misses at a fixed score threshold.

    Args:
        images: The labelled and predicted boxes of each image.
        threshold: Keep predictions scoring at least this.
        iou: The IoU a hit needs.

    Returns:
        The counts, precision, recall and F1.
    """
    hits = false_positives = truth_boxes = negatives = 0
    for image in images:
        keep = image.scores >= threshold
        kept = ImageBoxes(image.truth, image.predicted[keep], image.scores[keep])
        matched = int(match(kept, iou).sum())
        hits += matched
        false_positives += int(keep.sum()) - matched
        truth_boxes += len(image.truth)
        negatives += not len(image.truth) and bool(keep.any())
    kept_total = hits + false_positives
    precision = hits / kept_total if kept_total else None
    recall = hits / truth_boxes if truth_boxes else None
    f1 = None
    if precision is not None and recall is not None:
        total = precision + recall
        f1 = 2 * precision * recall / total if total else 0.0
    return OperatingPoint(
        threshold=threshold,
        iou=iou,
        true_positives=hits,
        false_positives=false_positives,
        misses=truth_boxes - hits,
        negatives_with_detection=negatives,
        precision=precision,
        recall=recall,
        f1=f1,
    )
