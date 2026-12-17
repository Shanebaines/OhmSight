"""Tests for ohmsight.eval.detection: matching, AP and the operating point.

The expected numbers are worked out by hand in the comments. Recall levels
are multiples of 1/3, so no value falls exactly on one of AP's 101 levels.
"""

import numpy as np
import pytest

from ohmsight.eval.detection import (
    IOU_THRESHOLDS,
    RECALL_LEVELS,
    ImageBoxes,
    average_precision,
    box_iou,
    evaluate,
    match,
    operating_point,
)

BOX = [10, 10, 40, 40]
SHIFTED = [16, 10, 46, 40]  # overlaps BOX by 24 x 30: IoU 720 / 1080 = 2/3


def fixture_images():
    """Five images, three labelled boxes, three predictions.

    a: one box, found exactly (score 0.9).
    b: one box, found with IoU 2/3 (score 0.8): a hit up to IoU 0.65 only.
    c: no box, one false prediction (score 0.7).
    d: one box, missed.
    e: no box, nothing predicted.
    """
    return [
        ImageBoxes.of([BOX], [BOX], [0.9]),
        ImageBoxes.of([BOX], [SHIFTED], [0.8]),
        ImageBoxes.of([], [BOX], [0.7]),
        ImageBoxes.of([BOX], [], []),
        ImageBoxes.of([], [], []),
    ]


def test_thresholds_and_recall_levels_follow_coco():
    assert IOU_THRESHOLDS == (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
    assert len(RECALL_LEVELS) == 101


def test_box_iou():
    first = np.array([BOX, [0, 0, 10, 10]], dtype=float)
    second = np.array([BOX, SHIFTED, [100, 100, 110, 110], [5, 5, 5, 9]], dtype=float)
    expected = [[1, 2 / 3, 0, 0], [0, 0, 0, 0]]
    assert box_iou(first, second) == pytest.approx(np.array(expected))


def test_match_takes_predictions_from_the_highest_score():
    # Both predictions overlap the one box; the higher score gets it.
    image = ImageBoxes.of([BOX], [SHIFTED, BOX], [0.9, 0.5])
    assert match(image, 0.5).tolist() == [True, False]
    # At IoU 0.7 the shifted box is too far off, so the exact one matches.
    assert match(image, 0.7).tolist() == [False, True]


def test_match_gives_each_box_its_best_free_overlap():
    other = [50, 10, 80, 40]
    image = ImageBoxes.of([BOX, other], [BOX, [52, 10, 80, 40], BOX], [0.9, 0.8, 0.7])
    assert match(image, 0.5).tolist() == [True, True, False]


def test_match_without_boxes_or_predictions():
    assert match(ImageBoxes.of([], [BOX], [0.5]), 0.5).tolist() == [False]
    assert match(ImageBoxes.of([BOX], [], []), 0.5).tolist() == []


def test_average_precision_of_a_perfect_ranking_is_one():
    assert average_precision(np.array([0.5, 1.0]), np.array([1.0, 1.0])) == 1.0


def test_average_precision_takes_the_best_precision_beyond_each_recall():
    # Precision 1/2 at recall 1/3 rises to 2/3 at recall 2/3: the levels up
    # to 2/3 (67 of 101) get 2/3, the rest 0.
    recall = np.array([0.0, 1 / 3, 2 / 3])
    precision = np.array([0.0, 0.5, 2 / 3])
    assert average_precision(recall, precision) == pytest.approx(67 / 101 * 2 / 3)
    assert average_precision(np.array([]), np.array([])) == 0.0


def test_evaluate_the_fixture():
    metrics = evaluate(fixture_images())
    assert (metrics.images, metrics.images_without_truth) == (5, 2)
    assert (metrics.truth_boxes, metrics.predictions) == (3, 3)
    # IoU 0.50 to 0.65: hits at 0.9 and 0.8, a false one at 0.7; precision 1
    # up to recall 2/3, so AP = 67/101. IoU 0.70 to 0.95: only the 0.9 hit,
    # precision 1 up to recall 1/3, so AP = 34/101.
    assert metrics.ap_by_iou == pytest.approx([67 / 101] * 4 + [34 / 101] * 6)
    assert metrics.map50 == pytest.approx(67 / 101)
    assert metrics.map50_95 == pytest.approx((4 * 67 + 6 * 34) / 1010)
    # F1 after each prediction: 0.5, 0.8, 0.667; the best keeps scores >= 0.8.
    assert metrics.precision == 1.0
    assert metrics.recall == pytest.approx(2 / 3)
    assert metrics.f1 == pytest.approx(0.8)
    assert metrics.threshold == 0.8
    assert metrics.curve_recall == pytest.approx([1 / 3, 2 / 3, 2 / 3])
    assert metrics.curve_precision == pytest.approx([1, 1, 2 / 3])


def test_equal_scores_are_kept_or_dropped_together():
    # A hit and a false prediction share the score 0.6. Keeping only the hit
    # would give F1 1.0, but no threshold keeps one without the other: the
    # choice is score >= 0.9 (F1 2/3) or >= 0.6 (P 2/3, R 1, F1 0.8).
    images = [
        ImageBoxes.of([BOX], [BOX], [0.6]),
        ImageBoxes.of([], [BOX], [0.6]),
        ImageBoxes.of([BOX], [BOX], [0.9]),
    ]
    metrics = evaluate(images)
    assert metrics.threshold == 0.6
    assert metrics.precision == pytest.approx(2 / 3)
    assert metrics.recall == 1.0
    assert metrics.f1 == pytest.approx(0.8)


def test_no_predictions_give_zero_scores():
    metrics = evaluate([ImageBoxes.of([BOX], [], [])])
    assert (metrics.map50, metrics.map50_95, metrics.precision, metrics.recall) == (
        0,
        0,
        0,
        0,
    )
    assert metrics.threshold is None


def test_only_false_predictions_give_f1_zero():
    metrics = evaluate([ImageBoxes.of([BOX], [[100, 100, 120, 120]], [0.5])])
    assert (metrics.precision, metrics.recall, metrics.f1) == (0, 0, 0)
    assert metrics.threshold == 0.5


def test_evaluate_needs_a_labelled_box():
    with pytest.raises(ValueError, match="no labelled boxes"):
        evaluate([ImageBoxes.of([], [BOX], [0.5])])


def test_boxes_and_scores_must_match():
    with pytest.raises(ValueError, match="2 predicted boxes but 1 scores"):
        ImageBoxes.of([], [BOX, BOX], [0.5])


# --- A fixed operating point ---------------------------------------------------------


def test_operating_point_of_the_fixture_by_hand():
    # Kept at 0.75: a (hit) and b (hit at IoU 2/3 >= 0.5); c's 0.7 is dropped.
    point = operating_point(fixture_images(), 0.75)
    assert (point.true_positives, point.false_positives, point.misses) == (2, 0, 1)
    assert point.negatives_with_detection == 0
    assert point.precision == 1.0
    assert point.recall == pytest.approx(2 / 3)
    assert point.f1 == pytest.approx(0.8)  # 2 * 1 * 2/3 / (5/3)


def test_operating_point_keeps_scores_equal_to_the_threshold():
    # Kept at 0.7: c's false prediction too.
    point = operating_point(fixture_images(), 0.7)
    assert (point.true_positives, point.false_positives, point.misses) == (2, 1, 1)
    assert point.negatives_with_detection == 1
    assert point.precision == pytest.approx(2 / 3)
    assert point.recall == pytest.approx(2 / 3)


def test_operating_point_at_a_stricter_iou():
    point = operating_point(fixture_images(), 0.75, iou=0.75)
    assert (point.true_positives, point.false_positives, point.misses) == (1, 1, 2)
    assert point.iou == 0.75


def test_operating_point_with_nothing_kept_or_labelled():
    nothing_kept = operating_point(fixture_images(), 0.95)
    assert nothing_kept.precision is None
    assert nothing_kept.recall == 0.0
    assert nothing_kept.f1 is None
    no_truth = operating_point([ImageBoxes.of([], [BOX], [0.9])], 0.5)
    assert no_truth.recall is None
    assert no_truth.precision == 0.0
    assert no_truth.f1 is None
    all_wrong = operating_point(
        [ImageBoxes.of([BOX], [[100, 100, 120, 120]], [0.9])], 0.5
    )
    assert all_wrong.f1 == 0.0
