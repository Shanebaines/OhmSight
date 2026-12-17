"""Tests for ohmsight.eval.bands: band count, IoU and order on hand-worked crops.

Bands are vertical boxes on a level crop, 10 px wide, ordered along x. The
expected numbers are worked out in the comments.
"""

import math

import numpy as np
import pytest

from ohmsight.eval.bands import ORDER_IOU, evaluate_bands, sequence_matches
from ohmsight.eval.detection import ImageBoxes

B1 = [10, 5, 20, 35]
B2 = [30, 5, 40, 35]
B3 = [50, 5, 60, 35]
B4 = [80, 5, 90, 35]
B1_SHIFTED = [12, 5, 22, 35]  # overlaps B1 by 8 x 30: IoU 240 / 360 = 2/3


def fixture_crops():
    """Four crops, eight labelled bands, nine predictions.

    A: three bands, found exactly (listed out of order: sorting must fix it).
    B: three bands; B1 and B3 found, B2 missed, a false B4 at a low score.
    C: two bands; B1 found 2 px off (IoU 2/3), B2 exactly at a low score,
       and a false B4.
    D: no labelled band and nothing found.

    Ranked at IoU 0.5: 0.93 hit, 0.92 hit, 0.91 hit, 0.81 hit, 0.72 miss,
    0.71 hit, 0.62 hit, 0.52 hit, 0.32 miss. F1 is highest (7/8 precision,
    7/8 recall: 0.875) after 0.52, so the best-F1 threshold is 0.52.
    """
    return [
        ImageBoxes.of([B1, B2, B3], [B3, B1, B2], [0.71, 0.91, 0.81]),
        ImageBoxes.of([B1, B2, B3], [B1, B3, B4], [0.92, 0.62, 0.32]),
        ImageBoxes.of([B1, B2], [B1_SHIFTED, B2, B4], [0.93, 0.52, 0.72]),
        ImageBoxes.of([], [], []),
    ]


def boxes(*rows):
    return np.array(rows, dtype=float).reshape(-1, 4)


# --- Sequences -----------------------------------------------------------------------


def test_sequences_are_compared_after_sorting_along_the_axis():
    assert sequence_matches(boxes(B2, B1, B3), boxes(B1, B3, B2))


def test_sequences_of_different_lengths_never_match():
    assert not sequence_matches(boxes(B1, B2), boxes(B1, B2, B3))
    assert not sequence_matches(boxes(B1), boxes())


def test_a_band_found_in_the_wrong_place_breaks_the_sequence():
    # Same count, but the second band found is B3 where B2 is labelled.
    assert not sequence_matches(boxes(B1, B2), boxes(B1, B3))


def test_each_rank_must_overlap_by_the_order_iou():
    assert ORDER_IOU == 0.5
    assert sequence_matches(boxes(B1, B2), boxes(B1_SHIFTED, B2))  # IoU 2/3
    assert not sequence_matches(boxes(B1, B2), boxes(B1_SHIFTED, B2), iou=0.7)


def test_two_empty_sequences_match():
    assert sequence_matches(boxes(), boxes())


# --- Metrics -------------------------------------------------------------------------


def test_metrics_at_a_given_threshold():
    metrics = evaluate_bands(fixture_crops(), threshold=0.5)
    assert (metrics.crops, metrics.labelled_bands) == (4, 8)
    assert metrics.threshold == 0.5
    # Kept: A 3 of 3, B 2 of 3 (0.32 dropped), C 3 of 2, D 0 of 0.
    assert metrics.count_errors == {-1: 1, 0: 2, 1: 1}
    assert metrics.count_accuracy == 0.5
    # Only A and D have the right sequence.
    assert metrics.order_accuracy == 0.5
    # Best IoU per labelled band: A 1, 1, 1; B 1, 0, 1; C 2/3, 1.
    assert metrics.mean_iou == pytest.approx((6 + 2 / 3) / 8)
    # AP is over every prediction, whatever the threshold.
    assert metrics.detection.predictions == 9


def test_the_default_threshold_is_the_best_f1_one():
    metrics = evaluate_bands(fixture_crops())
    assert metrics.threshold == metrics.detection.threshold == 0.52
    assert metrics.detection.f1 == pytest.approx(0.875)
    assert metrics.count_errors == {-1: 1, 0: 2, 1: 1}  # as at 0.5


def test_the_right_count_with_a_wrong_band_is_not_the_right_order():
    # At 0.6, C keeps B1 (off by 2 px) and the false B4 but loses B2: two
    # bands, as labelled, but the second is in the wrong place.
    metrics = evaluate_bands(fixture_crops(), threshold=0.6)
    assert metrics.count_errors == {-1: 1, 0: 3}
    assert metrics.count_accuracy == 0.75
    assert metrics.order_accuracy == 0.5
    assert metrics.mean_iou == pytest.approx((5 + 2 / 3) / 8)


def test_no_prediction_at_all_scores_zero():
    metrics = evaluate_bands([ImageBoxes.of([B1, B2], [], [])])
    assert metrics.threshold is None
    assert metrics.count_errors == {-2: 1}
    assert (metrics.count_accuracy, metrics.order_accuracy) == (0.0, 0.0)
    assert metrics.mean_iou == 0.0


def test_a_threshold_above_every_score_finds_nothing():
    metrics = evaluate_bands(fixture_crops(), threshold=1.0)
    assert metrics.count_errors == {-3: 2, -2: 1, 0: 1}
    assert metrics.mean_iou == 0.0
    assert metrics.order_accuracy == 0.25  # D only


@pytest.mark.parametrize("bad", [-0.1, 1.5, math.nan, math.inf])
def test_a_threshold_outside_0_to_1_is_refused(bad):
    with pytest.raises(ValueError, match="threshold must be from 0 to 1"):
        evaluate_bands(fixture_crops(), threshold=bad)


def test_crops_without_any_labelled_band_have_no_metrics():
    with pytest.raises(ValueError, match="no labelled boxes"):
        evaluate_bands([ImageBoxes.of([], [B1], [0.9])])
