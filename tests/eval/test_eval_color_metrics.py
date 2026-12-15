"""Tests for ohmsight.eval.color on a hand-worked example.

Eight bands. True colors and predictions (by the top logit):

    brown  -> brown     red    -> orange   red    -> red      orange -> orange
    grey   -> white     white  -> white    gold   -> yellow   black  -> black

Right: 5 of 8. Recall: brown 1, red 1/2, orange 1, grey 0, white 1, gold 0,
black 1; balanced accuracy (7 colors present) = 4.5 / 7. Within groups:
brown/red/orange 1 of 4, grey/white 1 of 2, yellow/gold 1 of 1 (the gold
band), green/blue/violet has no band.
"""

import numpy as np
import pytest

from ohmsight.color import CLASSES
from ohmsight.color.calibration import expected_calibration_error, nll, softmax
from ohmsight.decode.colors import Color
from ohmsight.eval.color import (
    CONFUSABLE,
    confusion_matrix,
    evaluate_colors,
    group_name,
)

C = Color
CASES = [
    (C.BROWN, C.BROWN),
    (C.RED, C.ORANGE),
    (C.RED, C.RED),
    (C.ORANGE, C.ORANGE),
    (C.GREY, C.WHITE),
    (C.WHITE, C.WHITE),
    (C.GOLD, C.YELLOW),
    (C.BLACK, C.BLACK),
]


def example():
    labels = np.array([CLASSES.index(true) for true, _ in CASES])
    logits = np.zeros((len(CASES), len(CLASSES)))
    for row, (_, predicted) in enumerate(CASES):
        logits[row, CLASSES.index(predicted)] = 3.0
    return logits, labels


def index(color):
    return CLASSES.index(color)


def test_the_groups_are_the_four_of_the_brief():
    assert [group_name(group) for group in CONFUSABLE] == [
        "brown/red/orange",
        "green/blue/violet",
        "grey/white",
        "yellow/gold",
    ]


def test_metrics_of_the_hand_worked_example():
    logits, labels = example()
    metrics = evaluate_colors(logits, labels, temperature=2.0)
    assert metrics.samples == 8
    assert metrics.accuracy == pytest.approx(5 / 8)
    assert metrics.balanced_accuracy == pytest.approx(4.5 / 7)
    red, orange = metrics.per_color[C.RED], metrics.per_color[C.ORANGE]
    assert (red.precision, red.recall, red.support, red.predicted) == (1.0, 0.5, 2, 1)
    assert (orange.precision, orange.recall) == (0.5, 1.0)
    white, grey = metrics.per_color[C.WHITE], metrics.per_color[C.GREY]
    assert (white.precision, white.recall) == (0.5, 1.0)
    assert (grey.precision, grey.recall, grey.predicted) == (None, 0.0, 0)
    yellow = metrics.per_color[C.YELLOW]
    assert (yellow.precision, yellow.recall, yellow.support) == (0.0, None, 0)
    assert metrics.per_color[C.BLUE] == metrics.per_color[C.GREEN]  # nothing
    assert metrics.group_confusion == {
        "brown/red/orange": pytest.approx(1 / 4),
        "grey/white": pytest.approx(1 / 2),
        "yellow/gold": pytest.approx(1.0),
    }
    assert metrics.confusion[index(C.RED), index(C.ORANGE)] == 1
    assert metrics.confusion.sum() == 8
    assert np.trace(metrics.confusion) == 5


def test_calibration_numbers_before_and_after():
    logits, labels = example()
    metrics = evaluate_colors(logits, labels, temperature=2.0)
    assert metrics.temperature == 2.0
    assert metrics.ece == pytest.approx(
        expected_calibration_error(softmax(logits), labels)
    )
    assert metrics.ece_calibrated == pytest.approx(
        expected_calibration_error(softmax(logits, 2.0), labels)
    )
    assert metrics.nll == pytest.approx(nll(logits, labels))
    assert metrics.nll_calibrated == pytest.approx(nll(logits, labels, 2.0))
    # The temperature never changes the top color.
    assert evaluate_colors(logits, labels).accuracy == metrics.accuracy


def test_the_confusion_matrix_counts_pairs():
    matrix = confusion_matrix([0, 0, 1, 11], [0, 1, 1, 0])
    assert matrix.shape == (12, 12)
    assert (matrix[0, 0], matrix[0, 1], matrix[1, 1], matrix[11, 0]) == (1, 1, 1, 1)
    assert confusion_matrix([], []).sum() == 0


@pytest.mark.parametrize(
    ("labels", "predicted", "message"),
    [
        ([0, 1], [0], "two lists of one length"),
        ([0, 12], [0, 0], "from 0 to 11"),
        ([0, 0], [-1, 0], "from 0 to 11"),
    ],
)
def test_bad_pairs_are_refused(labels, predicted, message):
    with pytest.raises(ValueError, match=message):
        confusion_matrix(labels, predicted)


@pytest.mark.parametrize("logits", [np.zeros((0, 12)), np.zeros((2, 11)), np.zeros(12)])
def test_logits_must_be_one_row_of_12_per_band(logits):
    with pytest.raises(ValueError, match="logits must have shape"):
        evaluate_colors(logits, np.zeros(len(logits), dtype=int))
