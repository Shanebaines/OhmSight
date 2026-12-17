"""Tests for ohmsight.color.calibration: softmax, temperature fit, ECE, output."""

import math

import numpy as np
import pytest

from ohmsight.color import CLASSES
from ohmsight.color.calibration import (
    TEMPERATURE_RANGE,
    Calibration,
    calibrate,
    decoder_probabilities,
    expected_calibration_error,
    fit_temperature,
    log_softmax,
    nll,
    softmax,
)
from ohmsight.decode import ObservedBand, decode
from ohmsight.decode.colors import Color


def miscalibrated(samples=4000, overconfidence=3.0, seed=0):
    """Logits of an overconfident classifier, with labels drawn honestly.

    The labels are drawn from softmax(true logits), so those probabilities
    are calibrated by construction; the classifier reports the true logits
    times ``overconfidence``, which makes it too sure.
    """
    rng = np.random.default_rng(seed)
    true_logits = rng.normal(0, 1.5, (samples, len(CLASSES)))
    probabilities = softmax(true_logits)
    labels = np.array([rng.choice(len(CLASSES), p=p) for p in probabilities])
    return true_logits * overconfidence, labels


# --- Probabilities -------------------------------------------------------------------


@pytest.mark.parametrize("temperature", [0.05, 0.5, 1.0, 2.0, 20.0])
def test_probabilities_sum_to_1(temperature):
    rng = np.random.default_rng(1)
    logits = rng.normal(0, 10, (50, len(CLASSES)))
    probabilities = softmax(logits, temperature)
    assert probabilities.shape == logits.shape
    assert probabilities.sum(axis=1) == pytest.approx(np.ones(50))
    assert np.all(probabilities >= 0)


def test_softmax_survives_huge_logits():
    probabilities = softmax([[1000.0, 0.0, -1000.0]])
    assert probabilities[0].tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert np.all(np.isfinite(log_softmax([[1000.0, 0.0, -1000.0]])))


def test_temperature_flattens_or_sharpens_but_keeps_the_order():
    logits = np.array([[2.0, 1.0, 0.0]])
    hot, cold = softmax(logits, 4.0), softmax(logits, 0.25)
    assert hot.max() < softmax(logits).max() < cold.max()
    assert hot.argmax() == cold.argmax() == 0


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_a_bad_temperature_is_refused(bad):
    with pytest.raises(ValueError, match="temperature must be a positive number"):
        softmax([[0.0, 1.0]], bad)


# --- The fit -------------------------------------------------------------------------


def test_temperature_scaling_lowers_ece_on_an_overconfident_classifier():
    logits, labels = miscalibrated()
    calibration = calibrate(logits, labels, fitted_on="synthetic example")
    # The classifier is 3 times too sure, so the fit finds about 3.
    assert calibration.temperature == pytest.approx(3.0, rel=0.1)
    assert calibration.ece_after < calibration.ece_before / 3
    assert calibration.nll_after < calibration.nll_before
    assert calibration.samples == len(labels)
    assert calibration.fitted_on == "synthetic example"
    # The top color never changes, so neither does accuracy.
    assert np.array_equal(
        softmax(logits).argmax(axis=1), calibration.probabilities(logits).argmax(axis=1)
    )


def test_an_underconfident_classifier_gets_a_temperature_below_1():
    logits, labels = miscalibrated(overconfidence=0.5, seed=2)
    assert fit_temperature(logits, labels) == pytest.approx(0.5, rel=0.1)


def test_the_fit_finds_the_lowest_likelihood():
    logits, labels = miscalibrated(samples=500, seed=3)
    best = fit_temperature(logits, labels)
    for other in (best * 0.9, best * 1.1):
        assert nll(logits, labels, best) < nll(logits, labels, other)


def test_a_confident_correct_classifier_is_sharpened_not_flattened():
    # Always right with huge margins: the likelihood keeps falling as T falls.
    # It is computed exactly down to where exp() underflows (11 * exp(-50 / T)
    # near 1e-308, T about 0.07), so the fit gets there, not to a T where the
    # likelihood merely rounds to 0 (above 1).
    logits = np.eye(len(CLASSES)) * 50
    labels = np.arange(len(CLASSES))
    temperature = fit_temperature(logits, labels)
    assert TEMPERATURE_RANGE[0] <= temperature < 0.1
    assert nll(logits, labels) == pytest.approx(11 * math.exp(-50), rel=1e-9)


def test_the_likelihood_matches_log_softmax():
    logits, labels = miscalibrated(samples=200, seed=4)
    for temperature in (0.3, 1.0, 3.0):
        expected = -log_softmax(logits, temperature)[np.arange(200), labels].mean()
        assert nll(logits, labels, temperature) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("logits", "labels", "message"),
    [
        (np.zeros((0, 12)), np.zeros(0, int), "logits must have shape"),
        (np.zeros((3, 1)), np.zeros(3, int), "logits must have shape"),
        (np.zeros((3, 12)), np.zeros(2, int), "labels must have shape"),
        (np.full((1, 12), np.nan), np.zeros(1, int), "logits must be finite"),
        (np.zeros((1, 12)), np.array([12]), "labels must be class numbers"),
        (np.zeros((1, 12)), np.array([0.5]), "labels must be class numbers"),
    ],
)
def test_bad_inputs_are_refused(logits, labels, message):
    with pytest.raises(ValueError, match=message):
        fit_temperature(logits, labels)


# --- Expected calibration error ------------------------------------------------------


def test_ece_of_a_hand_worked_example():
    # Two predictions at confidence 0.9 (one right), two at 0.6 (both right):
    # |0.5 - 0.9| * 2/4 + |1.0 - 0.6| * 2/4 = 0.4.
    probabilities = np.array([[0.9, 0.1], [0.9, 0.1], [0.6, 0.4], [0.4, 0.6]])
    labels = np.array([0, 1, 0, 1])
    assert expected_calibration_error(probabilities, labels) == pytest.approx(0.4)
    # One bin: |3/4 - 0.75| = 0.
    assert expected_calibration_error(probabilities, labels, bins=1) == pytest.approx(
        0.0
    )


def test_a_confidence_on_a_bin_edge_goes_to_the_lower_bin():
    # 0.6 with 5 bins is the top of bin (0.4, 0.6], not the start of the next.
    probabilities = np.array([[0.6, 0.4], [0.8, 0.2]])
    labels = np.array([0, 0])
    assert expected_calibration_error(probabilities, labels, bins=5) == pytest.approx(
        0.5 * 0.4 + 0.5 * 0.2
    )


def test_ece_needs_a_bin():
    with pytest.raises(ValueError, match="bins must be at least 1"):
        expected_calibration_error([[0.5, 0.5]], [0], bins=0)


# --- Records and the decoder ---------------------------------------------------------


def test_a_calibration_is_saved_and_read_back(tmp_path):
    logits, labels = miscalibrated(samples=300)
    calibration = calibrate(logits, labels, fitted_on="val")
    path = tmp_path / "weights" / "temperature.json"
    calibration.save(path)
    assert Calibration.load(path) == calibration


def test_a_file_that_is_not_a_calibration_is_refused(tmp_path):
    path = tmp_path / "temperature.json"
    path.write_text('{"temperature": 2.0}', encoding="utf-8")
    with pytest.raises(ValueError, match="is not a calibration"):
        Calibration.load(path)
    path.write_text(
        '{"temperature": -1, "samples": 1, "fitted_on": "val", "ece_before": 0,'
        ' "ece_after": 0, "nll_before": 0, "nll_after": 0}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="positive number"):
        Calibration.load(path)


def test_calibrated_rows_are_what_the_decoder_takes():
    # Four bands, each mostly one color: yellow, violet, red, gold.
    colors = [Color.YELLOW, Color.VIOLET, Color.RED, Color.GOLD]
    logits = np.full((4, len(CLASSES)), -2.0)
    for row, color in enumerate(colors):
        logits[row, CLASSES.index(color)] = 4.0
    rows = softmax(logits, 1.5)
    bands = [ObservedBand(decoder_probabilities(row)) for row in rows]
    assert set(bands[0].probabilities) == set(Color)
    assert sum(bands[0].probabilities.values()) == pytest.approx(1.0)
    assert decode(bands).text == "4.7 kΩ ±5%"


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ([0.5, 0.5], "expected 12 probabilities"),
        ([-0.1] + [0.1] * 11, "finite and at least 0"),
        ([math.nan] + [0.1] * 11, "finite and at least 0"),
    ],
)
def test_a_bad_row_is_refused(row, message):
    with pytest.raises(ValueError, match=message):
        decoder_probabilities(row)
