"""Tests for ohmsight.smoothing: the weighted vote and the lock."""

from dataclasses import FrozenInstanceError

import pytest

from ohmsight.decode import Color, decode
from ohmsight.pipeline import Confidence, Failure, PipelineResult
from ohmsight.smoothing import (
    LOCK_AFTER,
    WINDOW,
    Reading,
    Smoothed,
    Smoothing,
    smooth,
)

A, B = "4.7 kΩ ±5%", "47 kΩ ±5%"


def stream(readings, settings=None):
    """Feed readings to a new stream; return every state, in order."""
    states, state = [], Smoothed()
    for reading in readings:
        state = smooth(state, reading, settings)
        states.append(state)
    return states


def test_the_defaults_are_a_window_of_12_and_a_lock_after_8():
    assert (WINDOW, LOCK_AFTER) == (12, 8)
    assert Smoothing() == Smoothing(window=12, lock_after=8)


def test_a_new_stream_shows_nothing():
    assert Smoothed() == Smoothed((), 0, None, 0.0, 0, False)


def test_the_first_reading_is_shown():
    state = smooth(Smoothed(), Reading(A, 0.8))
    assert state.value == A
    assert state.support == pytest.approx(0.8)
    assert state.votes == 1
    assert state.streak == 1
    assert not state.locked


def test_votes_weigh_by_confidence():
    *_, state = stream([Reading(A, 0.3), Reading(A, 0.3), Reading(B, 0.9)])
    assert state.value == B  # 0.9 against 0.6
    assert state.support == pytest.approx(0.9 / 3)
    assert state.votes == 1


def test_equal_weights_go_to_the_latest_reading():
    *_, state = stream([Reading(A, 0.5), Reading(B, 0.5)])
    assert state.value == B
    *_, state = stream([Reading(B, 0.5), Reading(A, 0.5)])
    assert state.value == A


def test_old_readings_leave_the_window():
    settings = Smoothing(window=3, lock_after=8)
    states = stream([Reading(A)] * 3 + [Reading(B)] * 2, settings)
    assert [s.value for s in states] == [A, A, A, A, B]
    assert states[-1].recent == (Reading(A), Reading(B), Reading(B))
    assert states[-1].votes == 2


def test_frames_without_a_value_take_their_place_and_vote_for_nothing():
    settings = Smoothing(window=3, lock_after=8)
    states = stream([Reading(A), Reading(None, 0.0), Reading(None, 0.0)], settings)
    assert states[-1].value == A
    assert states[-1].support == pytest.approx(1 / 3)
    assert states[-1].streak == 0
    state = smooth(states[-1], Reading(None, 0.0), settings)
    assert state == Smoothed(state.recent, 0)  # nothing left to show
    assert state.value is None


def test_readings_without_weight_do_not_win():
    state = smooth(Smoothed(), Reading(A, 0.0))
    assert state.value is None
    assert state.support == 0.0
    assert state.streak == 1


def test_the_same_value_k_times_in_a_row_locks():
    settings = Smoothing(window=12, lock_after=3)
    states = stream([Reading(A)] * 3 + [Reading(B), Reading(None, 0.0)], settings)
    assert [s.locked for s in states] == [False, False, True, False, False]
    assert [s.streak for s in states] == [1, 2, 3, 1, 0]


def test_the_lock_needs_readings_in_a_row():
    readings = [Reading(A), Reading(A), Reading(None, 0.0), Reading(A), Reading(A)]
    states = stream(readings, Smoothing(lock_after=3))
    assert not any(s.locked for s in states)


def test_a_locked_value_is_shown_even_if_the_weights_favor_another():
    readings = [Reading(B, 1.0)] * 3 + [Reading(A, 0.1)] * 2
    state = stream(readings, Smoothing(window=5, lock_after=2))[-1]
    assert state.locked
    assert state.value == A
    assert state.support == pytest.approx(0.2 / 5)
    assert state.votes == 2


def test_a_run_can_lock_beyond_the_window():
    state = stream([Reading(A)] * 4, Smoothing(window=2, lock_after=4))[-1]
    assert state.locked
    assert len(state.recent) == 2


def test_a_flickering_stream_settles_and_locks_with_the_defaults():
    readings = [Reading(A, 0.9)] * 3 + [Reading(B, 0.6)] + [Reading(A, 0.9)] * 8
    states = stream(readings)
    assert all(s.value == A for s in states)
    assert [s.locked for s in states].index(True) == 11  # the 8th A in a row
    assert states[-1].votes == 11


def test_smoothing_changes_nothing_and_repeats_itself():
    state = stream([Reading(A), Reading(B)])[-1]
    first = smooth(state, Reading(A, 0.7))
    assert smooth(state, Reading(A, 0.7)) == first
    assert state == stream([Reading(A), Reading(B)])[-1]
    with pytest.raises(FrozenInstanceError):
        state.value = B


@pytest.mark.parametrize("confidence", [-0.1, 1.1, float("nan")])
def test_a_confidence_must_be_from_0_to_1(confidence):
    with pytest.raises(ValueError, match="confidence must be from 0 to 1"):
        Reading(A, confidence)


@pytest.mark.parametrize(
    ("changes", "name"),
    [
        ({"window": 0}, "window"),
        ({"lock_after": 0}, "lock_after"),
        ({"window": 1.5}, "window"),
        ({"lock_after": True}, "lock_after"),
    ],
)
def test_settings_must_be_positive_whole_numbers(changes, name):
    with pytest.raises(ValueError, match=f"{name} must be a positive whole number"):
        Smoothing(**changes)


def decoded():
    return decode(
        [{Color.YELLOW: 1}, {Color.VIOLET: 1}, {Color.RED: 1}, {Color.GOLD: 1}]
    )


def test_a_read_result_votes_with_its_overall_confidence():
    result = PipelineResult(
        None, A, (10, 10), decoded=decoded(), confidence=Confidence(0.8, 0.9, 0.9, 0.7)
    )
    assert Reading.of(result) == Reading(A, 0.8)


def test_a_low_confidence_result_still_votes_with_its_low_weight():
    result = PipelineResult(
        Failure.LOW_CONFIDENCE,
        "low confidence",
        (10, 10),
        decoded=decoded(),
        confidence=Confidence(0.3, 0.5, 0.5, 0.2),
    )
    assert Reading.of(result) == Reading(A, 0.3)


def test_a_result_without_a_value_gives_no_reading():
    result = PipelineResult(Failure.NO_RESISTOR, "no resistor found", (10, 10))
    assert Reading.of(result) == Reading(None, 0.0)
