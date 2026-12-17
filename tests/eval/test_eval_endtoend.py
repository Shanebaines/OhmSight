"""Tests for ohmsight.eval.endtoend on small examples computed by hand."""

from decimal import Decimal

import pytest

from ohmsight.decode.colors import Color
from ohmsight.decode.eseries import ESeries
from ohmsight.eval.endtoend import (
    UNKNOWN,
    Case,
    Outcome,
    Truth,
    aligned_colors,
    breakdown,
    exact_match,
    failure_rank,
    group_by,
    guess_within_one_step,
    outcome,
    series_step,
    summarize,
    truth_from_colors,
    truth_from_value,
    within_one_step,
)


def colors(names):
    return tuple(Color(name) for name in names.split())


FOUR_K7 = truth_from_value(Decimal(4700), Decimal(5), 4)


def case(
    name="p",
    *,
    has_resistor=True,
    labelled=True,
    truth=FOUR_K7,
    found=True,
    on_resistor=True,
    guess=(Decimal(4700), Decimal(5)),
    confident=True,
    confidence=0.9,
    **attributes,
):
    return Case(
        name,
        has_resistor,
        labelled,
        truth,
        found,
        on_resistor,
        guess,
        confident,
        confidence,
        attributes,
    )


# --- Truth ----------------------------------------------------------------------------


def test_truth_from_a_value_has_its_colors():
    assert FOUR_K7.readings == ((Decimal(4700), Decimal(5)),)
    assert FOUR_K7.band_count == 4
    assert FOUR_K7.colors == colors("yellow violet red gold")


def test_six_bands_and_values_without_a_color_code_have_no_colors():
    assert (
        truth_from_value(Decimal(4700), Decimal(1), 6).colors is None
    )  # tempco not labelled
    assert (
        truth_from_value(Decimal(4750), Decimal(5), 4).colors is None
    )  # 3 digits on 4 bands


def test_truth_from_colors_accepts_every_valid_direction():
    one_way = truth_from_colors(colors("yellow violet red gold"))
    assert one_way.readings == (
        (Decimal(4700), Decimal(5)),
    )  # gold cannot start a code
    both_ways = truth_from_colors(colors("brown black black red brown"))
    # Forward 100 x 100 = 10 kΩ; backward brown red black black: 120 x 1 = 120 Ω.
    assert both_ways.readings == (
        (Decimal(10000), Decimal(1)),
        (Decimal(120), Decimal(1)),
    )
    assert both_ways.band_count == 5
    same = truth_from_colors(colors("red red red red"))
    assert same.readings == ((Decimal(2200), Decimal(2)),)


def test_truth_from_colors_refuses_an_invalid_code():
    with pytest.raises(ValueError, match="from either end"):
        truth_from_colors(colors("gold red violet gold"))


# --- Comparing values -----------------------------------------------------------------


def test_exact_match_needs_value_and_tolerance():
    assert exact_match((Decimal(4700), Decimal(5)), FOUR_K7)
    assert exact_match((Decimal("4.7E+3"), Decimal("5.0")), FOUR_K7)
    assert not exact_match((Decimal(4700), Decimal(10)), FOUR_K7)
    assert not exact_match((Decimal(47000), Decimal(5)), FOUR_K7)


@pytest.mark.parametrize(
    ("guess", "ohms", "tolerance", "within"),
    [
        (4700, 4700, 5, True),
        (5100, 4700, 5, True),  # E24: 4.3, 4.7, 5.1
        (4300, 4700, 5, True),
        (5600, 4700, 5, False),
        (47000, 4700, 5, False),
        (5600, 4700, 10, True),  # E12: 3.9, 4.7, 5.6
        (5000, 4700, 5, True),  # rounds to 5.1 kΩ
        (910, 1000, 5, True),  # across a decade: 910 Ω, 1 kΩ
        (10200, 10000, 1, True),  # E96: 10.0, 10.2, 10.5
        (10500, 10000, 1, False),
    ],
)
def test_within_one_step(guess, ohms, tolerance, within):
    assert within_one_step(Decimal(guess), Decimal(ohms), Decimal(tolerance)) is within


def test_series_steps_count_across_decades():
    assert (
        series_step(Decimal(1000), ESeries.E6) - series_step(Decimal(100), ESeries.E6)
        == 6
    )
    assert (
        series_step(Decimal(4700), ESeries.E24)
        - series_step(Decimal(4300), ESeries.E24)
        == 1
    )


def test_a_guess_is_within_one_step_of_either_accepted_reading():
    truth = truth_from_colors(colors("brown black black red brown"))
    assert guess_within_one_step((Decimal(10200), Decimal(1)), truth)
    assert guess_within_one_step((Decimal(121), Decimal(1)), truth)
    assert not guess_within_one_step((Decimal(1000), Decimal(1)), truth)


# --- Outcomes -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, Outcome.RIGHT),
        ({"confident": False}, Outcome.RIGHT_UNSURE),
        ({"guess": (Decimal(4700), Decimal(10))}, Outcome.WRONG),
        (
            {"guess": (Decimal(5100), Decimal(5)), "confident": False},
            Outcome.WRONG_UNSURE,
        ),
        ({"guess": None, "confident": False}, Outcome.NO_VALUE),
        ({"found": False, "guess": None, "on_resistor": None}, Outcome.NO_VALUE),
        ({"on_resistor": False}, Outcome.WRONG_OBJECT),
        ({"truth": None, "labelled": False}, Outcome.UNVERIFIED),
        ({"has_resistor": False, "truth": None}, Outcome.FALSE_ALARM),
        ({"has_resistor": False, "found": False, "guess": None}, Outcome.REJECTED),
        ({"on_resistor": None}, Outcome.RIGHT),  # real-world: no boxes labelled
    ],
)
def test_outcomes(changes, expected):
    assert outcome(case(**changes)) is expected


def test_failures_rank_worst_first():
    cases = {
        "confident wrong 0.6": case(guess=(Decimal(1), Decimal(5)), confidence=0.6),
        "confident wrong 0.9": case(guess=(Decimal(1), Decimal(5)), confidence=0.9),
        "wrong object": case(on_resistor=False),
        "false alarm": case(has_resistor=False),
        "unsure wrong": case(
            guess=(Decimal(1), Decimal(5)), confident=False, confidence=0.4
        ),
        "no value": case(guess=None, confident=False, confidence=None),
    }
    ranked = sorted(cases, key=lambda name: failure_rank(cases[name]))
    assert ranked == [
        "confident wrong 0.9",
        "confident wrong 0.6",
        "wrong object",
        "false alarm",
        "unsure wrong",
        "no value",
    ]
    assert failure_rank(case()) is None
    assert failure_rank(case(has_resistor=False, found=False)) is None


# --- Summaries ------------------------------------------------------------------------


def eight_cases():
    """Six photos with a resistor (five labelled) and two without.

    right, right but unsure, confidently wrong but within one step (5.1 kΩ),
    no value, a confident value on another object, unverified; one false
    alarm and one correct rejection.
    """
    return [
        case("a", lighting="day"),
        case("b", confident=False, confidence=0.4, lighting="day"),
        case("c", guess=(Decimal(5100), Decimal(5)), lighting="warm"),
        case("d", guess=None, confident=False, confidence=None),
        case("e", on_resistor=False, guess=(Decimal(100), Decimal(5))),
        case("f", labelled=False, truth=None, lighting="warm"),
        case("g", has_resistor=False, labelled=False, truth=None),
        case("h", has_resistor=False, labelled=False, truth=None, found=False),
    ]


def test_summary_by_hand():
    summary = summarize(eight_cases())
    assert (summary.photos, summary.with_resistor, summary.without_resistor) == (
        8,
        6,
        2,
    )
    assert summary.verifiable == 5  # a, b, c, d, e
    assert summary.exact == 2  # a, b
    assert summary.within_one_step == 3  # a, b, c
    assert summary.confidently_wrong == 2  # c, e
    assert summary.answered == 4  # a, c, e, f
    assert summary.false_alarms == 1
    assert summary.exact_rate == pytest.approx(2 / 5)
    assert summary.within_one_step_rate == pytest.approx(3 / 5)
    assert summary.confidently_wrong_rate == pytest.approx(2 / 5)
    assert summary.answered_rate == pytest.approx(4 / 6)
    assert summary.false_alarm_rate == pytest.approx(1 / 2)
    assert summary.outcomes[Outcome.RIGHT] == 1
    assert summary.outcomes[Outcome.UNVERIFIED] == 1
    assert sum(summary.outcomes.values()) == 8


def test_an_empty_summary_has_no_rates():
    summary = summarize([])
    assert summary.photos == 0
    assert summary.exact_rate is None
    assert summary.answered_rate is None
    assert summary.false_alarm_rate is None


def test_breakdown_groups_by_attribute_with_unknown_last():
    groups = breakdown(eight_cases(), "lighting")
    assert list(groups) == ["day", "warm", UNKNOWN]
    assert groups["day"].exact == 2
    assert groups["warm"].verifiable == 1  # f is not labelled
    assert groups[UNKNOWN].photos == 4


def test_group_by_a_function():
    groups = group_by(eight_cases(), lambda c: "yes" if c.has_resistor else "no")
    assert {name: len(group) for name, group in groups.items()} == {"no": 2, "yes": 6}


# --- Colors ---------------------------------------------------------------------------


def test_colors_are_aligned_in_the_better_direction():
    truth = colors("yellow violet red gold")
    assert aligned_colors(colors("yellow violet red gold"), truth) == list(
        zip(truth, truth, strict=True)
    )
    backwards = colors("gold red violet yellow")
    assert aligned_colors(backwards, truth) == list(zip(truth, truth, strict=True))
    one_wrong = colors("gold orange violet yellow")
    pairs = aligned_colors(one_wrong, truth)
    assert pairs[2] == (Color.RED, Color.ORANGE)


def test_a_tie_keeps_the_forward_direction_and_counts_must_agree():
    truth = colors("red brown black gold")
    # Forward, red matches; backward (blue brown green red), brown does.
    found = colors("red green brown blue")
    assert aligned_colors(found, truth) == list(zip(truth, found, strict=True))
    assert aligned_colors(colors("red brown black"), truth) == []


def test_truth_is_a_value_object():
    assert Truth(((Decimal(1), Decimal(5)),), 4) == Truth(
        ((Decimal(1), Decimal(5)),), 4, None
    )
