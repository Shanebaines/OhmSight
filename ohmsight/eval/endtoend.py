"""End-to-end metrics: did the pipeline read the resistor's value?

Each evaluated photo is a ``Case``: what is labelled in it, and what the
pipeline made of it. ``outcome`` sorts it into one ``Outcome``:

- a photo **without** a resistor is ``REJECTED`` if the pipeline found none,
  else a ``FALSE_ALARM``;
- in a photo **with** a resistor, reading a box that is not a labelled
  resistor is ``WRONG_OBJECT``, and giving no value (no box, too small, too
  few bands, ...) is ``NO_VALUE``;
- otherwise the pipeline's best guess is checked against the truth: ``RIGHT``
  or ``WRONG`` for a value given with enough confidence, ``RIGHT_UNSURE`` or
  ``WRONG_UNSURE`` for a ``low confidence`` best guess, and ``UNVERIFIED``
  when the resistor's value is not labelled.

``summarize`` counts a set of cases. Its rates:

- **exact match**: of the *verifiable* photos (a resistor whose value is
  labelled), the share whose best guess has the right value **and**
  tolerance (``exact_match``);
- **within one E-series step**: the share whose best guess is the true value
  or a neighbor of it in the E series of the true tolerance
  (``within_one_step``; the tolerance is not compared);
- **confidently wrong**: the share of verifiable photos given a wrong value
  with enough confidence: the most harmful error;
- **answered**: of the photos with a resistor, the share given a value with
  enough confidence, right or not;
- **false alarms**: of the photos without a resistor, the share where the
  pipeline read a box.

A best guess flagged ``low confidence`` counts in exact match and within one
step: the app shows it, with a warning. Why: docs/decisions/0021-evaluation.md.
"""

import bisect
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from functools import cache
from types import MappingProxyType
from typing import Final

from ohmsight.decode.colors import Color
from ohmsight.decode.eseries import (
    ESeries,
    nearest_standard,
    series_for_tolerance,
    standard_values,
)
from ohmsight.decode.value import InvalidBandsError, bands_to_value, values_to_bands

Reading = tuple[Decimal, Decimal]
"""A value and its tolerance: ohms and percent."""

UNKNOWN: Final = "unknown"
"""The group of cases that lack an attribute in a breakdown."""

DECADES: Final = range(-3, 13)
"""Decades the E-series steps cover: 1 mΩ to 10 TΩ, beyond any color code."""


class Outcome(StrEnum):
    """What happened to one photo."""

    RIGHT = "right"
    RIGHT_UNSURE = "right, low confidence"
    UNVERIFIED = "value not labelled"
    REJECTED = "no resistor, none found"
    WRONG_UNSURE = "wrong, low confidence"
    NO_VALUE = "no value"
    WRONG_OBJECT = "read something else"
    FALSE_ALARM = "false alarm"
    WRONG = "wrong"


SEVERITY: Final = (
    Outcome.WRONG,
    Outcome.WRONG_OBJECT,
    Outcome.FALSE_ALARM,
    Outcome.WRONG_UNSURE,
    Outcome.NO_VALUE,
)
"""The failures, worst first: a wrong value given with confidence misleads
the user most; no value at all misleads nobody."""


@dataclass(frozen=True)
class Truth:
    """What the resistor read is.

    Attributes:
        readings: The accepted readings. One, or two when the labels give
            the band colors but not the reading direction and both directions
            are valid color codes with different values.
        band_count: Its number of bands.
        colors: Its band colors, from either end; None if not known (a
            6-band resistor's tempco is not labelled).
    """

    readings: tuple[Reading, ...]
    band_count: int
    colors: tuple[Color, ...] | None = None


def truth_from_value(ohms: Decimal, tolerance: Decimal, band_count: int) -> Truth:
    """Return the truth of a resistor labelled by value (``labels.csv``).

    The colors follow from the value, except for 6 bands: the tempco is not
    labelled.
    """
    colors: tuple[Color, ...] | None = None
    if band_count < 6:
        try:
            colors = values_to_bands(ohms, tolerance, band_count)
        except ValueError:
            colors = None
    return Truth(((ohms, tolerance),), band_count, colors)


def truth_from_colors(colors: Sequence[Color]) -> Truth:
    """Return the truth of a resistor labelled by its colors, from either end.

    Both reading directions that are valid color codes are accepted.

    Raises:
        ValueError: If neither direction is a valid color code.
    """
    readings: list[Reading] = []
    for ordered in (tuple(colors), tuple(colors)[::-1]):
        try:
            value = bands_to_value(ordered)
        except InvalidBandsError:
            continue
        reading = (value.ohms, value.tolerance)
        if reading not in readings:
            readings.append(reading)
    if not readings:
        names = " ".join(colors)
        raise ValueError(f"{names} is not a valid color code from either end")
    return Truth(tuple(readings), len(colors), tuple(colors))


@dataclass(frozen=True)
class Case:
    """One photo: its labels and what the pipeline made of it.

    Attributes:
        name: The photo's id or file name.
        has_resistor: A resistor is labelled in the photo.
        labelled: The value of the photo's resistors is labelled, so the
            photo counts in exact match even when no value was read.
        truth: The truth of the resistor read; None if it is not labelled
            or no labelled resistor was read.
        found: The pipeline read a box.
        on_resistor: The box read overlaps a labelled resistor box; None if
            boxes are not labelled (real-world photos) or nothing was read.
        guess: The pipeline's best guess; None if it gave no value.
        confident: The best guess was given with enough confidence.
        confidence: The overall confidence of the best guess.
        attributes: What the breakdowns group by, such as ``lighting``.
    """

    name: str
    has_resistor: bool
    labelled: bool
    truth: Truth | None
    found: bool
    on_resistor: bool | None
    guess: Reading | None
    confident: bool
    confidence: float | None = None
    attributes: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def verifiable(self) -> bool:
        """A resistor whose value is labelled: the photo counts in exact match."""
        return self.has_resistor and self.labelled


def exact_match(guess: Reading, truth: Truth) -> bool:
    """Tell whether a reading has a true value and tolerance."""
    return any(
        guess[0] == ohms and guess[1] == tolerance for ohms, tolerance in truth.readings
    )


@cache
def _series_values(series: ESeries) -> tuple[Decimal, ...]:
    return tuple(standard_values(series, DECADES))


def series_step(ohms: Decimal, series: ESeries) -> int:
    """Return the index of the series value nearest ``ohms`` (log scale)."""
    values = _series_values(series)
    return bisect.bisect_left(values, nearest_standard(ohms, series))


def within_one_step(guess: Decimal, ohms: Decimal, tolerance: Decimal) -> bool:
    """Tell whether ``guess`` is ``ohms`` or a neighbor of it in its E series.

    The series is the one ``tolerance`` implies (E6 for ±20% to E96 for
    ±1% and finer: ``series_for_tolerance``). Both values are rounded to
    that series first, on a log scale: in E24, the steps around 4.7 kΩ are
    4.3 kΩ and 5.1 kΩ.
    """
    series = series_for_tolerance(tolerance)
    return abs(series_step(guess, series) - series_step(ohms, series)) <= 1


def guess_within_one_step(guess: Reading, truth: Truth) -> bool:
    """Tell whether a reading's value is within one step of a true reading."""
    return any(
        within_one_step(guess[0], ohms, tolerance) for ohms, tolerance in truth.readings
    )


def outcome(case: Case) -> Outcome:
    """Sort one case into its ``Outcome``."""
    if not case.has_resistor:
        return Outcome.FALSE_ALARM if case.found else Outcome.REJECTED
    if case.found and case.on_resistor is False:
        return Outcome.WRONG_OBJECT
    if case.guess is None:
        return Outcome.NO_VALUE
    if case.truth is None:
        return Outcome.UNVERIFIED
    right = exact_match(case.guess, case.truth)
    if case.confident:
        return Outcome.RIGHT if right else Outcome.WRONG
    return Outcome.RIGHT_UNSURE if right else Outcome.WRONG_UNSURE


def failure_rank(case: Case) -> tuple[int, int, float] | None:
    """Return a sort key that puts the worst failures first; None if not one.

    Failures sort by ``SEVERITY``, then values given with enough confidence
    before low-confidence ones, then by higher overall confidence.
    """
    kind = outcome(case)
    if kind not in SEVERITY:
        return None
    return (SEVERITY.index(kind), not case.confident, -(case.confidence or 0.0))


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


@dataclass(frozen=True)
class Summary:
    """Counts and rates over a set of cases (see the module docstring).

    Attributes:
        photos: Cases.
        with_resistor: Cases with a labelled resistor.
        without_resistor: Cases without one.
        verifiable: Cases with a resistor whose value is labelled.
        outcomes: Cases per ``Outcome``.
        exact: Verifiable cases whose best guess is right.
        within_one_step: Verifiable cases whose best guess is within one
            E-series step.
        answered: Cases with a resistor given a value with enough confidence.
        confidently_wrong: Verifiable cases given a wrong value with enough
            confidence, the wrong object's included.
        false_alarms: Cases without a resistor where a box was read.
    """

    photos: int
    with_resistor: int
    without_resistor: int
    verifiable: int
    outcomes: Mapping[Outcome, int]
    exact: int
    within_one_step: int
    answered: int
    confidently_wrong: int
    false_alarms: int

    @property
    def exact_rate(self) -> float | None:
        """Exact match: ``exact`` / ``verifiable``."""
        return _rate(self.exact, self.verifiable)

    @property
    def within_one_step_rate(self) -> float | None:
        """``within_one_step`` / ``verifiable``."""
        return _rate(self.within_one_step, self.verifiable)

    @property
    def answered_rate(self) -> float | None:
        """``answered`` / ``with_resistor``."""
        return _rate(self.answered, self.with_resistor)

    @property
    def confidently_wrong_rate(self) -> float | None:
        """``confidently_wrong`` / ``verifiable``."""
        return _rate(self.confidently_wrong, self.verifiable)

    @property
    def false_alarm_rate(self) -> float | None:
        """``false_alarms`` / ``without_resistor``."""
        return _rate(self.false_alarms, self.without_resistor)


def summarize(cases: Iterable[Case]) -> Summary:
    """Count outcomes and the numbers behind each rate."""
    listed = list(cases)
    outcomes = Counter(outcome(case) for case in listed)
    verifiable = [case for case in listed if case.verifiable]
    exact = within = wrong = 0
    for case in verifiable:
        kind = outcome(case)
        if case.guess is not None and case.truth is not None:
            exact += kind in (Outcome.RIGHT, Outcome.RIGHT_UNSURE)
            within += guess_within_one_step(case.guess, case.truth)
        wrong += case.confident and kind in (Outcome.WRONG, Outcome.WRONG_OBJECT)
    return Summary(
        photos=len(listed),
        with_resistor=sum(case.has_resistor for case in listed),
        without_resistor=sum(not case.has_resistor for case in listed),
        verifiable=len(verifiable),
        outcomes=MappingProxyType({kind: outcomes[kind] for kind in Outcome}),
        exact=exact,
        within_one_step=within,
        answered=sum(case.has_resistor and case.confident for case in listed),
        confidently_wrong=wrong,
        false_alarms=outcomes[Outcome.FALSE_ALARM],
    )


def group_by(
    cases: Iterable[Case], key: str | Callable[[Case], str]
) -> dict[str, list[Case]]:
    """Group cases by an attribute name (``UNKNOWN`` if missing) or a function.

    Returns:
        The groups, sorted by name, ``UNKNOWN`` last.
    """
    groups: dict[str, list[Case]] = {}
    for case in cases:
        name = key(case) if callable(key) else case.attributes.get(key, UNKNOWN)
        groups.setdefault(name, []).append(case)
    return dict(sorted(groups.items(), key=lambda item: (item[0] == UNKNOWN, item[0])))


def breakdown(
    cases: Iterable[Case], key: str | Callable[[Case], str]
) -> dict[str, Summary]:
    """Summarize each group of ``group_by``."""
    return {name: summarize(group) for name, group in group_by(cases, key).items()}


def aligned_colors(
    found: Sequence[Color], truth: Sequence[Color]
) -> list[tuple[Color, Color]]:
    """Pair each true band color with the color found for it.

    The bands found may run from either end, so the direction with more
    matching colors is taken; forward on a tie. This can flatter the color
    classifier on a resistor read backwards, never hurt it.

    Returns:
        (true, found) pairs, one per band; empty if the counts differ.
    """
    if len(found) != len(truth):
        return []
    forward = list(zip(truth, found, strict=True))
    backward = list(zip(truth, found[::-1], strict=True))

    def matches(pairs: list[tuple[Color, Color]]) -> int:
        return sum(true == seen for true, seen in pairs)

    return backward if matches(backward) > matches(forward) else forward
