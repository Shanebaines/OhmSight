"""Probabilistic decoder: per-band color probabilities to a resistor value.

The color classifier gives, for each detected band, a probability for each
of the 12 colors, and detection gives the gap before each band. The decoder
weighs every plausible reading of those bands instead of trusting the most
likely color of each band:

1. Band count: the number of bands given or, if the caller allows it, one
   fewer, by dropping a low-confidence band (a likely false detection).
2. For each band count and both reading directions, the role of each
   position is fixed (value.BAND_LAYOUTS). Each position keeps its TOP_K
   most probable colors among those valid for its role.
3. Each combination of colors scores
   band probabilities x E-series prior x orientation prior.
4. Combinations that give the same value add up. The best value wins, and
   its share of the total score is the confidence.

The constants below are starting values, not tuned ones: tune them on the
validation split, never on the test split. See docs/decisions/0007.
"""

import heapq
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from itertools import pairwise, product
from typing import Final, TypeAlias

from ohmsight.decode.colors import (
    DIGIT,
    FIRST_DIGIT_COLORS,
    MULTIPLIER,
    NO_BAND_TOLERANCE,
    TEMPCO,
    TOLERANCE,
    VALID_COLORS,
    Color,
    Role,
)
from ohmsight.decode.eseries import prior
from ohmsight.decode.formatting import OHM, format_resistance, format_tolerance
from ohmsight.decode.value import BAND_LAYOUTS, InvalidBandsError, bands_to_value

TOP_K: Final = 3
"""Colors kept per band position. 3 per band bounds the work at 3^6 = 729
combinations per reading of a 6-band resistor."""

ORIENTATION_NOT_METALLIC_LAST: Final = 0.5
"""Factor for a reading whose last band is not gold or silver.

Most resistors end in a gold or silver band, and gold and silver can never
start one. So between two readings, the one that puts gold or silver last is
preferred."""

GAP_RATIO: Final = 1.5
"""A gap counts as clearly wider than another at this ratio or more."""

ORIENTATION_GAP_AGAINST: Final = 0.1
"""Factor for a reading where another gap is clearly wider than the gap before
its tolerance band. The tolerance band is set apart by the widest gap, so
such a reading is probably backwards."""

DROP_BELOW_CONFIDENCE: Final = 0.5
"""Only a band whose most likely color is below this probability may be
dropped (with ``allow_drop``)."""

DROP_FACTOR: Final = 0.1
"""Factor for a reading that drops a band, in place of that band's
probability."""

UNSURE_BELOW_CONFIDENCE: Final = 0.7
"""A result with a lower confidence is flagged unsure."""

UNSURE_RUNNER_UP_RATIO: Final = 0.25
"""A result is also flagged unsure if the runner-up value scores at least
this fraction of the best."""

MAX_ALTERNATIVES: Final = 3
"""Number of runner-up values returned."""

_METALLIC: Final = frozenset({Color.GOLD, Color.SILVER})
_TIMES: Final = "×"  # multiplication sign
_COLOR_ORDER: Final = {color: rank for rank, color in enumerate(Color)}

Probabilities: TypeAlias = Mapping[Color, float] | Mapping[str, float]
"""Probability of each color, keyed by Color or by color name."""


class Orientation(StrEnum):
    """The direction the bands were read in, relative to the input order."""

    FORWARD = "forward"
    REVERSED = "reversed"


@dataclass(frozen=True, slots=True)
class ObservedBand:
    """One detected band, as the color classifier and detector see it.

    Attributes:
        probabilities: Probability of each color. Missing colors count as 0.
            They need not add up to 1: the decoder normalizes them.
        gap_before: Distance from the previous band, in any unit used for all
            bands (for example, divided by the resistor's length). None if
            unknown. Ignored for the first band.
    """

    probabilities: Probabilities
    gap_before: float | None = None


@dataclass(frozen=True, slots=True)
class DecodeStep:
    """How one band contributes to the value, for the UI.

    Attributes:
        band: Index of the band in the decoder's input.
        color: The color read.
        role: What the band means in this reading.
        probability: The classifier's probability for this color.
        meaning: The color's value in its role: ``"digit 4"``, ``"× 100"``,
            ``"±5%"`` or ``"50 ppm/K"``.
        equation: The value so far: ``"4"``, ``"47"``,
            ``"47 × 100 = 4,700 Ω"``, ``"4.7 kΩ ±5%"``.
    """

    band: int
    color: Color
    role: Role
    probability: float
    meaning: str
    equation: str


@dataclass(frozen=True, slots=True)
class Alternative:
    """A runner-up value.

    Attributes:
        ohms: Resistance in ohms.
        tolerance: Tolerance in percent.
        tempco: Temperature coefficient in ppm/K, or None.
        text: The value as text, for example ``"470 Ω ±5%"``.
        score: Share of the total score, from 0 to 1.
    """

    ohms: Decimal
    tolerance: Decimal
    tempco: int | None
    text: str
    score: float


@dataclass(frozen=True, slots=True)
class DecodeResult:
    """The decoded value and how it was found.

    Attributes:
        ohms: Resistance in ohms.
        tolerance: Tolerance in percent.
        tempco: Temperature coefficient in ppm/K, or None.
        text: The value as text, for example ``"4.7 kΩ ±5%"``.
        band_count: Number of bands in the reading (3 to 6).
        orientation: Whether the bands were read in input order or reversed.
        bands: The colors read, in reading order.
        confidence: Share of the total score that this value got, 0 to 1.
        alternatives: Up to MAX_ALTERNATIVES runner-up values, best first.
        unsure: True if confidence is below UNSURE_BELOW_CONFIDENCE or the
            runner-up scores at least UNSURE_RUNNER_UP_RATIO of the best.
        steps: One explanation per band read, in reading order.
        dropped_band: Index of the input band left out, or None.
    """

    ohms: Decimal
    tolerance: Decimal
    tempco: int | None
    text: str
    band_count: int
    orientation: Orientation
    bands: tuple[Color, ...]
    confidence: float
    alternatives: tuple[Alternative, ...]
    unsure: bool
    steps: tuple[DecodeStep, ...]
    dropped_band: int | None


@dataclass(frozen=True, slots=True)
class _Band:
    """A validated band: colors above 0, most probable first, summing to 1."""

    ranked: tuple[tuple[Color, float], ...]
    gap_before: float | None


@dataclass(frozen=True, slots=True)
class _Reading:
    """One way to read the bands: which ones, in which order."""

    indices: tuple[int, ...]  # input indices, in reading order
    orientation: Orientation
    dropped: int | None
    factor: float  # gap clue times drop factor


# A value, as a group key: its digits without trailing zeros, the power of
# ten, and the tolerance and tempco colors (None when there is no such band).
_Key: TypeAlias = tuple[int, int, Color | None, Color | None]
# A combination: the color and its probability at each position.
_Choice: TypeAlias = tuple[tuple[Color, float], ...]
# A color option: the color, its probability and its weight in the score.
_Option: TypeAlias = tuple[Color, float, float]
# The same for a band that may be missing (tolerance in 3 bands, tempco).
_MaybeOption: TypeAlias = tuple[Color | None, float, float]
_NO_BAND: Final[tuple[_MaybeOption, ...]] = ((None, 1.0, 1.0),)
_EXPONENT: Final = {color: factor.adjusted() for color, factor in MULTIPLIER.items()}


@dataclass(slots=True)
class _Group:
    """All the scored combinations that give one value."""

    total: float
    best_score: float
    reading: _Reading
    combination: tuple[_MaybeOption, ...]  # the best-scoring one


def _prepare(bands: Sequence[ObservedBand | Probabilities]) -> list[_Band]:
    """Validate and normalize the input bands."""
    prepared = []
    for index, band in enumerate(bands):
        observed = band if isinstance(band, ObservedBand) else ObservedBand(band)
        probabilities: dict[Color, float] = {}
        for name, value in observed.probabilities.items():
            try:
                color = Color(name)
            except ValueError:
                raise InvalidBandsError(
                    f"bands[{index}]: {name!r} is not a color"
                ) from None
            probability = float(value)
            if not math.isfinite(probability) or probability < 0:
                raise ValueError(
                    f"bands[{index}]: probability of {color} must be a finite "
                    f"number of at least 0, got {value}"
                )
            probabilities[color] = probability
        total = sum(probabilities.values())
        if total <= 0:
            raise ValueError(f"bands[{index}]: no color has a probability above 0")
        gap = observed.gap_before
        if gap is not None and (not math.isfinite(gap) or gap < 0):
            raise ValueError(
                f"bands[{index}]: gap_before must be a finite number of at "
                f"least 0, got {gap}"
            )
        ranked = sorted(
            ((color, p / total) for color, p in probabilities.items() if p > 0),
            key=lambda item: (-item[1], _COLOR_ORDER[item[0]]),
        )
        prepared.append(_Band(tuple(ranked), gap))
    return prepared


def _gap_factor(bands: Sequence[_Band], indices: tuple[int, ...]) -> float:
    """Orientation factor from the gaps: is the tolerance band set apart?"""
    layout = BAND_LAYOUTS[len(indices)]
    if Role.TOLERANCE not in layout:
        return 1.0
    gaps = []
    for previous, current in pairwise(indices):
        low, high = sorted((previous, current))
        total = 0.0
        for index in range(low + 1, high + 1):  # spans a dropped band too
            gap = bands[index].gap_before
            if gap is None:
                return 1.0
            total += gap
        gaps.append(total)
    tolerance_gap = gaps.pop(layout.index(Role.TOLERANCE) - 1)
    return ORIENTATION_GAP_AGAINST if max(gaps) > GAP_RATIO * tolerance_gap else 1.0


def _readings(bands: Sequence[_Band], allow_drop: bool) -> Iterator[_Reading]:
    """Every band subset and direction to try, forward before reversed."""
    count = len(bands)
    subsets: list[tuple[tuple[int, ...], int | None]] = []
    if count in BAND_LAYOUTS:
        subsets.append((tuple(range(count)), None))
    if allow_drop and count - 1 in BAND_LAYOUTS:
        subsets.extend(
            (tuple(i for i in range(count) if i != dropped), dropped)
            for dropped, band in enumerate(bands)
            if band.ranked[0][1] < DROP_BELOW_CONFIDENCE
        )
    if not subsets:
        hint = " and no band is uncertain enough to drop" if allow_drop else ""
        raise InvalidBandsError(f"expected 3, 4, 5 or 6 bands, got {count}{hint}")
    for indices, dropped in subsets:
        drop = DROP_FACTOR if dropped is not None else 1.0
        for orientation, ordered in (
            (Orientation.FORWARD, indices),
            (Orientation.REVERSED, indices[::-1]),
        ):
            factor = _gap_factor(bands, ordered) * drop
            yield _Reading(ordered, orientation, dropped, factor)


def _choice(group: _Group) -> _Choice:
    """The color and probability at each position of a group's best reading."""
    choice = []
    for color, probability, _ in group.combination:
        if color is not None:
            choice.append((color, probability))
    return tuple(choice)


def _score(
    bands: Sequence[_Band],
    reading: _Reading,
    groups: dict[_Key, _Group],
    priors: dict[tuple[int, Color | None], float] | None,
) -> None:
    """Score every combination of one reading and add it to its value's group.

    ``priors`` caches the E-series prior of each value; None leaves the prior
    out (every value weighs 1).
    """
    layout = BAND_LAYOUTS[len(reading.indices)]
    last = len(layout) - 1
    options: list[list[_Option]] = []
    for position, (index, role) in enumerate(zip(reading.indices, layout, strict=True)):
        allowed = FIRST_DIGIT_COLORS if position == 0 else VALID_COLORS[role]
        choices = [item for item in bands[index].ranked if item[0] in allowed]
        if not choices:
            return  # no valid color for this position: no valid reading
        options.append(
            [
                # The orientation clue for gold or silver last is folded into
                # the weight of the last position.
                (color, p, (p * _metallic_factor(color)) if position == last else p)
                for color, p in choices[:TOP_K]
            ]
        )

    digit_count = layout.count(Role.DIGIT)
    multipliers = options[digit_count]
    tolerances: Sequence[_MaybeOption] = (
        options[digit_count + 1] if Role.TOLERANCE in layout else _NO_BAND
    )
    tempcos: Sequence[_MaybeOption] = options[-1] if Role.TEMPCO in layout else _NO_BAND
    for digits in product(*options[:digit_count]):
        significand = 0
        digits_weight = reading.factor
        for color, _, weight in digits:
            significand = significand * 10 + DIGIT[color]
            digits_weight *= weight
        stripped, zeros = significand, 0
        while stripped % 10 == 0:
            stripped //= 10
            zeros += 1
        for multiplier in multipliers:
            exponent = zeros + _EXPONENT[multiplier[0]]
            with_multiplier = digits_weight * multiplier[2]
            for tolerance in tolerances:
                value_prior = _value_prior(priors, stripped, tolerance[0])
                with_tolerance = with_multiplier * tolerance[2] * value_prior
                for tempco in tempcos:
                    score = with_tolerance * tempco[2]
                    key = (stripped, exponent, tolerance[0], tempco[0])
                    group = groups.get(key)
                    if group is None:
                        groups[key] = _Group(
                            score,
                            score,
                            reading,
                            (*digits, multiplier, tolerance, tempco),
                        )
                    else:
                        group.total += score
                        if score > group.best_score:  # ties keep the earlier one
                            group.best_score = score
                            group.reading = reading
                            group.combination = (*digits, multiplier, tolerance, tempco)


def _value_prior(
    priors: dict[tuple[int, Color | None], float] | None,
    stripped: int,
    tolerance: Color | None,
) -> float:
    """The E-series prior of a value, from the cache if it is there; 1 if None.

    The prior depends on the digits only: a value that is standard in one
    decade is standard in all of them.
    """
    if priors is None:
        return 1.0
    cached = priors.get((stripped, tolerance))
    if cached is None:
        percent = NO_BAND_TOLERANCE if tolerance is None else TOLERANCE[tolerance]
        cached = priors[stripped, tolerance] = prior(stripped, percent)
    return cached


def _metallic_factor(color: Color) -> float:
    """Orientation factor for the color of a reading's last band."""
    return 1.0 if color in _METALLIC else ORIENTATION_NOT_METALLIC_LAST


def _grouped(value: Decimal) -> str:
    """Write a number with thousands separators and no trailing zeros."""
    text = format(value, ",f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _text(ohms: Decimal, tolerance: Decimal, tempco: int | None) -> str:
    """The value as text: ``"4.7 kΩ ±5%"`` or ``"47 kΩ ±1%, 50 ppm/K"``."""
    text = f"{format_resistance(ohms)} {format_tolerance(tolerance)}"
    return text if tempco is None else f"{text}, {tempco} ppm/K"


def _steps(group: _Group) -> tuple[DecodeStep, ...]:
    """Explain the best reading of a group band by band."""
    choice = _choice(group)
    layout = BAND_LAYOUTS[len(choice)]
    steps = []
    significand = 0
    ohms = Decimal(0)
    tolerance = NO_BAND_TOLERANCE
    for index, (color, probability), role in zip(
        group.reading.indices, choice, layout, strict=True
    ):
        if role is Role.DIGIT:
            digit = DIGIT[color]
            significand = significand * 10 + digit
            meaning = f"digit {digit}"
            equation = str(significand)
        elif role is Role.MULTIPLIER:
            factor = MULTIPLIER[color]
            ohms = significand * factor
            meaning = f"{_TIMES} {_grouped(factor)}"
            equation = (
                f"{significand} {_TIMES} {_grouped(factor)} = {_grouped(ohms)} {OHM}"
            )
        elif role is Role.TOLERANCE:
            tolerance = TOLERANCE[color]
            meaning = format_tolerance(tolerance)
            equation = _text(ohms, tolerance, None)
        else:
            meaning = f"{TEMPCO[color]} ppm/K"
            equation = _text(ohms, tolerance, TEMPCO[color])
        steps.append(DecodeStep(index, color, role, probability, meaning, equation))
    return tuple(steps)


def decode(
    bands: Sequence[ObservedBand | Probabilities],
    *,
    allow_drop: bool = False,
    e_series_prior: bool = True,
) -> DecodeResult:
    """Decode a resistor from the color probabilities of its bands.

    Args:
        bands: The detected bands in the order they appear along the
            resistor, from either end. Each is an ObservedBand, or just its
            color probabilities when the gaps are unknown.
        allow_drop: Also try leaving out one band whose most likely color has
            a probability below DROP_BELOW_CONFIDENCE.
        e_series_prior: Weigh each value by its E-series prior (step 3).
            False leaves the prior out, for the evaluation's ablation only.

    Returns:
        The most likely value, with confidence, alternatives and steps.

    Raises:
        InvalidBandsError: If no reading is valid: the wrong number of bands,
            an unknown color name, or no valid color in some position (for
            example gold at both ends).
        ValueError: If a probability or gap is negative or not finite, or a
            band has no probability above 0.
    """
    prepared = _prepare(bands)
    groups: dict[_Key, _Group] = {}
    priors: dict[tuple[int, Color | None], float] | None = (
        {} if e_series_prior else None
    )
    for reading in _readings(prepared, allow_drop):
        _score(prepared, reading, groups, priors)
    if not groups:
        raise InvalidBandsError(
            "no valid reading: in every band count and direction, some band "
            "has no probable color that is valid in its position"
        )

    # nlargest keeps the input order on ties, so forward readings win them.
    ranked = heapq.nlargest(
        1 + MAX_ALTERNATIVES, groups.values(), key=lambda group: group.total
    )
    grand_total = sum(group.total for group in groups.values())
    best = ranked[0]
    colors = tuple(color for color, _ in _choice(best))
    ohms, tolerance, tempco = bands_to_value(colors)
    runner_up = ranked[1].total if len(ranked) > 1 else 0.0
    confidence = best.total / grand_total
    return DecodeResult(
        ohms=ohms,
        tolerance=tolerance,
        tempco=tempco,
        text=_text(ohms, tolerance, tempco),
        band_count=len(colors),
        orientation=best.reading.orientation,
        bands=colors,
        confidence=confidence,
        alternatives=tuple(_alternative(group, grand_total) for group in ranked[1:]),
        unsure=(
            confidence < UNSURE_BELOW_CONFIDENCE
            or runner_up >= UNSURE_RUNNER_UP_RATIO * best.total
        ),
        steps=_steps(best),
        dropped_band=best.reading.dropped,
    )


def _alternative(group: _Group, grand_total: float) -> Alternative:
    """Describe a runner-up value."""
    ohms, tolerance, tempco = bands_to_value([color for color, _ in _choice(group)])
    text = _text(ohms, tolerance, tempco)
    return Alternative(ohms, tolerance, tempco, text, group.total / grand_total)
