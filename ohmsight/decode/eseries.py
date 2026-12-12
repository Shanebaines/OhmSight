"""E-series preferred values for resistors (IEC 60063:2015).

A series EN has N preferred values per decade, spaced almost evenly on a log
scale: each is about 10^(1/N) times the one before. Resistors are made in
these values, and the tolerance suggests the series: a ±5% resistor normally
has an E24 value. The decoder (decoder.py) uses this as a prior.

See docs/decisions/0006.
"""

from collections.abc import Iterable, Mapping
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, localcontext
from enum import StrEnum
from types import MappingProxyType
from typing import Final

from ohmsight.decode._numbers import to_decimal


class ESeries(StrEnum):
    """An E series, named after its number of values per decade."""

    E6 = "E6"
    E12 = "E12"
    E24 = "E24"
    E48 = "E48"
    E96 = "E96"
    E192 = "E192"

    @property
    def per_decade(self) -> int:
        """Number of preferred values in each decade: 24 for E24."""
        return int(self.removeprefix("E"))


def _table(text: str) -> tuple[Decimal, ...]:
    """Parse a published table written as space-separated numbers."""
    return tuple(Decimal(value) for value in text.split())


def _rounded_geometric(per_decade: int) -> tuple[Decimal, ...]:
    """Round 10^(k/N) to 3 significant figures, for k = 0 .. N-1."""
    with localcontext(prec=30):  # far more digits than the rounding needs
        return tuple(
            (Decimal(10) ** (Decimal(k) / per_decade)).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            for k in range(per_decade)
        )


# IEC 60063 lists 9.20 at k = 185, where the formula gives 9.19. It is the
# only value in E48, E96 or E192 that differs from the formula.
_E192_EXCEPTIONS: Final[Mapping[int, Decimal]] = MappingProxyType(
    {185: Decimal("9.20")}
)

MANTISSAS: Final[Mapping[ESeries, tuple[Decimal, ...]]] = MappingProxyType(
    {
        # E6, E12 and E24 are the published tables: eight E24 values (2.7,
        # 3.0, 3.3, 3.6, 3.9, 4.3, 4.7, 8.2) were set by hand and do not
        # follow the formula, so these cannot be computed.
        ESeries.E6: _table("1.0 1.5 2.2 3.3 4.7 6.8"),
        ESeries.E12: _table("1.0 1.2 1.5 1.8 2.2 2.7 3.3 3.9 4.7 5.6 6.8 8.2"),
        ESeries.E24: _table(
            "1.0 1.1 1.2 1.3 1.5 1.6 1.8 2.0 2.2 2.4 2.7 3.0"
            " 3.3 3.6 3.9 4.3 4.7 5.1 5.6 6.2 6.8 7.5 8.2 9.1"
        ),
        # E48, E96 and E192 are generated. Checked against the E48, E96 and
        # E192 tables of IEC 60063:2015 as reproduced in Wikipedia, "E series
        # of preferred numbers" (retrieved 2026-12-13). Every value matches;
        # tests/decode/test_eseries.py holds those tables and compares them.
        ESeries.E48: _rounded_geometric(48),
        ESeries.E96: _rounded_geometric(96),
        ESeries.E192: tuple(
            _E192_EXCEPTIONS.get(k, value)
            for k, value in enumerate(_rounded_geometric(192))
        ),
    }
)
"""The preferred values of one decade, from 1 up to (not including) 10."""

REL_TOL: Final[Decimal] = Decimal("1e-9")
"""Values closer than this relative difference count as equal.

Large enough to absorb float error (``0.68 * 1e4`` is 6800.000000000001),
and far smaller than the gap between neighbouring E192 values (about 1%).
"""

PRIOR_STANDARD: Final[float] = 1.0
"""Prior for a value that is standard for its tolerance."""

PRIOR_FLOOR: Final[float] = 0.05
"""Prior for a value that is not standard for its tolerance.

Not zero, so an unusual but valid resistor can still be read: its bands must
be 20 times more probable than those of the best standard reading. This is
a starting value, not a tuned one. Tune it on the validation split, never on
the test split.
"""

# Each series as a set, and the set of values that count as standard for
# each implied series: the series itself plus every coarser one (see prior).
_SETS: Final[Mapping[ESeries, frozenset[Decimal]]] = MappingProxyType(
    {series: frozenset(MANTISSAS[series]) for series in ESeries}
)
_ANY_SERIES: Final[frozenset[Decimal]] = frozenset().union(*_SETS.values())
_STANDARD_FOR: Final[Mapping[ESeries, frozenset[Decimal]]] = MappingProxyType(
    {
        implied: frozenset().union(
            *(_SETS[s] for s in ESeries if s.per_decade <= implied.per_decade)
        )
        for implied in ESeries
    }
)
_HUNDREDTH: Final = Decimal("0.01")

# Smallest tolerance (percent) for each series, coarsest series first.
# Anything under ±1% (±0.5% and better) gets E192.
_SERIES_BY_TOLERANCE: Final[tuple[tuple[Decimal, ESeries], ...]] = (
    (Decimal(20), ESeries.E6),
    (Decimal(10), ESeries.E12),
    (Decimal(5), ESeries.E24),
    (Decimal(2), ESeries.E48),
    (Decimal(1), ESeries.E96),
)


def _positive(value: Decimal | float, name: str) -> Decimal:
    """Return ``value`` as a Decimal, checking that it is finite and above 0.

    Unlike value.py, these functions accept floats: they compare values with
    REL_TOL, so float error does not change the result.
    """
    exact = Decimal(value) if isinstance(value, float) else to_decimal(value, name)
    if not exact.is_finite() or exact <= 0:
        raise ValueError(f"{name} must be a finite number above 0, got {value}")
    return exact


def _ratio(a: Decimal, b: Decimal) -> Decimal:
    """How many times larger the larger value is than the smaller (>= 1)."""
    return a / b if a >= b else b / a


def _in(value: Decimal, mantissas: frozenset[Decimal]) -> bool:
    """Tell whether a positive value is within REL_TOL of a value in a set.

    Every preferred value has at most 3 significant figures, so a value within
    REL_TOL of one rounds to it at 3 significant figures. That turns the
    search into one set lookup.
    """
    mantissa = value.scaleb(-value.adjusted())  # from 1 up to 10
    rounded = mantissa.quantize(_HUNDREDTH, rounding=ROUND_HALF_EVEN)
    if abs(mantissa - rounded) > REL_TOL * mantissa:
        return False
    # 9.9999999999 rounds to 10.00: the first value of the next decade.
    return (rounded if rounded < 10 else Decimal(1)) in mantissas


def standard_values(series: ESeries, decades: Iterable[int]) -> list[Decimal]:
    """List the preferred values of a series over some decades, in ohms.

    Args:
        series: The E series.
        decades: Powers of ten to cover. Decade ``d`` holds the values from
            10^d up to, not including, 10^(d+1). For E24, ``range(0, 3)``
            gives 1 Ω to 910 Ω and ``[-1]`` gives 0.1 Ω to 0.91 Ω.

    Returns:
        The values, in ascending order, each listed once.

    Raises:
        ValueError: If ``series`` is not an E series.
    """
    mantissas = MANTISSAS[ESeries(series)]
    return sorted(m.scaleb(decade) for decade in set(decades) for m in mantissas)


def nearest_standard(ohms: Decimal | float, series: ESeries) -> Decimal:
    """Return the value of ``series`` closest to ``ohms`` on a log scale.

    Closeness is the ratio between two values, not their difference, because
    E-series steps and tolerances are relative. So in E6 the halfway point
    between 1 kΩ and 1.5 kΩ is 1.22 kΩ (their geometric mean), not 1.25 kΩ.

    Args:
        ohms: The resistance in ohms. Floats are accepted.
        series: The E series to search.

    Returns:
        The nearest preferred value, in ohms.

    Raises:
        TypeError: If ``ohms`` is not a number.
        ValueError: If ``ohms`` is not above 0 or ``series`` is not an E series.
    """
    value = _positive(ohms, "ohms")
    exponent = value.adjusted()  # the decade value is in
    candidates = [m.scaleb(exponent) for m in MANTISSAS[ESeries(series)]]
    candidates.append(Decimal(1).scaleb(exponent + 1))  # start of next decade
    # min keeps the first of equal ratios, so a tie goes to the lower value.
    return min(candidates, key=lambda candidate: _ratio(candidate, value))


def is_standard(ohms: Decimal | float, series: ESeries | None = None) -> bool:
    """Tell whether ``ohms`` is a preferred value.

    Values within REL_TOL of a preferred value count, so float results such
    as ``0.68 * 1e4`` match 6.8 kΩ.

    Args:
        ohms: The resistance in ohms. Floats are accepted.
        series: The E series to check, or None for any series.

    Returns:
        True if ``ohms`` is in ``series`` (or in any series).

    Raises:
        TypeError: If ``ohms`` is not a number.
        ValueError: If ``ohms`` is not above 0 or ``series`` is not an E series.
    """
    value = _positive(ohms, "ohms")
    return _in(value, _ANY_SERIES if series is None else _SETS[ESeries(series)])


def series_for_tolerance(tolerance: Decimal | float) -> ESeries:
    """Return the E series that goes with a tolerance.

    ±20% or worse: E6. ±10% up to ±20%: E12. ±5%: E24. ±2%: E48. ±1%: E96.
    Better than ±1% (±0.5%, ±0.25%, ...): E192.

    Args:
        tolerance: The tolerance in percent: 5 for ±5%. Floats are accepted.

    Returns:
        The E series.

    Raises:
        TypeError: If ``tolerance`` is not a number.
        ValueError: If ``tolerance`` is not above 0.
    """
    percent = _positive(tolerance, "tolerance")
    for smallest, series in _SERIES_BY_TOLERANCE:
        if percent * (1 + REL_TOL) >= smallest:  # 0.7 + 0.3 still counts as 1
            return series
    return ESeries.E192


def prior(ohms: Decimal | float, tolerance: Decimal | float) -> float:
    """Weight a candidate reading by how usual its value is for its tolerance.

    A value is standard for a tolerance if it is in the series that the
    tolerance implies (see series_for_tolerance) or in any coarser series.
    Coarser series count because makers also sell precise resistors in the
    common values: 4.7 kΩ ±1% exists, though 4.7 is E24 and not E96.

    Args:
        ohms: The resistance in ohms. Floats are accepted.
        tolerance: The tolerance in percent. Floats are accepted.

    Returns:
        PRIOR_STANDARD (1.0) for a standard value, else PRIOR_FLOOR. Always
        above 0 and at most 1.

    Raises:
        TypeError: If an argument is not a number.
        ValueError: If an argument is not above 0.
    """
    implied = series_for_tolerance(tolerance)
    if _in(_positive(ohms, "ohms"), _STANDARD_FOR[implied]):
        return PRIOR_STANDARD
    return PRIOR_FLOOR
