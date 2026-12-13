"""E-series preferred values (IEC 60063).

The PUBLISHED_* tables are copied from IEC 60063:2015 as reproduced in
Wikipedia, "E series of preferred numbers", section "Lists",
https://en.wikipedia.org/wiki/E_series_of_preferred_numbers
(retrieved 2026-12-13).
"""

from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ohmsight.decode.colors import NO_BAND_TOLERANCE, TOLERANCE
from ohmsight.decode.eseries import (
    MANTISSAS,
    PRIOR_FLOOR,
    PRIOR_STANDARD,
    ESeries,
    is_standard,
    nearest_standard,
    prior,
    series_for_tolerance,
    standard_values,
)

E6, E12, E24 = ESeries.E6, ESeries.E12, ESeries.E24
E48, E96, E192 = ESeries.E48, ESeries.E96, ESeries.E192


def table(text: str) -> list[Decimal]:
    return [Decimal(value) for value in text.split()]


PUBLISHED_E48 = table("""
    1.00 1.05 1.10 1.15 1.21 1.27 1.33 1.40 1.47 1.54 1.62 1.69
    1.78 1.87 1.96 2.05 2.15 2.26 2.37 2.49 2.61 2.74 2.87 3.01
    3.16 3.32 3.48 3.65 3.83 4.02 4.22 4.42 4.64 4.87 5.11 5.36
    5.62 5.90 6.19 6.49 6.81 7.15 7.50 7.87 8.25 8.66 9.09 9.53
""")

PUBLISHED_E96 = table("""
    1.00 1.02 1.05 1.07 1.10 1.13 1.15 1.18 1.21 1.24 1.27 1.30
    1.33 1.37 1.40 1.43 1.47 1.50 1.54 1.58 1.62 1.65 1.69 1.74
    1.78 1.82 1.87 1.91 1.96 2.00 2.05 2.10 2.15 2.21 2.26 2.32
    2.37 2.43 2.49 2.55 2.61 2.67 2.74 2.80 2.87 2.94 3.01 3.09
    3.16 3.24 3.32 3.40 3.48 3.57 3.65 3.74 3.83 3.92 4.02 4.12
    4.22 4.32 4.42 4.53 4.64 4.75 4.87 4.99 5.11 5.23 5.36 5.49
    5.62 5.76 5.90 6.04 6.19 6.34 6.49 6.65 6.81 6.98 7.15 7.32
    7.50 7.68 7.87 8.06 8.25 8.45 8.66 8.87 9.09 9.31 9.53 9.76
""")

PUBLISHED_E192 = table("""
    1.00 1.01 1.02 1.04 1.05 1.06 1.07 1.09 1.10 1.11 1.13 1.14
    1.15 1.17 1.18 1.20 1.21 1.23 1.24 1.26 1.27 1.29 1.30 1.32
    1.33 1.35 1.37 1.38 1.40 1.42 1.43 1.45 1.47 1.49 1.50 1.52
    1.54 1.56 1.58 1.60 1.62 1.64 1.65 1.67 1.69 1.72 1.74 1.76
    1.78 1.80 1.82 1.84 1.87 1.89 1.91 1.93 1.96 1.98 2.00 2.03
    2.05 2.08 2.10 2.13 2.15 2.18 2.21 2.23 2.26 2.29 2.32 2.34
    2.37 2.40 2.43 2.46 2.49 2.52 2.55 2.58 2.61 2.64 2.67 2.71
    2.74 2.77 2.80 2.84 2.87 2.91 2.94 2.98 3.01 3.05 3.09 3.12
    3.16 3.20 3.24 3.28 3.32 3.36 3.40 3.44 3.48 3.52 3.57 3.61
    3.65 3.70 3.74 3.79 3.83 3.88 3.92 3.97 4.02 4.07 4.12 4.17
    4.22 4.27 4.32 4.37 4.42 4.48 4.53 4.59 4.64 4.70 4.75 4.81
    4.87 4.93 4.99 5.05 5.11 5.17 5.23 5.30 5.36 5.42 5.49 5.56
    5.62 5.69 5.76 5.83 5.90 5.97 6.04 6.12 6.19 6.26 6.34 6.42
    6.49 6.57 6.65 6.73 6.81 6.90 6.98 7.06 7.15 7.23 7.32 7.41
    7.50 7.59 7.68 7.77 7.87 7.96 8.06 8.16 8.25 8.35 8.45 8.56
    8.66 8.76 8.87 8.98 9.09 9.20 9.31 9.42 9.53 9.65 9.76 9.88
""")


# --- The tables --------------------------------------------------------------

COUNTS = {E6: 6, E12: 12, E24: 24, E48: 48, E96: 96, E192: 192}


def test_every_series_has_a_count_here() -> None:
    assert set(COUNTS) == set(ESeries)


@pytest.mark.parametrize(("series", "count"), COUNTS.items())
def test_values_per_decade(series: ESeries, count: int) -> None:
    assert series.per_decade == count
    assert len(MANTISSAS[series]) == count
    assert len(standard_values(series, [0])) == count
    assert len(standard_values(series, range(-1, 9))) == 10 * count


@pytest.mark.parametrize("series", list(ESeries))
def test_one_decade_rises_from_1_to_below_10(series: ESeries) -> None:
    mantissas = list(MANTISSAS[series])
    assert mantissas[0] == 1
    assert mantissas[-1] < 10
    assert mantissas == sorted(set(mantissas))  # strictly rising


@pytest.mark.parametrize(
    ("series", "published"),
    [(E48, PUBLISHED_E48), (E96, PUBLISHED_E96), (E192, PUBLISHED_E192)],
)
def test_generated_series_match_the_published_tables(
    series: ESeries, published: list[Decimal]
) -> None:
    assert list(MANTISSAS[series]) == published


def test_e96_spot_values_from_the_published_table() -> None:
    e96 = MANTISSAS[E96]
    assert e96[:5] == tuple(table("1.00 1.02 1.05 1.07 1.10"))
    assert e96[-1] == Decimal("9.76")


def test_e192_uses_the_official_9_20_not_the_computed_9_19() -> None:
    assert Decimal("9.20") in MANTISSAS[E192]
    assert Decimal("9.19") not in MANTISSAS[E192]


def test_coarser_series_are_subsets_of_finer_ones() -> None:
    def values(series: ESeries) -> set[Decimal]:
        return set(MANTISSAS[series])

    assert values(E6) < values(E12) < values(E24)
    assert values(E48) < values(E96) < values(E192)
    assert not values(E24) <= values(E192)  # 2.2 is E24; E192 has 2.21


def test_e24_is_not_the_rounded_formula() -> None:
    # Why E6, E12 and E24 are constants: eight published values differ from
    # 10^(k/24) rounded to 2 significant figures.
    computed = [Decimal(str(round(10 ** (k / 24), 1))) for k in range(24)]
    differing = {
        published
        for published, formula in zip(MANTISSAS[E24], computed, strict=True)
        if published != formula
    }
    assert differing == set(table("2.7 3.0 3.3 3.6 3.9 4.3 4.7 8.2"))


# --- standard_values ---------------------------------------------------------


def test_standard_values_scale_one_decade_by_powers_of_ten() -> None:
    assert standard_values(E6, [0, 1]) == table(
        "1.0 1.5 2.2 3.3 4.7 6.8 10 15 22 33 47 68"
    )
    assert standard_values(E12, [-1])[:3] == table("0.1 0.12 0.15")


def test_standard_values_are_sorted_and_unique_whatever_the_decade_order() -> None:
    assert standard_values(E24, [2, 0, 1, 0]) == standard_values(E24, range(3))
    assert standard_values(E24, []) == []


# --- is_standard -------------------------------------------------------------


@pytest.mark.parametrize("series", [E6, E12, E24, None])
@pytest.mark.parametrize("ohms", [4700, 220, 1_000_000, Decimal("4.7E3"), 4.7e3])
def test_common_values_are_standard(ohms: Decimal | float, series: ESeries) -> None:
    assert is_standard(ohms, series)


def test_float_error_is_tolerated() -> None:
    assert 0.68 * 1e4 != 6800  # 6800.000000000001
    assert is_standard(0.68 * 1e4, E24)
    assert 0.1 + 0.2 != 0.3  # 0.30000000000000004
    assert is_standard(0.1 + 0.2, E24)


IS_STANDARD = [
    # ohms, series, expected
    (4750, E24, False),
    (4750, E96, True),
    (4700, E96, False),
    (4750, None, True),
    (23, None, False),
    (Decimal("4.71E3"), None, False),
    (4700.01, None, False),
    (2200 * (1 + 1e-6), E24, False),  # 1 part per million off: not float error
    (9200, E192, True),
    (9190, None, False),  # the formula's 9.19 is not the official value
    (Decimal("0.47"), E6, True),
]


@pytest.mark.parametrize(("ohms", "series", "expected"), IS_STANDARD)
def test_is_standard(
    ohms: Decimal | float, series: ESeries | None, expected: bool
) -> None:
    assert is_standard(ohms, series) is expected


# --- nearest_standard ----------------------------------------------------------

NEAREST = [
    # ohms, series, nearest
    (4700, E24, "4700"),
    (4750, E24, "4700"),
    (4800, E12, "4700"),
    (4760, E96, "4750"),
    # Log scale: the E6 halfway point between 1k and 1.5k is 1.2247k.
    (1220, E6, "1000"),
    (1230, E6, "1500"),
    (9600, E24, "10000"),  # rounds up into the next decade
    (Decimal("0.095"), E12, "0.1"),
    (0.68 * 1e4, E24, "6800"),
    (9190, E192, "9200"),
]


@pytest.mark.parametrize(("ohms", "series", "nearest"), NEAREST)
def test_nearest_standard(ohms: Decimal | float, series: ESeries, nearest: str) -> None:
    assert nearest_standard(ohms, series) == Decimal(nearest)


@pytest.mark.parametrize("bad", [0, -4700, Decimal("-1"), float("nan"), float("inf")])
def test_values_must_be_finite_and_above_zero(bad: Decimal | float) -> None:
    with pytest.raises(ValueError, match="finite number above 0"):
        nearest_standard(bad, E24)
    with pytest.raises(ValueError, match="finite number above 0"):
        is_standard(bad)


@pytest.mark.parametrize("bad", [True, "4700", None])
def test_values_must_be_numbers(bad: object) -> None:
    with pytest.raises(TypeError):
        nearest_standard(bad, E24)  # type: ignore[arg-type]


def test_unknown_series_raises() -> None:
    with pytest.raises(ValueError, match="E7"):
        nearest_standard(4700, "E7")  # type: ignore[arg-type]


def test_series_can_be_named_by_string() -> None:
    assert nearest_standard(4750, "E24") == 4700  # type: ignore[arg-type]


# --- series_for_tolerance ----------------------------------------------------

SERIES_FOR_TOLERANCE = [
    # tolerance %, series
    (20, E6),  # no tolerance band
    (10, E12),  # silver
    (5, E24),  # gold
    (2, E48),  # red
    (1, E96),  # brown
    (Decimal("0.5"), E192),  # green
    (Decimal("0.25"), E192),  # blue
    (Decimal("0.1"), E192),  # violet
    (Decimal("0.05"), E192),  # grey
    (5.0, E24),
    (0.7 + 0.3, E96),  # 0.9999999999999999
]


def test_every_tolerance_color_has_a_case_here() -> None:
    tested = {Decimal(tolerance) for tolerance, _ in SERIES_FOR_TOLERANCE}
    assert {*TOLERANCE.values(), NO_BAND_TOLERANCE} <= tested


@pytest.mark.parametrize(("tolerance", "series"), SERIES_FOR_TOLERANCE)
def test_series_for_tolerance(tolerance: Decimal | float, series: ESeries) -> None:
    assert series_for_tolerance(tolerance) is series


@pytest.mark.parametrize("bad", [0, -5])
def test_tolerance_must_be_above_zero(bad: int) -> None:
    with pytest.raises(ValueError, match="tolerance must be"):
        series_for_tolerance(bad)


# --- prior -------------------------------------------------------------------


def test_prior_constants() -> None:
    assert PRIOR_STANDARD == 1.0
    assert 0 < PRIOR_FLOOR < PRIOR_STANDARD


PRIORS = [
    # ohms, tolerance %, prior
    (4700, 5, PRIOR_STANDARD),  # E24
    (4750, 5, PRIOR_FLOOR),  # E96 only: unusual for ±5%
    (23, 5, PRIOR_FLOOR),  # the dataset's "23 ohm" label
    (5600, 10, PRIOR_STANDARD),  # E12
    (5600, 20, PRIOR_FLOOR),  # not E6
    (4700, 20, PRIOR_STANDARD),  # E6
    (4870, 2, PRIOR_STANDARD),  # E48
    (4750, 2, PRIOR_FLOOR),  # E96, but not E48 or coarser
    (4750, 1, PRIOR_STANDARD),  # E96
    (4700, 1, PRIOR_STANDARD),  # E24 values are also made in ±1%
    (4720, 1, PRIOR_FLOOR),
    (9200, Decimal("0.5"), PRIOR_STANDARD),  # E192's official 9.20
    (0.68 * 1e4, 5.0, PRIOR_STANDARD),
]


@pytest.mark.parametrize(("ohms", "tolerance", "expected"), PRIORS)
def test_prior(
    ohms: Decimal | float, tolerance: Decimal | float, expected: float
) -> None:
    assert prior(ohms, tolerance) == expected


def test_prior_ranks_standard_above_unusual_for_the_same_tolerance() -> None:
    assert prior(4700, 5) > prior(4750, 5) > 0
    assert prior(4750, 1) > prior(4720, 1) > 0


@given(
    ohms=st.decimals(min_value=Decimal("0.01"), max_value=Decimal("1e12"), places=2),
    tolerance=st.sampled_from([*TOLERANCE.values(), NO_BAND_TOLERANCE]),
)
def test_prior_is_never_zero_and_at_most_one(ohms: Decimal, tolerance: Decimal) -> None:
    assert 0 < prior(ohms, tolerance) <= 1
