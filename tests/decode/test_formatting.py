from collections.abc import Callable
from decimal import Decimal

import pytest

from ohmsight.decode import format_resistance, format_tolerance

RESISTANCES = [
    # ohms, text
    (Decimal("0.1"), "0.1 Ω"),
    (Decimal("0.10"), "0.1 Ω"),  # brown black silver decodes to Decimal("0.10")
    (Decimal("0.47"), "0.47 Ω"),
    (0, "0 Ω"),
    (Decimal("-0"), "0 Ω"),
    (1, "1 Ω"),
    (Decimal("4.7"), "4.7 Ω"),
    (220, "220 Ω"),
    (999, "999 Ω"),
    (Decimal("999.5"), "999.5 Ω"),  # not rounded up to "1 kΩ"
    (1000, "1 kΩ"),
    (Decimal("1E+3"), "1 kΩ"),
    (4700, "4.7 kΩ"),
    (Decimal("4.70E+3"), "4.7 kΩ"),
    (4750, "4.75 kΩ"),
    (10000, "10 kΩ"),
    (999000, "999 kΩ"),
    (1000000, "1 MΩ"),
    (1500000, "1.5 MΩ"),
    (Decimal("1.50E+6"), "1.5 MΩ"),
    (47000000000, "47 GΩ"),
    (999000000000, "999 GΩ"),
]


@pytest.mark.parametrize(("ohms", "text"), RESISTANCES)
def test_format_resistance(ohms: Decimal | int, text: str) -> None:
    assert format_resistance(ohms) == text


def test_ohm_is_greek_capital_omega() -> None:
    assert format_resistance(1).endswith("Ω")


TOLERANCES = [
    (5, "±5%"),
    (Decimal("5.0"), "±5%"),
    (10, "±10%"),
    (20, "±20%"),
    (Decimal("0.5"), "±0.5%"),
    (Decimal("0.25"), "±0.25%"),
    (Decimal("0.05"), "±0.05%"),
    (0, "±0%"),
]


@pytest.mark.parametrize(("percent", "text"), TOLERANCES)
def test_format_tolerance(percent: Decimal | int, text: str) -> None:
    assert format_tolerance(percent) == text


@pytest.mark.parametrize("formatter", [format_resistance, format_tolerance])
def test_negative_values_raise(formatter: Callable[..., str]) -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        formatter(-1)


@pytest.mark.parametrize("formatter", [format_resistance, format_tolerance])
@pytest.mark.parametrize("bad", [Decimal("NaN"), Decimal("Infinity")])
def test_non_finite_values_raise(formatter: Callable[..., str], bad: Decimal) -> None:
    with pytest.raises(ValueError, match="finite"):
        formatter(bad)


@pytest.mark.parametrize("formatter", [format_resistance, format_tolerance])
@pytest.mark.parametrize("bad", [4.7, True, "4700"])
def test_floats_and_other_types_raise(
    formatter: Callable[..., str], bad: object
) -> None:
    with pytest.raises(TypeError, match="must be a Decimal or an int"):
        formatter(bad)
