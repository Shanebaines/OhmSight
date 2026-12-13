"""The resistor color code as data: the 12 colors and what each means.

Values follow the project brief (CLAUDE.md) and IEC 60062. Tolerances are in
percent and temperature coefficients in ppm/K. Fractions are stored as
:class:`~decimal.Decimal`, so no value is rounded by binary floats.
See docs/decisions/0005 for where the brief and the standard differ.
"""

from collections.abc import Mapping
from decimal import Decimal
from enum import StrEnum
from types import MappingProxyType
from typing import Final


class Color(StrEnum):
    """The 12 band colors. Each value is the color's lowercase name."""

    BLACK = "black"
    BROWN = "brown"
    RED = "red"
    ORANGE = "orange"
    YELLOW = "yellow"
    GREEN = "green"
    BLUE = "blue"
    VIOLET = "violet"
    GREY = "grey"
    WHITE = "white"
    GOLD = "gold"
    SILVER = "silver"


class Role(StrEnum):
    """What a band means. It depends on the band's position on the resistor."""

    DIGIT = "digit"
    MULTIPLIER = "multiplier"
    TOLERANCE = "tolerance"
    TEMPCO = "tempco"


DIGIT: Final[Mapping[Color, int]] = MappingProxyType(
    {
        Color.BLACK: 0,
        Color.BROWN: 1,
        Color.RED: 2,
        Color.ORANGE: 3,
        Color.YELLOW: 4,
        Color.GREEN: 5,
        Color.BLUE: 6,
        Color.VIOLET: 7,
        Color.GREY: 8,
        Color.WHITE: 9,
    }
)
"""Digit value of each digit color."""

MULTIPLIER: Final[Mapping[Color, Decimal]] = MappingProxyType(
    {
        # A digit color multiplies by 10 to the power of its digit.
        **{color: Decimal(10**digit) for color, digit in DIGIT.items()},
        Color.GOLD: Decimal("0.1"),
        Color.SILVER: Decimal("0.01"),
    }
)
"""Factor each multiplier color applies to the digits, in ohms."""

TOLERANCE: Final[Mapping[Color, Decimal]] = MappingProxyType(
    {
        Color.BROWN: Decimal("1"),
        Color.RED: Decimal("2"),
        Color.GREEN: Decimal("0.5"),
        Color.BLUE: Decimal("0.25"),
        Color.VIOLET: Decimal("0.1"),
        Color.GREY: Decimal("0.05"),
        Color.GOLD: Decimal("5"),
        Color.SILVER: Decimal("10"),
    }
)
"""Tolerance of each tolerance color, in percent (±)."""

NO_BAND_TOLERANCE: Final[Decimal] = Decimal("20")
"""Tolerance in percent (±) when there is no tolerance band (3-band resistors)."""

TEMPCO: Final[Mapping[Color, int]] = MappingProxyType(
    {
        Color.BROWN: 100,
        Color.RED: 50,
        Color.ORANGE: 15,
        Color.YELLOW: 25,
        Color.BLUE: 10,
        Color.VIOLET: 5,
    }
)
"""Temperature coefficient of each tempco color, in ppm/K."""

VALID_COLORS: Final[Mapping[Role, frozenset[Color]]] = MappingProxyType(
    {
        Role.DIGIT: frozenset(DIGIT),
        Role.MULTIPLIER: frozenset(MULTIPLIER),
        Role.TOLERANCE: frozenset(TOLERANCE),
        Role.TEMPCO: frozenset(TEMPCO),
    }
)
"""The colors allowed in each role."""

FIRST_DIGIT_COLORS: Final[frozenset[Color]] = VALID_COLORS[Role.DIGIT] - {Color.BLACK}
"""The colors allowed as the first digit: a value never starts with 0."""
