"""Convert between color bands and a resistor's value, both ways.

Band layouts (IEC 60062), read from the end the digits start at:

- 3 bands: digit, digit, multiplier (no tolerance band: ±20%)
- 4 bands: digit, digit, multiplier, tolerance
- 5 bands: digit, digit, digit, multiplier, tolerance
- 6 bands: digit, digit, digit, multiplier, tolerance, tempco

Arithmetic is exact: the digits form an int and the multiplier is a power of
ten held as a Decimal. For a given number of bands, each valid band
sequence has one value and each value has one band sequence, so the two
functions are inverses.
"""

from collections.abc import Collection, Mapping, Sequence
from decimal import Decimal
from types import MappingProxyType
from typing import Final, NamedTuple

from ohmsight.decode._numbers import to_decimal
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
from ohmsight.decode.formatting import format_resistance, format_tolerance

BAND_LAYOUTS: Final[Mapping[int, tuple[Role, ...]]] = MappingProxyType(
    {
        3: (Role.DIGIT, Role.DIGIT, Role.MULTIPLIER),
        4: (Role.DIGIT, Role.DIGIT, Role.MULTIPLIER, Role.TOLERANCE),
        5: (Role.DIGIT, Role.DIGIT, Role.DIGIT, Role.MULTIPLIER, Role.TOLERANCE),
        6: (
            Role.DIGIT,
            Role.DIGIT,
            Role.DIGIT,
            Role.MULTIPLIER,
            Role.TOLERANCE,
            Role.TEMPCO,
        ),
    }
)
"""The role of each band position, by number of bands."""

# Reverse lookups for values_to_bands. Each map above is one-to-one.
_DIGIT_COLOR: Final = {digit: color for color, digit in DIGIT.items()}
_MULTIPLIER_COLOR: Final = {
    factor.adjusted(): color for color, factor in MULTIPLIER.items()
}
_TOLERANCE_COLOR: Final = {percent: color for color, percent in TOLERANCE.items()}
_TEMPCO_COLOR: Final = {ppm: color for color, ppm in TEMPCO.items()}


class InvalidBandsError(ValueError):
    """A band sequence that is not a valid resistor color code."""


class ResistorValue(NamedTuple):
    """What a band sequence means.

    Attributes:
        ohms: Resistance in ohms, exact.
        tolerance: Tolerance in percent: ``Decimal("5")`` means ±5%.
        tempco: Temperature coefficient in ppm/K, or None if the resistor has
            no tempco band (fewer than 6 bands).
    """

    ohms: Decimal
    tolerance: Decimal
    tempco: int | None


def _names(colors: Collection[Color]) -> str:
    """List colors in the order of the Color enum, for error messages."""
    return ", ".join(color for color in Color if color in colors)


def _parse(bands: Sequence[Color | str]) -> tuple[Color, ...]:
    """Turn color names into Colors, refusing anything else."""
    colors = []
    for position, band in enumerate(bands, start=1):
        try:
            colors.append(Color(band))
        except ValueError:
            raise InvalidBandsError(
                f"band {position} is {band!r}, which is not a color; "
                f"the colors are: {_names(list(Color))}"
            ) from None
    return tuple(colors)


def bands_to_value(bands: Sequence[Color | str]) -> ResistorValue:
    """Decode a band sequence into resistance, tolerance and tempco.

    The bands are read from the end the digits start at. Choosing which end
    that is (orientation) is the decoder's job, not this function's.

    Args:
        bands: 3 to 6 Colors, or their names such as ``"yellow"``.

    Returns:
        The decoded value. ``yellow, violet, red, gold`` gives
        ``ResistorValue(ohms=Decimal("4700"), tolerance=Decimal("5"),
        tempco=None)``.

    Raises:
        InvalidBandsError: If there are not 3 to 6 bands, a band is not a
            color, a color is not allowed in its position, or the first
            digit is black.
    """
    colors = _parse(bands)
    layout = BAND_LAYOUTS.get(len(colors))
    if layout is None:
        raise InvalidBandsError(f"expected 3, 4, 5 or 6 bands, got {len(colors)}")

    for position, (color, role) in enumerate(zip(colors, layout, strict=True), 1):
        if color not in VALID_COLORS[role]:
            raise InvalidBandsError(
                f"band {position} ({role}) cannot be {color}; "
                f"{role} colors are: {_names(VALID_COLORS[role])}"
            )
    if colors[0] not in FIRST_DIGIT_COLORS:
        raise InvalidBandsError(
            f"band 1 (digit) cannot be {colors[0]}: a value never starts with 0"
        )

    digit_count = layout.count(Role.DIGIT)
    significand = 0
    for color in colors[:digit_count]:
        significand = significand * 10 + DIGIT[color]
    # After the digits, each role appears at most once.
    rest = dict(zip(layout[digit_count:], colors[digit_count:], strict=True))

    return ResistorValue(
        ohms=significand * MULTIPLIER[rest[Role.MULTIPLIER]],
        tolerance=(
            TOLERANCE[rest[Role.TOLERANCE]]
            if Role.TOLERANCE in rest
            else NO_BAND_TOLERANCE
        ),
        tempco=TEMPCO[rest[Role.TEMPCO]] if Role.TEMPCO in rest else None,
    )


def _significant_digits(value: Decimal) -> tuple[list[int], int]:
    """Split a positive value into digits and exponent, without trailing zeros.

    ``Decimal("4700")`` gives ``([4, 7], 2)``: 47 x 10^2. Exact for any
    number of digits, unlike ``Decimal.normalize``, which rounds.
    """
    _, digit_tuple, exponent = value.as_tuple()
    assert isinstance(exponent, int)  # only NaN and infinity have str exponents
    digits = list(digit_tuple)
    while len(digits) > 1 and digits[-1] == 0:
        digits.pop()
        exponent += 1
    return digits, exponent


def values_to_bands(
    ohms: Decimal | int,
    tolerance: Decimal | int,
    band_count: int,
    *,
    tempco: int | None = None,
) -> tuple[Color, ...]:
    """Encode a value as its band sequence: the inverse of bands_to_value.

    Used by tests and the synthetic image generator.

    Args:
        ohms: Resistance in ohms, as a Decimal or an int (no floats).
        tolerance: Tolerance in percent. Must be 20 for 3 bands, and a
            tolerance color's value for 4 to 6 bands.
        band_count: 3, 4, 5 or 6.
        tempco: Temperature coefficient in ppm/K. Required for 6 bands, and
            not allowed for fewer.

    Returns:
        The colors, from the end the digits start at. ``values_to_bands(4700,
        5, 4)`` gives ``(YELLOW, VIOLET, RED, GOLD)``.

    Raises:
        TypeError: If ``ohms`` or ``tolerance`` is a float.
        ValueError: If the value cannot be shown with ``band_count`` bands:
            too many significant digits, out of range, no color for the
            tolerance or tempco, or a tempco that does not fit the band count.
    """
    layout = BAND_LAYOUTS.get(band_count)
    if layout is None:
        raise ValueError(f"band_count must be 3, 4, 5 or 6, got {band_count}")
    value = to_decimal(ohms, "ohms")
    if value <= 0:
        raise ValueError(f"ohms must be more than 0, got {ohms}")
    percent = to_decimal(tolerance, "tolerance")

    digit_count = layout.count(Role.DIGIT)
    digits, exponent = _significant_digits(value)
    if len(digits) > digit_count:
        raise ValueError(
            f"{format_resistance(value)} has {len(digits)} significant digits, but a "
            f"{band_count}-band resistor shows {digit_count}"
        )
    padding = digit_count - len(digits)
    digits += [0] * padding
    exponent -= padding
    if exponent not in _MULTIPLIER_COLOR:
        smallest = 10 ** (digit_count - 1) * MULTIPLIER[Color.SILVER]
        largest = (10**digit_count - 1) * MULTIPLIER[Color.WHITE]
        raise ValueError(
            f"{format_resistance(value)} is out of range for {band_count} bands: "
            f"{format_resistance(smallest)} to {format_resistance(largest)}"
        )
    bands = [_DIGIT_COLOR[digit] for digit in digits]
    bands.append(_MULTIPLIER_COLOR[exponent])

    if Role.TOLERANCE in layout:
        if percent not in _TOLERANCE_COLOR:
            raise ValueError(
                f"no tolerance color stands for {format_tolerance(percent)}; "
                "the tolerance colors stand for: "
                + ", ".join(format_tolerance(p) for p in TOLERANCE.values())
            )
        bands.append(_TOLERANCE_COLOR[percent])
    elif percent != NO_BAND_TOLERANCE:
        raise ValueError(
            f"a {band_count}-band resistor is always "
            f"{format_tolerance(NO_BAND_TOLERANCE)}, got {format_tolerance(percent)}"
        )

    if Role.TEMPCO in layout:
        if tempco is None or tempco not in _TEMPCO_COLOR:
            raise ValueError(
                f"a {band_count}-band resistor needs a tempco band; got "
                f"tempco={tempco}, expected one of (ppm/K): "
                + ", ".join(str(ppm) for ppm in TEMPCO.values())
            )
        bands.append(_TEMPCO_COLOR[tempco])
    elif tempco is not None:
        raise ValueError(
            f"only 6-band resistors have a tempco band; got tempco={tempco} "
            f"for {band_count} bands"
        )

    return tuple(bands)
