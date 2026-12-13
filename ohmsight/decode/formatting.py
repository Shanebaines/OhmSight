"""Human-readable text for resistance and tolerance values."""

from decimal import Decimal
from typing import Final

from ohmsight.decode._numbers import to_decimal

OHM: Final[str] = "Ω"
"""Greek capital omega, the character Unicode recommends for the ohm.

The separate OHM SIGN (U+2126) is a legacy duplicate that normalizes to it.
"""

# Largest prefix first: the first one the value reaches is used.
_PREFIXES: Final[tuple[tuple[Decimal, int, str], ...]] = (
    (Decimal(10**9), 9, "G"),
    (Decimal(10**6), 6, "M"),
    (Decimal(10**3), 3, "k"),
)


def _plain(value: Decimal) -> str:
    """Write ``value`` in fixed-point notation without trailing zeros."""
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def format_resistance(ohms: Decimal | int) -> str:
    """Format a resistance with an SI prefix, for example ``"4.7 kΩ"``.

    The number keeps every significant digit of ``ohms`` and drops trailing
    zeros, so ``Decimal("4700")`` gives ``"4.7 kΩ"`` and ``1000`` gives
    ``"1 kΩ"``. Values from color bands have at most three significant
    digits, so nothing is rounded. Values under 1 kΩ use plain ohms,
    including those under 1 Ω (``"0.1 Ω"``).

    Args:
        ohms: The resistance in ohms, zero or more.

    Returns:
        The formatted resistance.

    Raises:
        TypeError: If ``ohms`` is a float, which cannot hold 4.7 exactly.
        ValueError: If ``ohms`` is negative, NaN or infinite.
    """
    value = to_decimal(ohms, "ohms")
    if value < 0:
        raise ValueError(f"ohms cannot be negative, got {ohms}")
    value = value.copy_abs()  # turns -0 into 0
    for threshold, exponent, prefix in _PREFIXES:
        if value >= threshold:
            return f"{_plain(value.scaleb(-exponent))} {prefix}{OHM}"
    return f"{_plain(value)} {OHM}"


def format_tolerance(percent: Decimal | int) -> str:
    """Format a tolerance in percent, for example ``"±5%"`` or ``"±0.25%"``.

    Args:
        percent: The tolerance in percent, zero or more.

    Returns:
        The formatted tolerance.

    Raises:
        TypeError: If ``percent`` is a float.
        ValueError: If ``percent`` is negative, NaN or infinite.
    """
    value = to_decimal(percent, "percent")
    if value < 0:
        raise ValueError(f"percent cannot be negative, got {percent}")
    return f"±{_plain(value.copy_abs())}%"
