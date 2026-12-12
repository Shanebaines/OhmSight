"""Exact number input shared by the decode modules."""

from decimal import Decimal


def to_decimal(value: Decimal | int, name: str) -> Decimal:
    """Return ``value`` as an exact, finite Decimal.

    Floats are refused: ``4.7`` cannot be stored exactly in binary, so
    ``Decimal(4.7)`` is 4.70000000000000017763568394002504646778106689453125.

    Args:
        value: A Decimal or an int.
        name: The argument's name, used in error messages.

    Returns:
        The value as a Decimal.

    Raises:
        TypeError: If ``value`` is a float, a bool or not a number.
        ValueError: If ``value`` is NaN or infinite.
    """
    if isinstance(value, bool) or not isinstance(value, Decimal | int):
        raise TypeError(
            f"{name} must be a Decimal or an int, not {type(value).__name__}; "
            "floats are not exact, so write Decimal('4.7') instead of 4.7"
        )
    exact = Decimal(value)
    if not exact.is_finite():
        raise ValueError(f"{name} must be a finite number, got {value}")
    return exact
