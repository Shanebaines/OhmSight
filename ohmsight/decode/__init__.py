"""Resistor color-code decoder: pure Python, no ML imports."""

from ohmsight.decode.colors import Color, Role
from ohmsight.decode.formatting import format_resistance, format_tolerance
from ohmsight.decode.value import (
    InvalidBandsError,
    ResistorValue,
    bands_to_value,
    values_to_bands,
)

__all__ = [
    "Color",
    "InvalidBandsError",
    "ResistorValue",
    "Role",
    "bands_to_value",
    "format_resistance",
    "format_tolerance",
    "values_to_bands",
]
