"""Resistor color-code decoder: pure Python, no ML imports."""

from ohmsight.decode.colors import Color, Role
from ohmsight.decode.decoder import (
    Alternative,
    DecodeResult,
    DecodeStep,
    ObservedBand,
    Orientation,
    decode,
)
from ohmsight.decode.formatting import format_resistance, format_tolerance
from ohmsight.decode.value import (
    InvalidBandsError,
    ResistorValue,
    bands_to_value,
    values_to_bands,
)

__all__ = [
    "Alternative",
    "Color",
    "DecodeResult",
    "DecodeStep",
    "InvalidBandsError",
    "ObservedBand",
    "Orientation",
    "ResistorValue",
    "Role",
    "bands_to_value",
    "decode",
    "format_resistance",
    "format_tolerance",
    "values_to_bands",
]
