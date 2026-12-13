"""Draw a random standard resistor value and its color bands.

The value comes from E24 or E96 (IEC 60063), the bands from
:func:`ohmsight.decode.values_to_bands`, so every synthetic label follows the
same color code as the decoder. Each value is standard for its tolerance (the
decoder's E-series prior is 1), as on real resistors.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Final

import numpy as np

from ohmsight.decode import Color, values_to_bands
from ohmsight.decode.eseries import MANTISSAS, PRIOR_STANDARD, ESeries, prior
from ohmsight.synth.config import SynthConfig, Weights

FOUR_BAND_TOLERANCES: Final[Weights] = (("5", 0.8), ("10", 0.2))
"""Tolerances (percent) of 4-band values and their weights: gold and silver."""

FIVE_BAND_TOLERANCES: Final[Weights] = (
    ("1", 0.6),
    ("2", 0.15),
    ("0.5", 0.1),
    ("0.25", 0.1),
    ("0.1", 0.05),
)
"""Tolerances of 5-band values: brown, red, green, blue and violet."""


@dataclass(frozen=True)
class Value:
    """A resistor value and the bands that show it.

    Attributes:
        ohms: Resistance in ohms, exact.
        tolerance: Tolerance in percent.
        series: The E series the value was drawn from.
        bands: The band colors, from the end the digits start at.
    """

    ohms: Decimal
    tolerance: Decimal
    series: ESeries
    bands: tuple[Color, ...]


def pick(rng: np.random.Generator, weights: Weights) -> str:
    """Draw one name, with probability in proportion to its weight."""
    names = [name for name, _ in weights]
    shares = np.array([weight for _, weight in weights], dtype=float)
    return names[int(rng.choice(len(names), p=shares / shares.sum()))]


def _standard(series: ESeries, tolerance: Decimal) -> Sequence[Decimal]:
    """The mantissas of a series that are standard for a tolerance.

    All of them, except that a ±10% value must also be in E12.
    """
    return [m for m in MANTISSAS[series] if prior(m, tolerance) == PRIOR_STANDARD]


def random_value(rng: np.random.Generator, config: SynthConfig) -> Value:
    """Draw a series, band count, tolerance, decade and value.

    Args:
        rng: The image's random generator.
        config: The settings (series weights, 5-band share, decades).

    Returns:
        The value and its bands: 4 bands for some E24 values, else 5.
    """
    series = ESeries(pick(rng, config.series))
    five = series is ESeries.E96 or rng.random() < config.e24_five_band
    band_count = 5 if five else 4
    tolerance = Decimal(
        pick(rng, FIVE_BAND_TOLERANCES if five else FOUR_BAND_TOLERANCES)
    )
    # 4 bands show 0.10 ohm (silver multiplier) and up, 5 bands 1.00 ohm.
    low = max(config.decades[0], band_count - 5)
    decade = int(rng.integers(low, max(low, config.decades[1]) + 1))
    mantissas = _standard(series, tolerance)
    ohms = mantissas[int(rng.integers(len(mantissas)))].scaleb(decade)
    return Value(ohms, tolerance, series, values_to_bands(ohms, tolerance, band_count))
