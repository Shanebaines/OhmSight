"""Band color classification: inputs, the classical baseline and calibration.

The parts that need no deep-learning library live here, so the API can use
them with numpy and Pillow only:

- ``crops``: cutting a band out of a level resistor crop, as the classifiers
  see it;
- ``whitebalance``: optional gray-world white balance;
- ``baseline``: the classical control (CIELAB features and k nearest
  neighbors);
- ``calibration``: temperature scaling, the expected calibration error, and
  probabilities in the decoder's format.

The CNN classifier is trained by ``ohmsight.train.color``. Both classifiers
give one score per color of ``CLASSES``, in that order. Why it works this
way: docs/decisions/0017-color-classifier.md.
"""

from typing import Final

from ohmsight.decode.colors import Color

CLASSES: Final[tuple[Color, ...]] = tuple(Color)
"""The 12 band colors, in the order of every classifier's outputs."""
