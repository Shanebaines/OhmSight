"""Synthetic training images of resistors, rendered from the color code.

Each image shows one resistor with a known value on a random background, with
its detector box, band boxes and band colors. Synthetic images are for
training only: their ids start with ``synthetic-`` and
:func:`ohmsight.splits.read_split` refuses them in val and test. The images are
written by ``scripts/make_synthetic.py``. Why it works this way:
docs/decisions/0012-synthetic-images.md.
"""

from ohmsight.synth.config import ConfigError, SynthConfig
from ohmsight.synth.scene import Box, Sample, render_sample, synthetic_id
from ohmsight.synth.values import Value

__all__ = [
    "Box",
    "ConfigError",
    "Sample",
    "SynthConfig",
    "Value",
    "render_sample",
    "synthetic_id",
]
