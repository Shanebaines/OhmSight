"""Temperature scaling: probabilities that mean what they say.

A classifier trained with cross-entropy is often overconfident: of the bands
it calls red with probability 0.95, fewer than 95% are red. The decoder
multiplies band probabilities and flags a reading as unsure when the best
value is not clearly ahead, so it needs probabilities that are right on
average, not only the right top color.

Temperature scaling (Guo et al., 2017, "On Calibration of Modern Neural
Networks") divides every logit by one number ``T`` before the softmax. ``T``
is fitted on the **validation split only**, by minimizing the negative log
likelihood. It never changes which color is ranked first, so accuracy stays
the same. The **expected calibration error** (ECE) measures the gap between
confidence and accuracy: predictions are put into equal-width bins by their
top probability, and the gaps between each bin's accuracy and mean
confidence are averaged, weighted by bin size.

``decoder_probabilities`` turns one row of calibrated probabilities into the
decoder's input: a mapping from each ``Color`` to its probability. Why:
docs/decisions/0017-color-classifier.md.
"""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from ohmsight.color import CLASSES
from ohmsight.decode.colors import Color

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

ECE_BINS: Final = 15
"""Bins of the expected calibration error, as in Guo et al. (2017)."""
TEMPERATURE_RANGE: Final = (0.05, 20.0)
"""The temperatures the fit searches; outside them a model is broken, not
miscalibrated."""
_GOLDEN: Final = (math.sqrt(5) - 1) / 2
_FIT_STEPS: Final = 80  # golden-section steps: the interval shrinks to 1e-17


def _checked(
    logits: npt.ArrayLike, labels: npt.ArrayLike
) -> tuple[FloatArray, IntArray]:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] < 2:
        raise ValueError(f"logits must have shape (n, classes), n >= 1, got {z.shape}")
    if y.shape != (z.shape[0],):
        raise ValueError(f"labels must have shape ({z.shape[0]},), got {y.shape}")
    if not np.all(np.isfinite(z)):
        raise ValueError("logits must be finite")
    if not np.issubdtype(y.dtype, np.integer) or y.min() < 0 or y.max() >= z.shape[1]:
        raise ValueError(f"labels must be class numbers from 0 to {z.shape[1] - 1}")
    return z, y.astype(np.int64)


def _checked_temperature(temperature: float) -> float:
    if not (math.isfinite(temperature) and temperature > 0):
        raise ValueError(f"temperature must be a positive number, got {temperature}")
    return float(temperature)


def log_softmax(logits: npt.ArrayLike, temperature: float = 1.0) -> FloatArray:
    """Return log probabilities of ``logits / temperature``, row by row.

    Raises:
        ValueError: If the temperature is not a positive number.
    """
    z = np.asarray(logits, dtype=np.float64) / _checked_temperature(temperature)
    shifted = z - z.max(axis=-1, keepdims=True)
    return np.asarray(
        shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True)),
        dtype=np.float64,
    )


def softmax(logits: npt.ArrayLike, temperature: float = 1.0) -> FloatArray:
    """Return probabilities of ``logits / temperature``; each row sums to 1.

    Raises:
        ValueError: If the temperature is not a positive number.
    """
    return np.exp(log_softmax(logits, temperature))


def _nll_terms(z: FloatArray, y: IntArray, beta: float) -> FloatArray:
    """Return each row's negative log likelihood at inverse temperature ``beta``.

    It is ``log(sum_j exp(beta * (z_j - z_y)))``. With the label's own term
    taken out, that is ``log1p`` of the rest when no other logit is larger,
    which stays exact even when the rest is far below float precision (a
    confident, correct prediction): a likelihood that rounds to 0 would leave
    the temperature fit with nothing to compare.
    """
    rows = np.arange(len(y))
    d = beta * (z - z[rows, y][:, None])
    d[rows, y] = -np.inf
    top = np.maximum(d.max(axis=1), 0.0)
    rest = np.exp(d - top[:, None]).sum(axis=1)
    with np.errstate(divide="ignore"):
        return np.where(top > 0, top + np.log(np.exp(-top) + rest), np.log1p(rest))


def nll(
    logits: npt.ArrayLike, labels: npt.ArrayLike, temperature: float = 1.0
) -> float:
    """Return the mean negative log likelihood of the labels.

    Raises:
        ValueError: If the shapes do not fit, a label is not a class number,
            or the temperature is not a positive number.
    """
    z, y = _checked(logits, labels)
    return float(_nll_terms(z, y, 1 / _checked_temperature(temperature)).mean())


def fit_temperature(logits: npt.ArrayLike, labels: npt.ArrayLike) -> float:
    """Find the temperature with the lowest negative log likelihood.

    The likelihood is searched over ``1 / T`` within ``TEMPERATURE_RANGE``:
    as a function of ``1 / T`` it is convex, so a golden-section search finds
    its minimum.

    Args:
        logits: The validation logits, shape (n, classes).
        labels: The true class of each row.

    Returns:
        The fitted temperature.

    Raises:
        ValueError: If the shapes do not fit or a label is not a class number.
    """
    z, y = _checked(logits, labels)

    def loss(beta: float) -> float:
        return float(_nll_terms(z, y, beta).mean())

    low, high = 1 / TEMPERATURE_RANGE[1], 1 / TEMPERATURE_RANGE[0]
    a = high - _GOLDEN * (high - low)
    b = low + _GOLDEN * (high - low)
    loss_a, loss_b = loss(a), loss(b)
    for _ in range(_FIT_STEPS):
        if loss_a <= loss_b:
            high, b, loss_b = b, a, loss_a
            a = high - _GOLDEN * (high - low)
            loss_a = loss(a)
        else:
            low, a, loss_a = a, b, loss_b
            b = low + _GOLDEN * (high - low)
            loss_b = loss(b)
    return float(2 / (low + high))


def expected_calibration_error(
    probabilities: npt.ArrayLike, labels: npt.ArrayLike, bins: int = ECE_BINS
) -> float:
    """Return the expected calibration error of predicted probabilities.

    Each prediction goes into one of ``bins`` equal-width bins by its top
    probability (bin ``i`` holds confidences above ``i / bins`` up to
    ``(i + 1) / bins``). The ECE is the mean over bins of
    ``|accuracy - mean confidence|``, weighted by the share of predictions in
    the bin. 0 is perfectly calibrated.

    Raises:
        ValueError: If the shapes do not fit, a label is not a class number,
            or ``bins`` is less than 1.
    """
    if bins < 1:
        raise ValueError(f"bins must be at least 1, got {bins}")
    p, y = _checked(probabilities, labels)
    confidence = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    index = np.clip(np.ceil(confidence * bins).astype(np.int64) - 1, 0, bins - 1)
    total = 0.0
    for b in np.unique(index):
        members = index == b
        gap = abs(correct[members].mean() - confidence[members].mean())
        total += members.mean() * gap
    return float(total)


@dataclass(frozen=True)
class Calibration:
    """A fitted temperature and how calibrated the model was before and after.

    Attributes:
        temperature: Divide the logits by this before the softmax.
        samples: Predictions it was fitted on.
        fitted_on: What those were, such as ``synthetic holdout`` or ``val``.
        ece_before: Expected calibration error at temperature 1.
        ece_after: Expected calibration error at ``temperature``.
        nll_before: Negative log likelihood at temperature 1.
        nll_after: Negative log likelihood at ``temperature``.
        bins: Bins of the calibration error.
    """

    temperature: float
    samples: int
    fitted_on: str
    ece_before: float
    ece_after: float
    nll_before: float
    nll_after: float
    bins: int = ECE_BINS

    def probabilities(self, logits: npt.ArrayLike) -> FloatArray:
        """Return calibrated probabilities; each row sums to 1."""
        return softmax(logits, self.temperature)

    def save(self, path: Path) -> None:
        """Write the calibration as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        """Read a calibration written by ``save``.

        Raises:
            ValueError: If the file is not a calibration or its temperature is
                not a positive number.
        """
        data = json.loads(path.read_text(encoding="utf-8"))
        try:
            calibration = cls(**data)
        except TypeError as error:
            raise ValueError(f"{path} is not a calibration: {error}") from error
        _checked_temperature(calibration.temperature)
        return calibration


def calibrate(
    logits: npt.ArrayLike,
    labels: npt.ArrayLike,
    fitted_on: str,
    bins: int = ECE_BINS,
) -> Calibration:
    """Fit a temperature on validation logits and measure it.

    Args:
        logits: The validation logits, shape (n, classes).
        labels: The true class of each row.
        fitted_on: What the logits are, for the record.
        bins: Bins of the calibration error.

    Returns:
        The temperature with the calibration error and likelihood at
        temperature 1 and at the fitted temperature.
    """
    z, y = _checked(logits, labels)
    temperature = fit_temperature(z, y)
    return Calibration(
        temperature=temperature,
        samples=len(y),
        fitted_on=fitted_on,
        ece_before=expected_calibration_error(softmax(z), y, bins),
        ece_after=expected_calibration_error(softmax(z, temperature), y, bins),
        nll_before=nll(z, y),
        nll_after=nll(z, y, temperature),
        bins=bins,
    )


def decoder_probabilities(row: Sequence[float] | FloatArray) -> dict[Color, float]:
    """Turn one row of probabilities into the decoder's input.

    Args:
        row: One probability per color of ``CLASSES``, in that order.

    Returns:
        Each ``Color`` with its probability, as ``ObservedBand.probabilities``
        takes it.

    Raises:
        ValueError: If the row has the wrong length or a value is negative or
            not finite.
    """
    values = np.asarray(row, dtype=np.float64)
    if values.shape != (len(CLASSES),):
        raise ValueError(f"expected {len(CLASSES)} probabilities, got {values.shape}")
    if not np.all(np.isfinite(values) & (values >= 0)):
        raise ValueError("probabilities must be finite and at least 0")
    return {color: float(value) for color, value in zip(CLASSES, values, strict=True)}
