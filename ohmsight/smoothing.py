"""Steady the readings of a video stream: a weighted vote and a lock.

A webcam gives one result per frame, and single frames flicker: blur, glare
or a finger in the way can change a band's color for a frame or two.
``smooth`` keeps the last ``window`` readings (default 12) and reports the
value they support best:

- **Vote.** Each reading votes for its value with its confidence as the
  weight. A frame without a value (no resistor, too few bands, ...) votes for
  nothing but still takes its place in the window, so a resistor that leaves
  the camera fades out. The value with the largest total weight wins; on
  equal weights, the one read most recently. Its support is that weight
  divided by the number of readings in the window: 1 when every frame read
  it with full confidence.
- **Lock.** When the same value is read ``lock_after`` times in a row
  (default 8), the stream is locked on it, and the readout can stay still.
  Another value, or a frame without one, ends the run and the lock. While
  locked, the locked value is shown even if the weights favor another.

The state is an immutable ``Smoothed``. ``smooth(state, reading)`` returns
the next state and changes nothing, so each stream keeps its own and nothing
is shared between threads.
"""

from dataclasses import dataclass
from typing import Final

from ohmsight.pipeline import PipelineResult

WINDOW: Final = 12
"""Readings the vote looks at: the latest and the 11 before it."""
LOCK_AFTER: Final = 8
"""Readings in a row of one value that lock the stream on it."""


@dataclass(frozen=True)
class Reading:
    """One frame's reading.

    Attributes:
        value: The value read, as text (``DecodeResult.text``, such as
            ``"4.7 kΩ ±5%"``); None if the frame gave no value.
        confidence: The weight of the frame's vote, 0 to 1.
    """

    value: str | None
    confidence: float = 1.0

    def __post_init__(self) -> None:
        """Check the confidence.

        Raises:
            ValueError: If the confidence is not from 0 to 1.
        """
        if not 0 <= self.confidence <= 1:  # also refuses NaN
            raise ValueError(f"confidence must be from 0 to 1, got {self.confidence}")

    @classmethod
    def of(cls, result: PipelineResult) -> "Reading":
        """Return a pipeline result's reading.

        A decoded value votes with the overall confidence, also when the
        pipeline flagged it as low confidence: its low weight is what keeps
        it from winning. A result without a decoded value gives no value.
        """
        if result.decoded is None or result.confidence is None:
            return cls(None, 0.0)
        return cls(result.decoded.text, result.confidence.overall)


@dataclass(frozen=True)
class Smoothing:
    """How a stream is smoothed.

    Attributes:
        window: Readings the vote looks at, the latest included.
        lock_after: Readings in a row of one value that lock the stream.
    """

    window: int = WINDOW
    lock_after: int = LOCK_AFTER

    def __post_init__(self) -> None:
        """Check the settings.

        Raises:
            ValueError: If a setting is not a positive whole number.
        """
        for name in ("window", "lock_after"):
            value = getattr(self, name)
            if isinstance(value, bool) or not (isinstance(value, int) and value >= 1):
                raise ValueError(
                    f"{name} must be a positive whole number, got {value!r}"
                )


@dataclass(frozen=True)
class Smoothed:
    """A stream's state after its latest reading, and what to show.

    ``Smoothed()`` is the state of a new stream.

    Attributes:
        recent: The last ``window`` readings, oldest first.
        streak: Readings in a row, up to the latest, that gave the latest
            one's value; 0 if the latest gave none.
        value: The value to show: the locked value, or else the vote's
            winner; None if no reading in the window has a value with weight.
        support: The value's total weight divided by the readings in the
            window, 0 to 1.
        votes: Readings in the window that gave the value.
        locked: True while the latest ``lock_after`` readings or more all
            gave the same value.
    """

    recent: tuple[Reading, ...] = ()
    streak: int = 0
    value: str | None = None
    support: float = 0.0
    votes: int = 0
    locked: bool = False


def smooth(
    state: Smoothed, reading: Reading, settings: Smoothing | None = None
) -> Smoothed:
    """Add one reading to a stream.

    Args:
        state: The stream so far (``Smoothed()`` for a new one).
        reading: The latest frame's reading (``Reading.of(result)``).
        settings: Window and lock length; the defaults (12 and 8) if None.

    Returns:
        The stream's next state, with the value to show.
    """
    settings = settings or Smoothing()
    if reading.value is None:
        streak = 0
    elif state.recent and state.recent[-1].value == reading.value:
        streak = state.streak + 1
    else:
        streak = 1
    recent = (*state.recent, reading)[-settings.window :]

    weights: dict[str, float] = {}
    votes: dict[str, int] = {}
    latest: dict[str, int] = {}
    for position, past in enumerate(recent):
        if past.value is not None:
            weights[past.value] = weights.get(past.value, 0.0) + past.confidence
            votes[past.value] = votes.get(past.value, 0) + 1
            latest[past.value] = position

    locked = streak >= settings.lock_after
    if locked:
        value = reading.value
    else:
        candidates = [v for v, weight in weights.items() if weight > 0]
        value = (
            max(candidates, key=lambda v: (weights[v], latest[v]))
            if candidates
            else None
        )
    if value is None:
        return Smoothed(recent, streak)
    return Smoothed(
        recent=recent,
        streak=streak,
        value=value,
        support=weights[value] / len(recent),
        votes=votes[value],
        locked=locked,
    )
