"""The probabilistic decoder."""

import time
from collections.abc import Iterator
from decimal import Decimal

import coverage
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ohmsight.decode import (
    Color,
    InvalidBandsError,
    ObservedBand,
    Orientation,
    Role,
    bands_to_value,
    decode,
    values_to_bands,
)
from ohmsight.decode.decoder import MAX_ALTERNATIVES, ORIENTATION_GAP_AGAINST
from ohmsight.decode.eseries import MANTISSAS, ESeries

FORWARD, REVERSED = Orientation.FORWARD, Orientation.REVERSED


def one_hot(names: str, gaps: list[float] | None = None) -> list[ObservedBand]:
    """Bands with certain colors. ``gaps`` are the n - 1 gaps between bands."""
    colors = names.split()
    gaps_before = [None, *gaps] if gaps is not None else [None] * len(colors)
    return [
        ObservedBand({color: 1.0}, gap)
        for color, gap in zip(colors, gaps_before, strict=True)
    ]


def flipped(bands: list[ObservedBand]) -> list[ObservedBand]:
    """The same resistor seen from the other end: band order and gaps reversed."""
    between = [band.gap_before for band in bands[1:]]
    return [
        ObservedBand(band.probabilities, gap)
        for band, gap in zip(bands[::-1], [None, *between[::-1]], strict=True)
    ]


# --- Known examples ------------------------------------------------------------

KNOWN = [
    # bands, gaps (the tolerance band is set apart), ohms, tolerance %, text
    ("yellow violet red gold", [1, 1, 2], "4700", "5", "4.7 kΩ ±5%"),
    ("red red brown gold", [1, 1, 2], "220", "5", "220 Ω ±5%"),
    ("brown black green gold", [1, 1, 2], "1000000", "5", "1 MΩ ±5%"),
    ("brown black black red brown", [1, 1, 1, 2], "10000", "1", "10 kΩ ±1%"),
]


@pytest.mark.parametrize("orientation", [FORWARD, REVERSED])
@pytest.mark.parametrize(
    ("names", "gaps", "ohms", "tolerance", "text"), KNOWN, ids=[k[0] for k in KNOWN]
)
def test_known_examples_one_hot_in_both_directions(
    names: str,
    gaps: list[float],
    ohms: str,
    tolerance: str,
    text: str,
    orientation: Orientation,
) -> None:
    bands = one_hot(names, gaps)
    if orientation is REVERSED:
        bands = flipped(bands)

    result = decode(bands)

    assert (result.ohms, result.tolerance, result.tempco) == (
        Decimal(ohms),
        Decimal(tolerance),
        None,
    )
    assert result.text == text
    assert result.orientation is orientation
    assert result.bands == tuple(Color(name) for name in names.split())
    assert not result.unsure


@pytest.mark.parametrize("orientation", [FORWARD, REVERSED])
@pytest.mark.parametrize("names", [k[0] for k in KNOWN if k[0].endswith("gold")])
def test_gold_ended_examples_need_no_gaps(names: str, orientation: Orientation) -> None:
    bands = one_hot(names)
    result = decode(bands if orientation is FORWARD else flipped(bands))
    assert result.orientation is orientation
    assert result.confidence == 1.0
    assert result.alternatives == ()


def test_five_band_brown_tolerance_without_gaps_is_unsure() -> None:
    # Read backwards, brown black black red brown is brown red black black
    # brown: 120 Ω ±1%, also a standard value. Only the gap can tell.
    result = decode(one_hot("brown black black red brown"))
    assert result.unsure
    assert result.confidence == pytest.approx(0.5)
    assert {result.text, result.alternatives[0].text} == {"10 kΩ ±1%", "120 Ω ±1%"}


def test_wider_gap_before_tolerance_decides_orientation() -> None:
    result = decode(flipped(one_hot("brown black black red brown", [1, 1, 1, 2])))
    assert result.text == "10 kΩ ±1%"
    assert result.orientation is REVERSED
    assert result.alternatives[0].text == "120 Ω ±1%"
    assert result.alternatives[0].score == pytest.approx(
        ORIENTATION_GAP_AGAINST / (1 + ORIENTATION_GAP_AGAINST)
    )


def test_readings_that_agree_add_up() -> None:
    # A palindrome reads 100 Ω ±1% both ways. The gaps favour the reversed
    # reading, but both give the same value, so the confidence is 1.
    result = decode(one_hot("brown black black black brown", [2, 1, 1, 1]))
    assert result.text == "100 Ω ±1%"
    assert result.orientation is REVERSED
    assert result.confidence == 1.0


def test_three_bands_read_as_twenty_percent() -> None:
    result = decode(one_hot("yellow violet red"))
    assert result.text == "4.7 kΩ ±20%"
    assert result.band_count == 3
    assert [step.role for step in result.steps] == [
        Role.DIGIT,
        Role.DIGIT,
        Role.MULTIPLIER,
    ]


def test_six_bands_with_temperature_coefficient() -> None:
    result = decode(one_hot("yellow violet black red brown red", [1, 1, 1, 2, 1]))
    assert result.text == "47 kΩ ±1%, 50 ppm/K"
    assert (result.tempco, result.band_count) == (50, 6)
    assert result.steps[3].equation == "470 × 100 = 47,000 Ω"
    assert result.steps[-1].meaning == "50 ppm/K"
    assert result.steps[-1].equation == "47 kΩ ±1%, 50 ppm/K"


# --- Steps for the UI ----------------------------------------------------------


def test_steps_explain_each_band() -> None:
    result = decode(flipped(one_hot("yellow violet red gold")))
    assert [
        (step.band, step.color, step.role, step.meaning, step.equation)
        for step in result.steps
    ] == [
        (3, Color.YELLOW, Role.DIGIT, "digit 4", "4"),
        (2, Color.VIOLET, Role.DIGIT, "digit 7", "47"),
        (1, Color.RED, Role.MULTIPLIER, "× 100", "47 × 100 = 4,700 Ω"),
        (0, Color.GOLD, Role.TOLERANCE, "±5%", "4.7 kΩ ±5%"),
    ]
    assert all(step.probability == 1.0 for step in result.steps)


def test_steps_show_fractional_multipliers() -> None:
    result = decode(one_hot("brown black silver silver"))
    assert result.steps[2].equation == "10 × 0.01 = 0.1 Ω"
    assert result.text == "0.1 Ω ±10%"


# --- Priors --------------------------------------------------------------------


def test_brown_red_confusion_is_fixed_by_the_e_series_prior() -> None:
    bands = one_hot("red red brown gold")
    bands[1] = ObservedBand({"brown": 0.55, "red": 0.45})
    # Hard labels would read red brown brown gold: 210 Ω, not a standard value.
    assert bands_to_value(["red", "brown", "brown", "gold"]).ohms == 210

    result = decode(bands)

    assert result.text == "220 Ω ±5%"
    assert result.alternatives[0].text == "210 Ω ±5%"
    assert result.alternatives[0].score < result.confidence


def test_without_the_e_series_prior_the_most_likely_colors_win() -> None:
    bands = one_hot("red red brown gold")
    bands[1] = ObservedBand({"brown": 0.55, "red": 0.45})

    result = decode(bands, e_series_prior=False)

    # 0.55 against 0.45: with every value weighing 1, 210 Ω wins.
    assert result.text == "210 Ω ±5%"
    assert result.confidence == pytest.approx(0.55)
    assert result.alternatives[0].text == "220 Ω ±5%"


def test_gold_first_is_read_from_the_other_end() -> None:
    result = decode(one_hot("gold red violet yellow"))
    assert result.text == "4.7 kΩ ±5%"
    assert result.orientation is REVERSED
    assert result.bands[0] is Color.YELLOW
    assert result.confidence == 1.0


def test_gold_at_both_ends_is_rejected() -> None:
    with pytest.raises(InvalidBandsError, match="no valid reading"):
        decode(one_hot("gold yellow violet gold"))


def test_gold_or_silver_last_decides_orientation() -> None:
    # brown black orange gold (10 kΩ ±5%), given from the gold end, and the
    # gold band looks a little more yellow than gold. In input order it would
    # read yellow orange black brown: 43 Ω ±1%, also a standard value.
    bands = [
        ObservedBand({"yellow": 0.55, "gold": 0.45}),
        *one_hot("orange black brown"),
    ]
    result = decode(bands)
    assert result.text == "10 kΩ ±5%"
    assert result.orientation is REVERSED
    assert result.alternatives[0].text == "43 Ω ±1%"


# --- Confidence, alternatives and the unsure flag ------------------------------

UNSURE = [
    # multiplier band (red: 4.7 kΩ, brown: 470 Ω, both standard), unsure
    ({"red": 1.0}, False),
    ({"red": 0.85, "brown": 0.15}, False),  # runner-up is 0.18 of the best
    ({"red": 0.78, "brown": 0.22}, True),  # confident, but runner-up 0.28 of best
    ({"red": 0.6, "brown": 0.4}, True),  # confidence below 0.7
]


@pytest.mark.parametrize(("multiplier", "unsure"), UNSURE)
def test_unsure_flag(multiplier: dict[str, float], unsure: bool) -> None:
    bands = one_hot("yellow violet red gold")
    bands[2] = ObservedBand(multiplier)
    result = decode(bands)
    assert result.text == "4.7 kΩ ±5%"
    assert result.confidence == pytest.approx(max(multiplier.values()))
    assert result.unsure is unsure


def softmax_like(name: str) -> dict[Color, float]:
    """A classifier output: 0.6 on one color, the rest spread over the others."""
    return {color: 0.6 if color == name else 0.4 / 11 for color in Color}


def test_alternatives_are_runner_ups_best_first() -> None:
    names = ["yellow", "violet", "red", "gold"]
    result = decode([softmax_like(name) for name in names])
    scores = [alternative.score for alternative in result.alternatives]
    assert len(scores) == MAX_ALTERNATIVES
    assert scores == sorted(scores, reverse=True)
    assert result.confidence > scores[0]
    assert result.confidence + sum(scores) <= 1


# --- Dropping a band -----------------------------------------------------------


def test_a_low_confidence_extra_band_is_dropped_only_when_allowed() -> None:
    spurious = {"orange": 0.35, "white": 0.35, "grey": 0.3}
    bands = one_hot("yellow violet orange red gold", [1, 1, 1, 2])
    bands[2] = ObservedBand(spurious, bands[2].gap_before)

    kept = decode(bands)
    assert (kept.band_count, kept.dropped_band) == (5, None)
    assert kept.ohms != 4700

    dropped = decode(bands, allow_drop=True)
    assert dropped.text == "4.7 kΩ ±5%"
    assert dropped.dropped_band == 2
    assert [step.band for step in dropped.steps] == [0, 1, 3, 4]


def test_confident_bands_are_never_dropped() -> None:
    result = decode(
        one_hot("brown black black red brown", [1, 1, 1, 2]), allow_drop=True
    )
    assert result.dropped_band is None
    assert result.text == "10 kΩ ±1%"


@pytest.mark.parametrize(
    "names", ["brown black", "brown black black red brown red red"]
)
def test_wrong_band_count_raises(names: str) -> None:
    with pytest.raises(InvalidBandsError, match="expected 3, 4, 5 or 6 bands"):
        decode(one_hot(names))


def test_seven_bands_need_an_uncertain_band_to_drop() -> None:
    with pytest.raises(InvalidBandsError, match="no band is uncertain enough"):
        decode(one_hot("brown black black red brown red red"), allow_drop=True)


# --- Input ---------------------------------------------------------------------


def test_plain_dicts_and_color_keys_are_accepted() -> None:
    bands = [{"yellow": 1.0}, {Color.VIOLET: 1.0}, {"red": 1.0}, {"gold": 1.0}]
    assert decode(bands).text == "4.7 kΩ ±5%"


def test_probabilities_are_normalized() -> None:
    bands = one_hot("yellow violet red gold")
    bands[2] = ObservedBand({"red": 0.6, "brown": 0.4})
    scaled = [
        ObservedBand({c: p * 10 for c, p in band.probabilities.items()})
        for band in bands
    ]
    assert decode(scaled).confidence == pytest.approx(decode(bands).confidence)


BAD_INPUT = [
    # replacement for band 1, error, message
    (ObservedBand({"purple": 1.0}), InvalidBandsError, "'purple' is not a color"),
    (ObservedBand({"violet": -0.1}), ValueError, "finite number of at least 0"),
    (ObservedBand({"violet": float("nan")}), ValueError, "finite number"),
    (ObservedBand({"violet": float("inf")}), ValueError, "finite number"),
    (ObservedBand({"violet": 0.0}), ValueError, "no color has a probability"),
    (ObservedBand({"violet": 1.0}, -1.0), ValueError, "gap_before must be"),
    (ObservedBand({"violet": 1.0}, float("nan")), ValueError, "gap_before must be"),
]


@pytest.mark.parametrize(("band", "error", "message"), BAD_INPUT)
def test_bad_input_raises(band: ObservedBand, error: type, message: str) -> None:
    bands = one_hot("yellow violet red gold")
    bands[1] = band
    with pytest.raises(error, match=message):
        decode(bands)


# --- Property: standard values survive mild noise ------------------------------


@st.composite
def noisy_standard_resistors(
    draw: st.DrawFn,
) -> tuple[Decimal, Decimal, list[ObservedBand]]:
    series, tolerance, band_count = draw(
        st.sampled_from([(ESeries.E24, 5, 4), (ESeries.E96, 1, 5)])
    )
    mantissa = draw(st.sampled_from(MANTISSAS[series]))
    decade = draw(st.integers(min_value=-1 if band_count == 4 else 0, max_value=6))
    ohms = mantissa.scaleb(decade)
    colors = values_to_bands(ohms, tolerance, band_count)
    gaps_before = [None] + [1.0] * (band_count - 2) + [2.0]
    bands = []
    for color, gap in zip(colors, gaps_before, strict=True):
        noise = draw(st.floats(min_value=0, max_value=0.25))
        distractor = draw(st.sampled_from([c for c in Color if c is not color]))
        bands.append(ObservedBand({color: 1 - noise, distractor: noise}, gap))
    if draw(st.booleans()):
        bands = flipped(bands)
    return ohms, Decimal(tolerance), bands


@given(noisy_standard_resistors())
def test_noisy_standard_values_decode_to_themselves(
    case: tuple[Decimal, Decimal, list[ObservedBand]],
) -> None:
    ohms, tolerance, bands = case
    result = decode(bands)
    assert (result.ohms, result.tolerance) == (ohms, tolerance)
    assert bands_to_value(result.bands) == (
        result.ohms,
        result.tolerance,
        result.tempco,
    )


# --- Performance ---------------------------------------------------------------

PERFORMANCE_INPUTS = [
    [
        ObservedBand(softmax_like(name), gap)
        for name, gap in zip(names.split(), [None, *gaps], strict=True)
    ]
    for names, gaps in [
        ("yellow violet red gold", [1, 1, 2]),
        ("brown black black red brown", [1, 1, 1, 2]),
        ("yellow violet black red brown red", [1, 1, 1, 2, 1]),
    ]
]


@pytest.fixture
def coverage_paused() -> Iterator[None]:
    """Pause coverage tracing, which would slow down the code being timed.

    pytest-cov's no_cover marker does the same, but crashes under --no-cov.
    """
    tracer = coverage.Coverage.current()
    if tracer is not None:
        tracer.stop()
    try:
        yield
    finally:
        if tracer is not None:
            tracer.start()


@pytest.mark.usefixtures("coverage_paused")
def test_decode_takes_under_5_ms_on_average() -> None:
    # Every color has some probability, so TOP_K pruning does the most work.
    inputs = [*PERFORMANCE_INPUTS, *(flipped(bands) for bands in PERFORMANCE_INPUTS)]
    for bands in inputs:
        decode(bands)  # warm up
    rounds = 20
    start = time.perf_counter()
    for _ in range(rounds):
        for bands in inputs:
            decode(bands)
    average = (time.perf_counter() - start) / (rounds * len(inputs))
    assert average < 0.005, f"a decode took {average * 1000:.2f} ms on average"
