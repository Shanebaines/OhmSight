"""Band sequence <-> value, table-driven.

Expected values are written out from the brief (CLAUDE.md), not computed from
ohmsight.decode.colors, so a wrong entry in the package cannot hide here.
"""

from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ohmsight.decode import (
    Color,
    InvalidBandsError,
    Role,
    bands_to_value,
    format_resistance,
    format_tolerance,
    values_to_bands,
)
from ohmsight.decode.colors import VALID_COLORS
from ohmsight.decode.value import BAND_LAYOUTS


def bands(text: str) -> list[Color]:
    return [Color(name) for name in text.split()]


# --- Every color in every valid role (values from the brief) ---------------

DIGITS = {
    "black": 0,
    "brown": 1,
    "red": 2,
    "orange": 3,
    "yellow": 4,
    "green": 5,
    "blue": 6,
    "violet": 7,
    "grey": 8,
    "white": 9,
}
# Ohms of brown-black-<color>-gold: 10 x multiplier.
BROWN_BLACK_TIMES = {
    "black": "10",
    "brown": "100",
    "red": "1000",
    "orange": "10000",
    "yellow": "100000",
    "green": "1000000",
    "blue": "10000000",
    "violet": "100000000",
    "grey": "1000000000",
    "white": "10000000000",
    "gold": "1",
    "silver": "0.1",
}
TOLERANCES = {
    "brown": "1",
    "red": "2",
    "green": "0.5",
    "blue": "0.25",
    "violet": "0.1",
    "grey": "0.05",
    "gold": "5",
    "silver": "10",
}
TEMPCOS = {"brown": 100, "red": 50, "orange": 15, "yellow": 25, "blue": 10, "violet": 5}

ROLE_TABLES = {
    Role.DIGIT: DIGITS,
    Role.MULTIPLIER: BROWN_BLACK_TIMES,
    Role.TOLERANCE: TOLERANCES,
    Role.TEMPCO: TEMPCOS,
}


@pytest.mark.parametrize("role", list(Role))
def test_tables_here_list_exactly_the_valid_colors_of_each_role(role: Role) -> None:
    assert set(ROLE_TABLES[role]) == {str(c) for c in VALID_COLORS[role]}


@pytest.mark.parametrize(("color", "digit"), DIGITS.items())
def test_every_digit_color_in_every_digit_position(color: str, digit: int) -> None:
    # Second digit (4-band) and third digit (5-band) may be any digit color.
    assert bands_to_value(bands(f"brown {color} black gold")).ohms == 10 + digit
    assert bands_to_value(bands(f"brown black {color} black brown")).ohms == (
        100 + digit
    )
    # The first digit may be any digit color but black.
    if color == "black":
        with pytest.raises(InvalidBandsError, match=r"band 1 .* cannot be black"):
            bands_to_value(bands(f"{color} brown black gold"))
    else:
        assert bands_to_value(bands(f"{color} black black gold")).ohms == 10 * digit


@pytest.mark.parametrize(("color", "ohms"), BROWN_BLACK_TIMES.items())
def test_every_multiplier_color(color: str, ohms: str) -> None:
    assert bands_to_value(bands(f"brown black {color} gold")).ohms == Decimal(ohms)
    # Same multiplier in a 5-band layout: 100 x multiplier.
    five = bands_to_value(bands(f"brown black black {color} brown"))
    assert five.ohms == Decimal(ohms) * 10


@pytest.mark.parametrize(("color", "percent"), TOLERANCES.items())
def test_every_tolerance_color(color: str, percent: str) -> None:
    assert bands_to_value(bands(f"brown black red {color}")).tolerance == Decimal(
        percent
    )
    assert bands_to_value(bands(f"brown black black red {color}")).tolerance == Decimal(
        percent
    )


@pytest.mark.parametrize(("color", "ppm"), TEMPCOS.items())
def test_every_tempco_color(color: str, ppm: int) -> None:
    assert bands_to_value(bands(f"brown black black red brown {color}")).tempco == ppm


# A valid 6-band sequence and the position of each role in it.
BASE_SIX = bands("brown black black red brown red")
POSITION = {Role.DIGIT: 1, Role.MULTIPLIER: 3, Role.TOLERANCE: 4, Role.TEMPCO: 5}


@pytest.mark.parametrize(
    ("role", "color"),
    [
        (role, color)
        for role, table in ROLE_TABLES.items()
        for color in Color
        if color not in table
    ],
)
def test_every_color_outside_its_valid_roles_is_rejected(
    role: Role, color: Color
) -> None:
    sequence = BASE_SIX.copy()
    sequence[POSITION[role]] = color
    position = POSITION[role] + 1
    with pytest.raises(
        InvalidBandsError, match=rf"band {position} \({role}\) cannot be {color}"
    ):
        bands_to_value(sequence)


# --- Worked examples ---------------------------------------------------------

EXAMPLES = [
    # bands, ohms, tolerance %, tempco ppm/K, text
    ("yellow violet red gold", "4700", "5", None, "4.7 kΩ ±5%"),
    ("red red brown gold", "220", "5", None, "220 Ω ±5%"),
    ("brown black green gold", "1000000", "5", None, "1 MΩ ±5%"),
    ("brown black black red brown", "10000", "1", None, "10 kΩ ±1%"),
    ("yellow violet red", "4700", "20", None, "4.7 kΩ ±20%"),
    ("brown black gold gold", "1", "5", None, "1 Ω ±5%"),
    ("brown black silver silver", "0.1", "10", None, "0.1 Ω ±10%"),
    ("brown black black silver brown", "1", "1", None, "1 Ω ±1%"),
    ("yellow violet black red brown red", "47000", "1", 50, "47 kΩ ±1%"),
    ("orange orange black brown violet violet", "3300", "0.1", 5, "3.3 kΩ ±0.1%"),
]


@pytest.mark.parametrize(
    ("sequence", "ohms", "tolerance", "tempco", "text"),
    EXAMPLES,
    ids=[example[0] for example in EXAMPLES],
)
def test_examples_decode_and_encode(
    sequence: str, ohms: str, tolerance: str, tempco: int | None, text: str
) -> None:
    value = bands_to_value(bands(sequence))

    assert value == (Decimal(ohms), Decimal(tolerance), tempco)
    assert f"{format_resistance(value.ohms)} {format_tolerance(value.tolerance)}" == (
        text
    )
    assert values_to_bands(
        Decimal(ohms), Decimal(tolerance), len(bands(sequence)), tempco=tempco
    ) == tuple(bands(sequence))


def test_color_names_are_accepted_as_strings() -> None:
    assert bands_to_value(["yellow", "violet", "red", "gold"]).ohms == 4700


def test_values_to_bands_accepts_ints() -> None:
    assert values_to_bands(220, 5, 4) == tuple(bands("red red brown gold"))


# --- Invalid band sequences --------------------------------------------------

INVALID = [
    ([], "expected 3, 4, 5 or 6 bands, got 0"),
    (bands("brown black"), "expected 3, 4, 5 or 6 bands, got 2"),
    (bands("brown black black red brown red red"), "got 7"),
    (bands("gold violet red gold"), r"band 1 \(digit\) cannot be gold"),
    (bands("yellow silver red gold"), r"band 2 \(digit\) cannot be silver"),
    (bands("brown black gold red brown"), r"band 3 \(digit\) cannot be gold"),
    # The dataset's 1 ohm label; the photographed resistor is brown black gold gold.
    (bands("black brown black gold"), r"band 1 .* cannot be black"),
    (bands("yellow violet red yellow"), r"band 4 \(tolerance\) cannot be yellow"),
    (bands("yellow violet red black"), r"band 4 \(tolerance\) cannot be black"),
    (bands("brown black black red brown green"), r"band 6 \(tempco\) cannot be green"),
    (["yellow", "violet", "purple", "gold"], "band 3 is 'purple', which is not a"),
    (["Yellow", "violet", "red", "gold"], "band 1 is 'Yellow', which is not a"),
]


@pytest.mark.parametrize(("sequence", "message"), INVALID)
def test_invalid_sequences_raise(sequence: list[Color | str], message: str) -> None:
    with pytest.raises(InvalidBandsError, match=message):
        bands_to_value(sequence)


def test_invalid_bands_error_is_a_value_error() -> None:
    assert issubclass(InvalidBandsError, ValueError)


# --- Values that cannot be encoded -------------------------------------------

UNENCODABLE = [
    # ohms, tolerance, band count, tempco, message
    (Decimal(0), 5, 4, None, "must be more than 0"),
    (Decimal(-220), 5, 4, None, "must be more than 0"),
    (Decimal(4750), 5, 4, None, "has 3 significant digits, but a 4-band"),
    (Decimal("0.1"), 1, 5, None, r"out of range for 5 bands: 1 Ω to 999 GΩ"),
    (Decimal("0.01"), 5, 4, None, r"out of range for 4 bands: 0.1 Ω to 99 GΩ"),
    (10**11, 5, 4, None, "out of range for 4 bands"),
    (4700, 3, 4, None, "no tolerance color stands for ±3%"),
    (4700, 20, 4, None, "no tolerance color stands for ±20%"),
    (4700, 5, 3, None, r"3-band resistor is always ±20%, got ±5%"),
    (47000, 1, 6, None, "needs a tempco band; got tempco=None"),
    (47000, 1, 6, 7, "needs a tempco band; got tempco=7"),
    (4700, 5, 4, 50, "only 6-band resistors have a tempco band"),
    (4700, 5, 2, None, "band_count must be 3, 4, 5 or 6, got 2"),
    (4700, 5, 7, None, "band_count must be 3, 4, 5 or 6, got 7"),
]


@pytest.mark.parametrize(
    ("ohms", "tolerance", "band_count", "tempco", "message"), UNENCODABLE
)
def test_values_that_cannot_be_encoded_raise(
    ohms: Decimal | int,
    tolerance: Decimal | int,
    band_count: int,
    tempco: int | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        values_to_bands(ohms, tolerance, band_count, tempco=tempco)


@pytest.mark.parametrize("bad", [4.7, True, "4700", None])
def test_values_to_bands_refuses_non_exact_numbers(bad: object) -> None:
    with pytest.raises(TypeError, match="must be a Decimal or an int"):
        values_to_bands(bad, 5, 4)  # type: ignore[arg-type]


def test_values_to_bands_refuses_nan() -> None:
    with pytest.raises(ValueError, match="finite"):
        values_to_bands(Decimal("NaN"), 5, 4)


# --- Round trip over all valid sequences -------------------------------------

STRATEGY_FOR_ROLE = {
    role: st.sampled_from(sorted(Color(c) for c in table))
    for role, table in ROLE_TABLES.items()
}
FIRST_DIGIT = st.sampled_from(sorted(Color(c) for c in DIGITS if c != "black"))


@st.composite
def valid_sequences(draw: st.DrawFn) -> list[Color]:
    layout = BAND_LAYOUTS[draw(st.sampled_from(sorted(BAND_LAYOUTS)))]
    first = draw(FIRST_DIGIT)
    return [first] + [draw(STRATEGY_FOR_ROLE[role]) for role in layout[1:]]


@given(valid_sequences())
def test_values_to_bands_inverts_bands_to_value(sequence: list[Color]) -> None:
    ohms, tolerance, tempco = bands_to_value(sequence)
    assert values_to_bands(ohms, tolerance, len(sequence), tempco=tempco) == tuple(
        sequence
    )
