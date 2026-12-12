"""The color tables: complete, consistent and read-only.

The values themselves are checked through decoding in test_value.py.
"""

from typing import Any

import pytest

from ohmsight.decode.colors import (
    DIGIT,
    FIRST_DIGIT_COLORS,
    MULTIPLIER,
    TEMPCO,
    TOLERANCE,
    VALID_COLORS,
    Color,
    Role,
)


def test_the_twelve_colors_of_the_brief() -> None:
    assert [str(color) for color in Color] == [
        "black",
        "brown",
        "red",
        "orange",
        "yellow",
        "green",
        "blue",
        "violet",
        "grey",
        "white",
        "gold",
        "silver",
    ]


def test_valid_colors_are_the_keys_of_each_value_map() -> None:
    assert {
        Role.DIGIT: set(DIGIT),
        Role.MULTIPLIER: set(MULTIPLIER),
        Role.TOLERANCE: set(TOLERANCE),
        Role.TEMPCO: set(TEMPCO),
    } == VALID_COLORS


def test_every_color_has_at_least_one_role() -> None:
    assert set().union(*VALID_COLORS.values()) == set(Color)


def test_first_digit_is_any_digit_but_black() -> None:
    assert set(DIGIT) - {Color.BLACK} == FIRST_DIGIT_COLORS


def test_reverse_lookups_are_possible() -> None:
    # values_to_bands needs one color per value in each map.
    for mapping in (DIGIT, MULTIPLIER, TOLERANCE, TEMPCO):
        assert len(set(mapping.values())) == len(mapping)


@pytest.mark.parametrize("mapping", [DIGIT, MULTIPLIER, TOLERANCE, TEMPCO])
def test_maps_are_read_only(mapping: Any) -> None:
    with pytest.raises(TypeError):
        mapping[Color.BLACK] = 0
