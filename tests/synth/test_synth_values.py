"""Tests for ohmsight.synth.values: random standard values and their bands."""

from collections import Counter
from decimal import Decimal

import numpy as np

from ohmsight.decode import bands_to_value
from ohmsight.decode.eseries import ESeries, is_standard, prior
from ohmsight.synth import SynthConfig
from ohmsight.synth.values import pick, random_value


def draws(config, n=400):
    return [
        random_value(np.random.default_rng([config.seed, i]), config) for i in range(n)
    ]


def test_values_are_standard_and_their_bands_decode_back():
    for value in draws(SynthConfig()):
        assert prior(value.ohms, value.tolerance) == 1.0
        assert is_standard(value.ohms, value.series)
        ohms, tolerance, tempco = bands_to_value(value.bands)
        assert (ohms, tolerance, tempco) == (value.ohms, value.tolerance, None)


def test_series_band_counts_and_tolerances_follow_the_config():
    values = draws(SynthConfig())
    assert {v.series for v in values} == {ESeries.E24, ESeries.E96}
    assert all(len(v.bands) == 5 for v in values if v.series is ESeries.E96)
    e24 = Counter(len(v.bands) for v in values if v.series is ESeries.E24)
    assert e24[4] > e24[5] > 0  # 30% of E24 values get 5 bands
    four = {v.tolerance for v in values if len(v.bands) == 4}
    five = {v.tolerance for v in values if len(v.bands) == 5}
    assert four == {Decimal(5), Decimal(10)}
    assert five == {
        Decimal(1),
        Decimal(2),
        Decimal("0.5"),
        Decimal("0.25"),
        Decimal("0.1"),
    }
    # A ±10% value is also an E12 value, as on real resistors.
    assert all(is_standard(v.ohms, ESeries.E12) for v in values if v.tolerance == 10)


def test_decades_bound_the_value_and_five_bands_start_at_one_ohm():
    config = SynthConfig(decades=(-1, -1), series=(("E24", 1.0), ("E96", 1.0)))
    values = draws(config, 200)
    four = [v.ohms for v in values if len(v.bands) == 4]
    five = [v.ohms for v in values if len(v.bands) == 5]
    assert four and all(Decimal("0.1") <= ohms < 1 for ohms in four)
    assert five and all(1 <= ohms < 10 for ohms in five)
    wide = draws(SynthConfig(decades=(0, 6)))
    assert {v.ohms.adjusted() for v in wide} == set(range(7))


def test_e24_only_with_four_bands():
    config = SynthConfig(series=(("E24", 1.0), ("E96", 0.0)), e24_five_band=0.0)
    assert {len(v.bands) for v in draws(config, 100)} == {4}


def test_pick_follows_the_weights_and_skips_weight_zero():
    rng = np.random.default_rng(0)
    picks = Counter(
        pick(rng, (("a", 3.0), ("b", 1.0), ("c", 0.0))) for _ in range(4000)
    )
    assert picks["c"] == 0
    assert 2.5 < picks["a"] / picks["b"] < 3.5
