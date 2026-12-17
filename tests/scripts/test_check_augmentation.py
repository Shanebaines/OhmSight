"""Tests for scripts/check_augmentation.py, on few crops written to tmp."""

import numpy as np
import pytest
from PIL import Image

import check_augmentation as ca
from ohmsight.decode import Color
from ohmsight.train.augment import AUGMENTATIONS, AugmentConfig


def run(tmp_path, *extra):
    out, table = tmp_path / "check.png", tmp_path / "check.md"
    code = ca.main(
        [
            "--crops",
            "2",
            "--repeats",
            "1",
            "--out",
            str(out),
            "--table",
            str(table),
            *extra,
        ]
    )
    return code, out, table


def test_the_shipped_config_passes_and_writes_both_reports(tmp_path, capsys):
    code, out, table = run(tmp_path)
    assert code == 0
    printed = capsys.readouterr().out
    assert "All 12 band colors stay within tolerance." in printed
    with Image.open(out) as figure:
        assert figure.mode == "RGB"
        assert figure.width > 1000
    text = table.read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if "chromatic |" in line]
    assert len(rows) == 12  # one per color
    assert text.count("| pass |") == 12
    assert "## The band paints in CIELAB" in text
    assert "| red | 42.3 | 71.6 | 34.6° |" in text
    assert "`configs/augment.yaml`" in text


def test_a_color_beyond_tolerance_fails_the_check(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ca, "HUE_TOLERANCE", 0.0)
    code, _, table = run(tmp_path)
    assert code == 1
    assert "FAILED: brown" in capsys.readouterr().err
    assert "FAIL (" in table.read_text(encoding="utf-8")


def test_a_bad_config_is_reported(tmp_path, capsys):
    config = tmp_path / "augment.yaml"
    config.write_text("hue_shift: 0.05\n", encoding="utf-8")
    code, out, _ = run(tmp_path, "--config", str(config))
    assert code == 1
    assert "hue cap" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    "args", [["--crops", "0"], ["--repeats", "0"], ["--seed", "-1"]]
)
def test_bad_arguments_are_usage_errors(args):
    with pytest.raises(SystemExit) as error:
        ca.main(args)
    assert error.value.code == 2


@pytest.mark.parametrize("color", list(Color))
def test_band_crops_are_tall_rgb_images_and_repeatable(color):
    crop = ca.band_crop(color, 0, 1)
    assert crop.dtype == np.uint8
    assert crop.ndim == 3 and crop.shape[2] == 3
    assert crop.shape[0] > crop.shape[1] > 5
    assert np.array_equal(crop, ca.band_crop(color, 0, 1))
    assert not np.array_equal(crop, ca.band_crop(color, 0, 2))


def test_an_unchanged_crop_has_no_shift():
    crop = ca.band_crop(Color.RED, 0, 0)
    shift = ca.measure(Color.RED, crop, crop.copy())
    assert (shift.delta_e, shift.delta_l, shift.delta_hue, shift.chroma_gain) == (
        0,
        0,
        0,
        0,
    )
    assert shift.passes()


def test_hue_change_wraps_around_the_circle():
    # Two teals either side of hue angle 180 (-164 and 176 degrees): a turn of
    # about 20 degrees, not 340.
    first = np.tile(np.array([0, 200, 200], dtype=np.uint8), (8, 8, 1))
    second = np.tile(np.array([0, 200, 170], dtype=np.uint8), (8, 8, 1))
    assert ca.measure(Color.GREEN, first, second).delta_hue == pytest.approx(
        -20.3, abs=0.2
    )


def test_achromatic_colors_are_judged_by_chroma():
    gray = ca.Shift(Color.GREY, 3.0, 0.0, 170.0, 2.0)
    tinted = ca.Shift(Color.GREY, 12.0, 0.0, 5.0, 11.0)
    assert gray.passes() and not tinted.passes()


def test_the_hue_tolerance_is_at_most_half_the_red_orange_gap():
    gap = abs(ca.paint_hue(Color.ORANGE) - ca.paint_hue(Color.RED))
    assert gap / 2 >= ca.HUE_TOLERANCE


def test_every_augmentation_is_switched_on():
    config = ca.every_augmentation(AugmentConfig())
    assert all(getattr(config, f"{name}_p") == 1.0 for name in AUGMENTATIONS)
    assert config.hue_shift == AugmentConfig().hue_shift
