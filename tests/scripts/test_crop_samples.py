"""Tests for scripts/crop_samples.py on a tiny canonical folder in a tmp dir."""

from pathlib import Path

import pytest
from PIL import Image

import crop_samples as cs

RED = (220, 30, 30)


def save(path: Path, size, color=RED) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


@pytest.fixture
def canonical(tmp_path) -> Path:
    """Two color crops, and one image with two YOLO boxes."""
    data = tmp_path / "canonical"
    save(data / "colors" / "red" / "a_0.png", (4, 9))
    save(data / "colors" / "gold" / "b_1.png", (5, 12), (200, 160, 40))
    image = Image.new("RGB", (40, 20), (0, 0, 0))
    image.paste(RED, (10, 5, 20, 15))
    (data / "detection" / "images").mkdir(parents=True)
    image.save(data / "detection" / "images" / "c.png")
    (data / "detection" / "labels").mkdir()
    (data / "detection" / "labels" / "c.txt").write_text(
        "0 0.375000 0.500000 0.250000 0.500000\n0 0.5 0.5 1 1\n"
    )
    (data / "detection" / "classes.txt").write_text("resistor\n")
    return data


def test_color_samples_follow_the_color_code_order(canonical):
    samples = cs.color_samples(canonical)
    assert [(s.label, s.origin) for s in samples] == [("red", "a_0"), ("gold", "b_1")]
    assert samples[0].load().size == (4, 9)


def test_box_samples_are_read_back_from_yolo_labels(canonical):
    first, whole = cs.box_samples(canonical, "detection")
    assert (first.label, first.origin, first.box) == (
        "resistor",
        "c #1",
        (10, 5, 20, 15),
    )
    assert set(first.load().get_flattened_data()) == {RED}
    assert whole.box == (0, 0, 40, 20)


def test_main_draws_a_sheet_and_is_repeatable(canonical, tmp_path, capsys):
    out = tmp_path / "sheet.png"
    args = ["--data", str(canonical), "--task", "detection", "--out", str(out)]
    assert cs.main(args) == 0
    first = out.read_bytes()
    assert cs.main(args) == 0
    assert out.read_bytes() == first
    with Image.open(out) as sheet:
        assert sheet.size == (
            cs.GAP + cs.COLUMNS * (cs.TILE + cs.GAP),
            cs.HEADER + cs.TILE + cs.CAPTION + cs.GAP,
        )
    assert "Drew 2 of 2 detection crops" in capsys.readouterr().out


def test_main_samples_at_most_count(canonical, tmp_path, capsys):
    out = tmp_path / "sheet.png"
    assert cs.main(["--data", str(canonical), "--count", "1", "--out", str(out)]) == 0
    assert "Drew 1 of 2 color crops" in capsys.readouterr().out


def test_main_without_crops_draws_nothing(tmp_path, capsys):
    out = tmp_path / "sheet.png"
    assert cs.main(["--data", str(tmp_path), "--task", "band", "--out", str(out)]) == 1
    assert not out.exists()
    assert "No band crops" in capsys.readouterr().out


def test_count_must_be_positive(tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        cs.main(["--data", str(tmp_path), "--count", "0"])
    assert exit_info.value.code == 2
