"""Tests for scripts/make_web_samples.py: the Scan page's sample photos."""

import io
import json

from PIL import Image

import make_web_samples as mws
from ohmsight.synth import render_sample


def test_the_committed_samples_are_what_the_script_makes(tmp_path):
    mws.main(["--output", str(tmp_path)])

    for made in sorted(tmp_path.iterdir()):
        committed = mws.DEFAULT_OUTPUT / made.name
        assert committed.is_file(), f"{committed} is missing"
        assert committed.read_bytes() == made.read_bytes(), (
            f"{committed} is out of date: run uv run python scripts/make_web_samples.py"
        )
    assert {p.name for p in mws.DEFAULT_OUTPUT.iterdir()} == {
        p.name for p in tmp_path.iterdir()
    }


def test_each_sample_is_described_with_its_true_value(tmp_path, capsys):
    described = mws.samples(tmp_path)

    assert [s["file"] for s in described] == [
        "seed2029-345.jpg",
        "seed2029-062.jpg",
        "seed2029-009.jpg",
    ]
    for sample, (index, title, alt) in zip(described, mws.SAMPLES, strict=True):
        truth = render_sample(mws.CONFIG, index).value
        assert sample["title"] == title
        assert sample["alt"] == alt
        assert sample["bands"] == [str(color) for color in truth.bands]
        assert sample["made_by"] == f"ohmsight.synth seed 2029 index {index}"
        with Image.open(
            io.BytesIO((tmp_path / str(sample["file"])).read_bytes())
        ) as im:
            assert (im.format, im.size) == ("JPEG", (640, 480))
    assert described[0]["value"] == "5.23 kΩ ±0.5%"
    assert "seed2029-345.jpg: 5.23 kΩ ±0.5% (green red orange brown green)" in (
        capsys.readouterr().out
    )


def test_the_samples_use_drawn_backgrounds_only():
    """A photo background would be a third-party image."""
    kinds = {kind for kind, _ in mws.CONFIG.backgrounds}

    assert kinds == {"solid", "wood", "grid"}
    assert json.loads(mws.render([{"value": "1 Ω"}])) == [{"value": "1 Ω"}]
