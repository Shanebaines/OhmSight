"""Tests for ohmsight.predict: the text it prints and its exit status."""

import io
import re
import sys

import numpy as np
import pytest
from test_pipeline import (
    YVRG,
    FakeBands,
    PaletteColor,
    ScriptedColor,
    one_hot,
    pipeline_for,
    resistor_photo,
)

from ohmsight import predict
from ohmsight.color import CLASSES
from ohmsight.decode import Color
from ohmsight.pipeline import OhmSightPipeline
from ohmsight.runtime.onnx_models import ModelError


def test_a_read_value_is_described_stage_by_stage():
    image, box = resistor_photo()
    result = pipeline_for(image, box, extras=[((0.0, 0.0, 20.0, 20.0), 0.4)]).predict(
        image
    )
    text = predict.describe(result, "photo.png")
    lines = text.splitlines()
    assert lines[0] == "photo.png (400 x 240 px)"
    assert lines[1] == "Value: 4.7 kΩ ±5%"
    assert lines[2].startswith("Resistor: box (100, 95) to (300, 145) px, detector")
    assert re.search(r", long axis at -?0\.\d degrees$", lines[2])
    assert lines[3] == "Other resistors: 1 (scores 0.40)"
    assert lines[4] == "Bands, from the left end of the level crop:"
    assert lines[5] == "  1. yellow  p 0.90  localizer 0.90"
    assert lines[6].startswith("  2. violet  p 0.90  localizer 0.90  gap 0.0")
    assert lines[9] == "Decode steps (4 bands, read from the first band found):"
    assert lines[10] == "  band 1  yellow  digit      digit 4    4"
    assert lines[12] == "  band 3  red     multiplier × 100      47 × 100 = 4,700 Ω"
    assert lines[13] == "  band 4  gold    tolerance  ±5%        4.7 kΩ ±5%"
    assert lines[14].startswith("Alternatives: ")
    assert lines[15].startswith("Confidence: 0.9")
    assert "= detector 0.90^0.25 x bands 0.90^0.25 x decoder" in lines[15]
    assert lines[16].startswith("Time: prepare ")
    assert lines[16].endswith(" ms")
    assert "total" in lines[16]
    assert not text.endswith("\n")


CERTAIN = {c: np.eye(len(CLASSES))[CLASSES.index(c)] for c in YVRG}


def test_a_reversed_reading_with_a_dropped_band():
    image, box = resistor_photo(angle=180.0)
    spans = ((0.15, 0.23), (0.30, 0.38), (0.45, 0.53), (0.6, 0.65), (0.75, 0.83))
    uncertain = np.full(len(CLASSES), 1 / len(CLASSES))
    # Left to right on the level crop: gold, the doubtful band, red, violet, yellow.
    rows = [
        CERTAIN[Color.GOLD],
        uncertain,
        CERTAIN[Color.RED],
        CERTAIN[Color.VIOLET],
        CERTAIN[Color.YELLOW],
    ]
    bands = FakeBands(spans, scores=[0.9, 0.3, 0.9, 0.9, 0.9], reverse=True)
    result = pipeline_for(image, box, bands=bands, color=ScriptedColor(rows)).predict(
        image
    )
    text = predict.describe(result, "turned.png")
    assert (
        "Decode steps (4 bands, read from the last band found, band 2 left out):"
        in text
    )
    assert "  band 5  yellow  digit      digit 4    4" in text


def test_a_certain_reading_has_no_alternatives_line():
    image, box = resistor_photo()
    rows = [CERTAIN[c] for c in YVRG]
    result = pipeline_for(image, box, color=ScriptedColor(rows)).predict(image)
    text = predict.describe(result, "sure.png")
    assert result.decoded.alternatives == ()
    assert "Alternatives" not in text
    assert "Value: 4.7 kΩ ±5%" in text


def test_a_failure_is_described_with_what_was_found():
    image, box = resistor_photo()
    bands = FakeBands(((0.15, 0.23), (0.30, 0.38)))
    result = pipeline_for(image, box, bands=bands).predict(image)
    lines = predict.describe(result, "few.png").splitlines()
    assert lines[1] == (
        "Failed: too few bands: found 2 on the resistor, a reading needs at least 3"
    )
    assert lines[2].startswith("Resistor: box")
    assert lines[4] == "  1. ?        localizer 0.90"
    assert not any(line.startswith(("Decode", "Confidence")) for line in lines)
    assert lines[-1].startswith("Time: prepare ")
    assert "color" not in lines[-1]


def test_a_photo_without_color_has_a_box_but_no_axis():
    image, box = resistor_photo()
    result = pipeline_for(image, box).predict(image.convert("L"))
    lines = predict.describe(result, "gray.png").splitlines()
    assert lines[1].startswith("Failed: no color in the image")
    assert lines[2].endswith("px, detector score 0.90")


def test_no_resistor_is_described_in_two_lines_and_the_time():
    blank = np.full((20, 30, 3), (1, 2, 3), dtype=np.uint8)
    image, box = resistor_photo()
    pipeline = pipeline_for(image, box, score=0.1)
    lines = predict.describe(pipeline.predict(blank), "blank.png").splitlines()
    assert lines == [
        "blank.png (30 x 20 px)",
        "Failed: no resistor found: no box scored 0.25 or more",
        lines[2],
    ]
    assert lines[2].startswith("Time: prepare ")


# --- The command line -----------------------------------------------------------------


@pytest.fixture
def photo(tmp_path):
    image, box = resistor_photo()
    path = tmp_path / "photo.png"
    image.save(path)
    return path, image, box


@pytest.fixture
def loads(monkeypatch, photo):
    """Make OhmSightPipeline.load return stand-ins; record the folder it got."""
    _, image, box = photo
    folders = []

    def load(folder=None, settings=None):
        folders.append(folder)
        return pipeline_for(image, box)

    monkeypatch.setattr(OhmSightPipeline, "load", staticmethod(load))
    return folders


def test_main_prints_the_decode_and_exits_0(photo, loads, capsys):
    path, _, _ = photo
    assert predict.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("photo.png (400 x 240 px)\nValue: 4.7 kΩ ±5%\n")
    assert loads == [None]


def test_main_passes_the_models_folder(photo, loads, tmp_path):
    path, _, _ = photo
    predict.main([str(path), "--models", str(tmp_path / "models")])
    assert loads == [tmp_path / "models"]


def test_main_exits_1_with_a_failure_reason(tmp_path, monkeypatch, capsys):
    image, box = resistor_photo()
    path = tmp_path / "gray.png"
    image.convert("L").save(path)
    monkeypatch.setattr(
        OhmSightPipeline,
        "load",
        staticmethod(lambda folder=None: pipeline_for(image, box)),
    )
    assert predict.main([str(path)]) == 1
    assert "Failed: no color in the image" in capsys.readouterr().out


def test_main_exits_2_without_the_photo(tmp_path, capsys):
    assert predict.main([str(tmp_path / "missing.jpg")]) == 2
    assert (
        capsys.readouterr().err == f"error: {tmp_path / 'missing.jpg'} is not a file\n"
    )


def test_main_exits_2_without_the_models(photo, monkeypatch, capsys):
    path, _, _ = photo

    def load(folder=None):
        raise ModelError("models/model_manifest.json not found: export the models")

    monkeypatch.setattr(OhmSightPipeline, "load", staticmethod(load))
    assert predict.main([str(path)]) == 2
    assert "error: models/model_manifest.json not found" in capsys.readouterr().err


def test_main_exits_2_for_a_file_that_is_not_an_image(tmp_path, loads, capsys):
    path = tmp_path / "notes.jpg"
    path.write_text("not a photo", encoding="utf-8")
    assert predict.main([str(path)]) == 2
    assert capsys.readouterr().err.startswith(f"error: cannot read {path}: ")


def test_main_writes_to_a_stream_that_is_not_a_text_wrapper(photo, loads, monkeypatch):
    path, _, _ = photo
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    assert predict.main([str(path)]) == 0
    assert "Value: 4.7 kΩ ±5%" in out.getvalue()


def test_main_survives_a_console_that_cannot_show_ohms(photo, loads, monkeypatch):
    path, _, _ = photo
    raw = io.BytesIO()
    console = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    assert predict.main([str(path)]) == 0
    console.flush()
    assert "Value: 4.7 k? ±5%" in raw.getvalue().decode("cp1252")


def test_one_hot_rows_name_their_color():  # the helper the tests above lean on
    assert CLASSES[int(np.argmax(one_hot(Color.RED)))] == Color.RED
    assert PaletteColor().white_balance == "none"
