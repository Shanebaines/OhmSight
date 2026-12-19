"""Tests for scripts/check_encoding.py: the same photo, encoded again."""

import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image

import check_encoding as ce
from ohmsight.runtime.onnx_models import ModelError

TRUE_VALUE = "5.23 kΩ ±0.5%"


def _jpeg(size=(64, 48)) -> bytes:
    image = Image.new("RGB", size)
    for x in range(size[0]):
        for y in range(size[1]):
            image.putpixel((x, y), (x * 4 % 256, y * 5 % 256, (x + y) * 3 % 256))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


class PngOnly:
    """Reads the true value from a lossless PNG, and four bands from the rest."""

    def __init__(self):
        self.formats = []

    def predict(self, image):
        self.formats.append(image.format)
        if image.format == "PNG":
            decoded = SimpleNamespace(
                text=TRUE_VALUE, bands=("green", "red", "orange", "brown", "green")
            )
            return SimpleNamespace(bands=(1, 2, 3, 4, 5), decoded=decoded, failure=None)
        decoded = SimpleNamespace(
            text="1.3 kΩ ±0.5%", bands=("brown", "orange", "red", "green")
        )
        return SimpleNamespace(bands=(1, 2, 3, 4), decoded=decoded, failure=None)


def _samples(tmp_path):
    folder = tmp_path / "samples"
    folder.mkdir()
    (folder / "one.jpg").write_bytes(_jpeg())
    (folder / "samples.json").write_text(
        json.dumps([{"file": "one.jpg", "value": TRUE_VALUE}]), encoding="utf-8"
    )
    return folder


def _models(tmp_path):
    folder = tmp_path / "models"
    folder.mkdir()
    manifest = {
        "models": {
            "detector": {"version": "d1"},
            "bands": {"version": "b1"},
            "color": {"version": "c1"},
        }
    }
    (folder / "model_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def test_encodings_are_the_original_png_then_jpeg_from_best_to_worst():
    assert ce.ENCODINGS[:2] == ("original", "png")
    qualities = [int(e.removeprefix("jpeg-")) for e in ce.ENCODINGS[2:]]
    assert qualities == sorted(qualities, reverse=True)


def test_encoded_keeps_the_original_and_makes_png_without_changing_pixels():
    data = _jpeg()
    assert ce.encoded(data, "original") is data

    png = ce.encoded(data, "png")
    with Image.open(io.BytesIO(data)) as a, Image.open(io.BytesIO(png)) as b:
        assert b.format == "PNG"
        assert list(a.convert("RGB").getdata()) == list(b.convert("RGB").getdata())


def test_encoded_jpeg_uses_the_quality_asked_for():
    data = _jpeg()
    low, high = ce.encoded(data, "jpeg-70"), ce.encoded(data, "jpeg-95")
    with Image.open(io.BytesIO(low)) as image:
        assert image.format == "JPEG"
    assert len(low) < len(high)


def test_encoded_refuses_an_unknown_encoding():
    with pytest.raises(ValueError, match="unknown encoding"):
        ce.encoded(_jpeg(), "gif")


def test_check_reads_each_sample_in_every_encoding(tmp_path):
    reader = PngOnly()
    rows = ce.check(reader, _samples(tmp_path))

    assert [row["encoding"] for row in rows] == list(ce.ENCODINGS)
    assert reader.formats == ["JPEG", "PNG"] + ["JPEG"] * len(ce.JPEG_QUALITIES)
    png = rows[1]
    assert png == {
        "file": "one.jpg",
        "true_value": TRUE_VALUE,
        "encoding": "png",
        "bytes": png["bytes"],
        "bands_found": 5,
        "value": TRUE_VALUE,
        "colors": ["green", "red", "orange", "brown", "green"],
        "outcome": "read",
        "correct": True,
    }
    assert [row["correct"] for row in rows].count(True) == 1


def test_a_photo_with_no_value_and_a_failure_is_recorded_as_such(tmp_path):
    class Nothing:
        def predict(self, image):
            return SimpleNamespace(bands=(), decoded=None, failure="no_resistor")

    rows = ce.check(Nothing(), _samples(tmp_path))
    assert {(row["value"], row["outcome"], row["correct"]) for row in rows} == {
        (None, "no_resistor", False)
    }


def test_the_report_says_how_many_encodings_read_the_true_value(tmp_path):
    rows = ce.check(PngOnly(), _samples(tmp_path))
    record = ce.record_of(rows, _models(tmp_path))
    text = ce.markdown(record)

    assert record["models"] == {"detector": "d1", "bands": "b1", "color": "c1"}
    assert "do not edit, run it again" in text
    assert "## one.jpg" in text
    assert (
        f"True value: {TRUE_VALUE}. The true value was read in 1 of 8 encodings."
        in text
    )
    assert "| PNG (lossless) |" in text
    assert "| JPEG, quality 80 |" in text
    assert "| Original file |" in text


def test_main_writes_both_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(ce.OhmSightPipeline, "load", lambda folder: PngOnly())
    reports = tmp_path / "reports"

    status = ce.main(
        [
            "--models",
            str(_models(tmp_path)),
            "--samples",
            str(_samples(tmp_path)),
            "--reports",
            str(reports),
        ]
    )

    assert status == 0
    record = json.loads((reports / "encoding_check.json").read_text(encoding="utf-8"))
    assert record["format"] == ce.FORMAT
    assert len(record["rows"]) == len(ce.ENCODINGS)
    assert (
        (reports / "encoding_check.md")
        .read_text(encoding="utf-8")
        .startswith("# Encoding check")
    )


def test_main_fails_cleanly_without_the_models(tmp_path, monkeypatch, capsys):
    def missing(folder):
        raise ModelError("no model_manifest.json")

    monkeypatch.setattr(ce.OhmSightPipeline, "load", missing)
    status = ce.main(["--reports", str(tmp_path / "reports")])

    assert status == 1
    assert "no model_manifest.json" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists()
