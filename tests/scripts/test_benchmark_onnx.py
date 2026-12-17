"""Tests for scripts/benchmark_onnx.py with drawn photos and stand-in pipelines.

The stand-in pipelines take no time: each returns fixed timings that depend
on the photo and the threading setting, so every median and 95th percentile
in the reports can be worked out by hand.
"""

import json
from types import SimpleNamespace

import pytest
from PIL import Image

import benchmark_onnx as bo
from ohmsight.color import CLASSES
from ohmsight.pipeline import PipelineSettings
from ohmsight.runtime import onnx_models as om
from ohmsight.runtime.onnx_models import Threading
from ohmsight.splits import frozen_line

MACHINE = {
    "cpu": "Test CPU",
    "logical_cores": 8,
    "ram_gb": 16.0,
    "os": "TestOS",
    "python": "3.12.0",
    "numpy": "2.0",
    "onnxruntime": "1.0",
    "onnxruntime_providers": ["CPUExecutionProvider"],
    "gpu": None,
}
BOX = "0 0.5 0.5 0.5 0.25\n"
VAL = {
    # id: (width, label): wide photos stop before the colors in the stand-in.
    "v-empty": (40, ""),
    "v-short": (40, BOX),
    "v-wide": (80, BOX),
    "v-third": (40, BOX),
}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Val and test photos with labels, and frozen splits."""
    images = tmp_path / "canonical" / "detection" / "images"
    labels = tmp_path / "canonical" / "detection" / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for image_id, (width, label) in {**VAL, "t-1": (40, BOX)}.items():
        Image.new("RGB", (width, 30), (60, 90, 70)).save(images / f"{image_id}.png")
        (labels / f"{image_id}.txt").write_text(label, encoding="utf-8")
    splits = tmp_path / "splits"
    splits.mkdir()
    test_list = b"t-1\n"
    (splits / "test.txt").write_bytes(test_list)
    (splits / "test.sha256").write_text(frozen_line(test_list), encoding="utf-8")
    (splits / "val.txt").write_text(
        "v-empty\nv-gone\nv-short\nv-wide\nv-third\n", encoding="utf-8"
    )
    monkeypatch.setattr(bo, "machine", lambda: MACHINE)
    return tmp_path


# --- Photos ---------------------------------------------------------------------------


def test_only_val_photos_with_a_resistor_are_timed(workspace):
    images = workspace / "canonical" / "detection" / "images"
    photos = bo.val_photos(workspace / "canonical", workspace / "splits")
    assert photos == [
        images / "v-short.png",
        images / "v-wide.png",
        images / "v-third.png",
    ]
    one = bo.val_photos(workspace / "canonical", workspace / "splits", count=1)
    assert one == [images / "v-short.png"]


def test_without_val_photos_it_says_what_to_run(workspace):
    (workspace / "splits" / "val.txt").write_text("v-empty\n", encoding="utf-8")
    with pytest.raises(bo.BenchmarkError, match="make convert"):
        bo.val_photos(workspace / "canonical", workspace / "splits")
    with pytest.raises(bo.BenchmarkError, match="make convert"):
        bo.val_photos(workspace / "missing", workspace / "splits")


# --- Opening the models ---------------------------------------------------------------


def write_models(folder, names=bo.MODELS):
    yolo = {
        "kind": "yolo",
        "version": "v1",
        "precision": "float32",
        "input": {"name": "images", "shape": [1, 3, 64, 64]},
        "output": {"name": "output0", "shape": [1, 5, 84]},
        "classes": ["x"],
    }
    color = {
        **yolo,
        "kind": "color",
        "input": {"name": "images", "shape": ["batch", 3, 8, 8]},
        "classes": [str(c) for c in CLASSES],
        "temperature": 1.5,
        "white_balance": "none",
        "normalize": {"mean": [0.5] * 3, "std": [0.25] * 3},
    }
    models = {}
    for name in names:
        path = folder / f"{name}.onnx"
        path.write_bytes(name.encode())
        entry = color if name == "color" else yolo
        models[name] = {**entry, "file": path.name, "sha256": om.sha256(path)}
    record = {"format": om.MANIFEST_FORMAT, "models": models}
    (folder / om.MANIFEST_FILE).write_text(json.dumps(record), encoding="utf-8")


def test_the_pipeline_opens_each_model_with_the_setting(tmp_path, monkeypatch):
    write_models(tmp_path)
    opened = []
    monkeypatch.setattr(
        bo,
        "open_session",
        lambda path, threading: opened.append((path.name, threading)) or "session",
    )
    setting = Threading(threads=4, spinning=True)
    settings = PipelineSettings(detector_confidence=0.4, band_confidence=0.3)
    pipeline = bo.open_pipeline(tmp_path, setting, settings)
    assert opened == [(f"{name}.onnx", setting) for name in bo.MODELS]
    assert (pipeline.detector.confidence, pipeline.bands.confidence) == (0.4, 0.3)
    assert pipeline.color.temperature == 1.5
    assert pipeline.settings is settings


def test_a_missing_model_is_named(tmp_path):
    write_models(tmp_path, names=("detector", "color"))
    with pytest.raises(om.ModelError, match="no bands model: export the models"):
        bo.open_pipeline(tmp_path, om.THREADING, PipelineSettings())


# --- Timing ---------------------------------------------------------------------------


def test_the_settings_are_onnxruntimes_default_and_the_apps():
    assert Threading(threads=0, spinning=True) in bo.SETTINGS
    assert om.THREADING in bo.SETTINGS
    assert len(set(bo.SETTINGS)) == len(bo.SETTINGS)


class StandIn:
    """Takes ``base`` ms for a narrow photo, twice that for a wide one.

    A wide photo stops after the bands, as a photo with too few bands would.
    """

    def __init__(self, threading):
        self.base = 100.0 if threading.spinning else 50.0
        self.base += threading.threads

    def predict(self, image):
        if image.width > 50:
            stages = ("prepare", "detect", "crop", "bands")
            total = 2 * self.base
        else:
            stages = ("prepare", "detect", "crop", "bands", "color", "decode")
            total = self.base
        return SimpleNamespace(timings={**dict.fromkeys(stages, 1.0), "total": total})


@pytest.fixture
def stand_ins(monkeypatch):
    """Stand-in pipelines in place of the models; returns the settings opened."""
    opened = []

    def open_pipeline(folder, threading, settings):
        opened.append(threading)
        return StandIn(threading)

    monkeypatch.setattr(bo, "open_pipeline", open_pipeline)
    return opened


def arguments(root, *extra):
    return [
        "--models",
        str(root / "models"),
        "--canonical",
        str(root / "canonical"),
        "--splits",
        str(root / "splits"),
        "--reports",
        str(root / "reports"),
        "--warmup",
        "2",
        "--runs",
        "3",
        "--rounds",
        "2",
        *extra,
    ]


def test_the_settings_take_turns_round_after_round(workspace, stand_ins):
    assert bo.main(arguments(workspace)) == 0
    assert stand_ins == [*bo.SETTINGS, *bo.SETTINGS]


def test_the_record_holds_every_settings_times(workspace, stand_ins, capsys):
    assert bo.main(arguments(workspace)) == 0
    record = json.loads(
        (workspace / "reports" / "onnx_threading.json").read_text(encoding="utf-8")
    )
    assert record["format"] == bo.FORMAT
    assert record["command"] == "make benchmark-onnx"
    assert record["machine"] == MACHINE
    assert record["photos"] == {"split": "val", "count": 3}
    assert (record["warmup"], record["runs"], record["rounds"]) == (2, 3, 2)
    default, used, *_ = record["settings"]
    assert default["label"] == "ONNX Runtime's thread count, spinning on"
    assert (default["threads"], default["spinning"]) == (0, True)
    assert [s["used_by_app"] for s in record["settings"]] == [False, True, False, False]
    # Each round's 3 timed runs read short, wide, third: totals 50, 100, 50.
    # The 95th percentile is at rank 0.95 * 2 = 1.9 of 50, 50, 100: 95.
    assert used["rounds"] == [{"median_ms": 50.0, "p95_ms": 95.0}] * 2
    # Over both rounds: four 50s and two 100s.
    assert used["stages"]["total"] == {"runs": 6, "median_ms": 50.0, "p95_ms": 100.0}
    assert used["stages"]["color"] == {"runs": 4, "median_ms": 1.0, "p95_ms": 1.0}
    assert record["settings"][3]["stages"]["total"]["median_ms"] == 54.0
    out = capsys.readouterr().out
    assert "ONNX Runtime's thread count, spinning off: median 50.0 ms" in out
    assert "Wrote" in out


def test_the_report_marks_the_apps_setting(workspace, stand_ins):
    bo.main(arguments(workspace))
    report = (workspace / "reports" / "onnx_threading.md").read_text(encoding="utf-8")
    assert "Written by `make benchmark-onnx`" in report
    assert "Machine: Test CPU, 8 logical cores, 16.0 GB RAM" in report
    assert "3 val photos with a resistor" in report
    assert (
        "| ONNX Runtime's thread count, spinning off (used) | 50.0 | 100.0 | 50, 50"
        " | 95, 95 |"
    ) in report
    assert "| 4 threads, spinning on | 104.0 | 208.0 | 104, 104 | 197.6, 197.6 |" in (
        report
    )
    assert "| Setting | prepare (EXIF, RGB, shrink) |" in report
    assert "| 4 threads, spinning off | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 54.0 |" in (
        report
    )


def test_a_dirty_tree_is_said(workspace, stand_ins, monkeypatch):
    monkeypatch.setattr(
        bo, "git_state", lambda: SimpleNamespace(commit="abcdef123", dirty=True)
    )
    bo.main(arguments(workspace))
    report = (workspace / "reports" / "onnx_threading.md").read_text(encoding="utf-8")
    assert "at commit abcdef1 with uncommitted changes;" in report


def test_a_stage_that_never_ran_is_left_out(workspace, stand_ins):
    (workspace / "splits" / "val.txt").write_text("v-wide\n", encoding="utf-8")
    bo.main(arguments(workspace))
    report = (workspace / "reports" / "onnx_threading.md").read_text(encoding="utf-8")
    assert "classify colors" not in report


def test_missing_data_stops_without_writing(workspace, stand_ins, capsys):
    (workspace / "splits" / "val.txt").write_text("v-empty\n", encoding="utf-8")
    assert bo.main(arguments(workspace)) == 1
    assert "ERROR: no val photo with a resistor" in capsys.readouterr().err
    assert not (workspace / "reports").exists()


@pytest.mark.parametrize(
    "bad", [["--runs", "0"], ["--rounds", "0"], ["--warmup", "-1"]]
)
def test_bad_counts_are_usage_errors(workspace, bad):
    with pytest.raises(SystemExit) as raised:
        bo.main(arguments(workspace, *bad))
    assert raised.value.code == 2
