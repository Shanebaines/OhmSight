"""Tests for scripts/export_onnx.py.

The checks on the command line and the run folders need no training
libraries. The export itself runs on tiny runs made here (module fixture):
randomly initialized YOLO11n networks with one class at 64 px, a MobileNetV3
color classifier at 32 px with a temperature, and drawn band crops for the
int8 check. Those tests skip without the train group.
"""

import csv
import json
import sys

import numpy as np
import pytest
import yaml
from PIL import Image

import export_onnx as eo
from ohmsight.color import CLASSES
from ohmsight.runtime import onnx_models as om

TRAIN_GROUP = ("torch", "torchvision", "ultralytics", "onnx", "onnxruntime")


def make_run(root, name, weights_bytes=b"weights", config=None):
    """runs/<name>/<time>/ with config.yaml, run.json and weights/best.pt."""
    folder = root / "runs" / name / "20261216T000000Z"
    (folder / "weights").mkdir(parents=True)
    weights = folder / "weights" / "best.pt"
    weights.write_bytes(weights_bytes)
    settings = config or {"model": "yolo11n", "imgsz": 64, "epochs": 1}
    (folder / "config.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    run = {"git_commit": "abc123", "git_dirty": False, "created": "2026-12-16"}
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    return weights


def argv(detector, bands, color, out, *extra):
    return [
        "--detector",
        str(detector),
        "--bands",
        str(bands),
        "--color",
        str(color),
        "--out",
        str(out),
        *extra,
    ]


# --- Checks before the export (no training libraries) --------------------------------


@pytest.fixture
def fake_runs(tmp_path):
    weights = [make_run(tmp_path / name, name) for name in ("detector", "bands")]
    color = make_run(tmp_path / "color", "color")
    (color.parent / "temperature.json").write_text("{}", encoding="utf-8")
    return (*weights, color)


def test_a_run_records_where_its_weights_come_from(fake_runs):
    run = eo.read_run(fake_runs[0])
    assert run.folder == fake_runs[0].parent.parent
    assert run.config["imgsz"] == 64
    assert run.training["weights_sha256"] == om.sha256(fake_runs[0])
    assert run.training["config_sha256"] == om.sha256(run.folder / "config.yaml")
    assert (run.training["git_commit"], run.training["git_dirty"]) == ("abc123", False)
    assert run.training["epochs"] == 1


def test_missing_weights_stop_before_any_export(fake_runs, tmp_path, capsys):
    _, bands, color = fake_runs
    out = tmp_path / "models"
    assert eo.main(argv(tmp_path / "missing.pt", bands, color, out)) == 1
    assert "weights not found" in capsys.readouterr().err
    assert not out.exists()


def test_weights_outside_a_run_folder_are_refused(fake_runs, tmp_path, capsys):
    loose = tmp_path / "best.pt"
    loose.write_bytes(b"weights")
    assert eo.main(argv(loose, *fake_runs[1:], tmp_path / "models")) == 1
    assert "not in a training run folder" in capsys.readouterr().err


def test_a_malformed_run_is_refused(fake_runs, tmp_path, capsys):
    (fake_runs[0].parent.parent / "config.yaml").write_text("- a list", "utf-8")
    assert eo.main(argv(*fake_runs, tmp_path / "models")) == 1
    assert "malformed" in capsys.readouterr().err


def test_a_classifier_without_its_temperature_is_refused(fake_runs, tmp_path, capsys):
    (fake_runs[2].parent / "temperature.json").unlink()
    assert eo.main(argv(*fake_runs, tmp_path / "models")) == 1
    assert "temperature.json not found" in capsys.readouterr().err


def test_int8_without_band_crops_says_how_to_make_them(fake_runs, tmp_path, capsys):
    out = tmp_path / "models"
    code = eo.main(argv(*fake_runs, out, "--int8", "--derived", str(tmp_path / "x")))
    assert code == 1
    assert "make color-crops" in capsys.readouterr().err


def test_without_ultralytics_the_install_command_is_named(
    fake_runs, tmp_path, monkeypatch, capsys
):
    monkeypatch.setitem(sys.modules, "ultralytics.models", None)
    assert eo.main(argv(*fake_runs, tmp_path / "models")) == 1
    assert "make setup-train" in capsys.readouterr().err


def test_without_onnxruntime_the_install_command_is_named(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(eo.ExportError, match="make setup-train"):
        eo.io_shapes(tmp_path / "model.onnx")
    monkeypatch.setitem(sys.modules, "onnxruntime.quantization", None)
    with pytest.raises(eo.ExportError, match="make setup-train"):
        eo.quantize_color(tmp_path / "a.onnx", tmp_path / "b.onnx")


def test_tool_versions_name_what_is_missing(monkeypatch):
    monkeypatch.setattr(eo, "TOOLS", ("numpy", "not-a-package-0"))
    versions = eo.tool_versions()
    assert versions["numpy"] == np.__version__
    assert versions["not-a-package-0"] is None


# --- The export (train group) --------------------------------------------------------


def yolo_weights(root, name, classes):
    import torch
    from ultralytics.nn.tasks import DetectionModel

    torch.manual_seed(0)
    network = DetectionModel("yolo11n.yaml", nc=len(classes), verbose=False)
    network.names = dict(enumerate(classes))
    weights = make_run(root, name)
    torch.save({"model": network, "train_args": {"imgsz": 64}}, weights)
    return weights


def color_weights(root):
    from ohmsight.color.calibration import Calibration
    from ohmsight.train.color import ColorConfig, build_model, save_checkpoint
    from ohmsight.train.common import config_dict

    config = ColorConfig(imgsz=32, pretrained=False)
    weights = make_run(root, "color", config=config_dict(config))
    save_checkpoint(weights, build_model(config.model, pretrained=False), config, 3)
    Calibration(1.5, 12, "synthetic holdout", 0.2, 0.1, 1.0, 0.9).save(
        weights.parent / "temperature.json"
    )
    return weights


def band_crops(root):
    """derived/colors/ with one drawn crop per color in train and holdout."""
    derived = root / "derived"
    rows = []
    for split in ("train", "holdout"):
        (derived / split).mkdir(parents=True)
        for index, color in enumerate(CLASSES):
            path = derived / split / f"{color}.png"
            Image.new("RGB", (64, 64), (20 * index, 255 - 20 * index, 90)).save(path)
            rows.append(
                {
                    "band_id": f"{split}-{color}",
                    "path": f"{split}/{color}.png",
                    "source": "synthetic",
                    "split": split,
                    "color": str(color),
                    "image_id": f"synthetic-0-{index:06d}",
                    "gains": "1 1 1",
                }
            )
    with (derived / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return derived


@pytest.fixture(scope="module")
def tiny_runs(tmp_path_factory):
    for module in TRAIN_GROUP:
        pytest.importorskip(module)
    root = tmp_path_factory.mktemp("export")
    detector = yolo_weights(root / "d", "detector", ["resistor"])
    bands = yolo_weights(root / "b", "bands", ["band"])
    return root, detector, bands, color_weights(root / "c"), band_crops(root)


@pytest.fixture(scope="module")
def exported(tiny_runs):
    root, detector, bands, color, derived = tiny_runs
    out = root / "models"
    code = eo.main(
        argv(detector, bands, color, out, "--int8", "--derived", str(derived))
    )
    assert code == 0
    record = json.loads((out / om.MANIFEST_FILE).read_text(encoding="utf-8"))
    return out, record


def test_the_manifest_describes_every_exported_model(exported, tiny_runs):
    out, record = exported
    _, detector, _, color, _ = tiny_runs
    assert record["format"] == om.MANIFEST_FORMAT
    assert set(record["tools"]) == set(eo.TOOLS)
    assert list(record["models"]) == ["detector", "bands", "color", "color_int8"]
    for name, entry in record["models"].items():
        file = out / entry["file"]
        assert entry["file"] == eo.FILES[name]
        assert entry["sha256"] == om.sha256(file)
        assert entry["bytes"] == file.stat().st_size
        assert entry["opset"] == eo.OPSET
        assert entry["version"] == "20261216T000000Z"
        assert entry["training"]["git_commit"] == "abc123"
    yolo = record["models"]["detector"]
    assert yolo["input"]["shape"] == [1, 3, 64, 64]
    assert yolo["output"]["shape"] == [1, 5, 84]
    assert yolo["classes"] == ["resistor"]
    assert yolo["license"] == eo.YOLO_LICENSE
    assert yolo["training"]["config_sha256"] == om.sha256(
        detector.parent.parent / "config.yaml"
    )
    assert record["models"]["bands"]["classes"] == ["band"]
    float_model, int8 = record["models"]["color"], record["models"]["color_int8"]
    assert float_model["input"]["shape"] == ["batch", 3, 32, 32]
    assert float_model["output"]["shape"] == ["batch", 12]
    assert float_model["classes"] == [str(c) for c in CLASSES]
    assert float_model["temperature"] == 1.5
    assert float_model["white_balance"] == "none"
    assert float_model["epoch"] == 3
    assert float_model["training"]["weights_sha256"] == om.sha256(color)
    assert int8["precision"].startswith("int8")
    assert int8["bytes"] < float_model["bytes"]
    check = int8["quantization"]["check_against_float32"]
    assert (check["crops"], check["on"]) == (12, "synthetic holdout")
    assert 0 <= check["top1_agreement"] <= 1
    assert not list(out.glob(".export-*"))


def test_the_runtime_runs_what_was_exported(exported):
    out, _ = exported
    for name in ("detector", "bands"):
        boxes, scores = om.YoloModel.load(out, name).predict(
            Image.new("RGB", (100, 60), "gray")
        )
        assert boxes.shape[1:] == (4,)
        assert scores.shape == (len(boxes),)
    crops = [np.full((32, 32, 3), 120, np.uint8), Image.new("RGB", (64, 64), "red")]
    for name in ("color", "color_int8"):
        probabilities = om.ColorModel.load(out, name).probabilities(crops)
        assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_the_onnx_classifier_gives_the_pytorch_logits(exported, tiny_runs):
    from ohmsight.train.color import load_classifier

    out, _ = exported
    crops = [
        np.random.default_rng(seed).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        for seed in range(4)
    ]
    expected = load_classifier(tiny_runs[3]).logits(crops)
    assert (
        np.abs(om.ColorModel.load(out, "color").logits(crops) - expected).max() < 1e-4
    )


def test_an_export_without_int8_removes_an_old_int8_model(tiny_runs, capsys):
    root, detector, bands, color, _ = tiny_runs
    out = root / "again"
    out.mkdir()
    (out / "color_int8.onnx").write_bytes(b"from an earlier export")
    assert eo.main(argv(detector, bands, color, out)) == 0
    assert not (out / "color_int8.onnx").exists()
    record = json.loads((out / om.MANIFEST_FILE).read_text(encoding="utf-8"))
    assert list(record["models"]) == ["detector", "bands", "color"]
    assert "make parity" in capsys.readouterr().out


def test_weights_of_the_wrong_model_are_refused(tiny_runs, capsys):
    root, _, bands, color, _ = tiny_runs
    out = root / "wrong"
    assert eo.main(argv(bands, bands, color, out)) == 1
    assert "predicts ['band'], not ['resistor']" in capsys.readouterr().err
    assert not (out / om.MANIFEST_FILE).exists()
