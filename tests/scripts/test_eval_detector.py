"""Tests for scripts/eval_detector.py on a 5-image fixture with a stub model.

The fixture is the one of tests/eval/test_eval_detection.py, drawn as real
image and label files: its metrics are worked out by hand there.
"""

import json
import sys
import types

import numpy as np
import pytest
from PIL import Image

import eval_detector as ed
from ohmsight.eval.detection import ImageBoxes, evaluate
from ohmsight.splits import frozen_line

SIZE = 100  # px, every fixture image is SIZE x SIZE
BOX = [10, 10, 40, 40]
SHIFTED = [16, 10, 46, 40]  # IoU 2/3 with BOX
LABEL = "0 0.25 0.25 0.3 0.3\n"  # BOX on a 100 x 100 image

# Image id: (labelled, predicted boxes, scores). Val is the hand-worked fixture.
VAL = {
    "a": (True, [BOX], [0.9]),  # found exactly
    "b": (True, [SHIFTED], [0.8]),  # found with IoU 2/3
    "c": (False, [BOX], [0.7]),  # no resistor, one false prediction
    "d": (True, [], []),  # missed
    "e": (False, [], []),  # nothing at all
}
TEST = {"f": (True, [BOX], [0.6]), "g": (False, [], [])}
TRAIN = {"h": (True, [], [])}

MAP50 = 67 / 101
MAP50_95 = (4 * 67 + 6 * 34) / 1010


class StubDetector:
    """Returns the fixture's predictions and records which images it saw."""

    def __init__(self):
        self.seen = []

    def predict(self, image):
        self.seen.append(image.stem)
        _, boxes, scores = {**VAL, **TEST, **TRAIN}[image.stem]
        return np.array(boxes, dtype=float).reshape(-1, 4), np.array(scores, float)


@pytest.fixture
def data(tmp_path):
    """canonical/detection and splits/ with a frozen test list, in tmp_path."""
    images = tmp_path / "canonical" / "detection" / "images"
    labels = tmp_path / "canonical" / "detection" / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    for image_id, (labelled, _, _) in {**VAL, **TEST, **TRAIN}.items():
        Image.new("RGB", (SIZE, SIZE), (200, 200, 200)).save(images / f"{image_id}.jpg")
        (labels / f"{image_id}.txt").write_text(LABEL if labelled else "", "utf-8")
    splits = tmp_path / "splits"
    splits.mkdir()
    for name, ids in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        (splits / f"{name}.txt").write_text("\n".join(ids) + "\n", "utf-8")
    test = (splits / "test.txt").read_bytes()
    (splits / "test.sha256").write_text(frozen_line(test), "utf-8")
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"stub weights")
    return tmp_path


@pytest.fixture
def stub(monkeypatch):
    detector = StubDetector()
    loaded = []

    def load(weights, device, imgsz):
        loaded.append((weights, device, imgsz))
        return detector

    monkeypatch.setattr(ed, "load_detector", load)
    detector.loaded = loaded
    return detector


def run(data, *extra):
    out = data / "reports"
    argv = [
        "--weights",
        str(data / "best.pt"),
        "--device",
        "cpu",
        "--canonical",
        str(data / "canonical"),
        "--splits",
        str(data / "splits"),
        "--out",
        str(out / "detector_metrics.json"),
        "--pr-curve",
        str(out / "detector_pr_curve.png"),
        "--samples",
        str(out / "detector_samples.png"),
        *extra,
    ]
    return ed.main(argv), out


def test_val_metrics_match_the_hand_worked_fixture(data, stub, capsys):
    code, out = run(data)
    assert code == 0
    assert stub.seen == list(VAL)
    assert stub.loaded == [(data / "best.pt", "cpu", 640)]
    record = json.loads((out / "detector_metrics.json").read_text("utf-8"))
    assert record["split"] == "val"
    assert record["images"] == 5
    assert record["images_without_resistor"] == 2
    assert record["labelled_boxes"] == 3
    assert record["predictions"] == 3
    assert record["precision"] == 1.0
    assert record["recall"] == round(2 / 3, 4)
    assert record["f1"] == 0.8
    assert record["score_threshold"] == 0.8
    assert record["map50"] == round(MAP50, 4)
    assert record["map50_95"] == round(MAP50_95, 4)
    assert record["ap_by_iou"]["0.65"] == round(67 / 101, 4)
    assert record["ap_by_iou"]["0.70"] == round(34 / 101, 4)
    assert len(record["weights_sha256"]) == 64
    assert record["method"]["imgsz"] == 640
    assert {"git_commit", "git_dirty", "created"} <= set(record)
    with Image.open(out / "detector_pr_curve.png") as curve:
        assert curve.size == (760, 600)
    with Image.open(out / "detector_samples.png") as samples:
        rows = 2  # 5 images, 4 per row
        width = ed.GAP + ed.COLUMNS * (ed.TILE[0] + ed.GAP)
        height = ed.HEADER + rows * (ed.TILE[1] + ed.CAPTION + ed.GAP)
        assert samples.size == (width, height)
    printed = capsys.readouterr().out
    assert "mAP@50 0.663, mAP@50-95 0.467" in printed
    assert "FROZEN TEST" not in printed


def test_the_test_split_is_used_only_when_asked_for(data, stub, capsys):
    code, out = run(data, "--split", "test")
    assert code == 0
    assert stub.seen == list(TEST)
    assert "FROZEN TEST" in capsys.readouterr().out
    record = json.loads((out / "detector_metrics.json").read_text("utf-8"))
    assert (record["split"], record["images"], record["map50"]) == ("test", 2, 1.0)


def test_missing_weights_stop_before_any_output(data, stub, capsys):
    (data / "best.pt").unlink()
    code, out = run(data)
    assert code == 1
    assert "weights not found" in capsys.readouterr().err
    assert not out.exists()
    assert stub.seen == []


def test_a_changed_test_list_stops_the_evaluation(data, stub, capsys):
    (data / "splits" / "test.txt").write_text("f\ng\nh\n", "utf-8")
    code, out = run(data)
    assert code == 1
    assert "ERROR" in capsys.readouterr().err
    assert not out.exists()


def test_a_synthetic_image_in_val_is_refused(data, stub, capsys):
    (data / "splits" / "val.txt").write_text("a\nsynthetic-0001\n", "utf-8")
    code, _ = run(data)
    assert code == 1
    assert "SYNTHETIC IMAGE IN VAL" in capsys.readouterr().err


def test_a_missing_image_is_reported(data, stub, capsys):
    (data / "canonical" / "detection" / "images" / "c.jpg").unlink()
    code, _ = run(data)
    assert code == 1
    assert "such as c" in capsys.readouterr().err


def test_a_split_without_resistors_has_no_metrics(data, stub, capsys):
    (data / "splits" / "val.txt").write_text("c\ne\n", "utf-8")
    code, out = run(data)
    assert code == 1
    assert "no labelled boxes" in capsys.readouterr().err
    assert not out.exists()


def test_imgsz_must_be_a_multiple_of_32(data, stub):
    with pytest.raises(SystemExit) as exit_info:
        run(data, "--imgsz", "100")
    assert exit_info.value.code == 2


def test_without_ultralytics_the_install_command_is_named(data, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "ultralytics.models", None)
    code, _ = run(data)
    assert code == 1
    assert "make setup-train" in capsys.readouterr().err


def test_the_ultralytics_wrapper_asks_for_every_box(monkeypatch, tmp_path):
    calls = []

    class Tensor:
        def __init__(self, values):
            self.values = np.array(values, dtype=np.float32)

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    class FakeYOLO:
        def __init__(self, weights):
            calls.append(("load", weights))

        def predict(self, source, **kwargs):
            calls.append(("predict", source, kwargs))
            boxes = types.SimpleNamespace(
                xyxy=Tensor([[1, 2, 3, 4], [5, 6, 7, 8]]), conf=Tensor([0.9, 0.2])
            )
            return [types.SimpleNamespace(boxes=boxes)]

    models = types.ModuleType("ultralytics.models")
    models.YOLO = FakeYOLO
    utils = types.ModuleType("ultralytics.utils")
    utils.events = types.SimpleNamespace(events=types.SimpleNamespace(enabled=True))
    monkeypatch.setitem(sys.modules, "ultralytics", types.ModuleType("ultralytics"))
    monkeypatch.setitem(sys.modules, "ultralytics.models", models)
    monkeypatch.setitem(sys.modules, "ultralytics.utils", utils)
    detector = ed.load_detector(tmp_path / "best.pt", "0", 320)
    boxes, scores = detector.predict(tmp_path / "x.jpg")
    assert boxes.dtype == np.float64
    assert boxes.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert scores.tolist() == pytest.approx([0.9, 0.2])
    assert utils.events.events.enabled is False
    assert calls[0] == ("load", str(tmp_path / "best.pt"))
    _, source, kwargs = calls[1]
    assert source == str(tmp_path / "x.jpg")
    assert kwargs == {
        "conf": ed.CONFIDENCE_FLOOR,
        "iou": ed.NMS_IOU,
        "imgsz": 320,
        "max_det": ed.MAX_DETECTIONS,
        "device": "0",
        "verbose": False,
    }


def test_read_truth_turns_labels_into_pixel_boxes(data):
    images = data / "canonical" / "detection" / "images"
    assert ed.read_truth(images / "a.jpg") == pytest.approx(np.array([BOX], float))
    assert ed.read_truth(images / "c.jpg").shape == (0, 4)
    (data / "canonical" / "detection" / "labels" / "c.txt").unlink()
    assert ed.read_truth(images / "c.jpg").shape == (0, 4)


def test_sample_indexes_spread_over_the_split():
    assert ed.sample_indexes(5) == [0, 1, 2, 3, 4]
    chosen = ed.sample_indexes(69)
    assert len(chosen) == ed.SAMPLE_COUNT
    assert (chosen[0], chosen[-1]) == (0, 68)


def test_figures_draw_without_any_prediction(data):
    image = data / "canonical" / "detection" / "images" / "a.jpg"
    record = ImageBoxes.of([BOX], [], [])
    metrics = evaluate([record])
    assert metrics.threshold is None
    assert ed.draw_pr_curve(metrics, "title").size == (760, 600)
    assert ed.draw_samples([image], [record], None, "title").width > 0


def test_samples_draw_at_most_the_highest_predictions(data):
    image = data / "canonical" / "detection" / "images" / "a.jpg"
    many = ed.MAX_DRAWN + 5
    record = ImageBoxes.of([BOX], [BOX] * many, np.linspace(0.9, 0.5, many))
    sheet = ed.draw_samples([image], [record], 0.5, "title")
    assert sheet.size[1] == ed.HEADER + ed.TILE[1] + ed.CAPTION + ed.GAP


def test_write_replaces_files_whole(tmp_path):
    path = tmp_path / "deep" / "file.json"
    ed._write(path, b"one")
    ed._write(path, b"two")
    assert path.read_bytes() == b"two"
    assert [p.name for p in path.parent.iterdir()] == ["file.json"]


def test_paths_inside_the_repository_are_shown_relative(tmp_path):
    inside = ed.REPO_ROOT / "runs" / "detector" / "best.pt"
    assert ed._display(inside) == "runs/detector/best.pt"
    assert ed._display(tmp_path / "best.pt") == (tmp_path / "best.pt").as_posix()


def test_sha256_of_a_file(tmp_path):
    path = tmp_path / "x"
    path.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert ed.sha256(path) == expected
