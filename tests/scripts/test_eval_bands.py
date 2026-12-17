"""Tests for scripts/eval_bands.py on labelled fixture crops with a stub localizer.

Crops are 100 x 40 px; bands are 10 px wide boxes along x. Val has two crops
from photo p3:

- p3-r0: bands B1, B2, B3, found exactly (scores 0.9, 0.8, 0.7).
- p3-r1: bands B1, B2; B1 found (0.95) and a false band at B3 (0.6).

Ranked at IoU 0.5: 0.95, 0.9, 0.8, 0.7 hit, 0.6 misses. F1 is highest after
0.7 (precision 1, recall 4/5), so the threshold is 0.7, where p3-r0 is right
and p3-r1 has one band of two. AP: precision 1 up to recall 4/5 at every IoU,
so 81 of COCO's 101 recall levels: 81/101.
"""

import json
import sys
import types

import numpy as np
import pytest
from PIL import Image

import eval_bands as eb
from ohmsight.splits import frozen_line

SIZE = (100, 40)
B1 = [10, 5, 20, 35]
B2 = [30, 5, 40, 35]
B3 = [50, 5, 60, 35]

# Crop id: (labelled bands, predicted bands, scores).
VAL = {
    "p3-r0": ([B1, B2, B3], [B3, B1, B2], [0.7, 0.9, 0.8]),
    "p3-r1": ([B1, B2], [B1, B3], [0.95, 0.6]),
}
TEST = {"p4-r0": ([B1], [B1], [0.9])}
TRAIN = {"p1-r0": ([B1], [B1], [0.9])}
HOLDOUT = {"synthetic-000009-r0": ([B1, B2], [B1, B2], [0.8, 0.7])}
EVERY = {**VAL, **TEST, **TRAIN, **HOLDOUT}


def yolo(box):
    left, top, right, bottom = box
    width, height = SIZE
    return (
        f"0 {(left + right) / 2 / width:.6f} {(top + bottom) / 2 / height:.6f}"
        f" {(right - left) / width:.6f} {(bottom - top) / height:.6f}\n"
    )


def write_crops(folder, crops):
    (folder / "images").mkdir(parents=True)
    (folder / "labels").mkdir(parents=True)
    for crop, (truth, _, _) in crops.items():
        Image.new("RGB", SIZE, (200, 180, 150)).save(folder / "images" / f"{crop}.png")
        text = "".join(yolo(box) for box in truth)
        (folder / "labels" / f"{crop}.txt").write_text(text, encoding="utf-8")


class StubFinder:
    """Returns the fixture's predictions and records which crops it saw."""

    def __init__(self):
        self.seen = []
        self.empty = False

    def predict(self, image):
        self.seen.append(image.stem)
        _, found, scores = EVERY[image.stem]
        if self.empty:
            found, scores = [], []
        return np.array(found, dtype=float).reshape(-1, 4), np.array(scores, float)


@pytest.fixture
def data(tmp_path):
    """band_labels/, derived/bands/ and splits/ with a frozen test list."""
    write_crops(tmp_path / "band_labels", {**VAL, **TEST, **TRAIN})
    write_crops(tmp_path / "derived" / "synthetic" / "holdout", HOLDOUT)
    splits = tmp_path / "splits"
    splits.mkdir()
    for name, ids in (("train", ["p1", "p2"]), ("val", ["p3"]), ("test", ["p4"])):
        (splits / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    test = (splits / "test.txt").read_bytes()
    (splits / "test.sha256").write_text(frozen_line(test), encoding="utf-8")
    weights = tmp_path / "run" / "weights" / "best.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"stub weights")
    return tmp_path


@pytest.fixture
def stub(monkeypatch):
    finder = StubFinder()
    loaded = []

    def load(weights, device, imgsz):
        loaded.append((weights, device, imgsz))
        return finder

    monkeypatch.setattr(eb, "load_finder", load)
    finder.loaded = loaded
    return finder


def argv(data, *extra):
    return [
        "--weights",
        str(data / "run" / "weights" / "best.pt"),
        "--device",
        "cpu",
        "--labelled",
        str(data / "band_labels"),
        "--derived",
        str(data / "derived"),
        "--splits",
        str(data / "splits"),
        *extra,
    ]


def run(data, *extra):
    out = data / "reports" / "bands_metrics.json"
    return eb.main(argv(data, "--out", str(out), *extra)), out


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_val_metrics_match_the_hand_worked_fixture(data, stub, capsys):
    code, out = run(data)
    assert code == 0
    assert sorted(stub.seen) == list(VAL)
    assert stub.loaded == [(data / "run" / "weights" / "best.pt", "cpu", 320)]
    record = read(out)
    assert (record["data"], record["split"]) == ("real", "val")
    assert (record["crops"], record["labelled_bands"], record["predictions"]) == (
        2,
        5,
        5,
    )
    assert record["score_threshold"] == 0.7
    assert record["score_threshold_from"] == "best F1 here"
    assert record["count_accuracy"] == 0.5
    assert record["count_errors"] == {"-1": 1, "+0": 1}
    assert record["order_accuracy"] == 0.5
    assert record["mean_iou"] == 0.8
    assert record["map50"] == record["map50_95"] == round(81 / 101, 4)
    assert record["ap_by_iou"]["0.95"] == round(81 / 101, 4)
    assert (record["precision"], record["recall"]) == (1.0, 0.8)
    assert len(record["weights_sha256"]) == 64
    assert record["method"]["imgsz"] == 320
    assert record["method"]["max_detections"] == eb.MAX_DETECTIONS
    assert {"git_commit", "git_dirty", "created"} <= set(record)
    printed = capsys.readouterr().out
    assert "At score >= 0.700: count right on 50.0%, order right on 50.0%" in printed
    assert "FROZEN TEST" not in printed


def test_real_metrics_go_to_reports_by_default(data, stub, monkeypatch):
    default = data / "reports" / "default.json"
    monkeypatch.setattr(eb, "DEFAULT_METRICS", default)
    assert eb.main(argv(data)) == 0
    assert read(default)["split"] == "val"


def test_synthetic_metrics_stay_in_the_run_folder(data, stub, capsys):
    assert eb.main(argv(data, "--data", "synthetic")) == 0
    assert stub.seen == list(HOLDOUT)
    record = read(data / "run" / "eval" / "bands_metrics.json")
    assert record["data"] == "synthetic (the renderer, not photos)"
    assert record["split"] == "synthetic holdout"
    assert (record["count_accuracy"], record["order_accuracy"]) == (1.0, 1.0)
    assert not (data / "reports").exists()


def test_the_test_split_is_used_only_when_asked_with_a_val_threshold(
    data, stub, capsys
):
    code, out = run(data, "--split", "test", "--score-threshold", "0.7")
    assert code == 0
    assert stub.seen == list(TEST)
    assert "FROZEN TEST" in capsys.readouterr().out
    record = read(out)
    assert (record["split"], record["crops"]) == ("test", 1)
    assert (record["score_threshold"], record["score_threshold_from"]) == (
        0.7,
        "given",
    )


def test_no_band_found_at_all_still_writes_metrics(data, stub, capsys):
    stub.empty = True
    code, out = run(data)
    assert code == 0
    record = read(out)
    assert record["score_threshold"] is None
    assert record["count_errors"] == {"-3": 1, "-2": 1}
    assert "At score >= -:" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra",
    [
        ("--imgsz", "100"),
        ("--data", "synthetic", "--split", "test", "--score-threshold", "0.5"),
        ("--split", "test"),  # the threshold must come from val
    ],
)
def test_usage_errors_exit_with_2(data, stub, extra):
    with pytest.raises(SystemExit) as exit_info:
        run(data, *extra)
    assert exit_info.value.code == 2
    assert stub.seen == []


def test_missing_weights_stop_before_any_output(data, stub, capsys):
    (data / "run" / "weights" / "best.pt").unlink()
    code, out = run(data)
    assert code == 1
    assert "weights not found" in capsys.readouterr().err
    assert not out.exists()


def test_no_labelled_val_crops_say_what_to_do(data, stub, capsys):
    for crop in VAL:
        (data / "band_labels" / "images" / f"{crop}.png").unlink()
    code, out = run(data)
    assert code == 1
    assert "no labelled val crops yet" in capsys.readouterr().err
    assert not out.exists()


def test_no_synthetic_holdout_says_how_to_make_it(data, stub, capsys):
    code = eb.main(argv(data, "--data", "synthetic", "--derived", str(data / "x")))
    assert code == 1
    assert "make band-crops" in capsys.readouterr().err


def test_a_crop_without_labels_is_reported(data, stub, capsys):
    (data / "band_labels" / "labels" / "p3-r1.txt").unlink()
    code, _ = run(data)
    assert code == 1
    assert "has no label file" in capsys.readouterr().err


def test_a_changed_test_list_stops_the_evaluation(data, stub, capsys):
    (data / "splits" / "test.txt").write_text("p4\np3\n", encoding="utf-8")
    code, out = run(data)
    assert code == 1
    assert "ERROR" in capsys.readouterr().err
    assert not out.exists()


def test_a_threshold_outside_0_to_1_is_reported(data, stub, capsys):
    code, _ = run(data, "--score-threshold", "2")
    assert code == 1
    assert "threshold must be from 0 to 1" in capsys.readouterr().err


def test_without_ultralytics_the_install_command_is_named(data, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "ultralytics.models", None)
    code, _ = run(data)
    assert code == 1
    assert "make setup-train" in capsys.readouterr().err


def test_the_ultralytics_wrapper_asks_for_every_band(monkeypatch, tmp_path):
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
    finder = eb.load_finder(tmp_path / "best.pt", "0", 320)
    boxes, scores = finder.predict(tmp_path / "x.png")
    assert boxes.dtype == np.float64
    assert boxes.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert scores.tolist() == pytest.approx([0.9, 0.2])
    assert utils.events.events.enabled is False
    assert calls[0] == ("load", str(tmp_path / "best.pt"))
    _, source, kwargs = calls[1]
    assert source == str(tmp_path / "x.png")
    assert kwargs == {
        "conf": eb.CONFIDENCE_FLOOR,
        "iou": eb.NMS_IOU,
        "imgsz": 320,
        "max_det": eb.MAX_DETECTIONS,
        "device": "0",
        "verbose": False,
    }
