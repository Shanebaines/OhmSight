"""Tests for scripts/export_training_csv.py on small fake run folders."""

import csv
import hashlib
import json
import re

import pytest

import export_training_csv as etc

YOLO_HEADER = [
    "epoch",
    "time",
    "train/box_loss",
    "train/cls_loss",
    "train/dfl_loss",
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
    "val/box_loss",
    "val/cls_loss",
    "val/dfl_loss",
    "lr/pg0",
    "lr/pg1",
    "lr/pg2",
]
# epoch, time, mAP50-95: epoch 3 was written, then the run stopped before its
# checkpoint; the resumed run (time from 0 again) trained epoch 3 again.
YOLO_ROWS = [
    (1, 10.0, 0.5),
    (2, 20.0, 0.7),
    (3, 30.0, 0.6),
    (3, 8.0, 0.7),
    (4, 16.0, 0.65),
]
HARDWARE = {
    "device": "cuda:0",
    "device_description": "Test GPU, 4.0 GiB",
    "cpu": "Test CPU",
    "os": "Windows-11",
}


def write_run(folder, header, rows, *, pad=False, record=None):
    """Write a run folder: results.csv, run.json, config.yaml, weights/best.pt."""
    (folder / "weights").mkdir(parents=True)
    names = [f"{name:>22}" for name in header] if pad else header
    lines = [",".join(names)] + [",".join(str(v) for v in row) for row in rows]
    (folder / "results.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    run = record or {"git_commit": "abc123", "git_dirty": False, "hardware": HARDWARE}
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (folder / "config.yaml").write_text("seed: 0\n", encoding="utf-8")
    (folder / "weights" / "best.pt").write_bytes(b"weights")
    return folder


def yolo_run(folder, **kwargs):
    rows = [
        (
            epoch,
            time,
            0.1,
            0.2,
            0.3,
            0.9,
            0.8,
            0.95,
            map50_95,
            0.4,
            0.5,
            0.6,
            0.01,
            0.01,
            0.02,
        )
        for epoch, time, map50_95 in YOLO_ROWS
    ]
    return write_run(folder, YOLO_HEADER, rows, **kwargs)


def color_run(folder):
    header = [
        "epoch",
        "time",
        "lr",
        "train_loss",
        "val_loss",
        "val_accuracy",
        "val_balanced_accuracy",
    ]
    rows = [
        (1, 12.5, 0.001, 1.7, 1.4, 0.53, 0.57),
        (2, 25.0, 0.0008, 0.9, 0.95, 0.69, 0.76),
        (3, 37.5, 0.0003, 0.8, 0.56, 0.86, 0.75),
    ]
    return write_run(folder, header, rows)


def make_runs(root):
    yolo_run(root / "detector" / "20261216T080000Z", pad=True)
    yolo_run(root / "bands" / "20261216T090000Z")
    color_run(root / "color" / "20261216T100000Z")
    return root


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


# --- Reading -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("times", "expected"),
    [
        ([], []),
        ([5.0, 10.0, 15.0], [5.0, 10.0, 15.0]),
        ([10.0, 20.0, 8.0, 16.0], [10.0, 20.0, 28.0, 36.0]),  # resumed once
        ([10.0, 4.0, 3.0, 6.0], [10.0, 14.0, 17.0, 20.0]),  # resumed twice
    ],
)
def test_the_time_adds_up_over_resumes(times, expected):
    assert etc.elapsed(times) == expected


def test_yolo_epochs_sum_the_losses_and_keep_the_last_row_of_each_epoch(tmp_path):
    run = yolo_run(tmp_path / "run", pad=True)  # older Ultralytics pads the names
    rows = etc.yolo_epochs(run / "results.csv")
    assert [row["epoch"] for row in rows] == [1, 2, 3, 4]
    assert [row["elapsed_seconds"] for row in rows] == [10.0, 20.0, 38.0, 46.0]
    assert [row["val_map50_95"] for row in rows] == [0.5, 0.7, 0.7, 0.65]
    first = rows[0]
    assert first["train_loss"] == pytest.approx(0.6)
    assert first["val_loss"] == pytest.approx(1.5)
    assert (first["val_precision"], first["val_recall"], first["val_map50"]) == (
        0.9,
        0.8,
        0.95,
    )
    assert first["lr"] == 0.01  # lr/pg0


def test_the_best_epoch_is_the_first_with_the_best_metric(tmp_path):
    rows = etc.yolo_epochs(yolo_run(tmp_path / "run") / "results.csv")
    assert etc.best_row("detector", rows)["epoch"] == 2  # 0.7 in epochs 2 and 3
    colors = etc.color_epochs(color_run(tmp_path / "color") / "results.csv")
    assert etc.best_row("color", colors)["epoch"] == 2  # balanced accuracy 0.76


def test_color_epochs_read_the_trainers_columns(tmp_path):
    rows = etc.color_epochs(color_run(tmp_path / "run") / "results.csv")
    assert rows[1] == {
        "epoch": 2,
        "train_loss": 0.9,
        "val_loss": 0.95,
        "val_accuracy": 0.69,
        "val_balanced_accuracy": 0.76,
        "lr": 0.0008,
        "elapsed_seconds": 25.0,
    }


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("epoch,time\n", "has no epochs yet"),
        ("epoch,time,train/box_loss\n1,2,3\n", "no train/ or val/ loss columns"),
        (
            "epoch,time,train/a,val/a\n1,2,3,4\n",
            "has no 'metrics/precision(B)' column",
        ),
        (
            "epoch,time,train/a,val/a\n1,soon,3,4\n",
            "'time' is not a number: 'soon'",
        ),
    ],
)
def test_a_malformed_results_file_is_reported(tmp_path, text, message):
    path = tmp_path / "results.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(etc.ExportError, match=re.escape(message)):
        etc.yolo_epochs(path)


def test_a_missing_results_file_is_reported(tmp_path):
    with pytest.raises(etc.ExportError, match="cannot read"):
        etc.color_epochs(tmp_path / "results.csv")


def test_the_newest_run_with_results_is_chosen(tmp_path):
    make_runs(tmp_path)
    (tmp_path / "color" / "eval" / "20261216T110000Z").mkdir(parents=True)
    (tmp_path / "color" / "20261216T120000Z").mkdir()  # started, no epoch yet
    color_run(tmp_path / "color" / "20261216T070000Z")  # older
    assert etc.newest_run("color", tmp_path) == tmp_path / "color" / "20261216T100000Z"


def test_a_model_without_runs_says_how_to_make_one(tmp_path):
    with pytest.raises(etc.ExportError, match="make train-local"):
        etc.newest_run("detector", tmp_path)


def test_a_run_is_given_by_its_folder_or_its_best_weights(tmp_path):
    run = yolo_run(tmp_path / "run")
    assert etc.run_of(run) == run
    assert etc.run_of(run / "weights" / "best.pt") == run


# --- The summary ---------------------------------------------------------------------


def test_the_summary_row_records_the_run_and_its_best_val_metrics(tmp_path):
    folder = yolo_run(tmp_path / "detector" / "20261216T080000Z")
    row = etc.read_run("detector", folder).summary()
    assert row == {
        "model": "detector",
        "run_id": "detector/20261216T080000Z",
        "config_sha256": hashlib.sha256(
            (folder / "config.yaml").read_bytes()
        ).hexdigest(),
        "git_commit": "abc123",
        "git_dirty": "false",
        "device": "cuda:0",
        "hardware": "Test GPU, 4.0 GiB",
        "cpu": "Test CPU",
        "os": "Windows-11",
        "total_training_seconds": "46",
        "epochs_trained": 4,
        "best_epoch": 2,
        "best_by": "val_map50_95",
        "best_val_loss": "1.5",
        "best_val_precision": "0.9",
        "best_val_recall": "0.8",
        "best_val_map50": "0.95",
        "best_val_map50_95": "0.7",
        "best_val_accuracy": "",
        "best_val_balanced_accuracy": "",
    }


def test_a_run_without_hardware_leaves_those_cells_empty(tmp_path):
    folder = yolo_run(tmp_path / "run", record={"git_commit": "abc"})
    row = etc.read_run("bands", folder).summary()
    assert (row["device"], row["hardware"], row["git_dirty"]) == ("", "", "")


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda run: (run / "run.json").unlink(), "has no readable run.json"),
        (lambda run: (run / "run.json").write_text("[]"), "run.json is malformed"),
        (lambda run: (run / "config.yaml").unlink(), "has no config.yaml"),
    ],
)
def test_the_summary_needs_run_json_and_config_yaml(tmp_path, damage, message):
    folder = yolo_run(tmp_path / "run")
    damage(folder)
    with pytest.raises(etc.ExportError, match=message):
        etc.read_run("detector", folder).summary()


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (3.0, "3"),
        (0.000791238848, "0.000791239"),
        (75.04921, "75.0492"),
        (1e-7, "1e-07"),
    ],
)
def test_numbers_are_written_plainly(value, text):
    assert etc.number(value) == text


def test_not_a_number_is_written_as_nan():
    assert etc.number(float("nan")) == "nan"


# --- Command line --------------------------------------------------------------------


def test_main_writes_four_plain_csv_files(tmp_path, capsys):
    runs, out = make_runs(tmp_path / "runs"), tmp_path / "csv"
    assert etc.main(["--runs", str(runs), "--out", str(out)]) == 0
    names = sorted(path.name for path in out.iterdir())
    assert names == [
        "final_summary.csv",
        "training_bands.csv",
        "training_color.csv",
        "training_detector.csv",
    ]
    detector = (out / "training_detector.csv").read_bytes().decode("utf-8")
    assert detector.splitlines()[0] == ",".join(etc.YOLO_COLUMNS)  # no index column
    assert "\r" not in detector
    assert detector.splitlines()[3] == "3,0.6,1.5,0.9,0.8,0.95,0.7,0.01,38"
    color = read(out / "training_color.csv")
    assert list(color[0]) == list(etc.COLOR_COLUMNS)
    assert [row["elapsed_seconds"] for row in color] == ["12.5", "25", "37.5"]
    summary = read(out / "final_summary.csv")
    assert [row["model"] for row in summary] == ["detector", "bands", "color"]
    assert list(summary[0]) == list(etc.SUMMARY_COLUMNS)
    assert summary[2]["best_val_balanced_accuracy"] == "0.76"
    assert summary[2]["best_val_map50"] == ""
    printed = capsys.readouterr().out
    assert "detector: " in printed
    assert "4 epochs" in printed
    assert "Summary of 3 models" in printed


def test_main_uses_the_runs_it_is_given(tmp_path):
    runs, out = make_runs(tmp_path / "runs"), tmp_path / "csv"
    other = color_run(tmp_path / "elsewhere" / "20250101T000000Z")
    argv = ["--runs", str(runs), "--out", str(out), "--models", "color"]
    assert etc.main([*argv, "--run", f"color={other / 'weights' / 'best.pt'}"]) == 0
    [row] = read(out / "final_summary.csv")
    assert row["run_id"] == "color/20250101T000000Z"
    assert not (out / "training_detector.csv").exists()


def test_main_reports_a_missing_run(tmp_path, capsys):
    assert etc.main(["--runs", str(tmp_path), "--out", str(tmp_path / "csv")]) == 1
    assert "ERROR: no detector run" in capsys.readouterr().err
    assert not (tmp_path / "csv").exists()


@pytest.mark.parametrize("run", ["color", "thing=path", "color="])
def test_main_rejects_a_bad_run_argument(run):
    with pytest.raises(SystemExit) as stop:
        etc.main(["--run", run])
    assert stop.value.code == 2
