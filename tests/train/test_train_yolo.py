"""Tests for ohmsight.train.yolo: color-safe settings, data lists, the training call."""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from ohmsight.train.augment import HUE_CAP
from ohmsight.train.common import ConfigError, Device, from_mapping
from ohmsight.train.yolo import (
    COLOR_RULES,
    HSV_H_LIMIT,
    TrainingError,
    YoloAugment,
    YoloConfig,
    display_path,
    image_index,
    is_negative,
    label_path,
    model_source,
    train_arguments,
    train_yolo,
    ultralytics_device,
    uses_amp,
    write_data_yaml,
)

CPU = Device("cpu", "test CPU")  # what the ultralytics fixture picks

# --- Color-safe augmentation ---------------------------------------------------------


def test_hsv_h_limit_is_one_ultralytics_hue_step_within_the_cap():
    assert pytest.approx(1 / 180) == HSV_H_LIMIT
    assert HSV_H_LIMIT <= HUE_CAP


@pytest.mark.parametrize("gain", [-HSV_H_LIMIT, -0.001, 0.0, 0.003, HSV_H_LIMIT])
def test_within_the_limit_ultralytics_turns_hue_at_most_one_step(gain):
    # Ultralytics' RandomHSV (ultralytics/data/augment.py) builds its hue table
    # as ((x + r * 180) % 180).astype(uint8), with r drawn from [-hsv_h, hsv_h].
    hue = np.arange(180, dtype=np.float64)
    turned = ((hue + gain * 180) % 180).astype(np.uint8).astype(np.float64)
    steps = np.minimum(np.abs(turned - hue), 180 - np.abs(turned - hue))
    assert steps.max() / 180 <= HUE_CAP


def test_the_briefs_cap_as_hsv_h_would_turn_hue_past_the_cap():
    hue = np.arange(180, dtype=np.float64)
    turned = ((hue - HUE_CAP * 180) % 180).astype(np.uint8).astype(np.float64)
    steps = np.minimum(np.abs(turned - hue), 180 - np.abs(turned - hue))
    assert steps.max() / 180 > HUE_CAP  # 2 steps: 0.011


@pytest.mark.parametrize("hsv_h", [0.0056, 0.01, 0.015, -0.001])
def test_hsv_h_beyond_one_hue_step_is_refused_with_the_reason(hsv_h):
    with pytest.raises(ConfigError, match=r"augment\.hsv_h .*hue cap of 0\.01"):
        from_mapping(YoloConfig, {"augment": {"hsv_h": hsv_h}})


def test_hsv_h_at_the_limit_is_accepted():
    assert YoloAugment(hsv_h=HSV_H_LIMIT).hsv_h == HSV_H_LIMIT


@pytest.mark.parametrize("name", ["bgr", "mixup", "cutmix", "copy_paste", "hue"])
def test_color_unsafe_settings_cannot_be_configured(name):
    with pytest.raises(ConfigError, match=f"unknown setting augment.{name}"):
        from_mapping(YoloConfig, {"augment": {name: 0.0}})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("hsv_s", 1.5),
        ("hsv_v", -0.1),
        ("degrees", 181.0),
        ("translate", 1.1),
        ("scale", 0.95),
        ("shear", 46.0),
        ("perspective", 0.01),
        ("flipud", 1.5),
        ("fliplr", -0.5),
        ("mosaic", 2.0),
        ("close_mosaic", -1),
    ],
)
def test_augment_settings_out_of_range_are_refused(name, value):
    with pytest.raises(ConfigError, match=f"augment.{name} must lie within"):
        from_mapping(YoloConfig, {"augment": {name: value}})


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"model": "yolo11x"}, "model"),
        ({"seed": -1}, "seed must be 0 to"),
        ({"epochs": 0}, "epochs must be 1 to"),
        ({"patience": 0}, "patience must be 1 to"),
        ({"imgsz": 16}, "imgsz must be 32 to"),
        ({"imgsz": 650}, "imgsz must be a multiple of 32"),
        ({"batch": 0}, "batch must be 1 to"),
        ({"workers": 65}, "workers must be 0 to"),
        ({"device": "tpu"}, "device"),
        ({"epoch": 5}, "unknown setting epoch"),
    ],
)
def test_bad_settings_are_refused(data, message):
    with pytest.raises(ConfigError, match=message):
        from_mapping(YoloConfig, data)


def test_color_rules_cannot_be_changed():
    with pytest.raises(TypeError):
        COLOR_RULES["mixup"] = 0.5  # type: ignore[index]


# --- Ultralytics arguments -----------------------------------------------------------


def test_train_arguments_map_the_config_and_fix_the_color_rules(tmp_path):
    config = YoloConfig(epochs=7, patience=3, imgsz=320, batch=4, workers=0)
    run_dir = tmp_path / "runs" / "detector" / "20261214T000000Z"
    args = train_arguments(config, tmp_path / "data.yaml", run_dir, CPU)
    assert args["data"] == (tmp_path / "data.yaml").as_posix()
    assert (args["epochs"], args["patience"], args["imgsz"]) == (7, 3, 320)
    assert (args["batch"], args["workers"], args["device"]) == (4, 0, "cpu")
    assert args["seed"] == 0
    assert args["deterministic"] is True
    assert Path(args["project"]) / args["name"] == run_dir.resolve()
    assert args["exist_ok"] is True
    for name, value in COLOR_RULES.items():
        assert args[name] == value == 0.0
    assert args["hsv_h"] == config.augment.hsv_h
    assert args["hsv_s"] == config.augment.hsv_s
    assert args["flipud"] == config.augment.flipud
    assert args["close_mosaic"] == config.augment.close_mosaic
    assert args["amp"] is False  # mixed precision never on the CPU


def test_mixed_precision_is_used_only_on_a_cuda_gpu(tmp_path):
    gpu = Device("cuda:0", "Test GPU")
    assert uses_amp(True, gpu) is True
    assert uses_amp(False, gpu) is False
    assert uses_amp(True, CPU) is False
    assert uses_amp(True, Device("mps", "Apple GPU")) is False
    args = train_arguments(YoloConfig(), tmp_path / "data.yaml", tmp_path / "r", gpu)
    assert args["amp"] is True


@pytest.mark.parametrize(
    ("name", "expected"),
    [("cuda:0", "0"), ("cuda:1", "1"), ("cpu", "cpu"), ("mps", "mps")],
)
def test_ultralytics_device_names(name, expected):
    assert ultralytics_device(Device(name, "x")) == expected


def test_model_source_is_a_weights_path_or_an_architecture(tmp_path):
    weights = (tmp_path / "yolo11n.pt").as_posix()
    assert model_source(YoloConfig(), tmp_path) == weights
    small = YoloConfig(model="yolo11s", pretrained=False)
    assert model_source(small, tmp_path) == "yolo11s.yaml"


# --- Data lists ----------------------------------------------------------------------


def test_image_index_and_labels(tmp_path):
    images = tmp_path / "set" / "images"
    labels = tmp_path / "set" / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    for name in ("b.PNG", "a.jpg", "notes.md"):
        (images / name).write_bytes(b"x")
    (labels / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n", "utf-8")
    (labels / "b.txt").write_text("\n", "utf-8")
    index = image_index(images)
    assert list(index) == ["a", "b"]
    assert label_path(index["a"]) == labels / "a.txt"
    assert not is_negative(index["a"])
    assert is_negative(index["b"])
    assert is_negative(images / "unlabelled.jpg")


def test_data_yaml_lists_train_and_val_but_never_test(tmp_path):
    train = [tmp_path / "t1.jpg", tmp_path / "t2.jpg"]
    val = [tmp_path / "v1.jpg"]
    data_yaml = write_data_yaml(tmp_path / "out", train, val, ("band",), "a test")
    text = data_yaml.read_text("utf-8")
    assert text.startswith("# Written by a test for this run. There is no test")
    assert yaml.safe_load(text) == {
        "path": (tmp_path / "out").resolve().as_posix(),
        "train": "train.txt",
        "val": "val.txt",
        "names": {0: "band"},
    }
    lines = (tmp_path / "out" / "train.txt").read_text("utf-8").splitlines()
    assert lines == [path.resolve().as_posix() for path in train]


def test_display_path_is_relative_inside_the_repository(tmp_path):
    inside = display_path(Path(__file__))
    assert inside == "tests/train/test_train_yolo.py"
    assert display_path(tmp_path / "x.pt") == (tmp_path / "x.pt").as_posix()


# --- Training, with a stand-in Ultralytics --------------------------------------------


def write_data(out):
    path = write_data_yaml(out, [out / "a.jpg"], [out / "b.jpg"], ("thing",), "test")
    return path, "One train image, one val image."


def test_train_yolo_runs_one_logged_training(
    tmp_path, ultralytics, mlflow_runs, capsys
):
    config = YoloConfig(epochs=1)
    best = train_yolo(
        "thing",
        config,
        write_data,
        runs=tmp_path / "runs",
        mlruns=tmp_path / "mlruns",
        weights_dir=tmp_path / "pretrained",
    )
    run_dir = best.parent.parent
    assert best == run_dir / "weights" / "best.pt"
    assert run_dir.parent == tmp_path / "runs" / "thing"
    assert (run_dir / "config.yaml").is_file()
    assert ultralytics.events.enabled is False
    assert ultralytics.built == [(tmp_path / "pretrained" / "yolo11n.pt").as_posix()]
    data_yaml = run_dir / "data" / "data.yaml"
    assert ultralytics.trained == [train_arguments(config, data_yaml, run_dir, CPU)]
    assert mlflow_runs == [("thing", run_dir, config, tmp_path / "mlruns")]
    out = capsys.readouterr().out
    assert "Device: cpu" in out
    assert "One train image, one val image." in out


def test_train_yolo_without_best_weights_fails(tmp_path, ultralytics, mlflow_runs):
    ultralytics.writes_weights = False
    with pytest.raises(TrainingError, match="without best weights"):
        train_yolo("thing", YoloConfig(), write_data, runs=tmp_path / "runs")


def stopped_run(tmp_path):
    """A run folder whose training stopped after an epoch."""
    run_dir = tmp_path / "runs" / "thing" / "20260101T000000Z"
    (run_dir / "weights").mkdir(parents=True)
    (run_dir / "weights" / "last.pt").write_bytes(b"state")
    return run_dir


def test_train_yolo_resumes_a_stopped_run_with_its_own_settings(
    tmp_path, ultralytics, mlflow_runs, capsys
):
    run_dir = stopped_run(tmp_path)
    config = YoloConfig(workers=0)
    started = []
    best = train_yolo(
        "thing",
        config,
        write_data,
        mlruns=tmp_path / "mlruns",
        resume=run_dir,
        on_start=started.append,
    )
    assert best == run_dir / "weights" / "best.pt"
    assert started == [run_dir]
    assert ultralytics.built == [(run_dir / "weights" / "last.pt").as_posix()]
    assert ultralytics.trained == [{"resume": True, "device": "cpu", "workers": 0}]
    assert not (run_dir / "data").exists()  # the run keeps its own data lists
    assert mlflow_runs == [("thing", run_dir, config, tmp_path / "mlruns")]
    assert "(resuming from weights/last.pt)" in capsys.readouterr().out


@pytest.mark.parametrize(
    "checkpoint",
    [{"epoch": -1, "optimizer": None}, {"epoch": 5, "optimizer": None}, {}],
)
def test_train_yolo_does_not_train_a_finished_run_again(
    tmp_path, ultralytics, mlflow_runs, capsys, checkpoint
):
    run_dir = stopped_run(tmp_path)
    (run_dir / "weights" / "best.pt").write_bytes(b"weights")
    ultralytics.checkpoint = checkpoint
    best = train_yolo("thing", YoloConfig(), write_data, resume=run_dir)
    assert best == run_dir / "weights" / "best.pt"
    assert ultralytics.trained == []
    assert mlflow_runs == []
    assert "finished already" in capsys.readouterr().out


def test_train_yolo_cannot_resume_a_run_without_last_weights(
    tmp_path, ultralytics, mlflow_runs
):
    started = []
    with pytest.raises(TrainingError, match="nothing to resume"):
        train_yolo(
            "thing", YoloConfig(), write_data, resume=tmp_path, on_start=started.append
        )
    assert started == []


def test_train_yolo_tells_on_start_where_a_new_run_is(
    tmp_path, ultralytics, mlflow_runs
):
    started = []
    best = train_yolo(
        "thing",
        YoloConfig(),
        write_data,
        runs=tmp_path / "runs",
        on_start=started.append,
    )
    assert started == [best.parent.parent]
    assert (best.parent.parent / "data" / "data.yaml").is_file()


def test_train_yolo_without_ultralytics_says_how_to_install_it(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "ultralytics.models", None)
    with pytest.raises(TrainingError, match="make setup-train"):
        train_yolo("thing", YoloConfig(), write_data, runs=tmp_path / "runs")
    assert not (tmp_path / "runs").exists()
