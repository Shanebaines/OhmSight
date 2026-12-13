"""Tests for ohmsight.train.detector: the config, the data lists, the training call.

Ultralytics is optional (the train group) and slow, so ``train`` is tested
with a stand-in ``ultralytics`` package in ``sys.modules``; the real
training is the smoke run (``make train-detector EPOCHS=1 DEVICE=cpu``).
"""

import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import yaml

from ohmsight.splits import frozen_line
from ohmsight.train import detector
from ohmsight.train.augment import HUE_CAP
from ohmsight.train.common import ConfigError, Device, from_mapping, load_config
from ohmsight.train.detector import (
    COLOR_RULES,
    HSV_H_LIMIT,
    DetectorAugment,
    DetectorConfig,
    DetectorError,
    image_index,
    is_negative,
    label_path,
    model_source,
    train,
    train_arguments,
    ultralytics_device,
    write_dataset,
)

CPU = Device("cpu", "test CPU")


# --- Config --------------------------------------------------------------------------


def test_the_shipped_config_loads_and_matches_the_defaults():
    config = load_config("detector", DetectorConfig)
    assert config == DetectorConfig(exclude=config.exclude)
    assert len(config.exclude) == 4
    assert config.augment.hsv_h <= HSV_H_LIMIT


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
        from_mapping(DetectorConfig, {"augment": {"hsv_h": hsv_h}})


def test_hsv_h_at_the_limit_is_accepted():
    assert DetectorAugment(hsv_h=HSV_H_LIMIT).hsv_h == HSV_H_LIMIT


@pytest.mark.parametrize("name", ["bgr", "mixup", "cutmix", "copy_paste", "hue"])
def test_color_unsafe_settings_cannot_be_configured(name):
    with pytest.raises(ConfigError, match=f"unknown setting augment.{name}"):
        from_mapping(DetectorConfig, {"augment": {name: 0.0}})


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
        from_mapping(DetectorConfig, {"augment": {name: value}})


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
        ({"exclude": "one-id"}, "exclude"),
        ({"epoch": 5}, "unknown setting epoch"),
    ],
)
def test_bad_settings_are_refused(data, message):
    with pytest.raises(ConfigError, match=message):
        from_mapping(DetectorConfig, data)


def test_yolo11s_and_settings_from_yaml_are_read(tmp_path):
    path = tmp_path / "detector.yaml"
    path.write_text(
        "model: yolo11s\nepochs: 3\nsynthetic: true\nexclude: [a, b]\n"
        "augment:\n  hsv_h: 0.0\n  mosaic: 0.5\n",
        encoding="utf-8",
    )
    config = load_config(path, DetectorConfig)
    assert config.model == "yolo11s"
    assert config.epochs == 3
    assert config.synthetic is True
    assert config.exclude == ("a", "b")
    assert config.augment == DetectorAugment(hsv_h=0.0, mosaic=0.5)


# --- Ultralytics arguments -----------------------------------------------------------


def test_train_arguments_map_the_config_and_fix_the_color_rules(tmp_path):
    config = DetectorConfig(epochs=7, patience=3, imgsz=320, batch=4, workers=0)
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


def test_color_rules_cannot_be_changed():
    with pytest.raises(TypeError):
        COLOR_RULES["mixup"] = 0.5  # type: ignore[index]


@pytest.mark.parametrize(
    ("name", "expected"),
    [("cuda:0", "0"), ("cuda:1", "1"), ("cpu", "cpu"), ("mps", "mps")],
)
def test_ultralytics_device_names(name, expected):
    assert ultralytics_device(Device(name, "x")) == expected


def test_model_source_is_a_weights_path_or_an_architecture(tmp_path):
    weights = (tmp_path / "yolo11n.pt").as_posix()
    assert model_source(DetectorConfig(), tmp_path) == weights
    small = DetectorConfig(model="yolo11s", pretrained=False)
    assert model_source(small, tmp_path) == "yolo11s.yaml"


# --- Data lists ----------------------------------------------------------------------

TRAIN = ["r1", "r2", "neg1", "bad"]
VAL = ["r3", "neg2"]
TEST = ["r4"]
BOX = "0 0.5 0.5 0.2 0.1\n"


def make_data(root, *, synthetic=0):
    """Build canonical/, splits/ and synthetic/ under root, like data/."""
    images = root / "canonical" / "detection" / "images"
    labels = root / "canonical" / "detection" / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for image_id in TRAIN + VAL + TEST:
        (images / f"{image_id}.jpg").write_bytes(b"jpg")
        text = "" if image_id.startswith(("neg", "bad")) else BOX
        (labels / f"{image_id}.txt").write_text(text, encoding="utf-8")
    (images / "notes.md").write_text("not an image", encoding="utf-8")
    splits = root / "splits"
    splits.mkdir()
    for name, ids in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        (splits / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    test_bytes = (splits / "test.txt").read_bytes()
    (splits / "test.sha256").write_text(frozen_line(test_bytes), encoding="utf-8")
    folder = root / "synthetic" / "detection"
    (folder / "images").mkdir(parents=True)
    (folder / "labels").mkdir(parents=True)
    for index in range(synthetic):
        (folder / "images" / f"synthetic-{index}.png").write_bytes(b"png")
        (folder / "labels" / f"synthetic-{index}.txt").write_text(BOX, "utf-8")
    return root


def dataset_of(config, root, out):
    return write_dataset(
        config,
        out,
        canonical=root / "canonical",
        splits=root / "splits",
        synthetic=root / "synthetic",
    )


def listed(path):
    return [Path(line).stem for line in path.read_text("utf-8").splitlines()]


def test_image_index_and_labels(tmp_path):
    root = make_data(tmp_path)
    index = image_index(root / "canonical" / "detection" / "images")
    assert sorted(index) == sorted(TRAIN + VAL + TEST)
    assert label_path(index["r1"]) == root / "canonical/detection/labels/r1.txt"
    assert not is_negative(index["r1"])
    assert is_negative(index["neg1"])
    assert is_negative(tmp_path / "images" / "unlabelled.jpg")


def test_data_yaml_names_train_and_val_but_never_test(tmp_path):
    root = make_data(tmp_path / "data")
    out = tmp_path / "run" / "data"
    dataset = dataset_of(DetectorConfig(exclude=("bad",)), root, out)
    data = yaml.safe_load(dataset.data_yaml.read_text("utf-8"))
    assert data == {
        "path": out.resolve().as_posix(),
        "train": "train.txt",
        "val": "val.txt",
        "names": {0: "resistor"},
    }
    assert "There is no test" in dataset.data_yaml.read_text("utf-8")  # says why
    assert listed(out / "train.txt") == ["r1", "r2", "neg1"]
    assert listed(out / "val.txt") == VAL
    for line in (out / "train.txt").read_text("utf-8").splitlines():
        assert Path(line).is_absolute()
        assert Path(line).is_file()
    assert (dataset.train_images, dataset.train_negatives) == (3, 1)
    assert (dataset.synthetic_images, dataset.excluded) == (0, 1)
    assert (dataset.val_images, dataset.val_negatives) == (2, 1)
    assert dataset.summary() == (
        "Train: 3 images (1 without a resistor, 0 synthetic, 1 excluded by the"
        " config). Val: 2 images (1 without a resistor). Test: not used."
    )


def test_synthetic_images_join_train_only(tmp_path):
    root = make_data(tmp_path / "data", synthetic=3)
    out = tmp_path / "out"
    dataset = dataset_of(DetectorConfig(synthetic=True), root, out)
    synthetic = ["synthetic-0", "synthetic-1", "synthetic-2"]
    assert listed(out / "train.txt") == [*TRAIN, *synthetic]
    assert listed(out / "val.txt") == VAL
    assert (dataset.train_images, dataset.synthetic_images) == (7, 3)
    assert dataset.train_negatives == 2  # neg1 and bad


def test_synthetic_images_are_left_out_unless_asked_for(tmp_path):
    root = make_data(tmp_path / "data", synthetic=3)
    dataset = dataset_of(DetectorConfig(), root, tmp_path / "out")
    assert dataset.synthetic_images == 0
    assert listed(tmp_path / "out" / "train.txt") == TRAIN


def test_synthetic_without_images_says_how_to_make_them(tmp_path):
    root = make_data(tmp_path / "data")
    with pytest.raises(DetectorError, match="make synthetic"):
        dataset_of(DetectorConfig(synthetic=True), root, tmp_path / "out")


def test_only_train_images_can_be_excluded(tmp_path):
    root = make_data(tmp_path / "data")
    with pytest.raises(DetectorError, match="exclude names r3, which is not a train"):
        dataset_of(DetectorConfig(exclude=("r3",)), root, tmp_path / "out")


def test_a_listed_image_that_is_missing_is_reported(tmp_path):
    root = make_data(tmp_path / "data")
    (root / "canonical" / "detection" / "images" / "r3.jpg").unlink()
    with pytest.raises(DetectorError, match=r"1 val image.*such as r3.*make split"):
        dataset_of(DetectorConfig(), root, tmp_path / "out")


def test_a_changed_test_list_stops_the_data_lists(tmp_path):
    root = make_data(tmp_path / "data")
    (root / "splits" / "test.txt").write_text("r4\nr3\n", encoding="utf-8")
    with pytest.raises(detector.FrozenSplitError):
        dataset_of(DetectorConfig(), root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


# --- Training, with a stand-in Ultralytics --------------------------------------------


class FakeYOLO:
    """Records what it is built from and trained with; writes best.pt."""

    built: ClassVar[list[str]] = []
    trained: ClassVar[list[dict[str, object]]] = []
    writes_weights = True

    def __init__(self, source):
        FakeYOLO.built.append(source)

    def train(self, **kwargs):
        FakeYOLO.trained.append(kwargs)
        if FakeYOLO.writes_weights:
            weights = Path(kwargs["project"]) / kwargs["name"] / "weights"
            weights.mkdir(parents=True)
            (weights / "best.pt").write_bytes(b"weights")


@pytest.fixture
def ultralytics(monkeypatch):
    """Put a stand-in Ultralytics in sys.modules; return its events object."""
    FakeYOLO.built, FakeYOLO.trained, FakeYOLO.writes_weights = [], [], True
    package = types.ModuleType("ultralytics")
    models = types.ModuleType("ultralytics.models")
    models.YOLO = FakeYOLO
    utils = types.ModuleType("ultralytics.utils")
    events = types.ModuleType("ultralytics.utils.events")
    events.events = types.SimpleNamespace(enabled=True)
    utils.events = events
    for name, module in (
        ("ultralytics", package),
        ("ultralytics.models", models),
        ("ultralytics.utils", utils),
        ("ultralytics.utils.events", events),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(detector, "select_device", lambda preference: CPU)
    return events.events


@pytest.fixture
def mlflow_runs(monkeypatch):
    """Replace the MLflow run with a recorder; return the recorded calls."""
    calls = []

    @contextmanager
    def fake_run(experiment, run_dir, config, *, root):
        calls.append((experiment, run_dir, config, root))
        yield None

    monkeypatch.setattr(detector, "mlflow_run", fake_run)
    return calls


def test_train_writes_the_run_and_returns_the_best_weights(
    tmp_path, ultralytics, mlflow_runs, capsys
):
    root = make_data(tmp_path / "data")
    config = DetectorConfig(epochs=1, exclude=("bad",))
    best = train(
        config,
        data=root,
        runs=tmp_path / "runs",
        mlruns=tmp_path / "mlruns",
        weights_dir=tmp_path / "pretrained",
    )
    run_dir = best.parent.parent
    assert best == run_dir / "weights" / "best.pt"
    assert run_dir.parent == tmp_path / "runs" / "detector"
    assert (run_dir / "config.yaml").is_file()
    assert listed(run_dir / "data" / "train.txt") == ["r1", "r2", "neg1"]
    assert ultralytics.enabled is False
    assert FakeYOLO.built == [(tmp_path / "pretrained" / "yolo11n.pt").as_posix()]
    [args] = FakeYOLO.trained
    assert args == train_arguments(config, run_dir / "data" / "data.yaml", run_dir, CPU)
    assert mlflow_runs == [("detector", run_dir, config, tmp_path / "mlruns")]
    out = capsys.readouterr().out
    assert "Device: cpu" in out
    assert "Test: not used." in out


def test_train_without_best_weights_fails(tmp_path, ultralytics, mlflow_runs):
    FakeYOLO.writes_weights = False
    root = make_data(tmp_path / "data")
    with pytest.raises(DetectorError, match="without best weights"):
        train(DetectorConfig(), data=root, runs=tmp_path / "runs")


def test_train_without_ultralytics_says_how_to_install_it(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "ultralytics.models", None)
    with pytest.raises(DetectorError, match="make setup-train"):
        train(DetectorConfig(), data=tmp_path, runs=tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


# --- Command line --------------------------------------------------------------------


def test_main_applies_overrides_and_prints_the_next_step(monkeypatch, tmp_path, capsys):
    seen = []
    best = tmp_path / "weights" / "best.pt"

    def fake_train(config):
        seen.append(config)
        return best

    monkeypatch.setattr(detector, "train", fake_train)
    assert detector.main(["--epochs", "1", "--device", "cpu"]) == 0
    [config] = seen
    shipped = load_config("detector", DetectorConfig)
    assert config == DetectorConfig(
        epochs=1, device="cpu", exclude=shipped.exclude, augment=shipped.augment
    )
    out = capsys.readouterr().out
    assert f"Best weights: {best.as_posix()}" in out
    assert f"make eval-detector WEIGHTS={best.as_posix()}" in out


def test_main_shows_repository_paths_relative(monkeypatch, capsys):
    best = detector.REPO_ROOT / "runs" / "detector" / "t" / "weights" / "best.pt"
    monkeypatch.setattr(detector, "train", lambda config: best)
    assert detector.main([]) == 0
    assert "WEIGHTS=runs/detector/t/weights/best.pt" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        (["--epochs", "0"], "epochs must be 1 to"),
        (["--config", "missing-config"], "not found"),
    ],
)
def test_main_reports_bad_settings(argv, error, capsys):
    assert detector.main(argv) == 1
    assert error in capsys.readouterr().err


def test_main_reports_data_problems(monkeypatch, capsys):
    def broken(config):
        raise detector.FrozenSplitError("test.txt changed")

    monkeypatch.setattr(detector, "train", broken)
    assert detector.main([]) == 1
    assert "ERROR: test.txt changed" in capsys.readouterr().err


def test_main_rejects_an_unknown_device():
    with pytest.raises(SystemExit) as exit_info:
        detector.main(["--device", "tpu"])
    assert exit_info.value.code == 2
