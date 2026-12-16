"""Tests for ohmsight.train.bands: the config, crop ids, the data lists, training.

The shared YOLO steps are tested in test_train_yolo.py; the stand-in
Ultralytics and MLflow fixtures are in conftest.py.
"""

from pathlib import Path

import pytest
import yaml

from ohmsight.paths import REPO_ROOT
from ohmsight.splits import FrozenSplitError, frozen_line
from ohmsight.train import bands
from ohmsight.train.bands import (
    BandsConfig,
    BandsError,
    crop_id,
    is_holdout,
    labelled_crops,
    photo_of,
    train,
    write_dataset,
)
from ohmsight.train.common import ConfigError, Device, from_mapping, load_config
from ohmsight.train.yolo import HSV_H_LIMIT, YoloAugment, train_arguments

CPU = Device("cpu", "test CPU")


# --- Config --------------------------------------------------------------------------


def test_the_shipped_config_loads_and_matches_the_defaults():
    config = load_config("bands", BandsConfig)
    assert config == BandsConfig()
    assert config.val == "synthetic"
    assert (config.imgsz, config.batch) == (320, 32)
    assert config.augment.hsv_h <= HSV_H_LIMIT
    assert (config.augment.mosaic, config.augment.degrees) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"val": "test"}, "val"),
        ({"epochs": 0}, "epochs must be 1 to"),  # YoloConfig's checks apply
        ({"augment": {"mixup": 0.1}}, "unknown setting augment.mixup"),
    ],
)
def test_bad_settings_are_refused(data, message):
    with pytest.raises(ConfigError, match=message):
        from_mapping(BandsConfig, data)


def test_settings_from_yaml_are_read(tmp_path):
    path = tmp_path / "bands.yaml"
    path.write_text(
        "model: yolo11s\nval: real\naugment:\n  scale: 0.1\n", encoding="utf-8"
    )
    config = load_config(path, BandsConfig)
    assert (config.model, config.val) == ("yolo11s", "real")
    # A section given in the file starts from YoloAugment's own defaults.
    assert config.augment == YoloAugment(scale=0.1)


# --- Crop ids ------------------------------------------------------------------------


def test_crop_ids_name_the_photo_and_the_resistor():
    assert crop_id("kaggle-0042", 3) == "kaggle-0042-r3"
    assert photo_of("kaggle-0042-r3") == "kaggle-0042"
    assert photo_of("a-r1-r12") == "a-r1"  # only the last -r<n> is the number


@pytest.mark.parametrize("bad", ["kaggle-0042", "-r3", "photo-rx", "photo-r"])
def test_a_crop_id_without_its_number_is_refused(bad):
    with pytest.raises(ValueError, match="not a crop id"):
        photo_of(bad)


def test_every_tenth_synthetic_image_is_held_out():
    held = [index for index in range(30) if is_holdout(index)]
    assert held == [9, 19, 29]


# --- Data lists ----------------------------------------------------------------------

BAND = "0 0.5 0.5 0.1 0.8\n"


def make_data(root, *, synthetic=3, holdout=1, labelled=None):
    """Build derived/, band_labels/ and splits/ under root, like data/.

    ``labelled`` maps crop ids to whether they have a label file.
    """
    derived = root / "derived" / "bands" / "synthetic"
    for name, count in (("train", synthetic), ("holdout", holdout)):
        for folder in ("images", "labels"):
            (derived / name / folder).mkdir(parents=True)
        for index in range(count):
            stem = f"synthetic-{name}-{index}-r0"
            (derived / name / "images" / f"{stem}.png").write_bytes(b"png")
            (derived / name / "labels" / f"{stem}.txt").write_text(BAND, "utf-8")
    images = root / "band_labels" / "images"
    labels = root / "band_labels" / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for crop, has_label in (labelled or {}).items():
        (images / f"{crop}.png").write_bytes(b"png")
        if has_label:
            (labels / f"{crop}.txt").write_text(BAND, encoding="utf-8")
    splits = root / "splits"
    splits.mkdir()
    for name, ids in (("train", ["p1", "p2"]), ("val", ["p3"]), ("test", ["p4"])):
        (splits / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    test = (splits / "test.txt").read_bytes()
    (splits / "test.sha256").write_text(frozen_line(test), encoding="utf-8")
    return root


LABELLED = {"p1-r0": True, "p1-r1": True, "p3-r0": True, "p4-r0": True}


def dataset_of(config, root, out):
    return write_dataset(
        config,
        out,
        derived=root / "derived" / "bands",
        labelled=root / "band_labels",
        splits=root / "splits",
    )


def listed(path):
    return [Path(line).stem for line in path.read_text("utf-8").splitlines()]


def test_labelled_crops_go_to_the_split_of_their_photo(tmp_path):
    root = make_data(tmp_path, labelled=LABELLED)
    found = labelled_crops(root / "band_labels", root / "splits").by_split
    assert {name: [p.stem for p in paths] for name, paths in found.items()} == {
        "train": ["p1-r0", "p1-r1"],
        "val": ["p3-r0"],
        "test": ["p4-r0"],
    }


def test_no_labelled_folder_means_no_labelled_crops(tmp_path):
    root = make_data(tmp_path)
    found = labelled_crops(tmp_path / "missing", root / "splits")
    assert found.by_split == {"train": [], "val": [], "test": []}


@pytest.mark.parametrize(
    ("labelled", "message"),
    [
        ({"p1": True}, "not a crop id"),
        ({"p1-r0": False}, "has no label file"),
        ({"elsewhere-r0": True}, "comes from elsewhere, which is in no split"),
    ],
)
def test_bad_labelled_crops_are_reported(tmp_path, labelled, message):
    root = make_data(tmp_path, labelled=labelled)
    with pytest.raises(BandsError, match=message):
        labelled_crops(root / "band_labels", root / "splits")


def test_synthetic_val_trains_on_synthetic_and_real_train_crops(tmp_path):
    root = make_data(tmp_path / "data", labelled=LABELLED)
    out = tmp_path / "run" / "data"
    dataset = dataset_of(BandsConfig(), root, out)
    data = yaml.safe_load(dataset.data_yaml.read_text("utf-8"))
    assert data == {
        "path": out.resolve().as_posix(),
        "train": "train.txt",
        "val": "val.txt",
        "names": {0: "band"},
    }
    assert listed(out / "train.txt") == [
        "synthetic-train-0-r0",
        "synthetic-train-1-r0",
        "synthetic-train-2-r0",
        "p1-r0",
        "p1-r1",
    ]
    assert listed(out / "val.txt") == ["synthetic-holdout-0-r0"]
    assert "p4-r0" not in (out / "train.txt").read_text("utf-8")
    assert dataset.summary() == (
        "Train: 5 crops (3 synthetic, 2 real). Val: 1 synthetic crops. Test: not"
        " used (1 labelled real test crops wait for eval_bands)."
    )


def test_real_val_validates_on_labelled_val_crops(tmp_path):
    root = make_data(tmp_path / "data", labelled=LABELLED)
    out = tmp_path / "out"
    dataset = dataset_of(BandsConfig(val="real"), root, out)
    assert listed(out / "val.txt") == ["p3-r0"]
    assert (dataset.val, dataset.val_images, dataset.real_test) == ("real", 1, 1)


def test_real_val_without_labelled_val_crops_says_what_to_do(tmp_path):
    root = make_data(tmp_path / "data", labelled={"p1-r0": True})
    with pytest.raises(BandsError, match="no labelled val crops yet"):
        dataset_of(BandsConfig(val="real"), root, tmp_path / "out")


@pytest.mark.parametrize(
    ("synthetic", "holdout", "message"),
    [(0, 1, "has no synthetic crops"), (3, 0, "has no synthetic holdout crops")],
)
def test_missing_synthetic_crops_say_how_to_make_them(
    tmp_path, synthetic, holdout, message
):
    root = make_data(tmp_path / "data", synthetic=synthetic, holdout=holdout)
    with pytest.raises(BandsError, match=f"{message}.*make band-crops"):
        dataset_of(BandsConfig(), root, tmp_path / "out")


def test_no_derived_folder_at_all_is_reported(tmp_path):
    root = make_data(tmp_path / "data")
    with pytest.raises(BandsError, match="make synthetic"):
        write_dataset(
            BandsConfig(),
            tmp_path / "out",
            derived=tmp_path / "nowhere",
            labelled=root / "band_labels",
            splits=root / "splits",
        )


def test_a_changed_test_list_stops_the_data_lists(tmp_path):
    root = make_data(tmp_path / "data", labelled=LABELLED)
    (root / "splits" / "test.txt").write_text("p4\np3\n", encoding="utf-8")
    with pytest.raises(FrozenSplitError):
        dataset_of(BandsConfig(), root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


# --- Training, with a stand-in Ultralytics --------------------------------------------


def test_train_writes_the_run_and_returns_the_best_weights(
    tmp_path, ultralytics, mlflow_runs, capsys
):
    root = make_data(tmp_path / "data", labelled=LABELLED)
    config = BandsConfig(epochs=1)
    best = train(
        config,
        derived=root / "derived" / "bands",
        labelled=root / "band_labels",
        splits=root / "splits",
        runs=tmp_path / "runs",
        mlruns=tmp_path / "mlruns",
        weights_dir=tmp_path / "pretrained",
    )
    run_dir = best.parent.parent
    assert best == run_dir / "weights" / "best.pt"
    assert run_dir.parent == tmp_path / "runs" / "bands"
    assert (run_dir / "config.yaml").is_file()
    assert listed(run_dir / "data" / "val.txt") == ["synthetic-holdout-0-r0"]
    assert ultralytics.events.enabled is False
    assert ultralytics.built == [(tmp_path / "pretrained" / "yolo11n.pt").as_posix()]
    [args] = ultralytics.trained
    assert args == train_arguments(config, run_dir / "data" / "data.yaml", run_dir, CPU)
    assert (args["imgsz"], args["mosaic"], args["mixup"]) == (320, 0.0, 0.0)
    assert mlflow_runs == [("bands", run_dir, config, tmp_path / "mlruns")]
    out = capsys.readouterr().out
    assert "Device: cpu" in out
    assert "Train: 5 crops (3 synthetic, 2 real)" in out


# --- Command line --------------------------------------------------------------------


def test_main_applies_overrides_and_prints_the_next_step(monkeypatch, tmp_path, capsys):
    seen = []
    best = tmp_path / "weights" / "best.pt"

    def fake_train(config):
        seen.append(config)
        return best

    monkeypatch.setattr(bands, "train", fake_train)
    assert bands.main(["--epochs", "1", "--device", "cpu"]) == 0
    assert seen == [BandsConfig(epochs=1, device="cpu")]
    out = capsys.readouterr().out
    assert f"Best weights: {best.as_posix()}" in out
    assert f"make eval-bands WEIGHTS={best.as_posix()}" in out


def test_main_shows_repository_paths_relative(monkeypatch, capsys):
    best = REPO_ROOT / "runs" / "bands" / "t" / "weights" / "best.pt"
    monkeypatch.setattr(bands, "train", lambda config: best)
    assert bands.main([]) == 0
    assert "WEIGHTS=runs/bands/t/weights/best.pt" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        (["--epochs", "0"], "epochs must be 1 to"),
        (["--config", "missing-config"], "not found"),
    ],
)
def test_main_reports_bad_settings(argv, error, capsys):
    assert bands.main(argv) == 1
    assert error in capsys.readouterr().err


def test_main_reports_data_problems(monkeypatch, capsys):
    def broken(config):
        raise BandsError("no synthetic crops")

    monkeypatch.setattr(bands, "train", broken)
    assert bands.main([]) == 1
    assert "ERROR: no synthetic crops" in capsys.readouterr().err


def test_main_rejects_an_unknown_device():
    with pytest.raises(SystemExit) as exit_info:
        bands.main(["--device", "tpu"])
    assert exit_info.value.code == 2
