"""Tests for ohmsight.train.color: config, band crops, dataset, network, training.

The data tests need only numpy and Pillow. The network and training tests
need the train group (PyTorch, torchvision) and are skipped without it: CI
installs only the default groups. They train a small network for two epochs
on a few drawn crops, with MLflow replaced by a recorder.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ohmsight.color import CLASSES
from ohmsight.color.calibration import Calibration
from ohmsight.decode.colors import Color
from ohmsight.train import color
from ohmsight.train.augment import AugmentConfig
from ohmsight.train.color import (
    IMAGENET_MEAN,
    BandDataset,
    BandRecord,
    ColorConfig,
    ColorError,
    class_weights,
    cosine_factor,
    load_band,
    read_bands,
    split_bands,
    to_input,
)
from ohmsight.train.common import ConfigError, from_mapping, load_config

PAINT = {
    Color.RED: (200, 30, 30),
    Color.GREEN: (30, 140, 60),
    Color.BLUE: (30, 60, 190),
}
WARM = (0.8, 1.0, 1.25)


def make_derived(root, counts=None, size=64):
    """Write a data/derived/colors/ look-alike: solid crops and a manifest.

    ``counts`` maps (source, split) to crops per color of ``PAINT``.
    """
    counts = counts or {
        ("synthetic", "train"): 4,
        ("synthetic", "holdout"): 2,
        ("real", "train"): 1,
        ("real", "val"): 1,
        ("real", "test"): 1,
    }
    rows = []
    for (source, split), per_color in counts.items():
        for paint_color, rgb in PAINT.items():
            for number in range(per_color):
                band_id = f"{source}-{split}-{paint_color}-{number}-r0-b0"
                relative = Path(source) / split / paint_color / f"{band_id}.png"
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (size, size), rgb).save(root / relative)
                rows.append(
                    {
                        "band_id": band_id,
                        "path": relative.as_posix(),
                        "source": source,
                        "split": split,
                        "color": str(paint_color),
                        "crop_id": band_id[:-3],
                        "image_id": f"photo-{split}",
                        "position": "0",
                        "bands": "1",
                        "box": "0 0 10 30",
                        "gains": " ".join(str(g) for g in WARM),
                    }
                )
    with (root / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return root


# --- Config --------------------------------------------------------------------------


def test_the_shipped_config_loads_and_matches_the_defaults():
    config = load_config("color", ColorConfig)
    assert config == ColorConfig()
    assert (config.model, config.imgsz, config.white_balance) == (
        "mobilenet_v3_small",
        64,
        "none",
    )
    assert config.label_smoothing > 0 and config.class_weights
    # The augmentation it names is the color-safe one, within the hue cap.
    assert load_config(config.augment, AugmentConfig).hue_shift <= 0.01


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"model": "resnet50"}, "model must be one of"),
        ({"white_balance": "auto"}, "white_balance must be one of"),
        ({"val": "test"}, "val must be one of"),
        ({"epochs": 0}, "epochs must be 1 to"),
        ({"imgsz": 16}, "imgsz must be 32 to"),
        ({"label_smoothing": 0.6}, "label_smoothing must be 0 to 0.5"),
        ({"lr": 0}, "lr must be above 0"),
        ({"mixup": 0.2}, "unknown setting mixup"),
    ],
)
def test_bad_settings_are_refused(data, message):
    with pytest.raises(ConfigError, match=message):
        from_mapping(ColorConfig, data)


# --- Band crops ----------------------------------------------------------------------


def test_the_manifest_is_read(tmp_path):
    records = read_bands(make_derived(tmp_path))
    assert len(records) == 9 * len(PAINT)
    first = records[0]
    assert first.path.is_file()
    assert (first.source, first.split, first.color) == ("synthetic", "train", "red")
    assert first.label == CLASSES.index(Color.RED)
    assert first.gains == WARM


def test_a_missing_manifest_says_how_to_make_it(tmp_path):
    with pytest.raises(ColorError, match="make color-crops"):
        read_bands(tmp_path)


@pytest.mark.parametrize(
    ("column", "value"),
    [("color", "pink"), ("gains", "1 1"), ("gains", "a b c")],
)
def test_a_bad_manifest_row_is_reported(tmp_path, column, value):
    make_derived(tmp_path)
    path = tmp_path / "manifest.csv"
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    rows[1][column] = value
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ColorError, match="line 3"):
        read_bands(tmp_path)


def test_synthetic_val_trains_on_synthetic_and_real_train_crops(tmp_path):
    data = split_bands(ColorConfig(), read_bands(make_derived(tmp_path)))
    assert len(data.train) == (4 + 1) * 3
    assert {(r.source, r.split) for r in data.train} == {
        ("synthetic", "train"),
        ("real", "train"),
    }
    assert {(r.source, r.split) for r in data.val} == {("synthetic", "holdout")}
    assert data.real_test == 3
    assert data.summary() == (
        "Train: 15 band crops (12 synthetic, 3 real). Val: 6 synthetic holdout"
        " crops. Test: not used (3 real test crops wait for eval_color)."
    )


def test_real_val_uses_the_real_val_crops(tmp_path):
    data = split_bands(ColorConfig(val="real"), read_bands(make_derived(tmp_path)))
    assert {(r.source, r.split) for r in data.val} == {("real", "val")}
    assert data.val_name == "real val"


@pytest.mark.parametrize(
    ("counts", "config", "message"),
    [
        ({("synthetic", "holdout"): 1}, ColorConfig(), "no train band crops"),
        ({("synthetic", "train"): 1}, ColorConfig(), "make band-crops"),
        ({("synthetic", "train"): 1}, ColorConfig(val="real"), "label the colors"),
    ],
)
def test_missing_crops_say_what_to_do(tmp_path, counts, config, message):
    records = read_bands(make_derived(tmp_path, counts))
    with pytest.raises(ColorError, match=message):
        split_bands(config, records)


def test_class_weights_balance_the_classes():
    weights = class_weights([0, 0, 0, 1, 2, 2])
    # 6 labels, 3 classes present: 6 / (3 * count).
    assert weights[:3] == pytest.approx([2 / 3, 2.0, 1.0])
    assert np.all(weights[3:] == 0)
    labels = np.array([0, 0, 0, 1, 2, 2])
    assert weights[labels].mean() == pytest.approx(1.0)


def test_a_band_is_loaded_at_its_size_and_balanced_when_asked(tmp_path):
    [record] = [r for r in read_bands(make_derived(tmp_path, size=40))][:1]
    plain = load_band(record, "none")
    assert plain.shape == (64, 64, 3)
    assert plain[0, 0].tolist() == [200, 30, 30]
    balanced = load_band(record, "gray_world")
    assert balanced[0, 0].tolist() == [160, 30, 38]  # 200*0.8, 30*1.0, 30*1.25


def test_inputs_are_normalized_channels_first():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    tensor = to_input(image)
    assert tensor.shape == (3, 64, 64)
    assert tensor.dtype == np.float32
    assert tensor[0, 0, 0] == pytest.approx(-IMAGENET_MEAN[0] / 0.229)


def test_the_dataset_augments_the_same_way_for_the_same_seed_and_epoch(tmp_path):
    records = read_bands(make_derived(tmp_path))[:3]
    strong = AugmentConfig(rotation_p=1.0, noise_p=1.0, lab_cast_p=1.0)

    def item(epoch, index=1, seed=0):
        dataset = BandDataset(records, white_balance="none", augment=strong, seed=seed)
        dataset.epoch = epoch
        return dataset[index]

    assert len(BandDataset(records, white_balance="none")) == 3
    (first, label), (again, _) = item(1), item(1)
    assert label == records[1].label
    assert np.array_equal(first, again)
    assert not np.array_equal(first, item(2)[0])
    assert not np.array_equal(first, item(1, seed=1)[0])
    plain = BandDataset(records, white_balance="none")[1][0]
    assert np.array_equal(plain, to_input(load_band(records[1], "none")))


def test_the_learning_rate_falls_on_a_cosine():
    assert cosine_factor(0, 100) == 1.0
    assert cosine_factor(50, 100) == pytest.approx(0.5)
    assert cosine_factor(100, 100) == pytest.approx(0.0)
    assert cosine_factor(150, 100) == pytest.approx(0.0)
    assert cosine_factor(3, 0) == 1.0


# --- Without PyTorch -----------------------------------------------------------------


class FakeScaler:
    """A gradient scaler whose scale falls on the steps given (an overflow)."""

    def __init__(self, overflow_on=()):
        self.scale, self.updates, self.overflow_on = 65536.0, 0, set(overflow_on)
        self.stepped = []

    def get_scale(self):
        return self.scale

    def step(self, optimizer):
        self.stepped.append(optimizer)

    def update(self):
        self.updates += 1
        if self.updates in self.overflow_on:
            self.scale /= 2


class Counter:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1


def test_the_schedule_moves_only_with_steps_taken():
    scaler, schedule = FakeScaler(overflow_on={1}), Counter()
    assert color.optimizer_step(scaler, "optimizer", schedule) is False
    assert schedule.steps == 0  # the overflowed step was skipped
    assert color.optimizer_step(scaler, "optimizer", schedule) is True
    assert schedule.steps == 1
    assert scaler.stepped == ["optimizer", "optimizer"]


def test_without_pytorch_the_install_command_is_named(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ColorError, match="make setup-train"):
        color.build_model("mobilenet_v3_small", pretrained=False)


def test_without_torchvision_the_install_command_is_named(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "torchvision", None)
    with pytest.raises(ColorError, match="torchvision is not installed"):
        color.build_model("mobilenet_v3_small", pretrained=False)


# --- The network (needs the train group) ---------------------------------------------


@pytest.fixture
def torch():
    module = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    module.manual_seed(0)
    return module


@pytest.mark.parametrize("name", ["mobilenet_v3_small", "efficientnet_b0"])
def test_the_network_has_one_output_per_color(torch, name):
    model = color.build_model(name, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 64, 64))
    assert tuple(out.shape) == (2, len(CLASSES))


def test_pretrained_weights_are_kept_in_the_project(torch, monkeypatch, tmp_path):
    from torchvision.models._api import WeightsEnum

    calls = []

    # The real weights have ImageNet's 1000 outputs; they are loaded before
    # the head is replaced by one with 12.
    def thousand_head(self, **kwargs):
        from torchvision import models

        calls.append((self.url, kwargs))
        return models.mobilenet_v3_small().state_dict()

    monkeypatch.setattr(WeightsEnum, "get_state_dict", thousand_head)
    model = color.build_model(
        "mobilenet_v3_small", pretrained=True, weights_dir=tmp_path / "pretrained"
    )
    [(url, kwargs)] = calls
    assert url.endswith("mobilenet_v3_small-047dcff4.pth")
    assert kwargs == {
        "model_dir": str(tmp_path / "pretrained"),
        "progress": False,
        "check_hash": True,
    }
    assert (tmp_path / "pretrained").is_dir()
    assert model.classifier[3].out_features == len(CLASSES)


def test_an_unknown_network_is_refused(torch):
    with pytest.raises(ColorError, match="model must be one of"):
        color.build_model("resnet50", pretrained=False)  # type: ignore[arg-type]


@pytest.fixture
def mlflow(monkeypatch):
    """Replace MLflow with a recorder of runs and metrics."""
    from contextlib import contextmanager

    record = {"runs": [], "metrics": []}

    @contextmanager
    def fake_run(experiment, run_dir, config, *, root):
        record["runs"].append((experiment, run_dir, config, root))
        yield None

    monkeypatch.setattr(color, "mlflow_run", fake_run)
    monkeypatch.setattr(
        color,
        "log_metrics",
        lambda metrics, step=None: record["metrics"].append((dict(metrics), step)),
    )
    return record


TINY = ColorConfig(
    pretrained=False, epochs=2, batch=4, workers=0, device="cpu", patience=5
)


def train_tiny(tmp_path, config=TINY):
    derived = make_derived(tmp_path / "derived")
    lines = []
    best = color.train(
        config,
        derived=derived,
        runs=tmp_path / "runs",
        mlruns=tmp_path / "mlruns",
        weights_dir=tmp_path / "pretrained",
        log=lines.append,
    )
    return best, lines


def test_training_writes_weights_results_and_the_temperature(torch, mlflow, tmp_path):
    best, lines = train_tiny(tmp_path)
    run_dir = best.parent.parent
    assert run_dir.parent == tmp_path / "runs" / "color"
    assert best.is_file() and (best.parent / "last.pt").is_file()
    assert (run_dir / "config.yaml").is_file()
    assert "hue_shift" in (run_dir / "augment.yaml").read_text("utf-8")
    with (run_dir / "results.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [row["epoch"] for row in rows] == ["1", "2"]
    assert list(rows[0]) == list(color.RESULTS_COLUMNS)
    assert 0 <= float(rows[0]["time"]) <= float(rows[1]["time"])  # seconds so far
    assert float(rows[1]["lr"]) < float(rows[0]["lr"])  # the cosine schedule
    calibration = Calibration.load(best.parent / "temperature.json")
    assert calibration.fitted_on == "synthetic holdout"
    assert calibration.samples == 6
    [(experiment, logged_dir, tracked, root)] = mlflow["runs"]
    assert (experiment, logged_dir, root) == ("color", run_dir, tmp_path / "mlruns")
    assert tracked["augment_settings"]["hue_shift"] <= 0.01
    assert [step for _, step in mlflow["metrics"]] == [1, 2, None]
    assert "temperature" in mlflow["metrics"][-1][0]
    assert lines[0].startswith("Device: cpu")
    assert lines[1].startswith("Train: 15 band crops")
    assert lines[-1].startswith("Best epoch")


def test_a_trained_classifier_loads_and_predicts(torch, mlflow, tmp_path):
    config = ColorConfig(
        pretrained=False,
        epochs=1,
        batch=4,
        workers=0,
        device="cpu",
        white_balance="gray_world",
    )
    best, _ = train_tiny(tmp_path, config)
    classifier = color.load_classifier(best)
    assert classifier.model_name == "mobilenet_v3_small"
    assert classifier.white_balance == "gray_world"
    assert (classifier.imgsz, classifier.epoch) == (64, 1)
    assert classifier.calibration is not None
    images = [np.zeros((64, 64, 3), dtype=np.uint8)] * 5
    assert classifier.logits(images, batch=2).shape == (5, len(CLASSES))
    assert classifier.logits([]).shape == (0, len(CLASSES))
    (best.parent / "temperature.json").unlink()
    assert color.load_classifier(best).calibration is None


def test_training_stops_early_when_val_stops_improving(
    torch, mlflow, tmp_path, monkeypatch
):
    real = color.evaluate_colors
    scores = iter([0.6, 0.5, 0.4, 0.3])

    def falling(logits, labels, *args):
        metrics = real(logits, labels, *args)
        return type(metrics)(**{**metrics.__dict__, "balanced_accuracy": next(scores)})

    monkeypatch.setattr(color, "evaluate_colors", falling)
    config = ColorConfig(
        pretrained=False, epochs=4, batch=4, workers=0, device="cpu", patience=1
    )
    best, lines = train_tiny(tmp_path, config)
    assert any(line.startswith("Early stop") for line in lines)
    with (best.parent.parent / "results.csv").open(encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 2
    assert color.load_classifier(best).epoch == 1


def read_rows(run_dir):
    with (run_dir / "results.csv").open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_a_stopped_run_resumes_to_the_same_results(torch, mlflow, tmp_path):
    derived = make_derived(tmp_path / "derived")
    folders = {"runs": tmp_path / "runs", "mlruns": tmp_path / "mlruns"}
    folders["weights_dir"] = tmp_path / "pretrained"
    straight = color.train(TINY, derived=derived, log=lambda line: None, **folders)

    started = []

    def stop_in_epoch_two(line):
        if line.startswith("Epoch 2/2"):  # epoch 2 is trained but not yet saved
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        color.train(
            TINY,
            derived=derived,
            log=stop_in_epoch_two,
            on_start=started.append,
            **folders,
        )
    [run_dir] = started
    assert color.load_training_state(run_dir / color.RESUME_STATE)["epoch"] == 1
    lines, resumed_from = [], []
    best = color.train(
        TINY,
        derived=derived,
        log=lines.append,
        resume=run_dir,
        on_start=resumed_from.append,
        **folders,
    )
    assert best == run_dir / "weights" / "best.pt"
    assert resumed_from == [run_dir]
    assert f"Run folder: {run_dir} (resuming from weights/resume.pt)" in lines
    assert [line[:9] for line in lines if line.startswith("Epoch")] == ["Epoch 2/2"]
    rows, expected = read_rows(run_dir), read_rows(straight.parent.parent)
    assert [row["epoch"] for row in rows] == ["1", "2"]
    assert float(rows[0]["time"]) <= float(rows[1]["time"])  # time goes on
    for row in [*rows, *expected]:
        del row["time"]
    assert rows == expected
    state = color.load_training_state(run_dir / color.RESUME_STATE)
    assert (state["epoch"], state["finished"]) == (2, True)


def test_a_finished_run_is_not_trained_again(torch, mlflow, tmp_path):
    best, _ = train_tiny(tmp_path)
    run_dir = best.parent.parent
    lines = []
    again = color.train(
        TINY,
        derived=tmp_path / "derived",
        runs=tmp_path / "runs",
        mlruns=tmp_path / "mlruns",
        log=lines.append,
        resume=run_dir,
    )
    assert again == best
    assert lines[-1] == "Its training had finished already: nothing to resume."
    assert len(mlflow["runs"]) == 1


def test_an_early_stopped_run_resumes_to_its_calibration(torch, mlflow, tmp_path):
    best, _ = train_tiny(tmp_path)
    run_dir = best.parent.parent
    state = color.load_training_state(run_dir / color.RESUME_STATE)
    color.save_training_state(
        run_dir / color.RESUME_STATE,
        {**state, "epoch": 1, "stopped": True, "finished": False},
    )
    lines = []
    color.train(
        TINY,
        derived=tmp_path / "derived",
        runs=tmp_path / "runs",
        mlruns=tmp_path / "mlruns",
        log=lines.append,
        resume=run_dir,
    )
    assert not [line for line in lines if line.startswith("Epoch")]
    assert lines[-1].startswith("Best epoch")
    assert color.load_training_state(run_dir / color.RESUME_STATE)["finished"]


def test_a_run_without_a_training_state_cannot_resume(torch, tmp_path):
    with pytest.raises(ColorError, match="nothing to resume"):
        color.train(TINY, resume=tmp_path)
    (tmp_path / "weights").mkdir()
    torch.save({"format": "something else"}, tmp_path / color.RESUME_STATE)
    with pytest.raises(ColorError, match="is not a color training state"):
        color.train(TINY, resume=tmp_path)
    assert not list((tmp_path / "weights").glob("*.partial"))


class FakeCuda:
    def __init__(self):
        self.states = ["gpu0", "gpu1"]

    def get_rng_state_all(self):
        return tuple(self.states)

    def set_rng_state_all(self, states):
        self.states = list(states)


class FakeTorch:
    def __init__(self):
        self.cuda = FakeCuda()
        self.cpu = "cpu"

    def get_rng_state(self):
        return self.cpu

    def set_rng_state(self, state):
        self.cpu = state


def test_random_states_include_every_gpu_only_on_cuda():
    fake = FakeTorch()
    assert color.rng_state(fake, cuda=False) == {"cpu": "cpu", "cuda": []}
    saved = color.rng_state(fake, cuda=True)
    assert saved == {"cpu": "cpu", "cuda": ["gpu0", "gpu1"]}
    fake.cpu, fake.cuda.states = "moved", ["moved"]
    color.restore_rng_state(fake, saved)
    assert (fake.cpu, fake.cuda.states) == ("cpu", ["gpu0", "gpu1"])
    color.restore_rng_state(fake, {"cpu": "again", "cuda": []})
    assert (fake.cpu, fake.cuda.states) == ("again", ["gpu0", "gpu1"])


def test_a_file_that_is_not_a_color_checkpoint_is_refused(torch, tmp_path):
    path = tmp_path / "best.pt"
    with pytest.raises(FileNotFoundError):
        color.load_classifier(path)
    torch.save({"format": "something else"}, path)
    with pytest.raises(ColorError, match="not a color classifier checkpoint"):
        color.load_classifier(path)
    torch.save({"format": color.CHECKPOINT_FORMAT, "classes": ["red", "green"]}, path)
    with pytest.raises(ColorError, match="other classes"):
        color.load_classifier(path)


# --- Command line --------------------------------------------------------------------


def test_main_applies_overrides_and_prints_the_next_step(monkeypatch, tmp_path, capsys):
    seen = []
    best = tmp_path / "weights" / "best.pt"

    def fake_train(config):
        seen.append(config)
        return best

    monkeypatch.setattr(color, "train", fake_train)
    argv = ["--epochs", "1", "--device", "cpu", "--white-balance", "gray_world"]
    assert color.main(argv) == 0
    assert seen == [ColorConfig(epochs=1, device="cpu", white_balance="gray_world")]
    out = capsys.readouterr().out
    assert f"Best weights: {best.as_posix()}" in out
    assert f"make eval-color DATA=synthetic WEIGHTS={best.as_posix()}" in out


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        (["--epochs", "0"], "epochs must be 1 to"),
        (["--config", "missing-config"], "not found"),
    ],
)
def test_main_reports_bad_settings(argv, error, capsys):
    assert color.main(argv) == 1
    assert error in capsys.readouterr().err


def test_main_reports_data_problems(monkeypatch, capsys):
    def broken(config):
        raise ColorError("no train band crops")

    monkeypatch.setattr(color, "train", broken)
    assert color.main([]) == 1
    assert "ERROR: no train band crops" in capsys.readouterr().err


def test_main_rejects_an_unknown_white_balance():
    with pytest.raises(SystemExit) as exit_info:
        color.main(["--white-balance", "retinex"])
    assert exit_info.value.code == 2


def test_records_are_plain_data():
    record = BandRecord("b", Path("x.png"), "real", "val", Color.GOLD, "p", (1, 1, 1))
    assert record.label == CLASSES.index(Color.GOLD)
