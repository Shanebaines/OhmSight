"""Tests for scripts/eval_color.py on drawn band crops with a stub CNN.

Every crop is 64 x 64 px of one paint, a little brighter or darker per
crop. Each split has one crop per color, so the 12 scored bands are one of
each color. The baseline separates the paints perfectly. The stub CNN reads
the center pixel's nearest paint and gives it a logit of 4, but calls brown
red: it gets 11 of 12 bands right, and within brown/red/orange it mixes up
1 of 3.
"""

import csv
import json
import types

import numpy as np
import pytest
from PIL import Image

import eval_color as ec
from ohmsight.color import CLASSES
from ohmsight.color.calibration import Calibration
from ohmsight.decode.colors import Color
from ohmsight.splits import frozen_line

PAINTS = {
    Color.BLACK: (20, 20, 20),
    Color.BROWN: (110, 60, 30),
    Color.RED: (200, 30, 30),
    Color.ORANGE: (240, 120, 20),
    Color.YELLOW: (240, 220, 30),
    Color.GREEN: (30, 150, 60),
    Color.BLUE: (30, 60, 200),
    Color.VIOLET: (130, 50, 170),
    Color.GREY: (128, 128, 128),
    Color.WHITE: (235, 235, 235),
    Color.GOLD: (190, 150, 60),
    Color.SILVER: (190, 190, 200),
}
# (source, split, crops per color)
SETS = (
    ("synthetic", "train", 3),
    ("synthetic", "holdout", 1),
    ("real", "train", 1),
    ("real", "val", 1),
    ("real", "test", 1),
)
COLUMNS = ("band_id", "path", "source", "split", "color", "image_id", "gains")
LOGIT = 4.0


def paint(color, shift):
    return tuple(int(np.clip(c + shift, 0, 255)) for c in PAINTS[color])


def manifest_rows(derived):
    with (derived / "manifest.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_manifest(derived, rows):
    with (derived / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def data(tmp_path):
    """derived/ with drawn crops and a manifest, splits/ with a frozen test."""
    derived = tmp_path / "derived"
    rows = []
    for source, split, per_color in SETS:
        folder = derived / source / split
        folder.mkdir(parents=True)
        for index, color in enumerate(CLASSES):
            for copy in range(per_color):
                band_id = f"{source}-{split}-{color}-{copy}"
                shift = 3 * copy - 3
                Image.new("RGB", (64, 64), paint(color, shift)).save(
                    folder / f"{band_id}.png"
                )
                rows.append(
                    {
                        "band_id": band_id,
                        "path": f"{source}/{split}/{band_id}.png",
                        "source": source,
                        "split": split,
                        "color": str(color),
                        "image_id": f"{source}-{split}-{index:03d}",
                        "gains": "1.0 1.0 1.0",
                    }
                )
    write_manifest(derived, rows)
    splits = tmp_path / "splits"
    splits.mkdir()
    for name, ids in (("train", ["p1"]), ("val", ["p2"]), ("test", ["p3"])):
        (splits / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    test = (splits / "test.txt").read_bytes()
    (splits / "test.sha256").write_text(frozen_line(test), encoding="utf-8")
    for white_balance in ("none", "gray_world"):
        weights = tmp_path / "runs" / white_balance / "weights" / "best.pt"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(f"stub weights {white_balance}".encode())
    return tmp_path


def weights(data, white_balance="none"):
    return data / "runs" / white_balance / "weights" / "best.pt"


class StubCnn:
    """Nearest paint of the center pixel, with brown called red."""

    model_name = "mobilenet_v3_small"
    imgsz = 64
    epoch = 7

    def __init__(self, white_balance, calibrated=True):
        self.white_balance = white_balance
        self.calibration = (
            Calibration(
                temperature=2.0,
                samples=12,
                fitted_on="synthetic holdout",
                ece_before=0.2,
                ece_after=0.1,
                nll_before=1.0,
                nll_after=0.8,
            )
            if calibrated
            else None
        )
        self.seen = 0

    def logits(self, images):
        paints = np.array([PAINTS[color] for color in CLASSES], dtype=float)
        rows = np.zeros((len(images), len(CLASSES)))
        for row, image in enumerate(images):
            assert image.shape == (64, 64, 3)
            center = image[32, 32].astype(float)
            nearest = int(np.argmin(((paints - center) ** 2).sum(axis=1)))
            if CLASSES[nearest] == Color.BROWN:
                nearest = CLASSES.index(Color.RED)
            rows[row, nearest] = LOGIT
        self.seen += len(images)
        return rows


@pytest.fixture
def stub(monkeypatch):
    """Puts StubCnn in place of load_cnn; records what was loaded."""
    state = types.SimpleNamespace(calibrated=True, loaded=[])

    def load(path, device):
        state.loaded.append((path, device))
        return StubCnn(path.parent.parent.name, calibrated=state.calibrated)

    monkeypatch.setattr(ec, "load_cnn", load)
    return state


def run(data, *extra, out="out"):
    args = [
        "--device",
        "cpu",
        "--derived",
        str(data / "derived"),
        "--splits",
        str(data / "splits"),
        *extra,
    ]
    if out is not None:
        args += ["--out", str(data / out)]
    return ec.main(args)


def metrics(data, out="out"):
    return json.loads((data / out / ec.METRICS_FILE).read_text(encoding="utf-8"))


def by_setting(record):
    return {(m["model"], m["white_balance"]): m for m in record["models"]}


def test_the_baseline_alone_is_scored_under_both_white_balances(data, capsys):
    assert run(data, "--data", "synthetic") == 0
    record = metrics(data)
    assert record["data"] == "synthetic (the renderer, not photos)"
    assert record["split"] == "synthetic holdout"
    assert record["bands"] == 12
    assert record["bands_by_color"] == {str(color): 1 for color in CLASSES}
    assert record["baseline_train_bands"] == 36
    models = by_setting(record)
    assert set(models) == {("baseline", "none"), ("baseline", "gray_world")}
    for model in models.values():
        assert model["accuracy"] == 1.0
        assert model["balanced_accuracy"] == 1.0
        assert model["weights"] is None
        assert model["weights_sha256"] is None
        # Synthetic val is the holdout, so the temperature saw these crops.
        assert model["temperature_fitted_on"] == "synthetic holdout"
        assert model["temperature_fitted_on_these_crops"] is True
        assert model["confusion"]["order"] == [str(color) for color in CLASSES]
        assert np.array_equal(model["confusion"]["counts"], np.eye(12, dtype=int))
        assert model["per_color"]["red"] == {
            "precision": 1.0,
            "recall": 1.0,
            "support": 1,
            "predicted": 1,
        }
    with Image.open(data / "out" / ec.FIGURE_FILE) as figure:
        assert figure.size == (2 * ec.PANEL[0], 96 + ec.PANEL[1])
    printed = capsys.readouterr().out
    assert "synthetic holdout: 12 bands" in printed
    assert "No CNN trained" not in printed
    assert "FROZEN TEST" not in printed


def test_two_cnns_match_the_hand_worked_stub_on_real_val(data, stub, capsys):
    code = run(
        data,
        "--weights",
        str(weights(data)),
        "--weights",
        str(weights(data, "gray_world")),
    )
    assert code == 0
    assert stub.loaded == [(weights(data), "cpu"), (weights(data, "gray_world"), "cpu")]
    record = metrics(data)
    assert record["data"] == "real"
    assert record["split"] == "real val"
    assert record["baseline_train_bands"] == 36 + 12
    models = by_setting(record)
    assert len(models) == 4
    cnn = models[("mobilenet_v3_small", "none")]
    assert cnn["description"] == "mobilenet_v3_small (epoch 7)"
    assert cnn["weights"] == weights(data).as_posix()
    assert cnn["weights_sha256"] == ec.sha256(weights(data))
    assert cnn["accuracy"] == round(11 / 12, 4)
    assert cnn["balanced_accuracy"] == round(11 / 12, 4)
    assert cnn["temperature"] == 2.0
    assert cnn["temperature_fitted_on_these_crops"] is False
    assert cnn["per_color"]["brown"]["recall"] == 0.0
    assert cnn["per_color"]["red"]["precision"] == 0.5
    assert cnn["group_confusion"]["brown/red/orange"] == round(1 / 3, 4)
    assert cnn["group_confusion"]["green/blue/violet"] == 0.0
    brown, red = CLASSES.index(Color.BROWN), CLASSES.index(Color.RED)
    assert cnn["confusion"]["counts"][brown][red] == 1
    assert models[("mobilenet_v3_small", "gray_world")]["accuracy"] == round(11 / 12, 4)
    with Image.open(data / "out" / ec.FIGURE_FILE) as figure:
        assert figure.size == (2 * ec.PANEL[0], 96 + 2 * ec.PANEL[1])
    printed = capsys.readouterr().out
    assert "No CNN trained" not in printed
    assert "mobilenet_v3_small, white balance gray_world: accuracy 0.917" in printed


def test_one_cnn_names_the_white_balance_left_to_train(data, stub, capsys):
    assert run(data, "--weights", str(weights(data))) == 0
    assert len(metrics(data)["models"]) == 3
    with Image.open(data / "out" / ec.FIGURE_FILE) as figure:
        assert figure.size == (2 * ec.PANEL[0], 96 + 2 * ec.PANEL[1])
    assert "No CNN trained with white balance gray_world" in capsys.readouterr().out


def test_synthetic_numbers_stay_out_of_reports(data, monkeypatch):
    monkeypatch.setattr(ec, "RUNS_DIR", data / "default_runs")
    monkeypatch.setattr(ec, "DEFAULT_REPORTS", data / "reports")
    assert run(data, "--data", "synthetic", out=None) == 0
    written = list((data / "default_runs" / "color" / "eval").glob("*/*"))
    assert sorted(path.name for path in written) == sorted(
        [ec.FIGURE_FILE, ec.METRICS_FILE]
    )
    assert not (data / "reports").exists()


def test_real_numbers_go_to_reports_by_default(data, monkeypatch):
    monkeypatch.setattr(ec, "DEFAULT_REPORTS", data / "reports")
    assert run(data, out=None) == 0
    assert metrics(data, "reports")["split"] == "real val"
    assert (data / "reports" / ec.FIGURE_FILE).is_file()


def test_the_test_split_is_scored_only_when_asked(data, stub, capsys):
    assert run(data, "--split", "test", "--weights", str(weights(data))) == 0
    record = metrics(data)
    assert record["split"] == "real test"
    assert record["bands"] == 12
    # The temperatures still come from val.
    baseline = by_setting(record)[("baseline", "none")]
    assert baseline["temperature_fitted_on"] == "real val"
    assert baseline["temperature_fitted_on_these_crops"] is False
    assert "FROZEN TEST" in capsys.readouterr().out


def test_synthetic_has_no_test_split(data, capsys):
    with pytest.raises(SystemExit) as stopped:
        run(data, "--data", "synthetic", "--split", "test")
    assert stopped.value.code == 2
    assert "synthetic has a holdout only" in capsys.readouterr().err


def test_missing_weights_stop_before_any_output(data, stub, capsys):
    assert run(data, "--weights", str(data / "missing.pt")) == 1
    assert "weights not found" in capsys.readouterr().err
    assert stub.loaded == []
    assert not (data / "out").exists()


def test_a_cnn_without_its_temperature_is_reported(data, stub, capsys):
    stub.calibrated = False
    assert run(data, "--weights", str(weights(data))) == 1
    assert "temperature.json not found" in capsys.readouterr().err
    assert not (data / "out").exists()


def test_no_real_val_crops_say_how_to_label_them(data, capsys):
    derived = data / "derived"
    rows = manifest_rows(derived)
    write_manifest(derived, [r for r in rows if r["source"] == "synthetic"])
    assert run(data) == 1
    error = capsys.readouterr().err
    assert "no real val band crops" in error
    assert "docs/band_labels.md" in error


def test_no_synthetic_holdout_says_how_to_make_it(data, capsys):
    derived = data / "derived"
    rows = manifest_rows(derived)
    write_manifest(derived, [r for r in rows if r["split"] != "holdout"])
    assert run(data, "--data", "synthetic") == 1
    error = capsys.readouterr().err
    assert "no synthetic holdout band crops" in error
    assert "make color-crops" in error


def test_no_manifest_says_how_to_make_one(data, capsys):
    (data / "derived" / "manifest.csv").unlink()
    assert run(data, "--data", "synthetic") == 1
    assert "make color-crops" in capsys.readouterr().err


def test_a_changed_test_list_stops_the_evaluation(data, capsys):
    (data / "splits" / "test.txt").write_text("p3\np2\n", encoding="utf-8")
    assert run(data) == 1
    assert "ERROR" in capsys.readouterr().err
    assert not (data / "out").exists()


def test_load_cnn_loads_the_trained_classifier(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        ec,
        "load_classifier",
        lambda path, device: calls.append((path, device)) or "cnn",
    )
    assert ec.load_cnn(tmp_path / "best.pt", "cpu") == "cnn"
    assert calls == [(tmp_path / "best.pt", "cpu")]


def _luminance(rgb):
    channels = np.array(rgb) / 255.0
    linear = np.where(
        channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4
    )
    return float(linear @ [0.2126, 0.7152, 0.0722])


def test_cell_shading_is_white_when_empty_and_keeps_ink_readable():
    assert ec.cell_fill(0.0) == (255, 255, 255)
    lightest, darkest = ec.cell_fill(0.001), ec.cell_fill(1.0)
    assert lightest != (255, 255, 255)
    assert ec.cell_fill(2.0) == darkest
    assert sum(ec.cell_fill(0.5)) < sum(lightest)
    assert sum(darkest) < sum(ec.cell_fill(0.5))
    ink = _luminance(ec._rgb(ec.INK))
    contrast = (_luminance(darkest) + 0.05) / (ink + 0.05)
    assert contrast >= 4.5
