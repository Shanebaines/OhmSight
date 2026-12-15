"""Tests for scripts/make_color_crops.py.

The synthetic part runs on a real chain: 10 images rendered by
make_synthetic.py, cut into level crops by make_band_crops.py, then into
band crops here (module fixture). Each band crop's color is checked against
the renderer's own color crops. The real part uses a drawn level crop with
labelled bands and a colors.csv.
"""

import csv
import shutil
from collections import defaultdict

import numpy as np
import pytest
from PIL import Image, ImageDraw

import make_band_crops as mbc
import make_color_crops as mcc
import make_synthetic as ms
from ohmsight.color.baseline import band_features
from ohmsight.color.crops import SIZE
from ohmsight.color.whitebalance import gray_world_gains
from ohmsight.splits import frozen_line
from ohmsight.train.augment import rgb_to_lab

PHOTO = (320, 240)
GROUND = (70, 90, 70)
BODY = (200, 160, 110)


def make_canonical(root):
    """canonical/detection and splits/: bg-1 (no resistor) and pos-a in train,
    pos-b in val, neg-c in test."""
    images = root / "canonical" / "detection" / "images"
    labels = root / "canonical" / "detection" / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for image_id, box in {
        "bg-1": None,
        "pos-a": (40, 40, 140, 70),
        "pos-b": (100, 100, 220, 140),
        "neg-c": None,
    }.items():
        image = Image.new("RGB", PHOTO, GROUND)
        text = ""
        if box:
            ImageDraw.Draw(image).rectangle(box, fill=BODY)
            left, top, right, bottom = box
            text = (
                f"0 {(left + right) / 2 / PHOTO[0]} {(top + bottom) / 2 / PHOTO[1]}"
                f" {(right - left) / PHOTO[0]} {(bottom - top) / PHOTO[1]}\n"
            )
        image.save(images / f"{image_id}.png")
        (labels / f"{image_id}.txt").write_text(text, encoding="utf-8")
    splits = root / "splits"
    splits.mkdir()
    for name, ids in (
        ("train", ["bg-1", "pos-a"]),
        ("val", ["pos-b"]),
        ("test", ["neg-c"]),
    ):
        (splits / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    test = (splits / "test.txt").read_bytes()
    (splits / "test.sha256").write_text(frozen_line(test), encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    """canonical/, splits/, a 10-image synthetic/ and its level crops."""
    root = make_canonical(tmp_path_factory.mktemp("data"))
    config = root / "synth.yaml"
    config.write_text("count: 10\nimage_size: [320, 240]\n", encoding="utf-8")
    common = ["--splits", str(root / "splits"), "--canonical", str(root / "canonical")]
    assert (
        ms.main(
            [
                "--config",
                str(config),
                "--out",
                str(root / "synthetic"),
                "--preview",
                str(root / "preview.png"),
                *common,
            ]
        )
        == 0
    )
    assert (
        mbc.main(
            [
                "--synthetic",
                str(root / "synthetic"),
                "--out",
                str(root / "bands"),
                *common,
            ]
        )
        == 0
    )
    return root


@pytest.fixture
def data(rendered, tmp_path):
    """A copy of the rendered data, free to change, with an empty band_labels/."""
    shutil.copytree(rendered, tmp_path / "data")
    root = tmp_path / "data"
    (root / "band_labels" / "images").mkdir(parents=True)
    (root / "band_labels" / "labels").mkdir(parents=True)
    return root


def run(data, *extra):
    return mcc.main(
        [
            "--bands",
            str(data / "bands"),
            "--synthetic",
            str(data / "synthetic"),
            "--labelled",
            str(data / "band_labels"),
            "--canonical",
            str(data / "canonical"),
            "--splits",
            str(data / "splits"),
            "--out",
            str(data / "colors"),
            *extra,
        ]
    )


def manifest(data):
    with (data / "colors" / "manifest.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


# --- Synthetic -----------------------------------------------------------------------


def test_every_synthetic_band_gets_a_crop_with_its_color(data, capsys):
    assert run(data) == 0
    rows = manifest(data)
    assert tuple(rows[0]) == mcc.COLUMNS
    level_manifest = data / "bands" / "synthetic" / "manifest.csv"
    with level_manifest.open(encoding="utf-8", newline="") as file:
        levels = list(csv.DictReader(file))
    assert len(rows) == sum(int(row["bands"]) for row in levels)
    # The renderer's own crop of each band, by photo: its color and look.
    renderer = defaultdict(list)
    for path in (data / "synthetic" / "colors").rglob("*.png"):
        pixels = np.asarray(Image.open(path).convert("RGB"))
        height, width = pixels.shape[:2]
        middle = pixels[
            height // 5 : height - height // 5, width // 3 : width - width // 3
        ]
        lab = np.median(rgb_to_lab(middle.reshape(-1, 3) / 255), axis=0)
        renderer[path.stem.rsplit("_", 1)[0]].append((path.parent.name, lab))
    for row in rows:
        path = data / "colors" / row["path"]
        with Image.open(path) as crop:
            assert crop.size == (SIZE, SIZE)
            features = band_features(np.asarray(crop.convert("RGB")))[:3]
        nearest = min(
            renderer[row["image_id"]],
            key=lambda item: np.linalg.norm(item[1] - features),
        )
        assert nearest[0] == row["color"], row["band_id"]
        assert path.parent.name == row["color"]
        assert row["band_id"] == f"{row['crop_id']}-b{row['position']}"
    assert {row["split"] for row in rows} == {"train", "holdout"}
    holdout = {row["image_id"] for row in rows if row["split"] == "holdout"}
    assert holdout <= {row["image_id"] for row in levels if row["set"] == "holdout"}
    printed = capsys.readouterr().out
    assert "Real band crops: 0 train, 0 val, 0 test." in printed
    assert "derived data" in printed


def test_positions_count_from_the_left(data):
    assert run(data) == 0
    by_crop = defaultdict(list)
    for row in manifest(data):
        left = float(row["box"].split()[0])
        by_crop[row["crop_id"]].append((int(row["position"]), left))
    for bands in by_crop.values():
        lefts = [left for _, left in sorted(bands)]
        assert lefts == sorted(lefts)


def test_gains_are_the_photo_gray_world_gains(data):
    assert run(data) == 0
    row = manifest(data)[0]
    photo = data / "synthetic" / "detection" / "images" / f"{row['image_id']}.jpg"
    expected = gray_world_gains(np.asarray(Image.open(photo).convert("RGB")))
    assert [float(g) for g in row["gains"].split()] == pytest.approx(expected, abs=1e-6)


def test_a_second_run_replaces_the_first(data):
    assert run(data) == 0
    stale = data / "colors" / "synthetic" / "train" / "red" / "old-b0.png"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"old")
    first = (data / "colors" / "manifest.csv").read_bytes()
    assert run(data) == 0
    assert not stale.exists()
    assert (data / "colors" / "manifest.csv").read_bytes() == first


# --- Real ----------------------------------------------------------------------------

BANDS = {"red": (200, 30, 30), "green": (30, 140, 60), "blue": (30, 60, 190)}


def label_real_crop(data, crop_id="pos-b-r0", colors="red green blue", rows=None):
    """Draw a level crop with three bands, label it, and list its colors."""
    width, height = 120, 40
    image = Image.new("RGB", (width, height), BODY)
    draw = ImageDraw.Draw(image)
    boxes = []
    for number, rgb in enumerate(BANDS.values()):
        left = 20 + 30 * number
        draw.rectangle((left, 0, left + 9, height - 1), fill=rgb)
        boxes.append((left, 0, left + 10, height))
    image.save(data / "band_labels" / "images" / f"{crop_id}.png")

    # The label lines are not in left-to-right order on purpose.
    def line(box):
        left, top, right, bottom = box
        return (
            f"0 {(left + right) / 2 / width} {(top + bottom) / 2 / height}"
            f" {(right - left) / width} {(bottom - top) / height}"
        )

    lines = [line(box) for box in (boxes[2], boxes[0], boxes[1])]
    (data / "band_labels" / "labels" / f"{crop_id}.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    text = "crop_id,colors\n" + "".join(
        f"{crop},{named}\n" for crop, named in (rows or [(crop_id, colors)])
    )
    (data / "band_labels" / "colors.csv").write_text(text, encoding="utf-8")


def test_real_crops_with_colors_are_cut_in_their_split(data, capsys):
    label_real_crop(data)
    # A labelled crop of pos-a, with no colors yet: skipped and counted.
    shutil.copy(
        data / "band_labels" / "images" / "pos-b-r0.png",
        data / "band_labels" / "images" / "pos-a-r0.png",
    )
    shutil.copy(
        data / "band_labels" / "labels" / "pos-b-r0.txt",
        data / "band_labels" / "labels" / "pos-a-r0.txt",
    )
    assert run(data) == 0
    real = [row for row in manifest(data) if row["source"] == "real"]
    assert [(row["band_id"], row["split"], row["color"]) for row in real] == [
        ("pos-b-r0-b0", "val", "red"),
        ("pos-b-r0-b1", "val", "green"),
        ("pos-b-r0-b2", "val", "blue"),
    ]
    for row in real:
        with Image.open(data / "colors" / row["path"]) as crop:
            center = np.asarray(crop.convert("RGB"))[SIZE // 2, SIZE // 2]
        assert np.abs(center.astype(int) - BANDS[row["color"]]).max() <= 3
    photo = data / "canonical" / "detection" / "images" / "pos-b.png"
    expected = gray_world_gains(np.asarray(Image.open(photo).convert("RGB")))
    assert [float(g) for g in real[0]["gains"].split()] == pytest.approx(
        expected, abs=1e-6
    )
    assert (
        "Real band crops: 0 train, 3 val, 0 test. Labelled crops without colors"
        " in colors.csv: 1." in capsys.readouterr().out
    )


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([("pos-b-r0", "red green")], "has 3 band boxes but 2 colors"),
        ([("pos-b-r0", "red green pink")], "'pink' is not a color"),
        ([("pos-b-r0", "red green blue")] * 2, "listed twice"),
        ([("pos-b-r0", "")], "give a crop id and its colors"),
        (
            [("pos-b-r0", "red green blue"), ("pos-a-r9", "red")],
            "pos-a-r9, which is not",
        ),
    ],
)
def test_bad_color_labels_are_reported(data, capsys, rows, message):
    label_real_crop(data, rows=rows)
    assert run(data) == 1
    assert message in capsys.readouterr().err


def test_colors_csv_needs_its_columns(data, capsys):
    label_real_crop(data)
    (data / "band_labels" / "colors.csv").write_text(
        "crop,bands\npos-b-r0,red\n", encoding="utf-8"
    )
    assert run(data) == 1
    assert "must have the columns crop_id,colors" in capsys.readouterr().err


def test_a_labelled_crop_whose_photo_is_missing_is_reported(data, capsys):
    label_real_crop(data)
    (data / "canonical" / "detection" / "images" / "pos-b.png").unlink()
    assert run(data) == 1
    assert "the photo of pos-b-r0, pos-b, is not in" in capsys.readouterr().err


def test_a_labelled_crop_without_labels_is_reported(data, capsys):
    label_real_crop(data)
    (data / "band_labels" / "labels" / "pos-b-r0.txt").unlink()
    assert run(data) == 1
    assert "has no label file" in capsys.readouterr().err


# --- Refusals ------------------------------------------------------------------------


def test_without_level_crops_it_says_to_make_them(data, capsys):
    shutil.rmtree(data / "bands")
    assert run(data) == 1
    assert "run `make band-crops` first" in capsys.readouterr().err


def test_without_the_synthetic_manifest_it_says_to_make_it(data, capsys):
    (data / "synthetic" / "manifest.csv").unlink()
    assert run(data) == 1
    assert "run `make synthetic`" in capsys.readouterr().err


def test_level_crops_of_another_synthetic_set_are_refused(data, capsys):
    path = data / "synthetic" / "manifest.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")  # drop one image
    assert run(data) == 1
    assert "run `make band-crops` again" in capsys.readouterr().err


def test_band_boxes_that_do_not_match_the_colors_are_refused(data, capsys):
    labels = next((data / "bands" / "synthetic" / "train" / "labels").iterdir())
    lines = labels.read_text(encoding="utf-8").splitlines()
    labels.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    assert run(data) == 1
    assert "band boxes but" in capsys.readouterr().err


def test_a_folder_it_did_not_make_is_never_cleared(data, capsys):
    out = data / "colors"
    out.mkdir()
    (out / "mine.txt").write_text("keep", encoding="utf-8")
    assert run(data) == 1
    assert "refusing to write" in capsys.readouterr().err
    assert (out / "mine.txt").read_text(encoding="utf-8") == "keep"


def test_a_changed_test_list_stops_before_writing(data, capsys):
    (data / "splits" / "test.txt").write_text("neg-c\npos-b\n", encoding="utf-8")
    assert run(data) == 1
    assert "ERROR" in capsys.readouterr().err
    assert not (data / "colors").exists()


def test_left_to_right_orders_boxes_by_their_centers():
    boxes = [mcc.Box(50, 0, 60, 10), mcc.Box(10, 0, 20, 10), mcc.Box(30, 0, 40, 10)]
    assert mcc.left_to_right(boxes) == [1, 2, 0]
