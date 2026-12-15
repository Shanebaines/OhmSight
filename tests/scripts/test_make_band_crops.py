"""Tests for scripts/make_band_crops.py on a tiny synthetic set and real photos.

The synthetic set is rendered once by make_synthetic.py (10 images, so image
9 is held out); the real photos are plain backgrounds with drawn resistors.
"""

import csv
import shutil

import numpy as np
import pytest
from PIL import Image, ImageDraw

import make_band_crops as mbc
import make_synthetic as ms
from convert_data import Box
from ohmsight.splits import frozen_line
from ohmsight.train.bands import is_holdout
from ohmsight.vision.crop import level_crop

PHOTO = (320, 240)
BODY = (200, 160, 110)
GROUND = (70, 90, 70)


def label_line(box):
    left, top, right, bottom = box
    width, height = PHOTO
    return (
        f"0 {(left + right) / 2 / width:.6f} {(top + bottom) / 2 / height:.6f}"
        f" {(right - left) / width:.6f} {(bottom - top) / height:.6f}\n"
    )


def make_canonical(root):
    """canonical/detection and splits/ under root.

    train: ``bg-1`` (no resistor; the synthetic background) and ``pos-a``
    (two resistors). val: ``pos-b`` (one). test: ``neg-c`` (no resistor).
    """
    images = root / "canonical" / "detection" / "images"
    labels = root / "canonical" / "detection" / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    boxes = {
        "bg-1": [],
        "pos-a": [(40, 40, 140, 70), (180, 150, 290, 185)],
        "pos-b": [(100, 100, 220, 140)],
        "neg-c": [],
    }
    for image_id, drawn in boxes.items():
        image = Image.new("RGB", PHOTO, GROUND)
        draw = ImageDraw.Draw(image)
        for box in drawn:
            draw.rectangle(box, fill=BODY)
        image.save(images / f"{image_id}.png")
        text = "".join(label_line(box) for box in drawn)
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
    """canonical/, splits/ and a 10-image synthetic/ made by make_synthetic."""
    root = make_canonical(tmp_path_factory.mktemp("data"))
    config = root / "synth.yaml"
    config.write_text("count: 10\nimage_size: [320, 240]\n", encoding="utf-8")
    code = ms.main(
        [
            "--config",
            str(config),
            "--out",
            str(root / "synthetic"),
            "--preview",
            str(root / "preview.png"),
            "--splits",
            str(root / "splits"),
            "--canonical",
            str(root / "canonical"),
        ]
    )
    assert code == 0
    return root


@pytest.fixture
def data(rendered, tmp_path):
    """A copy of the rendered data, free to change."""
    shutil.copytree(rendered, tmp_path / "data")
    return tmp_path / "data"


def run(data, *extra):
    return mbc.main(
        [
            "--canonical",
            str(data / "canonical"),
            "--synthetic",
            str(data / "synthetic"),
            "--splits",
            str(data / "splits"),
            "--out",
            str(data / "derived"),
            *extra,
        ]
    )


def rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def stems(folder):
    return sorted(path.stem for path in folder.iterdir())


# --- The whole run -------------------------------------------------------------------


def test_main_writes_synthetic_and_real_crops_marked_as_derived(data, capsys):
    assert run(data) == 0
    out = data / "derived"
    assert "Derived data" in (out / mbc.MARKER).read_text(encoding="utf-8")
    table = rows(out / "synthetic" / "manifest.csv")
    assert tuple(table[0]) == mbc.SYNTHETIC_COLUMNS
    printed = capsys.readouterr().out
    skipped = 10 - len(table)
    assert f"{skipped} skipped" in printed
    assert skipped <= 1
    for row in table:
        index = int(row["image_id"].rsplit("-", 1)[1])
        assert row["set"] == ("holdout" if is_holdout(index) else "train")
        assert row["crop_id"] == f"{row['image_id']}-r0"
        folder = out / "synthetic" / row["set"]
        with Image.open(folder / "images" / f"{row['crop_id']}.png") as crop:
            assert crop.size == (int(row["width"]), int(row["height"]))
        lines = (folder / "labels" / f"{row['crop_id']}.txt").read_text("utf-8")
        assert len(lines.splitlines()) == int(row["bands"]) >= 3
        for line in lines.splitlines():
            klass, *values = line.split()
            assert klass == "0"
            assert all(0 <= float(value) <= 1 for value in values)
    real = rows(out / "real" / "manifest.csv")
    assert tuple(real[0]) == mbc.REAL_COLUMNS
    assert [(row["crop_id"], row["split"]) for row in real] == [
        ("pos-a-r0", "train"),
        ("pos-a-r1", "train"),
        ("pos-b-r0", "val"),
    ]
    assert stems(out / "real" / "images") == ["pos-a-r0", "pos-a-r1", "pos-b-r0"]
    assert "Real crops, unlabelled: 2 train, 1 val, 0 test." in printed
    assert not (out / "real" / "labels").exists()  # the real photos have none


def test_synthetic_band_boxes_land_on_the_rendered_bands(data):
    """The mapped boxes sit where the renderer's band crop has its bands."""
    assert run(data) == 0
    out = data / "derived" / "synthetic"
    [row] = [r for r in rows(out / "manifest.csv") if r["set"] == "train"][:1]
    image_id = row["image_id"]
    matrix = next(
        r["crop_to_image"]
        for r in rows(data / "synthetic" / "manifest.csv")
        if r["image_id"] == image_id
    )
    renderer = np.array([float(c) for c in matrix.split()]).reshape(3, 3)
    with Image.open(data / "synthetic" / "band" / "images" / f"{image_id}.png") as b:
        size = b.size
    bands = ms.read_boxes(
        data / "synthetic" / "band" / "labels" / f"{image_id}.txt", *size
    )
    with Image.open(out / "train" / "images" / f"{row['crop_id']}.png") as crop:
        width, height = crop.size
    mapped = ms.read_boxes(
        out / "train" / "labels" / f"{row['crop_id']}.txt", width, height
    )
    # Each band's center in the photo is the same, through either crop.
    detection = data / "synthetic" / "detection"
    with Image.open(detection / "images" / f"{image_id}.jpg") as opened:
        photo = opened.convert("RGB")
    [resistor] = ms.read_boxes(detection / "labels" / f"{image_id}.txt", *photo.size)
    level = level_crop(
        photo, (resistor.left, resistor.top, resistor.right, resistor.bottom)
    )
    for band, ours in zip(bands, mapped, strict=True):
        center = renderer @ [
            (band.left + band.right) / 2,
            (band.top + band.bottom) / 2,
            1,
        ]
        expected = level.transform.to_crop([center[:2] / center[2]])[0]
        found = ((ours.left + ours.right) / 2, (ours.top + ours.bottom) / 2)
        assert found == pytest.approx(expected, abs=1.0)


def test_a_second_run_replaces_the_first(data):
    assert run(data) == 0
    stale = data / "derived" / "real" / "images" / "old-r0.png"
    stale.write_bytes(b"old")
    first = (data / "derived" / "real" / "manifest.csv").read_bytes()
    assert run(data) == 0
    assert not stale.exists()
    assert (data / "derived" / "real" / "manifest.csv").read_bytes() == first


# --- Refusals ------------------------------------------------------------------------


def test_a_folder_it_did_not_make_is_never_cleared(data, capsys):
    out = data / "derived"
    out.mkdir()
    (out / "mine.txt").write_text("keep", encoding="utf-8")
    assert run(data) == 1
    assert "refusing to write" in capsys.readouterr().err
    assert (out / "mine.txt").read_text(encoding="utf-8") == "keep"
    assert not (out / mbc.MARKER).exists()


def test_a_changed_test_list_stops_before_writing(data, capsys):
    (data / "splits" / "test.txt").write_text("neg-c\npos-b\n", encoding="utf-8")
    assert run(data) == 1
    assert "ERROR" in capsys.readouterr().err
    assert not (data / "derived").exists()


def test_missing_synthetic_data_says_how_to_make_it(data, capsys):
    shutil.rmtree(data / "synthetic")
    assert run(data) == 1
    assert "run `make synthetic` first" in capsys.readouterr().err


def test_an_old_synthetic_manifest_asks_for_a_new_one(data, capsys):
    manifest = data / "synthetic" / "manifest.csv"
    table = rows(manifest)
    columns = [name for name in table[0] if name != "crop_to_image"]
    with manifest.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(table)
    assert run(data) == 1
    assert "no crop_to_image column" in capsys.readouterr().err


def test_a_missing_real_photo_is_reported(data, capsys):
    (data / "canonical" / "detection" / "images" / "pos-b.png").unlink()
    assert run(data) == 1
    assert "val photo pos-b is not in" in capsys.readouterr().err


# --- Box mapping ---------------------------------------------------------------------


@pytest.fixture
def crop():
    image = Image.new("RGB", PHOTO, GROUND)
    ImageDraw.Draw(image).rectangle((100, 100, 220, 140), fill=BODY)
    return level_crop(image, (100, 100, 220, 140))


def test_boxes_drawn_in_the_crop_itself_map_to_themselves(crop):
    # A renderer matrix equal to the crop's own: the band crop is this crop.
    matrix = np.array(crop.transform.matrix).reshape(3, 3)
    box = Box(20.0, 5.0, 30.0, 40.0)
    [mapped] = mbc.map_band_boxes([box], matrix, crop)
    assert (mapped.left, mapped.top, mapped.right, mapped.bottom) == pytest.approx(
        (20, 5, 30, 40)
    )


def test_a_box_slightly_over_the_edge_is_clipped(crop):
    matrix = np.array(crop.transform.matrix).reshape(3, 3)
    width = crop.image.width
    # 1 px of 20 outside: 95% inside, kept and clipped.
    [mapped] = mbc.map_band_boxes([Box(width - 19.0, 5, width + 1.0, 25)], matrix, crop)
    assert mapped.right == pytest.approx(width)


def test_a_box_mostly_outside_skips_the_image(crop):
    matrix = np.array(crop.transform.matrix).reshape(3, 3)
    width = crop.image.width
    inside = Box(10.0, 5, 20.0, 25)
    outside = Box(width - 10.0, 5, width + 10.0, 25)  # half outside
    assert mbc.map_band_boxes([inside, outside], matrix, crop) is None
    assert mbc.map_band_boxes([Box(10.0, 5, 10.0, 25)], matrix, crop) is None  # flat
