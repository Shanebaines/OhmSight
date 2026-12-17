"""Tests for scripts/make_synthetic.py on a tiny config and data folder in tmp."""

import csv
from pathlib import Path

import pytest
from PIL import Image

import make_synthetic as ms
from ohmsight.decode import ObservedBand, decode
from ohmsight.splits import frozen_line, is_synthetic

COLORS = ms.COLORS


class World:
    """A tmp config, a canonical detection folder and frozen splits.

    Negatives (label files with no box): ``neg-train-1`` and ``neg-train-2``
    in train, ``neg-val`` in val and ``neg-test`` in test. ``pos-train`` is in
    train and has a resistor box.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.config = root / "synth.yaml"
        self.config.write_text(
            "count: 6\nimage_size: [160, 120]\nphoto_exclude: [neg-train-2]\n",
            encoding="utf-8",
        )
        self.canonical = root / "canonical"
        self.splits = root / "splits"
        self.out = root / "synthetic"
        self.preview = root / "reports" / "synthetic_samples.png"
        images = self.canonical / "detection" / "images"
        labels = self.canonical / "detection" / "labels"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for image_id in ("neg-train-1", "neg-train-2", "neg-val", "neg-test"):
            Image.new("RGB", (320, 240), (90, 120, 60)).save(images / f"{image_id}.jpg")
            (labels / f"{image_id}.txt").write_text("")
        Image.new("RGB", (320, 240)).save(images / "pos-train.jpg")
        (labels / "pos-train.txt").write_text("0 0.5 0.5 0.2 0.1\n")
        self.splits.mkdir()
        (self.splits / "train.txt").write_text("neg-train-1\nneg-train-2\npos-train\n")
        (self.splits / "val.txt").write_text("neg-val\n")
        test = b"neg-test\n"
        (self.splits / "test.txt").write_bytes(test)
        (self.splits / "test.sha256").write_text(frozen_line(test))

    def args(self, *extra: str) -> list[str]:
        return [
            "--config",
            str(self.config),
            "--out",
            str(self.out),
            "--preview",
            str(self.preview),
            "--splits",
            str(self.splits),
            "--canonical",
            str(self.canonical),
            *extra,
        ]

    def run(self, *extra: str) -> int:
        return ms.main(self.args(*extra))

    def manifest(self) -> list[dict[str, str]]:
        with (self.out / "manifest.csv").open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def files(self) -> dict[str, bytes]:
        return {
            path.relative_to(self.out).as_posix(): path.read_bytes()
            for path in sorted(self.out.rglob("*"))
            if path.is_file()
        }


@pytest.fixture
def world(tmp_path) -> World:
    return World(tmp_path)


def test_main_writes_images_labels_crops_manifest_and_preview(world, capsys):
    assert world.run() == 0
    rows = world.manifest()
    assert [row["image_id"] for row in rows] == [
        f"synthetic-0-{index:06d}" for index in range(6)
    ]
    assert list(rows[0]) == list(ms.MANIFEST_COLUMNS)
    for row in rows:
        image_id = row["image_id"]
        assert is_synthetic(image_id)
        assert (row["source"], row["split"]) == ("synthetic", "train")
        assert row["value_ohms"] and "E" not in row["value_ohms"]
        band_count = int(row["band_count"])
        assert band_count == len(row["band_colors"].split()) in (4, 5)
        assert (world.out / "detection" / "images" / f"{image_id}.jpg").is_file()
        detection = (world.out / "detection" / "labels" / f"{image_id}.txt").read_text()
        assert len(detection.splitlines()) == 1
        bands = (world.out / "band" / "labels" / f"{image_id}.txt").read_text()
        assert len(bands.splitlines()) == band_count
        crops = sorted(world.out.glob(f"colors/*/{image_id}_*.png"))
        assert len(crops) == band_count
    assert (world.out / "detection" / "classes.txt").read_text() == "resistor\n"
    assert (world.out / "band" / "classes.txt").read_text() == "band\n"
    assert (world.out / ms.MARKER).is_file()
    with Image.open(world.preview) as preview:
        assert preview.format == "PNG"
    output = capsys.readouterr().out
    assert "Made 6 synthetic images" in output
    assert (
        "Photo backgrounds: 1 train image labelled with no resistor (1 id excluded"
        in output
    )


def test_labels_read_back_from_disk_lie_inside_and_decode_to_the_value(world):
    assert world.run() == 0
    for row in world.manifest():
        image_id = row["image_id"]
        with Image.open(
            world.out / "detection" / "images" / f"{image_id}.jpg"
        ) as image:
            size = image.size
        (box,) = ms.read_boxes(
            world.out / "detection" / "labels" / f"{image_id}.txt", *size
        )
        assert 0 <= box.left < box.right <= size[0]
        assert 0 <= box.top < box.bottom <= size[1]
        with Image.open(world.out / "band" / "images" / f"{image_id}.png") as image:
            crop_size = image.size
        boxes = ms.read_boxes(
            world.out / "band" / "labels" / f"{image_id}.txt", *crop_size
        )
        colors = []
        for number, band in enumerate(boxes):
            (path,) = world.out.glob(f"colors/*/{image_id}_{number}.png")
            colors.append(path.parent.name)
            assert 0 <= band.left < band.right <= crop_size[0]
            assert 0 <= band.top < band.bottom <= crop_size[1]
            with Image.open(path) as crop:
                assert crop.size == (
                    band.pixels()[2] - band.pixels()[0],
                    band.pixels()[3] - band.pixels()[1],
                )
        observed = [
            ObservedBand(
                {color: 1.0}, None if n == 0 else box.left - boxes[n - 1].right
            )
            for n, (box, color) in enumerate(zip(boxes, colors, strict=True))
        ]
        result = decode(observed)
        assert ms.decimal_text(result.ohms) == row["value_ohms"]
        assert ms.decimal_text(result.tolerance) == row["tolerance"]
        assert result.orientation.value == row["crop_orientation"]
        assert " ".join(result.bands) == row["band_colors"]


def test_runs_with_the_same_seed_give_the_same_bytes(world, tmp_path):
    assert world.run() == 0
    first, first_preview = world.files(), world.preview.read_bytes()
    other = World(tmp_path / "again")
    assert other.run() == 0
    assert other.files() == first
    assert other.preview.read_bytes() == first_preview


def test_count_and_seed_on_the_command_line_override_the_config(world):
    assert world.run() == 0
    six = world.files()
    assert world.run("--count", "2") == 0
    two = world.files()
    assert len(world.manifest()) == 2
    # Image i does not depend on the count, and the old images are gone.
    image = "detection/images/synthetic-0-000001.jpg"
    assert two[image] == six[image]
    assert "detection/images/synthetic-0-000002.jpg" not in two
    assert world.run("--count", "1", "--seed", "5") == 0
    assert [row["image_id"] for row in world.manifest()] == ["synthetic-5-000000"]
    assert world.manifest()[0]["seed"] == "5"


def test_photo_backgrounds_are_train_negatives_only(world):
    found = ms.photo_backgrounds(world.splits, world.canonical, [])
    assert [path.stem for path in found] == ["neg-train-1", "neg-train-2"]
    found = ms.photo_backgrounds(world.splits, world.canonical, ["neg-train-2"])
    assert [path.stem for path in found] == ["neg-train-1"]
    assert ms.photo_backgrounds(world.root / "none", world.canonical, []) == []


def test_photo_backgrounds_need_the_frozen_test_list_unchanged(world):
    (world.splits / "test.txt").write_text("neg-val\n")
    with pytest.raises(ms.SynthError, match="FROZEN TEST SPLIT CHANGED"):
        ms.photo_backgrounds(world.splits, world.canonical, [])
    assert world.run() == 1
    assert not world.out.exists()


def test_photo_backgrounds_are_used_and_recorded(world):
    world.config.write_text(
        "count: 2\nimage_size: [160, 120]\nbackgrounds: {photo: 1}\n", encoding="utf-8"
    )
    assert world.run() == 0
    used = {row["background_image"] for row in world.manifest()}
    assert used <= {"neg-train-1", "neg-train-2"} and used
    assert {row["background"] for row in world.manifest()} == {"photo"}


def test_only_photo_backgrounds_and_no_photos_is_refused(world, capsys):
    world.config.write_text("backgrounds: {photo: 1}\n", encoding="utf-8")
    (world.splits / "test.sha256").unlink()  # no frozen split: no photos
    assert world.run() == 1
    assert "only photo backgrounds have weight" in capsys.readouterr().err
    assert not world.out.exists()


def test_a_rerun_replaces_the_output_but_never_a_folder_it_did_not_make(world, capsys):
    world.out.mkdir()
    (world.out / "notes.txt").write_text("mine")
    assert world.run() == 1
    assert "refusing to write into" in capsys.readouterr().err
    assert (world.out / "notes.txt").read_text() == "mine"
    assert not (world.out / "manifest.csv").exists()

    (world.out / "notes.txt").unlink()
    assert world.run() == 0  # an empty folder is fine
    (world.out / "colors" / "red" / "stale.png").write_bytes(b"old")
    assert world.run() == 0
    assert not (world.out / "colors" / "red" / "stale.png").exists()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (None, "not found"),
        ("count: [1\n", "is not valid YAML"),
        ("- 1\n- 2\n", "must hold settings (name: value)"),
        ("count: 0\n", "count must be 1 to 1000000, got 0"),
    ],
)
def test_a_bad_config_is_refused_before_anything_is_written(
    world, capsys, text, message
):
    if text is None:
        world.config.unlink()
    else:
        world.config.write_text(text, encoding="utf-8")
    assert world.run() == 1
    assert message in capsys.readouterr().err
    assert not world.out.exists()


def test_an_empty_config_keeps_every_default(world):
    world.config.write_text("# nothing set\n", encoding="utf-8")
    assert ms.load_config(world.config) == ms.SynthConfig()


@pytest.mark.parametrize("extra", [["--count", "0"], ["--seed", "-1"]])
def test_usage_errors_exit_with_2(world, extra):
    with pytest.raises(SystemExit) as stop:
        world.run(*extra)
    assert stop.value.code == 2
