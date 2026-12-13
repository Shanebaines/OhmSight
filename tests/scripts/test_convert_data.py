"""Tests for scripts/convert_data.py on tiny fixture folders in a tmp dir."""

import csv
import hashlib
import itertools
import json
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import pytest
import yaml
from PIL import Image, ImageDraw

import convert_data as cd
from convert_data import Box, Reason

_shades = itertools.count(1)

RED = (220, 30, 30)
BLUE = (30, 60, 220)
COLORS = [c.value for c in cd.Color]
SHARED = {
    "resistor": "resistor",
    "band": "band",
    **{color: color for color in COLORS},
    "gray": "grey",
}
LICENSED = {
    "title": "Test photos",
    "author": "Test Author",
    "license": "CC BY 4.0",
    "url": "https://example.org/data",
    "attribution": "Credit Test Author.",
}


def make_image(path: Path, size=(40, 20), rects=(), fmt="PNG", exif=None) -> Path:
    """Save an image in its own ground color with rectangles at pixel edges."""
    n = next(_shades)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, (n * 37 % 200, n * 91 % 200, n * 53 % 200))
    draw = ImageDraw.Draw(image)
    for (left, top, right, bottom), color in rects:
        draw.rectangle([left, top, right - 1, bottom - 1], fill=color)
    if exif is None:
        image.save(path, format=fmt)
    else:
        image.save(path, format=fmt, exif=exif)
    return path


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def coco(path: Path, images, annotations, categories) -> Path:
    """Write a COCO file; images are (id, file_name, width, height[, extra])."""
    entries = [
        {"id": i, "file_name": name, "width": w, "height": h, **extra}
        for i, name, w, h, *rest in images
        for extra in [rest[0] if rest else {}]
    ]
    objects = [
        {"id": n, "image_id": image_id, "category_id": category, **shape}
        for n, (image_id, category, shape) in enumerate(annotations)
    ]
    cats = [{"id": i, "name": name} for i, name in enumerate(categories)]
    data = {"images": entries, "annotations": objects, "categories": cats}
    return write(path, json.dumps(data))


def write_map(path: Path, sources, classes=None) -> Path:
    data = {"classes": SHARED if classes is None else classes, "sources": sources}
    return write(path, yaml.safe_dump(data, sort_keys=False))


@dataclass
class Run:
    """The outputs of one converter run in a tmp dir."""

    code: int
    root: Path

    @property
    def out(self) -> Path:
        return self.root / "canonical"

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.csv"

    @property
    def report(self) -> Path:
        return self.root / "conversion_summary.md"

    @property
    def licenses(self) -> Path:
        return self.root / "DATA_LICENSES.md"

    def rows(self) -> dict[str, dict[str, str]]:
        with self.manifest.open(encoding="utf-8", newline="") as file:
            return {row["original_path"]: row for row in csv.DictReader(file)}

    def label(self, task: str, original: str) -> str:
        image_id = self.rows()[original]["image_id"]
        return (self.out / task / "labels" / f"{image_id}.txt").read_text()


def run(tmp_path: Path, src: Path, sources, *args: str, classes=None) -> Run:
    config = write_map(tmp_path / "label_map.yaml", sources, classes)
    root = tmp_path / "repo"
    code = cd.main(
        [
            "--src",
            str(src),
            "--config",
            str(config),
            "--out",
            str(root / "canonical"),
            "--manifest",
            str(root / "manifest.csv"),
            "--report",
            str(root / "conversion_summary.md"),
            "--licenses",
            str(root / "DATA_LICENSES.md"),
            *args,
        ]
    )
    return Run(code, root)


def converted(tmp_path: Path, src: Path, sources, classes=None) -> cd.Conversion:
    config = write_map(tmp_path / "label_map.yaml", sources, classes)
    return cd.convert(src, cd.load_label_map(config))


def skips(conversion: cd.Conversion) -> dict[str, Reason]:
    return {str(s.path or s.source): s.reason for s in conversion.skipped}


def snapshot(folder: Path) -> dict[str, tuple[int, str]]:
    return {
        str(path.relative_to(folder)): (
            path.stat().st_mtime_ns,
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "",
        )
        for path in sorted(folder.rglob("*"))
    }


def pixels(path: Path) -> set[tuple[int, int, int]]:
    with Image.open(path) as image:
        return set(image.convert("RGB").get_flattened_data())


# --- Box math -------------------------------------------------------------------------


def test_coco_style_box_to_yolo_line():
    # COCO [x, y, w, h] = [10, 5, 20, 10] on a 100 x 50 image.
    box = Box(10, 5, 10 + 20, 5 + 10)
    assert box.yolo(100, 50) == pytest.approx((0.2, 0.2, 0.2, 0.2))
    assert cd.yolo_line(0, box, 100, 50) == "0 0.200000 0.200000 0.200000 0.200000"


def test_voc_style_box_to_yolo_line():
    # VOC xmin 20, ymin 10, xmax 60, ymax 50 on a 200 x 100 image.
    line = cd.yolo_line(0, Box(20, 10, 60, 50), 200, 100)
    assert line == "0 0.200000 0.300000 0.200000 0.400000"


def test_yolo_box_round_trip():
    box = Box.from_yolo(0.375, 0.5, 0.25, 0.5, 40, 20)
    assert box == Box(10, 5, 20, 15)
    assert box.yolo(40, 20) == pytest.approx((0.375, 0.5, 0.25, 0.5))


def test_pixels_round_edges_outward_but_ignore_float_noise():
    assert Box(10, 5, 20, 15).pixels() == (10, 5, 20, 15)
    assert Box(10.2, 5.0, 19.8, 15.0000000001).pixels() == (10, 5, 20, 15)
    assert Box(9.9999999999, 5, 20, 15).pixels() == (10, 5, 20, 15)


def test_clipping_and_area():
    assert Box(-5, -2, 45, 10).clipped(40, 20) == Box(0, 0, 40, 10)
    assert not Box(50, 0, 60, 5).clipped(40, 20).has_area()
    assert not Box(3, 3, 3.5, 9).has_area()
    assert Box(0, 0, 1, 1).has_area()


# --- Label map --------------------------------------------------------------------


def test_the_repository_label_map_loads():
    label_map = cd.load_label_map(cd.DEFAULT_CONFIG)
    datasets = label_map.sources["Datasets"]
    assert datasets.licensed
    assert datasets.empty_images == cd.NEGATIVE
    assert label_map.target(datasets, "100k") == cd.IGNORE
    assert label_map.target(datasets, " Resistor ") == cd.RESISTOR
    assert label_map.target(datasets, "gray") == "grey"
    assert not label_map.sources["4-band"].licensed


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("- a list", "must hold"),
        ("sources: {}\nextra: 1", "unknown keys: extra"),
        ("classes: {resistor: resistors}", "maps to 'resistors'"),
        ("classes: {Red: red, red: blue}", "mapped twice"),
        ("sources: {a: {license: MIT, empty_images: maybe}}", "empty_images"),
        ("sources: {a: {license: MIT, exclude: one}}", "exclude"),
        ("sources: {a: {license: MIT, color: red}}", "unknown keys: color"),
        ("sources: {a: {license: 4}}", "must be text"),
        ("sources: {a: [1]}", "must be a mapping"),
        ("sources: [a]", "map source names"),
        ("classes: [a]", "must map class names"),
        ("{", "not valid YAML"),
    ],
)
def test_invalid_label_maps_are_refused(tmp_path, text, message):
    path = write(tmp_path / "map.yaml", text)
    with pytest.raises(cd.LabelMapError, match=message):
        cd.load_label_map(path)


def test_missing_license_fields_mean_unknown(tmp_path):
    path = write(tmp_path / "map.yaml", "sources: {a: {}, b: {license: unknown}}")
    sources = cd.load_label_map(path).sources
    assert sources["a"].license == cd.UNKNOWN
    assert not sources["a"].licensed
    assert not sources["b"].licensed


def test_missing_label_map_is_refused(tmp_path):
    with pytest.raises(cd.LabelMapError, match="cannot read"):
        cd.load_label_map(tmp_path / "absent.yaml")


# --- Source formats ------------------------------------------------------------------


@pytest.fixture
def coco_export(tmp_path) -> Path:
    """A Roboflow-like export: splits at the top, one COCO file per split."""
    src = tmp_path / "export"
    make_image(src / "train" / "a.png", (100, 50))
    make_image(src / "train" / "empty.png", (100, 50))
    make_image(src / "train" / "capacitor.png", (100, 50))
    coco(
        src / "train" / "_annotations.coco.json",
        [
            (0, "a.png", 100, 50, {"extra": {"name": "photo_1.jpg"}}),
            (1, "empty.png", 100, 50),
            (2, "capacitor.png", 100, 50),
        ],
        [
            (0, 1, {"bbox": [10, 5, 20, 10], "segmentation": []}),
            (2, 2, {"bbox": [50, 10, 10, 10]}),
        ],
        ["parts", "resistor", "capacitor"],
    )
    make_image(src / "valid" / "b_jpg.rf.0123abcd.png", (100, 50))
    coco(
        src / "valid" / "_annotations.coco.json",
        [(7, "b_jpg.rf.0123abcd.png", 100, 50)],
        [(7, 1, {"bbox": [], "segmentation": [[10, 10, 30, 10, 30, 20, 10, 20]]})],
        ["parts", "resistor"],
    )
    return src


COCO_SOURCES = {
    "export": {
        **LICENSED,
        "empty_images": "negative",
        "classes": {"parts": "ignore", "capacitor": "ignore"},
    }
}


def test_coco_boxes_and_polygons_become_yolo_lines(tmp_path, coco_export):
    result = run(tmp_path, coco_export, COCO_SOURCES)
    assert result.code == 0
    assert result.label("detection", "train/a.png") == (
        "0 0.200000 0.200000 0.200000 0.200000\n"
    )
    # Polygon only: its box is (10, 10)-(30, 20).
    assert result.label("detection", "valid/b_jpg.rf.0123abcd.png") == (
        "0 0.200000 0.300000 0.200000 0.200000\n"
    )
    assert (result.out / "detection" / "classes.txt").read_text() == "resistor\n"


def test_coco_negatives_and_groups(tmp_path, coco_export):
    result = run(tmp_path, coco_export, COCO_SOURCES)
    rows = result.rows()
    # No objects (empty_images: negative), or only ignored ones: empty labels.
    assert result.label("detection", "train/empty.png") == ""
    assert result.label("detection", "train/capacitor.png") == ""
    assert {row["tasks"] for row in rows.values()} == {"detection"}
    assert rows["train/a.png"]["photo_group"] == "export:photo_1"  # Roboflow's name
    assert rows["valid/b_jpg.rf.0123abcd.png"]["photo_group"] == "export:b"
    assert rows["train/empty.png"]["photo_group"] == "export:train/empty"
    row = rows["train/a.png"]
    assert (row["author"], row["license"], row["source"]) == (
        "Test Author",
        "CC BY 4.0",
        "export",
    )
    assert (row["width"], row["height"], row["value_ohms"]) == ("100", "50", "")


def test_empty_images_can_be_skipped(tmp_path, coco_export):
    sources = {"export": {**COCO_SOURCES["export"], "empty_images": "skip"}}
    conversion = converted(tmp_path, coco_export, sources)
    assert skips(conversion) == {"train/empty.png": Reason.NO_TASK}
    # Only ignored objects (other components): still a hard negative.
    assert "train/capacitor.png" in {r.info.path.as_posix() for r in conversion.records}


def test_pascal_voc_boxes(tmp_path):
    src = tmp_path / "data"
    make_image(src / "voc" / "images" / "x.png", (200, 100))
    write(
        src / "voc" / "annotations" / "x.xml",
        "<annotation><filename>x.png</filename>"
        "<size><width>200</width><height>100</height></size>"
        "<object><name>resistor</name><bndbox><xmin>20</xmin><ymin>10</ymin>"
        "<xmax>60</xmax><ymax>50</ymax></bndbox></object>"
        "<object><name>diode</name><bndbox><xmin>0</xmin><ymin>0</ymin>"
        "<xmax>5</xmax><ymax>5</ymax></bndbox></object>"
        "</annotation>",
    )
    sources = {"voc": {**LICENSED, "classes": {"diode": "ignore"}}}
    result = run(tmp_path, src, sources)
    assert result.label("detection", "voc/images/x.png") == (
        "0 0.200000 0.300000 0.200000 0.400000\n"
    )


@pytest.fixture
def yolo_source(tmp_path) -> Path:
    """A YOLO source with a resistor box and two colored band boxes."""
    src = tmp_path / "data"
    write(src / "bands" / "data.yaml", "names: [resistor, red, blue]\nnc: 3\n")
    make_image(
        src / "bands" / "images" / "c.png",
        (40, 20),
        rects=[((10, 5, 20, 15), RED), ((24, 4, 30, 16), BLUE)],
    )
    write(
        src / "bands" / "labels" / "c.txt",
        "0 0.5 0.5 1 1\n1 0.375 0.5 0.25 0.5\n2 0.675 0.5 0.15 0.6\n",
    )
    return src


def test_yolo_boxes_bands_and_crops(tmp_path, yolo_source):
    result = run(tmp_path, yolo_source, {"bands": LICENSED})
    path = "bands/images/c.png"
    row = result.rows()[path]
    assert row["tasks"] == "detection;band;color"
    assert result.label("detection", path) == "0 0.500000 0.500000 1.000000 1.000000\n"
    assert result.label("band", path) == (
        "0 0.375000 0.500000 0.250000 0.500000\n0 0.675000 0.500000 0.150000 0.600000\n"
    )
    assert (result.out / "band" / "classes.txt").read_text() == "band\n"
    red = result.out / "colors" / "red" / f"{row['image_id']}_0.png"
    blue = result.out / "colors" / "blue" / f"{row['image_id']}_1.png"
    with Image.open(red) as image:
        assert image.size == (10, 10)
    with Image.open(blue) as image:
        assert image.size == (6, 12)
    assert pixels(red) == {RED}
    assert pixels(blue) == {BLUE}


def test_yolo_polygon_and_names_file(tmp_path):
    src = tmp_path / "data"
    write(src / "seg" / "classes.txt", "resistor\n")
    make_image(src / "seg" / "images" / "p.png", (100, 50))
    write(src / "seg" / "labels" / "p.txt", "0 0.1 0.2 0.3 0.2 0.3 0.4 0.1 0.4\n")
    result = run(tmp_path, src, {"seg": LICENSED})
    assert result.label("detection", "seg/images/p.png") == (
        "0 0.200000 0.300000 0.200000 0.200000\n"
    )


def test_yolo_without_names_uses_class_ids(tmp_path):
    src = tmp_path / "data"
    make_image(src / "ids" / "images" / "p.png", (100, 50))
    write(src / "ids" / "labels" / "p.txt", "3 0.5 0.5 0.2 0.2\n")
    result = run(tmp_path, src, {"ids": {**LICENSED, "classes": {"3": "resistor"}}})
    assert result.label("detection", "ids/images/p.png").startswith("0 0.500000")


def test_coco_file_names_without_their_folder_still_match(tmp_path):
    src = tmp_path / "data"
    make_image(src / "c" / "imgs" / "d.png", (100, 50))
    coco(
        src / "c" / "labels.json",
        [(0, "export/d.png", 100, 50)],
        [(0, 0, {"bbox": [10, 5, 20, 10]})],
        ["resistor"],
    )
    result = run(tmp_path, src, {"c": LICENSED})
    assert result.label("detection", "c/imgs/d.png").startswith("0 0.200000 0.200000")


def test_yolo_names_as_a_mapping(tmp_path):
    src = tmp_path / "data"
    write(src / "m" / "data.yaml", "names: {0: capacitor, 1: resistor}\n")
    make_image(src / "m" / "images" / "p.png", (100, 50))
    write(src / "m" / "labels" / "p.txt", "1 0.5 0.5 0.2 0.2\n0 0.1 0.1 0.1 0.1\n")
    sources = {"m": {**LICENSED, "classes": {"capacitor": "ignore"}}}
    result = run(tmp_path, src, sources)
    assert result.label("detection", "m/images/p.png") == (
        "0 0.500000 0.500000 0.200000 0.200000\n"
    )


def test_voc_object_without_a_box_skips_the_image(tmp_path):
    src = tmp_path / "data"
    make_image(src / "voc" / "images" / "x.png", (200, 100))
    write(
        src / "voc" / "annotations" / "x.xml",
        "<annotation><object><name>resistor</name></object></annotation>",
    )
    conversion = converted(tmp_path, src, {"voc": LICENSED})
    assert skips(conversion) == {"voc/images/x.png": Reason.LABEL_PROBLEM}
    assert "no bndbox" in conversion.skipped[0].detail


def test_coco_band_crops_are_exact(tmp_path):
    src = tmp_path / "data"
    make_image(src / "chips" / "d.png", (40, 20), rects=[((10, 5, 20, 15), RED)])
    coco(
        src / "chips" / "labels.json",
        [(0, "d.png", 40, 20)],
        [(0, 0, {"bbox": [10, 5, 10, 10]})],
        ["Red"],
    )
    result = run(tmp_path, src, {"chips": LICENSED})
    row = result.rows()["chips/d.png"]
    assert row["tasks"] == "band;color"  # a band without a resistor box
    assert pixels(result.out / "colors" / "red" / f"{row['image_id']}_0.png") == {RED}
    assert not (result.out / "detection").exists()


@pytest.fixture
def value_folders(tmp_path) -> Path:
    src = tmp_path / "Datasets"
    make_image(src / "4-band" / "4B-4K7-T5" / "1.jpg", fmt="JPEG")
    make_image(src / "4-band" / "4B-4K7-T5" / "2.jpg", fmt="JPEG")
    make_image(src / "4-band" / "4B-1R-T5" / "1.jpg", fmt="JPEG")
    # The table's row "1" is wrong; colors must come from the value.
    write(
        src / "4-band" / "4-band.json",
        json.dumps(
            {
                "1": ["black", "brown", "black", "gold"],
                "4700": ["yellow", "violet", "red", "gold"],
            }
        ),
    )
    return src


def test_folder_values_go_to_full_value_with_band_colors(tmp_path, value_folders):
    result = run(tmp_path, value_folders, {"4-band": LICENSED})
    rows = result.rows()
    row = rows["4-band/4B-4K7-T5/1.jpg"]
    assert row["tasks"] == "full_value"
    assert (row["value_ohms"], row["tolerance"], row["band_count"]) == (
        "4700",
        "5",
        "4",
    )
    assert row["band_colors"] == "yellow violet red gold"
    assert row["photo_group"] == "4-band:4B-4K7-T5"
    assert rows["4-band/4B-4K7-T5/2.jpg"]["photo_group"] == "4-band:4B-4K7-T5"
    one = rows["4-band/4B-1R-T5/1.jpg"]
    assert (one["value_ohms"], one["band_colors"]) == ("1", "brown black gold gold")
    original = value_folders / "4-band" / "4B-4K7-T5" / "1.jpg"
    sha = hashlib.sha256(original.read_bytes()).hexdigest()
    assert row["image_id"] == f"4-band-{sha[:12]}"
    assert row["sha256"] == sha
    copy = result.out / "full_value" / "images" / f"{row['image_id']}.jpg"
    assert copy.read_bytes() == original.read_bytes()


def test_excluded_paths_are_skipped(tmp_path, value_folders):
    sources = {"4-band": {**LICENSED, "exclude": ["4B-1R-T5/*"]}}
    conversion = converted(tmp_path, value_folders, sources)
    assert skips(conversion) == {"4-band/4B-1R-T5/1.jpg": Reason.EXCLUDED}


def test_color_folders_become_whole_image_crops(tmp_path):
    src = tmp_path / "data"
    red = make_image(src / "chips" / "red" / "1.png", (6, 9))
    gray = make_image(src / "chips" / "gray" / "2.png", (6, 9))
    make_image(src / "chips" / "resistor" / "3.png", (6, 9))
    make_image(src / "chips" / "pink" / "4.png", (6, 9))
    conversion = converted(tmp_path, src, {"chips": LICENSED})
    assert skips(conversion) == {
        "chips/pink/4.png": Reason.UNMAPPED,
        "chips/resistor/3.png": Reason.NO_TASK,
    }
    result = run(tmp_path, src, {"chips": LICENSED})
    rows = result.rows()
    for path, folder in ((red, "red"), (gray, "grey")):
        row = rows[path.relative_to(src).as_posix()]
        crop = result.out / "colors" / folder / f"{row['image_id']}.png"
        with Image.open(path) as original, Image.open(crop) as copy:
            assert list(copy.convert("RGB").get_flattened_data()) == list(
                original.convert("RGB").get_flattened_data()
            )


def test_values_in_file_names_and_unlabeled_images(tmp_path):
    src = tmp_path / "data"
    make_image(src / "named" / "resistor_220ohm_5%.png")
    make_image(src / "named" / "IMG_0001.png")
    conversion = converted(tmp_path, src, {"named": LICENSED})
    assert skips(conversion) == {"named/IMG_0001.png": Reason.NO_TASK}
    (record,) = conversion.records
    assert record.value is not None
    assert (record.value.ohms, record.value.tolerance) == (220, 5)
    assert record.photo_group == "named:220ohm"


def test_extension_follows_the_content(tmp_path):
    src = tmp_path / "data"
    make_image(src / "v" / "4B-10K-T5" / "png_named.jpg", fmt="PNG")
    make_image(src / "v" / "4B-22K-T5" / "x.jpg", fmt="JPEG")
    result = run(tmp_path, src, {"v": LICENSED})
    image_id = result.rows()["v/4B-10K-T5/png_named.jpg"]["image_id"]
    assert (result.out / "full_value" / "images" / f"{image_id}.png").is_file()


# --- Licenses ----------------------------------------------------------------------


def test_unknown_licenses_and_unlisted_sources_are_left_out(tmp_path, value_folders):
    make_image(value_folders / "5-band" / "5B-1K-T1" / "1.jpg", fmt="JPEG")
    make_image(value_folders / "5-band" / "5B-2K-T1" / "1.jpg", fmt="JPEG")
    sources = {"4-band": {"license": "UNKNOWN"}, "gone": LICENSED}
    result = run(tmp_path, value_folders, sources)
    assert result.rows() == {}
    assert sorted(p.name for p in result.out.iterdir()) == [cd.MARKER]
    conversion = converted(tmp_path, value_folders, sources)
    assert [(s.source, s.reason, s.count) for s in conversion.skipped] == [
        ("4-band", Reason.NO_LICENSE, 3),
        ("5-band", Reason.NOT_LISTED, 2),
    ]
    licenses = result.licenses.read_text(encoding="utf-8")
    assert "| `4-band` | UNKNOWN | UNKNOWN | UNKNOWN | no: license UNKNOWN |" in (
        licenses
    )
    assert "| `5-band` | UNKNOWN | UNKNOWN | UNKNOWN | no: not in `configs/" in (
        licenses
    )
    assert "| `gone` | Test photos | Test Author | CC BY 4.0 | no: not in the" in (
        licenses
    )


def test_licenses_list_required_credit_and_missing_author(tmp_path, value_folders):
    sources = {"4-band": {**LICENSED, "author": "UNKNOWN", "url": None}}
    result = run(tmp_path, value_folders, sources)
    licenses = result.licenses.read_text(encoding="utf-8")
    assert "| `4-band` | Test photos | UNKNOWN | CC BY 4.0 | yes |" in licenses
    assert "- Required credit: Credit Test Author." in licenses
    assert "- To do: author and url UNKNOWN." in licenses
    assert result.rows()["4-band/4B-1R-T5/1.jpg"]["author"] == "UNKNOWN"


# --- Problems ----------------------------------------------------------------------


def test_label_problems_skip_the_image(tmp_path):
    src = tmp_path / "data"
    for name in ("size.png", "outside.png", "unknown.png", "clipped.png"):
        make_image(src / "c" / name, (100, 50))
    coco(
        src / "c" / "labels.json",
        [
            (0, "size.png", 99, 50),
            (1, "outside.png", 100, 50),
            (2, "unknown.png", 100, 50),
            (3, "clipped.png", 100, 50),
        ],
        [
            (0, 0, {"bbox": [1, 1, 5, 5]}),
            (1, 0, {"bbox": [200, 0, 10, 10]}),
            (2, 7, {"bbox": [1, 1, 5, 5]}),
            (3, 0, {"bbox": [-5, -5, 20, 20]}),
        ],
        ["resistor"],
    )
    make_image(src / "y" / "images" / "short.png")
    write(src / "y" / "labels" / "short.txt", "0 0.5 0.5\n")
    make_image(src / "y" / "images" / "id.png")
    write(src / "y" / "labels" / "id.txt", "4 0.5 0.5 0.2 0.2\n")
    write(src / "y" / "classes.txt", "resistor\n")
    sources = {"c": LICENSED, "y": LICENSED}
    conversion = converted(tmp_path, src, sources)
    assert skips(conversion) == {
        "c/size.png": Reason.LABEL_PROBLEM,
        "c/outside.png": Reason.LABEL_PROBLEM,
        "c/unknown.png": Reason.LABEL_PROBLEM,
        "y/images/short.png": Reason.LABEL_PROBLEM,
        "y/images/id.png": Reason.LABEL_PROBLEM,
    }
    details = {str(s.path): s.detail for s in conversion.skipped}
    assert "says 99x50, the image is 100x50" in details["c/size.png"]
    assert "no area inside the 100x50 image" in details["c/outside.png"]
    assert "unknown category id 7" in details["c/unknown.png"]
    assert "class id 4 has no name" in details["y/images/id.png"]
    assert conversion.clipped == 1
    (record,) = conversion.records
    assert record.resistors == (Box(0, 0, 15, 15),)


def test_unmapped_classes_skip_the_image(tmp_path, coco_export):
    sources = {"export": {**LICENSED, "empty_images": "negative"}}
    conversion = converted(tmp_path, coco_export, sources)
    assert skips(conversion) == {"train/capacitor.png": Reason.UNMAPPED}
    assert "`capacitor`" in conversion.skipped[0].detail


def test_identical_files_are_converted_once(tmp_path, value_folders):
    first = value_folders / "4-band" / "4B-4K7-T5" / "1.jpg"
    copy = value_folders / "4-band" / "4B-4K7-T5" / "3.jpg"
    copy.write_bytes(first.read_bytes())
    conversion = converted(tmp_path, value_folders, {"4-band": LICENSED})
    assert skips(conversion) == {"4-band/4B-4K7-T5/3.jpg": Reason.DUPLICATE}
    assert "`4-band/4B-4K7-T5/1.jpg`" in conversion.skipped[0].detail


def test_exif_rotated_images_with_boxes_are_skipped(tmp_path):
    src = tmp_path / "data"
    exif = Image.Exif()
    exif[0x0112] = 6
    make_image(src / "r" / "turned.jpg", (100, 50), fmt="JPEG", exif=exif)
    coco(
        src / "r" / "labels.json",
        [(0, "turned.jpg", 100, 50)],
        [(0, 0, {"bbox": [1, 1, 5, 5]})],
        ["resistor"],
    )
    conversion = converted(tmp_path, src, {"r": LICENSED})
    assert skips(conversion) == {"r/turned.jpg": Reason.EXIF}


def test_unreadable_images_are_skipped(tmp_path, value_folders):
    write(value_folders / "4-band" / "4B-4K7-T5" / "broken.jpg", "not an image")
    conversion = converted(tmp_path, value_folders, {"4-band": LICENSED})
    assert skips(conversion) == {"4-band/4B-4K7-T5/broken.jpg": Reason.UNREADABLE}


def test_report_counts_tasks_and_lists_skips(tmp_path, coco_export):
    sources = {"export": {**COCO_SOURCES["export"], "empty_images": "skip"}}
    result = run(tmp_path, coco_export, sources)
    report = result.report.read_text(encoding="utf-8")
    assert "| detection | `data/canonical/detection/` | 3 | 3 | resistor boxes" in (
        report
    )
    assert "| export | CC BY 4.0 | 4 | 3 | 1 | yes |" in report
    assert "| export | `resistor` | resistor | 2 | 2 |" in report
    assert "| export | `capacitor` | ignore | 1 | 1 |" in report
    assert "- `train/empty.png`: labelled with no objects" in report
    assert "Detection negatives (images with no resistor box): 1." in report
    assert "No color crops" in report


# --- Runs: idempotent, dry run, safety --------------------------------------------


def test_reruns_change_nothing_and_stale_files_are_deleted(
    tmp_path, yolo_source, value_folders
):
    for path in value_folders.rglob("*"):
        if path.is_file():
            target = yolo_source / path.relative_to(value_folders)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    sources = {"bands": LICENSED, "4-band": LICENSED}
    first = run(tmp_path, yolo_source, sources)
    before = snapshot(first.root)
    again = run(tmp_path, yolo_source, sources)
    assert again.code == 0
    assert snapshot(again.root) == before  # same bytes, not even rewritten

    run(tmp_path, yolo_source, {"4-band": LICENSED})
    assert not (first.out / "colors").exists()  # emptied folders are removed
    assert not (first.out / "band").exists()
    assert sorted(p.name for p in first.out.iterdir()) == [cd.MARKER, "full_value"]


def test_dry_run_writes_nothing(tmp_path, yolo_source, capsys):
    result = run(tmp_path, yolo_source, {"bands": LICENSED}, "--dry-run")
    assert result.code == 0
    assert not result.root.exists()
    printed = capsys.readouterr().out
    assert "Dry run: nothing written. Converted 1 of 1 images." in printed
    # Marker, 2 x (image, label) + classes.txt for detection and band,
    # 2 crops, then manifest, report and licenses.
    assert "create 12, update 0, delete 0, unchanged 0" in printed


def test_dry_run_after_a_run_lists_deletions(tmp_path, yolo_source, capsys):
    run(tmp_path, yolo_source, {"bands": LICENSED})
    (yolo_source / "bands" / "labels" / "c.txt").write_text("0 0.5 0.5 1 1\n")
    before = snapshot(tmp_path / "repo")
    capsys.readouterr()
    run(tmp_path, yolo_source, {"bands": LICENSED}, "--dry-run")
    assert snapshot(tmp_path / "repo") == before
    lines = capsys.readouterr().out.splitlines()
    # Band image, label and classes.txt, and both crops go; the manifest and
    # report change; marker, detection files and licenses stay.
    assert "create 0, update 2, delete 5, unchanged 5" in lines[1]
    deleted = " ".join(line for line in lines if line.strip().startswith("delete"))
    for folder in ("band/images/", "band/labels/", "colors/red/", "colors/blue/"):
        assert f"canonical/{folder}" in deleted
    updated = " ".join(line for line in lines if line.strip().startswith("update"))
    assert "manifest.csv" in updated and "conversion_summary.md" in updated


def test_the_source_folder_is_never_changed(tmp_path, coco_export):
    before = snapshot(coco_export)
    run(tmp_path, coco_export, COCO_SOURCES)
    assert snapshot(coco_export) == before


def test_refuses_a_foreign_output_folder(tmp_path, yolo_source):
    stray = write(tmp_path / "repo" / "canonical" / "notes.txt", "mine")
    with pytest.raises(SystemExit) as exit_info:
        run(tmp_path, yolo_source, {"bands": LICENSED})
    assert exit_info.value.code == 2
    assert stray.read_text() == "mine"


def test_refuses_an_output_folder_that_is_a_file(tmp_path, yolo_source):
    write(tmp_path / "repo" / "canonical", "a file")
    with pytest.raises(SystemExit) as exit_info:
        run(tmp_path, yolo_source, {"bands": LICENSED})
    assert exit_info.value.code == 2


@pytest.mark.parametrize("where", ["--out", "--manifest", "--report", "--licenses"])
def test_refuses_outputs_inside_the_source(tmp_path, yolo_source, where):
    config = write_map(tmp_path / "map.yaml", {"bands": LICENSED})
    with pytest.raises(SystemExit) as exit_info:
        cd.main(
            [
                "--src",
                str(yolo_source),
                "--config",
                str(config),
                where,
                str(yolo_source / "out"),
            ]
        )
    assert exit_info.value.code == 2


def test_refuses_a_source_inside_the_output(tmp_path, yolo_source):
    config = write_map(tmp_path / "map.yaml", {"bands": LICENSED})
    with pytest.raises(SystemExit) as exit_info:
        cd.main(
            ["--src", str(yolo_source), "--config", str(config), "--out", str(tmp_path)]
        )
    assert exit_info.value.code == 2


def test_refuses_text_outputs_inside_the_output(tmp_path, yolo_source):
    config = write_map(tmp_path / "map.yaml", {"bands": LICENSED})
    out = tmp_path / "canonical"
    with pytest.raises(SystemExit) as exit_info:
        cd.main(
            [
                "--src",
                str(yolo_source),
                "--config",
                str(config),
                "--out",
                str(out),
                "--manifest",
                str(out / "manifest.csv"),
            ]
        )
    assert exit_info.value.code == 2


def test_source_from_the_environment(tmp_path, yolo_source, monkeypatch):
    monkeypatch.setenv(cd.ENV_SRC, str(yolo_source))
    config = write_map(tmp_path / "map.yaml", {"bands": LICENSED})
    out = tmp_path / "repo"
    code = cd.main(
        [
            "--config",
            str(config),
            "--out",
            str(out / "canonical"),
            "--manifest",
            str(out / "m.csv"),
            "--report",
            str(out / "r.md"),
            "--licenses",
            str(out / "l.md"),
        ]
    )
    assert code == 0
    assert (out / "m.csv").is_file()


@pytest.mark.parametrize("args", [[], ["--src", "missing-folder"]])
def test_needs_a_source_folder(tmp_path, monkeypatch, args):
    monkeypatch.delenv(cd.ENV_SRC, raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        cd.main(args)
    assert exit_info.value.code == 2


def test_bad_label_map_is_a_usage_error(tmp_path, yolo_source):
    config = write(tmp_path / "map.yaml", "classes: {a: b}")
    with pytest.raises(SystemExit) as exit_info:
        cd.main(["--src", str(yolo_source), "--config", str(config)])
    assert exit_info.value.code == 2


def test_photo_groups():
    labels = cd.SourceLabels()
    inside = PurePosixPath("train/x.jpg")
    assert cd.photo_group("s", inside, labels, "x") == "s:train/x"
    labels.original = "folder\\photo_3.jpg"
    assert cd.photo_group("s", inside, labels, "x") == "s:photo_3"


def test_band_colors_need_tolerance_band_count_and_showable_value():
    label = cd.parse_value_label
    assert cd.band_colors(label("4B-4K7-T5")) == tuple(
        cd.Color(c) for c in ("yellow", "violet", "red", "gold")
    )
    assert cd.band_colors(label("4K7")) is None
    assert cd.band_colors(label("6B-4K7-T1")) is None  # 6 bands need a tempco
    assert cd.band_colors(None) is None


def test_slug_and_decimal_text():
    assert cd.slug("Datasets") == "datasets"
    assert cd.slug("My data (v2)") == "my-data-v2"
    assert cd.slug("***") == "source"
    assert cd.decimal_text(cd.Decimal("4700.0")) == "4700"
    assert cd.decimal_text(cd.Decimal("0.470")) == "0.47"


def test_outputs_are_files_with_lf_endings(tmp_path, value_folders):
    result = run(tmp_path, value_folders, {"4-band": LICENSED})
    for path in (result.manifest, result.report, result.licenses):
        assert b"\r\n" not in path.read_bytes()
    assert os.path.isfile(result.out / cd.MARKER)
