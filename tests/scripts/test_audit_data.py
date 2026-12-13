"""Tests for scripts/audit_data.py on tiny fixture folders in a tmp dir."""

import csv
import hashlib
import itertools
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path, PurePosixPath

import pytest
from PIL import Image

import audit_data as ad
from audit_data import AnnotationType, Issue, LabelFormat, ValueLabel

_shades = itertools.count(1)


def make_image(path: Path, size=(8, 6), fmt="JPEG", exif=None) -> Path:
    """Save a small image in its own color, so no two fixtures are identical."""
    n = next(_shades)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, (n * 37 % 256, n * 91 % 256, n * 53 % 256))
    if exif is None:
        image.save(path, format=fmt)
    else:
        image.save(path, format=fmt, exif=exif)
    return path


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_json(path: Path, data: object) -> Path:
    return write(path, json.dumps(data))


def source_named(audit: ad.Audit, name: str) -> ad.SourceAudit:
    return next(source for source in audit.sources if source.name == name)


def image(source: ad.SourceAudit, path: str) -> ad.ImageInfo:
    return next(info for info in source.images if info.path == PurePosixPath(path))


def issues(source: ad.SourceAudit) -> Counter[Issue]:
    return Counter(problem.issue for problem in source.problems)


def details(source: ad.SourceAudit, issue: Issue) -> str:
    return "\n".join(p.detail for p in source.problems if p.issue is issue)


# --- Names ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("token", "ohms"),
    [
        ("4K7", "4700"),
        ("4k7", "4700"),
        ("1R2", "1.2"),
        ("10R", "10"),
        ("100K", "100000"),
        ("2M2", "2200000"),
        ("1G", "1000000000"),
        ("220ohm", "220"),
        ("4.7kOhms", "4700"),
        ("10Ω", "10"),
        ("4.7k", "4700"),
    ],
)
def test_parse_ohms_reads_value_tokens(token, ohms):
    assert ad.parse_ohms(token) == Decimal(ohms)


@pytest.mark.parametrize(
    "token", ["4B", "T5", "220", "4.7", "2m2", "R47", "abc", "", "jpg.rf.2b63"]
)
def test_parse_ohms_ignores_other_tokens(token):
    assert ad.parse_ohms(token) is None


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("4B-4K7-T5", ValueLabel(Decimal(4700), Decimal(5), 4)),
        ("5B-1K-T1-3", ValueLabel(Decimal(1000), Decimal(1), 5)),
        ("resistor_220ohm_5%", ValueLabel(Decimal(220), Decimal(5), None)),
        ("4K7", ValueLabel(Decimal(4700))),
        ("LINE_ALBUM_-_240526_20", None),
        ("227493_0_jpg.rf.2b6327f8ca798ff0d82f4a496dbbc0a5", None),
        ("IMG_0001", None),
        ("0R", None),
    ],
)
def test_parse_value_label(text, label):
    assert ad.parse_value_label(text) == label


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("4B-4K7-T5", []),
        ("5B-9K1-T1", []),  # E24 value at ±1%: accepted, as in the decoder prior
        ("4B-23R-T5", [Issue.NONSTANDARD_VALUE]),
        ("23R", [Issue.NONSTANDARD_VALUE]),  # no tolerance: any E series
        ("3B-4K7-T5", [Issue.BAD_VALUE_LABEL]),  # 3 bands are always ±20%
        ("4B-4K75-T1", [Issue.BAD_VALUE_LABEL]),  # 3 digits need 5 bands
        ("4B-4K7-T0", [Issue.BAD_VALUE_LABEL]),
    ],
)
def test_value_problems(name, expected):
    label = ad.parse_value_label(name)
    assert label is not None
    assert [issue for issue, _ in ad.value_problems(label, name)] == expected


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["red", "Red"], "one name written differently: `Red`, `red`"),
        (["gray"], "`gray` is another name for `grey`"),
        (["purple"], "`purple` is another name for `violet`"),
        (["yelow"], "`yelow` looks like a misspelling of `yellow`"),
        (["0", "1"], "`0` is only a number"),
        (["resistor", "resistr"], "`resistor` and `resistr` look alike"),
        ([" red"], "` red` has spaces at the start or end"),
    ],
)
def test_class_name_problems(names, expected):
    assert any(expected in problem for problem in ad.class_name_problems(names))


def test_class_name_problems_accepts_clean_names():
    names = ["red", "grey", "4B-10K-T5", "4B-100K-T5", "resistor", "capacitor"]
    assert ad.class_name_problems(names) == []


@pytest.mark.parametrize(
    ("path", "source", "folder", "split"),
    [
        ("4-band/4B-1K-T5/a.jpg", "4-band", "4-band", ""),
        ("train/a.jpg", "Data", ".", "train"),
        ("images/val/a.jpg", "Data", ".", "valid"),
        ("roboflow/test/a.jpg", "roboflow", "roboflow", "test"),
        ("a.jpg", "Data", ".", ""),
    ],
)
def test_source_and_split(path, source, folder, split):
    relative = PurePosixPath(path)
    assert ad.source_of(relative, "Data") == (source, PurePosixPath(folder))
    assert ad.split_of(relative) == split


# --- Format detectors -------------------------------------------------------------

CATEGORIES = [
    {"id": 0, "name": "parts", "supercategory": "none"},
    {"id": 1, "name": "resistor", "supercategory": "parts"},
]


def test_coco_export_with_splits(tmp_path):
    src = tmp_path / "src"
    make_image(src / "train" / "a.jpg", (40, 30))
    make_image(src / "train" / "b.jpg")
    make_image(src / "train" / "c.jpg")  # not in the JSON
    make_image(src / "valid" / "d.jpg")
    write_json(
        src / "train" / "_annotations.coco.json",
        {
            "categories": CATEGORIES,
            "images": [
                {"id": 0, "file_name": "a.jpg", "width": 40, "height": 30,
                 "extra": {"name": "photo1.jpg"}},
                {"id": 1, "file_name": "b.jpg", "width": 8, "height": 6},
                {"id": 2, "file_name": "gone.jpg", "width": 8, "height": 6},
            ],
            "annotations": [
                {"id": 1, "image_id": 0, "category_id": 1, "bbox": [1, 1, 10, 10],
                 "segmentation": []},
                {"id": 2, "image_id": 0, "category_id": 1, "bbox": [1, 1, 10, 10],
                 "segmentation": [[1, 1, 11, 1, 11, 11]]},
                {"id": 3, "image_id": 0, "category_id": 1, "bbox": [35, 1, 10, 10]},
            ],
        },
    )  # fmt: skip
    write_json(
        src / "valid" / "_annotations.coco.json",
        {
            "categories": CATEGORIES,
            "images": [
                {"id": 0, "file_name": "d.jpg", "width": 8, "height": 9,
                 "extra": {"name": "photo1.jpg"}},
            ],
            "annotations": [
                {"id": 1, "image_id": 0, "category_id": 1, "bbox": [0, 0, 4, 4]},
            ],
        },
    )  # fmt: skip

    audit = ad.audit_folder(src)

    assert [source.name for source in audit.sources] == ["src"]
    source = audit.sources[0]
    a = image(source, "train/a.jpg")
    assert (a.label_format, a.label_file, a.split) == (
        LabelFormat.COCO,
        "train/_annotations.coco.json",
        "train",
    )
    assert image(source, "valid/d.jpg").split == "valid"
    assert image(source, "train/c.jpg").label_format is LabelFormat.UNLABELED
    assert source.classes == {"resistor": 4, "parts": 0}
    assert (source.objects, source.boxed, source.outlined) == (4, 4, 1)
    assert source.annotation_types == {
        AnnotationType.DETECTION,
        AnnotationType.SEGMENTATION,
    }
    assert issues(source) == {
        Issue.MISSING_LABEL: 1,  # c.jpg
        Issue.MISSING_IMAGE: 1,  # gone.jpg
        Issue.NO_OBJECTS: 1,  # b.jpg
        Issue.BAD_ANNOTATION: 1,  # box 35..45 in a 40 px wide image
        Issue.SIZE_MISMATCH: 1,  # d.jpg is 8x6, not 8x9
        Issue.MIXED_SHAPES: 1,
        Issue.UNUSED_CLASS: 2,  # "parts" in each JSON
        Issue.REPEATED_ORIGINAL: 1,  # photo1.jpg in train and valid
    }
    assert "Roboflow adds the project name" in details(source, Issue.UNUSED_CLASS)
    assert "is in train, valid" in details(source, Issue.REPEATED_ORIGINAL)


def test_pascal_voc(tmp_path):
    src = tmp_path / "src"
    box = "<bndbox><xmin>1</xmin><ymin>1</ymin><xmax>5</xmax><ymax>5</ymax></bndbox>"
    make_image(src / "voc" / "JPEGImages" / "x.jpg", (20, 10))
    make_image(src / "voc" / "JPEGImages" / "y.jpg", (20, 10))
    write(
        src / "voc" / "Annotations" / "x.xml",
        "<annotation><size><width>20</width><height>10</height></size>"
        f"<object><name>Resistor</name>{box}</object>"
        f"<object><name>resistor</name>{box}</object></annotation>",
    )
    write(
        src / "voc" / "Annotations" / "y.xml",
        "<annotation><size><width>99</width><height>99</height></size>"
        "<object><name>resistor</name></object></annotation>",
    )
    write(src / "voc" / "Annotations" / "z.xml", "<annotation></annotation>")
    write(src / "voc" / "notes.xml", "<notes/>")

    source = source_named(ad.audit_folder(src), "voc")

    x = image(source, "voc/JPEGImages/x.jpg")
    assert (x.label_format, x.label_file) == (
        LabelFormat.VOC,
        "voc/Annotations/x.xml",
    )
    assert source.classes == {"Resistor": 1, "resistor": 2}
    assert source.annotation_types == {AnnotationType.DETECTION}
    assert issues(source) == {
        Issue.SIZE_MISMATCH: 1,  # y.xml says 99x99
        Issue.BAD_ANNOTATION: 1,  # y.xml object without a box
        Issue.MISSING_IMAGE: 1,  # z.xml
        Issue.SUSPICIOUS_CLASS: 1,  # Resistor vs resistor
    }
    assert any("notes.xml" in note for note in source.notes)


def test_yolo_with_data_yaml(tmp_path):
    src = tmp_path / "src"
    write(src / "yolo" / "data.yaml", "names:\n  0: resistor\n  1: band\nnc: 2\n")
    for name in "abcd":
        make_image(src / "yolo" / "images" / "train" / f"{name}.jpg")
    labels = src / "yolo" / "labels" / "train"
    write(labels / "a.txt", "0 0.5 0.5 0.2 0.1\n1 0.1 0.1 0.2 0.1 0.2 0.2\n")
    write(labels / "b.txt", "")  # a background image
    write(
        labels / "c.txt",
        "0 0.5 0.5\n"  # too few values
        "5 0.5 0.5 0.1 0.1\n"  # class 5 of 2
        "0 1.5 0.5 0.1 0.1\n"  # outside 0..1
        "0 0.5 0.5 0 0.1\n"  # no width
        "x 0.5 0.5 0.1 0.1\n",  # not a number
    )
    write(labels / "orphan.txt", "0 0.5 0.5 0.1 0.1\n")  # d.jpg has no label
    write(src / "yolo" / "README.txt", "Exported by a labelling tool.\n")

    source = source_named(ad.audit_folder(src), "yolo")

    a = image(source, "yolo/images/train/a.jpg")
    assert (a.label_format, a.label_file, a.split) == (
        LabelFormat.YOLO,
        "yolo/labels/train/a.txt",
        "train",
    )
    assert source.classes == {"resistor": 1, "band": 1}
    assert (source.objects, source.boxed, source.outlined) == (2, 1, 1)
    assert source.annotation_types == {
        AnnotationType.DETECTION,
        AnnotationType.SEGMENTATION,
    }
    assert issues(source) == {
        Issue.NO_OBJECTS: 1,  # b.txt
        Issue.BAD_ANNOTATION: 5,  # every line of c.txt
        Issue.MISSING_LABEL: 1,  # d.jpg
        Issue.MISSING_IMAGE: 1,  # orphan.txt
        Issue.MIXED_SHAPES: 1,
    }
    assert any("YOLO class names (2)" in note for note in source.notes)
    assert any("README.txt" in note for note in source.notes)


def test_yolo_class_names_are_checked(tmp_path):
    src = tmp_path / "src"
    make_image(src / "listed" / "a.jpg")
    write(src / "listed" / "a.txt", "0 0.5 0.5 0.1 0.1\n")
    write(src / "listed" / "data.yaml", "names: [resistor]\nnc: 2\n")
    make_image(src / "unnamed" / "a.jpg")
    write(src / "unnamed" / "a.txt", "0 0.5 0.5 0.1 0.1\n")
    make_image(src / "darknet" / "a.jpg")
    write(src / "darknet" / "a.txt", "1 0.5 0.5 0.1 0.1\n")
    write(src / "darknet" / "classes.txt", "resistor\ncapacitor\n")

    audit = ad.audit_folder(src)

    listed = source_named(audit, "listed")
    assert listed.classes == {"resistor": 1}
    assert "says nc: 2 but lists 1 names" in details(listed, Issue.SUSPICIOUS_CLASS)
    unnamed = source_named(audit, "unnamed")
    assert unnamed.classes == {"0": 1}
    assert "is only a number" in details(unnamed, Issue.SUSPICIOUS_CLASS)
    assert source_named(audit, "darknet").classes == {"capacitor": 1}


def test_folder_per_class_values_and_lookup_table(tmp_path):
    src = tmp_path / "src"
    for folder in ("4B-4K7-T5", "4B-23R-T5"):
        for i in (1, 2):
            make_image(src / "4-band" / folder / f"{folder}-{i}.jpg")
    make_image(src / "4-band" / "4B-4K7-T5" / "4B-1K-T5-3.jpg")  # wrong folder
    write_json(
        src / "4-band" / "4-band.json",
        {
            "4700": ["yellow", "violet", "red", "gold"],
            "23": ["red", "orange", "black", "gold"],
            "1": ["black", "brown", "black", "gold"],
            "10": ["brown", "black", "black", "gold"],
        },
    )

    source = source_named(ad.audit_folder(src), "4-band")

    assert {info.label_format for info in source.images} == {LabelFormat.FOLDER}
    assert source.classes == {"4B-4K7-T5": 3, "4B-23R-T5": 2}
    assert source.annotation_types == {AnnotationType.FULL_VALUE}
    assert issues(source) == {
        Issue.NONSTANDARD_VALUE: 2,  # folder 4B-23R-T5 and row 23
        Issue.BAD_VALUE_LABEL: 1,  # 4B-1K-T5-3.jpg in the 4.7k folder
        Issue.BAD_LOOKUP_ROW: 3,  # row 1 is invalid; rows 1 and 10 lack folders
    }
    assert "cannot be black" in details(source, Issue.BAD_LOOKUP_ROW)
    assert any("lookup table, 4 rows" in note for note in source.notes)


def test_lookup_table_must_match_its_key_and_folder(tmp_path):
    src = tmp_path / "src"
    for folder in ("5B-1K-T1", "5B-2K2-T1"):
        make_image(src / "5-band" / folder / "1.jpg")
    write_json(
        src / "5-band" / "5-band.json",
        {
            "1000": ["brown", "black", "black", "brown", "red"],  # ±2%, not ±1%
            "2200": ["red", "red", "black", "red", "brown"],  # 22 kΩ, not 2.2 kΩ
        },
    )

    source = source_named(ad.audit_folder(src), "5-band")

    found = details(source, Issue.BAD_LOOKUP_ROW)
    assert "folder `5B-1K-T1` says 1 kΩ ±1%" in found
    assert "decodes to 22 kΩ" in found


def test_folder_per_class_colors(tmp_path):
    src = tmp_path / "src"
    for folder in ("red", "gray", "yelow"):
        make_image(src / "bands" / "train" / folder / "1.jpg")

    source = source_named(ad.audit_folder(src), "bands")

    assert {info.label_format for info in source.images} == {LabelFormat.FOLDER}
    assert source.annotation_types == {
        AnnotationType.BAND_COLOR,
        AnnotationType.IMAGE_CLASS,  # "yelow" is not a color
    }
    found = details(source, Issue.SUSPICIOUS_CLASS)
    assert "another name for `grey`" in found
    assert "misspelling of `yellow`" in found


def test_filename_encoded_values_and_unlabeled_images(tmp_path):
    src = tmp_path / "src"
    for name in ("4K7_01", "220R_02", "23R_03"):
        make_image(src / "loose" / f"{name}.jpg")
    make_image(src / "photos" / "IMG_0001.jpg")
    # A lone subfolder is a session or date, not a class: classes need siblings.
    make_image(src / "photos" / "2024-05-26" / "IMG_0002.jpg")

    audit = ad.audit_folder(src)

    loose = source_named(audit, "loose")
    assert {info.label_format for info in loose.images} == {LabelFormat.FILENAME}
    assert loose.classes == {"4.7 kΩ": 1, "220 Ω": 1, "23 Ω": 1}
    assert loose.annotation_types == {AnnotationType.FULL_VALUE}
    assert issues(loose) == {Issue.NONSTANDARD_VALUE: 1}
    photos = source_named(audit, "photos")
    assert {info.label_format for info in photos.images} == {LabelFormat.UNLABELED}
    assert photos.annotation_types == {AnnotationType.NONE}
    assert photos.problems == []  # nothing is labelled, so no label is missing


def test_mixed_label_formats(tmp_path):
    src = tmp_path / "src"
    for name in "abc":
        make_image(src / "mixed" / f"{name}.jpg")
    write(src / "mixed" / "a.txt", "0 0.5 0.5 0.1 0.1\n")
    write(src / "mixed" / "c.txt", "0 0.5 0.5 0.1 0.1\n")
    write_json(
        src / "mixed" / "coco.json",
        {
            "categories": [{"id": 0, "name": "resistor"}],
            "images": [
                {"id": 0, "file_name": "b.jpg", "width": 8, "height": 6},
                {"id": 1, "file_name": "c.jpg", "width": 8, "height": 6},
            ],
            "annotations": [
                {"id": 1, "image_id": 0, "category_id": 0, "bbox": [0, 0, 2, 2]},
                {"id": 2, "image_id": 1, "category_id": 0, "bbox": [0, 0, 2, 2]},
            ],
        },
    )

    source = source_named(ad.audit_folder(src), "mixed")

    assert image(source, "mixed/c.jpg").label_format is LabelFormat.COCO
    found = details(source, Issue.MIXED_FORMATS)
    assert "`mixed/c.jpg` has labels in COCO json and YOLO txt" in found
    assert "COCO json (2 images), YOLO txt (1 images)" in found


def test_image_problems_and_skipped_files(tmp_path):
    src = tmp_path / "src"
    full = src / "a" / "full.jpg"
    full.parent.mkdir(parents=True)
    Image.radial_gradient("L").convert("RGB").save(full)
    data = full.read_bytes()
    (src / "a" / "cut.jpg").write_bytes(data[: len(data) // 2])
    (src / "a" / "garbage.jpg").write_bytes(b"not an image")
    make_image(src / "a" / "png.jpg", fmt="PNG")
    exif = Image.Exif()
    exif[ad.ORIENTATION_TAG] = 6
    make_image(src / "a" / "rotated.jpg", exif=exif)
    (src / "b").mkdir()
    (src / "b" / "copy.jpg").write_bytes(data)
    (src / "a" / ".DS_Store").write_bytes(b"\0")
    (src / "a" / "._full.jpg").write_bytes(b"\0")
    (src / "a" / "Thumbs.db").write_bytes(b"\0")
    make_image(src / "__MACOSX" / "a" / "full.jpg")

    audit = ad.audit_folder(src)

    a = source_named(audit, "a")
    assert issues(a) == {
        Issue.UNREADABLE_IMAGE: 2,  # cut.jpg, garbage.jpg
        Issue.WRONG_EXTENSION: 1,  # png.jpg
        Issue.EXIF_ROTATION: 1,  # rotated.jpg
        Issue.SKIPPED: 3,  # .DS_Store, ._full.jpg, Thumbs.db
    }
    assert "truncated" in details(a, Issue.UNREADABLE_IMAGE)
    assert image(a, "a/rotated.jpg").exif_orientation == 6
    assert [p.issue for p in audit.problems] == [Issue.SKIPPED, Issue.DUPLICATE]
    assert "`a/full.jpg`, `b/copy.jpg`" in audit.problems[1].detail
    paths = {str(info.path) for source in audit.sources for info in source.images}
    assert "__MACOSX/a/full.jpg" not in paths


# --- Command line and outputs -------------------------------------------------------


def snapshot(folder: Path) -> dict[str, tuple[str, int]]:
    """Every entry under a folder, with a hash and modification time per file."""
    return {
        str(path.relative_to(folder)): (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "",
            path.stat().st_mtime_ns,
        )
        for path in sorted(folder.rglob("*"))
    }


def test_main_writes_outputs_and_never_changes_the_source(tmp_path, capsys):
    src = tmp_path / "Datasets"
    make_image(src / "4-band" / "4B-4K7-T5" / "1.jpg", (12, 10))
    make_image(src / "4-band" / "4B-23R-T5" / "1.jpg")
    make_image(src / "train" / "a.jpg")
    write_json(
        src / "train" / "_annotations.coco.json",
        {
            "categories": CATEGORIES,
            "images": [{"id": 0, "file_name": "a.jpg", "width": 8, "height": 6}],
            "annotations": [],
        },
    )
    before = snapshot(src)
    manifest = tmp_path / "out" / "manifest_raw.csv"
    report = tmp_path / "out" / "data_audit.md"

    code = ad.main(
        ["--src", str(src), "--manifest", str(manifest), "--report", str(report)]
    )

    assert code == 0
    assert snapshot(src) == before
    with manifest.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert tuple(rows[0]) == ad.MANIFEST_COLUMNS
    assert [(r["path"], r["source"], r["split"]) for r in rows] == [
        ("4-band/4B-23R-T5/1.jpg", "4-band", ""),
        ("4-band/4B-4K7-T5/1.jpg", "4-band", ""),
        ("train/a.jpg", "Datasets", "train"),
    ]
    first = rows[1]
    assert (first["width"], first["height"], first["label_format"]) == (
        "12",
        "10",
        "folder-per-class",
    )
    assert rows[2]["label_file"] == "train/_annotations.coco.json"
    assert len(rows[2]["sha256"]) == 64
    text = report.read_text(encoding="utf-8")
    for heading in ("# Data audit", "## Summary", "## 4-band", "## Datasets"):
        assert f"\n{heading}\n" in f"\n{text}"
    assert "| 4-band | 2 | - | folder-per-class | full value | 2 | 1 |" in text
    assert "## Problems found" in text
    assert "23 Ω ±5%, 4 bands" in text
    assert "Audited 3 images in 2 source datasets" in capsys.readouterr().out


def test_report_without_problems(tmp_path):
    src = tmp_path / "src"
    make_image(src / "photos" / "IMG_0001.jpg")

    text = ad.render_report(ad.audit_folder(src))

    assert "None found." in text
    assert "| photos | 1 | - | unlabeled | none | 0 | 0 |" in text


def test_main_reads_the_folder_from_the_environment(tmp_path, monkeypatch):
    src = tmp_path / "src"
    make_image(src / "photos" / "IMG_0001.jpg")
    monkeypatch.setenv(ad.ENV_SRC, str(src))
    report = tmp_path / "report.md"

    ad.main(["--manifest", str(tmp_path / "m.csv"), "--report", str(report)])

    assert "| photos | 1 |" in report.read_text(encoding="utf-8")


def test_main_needs_a_folder(monkeypatch, capsys):
    monkeypatch.delenv(ad.ENV_SRC, raising=False)

    with pytest.raises(SystemExit) as exit_info:
        ad.main([])

    assert exit_info.value.code == 2
    assert ad.ENV_SRC in capsys.readouterr().err


def test_main_never_writes_inside_the_source(tmp_path, capsys):
    src = tmp_path / "src"
    make_image(src / "photos" / "IMG_0001.jpg")
    before = snapshot(src)

    with pytest.raises(SystemExit) as exit_info:
        ad.main(["--src", str(src), "--report", str(src / "report.md")])

    assert exit_info.value.code == 2
    assert "never writes there" in capsys.readouterr().err
    assert snapshot(src) == before
