"""Tests for scripts/validate_real_world.py: names, labels, images, training."""

import csv
import hashlib
import io
import random
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import dedupe_and_split as ds
import validate_real_world as vrw
from ohmsight import splits as frozen_splits

ROWS = [
    ("rw_4K7_5_day_phone_01.jpg", "4700", "5", "4", "day", "phone", "white-paper"),
    ("rw_4K7_5_warm_webcam_01.jpg", "4700", "5", "4", "warm", "webcam", "wood"),
    ("rw_10K_1_cool_phone_01.jpg", "10000", "1", "5", "cool", "phone", "cutting-mat"),
    ("rw_0R47_5_day_webcam_01.jpg", "0.47", "5", "4", "day", "webcam", "white-paper"),
]


def blocky(seed: int, size=(96, 64)) -> Image.Image:
    """Return an image of random color blocks; each seed gives a new picture."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return Image.fromarray(small).resize(size, Image.Resampling.NEAREST)


def far(n: int) -> int:
    """Return a random 64-bit hash, about 32 bits from any photo's."""
    return random.Random(n).getrandbits(64)


def row_of(values) -> dict[str, str]:
    return dict(zip(vrw.COLUMNS, values, strict=True))


class RealWorld:
    """A tiny real-world folder, plus the manifest and splits it is checked with."""

    def __init__(self, root: Path) -> None:
        self.folder = root / "real_world"
        self.manifest = root / "manifest.csv"
        self.splits = root / "splits"
        self.folder.mkdir()
        self.rows = [row_of(values) for values in ROWS]
        # (image id, split, original path, sha256, pHash)
        self.training = [
            ["train-1", ds.TRAIN, "src/a.jpg", "sha-a", far(1)],
            ["val-1", ds.VAL, "src/b.jpg", "sha-b", far(2)],
            ["test-1", ds.TEST, "src/c.jpg", "sha-c", far(3)],
        ]

    def photo(self, name: str, seed: int) -> Path:
        path = self.folder / name
        blocky(seed).save(path, format="JPEG", quality=90)
        return path

    def sha256(self, name: str) -> str:
        return hashlib.sha256((self.folder / name).read_bytes()).hexdigest()

    def write(self) -> None:
        with (self.folder / vrw.LABELS_FILE).open(
            "w", encoding="utf-8", newline=""
        ) as f:
            writer = csv.DictWriter(f, vrw.COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.rows)
        columns = [*ds.MANIFEST_COLUMNS, *ds.SPLIT_COLUMNS]
        with self.manifest.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, columns, restval="", lineterminator="\n")
            writer.writeheader()
            for image_id, split, path, sha, phash in self.training:
                writer.writerow(
                    {
                        "image_id": image_id,
                        "original_path": path,
                        "sha256": sha,
                        "phash": f"{phash:016x}",
                        "split": split,
                    }
                )
        self.splits.mkdir(exist_ok=True)
        for split in ds.SPLIT_NAMES:
            ids = [image_id for image_id, s, *_ in self.training if s == split]
            (self.splits / f"{split}.txt").write_text(
                "".join(f"{i}\n" for i in ids), encoding="utf-8", newline="\n"
            )
        test = (self.splits / "test.txt").read_bytes()
        (self.splits / "test.sha256").write_text(frozen_splits.frozen_line(test))

    def validate(self) -> vrw.Validation:
        self.write()
        return vrw.validate(self.folder, self.manifest, self.splits)

    def run(self, *extra: str) -> int:
        self.write()
        return vrw.main(
            [
                *("--folder", str(self.folder), "--manifest", str(self.manifest)),
                *("--splits", str(self.splits), *extra),
            ]
        )


@pytest.fixture
def real_world(tmp_path) -> RealWorld:
    """Four labelled photos of three resistor values; nothing wrong."""
    data = RealWorld(tmp_path)
    for seed, values in enumerate(ROWS, start=1):
        data.photo(values[0], seed)
    return data


# --- A clean set ------------------------------------------------------------------


def test_a_clean_set_passes_and_prints_its_counts(real_world, capsys):
    assert real_world.run() == 0
    out = capsys.readouterr().out
    assert out.startswith("Real-world test set in ")
    assert ": 4 photos, 4 rows in labels.csv.\n" in out
    assert "ERRORS" not in out and "WARNINGS" not in out
    assert (
        "Training check: passed, none of the 2 train and val images is a real-world"
        " photo.\n" in out
    )
    assert "Usable photos (a valid row and a readable image): 4\n" in out
    assert (
        "Photos per lighting and camera:\n"
        "  lighting     phone    webcam     total\n"
        "  day              1         1         2\n"
        "  warm             0         1         1\n"
        "  cool             1         0         1\n"
        "  total            2         2         4\n"
    ) in out
    assert "Photos per background: cutting-mat 1, white-paper 2, wood 1\n" in out
    assert "Photos per band count: 4-band 3, 5-band 1\n" in out
    assert (
        "Capture guide targets:\n"
        "  NOT MET  at least 100 photos (now 4)\n"
        "  NOT MET  at least 20 different resistor values (now 3)\n"
        "  NOT MET  at least 8 4-band values (now 2)\n"
        "  NOT MET  at least 8 5-band values (now 1)\n"
        "  met      every lighting: day, warm, cool (now 3)\n"
        "  met      both cameras: phone, webcam (now 2)\n"
        "  met      at least 3 backgrounds (now 3)\n"
    ) in out
    assert out.endswith("Result: OK, no errors and 0 warnings.\n")


def test_targets_are_met_by_the_guides_capture_plan():
    backgrounds = ["white-paper", "wood", "cutting-mat"]
    labels = [
        vrw.Label(
            f"rw_{n}.jpg",
            Decimal(10 + n),
            Decimal(5 if band_count == 4 else 1),
            band_count,
            light,
            camera,
            backgrounds[(n + shot) % 3],
        )
        for n, band_count in enumerate([4] * 10 + [5] * 10)
        for shot, (light, camera) in enumerate(
            (light, camera) for light in vrw.LIGHTING for camera in vrw.CAMERAS
        )
    ]
    assert len(labels) == 120
    assert all(met for met, _ in vrw.targets(labels))
    fewer = [label for label in labels if label.ohms != 29]  # one 5-band value less
    assert [text for met, text in vrw.targets(fewer) if not met] == [
        "at least 20 different resistor values (now 19)"
    ]
    fewer = [label for label in labels if label.ohms < 27]  # three less
    assert [text for met, text in vrw.targets(fewer) if not met] == [
        "at least 20 different resistor values (now 17)",
        "at least 8 5-band values (now 7)",
    ]
    no_webcam = [label for label in labels if label.camera == "phone"]
    assert [text for met, text in vrw.targets(no_webcam) if not met] == [
        "at least 100 photos (now 60)",
        "both cameras: phone, webcam (now 1)",
    ]


# --- Labels and names -------------------------------------------------------------


def test_photos_without_a_row_and_rows_without_a_photo(real_world):
    real_world.photo("rw_1K_5_day_phone_01.jpg", 9)
    real_world.rows.append(
        row_of(
            ["rw_2K2_5_cool_webcam_01.jpg", "2200", "5", "4", "cool", "webcam", "wood"]
        )
    )
    found = real_world.validate()
    assert sorted(found.errors) == [
        ("rw_1K_5_day_phone_01.jpg", "no row in labels.csv"),
        ("rw_2K2_5_cool_webcam_01.jpg", "in labels.csv, but there is no such file"),
    ]
    assert (found.photos, found.rows, len(found.usable)) == (5, 5, 4)


DAY_PHONE = vrw.Label("", Decimal(4700), Decimal(5), 4, "day", "phone", "white-paper")
NOT_THE_CONVENTION = [f"the name does not follow {vrw.NAME_HELP}"]


@pytest.mark.parametrize(
    ("name", "problems"),
    [
        ("rw_4K7_5_day_phone_01.jpg", []),
        ("rw_4700R_5_day_phone_99.jpg", []),
        ("IMG_1234.jpg", NOT_THE_CONVENTION),
        ("rw_4.7k_5_day_phone_01.jpg", NOT_THE_CONVENTION),
        ("rw_4k7_5_day_phone_01.jpg", NOT_THE_CONVENTION),  # K is upper case
        ("rw_4K7_5_day_phone_1.jpg", NOT_THE_CONVENTION),
        ("rw_4K7_5_day_phone_01.JPG", NOT_THE_CONVENTION),
        ("rw_4K7_5_day_phone_01.png", NOT_THE_CONVENTION),
        ("rw_47K_5_day_phone_01.jpg", ["the name says 47K but value_ohms is 4700"]),
        (
            "rw_4K7_0p5_day_phone_01.jpg",
            ["the name says 0p5 but tolerance_percent is 5"],
        ),
        (
            "rw_4K7_5_warm_webcam_01.jpg",
            [
                "the name says warm but lighting is day",
                "the name says webcam but camera is phone",
            ],
        ),
    ],
)
def test_name_problems(name, problems):
    assert vrw.name_problems(name, DAY_PHONE) == problems


@pytest.mark.parametrize(
    ("column", "value", "problem"),
    [
        ("value_ohms", "abc", "value_ohms 'abc' is not a number"),
        ("value_ohms", "0", "value_ohms '0' must be a number above 0"),
        ("value_ohms", "-4700", "value_ohms '-4700' must be a number above 0"),
        ("value_ohms", "NaN", "value_ohms 'NaN' must be a number above 0"),
        ("tolerance_percent", "five", "tolerance_percent 'five' is not a number"),
        ("band_count", "7", "band_count '7' must be 3, 4, 5 or 6"),
        ("band_count", "", "band_count '' must be 3, 4, 5 or 6"),
        ("lighting", "sun", "lighting 'sun' must be one of day, warm, cool"),
        ("camera", "dslr", "camera 'dslr' must be one of phone, webcam"),
        (
            "background",
            "White Paper",
            "background 'White Paper' must be lowercase words joined by '-',"
            " such as white-paper",
        ),
    ],
)
def test_invalid_row_values(column, value, problem):
    row = row_of(ROWS[0]) | {column: value}
    assert vrw.parse_row(row) == (None, [problem], [])


def test_a_value_its_bands_cannot_show_is_an_error_and_an_odd_one_a_warning():
    small = row_of(
        ["rw_0R47_2_day_phone_01.jpg", "0.47", "2", "5", "day", "phone", "wood"]
    )
    label, errors, warnings = vrw.parse_row(small)
    assert label is None and warnings == []
    assert errors == [
        "the row (0.47 Ω ±2%, 5 bands) cannot be shown: 0.47 Ω is out of range for"
        " 5 bands: 1 Ω to 999 GΩ"
    ]
    odd = row_of(
        ["rw_4K6_5_day_phone_01.jpg", "4600", "5", "4", "day", "phone", "wood"]
    )
    label, errors, warnings = vrw.parse_row(odd)
    assert label is not None and errors == []
    assert warnings == [
        "the row (4.6 kΩ ±5%, 4 bands) is not in E24 or coarser: check the bands"
        " and the multimeter again"
    ]


def test_a_photo_with_an_invalid_row_is_not_usable(real_world, capsys):
    real_world.rows[0]["lighting"] = "sun"
    found = real_world.validate()
    lighting = "lighting 'sun' must be one of day, warm, cool"
    assert found.errors == [(ROWS[0][0], lighting)]
    assert ROWS[0][0] not in [label.filename for label in found.usable]
    assert len(found.usable) == 3
    assert real_world.run() == 1
    assert f"ERRORS (1)\n  {ROWS[0][0]}: {lighting}\n" in capsys.readouterr().out


def test_paths_inside_the_repository_are_shown_relative_to_it():
    assert vrw._shown(vrw.DEFAULT_REAL_WORLD) == "data/real_world"


def test_repeated_and_nameless_rows_are_errors(real_world):
    real_world.rows += [dict(real_world.rows[0]), dict(real_world.rows[0])]
    real_world.rows.append(row_of(["", *ROWS[0][1:]]))
    found = real_world.validate()
    assert sorted(found.errors) == [
        ("labels.csv", "a row has no filename"),
        ("rw_4K7_5_day_phone_01.jpg", "listed 3 times in labels.csv"),
    ]
    assert len(found.usable) == 3


def test_a_missing_labels_file(real_world):
    real_world.write()
    (real_world.folder / "labels.csv").unlink()
    found = vrw.validate(real_world.folder, real_world.manifest, real_world.splits)
    assert (
        "labels.csv",
        "not found: copy labels.csv.template to labels.csv and add one row per photo",
    ) in found.errors
    assert ("rw_4K7_5_day_phone_01.jpg", "no row in labels.csv") in found.errors
    assert found.usable == []


def test_a_labels_file_without_every_column(real_world):
    real_world.write()
    (real_world.folder / "labels.csv").write_text("filename,value_ohms\n")
    found = vrw.validate(real_world.folder, real_world.manifest, real_world.splits)
    assert (
        "labels.csv",
        "lacks the columns tolerance_percent, band_count, lighting, camera, background",
    ) in found.errors


def test_a_spreadsheet_saved_labels_file_is_read(real_world):
    """A byte order mark, spaces, empty rows and extra columns are fine."""
    real_world.write()
    lines = [",".join([*vrw.COLUMNS, "notes"])]
    lines += [", ".join([*values, "measured 4.69k"]) for values in ROWS]
    lines += [",,,,,,,", ""]
    labels = real_world.folder / "labels.csv"
    labels.write_text("\r\n".join(lines), encoding="utf-8-sig")
    found = vrw.validate(real_world.folder, real_world.manifest, real_world.splits)
    assert (found.errors, found.rows, len(found.usable)) == ([], 4, 4)


def test_a_missing_folder(tmp_path, capsys):
    folder = tmp_path / "nowhere"
    found = vrw.validate(folder, tmp_path / "manifest.csv", tmp_path / "splits")
    assert found.errors == [("", f"{folder} does not exist")]
    assert vrw.main(["--folder", str(folder)]) == 1
    out = capsys.readouterr().out
    assert ": 0 photos, 0 rows in labels.csv.\n" in out
    assert f"  {folder} does not exist\n" in out


# --- Images -----------------------------------------------------------------------


def test_an_unreadable_photo_is_an_error(real_world, capsys):
    path = real_world.folder / ROWS[0][0]
    path.write_bytes(path.read_bytes()[:-200])
    assert real_world.run() == 1
    out = capsys.readouterr().out
    assert f"  {ROWS[0][0]}: cannot be decoded: OSError: image file is truncated" in out
    assert "Usable photos (a valid row and a readable image): 3\n" in out
    assert out.endswith(
        "Result: FAILED, 1 error and 0 warnings. Fix the errors and run again.\n"
    )


def test_exact_duplicates_are_errors_and_near_duplicates_warnings(real_world):
    first, second = ROWS[0][0], ROWS[1][0]
    copy = "rw_4K7_5_day_phone_02.jpg"
    (real_world.folder / copy).write_bytes((real_world.folder / first).read_bytes())
    near = "rw_4K7_5_warm_webcam_02.jpg"
    blocky(2).resize((80, 53)).save(real_world.folder / near, quality=70)
    real_world.rows += [row_of([copy, *ROWS[0][1:]]), row_of([near, *ROWS[1][1:]])]
    found = real_world.validate()
    assert found.errors == [(copy, f"the same file as {first}: delete one of them")]
    [(where, warning)] = found.warnings
    assert where == near
    assert warning.endswith(
        f"bits from {second}, a near duplicate: look at both, and delete one if they"
        " are the same shot"
    )
    assert len(found.usable) == 5


# --- Never trained on -------------------------------------------------------------


def test_a_real_world_photo_in_train_or_val_is_an_error(real_world, capsys):
    real_world.write()
    hashes = {p.name: p.phash for p in ds.real_world_photos(real_world.folder)}
    real_world.training = [
        ["train-1", ds.TRAIN, "src/a.jpg", real_world.sha256(ROWS[0][0]), far(1)],
        ["val-1", ds.VAL, "src/rw_10K_1_cool_phone_01_jpg.rf.5e.jpg", "b", far(2)],
        ["train-2", ds.TRAIN, "src/d.jpg", "sha-d", hashes[ROWS[3][0]] ^ 0b11],
        ["test-1", ds.TEST, "src/c.jpg", real_world.sha256(ROWS[1][0]), far(3)],
    ]
    found = real_world.validate()
    assert sorted(found.errors) == [
        (
            "",
            "REAL-WORLD PHOTO IN TRAINING: train image `train-1` (`src/a.jpg`) is the"
            f" real-world photo `{ROWS[0][0]}`",
        ),
        (
            "",
            "REAL-WORLD PHOTO IN TRAINING: train image `train-2` (`src/d.jpg`) is 2"
            f" bits from the real-world photo `{ROWS[3][0]}`",
        ),
        (
            "",
            "REAL-WORLD PHOTO IN TRAINING: val image `val-1`"
            " (`src/rw_10K_1_cool_phone_01_jpg.rf.5e.jpg`) has a real-world photo's"
            " name (`rw_`)",
        ),
    ]
    assert (found.training_checked, len(found.training_leaks)) == (3, 3)
    assert real_world.run() == 1
    out = capsys.readouterr().out
    assert "  REAL-WORLD PHOTO IN TRAINING: train image `train-1`" in out
    assert (
        "Training check: FAILED, 3 of the 3 train and val images are real-world"
        " photos (see ERRORS).\n" in out
    )
    assert "passed, none of" not in out


def _no_manifest(data: RealWorld) -> None:
    data.manifest.unlink()


def _changed_test_list(data: RealWorld) -> None:
    (data.splits / "test.txt").write_text("test-1\nother\n", encoding="utf-8")


def _not_frozen(data: RealWorld) -> None:
    (data.splits / "test.sha256").unlink()


def _no_val_list(data: RealWorld) -> None:
    (data.splits / "val.txt").unlink()


def _unknown_id(data: RealWorld) -> None:
    with (data.splits / "train.txt").open("a", encoding="utf-8", newline="\n") as f:
        f.write("ghost\n")


def _no_phash(data: RealWorld) -> None:
    text = data.manifest.read_text(encoding="utf-8")
    data.manifest.write_text(text.replace(f"{far(1):016x}", ""), encoding="utf-8")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_no_manifest, "not found: run `make convert` and `make split` first"),
        (_changed_test_list, "cannot read the splits: FROZEN TEST SPLIT CHANGED"),
        (_not_frozen, "cannot read the splits: The test split is not frozen"),
        (_no_val_list, "cannot read the splits: [Errno 2]"),
        (
            _unknown_id,
            "the splits list images that manifest.csv does not have, such as ghost",
        ),
        (_no_phash, "manifest.csv has no pHash for train-1: run `make split`"),
    ],
)
def test_the_training_check_fails_loudly_when_it_cannot_run(
    real_world, capsys, change, message
):
    real_world.write()
    change(real_world)
    found = vrw.validate(real_world.folder, real_world.manifest, real_world.splits)
    [(where, error)] = found.errors
    assert where == "" and error.startswith("TRAINING CHECK NOT RUN: ")
    assert message in error
    assert found.training_checked is None
    out = vrw.render(found, real_world.folder)
    assert "Training check:" not in out and "Result: FAILED, 1 error" in out


@pytest.mark.parametrize("threshold", ["64", "-1"])
def test_a_bad_threshold_is_a_usage_error(real_world, threshold):
    with pytest.raises(SystemExit) as stop:
        real_world.run("--threshold", threshold)
    assert stop.value.code == 2


def test_warnings_alone_do_not_fail(real_world, capsys):
    near = "rw_4K7_5_warm_webcam_02.jpg"
    buffer = io.BytesIO()
    blocky(2).save(buffer, format="JPEG", quality=60)
    (real_world.folder / near).write_bytes(buffer.getvalue())
    real_world.rows.append(row_of([near, *ROWS[1][1:]]))
    assert real_world.run() == 0
    out = capsys.readouterr().out
    assert "WARNINGS (1)\n  rw_4K7_5_warm_webcam_02.jpg: " in out
    assert out.endswith("Result: OK, no errors and 1 warning.\n")
