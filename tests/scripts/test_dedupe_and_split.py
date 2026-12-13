"""Tests for scripts/dedupe_and_split.py: duplicates, groups, splits, freezing."""

import csv
import hashlib
import io
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import dedupe_and_split as ds
from ohmsight import splits as frozen_splits

THRESHOLD = ds.THRESHOLD


def blocky(seed: int, size=(96, 64)) -> Image.Image:
    """Return an image of random color blocks; each seed gives a new picture."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return Image.fromarray(small).resize(size, Image.Resampling.NEAREST)


def far(n: int) -> int:
    """Return a random 64-bit hash; different n are about 32 bits apart."""
    return random.Random(n).getrandbits(64)


def bits(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def make_row(image_id: str, **fields: str) -> dict[str, str]:
    """Return a manifest row; the file sits right in its source's folder."""
    source = fields.get("source", "src")
    row = dict.fromkeys(ds.MANIFEST_COLUMNS, "")
    row.update(
        image_id=image_id,
        original_path=f"{source}/{image_id}.jpg",
        source=source,
        license="CC BY 4.0",
        tasks="detection",
        photo_group=f"src:{image_id}",
        width="96",
        height="64",
        sha256=image_id,
    )
    row.update(fields)
    return row


def make_item(image_id: str, phash: int, objects: int = 0, **fields) -> ds.Item:
    return ds.Item(make_row(image_id, **fields), phash, objects)


def run_steps(items, seed=0, tries=50, frozen=None):
    """Deduplicate, group and split items; return {image id: split}."""
    clusters = ds.find_duplicates(items, THRESHOLD, set(frozen or ()))
    ds.assign_groups(items, clusters)
    ds.make_splits(items, seed, tries, frozen)
    return {item.image_id: item.split for item in items}


def population(groups: int = 60) -> list[ds.Item]:
    """Groups of 1 to 4 images over two sources, with far-apart hashes."""
    rng = random.Random(7)
    palettes = [["red", "red", "brown"], ["yellow", "violet", "red"], ["green"]]
    items = []
    for g in range(groups):
        source = "beta" if g % 3 == 0 else "alpha"
        for k in range(rng.randint(1, 4)):
            item = make_item(
                f"{source}-{g:06x}{k:06x}",
                rng.getrandbits(64),
                source=source,
                photo_group=f"{source}:g{g}",
            )
            item.colors = Counter(rng.choice(palettes))
            items.append(item)
    return items


# --- Perceptual hash --------------------------------------------------------------


def test_phash_matches_copies_and_separates_different_images():
    image = blocky(1)
    buffer = io.BytesIO()
    image.resize((77, 51)).save(buffer, format="JPEG", quality=70)
    copy = Image.open(io.BytesIO(buffer.getvalue()))
    assert ds.phash(image) == ds.phash(image.copy())
    assert bits(ds.phash(image), ds.phash(copy)) <= 4
    assert bits(ds.phash(image), ds.phash(blocky(2))) > THRESHOLD


def test_hash_file_follows_exif_orientation(tmp_path):
    image = blocky(3)
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways, shown turned 90 degrees clockwise
    image.save(tmp_path / "sideways.jpg", quality=95, exif=exif)
    image.transpose(Image.Transpose.ROTATE_270).save(tmp_path / "up.jpg", quality=95)
    sideways = ds.hash_file(tmp_path / "sideways.jpg")
    assert bits(sideways, ds.hash_file(tmp_path / "up.jpg")) <= 2
    assert bits(sideways, ds.phash(image)) > THRESHOLD


def test_close_pairs():
    hashes = [0b0, 0b111, 0b1, (1 << 64) - 1]
    assert ds.close_pairs(hashes, 3) == [(3, 0, 1), (1, 0, 2), (2, 1, 2)]
    assert ds.close_pairs(hashes, 0) == []
    assert ds.close_pairs([], 8) == []


# --- Duplicates -------------------------------------------------------------------


def test_exact_duplicates_keep_most_objects_then_pixels_then_smallest_id():
    items = [
        make_item("a-1", far(1), objects=1, sha256="same"),
        make_item("a-2", far(1), objects=2, sha256="same"),  # most objects
        make_item("b-1", far(2), width="10", sha256="other"),
        make_item("b-2", far(2), width="20", sha256="other"),  # most pixels
        make_item("c-2", far(3), sha256="third"),
        make_item("c-1", far(3), sha256="third"),  # smallest id
    ]
    clusters = ds.find_duplicates(items, THRESHOLD)
    assert {i.image_id: (i.duplicate_of, i.duplicate_kind) for i in items} == {
        "a-1": ("a-2", ds.EXACT),
        "a-2": ("", ""),
        "b-1": ("b-2", ds.EXACT),
        "b-2": ("", ""),
        "c-2": ("c-1", ds.EXACT),
        "c-1": ("", ""),
    }
    assert {i.duplicate_distance for i in items if i.duplicate_of} == {"0"}
    assert [c.members for c in clusters] == [(0, 1), (2, 3), (4, 5)]


def test_near_duplicates_are_removed_only_within_the_threshold_of_a_kept_image():
    """A chain a - b - c: b is removed, but c is too far from a and stays."""
    six, twelve = (1 << 6) - 1, (1 << 12) - 1
    assert bits(0, six) == bits(six, twelve) == 6 and bits(0, twelve) == 12
    items = [
        make_item("a", 0, objects=3),
        make_item("b", six, objects=2),
        make_item("c", twelve, objects=1),
    ]
    clusters = ds.find_duplicates(items, THRESHOLD)
    assert [
        (i.duplicate_of, i.duplicate_kind, i.duplicate_distance) for i in items
    ] == [
        ("", "", ""),
        ("a", ds.NEAR, "6"),
        ("", "", ""),
    ]
    assert [c.members for c in clusters] == [(0, 1, 2)]
    ds.assign_groups(items, clusters)
    assert items[0].group_id == items[2].group_id  # a cluster is one group


def test_a_removed_image_points_to_the_closest_kept_image():
    items = [
        make_item("far", 0, objects=2),
        make_item("near", (1 << 10) - 1, objects=2),  # 10 bits from "far": kept
        make_item("between", (1 << 7) - 1, objects=1),  # 7 and 3 bits away
    ]
    ds.find_duplicates(items, THRESHOLD)
    assert [i.duplicate_of for i in items] == ["", "", "near"]
    assert items[2].duplicate_distance == "3"


def test_protected_images_are_always_kept():
    """A frozen test image stays even if a better copy turns up later."""
    items = [
        make_item("test-image", 0, objects=0, sha256="x"),
        make_item("better-copy", 0, objects=5, sha256="x"),
        make_item("also-frozen", 0b11, objects=0),  # 2 bits from test-image
    ]
    ds.find_duplicates(items, THRESHOLD, {"test-image", "also-frozen"})
    assert [i.duplicate_of for i in items] == ["", "test-image", ""]
    assert items[1].duplicate_kind == ds.EXACT


# --- Sessions, values and groups --------------------------------------------------


@pytest.mark.parametrize(
    ("photo_group", "original_path", "session"),
    [
        ("s:LINE_ALBUM_-_240526_14", "s/x.jpg", "LINE_ALBUM_-_240526"),
        ("s:IMG_20240526_1234", "s/x.jpg", "IMG_20240526"),
        ("s:photos/IMG_20240526_1", "s/photos/x.jpg", "IMG_20240526"),
        ("s:S__55369802", "s/x.jpg", None),  # numbered, no date
        ("s:227493_0", "s/train/images/x.jpg", None),  # 22-74-93 is no date
        ("s:240526", "s/x.jpg", None),  # a date, but no counter after it
        ("s:IMG_19891231_1", "s/x.jpg", None),  # year out of range
        ("s:IMG_20241331_1", "s/x.jpg", None),  # month 13
        ("s:a", "s/train/2024-05-26/images/a.jpg", "2024-05-26"),  # a folder
        ("s:a", "s/Train/Images/a.jpg", None),  # only split and layout folders
    ],
)
def test_session_of(photo_group, original_path, session):
    row = make_row(
        "x", source="s", photo_group=photo_group, original_path=original_path
    )
    assert ds.session_of(row) == session


def test_value_key():
    assert ds.value_key(make_row("x")) is None
    assert ds.value_key(make_row("x", value_ohms="4700")) == "4700ohm"
    full = make_row("x", value_ohms="4700", tolerance="5", band_count="4")
    assert ds.value_key(full) == "4700ohm-T5-4B"


def test_groups_join_values_sessions_photo_groups_and_clusters():
    items = [
        make_item("v1", far(1), source="s", value_ohms="220"),
        make_item("v2", far(2), source="s", value_ohms="220"),
        make_item("v3", far(3), source="t", value_ohms="220"),  # another source
        make_item("s1", far(4), source="s", photo_group="s:IMG_20240101_1"),
        make_item("s2", far(5), source="s", photo_group="s:IMG_20240101_2"),
        make_item("p1", far(6), source="s", photo_group="s:shared"),
        make_item("p2", far(7), source="s", photo_group="s:shared"),
        make_item("d1", far(8), source="s"),
        make_item("d2", far(8) ^ 0b1, source="s"),  # a near duplicate of d1
        make_item("lone", far(9), source="s"),
        # Shares a value with v1 and a session with s1, so joins both groups.
        make_item(
            "bridge",
            far(10),
            source="s",
            value_ohms="220",
            photo_group="s:IMG_20240101_9",
        ),
    ]
    ds.assign_groups(items, ds.find_duplicates(items, THRESHOLD))
    group = {item.image_id: item.group_id for item in items}
    for image_id in ("v1", "v2", "s1", "s2", "bridge"):
        assert group[image_id] == "s:value:220ohm"
    assert group["v3"] == "t:value:220ohm"
    assert group["p1"] == group["p2"] == "s:shared"
    assert group["d1"] == group["d2"] == "src:d1"
    assert group["lone"] == "src:lone"


# --- Splitting --------------------------------------------------------------------


def test_split_is_about_70_15_15_and_keeps_every_group_whole():
    items = population()
    counts = Counter(run_steps(items).values())
    target = round(len(items) * 0.15)
    assert abs(counts[ds.TEST] - target) <= 1
    assert abs(counts[ds.VAL] - target) <= 1
    assert counts[ds.TRAIN] == len(items) - counts[ds.TEST] - counts[ds.VAL]
    by_group: dict[str, set[str]] = {}
    for item in items:
        by_group.setdefault(item.group_id, set()).add(item.split)
    assert all(len(found) == 1 for found in by_group.values())


def test_same_seed_gives_the_same_split_and_another_seed_another():
    first = run_steps(population(), seed=3)
    assert run_steps(population(), seed=3) == first
    assert run_steps(population(), seed=4) != first


def test_choose_groups_follows_the_source_mix():
    units = [
        ds.Unit(f"{source}{n:02}", 1, Counter([source]), Counter())
        for source in "ab"
        for n in range(50)
    ]
    chosen = ds.choose_groups(units, 20, seed=0, stage=ds.TEST, tries=200, whole=units)
    assert Counter(unit.name[0] for unit in chosen) == {"a": 10, "b": 10}
    assert chosen == sorted(chosen, key=lambda unit: unit.name)


def test_frozen_split_keeps_the_test_ids_and_excludes_their_group_mates():
    first = run_steps(population())
    frozen = sorted(i for i, s in first.items() if s == ds.TEST)
    items = population()
    in_test = next(item for item in items if first[item.image_id] == ds.TEST)
    items.append(make_item("new-1", far(99), photo_group=in_test.row["photo_group"]))
    split = run_steps(items, frozen=frozen)
    assert sorted(i for i, s in split.items() if s == ds.TEST) == frozen
    assert split["new-1"] == ds.EXCLUDED
    assert {split[i] for i in first} <= set(ds.SPLIT_NAMES)


def test_frozen_split_stops_if_a_test_image_is_gone():
    first = run_steps(population())
    frozen = [i for i, s in first.items() if s == ds.TEST]
    items = [item for item in population() if item.image_id != frozen[0]]
    with pytest.raises(ds.SplitError, match="FROZEN TEST SPLIT BROKEN"):
        run_steps(items, frozen=frozen)


# --- Leakage check ----------------------------------------------------------------


def _same_session(a: ds.Item, b: ds.Item) -> None:
    a.keys.append(("session", "src:session:planted"))
    b.keys.append(("session", "src:session:planted"))


def _same_value(a: ds.Item, b: ds.Item) -> None:
    a.keys.insert(0, ("value", "src:value:220ohm"))
    b.keys.insert(0, ("value", "src:value:220ohm"))


def _same_group(a: ds.Item, b: ds.Item) -> None:
    b.group_id = a.group_id


def _same_photo(a: ds.Item, b: ds.Item) -> None:
    b.row["photo_group"] = a.row["photo_group"]


def _same_file(a: ds.Item, b: ds.Item) -> None:
    b.row["sha256"] = a.row["sha256"]


def _near_copy(a: ds.Item, b: ds.Item) -> None:
    b.phash = a.phash ^ 0b1111  # 4 bits apart


LEAKS = {
    "no group in two splits": _same_group,
    "no photo group in two splits": _same_photo,
    "no session in two splits": _same_session,
    "no resistor value (per source) in two splits": _same_value,
    "no identical file in two splits": _same_file,
    f"no near duplicate (<= {THRESHOLD} bits) in two splits": _near_copy,
}


def test_leakage_check_passes_on_a_clean_split():
    items = population()
    run_steps(items)
    checks = ds.leakage_checks(items, THRESHOLD)
    assert [c.name for c in checks] == list(LEAKS)
    assert all(check.passed for check in checks), checks


@pytest.mark.parametrize("leak", list(LEAKS))
def test_leakage_check_catches_a_planted_leak(leak):
    items = population()
    run_steps(items)
    a = next(item for item in items if item.split == ds.TRAIN)
    b = next(item for item in items if item.split == ds.TEST)
    LEAKS[leak](a, b)
    failed = [c for c in ds.leakage_checks(items, THRESHOLD) if not c.passed]
    assert [c.name for c in failed] == [leak]
    assert "(test/train)" in failed[0].detail or "4 bits apart" in failed[0].detail


def test_leakage_check_catches_a_group_split_by_hand():
    items = population()
    run_steps(items)
    group = Counter(item.group_id for item in items).most_common(1)[0][0]
    members = [item for item in items if item.group_id == group]
    assert len(members) > 1
    members[0].split = ds.VAL if members[1].split != ds.VAL else ds.TRAIN
    failed = {c.name for c in ds.leakage_checks(items, THRESHOLD) if not c.passed}
    assert "no group in two splits" in failed


def test_leakage_check_ignores_removed_images():
    items = population()
    run_steps(items)
    a = next(item for item in items if item.split == ds.TRAIN)
    copy = make_item("copy", a.phash, sha256=a.row["sha256"])
    copy.group_id, copy.split = "elsewhere", ds.REMOVED
    assert all(c.passed for c in ds.leakage_checks([*items, copy], THRESHOLD))
    one = make_item("one", 0)
    one.split = ds.TRAIN
    near = ds.leakage_checks([one], THRESHOLD)[-1]
    assert near.passed and near.detail == "fewer than two splits have images"


# --- Command line, end to end -----------------------------------------------------


class Dataset:
    """A tiny canonical folder and manifest, as scripts/convert_data.py makes."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.canonical = root / "canonical"
        self.manifest = root / "manifest.csv"
        self.splits = root / "splits"
        self.report = root / "split_report.md"
        self.examples = root / "dedupe_examples.png"
        self.real_world = root / "real_world"
        self.rows: list[dict[str, str]] = []
        self.images: dict[str, Image.Image] = {}

    def add(self, image: Image.Image, *, objects=1, fmt="PNG", **fields) -> str:
        """Save an image with ``objects`` label lines; return its id."""
        source = fields.setdefault("source", "alpha")
        image_id = f"{source}-{len(self.rows) + 1:012x}"
        fields.setdefault("photo_group", f"{source}:p{len(self.rows) + 1}")
        path = self.canonical / "detection" / "images" / f"{image_id}.{fmt.lower()}"
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, format=fmt)
        labels = self.canonical / "detection" / "labels" / f"{image_id}.txt"
        labels.parent.mkdir(parents=True, exist_ok=True)
        labels.write_text("0 0.5 0.5 0.2 0.2\n" * objects, encoding="utf-8")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        size = {"width": str(image.width), "height": str(image.height)}
        self.rows.append(make_row(image_id, sha256=sha, **size, **fields))
        self.images[image_id] = image
        return image_id

    def write_manifest(self) -> None:
        with self.manifest.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, ds.MANIFEST_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.rows)

    def run(self, *extra: str) -> int:
        return ds.main(
            [
                *("--manifest", str(self.manifest), "--canonical", str(self.canonical)),
                *("--splits", str(self.splits), "--report", str(self.report)),
                *("--examples", str(self.examples), "--tries", "50"),
                *("--real-world", str(self.real_world), *extra),
            ]
        )

    def manifest_rows(self) -> dict[str, dict[str, str]]:
        with self.manifest.open(encoding="utf-8", newline="") as file:
            return {row["image_id"]: row for row in csv.DictReader(file)}

    def split_ids(self, name: str) -> list[str]:
        return (self.splits / f"{name}.txt").read_text(encoding="utf-8").split()

    def outputs(self) -> dict[str, bytes]:
        paths = [self.manifest, self.report, self.examples, *self.splits.iterdir()]
        return {path.name: path.read_bytes() for path in paths}


@pytest.fixture
def dataset(tmp_path) -> Dataset:
    """40 different images in two sources, with a session and two values,
    plus an exact and a near copy of the 11th image."""
    data = Dataset(tmp_path)
    for n in range(24):
        group = f"alpha:IMG_20240101_{n}" if n < 6 else f"alpha:a{n}"
        data.add(blocky(n), photo_group=group)
    colors = {"4700": "yellow violet red gold", "220": "red red brown gold"}
    for n in range(16):
        value = {0: "4700", 1: "220"}.get(n % 4, "")
        data.add(
            blocky(100 + n),
            source="beta",
            value_ohms=value,
            band_colors=colors.get(value, ""),
        )
    data.add(blocky(10), objects=0)  # the same bytes as alpha-00000000000b
    buffer = io.BytesIO()
    blocky(10).resize((80, 53)).save(buffer, format="JPEG", quality=80)
    data.add(Image.open(buffer), objects=0, fmt="JPEG")  # a near copy of it
    data.write_manifest()
    return data


def test_main_dedupes_splits_and_reports(dataset, capsys):
    assert dataset.run() == 0
    out = capsys.readouterr().out
    assert "Split: train 28, val 6, test 6; 2 duplicates removed, 0 excluded." in out
    assert "Leakage check passed. Test split frozen by this run." in out
    rows = dataset.manifest_rows()
    assert list(next(iter(rows.values()))) == [*ds.MANIFEST_COLUMNS, *ds.SPLIT_COLUMNS]
    removed = [r for r in rows.values() if r["split"] == ds.REMOVED]
    assert sorted((r["duplicate_of"], r["duplicate_kind"]) for r in removed) == [
        ("alpha-00000000000b", ds.EXACT),
        ("alpha-00000000000b", ds.NEAR),
    ]
    lists = {name: dataset.split_ids(name) for name in ds.SPLIT_NAMES}
    assert sorted(i for ids in lists.values() for i in ids) == sorted(
        i for i, r in rows.items() if r["split"] in ds.SPLIT_NAMES
    )
    assert all(ids == sorted(ids) for ids in lists.values())
    assert frozen_splits.verify_frozen_test(dataset.splits) == lists[ds.TEST]
    report = dataset.report.read_text(encoding="utf-8")
    assert "**FAILED**" not in report and report.count("| passed |") == 7
    assert (
        "| no real-world test photo in train or val | passed | 0 real-world photos"
        " checked:" in report
    )
    assert "| removed as exact duplicates | 1 |" in report
    assert "| removed as near duplicates | 1 |" in report
    assert "| Color | train | val | test |" in report
    assert "## Excluded" not in report
    with Image.open(dataset.examples) as sheet:
        assert sheet.format == "PNG"


def test_rerun_keeps_every_output(dataset):
    assert dataset.run() == 0
    first = dataset.outputs()
    assert dataset.run() == 0
    second = dataset.outputs()
    report = dataset.report.name
    assert b"frozen by this run" in first[report]
    assert b"verified unchanged" in second[report]
    assert {k: v for k, v in second.items() if k != report} == {
        k: v for k, v in first.items() if k != report
    }
    assert dataset.run() == 0
    assert dataset.outputs() == second


def test_same_seed_in_another_folder_gives_the_same_files(dataset, tmp_path_factory):
    assert dataset.run("--seed", "5") == 0
    other = Dataset(tmp_path_factory.mktemp("other"))
    other.canonical, other.rows = dataset.canonical, dataset.rows
    other.write_manifest()
    assert other.run("--seed", "5") == 0
    assert other.outputs() == dataset.outputs()


def test_a_modified_test_list_stops_every_run_and_writes_nothing(dataset, capsys):
    assert dataset.run() == 0
    test_file = dataset.splits / "test.txt"
    test_file.write_bytes(test_file.read_bytes()[:-1])  # drop the last newline
    before = dataset.outputs()
    capsys.readouterr()
    assert dataset.run() == 1
    assert "ERROR: FROZEN TEST SPLIT CHANGED" in capsys.readouterr().err
    assert dataset.run("--verify") == 1
    assert dataset.outputs() == before
    with pytest.raises(frozen_splits.FrozenSplitError):
        frozen_splits.read_split(dataset.splits, "train")


def test_verify_reports_an_intact_frozen_list(dataset, capsys):
    assert dataset.run("--verify") == 1
    assert "not frozen" in capsys.readouterr().err
    assert dataset.run() == 0
    capsys.readouterr()
    assert dataset.run("--verify") == 0
    out = capsys.readouterr().out
    assert out == "Frozen test split OK: 6 images match test.sha256.\n"


def test_new_images_leave_the_frozen_test_alone(dataset):
    assert dataset.run() == 0
    test_before = (dataset.splits / "test.txt").read_bytes()
    in_test = dataset.split_ids(ds.TEST)[0]
    row = next(r for r in dataset.rows if r["image_id"] == in_test)
    mate = dataset.add(blocky(500), photo_group=row["photo_group"])
    loner = dataset.add(blocky(501))
    # A bigger, better labelled copy of a test image: the test image stays.
    copy = dataset.add(dataset.images[in_test].resize((192, 128)), objects=5)
    dataset.write_manifest()
    assert dataset.run() == 0
    assert (dataset.splits / "test.txt").read_bytes() == test_before
    rows = dataset.manifest_rows()
    assert rows[mate]["split"] == ds.EXCLUDED
    assert rows[loner]["split"] in (ds.TRAIN, ds.VAL)
    assert (rows[copy]["split"], rows[copy]["duplicate_of"]) == (ds.REMOVED, in_test)
    report = dataset.report.read_text(encoding="utf-8")
    assert "## Excluded" in report and f"- `{mate}`" in report


def test_a_missing_test_image_stops_the_run(dataset, capsys):
    assert dataset.run() == 0
    gone = dataset.split_ids(ds.TEST)[0]
    dataset.rows = [r for r in dataset.rows if r["image_id"] != gone]
    dataset.write_manifest()
    capsys.readouterr()
    assert dataset.run() == 1
    assert "FROZEN TEST SPLIT BROKEN" in capsys.readouterr().err


def test_refreeze_chooses_and_freezes_a_new_test_split(dataset, capsys):
    assert dataset.run() == 0
    (dataset.splits / "test.txt").write_text("changed\n", encoding="utf-8")
    capsys.readouterr()
    assert dataset.run("--refreeze", "--seed", "1") == 0
    out = capsys.readouterr().out
    assert out.startswith("WARNING: the test split was chosen again")
    assert "Test split re-frozen by this run." in out
    test_ids = dataset.split_ids(ds.TEST)
    assert frozen_splits.verify_frozen_test(dataset.splits) == test_ids


def test_a_leaking_split_writes_nothing(dataset, monkeypatch, capsys):
    real = ds.make_splits

    def leaky(items, seed, tries, frozen):
        real(items, seed, tries, frozen)
        train = next(item for item in items if item.split == ds.TRAIN)
        train.phash = next(item for item in items if item.split == ds.VAL).phash

    monkeypatch.setattr(ds, "make_splits", leaky)
    assert dataset.run() == 1
    err = capsys.readouterr().err
    assert "LEAKAGE CHECK FAILED, nothing written" in err
    assert "closest pair in different splits: 0 bits apart" in err
    assert not dataset.splits.exists() and not dataset.report.exists()


def test_split_refuses_a_real_world_photo_in_train_or_val(dataset, capsys):
    assert dataset.run() == 0
    dataset.real_world.mkdir()
    tested = ds.image_file(dataset.canonical, dataset.split_ids(ds.TEST)[0])
    (dataset.real_world / "rw_1K_5_day_phone_01.png").write_bytes(tested.read_bytes())
    assert dataset.run() == 0  # a real-world photo in test is not training
    assert "| 1 real-world photos checked:" in dataset.report.read_text("utf-8")
    before = dataset.outputs()
    trained = dataset.split_ids(ds.TRAIN)[0]
    original = dataset.manifest_rows()[trained]["original_path"]
    copy = ds.image_file(dataset.canonical, trained).read_bytes()
    (dataset.real_world / "rw_4K7_5_day_phone_01.png").write_bytes(copy)
    capsys.readouterr()
    assert dataset.run() == 1
    err = capsys.readouterr().err
    assert "LEAKAGE CHECK FAILED, nothing written" in err
    assert (
        f"no real-world test photo in train or val: 1 found: train image `{trained}`"
        f" (`{original}`) is the real-world photo `rw_4K7_5_day_phone_01.png`" in err
    )
    assert dataset.outputs() == before


def _no_manifest(data: Dataset) -> None:
    data.manifest.unlink()


def _old_manifest(data: Dataset) -> None:
    data.manifest.write_text("image_id,source\n", encoding="utf-8")


def _repeated_id(data: Dataset) -> None:
    data.rows.append(dict(data.rows[0]))
    data.write_manifest()


def _no_image(data: Dataset) -> None:
    data.rows.append(make_row("ghost-000000000001"))
    data.write_manifest()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_no_manifest, "not found; run `make convert` first"),
        (_old_manifest, "lacks the columns"),
        (_repeated_id, "lists image ids twice: alpha-000000000001"),
        (_no_image, "no image for ghost-000000000001"),
    ],
)
def test_bad_inputs_stop_the_run(dataset, capsys, change, message):
    change(dataset)
    assert dataset.run() == 1
    assert message in capsys.readouterr().err
    assert not dataset.splits.exists()


@pytest.mark.parametrize(
    "option", [["--threshold", "64"], ["--threshold", "-1"], ["--tries", "0"]]
)
def test_bad_options_are_usage_errors(dataset, option):
    with pytest.raises(SystemExit) as stop:
        dataset.run(*option)
    assert stop.value.code == 2


def test_color_crops_count_as_objects_and_colors(tmp_path):
    data = Dataset(tmp_path)
    cropped = data.add(blocky(1), band_colors="green blue")
    plain = data.add(blocky(2), band_colors="green blue")
    for n, color in enumerate(["red", "red", "gold"]):
        crop = data.canonical / "colors" / color / f"{cropped}_{n}.png"
        crop.parent.mkdir(parents=True, exist_ok=True)
        blocky(10 + n, (8, 8)).save(crop)
    whole = "gamma-0000000000aa"  # a whole-color image: only in colors/
    blocky(3).save(data.canonical / "colors" / "red" / f"{whole}.png")
    data.rows.append(make_row(whole, source="gamma", tasks="color"))
    data.write_manifest()
    items = {i.image_id: i for i in ds.load_items(data.manifest, data.canonical)}
    assert items[cropped].colors == {"red": 2, "gold": 1}  # crops, not band_colors
    assert items[cropped].objects == 1 + 3  # a label line and three crops
    assert items[plain].colors == {"green": 1, "blue": 1}
    assert (items[whole].objects, items[whole].colors) == (1, {"red": 1})
    assert items[whole].phash == ds.phash(blocky(3))


def test_report_without_duplicates_or_colors(tmp_path):
    data = Dataset(tmp_path)
    for n in range(10):
        data.add(blocky(n))
    data.write_manifest()
    assert data.run() == 0
    report = data.report.read_text(encoding="utf-8")
    assert "No band color labels yet" in report
    assert "| in duplicate clusters (0 clusters) | 0 |" in report
    assert "| Removed |" not in report


def test_report_shares_are_of_images_for_tasks_and_of_labels_for_colors():
    a = make_item("a", far(1), objects=1, tasks="detection;color")
    b = make_item("b", far(2), objects=1, tasks="detection")
    a.colors, b.colors = Counter(["red", "red"]), Counter(["gold"])
    a.split = b.split = ds.TRAIN
    tasks = ds._split_table(
        [a, b], "Task", ["detection", "color"], ds._task_counts, per_image=True
    )
    assert tasks[2:] == [
        "| detection | 2 (100.0%) | 0 (-) | 0 (-) |",  # every image, not 2 of 3
        "| color | 1 (50.0%) | 0 (-) | 0 (-) |",
    ]
    colors = ds._split_table(
        [a, b], "Color", ["red"], lambda i: i.colors, per_image=False
    )
    assert colors[2] == "| red | 2 (66.7%) | 0 (-) | 0 (-) |"


def test_example_pairs_show_both_sides_of_the_threshold():
    items = [
        make_item("kept-a", 0, objects=1),
        make_item("copy-a", 0b11),  # 2 bits from kept-a: removed
        make_item("kept-b", (1 << 10) - 1, objects=1),  # 10 bits from kept-a
        make_item("kept-c", (1 << 40) - 1),  # too far to show
    ]
    ds.find_duplicates(items, THRESHOLD)
    assert ds.example_pairs(items, THRESHOLD, count=2) == [(2, 0, 1), (10, 0, 2)]
    assert ds.example_pairs(items, THRESHOLD, count=4) == [(2, 0, 1), (10, 0, 2)]
    assert ds.draw_examples(items, [], Path("unused"), THRESHOLD).height > 0


# --- Real-world test photos -------------------------------------------------------


def test_real_world_photos_hashes_the_images_directly_in_the_folder(tmp_path):
    assert ds.real_world_photos(tmp_path / "missing") == []
    blocky(1).save(tmp_path / "rw_b.jpg")
    (tmp_path / "rw_a.jpg").write_bytes(b"not an image")
    (tmp_path / "labels.csv").write_text("filename\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    blocky(2).save(tmp_path / "sub" / "rw_c.jpg")
    broken, photo = ds.real_world_photos(tmp_path)
    assert (broken.name, broken.phash) == ("rw_a.jpg", None)
    assert broken.sha256 == hashlib.sha256(b"not an image").hexdigest()
    assert broken.error.startswith("UnidentifiedImageError: cannot identify")
    sha = hashlib.sha256((tmp_path / "rw_b.jpg").read_bytes()).hexdigest()
    assert photo == ds.RealPhoto("rw_b.jpg", sha, ds.hash_file(tmp_path / "rw_b.jpg"))


def test_real_world_leaks_finds_copies_rw_names_and_near_duplicates():
    photos = [
        ds.RealPhoto("rw_one.jpg", "sha-one", far(1)),
        ds.RealPhoto("rw_two.jpg", "sha-two", None, "OSError: truncated"),
    ]
    items = [
        make_item("copy", far(5), sha256="sha-one"),
        make_item("broken-copy", far(6), sha256="sha-two"),
        make_item("renamed", far(7), original_path="src/RW_4K7_5_jpg.rf.0a1b.jpg"),
        make_item("near", far(1) ^ 0b1111_1111),  # 8 bits from rw_one.jpg
        make_item("far", far(1) ^ 0b1_1111_1111),  # 9 bits: a different photo
        make_item("in-test", far(1), sha256="sha-one"),
        make_item("removed", far(1), sha256="sha-one"),
    ]
    splits = [ds.TRAIN, ds.VAL, ds.TRAIN, ds.VAL, ds.TRAIN, ds.TEST, ds.REMOVED]
    for item, split in zip(items, splits, strict=True):
        item.split = split
    renamed = (
        "train image `renamed` (`src/RW_4K7_5_jpg.rf.0a1b.jpg`) has a real-world"
        " photo's name (`rw_`)"
    )
    assert ds.real_world_leaks(items, photos, THRESHOLD) == [
        "train image `copy` (`src/copy.jpg`) is the real-world photo `rw_one.jpg`",
        "val image `broken-copy` (`src/broken-copy.jpg`) is the real-world photo"
        " `rw_two.jpg`",
        renamed,
        "val image `near` (`src/near.jpg`) is 8 bits from the real-world photo"
        " `rw_one.jpg`",
    ]
    assert ds.real_world_leaks(items, [], THRESHOLD) == [renamed]
    check = ds.real_world_check(items, photos, THRESHOLD)
    assert (check.name, check.passed) == (
        "no real-world test photo in train or val",
        False,
    )
    assert check.detail.startswith("4 found: train image `copy`")
