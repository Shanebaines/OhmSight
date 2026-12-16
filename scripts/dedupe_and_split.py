"""Remove duplicate images, group related ones, and split without leakage.

Reads ``data/manifest.csv`` and the images in ``data/canonical/`` (both made
by ``scripts/convert_data.py``), and writes:

- ``data/manifest.csv`` again, with the columns ``phash``, ``duplicate_of``,
  ``duplicate_kind``, ``duplicate_distance``, ``group_id`` and ``split``.
- ``data/splits/{train,val,test}.txt``: image ids, one per line, sorted.
- ``data/splits/test.sha256``: the frozen test list (written once).
- ``reports/split_report.md``: sizes, balance per source, color and task,
  duplicates, groups, and the leakage check.
- ``reports/dedupe_examples.png``: image pairs on both sides of the
  duplicate threshold, to judge it by eye.

The steps:

1. **Duplicates.** Two images are duplicates if their sha256 is equal, or if
   their perceptual hashes (pHash, 64 bits) differ in at most ``--threshold``
   bits. In keep order (frozen test images first, then the most labelled
   objects, the most pixels, the smallest id), an image is removed if it is a
   duplicate of an image kept before it, else kept. Duplicate pairs also
   join their images into clusters, transitively.
2. **Groups.** Images are joined into one group if they share a photo group
   (copies of one photo or one value folder, from the converter), a
   duplicate cluster, a resistor value within one source, or a session
   within one source (a dated name such as ``LINE_ALBUM_-_240526_14``, or a
   folder). A group never spans two splits.
3. **Splits.** About 70/15/15 of the kept images. Test groups are chosen
   first, then val groups from the rest. For each, ``--tries`` seeded random
   group orders are filled up to the target size, and the one closest to
   the target size and to the overall source and band color mix is kept.
4. **Frozen test.** The first run freezes ``test.txt`` in ``test.sha256``.
   Later runs keep that list: new images that fall into a test group are
   excluded, and a changed list or a missing test image stops the run.
5. **Leakage check.** Independently of how the split was made: no group,
   photo group, session, value, file or near duplicate in two splits, and no
   real-world test photo (``data/real_world/``) in train or val. If a check
   fails, nothing is written.

Run it with ``make split`` (``SEED=``, ``REFREEZE=1``); ``make verify-split``
only checks the frozen list. Why it works this way:
docs/decisions/0010-group-split-no-leakage.md and, for the real-world photos,
docs/decisions/0011-real-world-test-set.md.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import io
import os
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from audit_data import IMAGE_EXTENSIONS, LAYOUT_DIRS, SPLITS
from convert_data import COLORS, MANIFEST_COLUMNS, REPO_ROOT, Task
from ohmsight.paths import DATA_DIR
from ohmsight.splits import (
    FROZEN_FILE,
    TEST_FILE,
    FrozenSplitError,
    frozen_line,
    verify_frozen_test,
)

DEFAULT_MANIFEST = DATA_DIR / "manifest.csv"
DEFAULT_CANONICAL = DATA_DIR / "canonical"
DEFAULT_SPLITS = REPO_ROOT / "data" / "splits"
DEFAULT_REPORT = REPO_ROOT / "reports" / "split_report.md"
DEFAULT_EXAMPLES = REPO_ROOT / "reports" / "dedupe_examples.png"
DEFAULT_REAL_WORLD = REPO_ROOT / "data" / "real_world"
# Every real-world test photo's name starts with this (docs/capture_guide.md).
# Roboflow keeps the start of a name when it renames a file.
REAL_WORLD_PREFIX = "rw_"

# Bits (of 64) two pHashes may differ in for the images to be duplicates.
# Chosen by looking at pairs around it: see the decision note and
# reports/dedupe_examples.png.
THRESHOLD = 8
TEST_FRACTION = 0.15
VAL_FRACTION = 0.15
TRIES = 200  # random group orders tried per split
EXAMPLE_PAIRS = 20
EXAMPLE_MARGIN = 16  # bits above the threshold searched for kept examples
HASH_SIZE = 8  # the hash is HASH_SIZE x HASH_SIZE bits
DCT_SIZE = 32  # the image is shrunk to DCT_SIZE x DCT_SIZE before the DCT

TRAIN, VAL, TEST = "train", "val", "test"
SPLIT_NAMES = (TRAIN, VAL, TEST)
REMOVED = "removed"  # a duplicate of a kept image
EXCLUDED = "excluded"  # shares a group with the frozen test, but is not in it
EXACT, NEAR = "exact", "near"
SPLIT_COLUMNS = (
    "phash",
    "duplicate_of",
    "duplicate_kind",
    "duplicate_distance",
    "group_id",
    "split",
)
# A group is named after its first key in this order.
KEY_ORDER = ("value", "session", "photo")
_DATE = re.compile(r"(?<!\d)(\d{8}|\d{6})(?!\d)")
_CROP_NAME = re.compile(r"(.+-[0-9a-f]{12})(?:_\d+)?")
# Unnormalized DCT-II matrix, as scipy.fftpack.dct computes it.
_DCT = 2 * np.cos(
    np.pi * np.outer(np.arange(DCT_SIZE), 2 * np.arange(DCT_SIZE) + 1) / (2 * DCT_SIZE)
)
# Design tokens (light theme), as in scripts/crop_samples.py.
GROUND, INK, NAVY, COPPER, TILE_FILL = (
    "#EEF1F4",
    "#14202E",
    "#12355B",
    "#E0762B",
    "#FFFFFF",
)


class SplitError(RuntimeError):
    """The inputs cannot be split without breaking a rule; nothing is written."""


# --- Perceptual hash --------------------------------------------------------------


def phash(image: Image.Image) -> int:
    """Return the 64-bit perceptual hash (pHash) of an image.

    The image is made grey and 32 x 32 pixels and transformed with a 2-D DCT.
    Each of the 8 x 8 lowest frequencies gives one bit: 1 if it is above
    their median. This is the algorithm of ``imagehash.phash``; similar
    images get hashes that differ in few bits.
    """
    small = image.convert("L").resize((DCT_SIZE, DCT_SIZE), Image.Resampling.LANCZOS)
    pixels = np.asarray(small, dtype=np.float64)
    low = (_DCT @ pixels @ _DCT.T)[:HASH_SIZE, :HASH_SIZE]
    bits = (low > np.median(low)).flatten()
    return int("".join("1" if bit else "0" for bit in bits), 2)


def hash_file(path: Path) -> int:
    """Return the pHash of an image file, upright as EXIF says.

    JPEGs are decoded at a reduced size (Pillow's draft mode), which is much
    faster and makes no difference at 32 x 32 pixels.
    """
    with Image.open(path) as image:
        image.draft("L", (DCT_SIZE * 2, DCT_SIZE * 2))
        return phash(ImageOps.exif_transpose(image))


def close_pairs(hashes: Sequence[int], limit: int) -> list[tuple[int, int, int]]:
    """Return ``(distance, i, j)`` for every pair at most ``limit`` bits apart.

    Args:
        hashes: One hash per image.
        limit: The largest distance to return.

    Returns:
        The pairs with ``i < j``, in index order.
    """
    values = np.array(hashes, dtype=np.uint64)
    pairs = []
    for i in range(len(values) - 1):
        distances = np.bitwise_count(values[i + 1 :] ^ values[i])
        for offset in np.flatnonzero(distances <= limit):
            pairs.append((int(distances[offset]), i, i + 1 + int(offset)))
    return pairs


# --- Items, duplicates and groups -------------------------------------------------


@dataclass
class Item:
    """One manifest row, and what this script decides about it."""

    row: dict[str, str]
    phash: int
    objects: int = 0  # labelled boxes and crops
    colors: Counter[str] = field(default_factory=Counter)
    keys: list[tuple[str, str]] = field(default_factory=list)  # (kind, key)
    duplicate_of: str = ""
    duplicate_kind: str = ""
    duplicate_distance: str = ""
    group_id: str = ""
    split: str = ""

    @property
    def image_id(self) -> str:
        """The image's id, such as ``datasets-302da781faf5``."""
        return self.row["image_id"]

    @property
    def source(self) -> str:
        """The source dataset's name."""
        return self.row["source"]

    @property
    def area(self) -> int:
        """The image's size in pixels."""
        return int(self.row["width"] or 0) * int(self.row["height"] or 0)

    def key(self, kind: str) -> str | None:
        """Return the item's grouping key of one kind, or None."""
        return next((key for k, key in self.keys if k == kind), None)


@dataclass(frozen=True)
class Cluster:
    """Images joined by duplicate pairs, transitively: they share a group."""

    members: tuple[int, ...]


class _UnionFind:
    """Joins indices into disjoint sets."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, i: int) -> int:
        """Return the representative of i's set."""
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        """Join the sets of a and b."""
        first, second = sorted((self.find(a), self.find(b)))
        self.parent[second] = first

    def sets(self) -> list[list[int]]:
        """Return every set, each sorted, in order of its smallest member."""
        members: dict[int, list[int]] = defaultdict(list)
        for i in range(len(self.parent)):
            members[self.find(i)].append(i)
        return [members[root] for root in sorted(members)]


def find_duplicates(
    items: Sequence[Item], threshold: int, protected: Collection[str] = ()
) -> list[Cluster]:
    """Mark duplicate images as removed and return the duplicate clusters.

    Images are visited in keep order: the ``protected`` ids (the frozen test
    split) first, then the most labelled objects, the most pixels and the
    smallest id. An image is removed if an image kept before it is at most
    ``threshold`` bits away (identical files are 0 bits apart); it records
    the closest one, preferring an identical file. Otherwise it is kept, and
    a protected image is always kept. So every removed image is within the
    threshold of the image kept in its place, and kept images are more than
    the threshold apart (unless both are protected).

    Clusters join duplicate pairs transitively. A chain can link images far
    apart, so clusters only group images; they do not decide removals.

    Args:
        items: The images, with their hashes.
        threshold: The most bits two pHashes may differ in for a duplicate.
        protected: Image ids that must be kept.

    Returns:
        The clusters of two or more images. Removed items get
        ``duplicate_of``, ``duplicate_kind`` and ``duplicate_distance``.
    """
    sets = _UnionFind(len(items))
    near: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for distance, i, j in close_pairs([item.phash for item in items], threshold):
        sets.union(i, j)
        near[i].append((distance, j))
        near[j].append((distance, i))
    order = sorted(
        range(len(items)),
        key=lambda i: (
            items[i].image_id not in protected,
            -items[i].objects,
            -items[i].area,
            items[i].image_id,
        ),
    )
    kept: set[int] = set()
    for i in order:
        item = items[i]
        matches = [
            (d, items[j].row["sha256"] != item.row["sha256"], items[j].image_id)
            for d, j in near[i]
            if j in kept
        ]
        if item.image_id in protected or not matches:
            kept.add(i)
            continue
        distance, different, closest = min(matches)
        item.duplicate_of = closest
        item.duplicate_kind = NEAR if different else EXACT
        item.duplicate_distance = str(distance)
    return [Cluster(tuple(members)) for members in sets.sets() if len(members) > 1]


def _is_date(digits: str) -> bool:
    """Tell whether 6 or 8 digits are a date: YYMMDD (20YY) or YYYYMMDD."""
    if len(digits) == 8:
        year, month, day = int(digits[:4]), int(digits[4:6]), int(digits[6:])
        if not 1990 <= year <= 2099:
            return False
    else:
        year, month, day = 2000 + int(digits[:2]), int(digits[2:4]), int(digits[4:])
    try:
        datetime.date(year, month, day)
    except ValueError:
        return False
    return True


def session_of(row: dict[str, str]) -> str | None:
    """Return the session a photo was taken in, when its name or folder says.

    A session is the name up to a date followed by a counter
    (``LINE_ALBUM_-_240526_14`` -> ``LINE_ALBUM_-_240526``,
    ``IMG_20240526_1234`` -> ``IMG_20240526``), else the folders inside the
    source other than split and layout folders (``photos/2024-05-26``).
    Numbered names without a date (``S__55369802``, ``227493_0``) give no
    session.

    Args:
        row: A manifest row.

    Returns:
        The session, or None if unknown.
    """
    name = row["photo_group"].split(":", 1)[-1].rsplit("/", 1)[-1]
    for match in _DATE.finditer(name):
        if _is_date(match[1]) and match.end() < len(name):
            return name[: match.end()]
    folders = list(PurePosixPath(row["original_path"]).parts[:-1])
    if folders and folders[0] == row["source"]:
        folders = folders[1:]
    kept = [
        f
        for f in folders
        if f.casefold() not in SPLITS and f.casefold() not in LAYOUT_DIRS
    ]
    return "/".join(kept) or None


def value_key(row: dict[str, str]) -> str | None:
    """Return ``<ohms>ohm-T<tolerance>-<n>B`` for a known value, else None."""
    if not row["value_ohms"]:
        return None
    key = f"{row['value_ohms']}ohm"
    if row["tolerance"]:
        key += f"-T{row['tolerance']}"
    if row["band_count"]:
        key += f"-{row['band_count']}B"
    return key


def grouping_keys(row: dict[str, str]) -> list[tuple[str, str]]:
    """Return an image's grouping keys as ``(kind, key)``, in KEY_ORDER."""
    source = row["source"]
    keys = []
    if (value := value_key(row)) is not None:
        keys.append(("value", f"{source}:value:{value}"))
    if (session := session_of(row)) is not None:
        keys.append(("session", f"{source}:session:{session}"))
    keys.append(("photo", row["photo_group"]))
    return keys


def assign_groups(items: Sequence[Item], clusters: Sequence[Cluster]) -> None:
    """Join items that share a key or a duplicate cluster; name each group.

    A group is named after its members' first key in KEY_ORDER (value, then
    session, then photo group), the smallest one if several.
    """
    sets = _UnionFind(len(items))
    first: dict[str, int] = {}
    for i, item in enumerate(items):
        item.keys = grouping_keys(item.row)
        for _, key in item.keys:
            sets.union(first.setdefault(key, i), i)
    for cluster in clusters:
        for i in cluster.members[1:]:
            sets.union(cluster.members[0], i)
    for members in sets.sets():
        name = min(
            (KEY_ORDER.index(kind), key) for i in members for kind, key in items[i].keys
        )[1]
        for i in members:
            items[i].group_id = name


# --- Splitting --------------------------------------------------------------------


@dataclass(frozen=True)
class Unit:
    """One group of kept images: what the split moves as a whole."""

    name: str
    size: int
    sources: Counter[str]
    colors: Counter[str]


def units_of(items: Iterable[Item]) -> list[Unit]:
    """Return one unit per group, sorted by group name."""
    by_group: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        by_group[item.group_id].append(item)
    units = []
    for name in sorted(by_group):
        members = by_group[name]
        colors: Counter[str] = Counter()
        for item in members:
            colors.update(item.colors)
        units.append(
            Unit(name, len(members), Counter(i.source for i in members), colors)
        )
    return units


def _variation(part: Counter[str], whole: Counter[str]) -> float:
    """Return the total variation distance between two count mixes (0 to 1)."""
    part_total, whole_total = sum(part.values()), sum(whole.values())
    if not part_total or not whole_total:
        return 0.0
    return 0.5 * sum(
        abs(part[key] / part_total - whole[key] / whole_total)
        for key in set(part) | set(whole)
    )


def _score(
    chosen: Sequence[Unit], target: int, sources: Counter[str], colors: Counter[str]
) -> float:
    """Score a candidate split part: 0 is perfect size and mix."""
    size = sum(unit.size for unit in chosen)
    part_sources: Counter[str] = Counter()
    part_colors: Counter[str] = Counter()
    for unit in chosen:
        part_sources.update(unit.sources)
        part_colors.update(unit.colors)
    return (
        abs(size - target) / max(target, 1)
        + _variation(part_sources, sources)
        + _variation(part_colors, colors)
    )


def choose_groups(
    units: Sequence[Unit],
    target: int,
    seed: int,
    stage: str,
    tries: int,
    whole: Sequence[Unit],
) -> list[Unit]:
    """Pick groups for one split: the best of ``tries`` random group orders.

    Each try shuffles the groups with its own seed (``<seed>:<stage>:<try>``)
    and adds every group that still fits under ``target`` images, like
    ``GroupShuffleSplit``. The try with the lowest score wins: the size error
    plus the source and color mix distance to ``whole``.

    Args:
        units: The groups to choose from.
        target: The number of images wanted.
        seed: The split seed.
        stage: ``test`` or ``val``, so the two stages use different orders.
        tries: How many orders to try.
        whole: All groups, whose mix the split should follow.

    Returns:
        The chosen groups, sorted by name.
    """
    sources: Counter[str] = Counter()
    colors: Counter[str] = Counter()
    for unit in whole:
        sources.update(unit.sources)
        colors.update(unit.colors)
    best: tuple[float, list[Unit]] | None = None
    for attempt in range(tries):
        order = list(units)
        random.Random(f"{seed}:{stage}:{attempt}").shuffle(order)
        chosen, size = [], 0
        for unit in order:
            if size + unit.size <= target:
                chosen.append(unit)
                size += unit.size
        score = _score(chosen, target, sources, colors)
        if best is None or score < best[0]:
            best = (score, chosen)
    return sorted(best[1] if best else [], key=lambda unit: unit.name)


def make_splits(
    items: Sequence[Item], seed: int, tries: int, frozen: Sequence[str] | None
) -> None:
    """Set every item's split: train, val, test, removed or excluded.

    Args:
        items: All items, with duplicates and groups assigned.
        seed: The split seed.
        tries: Random group orders tried per split.
        frozen: The frozen test ids, or None to choose a new test split.

    Raises:
        SplitError: If a frozen test image is no longer a kept image.
    """
    kept = [item for item in items if not item.duplicate_of]
    for item in items:
        item.split = REMOVED if item.duplicate_of else ""
    units = units_of(kept)
    test_target = round(len(kept) * TEST_FRACTION)
    val_target = round(len(kept) * VAL_FRACTION)
    if frozen is None:
        test_groups = {
            u.name for u in choose_groups(units, test_target, seed, TEST, tries, units)
        }
        test_ids = {item.image_id for item in kept if item.group_id in test_groups}
    else:
        by_id = {item.image_id: item for item in kept}
        missing = sorted(set(frozen) - set(by_id))
        if missing:
            raise SplitError(
                f"FROZEN TEST SPLIT BROKEN: {len(missing)} test images are no longer"
                f" kept images (first: {', '.join(missing[:3])}). They left the"
                " manifest, or were marked duplicates. Restore the data, or"
                " re-split on purpose with REFREEZE=1 if no model has used the"
                " test split yet."
            )
        test_ids = set(frozen)
        test_groups = {by_id[image_id].group_id for image_id in frozen}
    rest = [unit for unit in units if unit.name not in test_groups]
    val_groups = {
        u.name for u in choose_groups(rest, val_target, seed, VAL, tries, units)
    }
    for item in kept:
        if item.group_id in test_groups:
            item.split = TEST if item.image_id in test_ids else EXCLUDED
        else:
            item.split = VAL if item.group_id in val_groups else TRAIN


# --- Leakage check ----------------------------------------------------------------


@dataclass(frozen=True)
class Check:
    """One leakage check and its result."""

    name: str
    passed: bool
    detail: str


def _key_check(
    used: Sequence[Item], name: str, keys: Callable[[Item], Iterable[str]]
) -> Check:
    splits: dict[str, set[str]] = defaultdict(set)
    for item in used:
        for key in keys(item):
            splits[key].add(item.split)
    leaks = sorted(key for key, found in splits.items() if len(found) > 1)
    if leaks:
        shown = ", ".join(
            f"`{key}` ({'/'.join(sorted(splits[key]))})" for key in leaks[:5]
        )
        return Check(name, False, f"{len(leaks)} in two splits: {shown}")
    return Check(name, True, f"{len(splits)} checked, each in one split")


def leakage_checks(items: Sequence[Item], threshold: int) -> list[Check]:
    """Check, independently of how the split was made, that nothing leaks.

    Over the images in train, val and test: no group id, photo group,
    session, resistor value or sha256 is in two splits, and no two images in
    different splits are perceptual duplicates.

    Args:
        items: All items, with their splits set.
        threshold: The duplicate threshold in bits.

    Returns:
        One check per rule; all must pass.
    """
    used = [item for item in items if item.split in SPLIT_NAMES]
    checks = [
        _key_check(used, "no group in two splits", lambda i: [i.group_id]),
        _key_check(
            used, "no photo group in two splits", lambda i: [i.row["photo_group"]]
        ),
        _key_check(
            used,
            "no session in two splits",
            lambda i: [k for k in [i.key("session")] if k],
        ),
        _key_check(
            used,
            "no resistor value (per source) in two splits",
            lambda i: [k for k in [i.key("value")] if k],
        ),
        _key_check(
            used, "no identical file in two splits", lambda i: [i.row["sha256"]]
        ),
    ]
    values = np.array([item.phash for item in used], dtype=np.uint64)
    labels = np.array([item.split for item in used])
    closest = 65
    for i in range(len(used) - 1):
        other = labels[i + 1 :] != labels[i]
        if other.any():
            distances = np.bitwise_count(values[i + 1 :][other] ^ values[i])
            closest = min(closest, int(distances.min()))
    if closest == 65:
        detail = "fewer than two splits have images"
    else:
        detail = f"closest pair in different splits: {closest} bits apart"
    checks.append(
        Check(
            f"no near duplicate (<= {threshold} bits) in two splits",
            closest > threshold,
            detail,
        )
    )
    return checks


# --- Real-world test photos -------------------------------------------------------


@dataclass(frozen=True)
class RealPhoto:
    """One photo of the real-world test set, which is never trained on."""

    name: str
    sha256: str
    phash: int | None  # None if the image cannot be decoded
    error: str = ""  # why it cannot be decoded


def real_world_photos(folder: Path) -> list[RealPhoto]:
    """Hash every image file directly in the real-world folder.

    Args:
        folder: Normally ``data/real_world``. A missing folder has no photos.

    Returns:
        The photos, sorted by name. A photo that cannot be decoded still has
        its sha256, so a copy of it is still found.
    """
    if not folder.is_dir():
        return []
    photos = []
    for path in sorted(folder.iterdir()):
        if not (path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS):
            continue
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            photos.append(RealPhoto(path.name, sha256, hash_file(path)))
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as e:
            photos.append(
                RealPhoto(path.name, sha256, None, f"{type(e).__name__}: {e}")
            )
    return photos


def real_world_leaks(
    items: Iterable[Item], photos: Sequence[RealPhoto], threshold: int
) -> list[str]:
    """Find train and val images that are real-world test photos.

    An image counts as one if it has a real-world photo's sha256, if its
    original file name starts with ``rw_``, or if its pHash is at most
    ``threshold`` bits from a real-world photo's: a resized or re-saved copy,
    or another shot of the same scene.

    Args:
        items: Images with their splits; only train and val are checked.
        photos: The real-world photos.
        threshold: The duplicate threshold in bits.

    Returns:
        One sentence per train or val image that is a real-world photo.
    """
    by_sha256 = {photo.sha256: photo.name for photo in photos}
    hashed = [(photo.phash, photo.name) for photo in photos if photo.phash is not None]
    leaks = []
    for item in items:
        if item.split not in (TRAIN, VAL):
            continue
        path = item.row["original_path"]
        where = f"{item.split} image `{item.image_id}` (`{path}`)"
        if item.row["sha256"] in by_sha256:
            leaks.append(
                f"{where} is the real-world photo `{by_sha256[item.row['sha256']]}`"
            )
        elif PurePosixPath(path).name.lower().startswith(REAL_WORLD_PREFIX):
            leaks.append(
                f"{where} has a real-world photo's name (`{REAL_WORLD_PREFIX}`)"
            )
        else:
            distance, name = min(
                (((item.phash ^ value).bit_count(), name) for value, name in hashed),
                default=(64, ""),
            )
            if distance <= threshold:
                leaks.append(
                    f"{where} is {distance} bits from the real-world photo `{name}`"
                )
    return leaks


def real_world_check(
    items: Sequence[Item], photos: Sequence[RealPhoto], threshold: int
) -> Check:
    """Check that no real-world test photo is in train or val."""
    name = "no real-world test photo in train or val"
    leaks = real_world_leaks(items, photos, threshold)
    if leaks:
        return Check(name, False, f"{len(leaks)} found: " + "; ".join(leaks[:5]))
    return Check(
        name,
        True,
        f"{len(photos)} real-world photos checked: no train or val image is one"
        f" of them, a near duplicate (<= {threshold} bits) or named"
        f" `{REAL_WORLD_PREFIX}...`",
    )


# --- Inputs -----------------------------------------------------------------------


def read_manifest(path: Path) -> list[dict[str, str]]:
    """Read the converter's columns of ``data/manifest.csv``.

    Columns this script added on an earlier run are dropped and recomputed.

    Raises:
        SplitError: If the file or a converter column is missing, or an image
            id is listed twice.
    """
    try:
        with path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            missing = [
                c for c in MANIFEST_COLUMNS if c not in (reader.fieldnames or [])
            ]
            if missing:
                raise SplitError(
                    f"{path} lacks the columns {', '.join(missing)}; run `make convert`"
                )
            rows = [{c: row[c] for c in MANIFEST_COLUMNS} for row in reader]
    except FileNotFoundError as error:
        raise SplitError(f"{path} not found; run `make convert` first") from error
    repeated = [k for k, n in Counter(r["image_id"] for r in rows).items() if n > 1]
    if repeated:
        raise SplitError(f"{path} lists image ids twice: {', '.join(sorted(repeated))}")
    return rows


def image_file(canonical: Path, image_id: str) -> Path:
    """Find an image's copy in the canonical folder.

    Raises:
        SplitError: If there is none, so the manifest and folder disagree.
    """
    for folder in ("detection", "band", "full_value"):
        for path in sorted((canonical / folder / "images").glob(f"{image_id}.*")):
            return path
    for path in sorted((canonical / "colors").glob(f"*/{image_id}.png")):
        return path
    raise SplitError(f"no image for {image_id} in {canonical}; run `make convert`")


def label_facts(canonical: Path) -> tuple[Counter[str], dict[str, Counter[str]]]:
    """Count labelled objects and color crops per image id.

    Returns:
        Objects (YOLO label lines and color crops) per image id, and color
        crops per color per image id.
    """
    objects: Counter[str] = Counter()
    crops: dict[str, Counter[str]] = defaultdict(Counter)
    for folder in ("detection", "band"):
        for label in sorted((canonical / folder / "labels").glob("*.txt")):
            text = label.read_text(encoding="utf-8")
            objects[label.stem] += sum(1 for line in text.splitlines() if line.strip())
    for color in COLORS:
        for crop in sorted((canonical / "colors" / color).glob("*.png")):
            if match := _CROP_NAME.fullmatch(crop.stem):
                objects[match[1]] += 1
                crops[match[1]][color] += 1
    return objects, crops


def load_items(manifest: Path, canonical: Path) -> list[Item]:
    """Read the manifest, hash every image and count its labels and colors.

    Colors come from the image's color crops if it has any, else from its
    ``band_colors`` (the colors a value folder implies).
    """
    objects, crops = label_facts(canonical)
    items = []
    for row in read_manifest(manifest):
        image_id = row["image_id"]
        colors = crops.get(image_id) or Counter(row["band_colors"].split())
        items.append(
            Item(
                row,
                hash_file(image_file(canonical, image_id)),
                objects[image_id],
                Counter(colors),
            )
        )
    return items


# --- Outputs ----------------------------------------------------------------------


def manifest_text(items: Sequence[Item]) -> str:
    """Return the manifest with the converter's columns and this script's."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([*MANIFEST_COLUMNS, *SPLIT_COLUMNS])
    for item in items:
        writer.writerow(
            [
                *(item.row[column] for column in MANIFEST_COLUMNS),
                f"{item.phash:016x}",
                item.duplicate_of,
                item.duplicate_kind,
                item.duplicate_distance,
                item.group_id,
                item.split,
            ]
        )
    return buffer.getvalue()


def split_text(items: Iterable[Item], split: str) -> str:
    """Return one split list: its image ids, sorted, one per line."""
    ids = sorted(item.image_id for item in items if item.split == split)
    return "".join(f"{image_id}\n" for image_id in ids)


def _share(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "-"


def _is_negative(item: Item) -> bool:
    """Tell whether an image is a detector negative (no labelled object)."""
    return Task.DETECTION.value in item.row["tasks"].split(";") and not item.objects


def _task_counts(item: Item) -> Counter[str]:
    tasks = [task for task in item.row["tasks"].split(";") if task]
    return Counter([*tasks, *(["detection negatives"] if _is_negative(item) else [])])


def _split_table(
    used: Sequence[Item],
    label: str,
    keys: Sequence[str],
    count: Callable[[Item], Counter[str]],
    per_image: bool,
) -> list[str]:
    """Return counts per key and split, with shares in brackets.

    A share is of the split's images if ``per_image`` (an image can count
    under several keys), else of the split's column total.
    """
    totals = {split: Counter[str]() for split in SPLIT_NAMES}
    for item in used:
        totals[item.split].update(count(item))
    sums = {
        split: (
            sum(1 for item in used if item.split == split)
            if per_image
            else sum(totals[split].values())
        )
        for split in SPLIT_NAMES
    }
    lines = [f"| {label} | train | val | test |", "|---|--:|--:|--:|"]
    for key in keys:
        cells = " | ".join(
            f"{totals[s][key]:,} ({_share(totals[s][key], sums[s])})"
            for s in SPLIT_NAMES
        )
        lines.append(f"| {key} | {cells} |")
    return lines


def _group_kinds(items: Sequence[Item]) -> dict[str, str]:
    """Return the kind of key (value, session, photo) each group is named by."""
    return {
        key: kind for item in items for kind, key in item.keys if key == item.group_id
    }


def _groups_section(items: Sequence[Item], used: Sequence[Item]) -> list[str]:
    kinds = _group_kinds(items)
    sizes = Counter(item.group_id for item in used)
    split_of = {item.group_id: item.split for item in used}
    lines = [
        "",
        "## Groups",
        "",
        "Images are one group if they share a resistor value within a source,"
        " a session within a source (a date and counter in the name, or a"
        " folder), a photo group (copies of one photo, or one value folder), or"
        " a duplicate cluster. A group is named after its value, else its"
        " session, else its photo group, and goes to one split as a whole.",
        "",
        "| Named by | Groups | Images |",
        "|---|--:|--:|",
    ]
    for kind in KEY_ORDER:
        names = [name for name in sizes if kinds.get(name) == kind]
        lines.append(f"| {kind} | {len(names):,} | {sum(sizes[n] for n in names):,} |")
    largest = sorted(sizes, key=lambda name: (-sizes[name], name))[:5]
    lines += ["", "Largest groups:", "", "| Group | Images | Split |", "|---|--:|---|"]
    lines += [f"| `{n}` | {sizes[n]:,} | {split_of[n]} |" for n in largest]
    return lines


def _duplicates_section(
    items: Sequence[Item], clusters: Sequence[Cluster], threshold: int
) -> list[str]:
    removed = [item for item in items if item.duplicate_of]
    kinds = Counter(item.duplicate_kind for item in removed)
    by_id = {item.image_id: item for item in items}
    lines = [
        "",
        "## Duplicates",
        "",
        "Exact: the same sha256. Near: pHashes at most"
        f" {threshold} of 64 bits apart. Images are visited in keep order:"
        " frozen test images first, then the most labelled objects, the most"
        " pixels, the smallest id. An image is removed if it is a duplicate of"
        " an image kept before it, so every removed image is within the"
        " threshold of the image kept in its place, and kept images are more"
        " than the threshold apart. Duplicate pairs also join their images"
        " into clusters (transitively), and a cluster is always in one group."
        " Pairs on both sides of the threshold: `reports/dedupe_examples.png`.",
        "",
        "| Duplicates | Images |",
        "|---|--:|",
        f"| removed as exact duplicates | {kinds[EXACT]:,} |",
        f"| removed as near duplicates | {kinds[NEAR]:,} |",
        f"| in duplicate clusters ({len(clusters):,} clusters)"
        f" | {sum(len(c.members) for c in clusters):,} |",
    ]
    if not removed:
        return lines
    lines += [
        "",
        "| Removed | Kept in its place | Kind | Bits apart | Removed photo"
        " | Kept photo |",
        "|---|---|---|--:|---|---|",
    ]
    for item in sorted(removed, key=lambda i: (i.duplicate_of, i.image_id)):
        kept = by_id[item.duplicate_of]
        lines.append(
            f"| `{item.image_id}` | `{kept.image_id}` | {item.duplicate_kind} "
            f"| {item.duplicate_distance} | `{item.row['photo_group']}` "
            f"| `{kept.row['photo_group']}` |"
        )
    return lines


def render_report(
    items: Sequence[Item],
    clusters: Sequence[Cluster],
    checks: Sequence[Check],
    settings: tuple[int, int, int],
    freeze: str,
) -> str:
    """Return ``reports/split_report.md``.

    Args:
        items: All items, with duplicates, groups and splits set.
        clusters: The duplicate clusters.
        checks: The leakage checks.
        settings: The seed, the duplicate threshold and the tries per split.
        freeze: What happened to the frozen test list, in words.

    Returns:
        The report. It has no timestamps, so a rerun gives the same text.
    """
    seed, threshold, tries = settings
    kept = [item for item in items if not item.duplicate_of]
    used = [item for item in kept if item.split in SPLIT_NAMES]
    count = Counter(item.split for item in items)
    groups = {s: {i.group_id for i in used if i.split == s} for s in SPLIT_NAMES}
    targets = {
        TRAIN: 1 - TEST_FRACTION - VAL_FRACTION,
        VAL: VAL_FRACTION,
        TEST: TEST_FRACTION,
    }
    lines = [
        "# Split report",
        "",
        "Made by `scripts/dedupe_and_split.py` from `data/manifest.csv` with"
        f" seed {seed}, duplicate threshold {threshold} of 64 bits and {tries}"
        " tries per split. The same inputs and seed give the same split."
        " Lists: `data/splits/{train,val,test}.txt`.",
        "",
        "## Leakage check",
        "",
        "Run after the split, on the manifest's columns and the image hashes,"
        " independently of how the split was made. The last check compares"
        " train and val with the real-world test photos in `data/real_world/`.",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
        *(
            f"| {c.name} | {'passed' if c.passed else '**FAILED**'} | {c.detail} |"
            for c in checks
        ),
        "",
        f"Frozen test split: {freeze}",
        "",
        "## Sizes",
        "",
        "| Split | Images | Share of kept | Target | Groups |",
        "|---|--:|--:|--:|--:|",
        *(
            f"| {s} | {count[s]:,} | {_share(count[s], len(kept))} "
            f"| {targets[s]:.0%} | {len(groups[s]):,} |"
            for s in SPLIT_NAMES
        ),
        f"| {EXCLUDED} (in a test group, not in the frozen test) "
        f"| {count[EXCLUDED]:,} | {_share(count[EXCLUDED], len(kept))} | | |",
        f"| {REMOVED} (duplicates) | {count[REMOVED]:,} | | | |",
        f"| all images | {len(items):,} | | | |",
        "",
        "## Balance",
        "",
        "Counts per split. In brackets: for sources and tasks, the share of"
        " the split's images; for band colors, the share of the split's band"
        " color labels.",
        "",
        "### Sources",
        "",
        *_split_table(
            used,
            "Source",
            sorted({item.source for item in used}),
            lambda item: Counter([item.source]),
            per_image=True,
        ),
        "",
        "### Band colors",
        "",
    ]
    if any(item.colors for item in used):
        lines += _split_table(
            used, "Color", COLORS, lambda item: item.colors, per_image=False
        )
    else:
        lines.append(
            "No band color labels yet: no image has color crops or band colors,"
            " so the split could not be balanced by color."
        )
    lines += [
        "",
        "### Tasks",
        "",
        *_split_table(
            used,
            "Task",
            [*(task.value for task in Task), "detection negatives"],
            _task_counts,
            per_image=True,
        ),
        *_groups_section(items, used),
        *_duplicates_section(items, clusters, threshold),
    ]
    excluded = sorted(item.image_id for item in items if item.split == EXCLUDED)
    if excluded:
        lines += [
            "",
            "## Excluded",
            "",
            "These images share a group with the frozen test split but are not"
            " in it, so no split uses them:",
            "",
            *(f"- `{image_id}`" for image_id in excluded),
        ]
    return "\n".join(lines) + "\n"


# --- Duplicate examples -----------------------------------------------------------


def example_pairs(
    items: Sequence[Item], threshold: int, count: int = EXAMPLE_PAIRS
) -> list[tuple[int, int, int]]:
    """Pick pairs on both sides of the threshold, to judge it by eye.

    Half are removed images and the image kept in their place, with the
    largest distances (the hardest calls); half are pairs of kept images
    with the smallest distances (the closest misses). If one side has too
    few, the other fills in.

    Returns:
        ``(distance, i, j)`` pairs, sorted by distance. For a duplicate,
        ``i`` is the kept image and ``j`` the removed one.
    """
    index = {item.image_id: i for i, item in enumerate(items)}
    inside = sorted(
        (
            (int(item.duplicate_distance), index[item.duplicate_of], i)
            for i, item in enumerate(items)
            if item.duplicate_of
        ),
        key=lambda pair: (-pair[0], pair),
    )
    kept = [i for i, item in enumerate(items) if not item.duplicate_of]
    hashes = [items[i].phash for i in kept]
    outside = sorted(
        (distance, kept[a], kept[b])
        for distance, a, b in close_pairs(hashes, threshold + EXAMPLE_MARGIN)
        if distance > threshold
    )
    take = min(len(inside), max(count // 2, count - len(outside)))
    return sorted(inside[:take] + outside[: count - take])


def _thumbnail(path: Path, size: int) -> Image.Image:
    with Image.open(path) as image:
        image.draft("RGB", (size * 2, size * 2))
        upright = ImageOps.exif_transpose(image).convert("RGB")
    upright.thumbnail((size, size))
    return upright


def draw_examples(
    items: Sequence[Item],
    pairs: Sequence[tuple[int, int, int]],
    canonical: Path,
    threshold: int,
) -> Image.Image:
    """Draw image pairs side by side, each with its distance and verdict."""
    tile, pad, gap, caption, header, per_row = 170, 6, 18, 44, 64, 2
    pair_width = 2 * tile + pad
    rows = max(1, -(-len(pairs) // per_row))
    sheet = Image.new(
        "RGB",
        (gap + per_row * (pair_width + gap), header + rows * (tile + caption + gap)),
        GROUND,
    )
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.load_default(size=18)
    text = ImageFont.load_default(size=13)
    draw.text(
        (gap, 12),
        f"{len(pairs)} image pairs around the duplicate threshold"
        f" ({threshold} of 64 pHash bits)",
        fill=INK,
        font=title,
    )
    draw.text(
        (gap, 36),
        "Duplicates (copper, thick): the right image is removed. Kept pairs"
        " (navy, thin): both are kept. Under each image: its split.",
        fill=INK,
        font=text,
    )
    for n, (distance, i, j) in enumerate(pairs):
        left = gap + (n % per_row) * (pair_width + gap)
        top = header + (n // per_row) * (tile + caption + gap)
        duplicate = distance <= threshold
        outline = COPPER if duplicate else NAVY
        for k, index in enumerate((i, j)):
            x = left + k * (tile + pad)
            draw.rectangle([x, top, x + tile - 1, top + tile - 1], fill=TILE_FILL)
            thumb = _thumbnail(image_file(canonical, items[index].image_id), tile - 8)
            sheet.paste(
                thumb, (x + (tile - thumb.width) // 2, top + (tile - thumb.height) // 2)
            )
            width = 3 if duplicate else 1
            draw.rectangle(
                [x, top, x + tile - 1, top + tile - 1], outline=outline, width=width
            )
        verdict = (
            f"duplicates (<= {threshold})"
            if duplicate
            else f"both kept (> {threshold})"
        )
        draw.text(
            (left, top + tile + 4),
            f"{n + 1}. {distance} bits: {verdict}",
            fill=INK,
            font=text,
        )
        status = " | ".join(
            f"{items[x].split} {items[x].image_id[-6:]}" for x in (i, j)
        )
        draw.text((left, top + tile + 22), status, fill=INK, font=text)
    return sheet


# --- Command line -----------------------------------------------------------------


def _write(path: Path, data: bytes) -> None:
    """Write a file through a temporary file, so it is never half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def split_folder(
    args: argparse.Namespace,
) -> tuple[list[Item], list[Cluster], list[Check], list[str] | None]:
    """Run the four steps; raise instead of writing anything if a rule breaks.

    Returns:
        The items, the duplicate clusters, the leakage checks, and the
        frozen test ids (None if the test split is chosen now).

    Raises:
        FrozenSplitError: If the frozen test list changed.
        SplitError: If the inputs are inconsistent, a frozen test image is
            gone, or the leakage check fails.
    """
    frozen = None
    if (args.splits / FROZEN_FILE).exists() and not args.refreeze:
        frozen = verify_frozen_test(args.splits)
    items = load_items(args.manifest, args.canonical)
    clusters = find_duplicates(items, args.threshold, set(frozen or ()))
    assign_groups(items, clusters)
    make_splits(items, args.seed, args.tries, frozen)
    checks = [
        *leakage_checks(items, args.threshold),
        real_world_check(items, real_world_photos(args.real_world), args.threshold),
    ]
    failed = [check for check in checks if not check.passed]
    if failed:
        raise SplitError(
            "LEAKAGE CHECK FAILED, nothing written: "
            + "; ".join(f"{c.name}: {c.detail}" for c in failed)
        )
    return items, clusters, checks, frozen


def main(argv: Sequence[str] | None = None) -> int:
    """Deduplicate, group and split from the command line.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 on success; 1 if the frozen test list changed, the inputs are
        inconsistent or the leakage check fails. Usage errors exit with 2.
    """
    parser = argparse.ArgumentParser(
        description="Remove duplicates, group related images and split them."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--canonical", type=Path, default=DEFAULT_CANONICAL)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--examples", type=Path, default=DEFAULT_EXAMPLES)
    parser.add_argument(
        "--real-world",
        type=Path,
        default=DEFAULT_REAL_WORLD,
        help="the real-world test photos, which must not be in train or val",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=int, default=THRESHOLD)
    parser.add_argument("--tries", type=int, default=TRIES)
    parser.add_argument(
        "--refreeze",
        action="store_true",
        help="choose a new test split and freeze it; only before any model used it",
    )
    parser.add_argument(
        "--verify", action="store_true", help="only check the frozen test list"
    )
    args = parser.parse_args(argv)
    if not 0 <= args.threshold < 64:
        parser.error("--threshold must be 0 to 63 bits")
    if args.tries < 1:
        parser.error("--tries must be at least 1")
    try:
        if args.verify:
            ids = verify_frozen_test(args.splits)
            print(f"Frozen test split OK: {len(ids)} images match {FROZEN_FILE}.")
            return 0
        items, clusters, checks, frozen = split_folder(args)
    except (FrozenSplitError, SplitError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    for split in (TRAIN, VAL):
        _write(args.splits / f"{split}.txt", split_text(items, split).encode())
    test_data = split_text(items, TEST).encode()
    if frozen is None:
        _write(args.splits / TEST_FILE, test_data)
        _write(args.splits / FROZEN_FILE, frozen_line(test_data).encode())
        how = (
            "re-frozen by this run (`--refreeze`)"
            if args.refreeze
            else "frozen by this run"
        )
    else:
        how = "verified unchanged"
    freeze = f"{how}; `test.sha256` is `{frozen_line(test_data).split()[0]}`."
    settings = (args.seed, args.threshold, args.tries)
    _write(args.manifest, manifest_text(items).encode())
    report = render_report(items, clusters, checks, settings, freeze)
    _write(args.report, report.encode())
    examples = draw_examples(
        items, example_pairs(items, args.threshold), args.canonical, args.threshold
    )
    buffer = io.BytesIO()
    examples.save(buffer, format="PNG")
    _write(args.examples, buffer.getvalue())

    count = Counter(item.split for item in items)
    if args.refreeze:
        print("WARNING: the test split was chosen again and re-frozen (--refreeze).")
    print(
        f"Split: train {count[TRAIN]}, val {count[VAL]}, test {count[TEST]};"
        f" {count[REMOVED]} duplicates removed, {count[EXCLUDED]} excluded."
        f" Leakage check passed. Test split {how.split(' (')[0]}."
    )
    print(f"Report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
