"""Audit the raw datasets: list every image and describe how it is labelled.

The audit only reads. Files in the source folder are opened for reading and
never written, moved or renamed, and both outputs must be outside it:

- ``data/manifest_raw.csv``: one row per image (path, source, split, size,
  label format, label file, sha256).
- ``reports/data_audit.md``: a summary table; per source dataset the image
  count, file types, label format, class names, annotation type, image
  sizes and sample names; then the problems found.

Run it with ``make audit SRC=<folder>`` or
``uv run python scripts/audit_data.py --src <folder>``. The folder can also
come from the OHMSIGHT_SRC environment variable; it is never hard-coded.
How sources, splits and label formats are recognized:
docs/decisions/0008-data-audit.md.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import io
import json
import os
import posixpath
import re
import statistics
import sys
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any
from xml.etree import ElementTree

import yaml
from PIL import Image

from ohmsight.decode import (
    Color,
    InvalidBandsError,
    bands_to_value,
    format_resistance,
    format_tolerance,
    values_to_bands,
)
from ohmsight.decode.eseries import (
    PRIOR_STANDARD,
    is_standard,
    prior,
    series_for_tolerance,
)
from ohmsight.paths import DATA_DIR

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_SRC = "OHMSIGHT_SRC"
DEFAULT_MANIFEST = DATA_DIR / "manifest_raw.csv"
DEFAULT_REPORT = REPO_ROOT / "reports" / "data_audit.md"
MANIFEST_COLUMNS = (
    "path",
    "source",
    "split",
    "width",
    "height",
    "label_format",
    "label_file",
    "sha256",
)

IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp", ".heic"}
)
# The extensions each Pillow format may have; any other one is a problem.
FORMAT_EXTENSIONS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "JPEG": frozenset({".jpg", ".jpeg"}),
        "MPO": frozenset({".jpg", ".jpeg"}),  # phone JPEG with a second image
        "PNG": frozenset({".png"}),
        "BMP": frozenset({".bmp"}),
        "GIF": frozenset({".gif"}),
        "TIFF": frozenset({".tif", ".tiff"}),
        "WEBP": frozenset({".webp"}),
    }
)
# Folder names that mean a split, and the split they mean.
SPLITS: Mapping[str, str] = MappingProxyType(
    {
        "train": "train",
        "training": "train",
        "valid": "valid",
        "val": "valid",
        "validation": "valid",
        "test": "test",
        "testing": "test",
    }
)
# Folder names that only organize files, so they are never a class or source.
LAYOUT_DIRS = frozenset(
    {"images", "imgs", "img", "jpegimages", "labels", "annotations"}
)
SKIPPED_DIRS = frozenset({"__macosx"})
SYSTEM_FILES = frozenset({"thumbs.db", "desktop.ini"})  # and any ".name" file
NAMES_FILES = frozenset({"classes.txt", "obj.names"})
COLOR_NAMES = frozenset(color.value for color in Color)
COLOR_SYNONYMS: Mapping[str, str] = MappingProxyType(
    {"gray": "grey", "purple": "violet", "golden": "gold"}
)
ORIENTATION_TAG = 0x0112  # EXIF orientation: 1 is upright
COLOR_TYPO_CUTOFF = 0.75  # "yelow" -> "yellow" is 0.91; "blue" -> "black" 0.44
LOOK_ALIKE_CUTOFF = 0.85  # two class names this similar may be one typo
YOLO_SLACK = 1e-6  # normalized YOLO coordinates may be this far outside 0..1
BOX_SLACK = 1.0  # pixels a COCO or VOC box may reach past the image edge
SAMPLE_COUNT = 5
EXAMPLE_COUNT = 5
ACROSS_SOURCES = "across sources"  # problems that belong to no single source


class LabelFormat(StrEnum):
    """How an image is labelled, in the order the audit checks them."""

    COCO = "COCO json"
    VOC = "Pascal VOC xml"
    YOLO = "YOLO txt"
    FOLDER = "folder-per-class"
    FILENAME = "filename-encoded value"
    UNLABELED = "unlabeled"


class AnnotationType(StrEnum):
    """What a label tells about an image."""

    DETECTION = "detection"
    SEGMENTATION = "segmentation"
    BAND_COLOR = "band color"
    FULL_VALUE = "full value"
    IMAGE_CLASS = "image class"
    NONE = "none"


class Issue(StrEnum):
    """Kinds of problem, in the order the report lists them."""

    UNREADABLE_IMAGE = "unreadable image"
    WRONG_EXTENSION = "extension does not match the content"
    DUPLICATE = "identical files"
    REPEATED_ORIGINAL = "same original photo more than once"
    MIXED_FORMATS = "mixed label formats"
    MISSING_LABEL = "image without a label"
    MISSING_IMAGE = "label without an image"
    NO_OBJECTS = "image with no objects"
    BAD_ANNOTATION = "invalid annotation"
    MIXED_SHAPES = "boxes and outlines mixed"
    SIZE_MISMATCH = "image size differs from the label file"
    SUSPICIOUS_CLASS = "suspicious class name"
    UNUSED_CLASS = "class with no annotations"
    NONSTANDARD_VALUE = "not a preferred value"
    BAD_VALUE_LABEL = "value label does not fit"
    BAD_LOOKUP_ROW = "lookup table problem"
    EXIF_ROTATION = "EXIF rotation set"
    UNREADABLE_FILE = "unreadable label file"
    SKIPPED = "skipped system file"


# Why each kind of problem matters, printed once above its examples.
ISSUE_HELP: Mapping[Issue, str] = MappingProxyType(
    {
        Issue.UNREADABLE_IMAGE: "Pillow could not decode the file; it is unusable.",
        Issue.WRONG_EXTENSION: "The file holds another format than its extension.",
        Issue.DUPLICATE: (
            "The same bytes are saved more than once; all copies must share a split."
        ),
        Issue.REPEATED_ORIGINAL: (
            "The label file says these images come from one photo. Across splits,"
            " that leaks test images into training."
        ),
        Issue.MIXED_FORMATS: "One source uses several label formats.",
        Issue.MISSING_LABEL: "Other images in this source are labelled; this one not.",
        Issue.MISSING_IMAGE: "A label points to an image that is not in the folder.",
        Issue.NO_OBJECTS: (
            "Labelled with zero objects: a true negative (no resistor) or a"
            " forgotten label. Check a few by eye."
        ),
        Issue.BAD_ANNOTATION: (
            "An annotation cannot be read, has no area or is outside the image."
        ),
        Issue.MIXED_SHAPES: (
            "Some objects are also outlined (polygon or mask), others only boxed."
            " A detector needs boxes only."
        ),
        Issue.SIZE_MISMATCH: (
            "The label file gives another image size than the file has, so boxes"
            " may not line up."
        ),
        Issue.SUSPICIOUS_CLASS: (
            "A class name looks like a typo, a synonym, a placeholder or a number."
        ),
        Issue.UNUSED_CLASS: "A class is defined but never used.",
        Issue.NONSTANDARD_VALUE: (
            "Not a preferred (E-series) value for its tolerance. Real resistors"
            " almost always are, so check the photo."
        ),
        Issue.BAD_VALUE_LABEL: (
            "A value cannot be shown with its band count, or a folder and a file"
            " name disagree."
        ),
        Issue.BAD_LOOKUP_ROW: (
            "A row of a value-to-colors table does not decode to its value, or the"
            " table and the folders disagree."
        ),
        Issue.EXIF_ROTATION: "Viewers show it rotated; boxes may use either view.",
        Issue.UNREADABLE_FILE: "A JSON, XML, YAML or text file could not be read.",
        Issue.SKIPPED: "Hidden and system files and folders were not audited.",
    }
)


@dataclass(frozen=True)
class ValueLabel:
    """A resistor value read from a name such as ``4B-4K7-T5``."""

    ohms: Decimal
    tolerance: Decimal | None = None
    band_count: int | None = None

    def describe(self) -> str:
        """Return the value in words, such as ``4.7 kΩ ±5%, 4 bands``."""
        text = format_resistance(self.ohms)
        if self.tolerance is not None:
            text += f" {format_tolerance(self.tolerance)}"
        if self.band_count is not None:
            text += f", {self.band_count} bands"
        return text


@dataclass(frozen=True)
class Problem:
    """One problem found, and the source dataset it belongs to."""

    source: str
    issue: Issue
    detail: str


@dataclass
class ImageInfo:
    """What the audit learned about one image."""

    path: PurePosixPath  # relative to the source folder
    source: str
    split: str
    sha256: str = ""
    width: int | None = None
    height: int | None = None
    pil_format: str | None = None
    exif_orientation: int | None = None
    error: str | None = None
    label_format: LabelFormat = LabelFormat.UNLABELED
    label_file: str = ""


@dataclass
class SourceAudit:
    """Everything the audit found in one source dataset."""

    name: str
    images: list[ImageInfo] = field(default_factory=list)
    file_types: Counter[str] = field(default_factory=Counter)
    label_files: dict[LabelFormat, list[str]] = field(default_factory=dict)
    classes: Counter[str] = field(default_factory=Counter)
    class_unit: str = "images"
    annotation_types: set[AnnotationType] = field(default_factory=set)
    objects: int = 0
    boxed: int = 0
    outlined: int = 0
    notes: list[str] = field(default_factory=list)
    problems: list[Problem] = field(default_factory=list)

    def add(self, issue: Issue, detail: str) -> None:
        """Record a problem in this source."""
        self.problems.append(Problem(self.name, issue, detail))


@dataclass
class Audit:
    """The result of auditing one folder."""

    root_name: str
    sources: list[SourceAudit]
    problems: list[Problem]  # problems that span sources (duplicates, skips)

    def all_problems(self) -> list[Problem]:
        """Return every problem, per source first, then those across sources."""
        return [p for s in self.sources for p in s.problems] + self.problems


# --- Names: values, colors, sources and splits --------------------------------

_TOKEN_SEPARATORS = re.compile(r"[\s_\-()\[\],+]+")
_RKM = re.compile(r"(\d+)([RrKkMG])(\d*)")  # IEC 60062 RKM code: 4K7, 1R2, 2M2
_WITH_OHM = re.compile(r"(\d+(?:\.\d+)?)([kKMG]?)(?:[oO][hH][mM][sS]?|Ω|Ω)")
_DECIMAL_PREFIX = re.compile(r"(\d+\.\d+)([kKMG])")  # 4.7k
_BAND_COUNT = re.compile(r"([3-6])[bB]")  # 4B
_TOLERANCE = re.compile(r"[tT](\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)%")  # T5 or 5%
_PREFIXES: Mapping[str, int] = MappingProxyType(
    {"": 1, "R": 1, "K": 10**3, "M": 10**6, "G": 10**9}
)


def parse_ohms(token: str) -> Decimal | None:
    """Read a resistance from one name token.

    Accepts RKM codes (``4K7``, ``1R2``, ``100K``, ``2M2``), values with a
    unit (``220ohm``, ``4.7kOhms``) and decimal values with a prefix
    (``4.7k``). Bare numbers such as ``220`` are ignored, because file names
    are often numbered. A lowercase ``m`` is not read as mega.

    Args:
        token: One part of a name, such as ``4K7`` from ``4B-4K7-T5``.

    Returns:
        The value in ohms, or None if the token is not a value.
    """
    if match := _RKM.fullmatch(token):
        whole, letter, fraction = match.groups()
        return Decimal(f"{whole}.{fraction or '0'}") * _PREFIXES[letter.upper()]
    if match := (_WITH_OHM.fullmatch(token) or _DECIMAL_PREFIX.fullmatch(token)):
        number, letter = match.groups()
        return Decimal(number) * _PREFIXES[letter.upper()]
    return None


def parse_value_label(text: str) -> ValueLabel | None:
    """Read a value label from a folder or file name.

    The name is split at spaces, ``_``, ``-`` and brackets. The first value
    token gives the resistance; ``4B`` gives the band count, ``T5`` or ``5%``
    the tolerance. ``4B-4K7-T5`` is 4.7 kΩ ±5% with 4 bands.

    Args:
        text: A folder name or a file name without its extension.

    Returns:
        The label, or None if the name holds no value above 0 Ω.
    """
    ohms: Decimal | None = None
    tolerance: Decimal | None = None
    band_count: int | None = None
    for token in _TOKEN_SEPARATORS.split(text):
        value = parse_ohms(token) if ohms is None else None
        if value is not None and value > 0:
            ohms = value
        elif match := _BAND_COUNT.fullmatch(token):
            band_count = int(match[1])
        elif match := _TOLERANCE.fullmatch(token):
            tolerance = Decimal(match[1] or match[2])
    return None if ohms is None else ValueLabel(ohms, tolerance, band_count)


def canonical_color(name: str) -> str | None:
    """Return the band color a class name means, or None.

    Case and surrounding spaces are ignored, and ``gray``, ``purple`` and
    ``golden`` mean grey, violet and gold.
    """
    key = name.strip().casefold()
    key = COLOR_SYNONYMS.get(key, key)
    return key if key in COLOR_NAMES else None


def _name_key(name: str) -> str:
    """Compare names without case, spaces, ``_`` or ``-``."""
    return re.sub(r"[\s_\-]+", "", name.casefold())


def class_name_problems(names: Iterable[str]) -> list[str]:
    """Find class names that look like typos, synonyms or placeholders.

    Args:
        names: The class names of one source dataset.

    Returns:
        One sentence per suspicious name or pair of names.
    """
    unique = sorted(set(names))
    problems: list[str] = []
    by_key: dict[str, list[str]] = defaultdict(list)
    for name in unique:
        by_key[_name_key(name)].append(name)
        key = name.strip().casefold()
        if name != name.strip():
            problems.append(f"`{name}` has spaces at the start or end")
        if key in COLOR_SYNONYMS:
            problems.append(f"`{name}` is another name for `{COLOR_SYNONYMS[key]}`")
        elif key not in COLOR_NAMES and (
            close := difflib.get_close_matches(
                key, sorted(COLOR_NAMES), n=1, cutoff=COLOR_TYPO_CUTOFF
            )
        ):
            problems.append(f"`{name}` looks like a misspelling of `{close[0]}`")
        if key.isdigit():
            problems.append(
                f"`{name}` is only a number: the real class names may be missing"
            )
    problems.extend(
        "one name written differently: " + ", ".join(f"`{n}`" for n in group)
        for group in by_key.values()
        if len(group) > 1
    )
    # Values (4B-10K-T5 vs 4B-100K-T5) and colors are expected to look alike.
    words = [
        name
        for name in unique
        if canonical_color(name) is None
        and parse_value_label(name) is None
        and not name.strip().isdigit()
    ]
    for i, first in enumerate(words):
        for second in words[i + 1 :]:
            similar = difflib.SequenceMatcher(
                None, first.casefold(), second.casefold()
            ).ratio()
            if _name_key(first) != _name_key(second) and similar >= LOOK_ALIKE_CUTOFF:
                problems.append(f"`{first}` and `{second}` look alike: a typo?")
    return problems


def value_problems(label: ValueLabel, where: str) -> list[tuple[Issue, str]]:
    """Check that a value label is a real, showable resistor value.

    Uses the same rule as the decoder's prior: a value counts as standard if
    it is in the E series its tolerance implies or in a coarser one.

    Args:
        label: The value label.
        where: Where it was found, for the message.

    Returns:
        The problems, as (issue, sentence) pairs; empty if none.
    """
    found: list[tuple[Issue, str]] = []
    text = f"{where} ({label.describe()})"
    tolerance, band_count = label.tolerance, label.band_count
    if tolerance is not None and tolerance <= 0:
        return [(Issue.BAD_VALUE_LABEL, f"{text}: a tolerance must be above 0%")]
    if tolerance is not None:
        if prior(label.ohms, tolerance) < PRIOR_STANDARD:
            series = series_for_tolerance(tolerance)
            found.append(
                (Issue.NONSTANDARD_VALUE, f"{text} is not in {series} or coarser")
            )
    elif not is_standard(label.ohms):
        found.append((Issue.NONSTANDARD_VALUE, f"{text} is not in any E series"))
    # 6 bands also need a tempco, which names do not give.
    if tolerance is not None and band_count is not None and band_count < 6:
        try:
            values_to_bands(label.ohms, tolerance, band_count)
        except ValueError as error:
            found.append((Issue.BAD_VALUE_LABEL, f"{text} cannot be shown: {error}"))
    return found


def _is_structural(folder: str) -> bool:
    """Tell whether a folder name only organizes files (split or layout)."""
    key = folder.casefold()
    return key in SPLITS or key in LAYOUT_DIRS


def source_of(path: PurePosixPath, root_name: str) -> tuple[str, PurePosixPath]:
    """Name the source dataset a file belongs to, and that dataset's folder.

    Each top-level folder is one source dataset. Split and layout folders at
    the top (``train``, ``valid``, ``images``, ...) are parts of one dataset
    that sits directly in the audited folder, so they share its name.

    Args:
        path: The file, relative to the audited folder.
        root_name: The audited folder's name.

    Returns:
        The source name and its folder (``.`` for the audited folder).
    """
    folders = path.parts[:-1]
    if folders and not _is_structural(folders[0]):
        return folders[0], PurePosixPath(folders[0])
    return root_name, PurePosixPath(".")


def split_of(path: PurePosixPath) -> str:
    """Return ``train``, ``valid`` or ``test`` from a split folder, or ``""``."""
    for folder in path.parts[:-1]:
        if folder.casefold() in SPLITS:
            return SPLITS[folder.casefold()]
    return ""


def _layout_key(folder: PurePosixPath) -> tuple[str, ...]:
    """Match label and image folders: ``labels/train`` is ``images/train``."""
    return tuple(
        "*" if part.casefold() in LAYOUT_DIRS else part for part in folder.parts
    )


def _code(text: object) -> str:
    """Format text as inline Markdown code."""
    return "`" + str(text).replace("`", "'") + "`"


# --- Reading files -------------------------------------------------------------


def walk(src: Path) -> tuple[list[PurePosixPath], list[PurePosixPath]]:
    """List the files to audit, and the system files and folders skipped.

    Hidden names (``.DS_Store``, ``._photo.jpg``), ``__MACOSX`` folders,
    ``Thumbs.db`` and ``desktop.ini`` are skipped. Links to folders are not
    followed.

    Args:
        src: The folder to audit.

    Returns:
        The files and the skipped entries, relative to ``src``, sorted.
    """
    files: list[PurePosixPath] = []
    skipped: list[PurePosixPath] = []
    for folder, dirnames, filenames in os.walk(src):
        here = PurePosixPath(Path(folder).relative_to(src).as_posix())
        kept = []
        for name in sorted(dirnames):
            if name.startswith(".") or name.casefold() in SKIPPED_DIRS:
                skipped.append(here / name)
            else:
                kept.append(name)
        dirnames[:] = kept
        for name in filenames:
            if name.startswith(".") or name.casefold() in SYSTEM_FILES:
                skipped.append(here / name)
            else:
                files.append(here / name)
    return sorted(files), sorted(skipped)


def read_image(src: Path, path: PurePosixPath, source: str) -> ImageInfo:
    """Hash and fully decode one image, recording any error.

    The file is read once into memory; Pillow decodes every pixel, so a
    truncated file is caught, not only a bad header.

    Args:
        src: The audited folder.
        path: The image, relative to ``src``.
        source: The source dataset name.

    Returns:
        What was learned. ``error`` is set if the image cannot be decoded.
    """
    info = ImageInfo(path, source, split_of(path))
    try:
        data = (src / path).read_bytes()
    except OSError as error:
        info.error = f"cannot read the file: {error}"
        return info
    info.sha256 = hashlib.sha256(data).hexdigest()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                info.width, info.height = image.size
                info.pil_format = image.format
                orientation = image.getexif().get(ORIENTATION_TAG)
                if isinstance(orientation, int):
                    info.exif_orientation = orientation
                image.load()
    except (
        OSError,  # includes "cannot identify image file" and truncated files
        SyntaxError,  # Pillow raises it for some broken headers
        ValueError,
        EOFError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as error:
        info.error = f"{type(error).__name__}: {error}"
    return info


def _lookup_table(data: Any) -> dict[str, list[str]] | None:
    """Return a value-to-colors table such as ``{"4700": ["yellow", ...]}``."""
    if not isinstance(data, dict) or not data:
        return None
    rows: dict[str, list[str]] = {}
    for key, colors in data.items():
        if not isinstance(colors, list) or not colors:
            return None
        if not all(isinstance(color, str) for color in colors):
            return None
        rows[str(key)] = colors
    known = sum(canonical_color(c) is not None for row in rows.values() for c in row)
    total = sum(len(row) for row in rows.values())
    return rows if known >= 0.8 * total else None


def _is_coco(data: Any) -> bool:
    """Tell whether parsed JSON is a COCO annotation file."""
    return (
        isinstance(data, dict)
        and isinstance(data.get("images"), list)
        and isinstance(data.get("categories"), list)
        and isinstance(data.get("annotations", []), list)
    )


def _number(value: Any) -> float | None:
    """Return a JSON or XML number as a float, or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _class_id(key: Any) -> int | str:
    """Return a YAML class id as an int when it is one, else as text."""
    if isinstance(key, int) and not isinstance(key, bool):
        return key
    text = str(key).strip()
    return int(text) if text.isdigit() else text


def _sizes_match(info: ImageInfo, width: Any, height: Any) -> bool:
    """Tell whether a label file's image size fits the actual image.

    Accepts the size after EXIF rotation, since labelling tools may use it.
    """
    if info.width is None or info.height is None:
        return True  # unreadable images are reported on their own
    given = (_number(width), _number(height))
    actual = (float(info.width), float(info.height))
    rotated = info.exif_orientation in (5, 6, 7, 8)
    return given == actual or (rotated and given == actual[::-1])


# --- One source dataset ---------------------------------------------------------


class _SourceScanner:
    """Finds the labels of one source dataset and the problems with them."""

    def __init__(
        self,
        src: Path,
        audit: SourceAudit,
        root: PurePosixPath,
        files: list[PurePosixPath],
        images: dict[PurePosixPath, ImageInfo],
    ) -> None:
        self.src = src
        self.audit = audit
        self.root = root
        self.files = files
        self.images = images
        self.found: dict[PurePosixPath, dict[LabelFormat, str]] = defaultdict(dict)
        self.by_key: dict[tuple[tuple[str, ...], str], list[PurePosixPath]] = (
            defaultdict(list)
        )
        self.by_name: dict[str, list[PurePosixPath]] = defaultdict(list)
        for path in sorted(images):
            self.by_key[(_layout_key(path.parent), path.stem)].append(path)
            self.by_name[path.name].append(path)
        self.names: dict[PurePosixPath, tuple[PurePosixPath, list[str]]] = {}
        self.tables: list[tuple[PurePosixPath, dict[str, list[str]]]] = []
        self.originals: dict[str, list[PurePosixPath]] = defaultdict(list)
        self.folder_values: dict[str, ValueLabel] = {}
        self.image_kinds: set[AnnotationType] = set()

    def run(self) -> None:
        """Read every label file, label every image, then check the source."""
        by_suffix: dict[str, list[PurePosixPath]] = defaultdict(list)
        for path in self.files:
            by_suffix[path.suffix.lower()].append(path)
        for path in by_suffix[".yaml"] + by_suffix[".yml"]:
            self._yaml(path)
        texts = []
        for path in by_suffix[".txt"] + by_suffix[".names"]:
            if path.name.casefold() in NAMES_FILES or path.suffix.lower() == ".names":
                self._names_file(path)
            else:
                texts.append(path)
        for path in by_suffix[".json"]:
            self._json(path)
        for path in by_suffix[".xml"]:
            self._xml(path)
        for path in texts:
            self._txt(path)
        known = IMAGE_EXTENSIONS | {".yaml", ".yml", ".txt", ".names", ".json", ".xml"}
        for suffix in sorted(set(by_suffix) - known):
            for path in by_suffix[suffix]:
                self.audit.notes.append(f"{_code(path)}: other file, not read")
        self._label_images()
        self._check_tables()
        self._check_source()

    # -- Label files

    def _read_text(self, path: PurePosixPath) -> str | None:
        try:
            return (self.src / path).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as error:
            self.audit.add(Issue.UNREADABLE_FILE, f"{_code(path)}: {error}")
            return None

    def _found_label(
        self, image: PurePosixPath, label_format: LabelFormat, label: PurePosixPath
    ) -> None:
        self.found[image].setdefault(label_format, str(label))
        files = self.audit.label_files.setdefault(label_format, [])
        if str(label) not in files:
            files.append(str(label))

    def _image_for(self, label: PurePosixPath) -> PurePosixPath | None:
        """Find the image a YOLO or VOC label file belongs to."""
        matches = self.by_key.get((_layout_key(label.parent), label.stem), [])
        return matches[0] if matches else None

    def _class_names_for(self, label: PurePosixPath) -> tuple[str, list[str]] | None:
        """Find the nearest names file (data.yaml, classes.txt) above a label."""
        for folder in label.parents:
            if folder in self.names:
                names_file, names = self.names[folder]
                return str(names_file), names
        return None

    def _yaml(self, path: PurePosixPath) -> None:
        text = self._read_text(path)
        if text is None:
            return
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as error:
            self.audit.add(Issue.UNREADABLE_FILE, f"{_code(path)}: {error}")
            return
        raw = data.get("names") if isinstance(data, dict) else None
        if not isinstance(data, dict) or not isinstance(raw, list | dict):
            self.audit.notes.append(f"{_code(path)}: YAML file without class names")
            return
        if isinstance(raw, list):
            names = [str(name) for name in raw]
        else:  # {0: resistor, 1: capacitor}
            by_id = {_class_id(key): str(name) for key, name in raw.items()}
            if sorted(by_id, key=str) != sorted(range(len(raw)), key=str):
                self.audit.add(
                    Issue.SUSPICIOUS_CLASS,
                    f"{_code(path)}: class ids are not 0 to {len(raw) - 1}",
                )
                names = list(by_id.values())
            else:
                names = [by_id[i] for i in range(len(raw))]
        count = data.get("nc")
        if count is not None and count != len(names):
            self.audit.add(
                Issue.SUSPICIOUS_CLASS,
                f"{_code(path)} says nc: {count} but lists {len(names)} names",
            )
        self.names.setdefault(path.parent, (path, names))
        self.audit.notes.append(f"{_code(path)}: YOLO class names ({len(names)})")

    def _names_file(self, path: PurePosixPath) -> None:
        text = self._read_text(path)
        if text is not None:
            names = [line.strip() for line in text.splitlines() if line.strip()]
            self.names.setdefault(path.parent, (path, names))
            self.audit.notes.append(f"{_code(path)}: class names ({len(names)})")

    def _json(self, path: PurePosixPath) -> None:
        text = self._read_text(path)
        if text is None:
            return
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            self.audit.add(Issue.UNREADABLE_FILE, f"{_code(path)}: {error}")
            return
        if _is_coco(data):
            self._coco(path, data)
        elif (table := _lookup_table(data)) is not None:
            self.tables.append((path, table))
            self.audit.notes.append(
                f"{_code(path)}: value-to-colors lookup table, {len(table)} rows"
            )
        else:
            self.audit.notes.append(f"{_code(path)}: JSON file, not a known format")

    def _coco_image(self, base: PurePosixPath, file_name: str) -> PurePosixPath | None:
        """Find the image a COCO ``file_name`` names, relative to the JSON."""
        name = file_name.replace("\\", "/")
        exact = PurePosixPath(posixpath.normpath((base / name).as_posix()))
        if exact in self.images:
            return exact
        # Some exports keep images in a subfolder or drop the folder part.
        inside = [
            image
            for image in self.by_name.get(PurePosixPath(name).name, [])
            if image.parts[: len(base.parts)] == base.parts
        ]
        return inside[0] if len(inside) == 1 else None

    def _coco(self, path: PurePosixPath, data: dict[str, Any]) -> None:
        audit = self.audit
        categories = {
            c["id"]: c for c in data["categories"] if isinstance(c, dict) and "id" in c
        }
        names = {cid: str(c.get("name", cid)) for cid, c in categories.items()}
        used: Counter[Any] = Counter()
        by_image: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for annotation in data.get("annotations", []):
            if isinstance(annotation, dict):
                by_image[annotation.get("image_id")].append(annotation)
            else:
                audit.add(
                    Issue.BAD_ANNOTATION, f"{_code(path)}: annotation not an object"
                )
        listed: set[Any] = set()
        for entry in data["images"]:
            file_name = entry.get("file_name") if isinstance(entry, dict) else None
            if not isinstance(file_name, str):
                audit.add(
                    Issue.BAD_ANNOTATION, f"{_code(path)}: image without file_name"
                )
                continue
            listed.add(entry.get("id"))
            image = self._coco_image(path.parent, file_name)
            if image is None:
                audit.add(
                    Issue.MISSING_IMAGE, f"{_code(path)} lists {_code(file_name)}"
                )
                continue
            self._found_label(image, LabelFormat.COCO, path)
            info = self.images[image]
            if not _sizes_match(info, entry.get("width"), entry.get("height")):
                audit.add(
                    Issue.SIZE_MISMATCH,
                    f"{_code(image)}: {_code(path)} says "
                    f"{entry.get('width')}x{entry.get('height')}, "
                    f"the file is {info.width}x{info.height}",
                )
            annotations = by_image.get(entry.get("id"), [])
            if not annotations:
                audit.add(Issue.NO_OBJECTS, _code(image))
            for annotation in annotations:
                category = annotation.get("category_id")
                if category not in names:
                    audit.add(
                        Issue.BAD_ANNOTATION,
                        f"{_code(image)}: unknown category id {category}",
                    )
                    continue
                used[category] += 1
                self._coco_shape(image, annotation, entry)
            extra = entry.get("extra")
            original = extra.get("name") if isinstance(extra, dict) else None
            if isinstance(original, str):
                self.originals[original].append(image)
        unlisted = sum(
            len(annotations)
            for image_id, annotations in by_image.items()
            if image_id not in listed
        )
        if unlisted:
            audit.add(
                Issue.BAD_ANNOTATION,
                f"{_code(path)}: {unlisted} annotations point to unlisted image ids",
            )
        parents = {str(c.get("supercategory")) for c in categories.values()}
        for category, name in names.items():
            audit.classes[name] += used[category]
            if used[category]:
                continue
            detail = f"{_code(name)} (id {category}) in {_code(path)}"
            if name in parents:
                children = sorted(
                    names[c]
                    for c, v in categories.items()
                    if v.get("supercategory") == name
                )
                detail += (
                    " is only the parent category of "
                    + ", ".join(_code(c) for c in children)
                    + ". Roboflow adds the project name this way; it can be ignored."
                )
            audit.add(Issue.UNUSED_CLASS, detail)

    def _coco_shape(
        self, image: PurePosixPath, annotation: dict[str, Any], entry: dict[str, Any]
    ) -> None:
        audit = self.audit
        audit.objects += 1
        segmentation = annotation.get("segmentation")
        if (isinstance(segmentation, list) and any(segmentation)) or isinstance(
            segmentation, dict
        ):
            audit.outlined += 1
        box = annotation.get("bbox")
        numbers = [_number(v) for v in box] if isinstance(box, list) else []
        if len(numbers) != 4 or None in numbers:
            audit.add(
                Issue.BAD_ANNOTATION, f"{_code(image)}: box {box} is not 4 numbers"
            )
            return
        audit.boxed += 1
        x, y, w, h = (float(v) for v in numbers if v is not None)
        width, height = _number(entry.get("width")), _number(entry.get("height"))
        if w <= 0 or h <= 0:
            audit.add(Issue.BAD_ANNOTATION, f"{_code(image)}: box {box} has no area")
        elif (
            width is not None
            and height is not None
            and (
                x < -BOX_SLACK
                or y < -BOX_SLACK
                or x + w > width + BOX_SLACK
                or y + h > height + BOX_SLACK
            )
        ):
            audit.add(
                Issue.BAD_ANNOTATION,
                f"{_code(image)}: box {box} reaches outside the "
                f"{width:g}x{height:g} image",
            )

    def _xml(self, path: PurePosixPath) -> None:
        try:
            root = ElementTree.parse(self.src / path).getroot()
        except (OSError, ElementTree.ParseError) as error:
            self.audit.add(Issue.UNREADABLE_FILE, f"{_code(path)}: {error}")
            return
        if root.tag != "annotation":
            self.audit.notes.append(f"{_code(path)}: XML file, not Pascal VOC")
            return
        image = self._image_for(path)
        if image is None:
            filename = root.findtext("filename") or path.stem
            self.audit.add(
                Issue.MISSING_IMAGE, f"{_code(path)} is for {_code(filename)}"
            )
            return
        self._found_label(image, LabelFormat.VOC, path)
        info = self.images[image]
        size = root.find("size")
        if size is not None and not _sizes_match(
            info, size.findtext("width"), size.findtext("height")
        ):
            self.audit.add(
                Issue.SIZE_MISMATCH,
                f"{_code(image)}: {_code(path)} says "
                f"{size.findtext('width')}x{size.findtext('height')}, "
                f"the file is {info.width}x{info.height}",
            )
        objects = root.findall("object")
        if not objects:
            self.audit.add(Issue.NO_OBJECTS, _code(image))
        for item in objects:
            name = (item.findtext("name") or "").strip()
            if not name:
                self.audit.add(
                    Issue.BAD_ANNOTATION, f"{_code(path)}: object without name"
                )
                continue
            self.audit.classes[name] += 1
            self.audit.objects += 1
            if item.find("polygon") is not None:
                self.audit.outlined += 1
            box = item.find("bndbox")
            corners = [
                _number(box.findtext(tag)) if box is not None else None
                for tag in ("xmin", "ymin", "xmax", "ymax")
            ]
            if None in corners:
                self.audit.add(
                    Issue.BAD_ANNOTATION, f"{_code(path)}: {_code(name)} has no box"
                )
                continue
            self.audit.boxed += 1
            xmin, ymin, xmax, ymax = (float(c) for c in corners if c is not None)
            if xmax <= xmin or ymax <= ymin:
                self.audit.add(
                    Issue.BAD_ANNOTATION,
                    f"{_code(path)}: {_code(name)} box has no area",
                )

    def _txt(self, path: PurePosixPath) -> None:
        text = self._read_text(path)
        if text is None:
            return
        lines = [line.split() for line in text.splitlines() if line.strip()]
        numeric = bool(lines) and all(
            _number(token) is not None for tokens in lines for token in tokens
        )
        image = self._image_for(path)
        if image is None:
            if numeric:
                self.audit.add(Issue.MISSING_IMAGE, f"{_code(path)} has no image")
            else:
                self.audit.notes.append(f"{_code(path)}: text file, not a label")
            return
        self._found_label(image, LabelFormat.YOLO, path)
        if not lines:
            self.audit.add(Issue.NO_OBJECTS, _code(image))
        found = self._class_names_for(path)
        for number, tokens in enumerate(lines, 1):
            self._yolo_line(path, number, tokens, found)

    def _yolo_line(
        self,
        path: PurePosixPath,
        number: int,
        tokens: list[str],
        names: tuple[str, list[str]] | None,
    ) -> None:
        audit = self.audit
        where = f"{_code(path)} line {number}"
        values = [_number(token) for token in tokens]
        polygon = len(values) >= 7 and len(values) % 2 == 1
        if (len(values) != 5 and not polygon) or None in values:
            audit.add(
                Issue.BAD_ANNOTATION,
                f"{where}: expected 'class x y w h' or a polygon, got {tokens}",
            )
            return
        class_id, *coordinates = (float(v) for v in values if v is not None)
        if class_id < 0 or not class_id.is_integer():
            audit.add(
                Issue.BAD_ANNOTATION, f"{where}: class id {tokens[0]} is not 0, 1, ..."
            )
            return
        index = int(class_id)
        if names is not None and index >= len(names[1]):
            audit.add(
                Issue.BAD_ANNOTATION,
                f"{where}: class id {index}, but {_code(names[0])} lists "
                f"{len(names[1])} names",
            )
            return
        if any(not -YOLO_SLACK <= c <= 1 + YOLO_SLACK for c in coordinates):
            audit.add(Issue.BAD_ANNOTATION, f"{where}: coordinates outside 0 to 1")
            return
        if not polygon and (coordinates[2] <= 0 or coordinates[3] <= 0):
            audit.add(Issue.BAD_ANNOTATION, f"{where}: box has no area")
            return
        audit.classes[names[1][index] if names is not None else str(index)] += 1
        audit.objects += 1
        if polygon:
            audit.outlined += 1
        else:
            audit.boxed += 1

    # -- Images without a label file

    def _class_folders(self) -> set[PurePosixPath]:
        """Find folders whose names are the class of the images inside.

        A folder counts if it holds images, is not a split or layout folder,
        and has at least one sibling like it.
        """
        candidates = {
            image.parent
            for image in self.images
            if image.parent != self.root
            and image.parent.name
            and not _is_structural(image.parent.name)
        }
        by_parent: dict[PurePosixPath, list[PurePosixPath]] = defaultdict(list)
        for folder in candidates:
            by_parent[folder.parent].append(folder)
        return {f for group in by_parent.values() if len(group) >= 2 for f in group}

    def _label_images(self) -> None:
        class_folders = self._class_folders()
        checked: set[str] = set()
        for path in sorted(self.images):
            info = self.images[path]
            formats = self.found.get(path, {})
            if formats:
                info.label_format = min(formats, key=list(LabelFormat).index)
                info.label_file = formats[info.label_format]
                if len(formats) > 1:
                    self.audit.add(
                        Issue.MIXED_FORMATS,
                        f"{_code(path)} has labels in "
                        + " and ".join(str(f) for f in formats),
                    )
                continue
            if path.parent in class_folders:
                info.label_format = LabelFormat.FOLDER
                self._folder_label(path, checked)
            elif (label := parse_value_label(path.stem)) is not None:
                info.label_format = LabelFormat.FILENAME
                name = label.describe()
                self.audit.classes[name] += 1
                self.image_kinds.add(AnnotationType.FULL_VALUE)
                if name not in checked:
                    checked.add(name)
                    for issue, detail in value_problems(label, f"file {_code(path)}"):
                        self.audit.add(issue, detail)

    def _folder_label(self, path: PurePosixPath, checked: set[str]) -> None:
        folder = path.parent.name
        self.audit.classes[folder] += 1
        label = parse_value_label(folder)
        if label is None:
            color = canonical_color(folder)
            kind = (
                AnnotationType.IMAGE_CLASS
                if color is None
                else AnnotationType.BAND_COLOR
            )
            self.image_kinds.add(kind)
            return
        self.image_kinds.add(AnnotationType.FULL_VALUE)
        if folder not in checked:
            checked.add(folder)
            self.folder_values[folder] = label
            for issue, detail in value_problems(label, f"folder {_code(folder)}"):
                self.audit.add(issue, detail)
        in_name = parse_value_label(path.stem)
        if in_name is not None and (
            in_name.ohms != label.ohms
            or in_name.tolerance not in (None, label.tolerance)
            or in_name.band_count not in (None, label.band_count)
        ):
            self.audit.add(
                Issue.BAD_VALUE_LABEL,
                f"{_code(path)}: the file name says {in_name.describe()}, "
                f"the folder says {label.describe()}",
            )

    # -- Checks over the whole source

    def _check_tables(self) -> None:
        by_value: dict[Decimal, list[tuple[str, ValueLabel]]] = defaultdict(list)
        for folder, label in self.folder_values.items():
            by_value[label.ohms].append((folder, label))
        for path, rows in self.tables:
            keys: set[Decimal] = set()
            for key, colors in rows.items():
                where = f"{_code(path)} row {_code(key)}"
                try:
                    expected = Decimal(key)
                except InvalidOperation:
                    self.audit.add(
                        Issue.BAD_LOOKUP_ROW, f"{where}: key is not a number"
                    )
                    continue
                keys.add(expected)
                self._check_row(where, expected, colors, by_value.get(expected, []))
            if not by_value:
                continue
            for value in sorted(set(by_value) - keys):
                folders = ", ".join(_code(f) for f, _ in by_value[value])
                self.audit.add(
                    Issue.BAD_LOOKUP_ROW,
                    f"{_code(path)} has no row for folder {folders}",
                )
            for value in sorted(keys - set(by_value)):
                self.audit.add(
                    Issue.BAD_LOOKUP_ROW,
                    f"{_code(path)} row for {format_resistance(value)} has no folder",
                )

    def _check_row(
        self,
        where: str,
        expected: Decimal,
        colors: list[str],
        folders: list[tuple[str, ValueLabel]],
    ) -> None:
        listed = ", ".join(colors)
        try:
            value = bands_to_value([canonical_color(c) or c for c in colors])
        except InvalidBandsError as error:
            self.audit.add(Issue.BAD_LOOKUP_ROW, f"{where} ({listed}): {error}")
            return
        label = ValueLabel(value.ohms, value.tolerance, len(colors))
        if expected <= 0 or value.ohms != expected:
            self.audit.add(
                Issue.BAD_LOOKUP_ROW,
                f"{where} ({listed}) decodes to {format_resistance(value.ohms)}",
            )
            return
        for issue, detail in value_problems(label, where):
            self.audit.add(issue, detail)
        for folder, folder_label in folders:
            if folder_label.tolerance not in (None, label.tolerance) or (
                folder_label.band_count not in (None, label.band_count)
            ):
                self.audit.add(
                    Issue.BAD_LOOKUP_ROW,
                    f"{where} gives {label.describe()}, folder {_code(folder)} "
                    f"says {folder_label.describe()}",
                )

    def _check_source(self) -> None:
        audit = self.audit
        formats = Counter(info.label_format for info in self.images.values())
        labelled = [
            f for f in LabelFormat if f is not LabelFormat.UNLABELED and formats[f]
        ]
        if len(labelled) > 1:
            audit.add(
                Issue.MIXED_FORMATS,
                ", ".join(f"{f} ({formats[f]} images)" for f in labelled),
            )
        if labelled:
            for path in sorted(self.images):
                if self.images[path].label_format is LabelFormat.UNLABELED:
                    audit.add(Issue.MISSING_LABEL, _code(path))
        if 0 < audit.outlined < audit.objects:
            audit.add(
                Issue.MIXED_SHAPES,
                f"{audit.outlined} of {audit.objects} objects are outlined",
            )
        for detail in class_name_problems(audit.classes):
            audit.add(Issue.SUSPICIOUS_CLASS, detail)
        for original, copies in sorted(self.originals.items()):
            if len(copies) > 1:
                splits = sorted({self.images[c].split or "no split" for c in copies})
                audit.add(
                    Issue.REPEATED_ORIGINAL,
                    f"{_code(original)} is in {', '.join(splits)}: "
                    + ", ".join(_code(c) for c in copies),
                )
        types = set(self.image_kinds)
        if audit.boxed:
            types.add(AnnotationType.DETECTION)
        if audit.outlined:
            types.add(AnnotationType.SEGMENTATION)
        if audit.objects:
            audit.class_unit = "objects"
            for name, count in audit.classes.items():
                if count and canonical_color(name) is not None:
                    types.add(AnnotationType.BAND_COLOR)
                elif count and parse_value_label(name) is not None:
                    types.add(AnnotationType.FULL_VALUE)
        audit.annotation_types = types or {AnnotationType.NONE}


def audit_source(
    src: Path, name: str, root: PurePosixPath, files: list[PurePosixPath]
) -> SourceAudit:
    """Audit one source dataset: decode its images and read its labels.

    Args:
        src: The audited folder.
        name: The source dataset name.
        root: The source dataset's folder, relative to ``src``.
        files: Its files, relative to ``src``.

    Returns:
        The source's images, classes, label formats and problems.
    """
    audit = SourceAudit(name)
    images: dict[PurePosixPath, ImageInfo] = {}
    for path in files:
        suffix = path.suffix.lower()
        audit.file_types[suffix or "(none)"] += 1
        if suffix in IMAGE_EXTENSIONS:
            info = read_image(src, path, name)
            images[path] = info
            if info.error is not None:
                audit.add(Issue.UNREADABLE_IMAGE, f"{_code(path)}: {info.error}")
            elif suffix not in FORMAT_EXTENSIONS.get(info.pil_format or "", {suffix}):
                audit.add(Issue.WRONG_EXTENSION, f"{_code(path)} is {info.pil_format}")
            if info.exif_orientation not in (None, 1):
                audit.add(
                    Issue.EXIF_ROTATION,
                    f"{_code(path)}: orientation {info.exif_orientation}",
                )
    _SourceScanner(src, audit, root, files, images).run()
    audit.images = [images[path] for path in sorted(images)]
    return audit


def _duplicates(sources: Sequence[SourceAudit]) -> list[Problem]:
    """Report files with identical bytes, in their source or across sources."""
    by_hash: dict[str, list[ImageInfo]] = defaultdict(list)
    for source in sources:
        for info in source.images:
            if info.sha256:
                by_hash[info.sha256].append(info)
    problems = []
    for copies in by_hash.values():
        if len(copies) > 1:
            owners = {info.source for info in copies}
            owner = owners.pop() if len(owners) == 1 else ACROSS_SOURCES
            listed = ", ".join(_code(info.path) for info in copies)
            problems.append(Problem(owner, Issue.DUPLICATE, listed))
    return problems


def audit_folder(src: Path) -> Audit:
    """Audit every source dataset in a folder, without changing it.

    Args:
        src: The folder to audit.

    Returns:
        The audit: per source dataset, then problems across sources.
    """
    files, skipped = walk(src)
    grouped: dict[tuple[str, PurePosixPath], list[PurePosixPath]] = defaultdict(list)
    for path in files:
        grouped[source_of(path, src.name)].append(path)
    sources = [
        audit_source(src, name, root, paths)
        for (name, root), paths in sorted(grouped.items())
    ]
    by_name = {source.name: source for source in sources}
    extra = [
        Problem(source_of(path, src.name)[0], Issue.SKIPPED, _code(path))
        for path in skipped
    ] + _duplicates(sources)
    across: list[Problem] = []
    for problem in extra:
        if problem.source in by_name:
            by_name[problem.source].problems.append(problem)
        else:
            across.append(Problem(ACROSS_SOURCES, problem.issue, problem.detail))
    return Audit(src.name, sources, across)


# --- Outputs ---------------------------------------------------------------------


def write_manifest(audit: Audit, path: Path) -> None:
    """Write one CSV row per image; paths are relative to the audited folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(MANIFEST_COLUMNS)
        rows = sorted(
            (info for source in audit.sources for info in source.images),
            key=lambda info: info.path,
        )
        for info in rows:
            writer.writerow(
                [
                    str(info.path),
                    info.source,
                    info.split,
                    "" if info.width is None else info.width,
                    "" if info.height is None else info.height,
                    info.label_format,
                    info.label_file,
                    info.sha256,
                ]
            )


def _counts(counter: Mapping[str, int], order: Sequence[str] | None = None) -> str:
    """Format counts as ``train 241, valid 188``."""
    keys = [k for k in order if counter.get(k)] if order else sorted(counter)
    return ", ".join(f"{key} {counter[key]:,}" for key in keys)


def _class_order(name: str) -> tuple[int, Decimal, str]:
    """Sort value names by value, then other names alphabetically."""
    label = parse_value_label(name)
    return (0, label.ohms, name) if label else (1, Decimal(0), name.casefold())


def _size_summary(images: Sequence[ImageInfo]) -> str:
    sizes = [(i.width, i.height) for i in images if i.width and i.height]
    if not sizes:
        return "no readable images"
    common = Counter(sizes).most_common(3)
    if len(common) == 1:
        (width, height), _ = common[0]
        return f"all {width}×{height}"
    widths = [w for w, _ in sizes]
    heights = [h for _, h in sizes]
    landscape = sum(w > h for w, h in sizes)
    portrait = sum(w < h for w, h in sizes)
    return (
        f"width {min(widths)} to {max(widths)} "
        f"(median {statistics.median_low(widths)}), "
        f"height {min(heights)} to {max(heights)} "
        f"(median {statistics.median_low(heights)}); most common "
        + ", ".join(f"{w}×{h} ({n})" for (w, h), n in common)
        + f"; {landscape} landscape, {portrait} portrait, "
        f"{len(sizes) - landscape - portrait} square"
    )


def _samples(images: Sequence[ImageInfo]) -> list[ImageInfo]:
    """Pick up to SAMPLE_COUNT images spread evenly over the sorted list."""
    if len(images) <= SAMPLE_COUNT:
        return list(images)
    step = (len(images) - 1) / (SAMPLE_COUNT - 1)
    return [images[round(i * step)] for i in range(SAMPLE_COUNT)]


def _format_line(source: SourceAudit) -> str:
    formats = Counter(info.label_format for info in source.images)
    if len(formats) == 1:
        return str(next(iter(formats)))
    return _counts({str(f): formats[f] for f in formats}, [str(f) for f in LabelFormat])


def _source_section(source: SourceAudit) -> list[str]:
    images = source.images
    splits = Counter(info.split for info in images if info.split)
    count = f"{len(images):,}"
    if splits:
        count += f" ({_counts(splits, ['train', 'valid', 'test'])})"
    lines = [
        f"## {source.name}",
        "",
        f"- **Images:** {count}",
        "- **File types:** "
        + ", ".join(f"`{ext}` {n:,}" for ext, n in sorted(source.file_types.items())),
        f"- **Label format:** {_format_line(source)}",
    ]
    for label_format, files in source.label_files.items():
        shown = ", ".join(_code(f) for f in files[:EXAMPLE_COUNT])
        more = len(files) - EXAMPLE_COUNT
        lines.append(
            f"  - {label_format} files ({len(files):,}): {shown}"
            + (f" and {more:,} more" if more > 0 else "")
        )
    types = sorted(source.annotation_types, key=list(AnnotationType).index)
    lines.append(f"- **Annotation type:** {', '.join(types)}")
    if source.objects:
        lines.append(
            f"- **Objects:** {source.objects:,} ({source.boxed:,} with a box, "
            f"{source.outlined:,} with a polygon or mask)"
        )
    if source.classes:
        names = sorted(source.classes, key=_class_order)
        lines.append(
            f"- **Class names ({len(names)}; {source.class_unit} per class):** "
            + ", ".join(f"{_code(n)} {source.classes[n]:,}" for n in names)
        )
    else:
        lines.append("- **Class names:** none")
    lines.append(f"- **Image size:** {_size_summary(images)}")
    rotated = sum(info.exif_orientation not in (None, 1) for info in images)
    lines.append(f"- **EXIF rotation:** {f'{rotated:,} images' if rotated else 'none'}")
    if source.notes:
        lines.append("- **Other files:**")
        lines += [f"  - {note}" for note in source.notes]
    samples = ", ".join(_code(info.path) for info in _samples(images))
    lines += [f"- **Sample names:** {samples or 'none'}", ""]
    return lines


def render_report(audit: Audit) -> str:
    """Render the audit as Markdown: summary, per-source sections, problems."""
    problems = audit.all_problems()
    total = sum(len(source.images) for source in audit.sources)
    lines = [
        "# Data audit",
        "",
        "Generated by `scripts/audit_data.py`; do not edit by hand. To update it,",
        "run `make audit SRC=<folder>`. The audit only reads the source folder:",
        "nothing in it was changed.",
        "",
        f"- Audited folder: {_code(audit.root_name)}",
        f"- Images: {total:,} in {len(audit.sources)} source datasets",
        f"- Problems: {len(problems):,} (see [Problems found](#problems-found))",
        "",
        "## Summary",
        "",
        "| Source | Images | Splits | Label format | Annotation type | Classes "
        "| Problems |",
        "| --- | ---: | --- | --- | --- | ---: | ---: |",
    ]
    for source in audit.sources:
        splits = Counter(info.split for info in source.images if info.split)
        types = sorted(source.annotation_types, key=list(AnnotationType).index)
        lines.append(
            f"| {source.name} | {len(source.images):,} "
            f"| {_counts(splits, ['train', 'valid', 'test']) or '-'} "
            f"| {_format_line(source)} | {', '.join(types)} "
            f"| {len(source.classes):,} | {len(source.problems):,} |"
        )
    if audit.problems:
        lines.append(f"| ({ACROSS_SOURCES}) | | | | | | {len(audit.problems):,} |")
    lines += [f"| **Total** | **{total:,}** | | | | | **{len(problems):,}** |", ""]
    for source in audit.sources:
        lines += _source_section(source)
    lines += _problem_section(problems)
    return "\n".join(lines).rstrip("\n") + "\n"


def _problem_section(problems: Sequence[Problem]) -> list[str]:
    lines = ["## Problems found", ""]
    if not problems:
        return [*lines, "None found.", ""]
    lines += [
        f"Each kind of problem says why it matters, then lists up to "
        f"{EXAMPLE_COUNT} examples.",
        "",
    ]
    by_source: dict[str, list[Problem]] = defaultdict(list)
    for problem in problems:
        by_source[problem.source].append(problem)
    for source, found in by_source.items():
        lines += [f"### {source}", ""]
        by_issue: dict[Issue, list[str]] = defaultdict(list)
        for problem in found:
            by_issue[problem.issue].append(problem.detail)
        for issue in sorted(by_issue, key=list(Issue).index):
            details = by_issue[issue]
            lines.append(f"- **{issue}** ({len(details):,}): {ISSUE_HELP[issue]}")
            lines += [f"  - {detail}" for detail in details[:EXAMPLE_COUNT]]
            if len(details) > EXAMPLE_COUNT:
                lines.append(f"  - and {len(details) - EXAMPLE_COUNT:,} more")
        lines.append("")
    return lines


# --- Command line ------------------------------------------------------------------


def _inside(path: Path, folder: Path) -> bool:
    """Tell whether ``path`` is ``folder`` or inside it (ignoring case on Windows)."""
    child = os.path.normcase(path.resolve())
    parent = os.path.normcase(folder.resolve())
    try:
        return os.path.commonpath([child, parent]) == parent
    except ValueError:  # different drives on Windows
        return False


def main(argv: Sequence[str] | None = None) -> int:
    """Run the audit from the command line.

    Args:
        argv: Arguments without the program name; None reads ``sys.argv``.

    Returns:
        0 on success. Usage errors exit with status 2.
    """
    parser = argparse.ArgumentParser(
        description="Audit raw datasets without changing them.",
    )
    parser.add_argument(
        "--src", type=Path, help=f"folder to audit (default: ${ENV_SRC})"
    )
    parser.add_argument(
        "--manifest", type=Path, default=DEFAULT_MANIFEST, help="CSV to write"
    )
    parser.add_argument(
        "--report", type=Path, default=DEFAULT_REPORT, help="Markdown to write"
    )
    args = parser.parse_args(argv)
    src_text = args.src or os.environ.get(ENV_SRC)
    if not src_text:
        parser.error(f"give --src <folder> or set {ENV_SRC}")
    src = Path(src_text)
    if not src.is_dir():
        parser.error(f"not a folder: {src}")
    for output in (args.manifest, args.report):
        if _inside(output, src):
            parser.error(f"{output} is inside {src}; the audit never writes there")
    src = src.resolve()

    audit = audit_folder(src)
    write_manifest(audit, args.manifest)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(audit), encoding="utf-8", newline="\n")

    images = sum(len(source.images) for source in audit.sources)
    print(
        f"Audited {images} images in {len(audit.sources)} source datasets; "
        f"{len(audit.all_problems())} problems.\n"
        f"Wrote {args.manifest} and {args.report}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
