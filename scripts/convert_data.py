"""Convert the raw datasets into one dataset in the unified label scheme.

Reads the source folder (never writes to it) and ``configs/label_map.yaml``,
and writes:

- ``data/canonical/detection/``: YOLO images and labels, class 0 ``resistor``.
- ``data/canonical/band/``: YOLO images and labels, class 0 ``band``.
- ``data/canonical/colors/<color>/``: one PNG crop per band box with a color.
- ``data/canonical/full_value/images/``: images whose resistor value is known;
  the value is in the manifest.
- ``data/manifest.csv``: one row per converted image.
- ``reports/conversion_summary.md``: counts in and out per task, and every
  skipped file with the reason.
- ``DATA_LICENSES.md``: every source, its author, license and required credit.

A source whose license is UNKNOWN is left out of every output. The same
inputs give the same bytes, and a file whose bytes would not change is not
rewritten; files that a run no longer makes are deleted from
``data/canonical/``. ``--dry-run`` prints the changes and writes nothing.

Run it with ``make convert SRC=<folder>`` (add ``DRY_RUN=1`` to preview).
How labels are read and mapped: docs/decisions/0009-canonical-dataset.md.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import io
import json
import math
import os
import posixpath
import re
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any
from xml.etree import ElementTree

import yaml
from PIL import Image

from audit_data import (
    ENV_SRC,
    IMAGE_EXTENSIONS,
    NAMES_FILES,
    ImageInfo,
    LabelFormat,
    ValueLabel,
    audit_source,
    parse_value_label,
    source_of,
    walk,
)
from ohmsight.decode import Color, values_to_bands
from ohmsight.paths import DATA_DIR

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "label_map.yaml"
DEFAULT_OUT = DATA_DIR / "canonical"
DEFAULT_MANIFEST = DATA_DIR / "manifest.csv"
DEFAULT_REPORT = REPO_ROOT / "reports" / "conversion_summary.md"
DEFAULT_LICENSES = REPO_ROOT / "DATA_LICENSES.md"
MANIFEST_COLUMNS = (
    "image_id",
    "original_path",
    "source",
    "author",
    "license",
    "tasks",
    "value_ohms",
    "tolerance",
    "band_count",
    "band_colors",
    "photo_group",
    "width",
    "height",
    "sha256",
)

# The unified scheme. Class ids are list positions.
RESISTOR = "resistor"
BAND = "band"
IGNORE = "ignore"
COLORS: tuple[str, ...] = tuple(color.value for color in Color)
DETECTOR_CLASSES = (RESISTOR,)
BAND_CLASSES = (BAND,)
TARGETS: tuple[str, ...] = (RESISTOR, BAND, *COLORS, IGNORE)
NOT_MAPPED = "(not mapped)"

UNKNOWN = "UNKNOWN"
NEGATIVE = "negative"
SKIP = "skip"
SOURCE_KEYS = frozenset(
    {
        "title",
        "author",
        "license",
        "url",
        "attribution",
        "empty_images",
        "exclude",
        "classes",
    }
)
# Marks a folder this script made, so a run never cleans another folder.
MARKER = ".ohmsight-canonical"
MARKER_TEXT = (
    "Made by scripts/convert_data.py. Do not edit: every run rewrites or"
    " deletes the files in this folder.\n"
)
# The file extension each Pillow format is saved with.
SUFFIXES: Mapping[str, str] = MappingProxyType(
    {
        "JPEG": ".jpg",
        "MPO": ".jpg",
        "PNG": ".png",
        "BMP": ".bmp",
        "GIF": ".gif",
        "TIFF": ".tif",
        "WEBP": ".webp",
    }
)
ID_HASH_LENGTH = 12  # hex digits of the sha256 in an image id
YOLO_DIGITS = 6  # decimals of a normalized YOLO coordinate
EDGE_DIGITS = 6  # box edges are rounded this far before choosing pixels
MIN_BOX_PIXELS = 1.0  # a box must be at least this wide and high
LIST_LIMIT = 3  # file names shown per folder in a dry run
# Roboflow renames "photo.jpg" to "photo_jpg.rf.<hash>.jpg".
_ROBOFLOW_NAME = re.compile(
    r"(.+)_(?:jpe?g|png|bmp|gif|tiff?|webp)\.rf\.[0-9a-f]+", re.IGNORECASE
)


class Task(StrEnum):
    """The outputs an image can feed, in the order the report lists them."""

    DETECTION = "detection"
    BAND = "band"
    COLOR = "color"
    FULL_VALUE = "full_value"


TASK_FOLDERS: Mapping[Task, str] = MappingProxyType(
    {
        Task.DETECTION: "detection",
        Task.BAND: "band",
        Task.COLOR: "colors",
        Task.FULL_VALUE: "full_value",
    }
)


class Reason(StrEnum):
    """Why files were left out, in the order the report lists them."""

    NOT_LISTED = "source not in the label map"
    NO_LICENSE = "license UNKNOWN"
    EXCLUDED = "excluded in the label map"
    UNREADABLE = "unreadable image"
    LABEL_PROBLEM = "label cannot be used"
    UNMAPPED = "class not in the label map"
    EXIF = "EXIF rotation set"
    NO_TASK = "no label for any task"
    DUPLICATE = "same bytes as a converted image"


class Change(StrEnum):
    """What a run does to one output file."""

    CREATE = "create"
    UPDATE = "update"
    DELETE = "delete"
    SAME = "unchanged"


class LabelMapError(ValueError):
    """The label map is missing, unreadable or invalid."""


class OutputError(RuntimeError):
    """The output folder holds files this script did not make."""


# --- Label map --------------------------------------------------------------------


@dataclass(frozen=True)
class SourceConfig:
    """What the label map says about one source dataset."""

    name: str
    title: str = UNKNOWN
    author: str = UNKNOWN
    license: str = UNKNOWN
    url: str = UNKNOWN
    attribution: str = UNKNOWN
    empty_images: str = SKIP
    exclude: tuple[str, ...] = ()
    classes: Mapping[str, str] = field(default_factory=dict)

    @property
    def licensed(self) -> bool:
        """Tell whether the license is known, so the source may be used."""
        return is_known(self.license)


@dataclass(frozen=True)
class LabelMap:
    """Shared class names, and one entry per source dataset."""

    classes: Mapping[str, str]
    sources: Mapping[str, SourceConfig]

    def target(self, source: SourceConfig, name: str) -> str | None:
        """Return the target a source class name maps to, or None if unmapped.

        The source's own ``classes`` win over the shared ones. Case and
        surrounding spaces are ignored.
        """
        key = class_key(name)
        return source.classes.get(key, self.classes.get(key))


def is_known(text: str) -> bool:
    """Tell whether a label map text is filled in (not empty or UNKNOWN)."""
    return bool(text.strip()) and text.strip().upper() != UNKNOWN


def class_key(name: str) -> str:
    """Return the form class names are compared in: no case, no outer spaces."""
    return name.strip().casefold()


def _targets(raw: Any, where: str) -> dict[str, str]:
    """Read a ``class name: target`` mapping from the label map."""
    if not isinstance(raw, dict):
        raise LabelMapError(f"`{where}` must map class names to targets")
    targets: dict[str, str] = {}
    for name, target in raw.items():
        if not isinstance(target, str) or target not in TARGETS:
            raise LabelMapError(
                f"`{where}`: `{name}` maps to {target!r}; use one of "
                + ", ".join(TARGETS)
            )
        key = class_key(str(name))
        if targets.get(key, target) != target:
            raise LabelMapError(f"`{where}`: `{name}` is mapped twice")
        targets[key] = target
    return targets


def _text(entry: Mapping[str, Any], key: str, where: str) -> str:
    """Read one text field of a source entry; missing means UNKNOWN."""
    value = entry.get(key)
    if value is None:
        return UNKNOWN
    if not isinstance(value, str):
        raise LabelMapError(f"`{where}.{key}` must be text, got {value!r}")
    return " ".join(value.split())


def _source_config(name: str, entry: Any) -> SourceConfig:
    """Read and check one entry of the label map's ``sources``."""
    where = f"sources.{name}"
    if not isinstance(entry, dict):
        raise LabelMapError(f"`{where}` must be a mapping")
    unknown = sorted(str(key) for key in entry if key not in SOURCE_KEYS)
    if unknown:
        raise LabelMapError(f"`{where}` has unknown keys: {', '.join(unknown)}")
    empty = entry.get("empty_images", SKIP)
    if empty not in (NEGATIVE, SKIP):
        raise LabelMapError(
            f"`{where}.empty_images` must be {NEGATIVE} or {SKIP}, got {empty!r}"
        )
    exclude = entry.get("exclude") or []
    if not isinstance(exclude, list) or not all(isinstance(p, str) for p in exclude):
        raise LabelMapError(f"`{where}.exclude` must be a list of path patterns")
    return SourceConfig(
        name=name,
        title=_text(entry, "title", where),
        author=_text(entry, "author", where),
        license=_text(entry, "license", where),
        url=_text(entry, "url", where),
        attribution=_text(entry, "attribution", where),
        empty_images=empty,
        exclude=tuple(exclude),
        classes=MappingProxyType(
            _targets(entry.get("classes") or {}, f"{where}.classes")
        ),
    )


def load_label_map(path: Path) -> LabelMap:
    """Read and check the label map.

    Args:
        path: The YAML file, normally ``configs/label_map.yaml``.

    Returns:
        The shared class mapping and one entry per source.

    Raises:
        LabelMapError: If the file cannot be read or does not fit the schema
            described at the top of ``configs/label_map.yaml``.
    """
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as error:
        raise LabelMapError(f"cannot read {path}: {error}") from error
    except yaml.YAMLError as error:
        raise LabelMapError(f"{path} is not valid YAML: {error}") from error
    if not isinstance(data, dict):
        raise LabelMapError(f"{path} must hold `classes` and `sources`")
    unknown = sorted(str(key) for key in data if key not in ("classes", "sources"))
    if unknown:
        raise LabelMapError(f"{path} has unknown keys: {', '.join(unknown)}")
    sources = data.get("sources") or {}
    if not isinstance(sources, dict):
        raise LabelMapError("`sources` must map source names to entries")
    return LabelMap(
        classes=MappingProxyType(_targets(data.get("classes") or {}, "classes")),
        sources=MappingProxyType(
            {str(name): _source_config(str(name), e) for name, e in sources.items()}
        ),
    )


# --- Boxes ----------------------------------------------------------------------


@dataclass(frozen=True)
class Box:
    """An axis-aligned box in pixels, given by its edges.

    Edges are distances from the image's left and top edges, so the box over
    a whole ``width`` x ``height`` image is ``Box(0, 0, width, height)``.
    """

    left: float
    top: float
    right: float
    bottom: float

    @classmethod
    def around(cls, xs: Sequence[float], ys: Sequence[float]) -> Box:
        """Return the smallest box around some points, such as a polygon."""
        return cls(min(xs), min(ys), max(xs), max(ys))

    @classmethod
    def from_yolo(
        cls, x: float, y: float, w: float, h: float, width: int, height: int
    ) -> Box:
        """Return the box a normalized YOLO ``x_center y_center w h`` means."""
        return cls(
            (x - w / 2) * width,
            (y - h / 2) * height,
            (x + w / 2) * width,
            (y + h / 2) * height,
        )

    def clipped(self, width: int, height: int) -> Box:
        """Return the part of the box inside a ``width`` x ``height`` image."""
        return Box(
            min(max(self.left, 0.0), width),
            min(max(self.top, 0.0), height),
            min(max(self.right, 0.0), width),
            min(max(self.bottom, 0.0), height),
        )

    def has_area(self) -> bool:
        """Tell whether the box is at least one pixel wide and high."""
        return (
            self.right - self.left >= MIN_BOX_PIXELS
            and self.bottom - self.top >= MIN_BOX_PIXELS
        )

    def yolo(self, width: int, height: int) -> tuple[float, float, float, float]:
        """Return the normalized YOLO ``x_center y_center w h`` of the box."""
        return (
            (self.left + self.right) / 2 / width,
            (self.top + self.bottom) / 2 / height,
            (self.right - self.left) / width,
            (self.bottom - self.top) / height,
        )

    def pixels(self) -> tuple[int, int, int, int]:
        """Return the pixels the box covers, as Pillow's crop box.

        Edges are rounded outward, after rounding off float noise, so
        ``Box(10, 5, 20, 15)`` crops columns 10 to 19 and rows 5 to 14.
        """
        return (
            math.floor(round(self.left, EDGE_DIGITS)),
            math.floor(round(self.top, EDGE_DIGITS)),
            math.ceil(round(self.right, EDGE_DIGITS)),
            math.ceil(round(self.bottom, EDGE_DIGITS)),
        )

    def describe(self) -> str:
        """Return the edges as text, such as ``(10, 5)-(20, 15)``."""
        return f"({self.left:g}, {self.top:g})-({self.right:g}, {self.bottom:g})"


def yolo_line(class_id: int, box: Box, width: int, height: int) -> str:
    """Return one YOLO label line: ``class x_center y_center w h``."""
    return " ".join(
        [str(class_id), *(f"{v:.{YOLO_DIGITS}f}" for v in box.yolo(width, height))]
    )


# --- Reading source labels ---------------------------------------------------------


@dataclass(frozen=True)
class SourceObject:
    """One object as the source labels it: its class name and box in pixels.

    ``name`` is None if the class cannot be read, and ``box`` is None if the
    shape cannot be read; ``error`` then says why.
    """

    name: str | None
    box: Box | None
    error: str = ""


@dataclass
class SourceLabels:
    """What the labels of a source say about one image."""

    objects: list[SourceObject] | None = None  # None: no box label file
    value: ValueLabel | None = None
    value_from: str = ""  # "folder" or "file name"
    folder_class: str | None = None  # folder-per-class name that is no value
    original: str | None = None  # original photo name, from Roboflow
    error: str | None = None  # the label file cannot be used


@dataclass(frozen=True)
class _CocoFile:
    names: Mapping[Any, str]
    images: Mapping[PurePosixPath, tuple[dict[str, Any], list[dict[str, Any]]]]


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


def _numbers(values: Iterable[Any]) -> list[float] | None:
    """Return every value as a float, or None if any is not a number."""
    numbers = [_number(value) for value in values]
    return None if None in numbers else [n for n in numbers if n is not None]


def _polygon_box(segmentation: Any) -> Box | None:
    """Return the box around COCO polygons (``[[x1, y1, x2, y2, ...]]``)."""
    if not isinstance(segmentation, list) or not segmentation:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for polygon in segmentation:
        if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
            return None
        numbers = _numbers(polygon)
        if numbers is None:
            return None
        xs += numbers[0::2]
        ys += numbers[1::2]
    return Box.around(xs, ys)


def _coco_object(names: Mapping[Any, str], annotation: dict[str, Any]) -> SourceObject:
    """Read one COCO annotation: its box, else the box around its polygon."""
    category = annotation.get("category_id")
    name = names.get(category) if isinstance(category, int | str) else None
    if name is None:
        return SourceObject(None, None, f"unknown category id {category}")
    bbox = annotation.get("bbox")
    numbers = _numbers(bbox) if isinstance(bbox, list) else None
    if numbers is not None and len(numbers) == 4:
        x, y, w, h = numbers
        if w > 0 and h > 0:
            return SourceObject(name, Box(x, y, x + w, y + h))
    outline = _polygon_box(annotation.get("segmentation"))
    if outline is not None:
        return SourceObject(name, outline)
    return SourceObject(name, None, f"no usable box or polygon (bbox {bbox})")


def _yolo_object(
    where: str,
    tokens: list[str],
    names: Mapping[int, str] | None,
    width: int,
    height: int,
) -> SourceObject:
    """Read one YOLO line: a box, or a polygon (its box is used)."""
    numbers = _numbers(tokens)
    polygon = len(tokens) >= 7 and len(tokens) % 2 == 1
    if numbers is None or (len(tokens) != 5 and not polygon):
        return SourceObject(
            None, None, f"{where}: expected 'class x y w h' or a polygon"
        )
    class_id, *coordinates = numbers
    if class_id < 0 or not class_id.is_integer():
        return SourceObject(
            None, None, f"{where}: class id {tokens[0]} is not 0, 1, ..."
        )
    index = int(class_id)
    name = str(index) if names is None else names.get(index)
    if name is None:
        return SourceObject(None, None, f"{where}: class id {index} has no name")
    if polygon:
        box = Box.around(
            [x * width for x in coordinates[0::2]],
            [y * height for y in coordinates[1::2]],
        )
    else:
        x, y, w, h = coordinates
        box = Box.from_yolo(x, y, w, h, width, height)
    return SourceObject(name, box)


def _size_problem(label: str, given: tuple[Any, Any], width: int, height: int) -> str:
    """Return why a label file's image size does not fit, or ``""``."""
    numbers = _numbers(given)
    if numbers is None or numbers == [float(width), float(height)]:
        return ""
    return (
        f"`{label}` says {numbers[0]:g}x{numbers[1]:g}, the image is {width}x{height}"
    )


def _yaml_names(path: Path) -> dict[int, str] | None:
    """Read YOLO class names from a ``data.yaml`` (a list or ``{id: name}``)."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    raw = data.get("names") if isinstance(data, dict) else None
    if isinstance(raw, list):
        return {i: str(name) for i, name in enumerate(raw)}
    if isinstance(raw, dict):
        return {
            int(key): str(name)
            for key, name in raw.items()
            if str(key).strip().isdigit()
        }
    return None


def _class_names(
    src: Path, files: Sequence[PurePosixPath]
) -> dict[PurePosixPath, dict[int, str]]:
    """Find YOLO class names per folder: ``data.yaml`` first, then names files."""
    names: dict[PurePosixPath, dict[int, str]] = {}
    for path in files:
        if path.suffix.lower() in (".yaml", ".yml"):
            found = _yaml_names(src / path)
            if found is not None:
                names.setdefault(path.parent, found)
    for path in files:
        if path.name.casefold() in NAMES_FILES or path.suffix.lower() == ".names":
            try:
                text = (src / path).read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError):
                continue
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            names.setdefault(path.parent, dict(enumerate(lines)))
    return names


class _LabelReader:
    """Reads the labels of one source's images; each label file is read once."""

    def __init__(
        self, src: Path, images: Sequence[ImageInfo], files: Sequence[PurePosixPath]
    ) -> None:
        self.src = src
        self.paths = {info.path for info in images}
        self.by_name: dict[str, list[PurePosixPath]] = defaultdict(list)
        for path in sorted(self.paths):
            self.by_name[path.name].append(path)
        self.names = _class_names(src, files)
        self.coco: dict[str, _CocoFile | str] = {}

    def read(self, info: ImageInfo, width: int, height: int) -> SourceLabels:
        """Return what the labels say about one readable image.

        The label format is the one the audit chose. A value comes from the
        file name for filename-encoded labels, otherwise from the folder name
        (``4B-4K7-T5``) whatever the format, so boxes drawn later for value
        folders keep their value.
        """
        if info.label_format is LabelFormat.COCO:
            labels = self._coco(info, width, height)
        elif info.label_format is LabelFormat.VOC:
            labels = self._voc(info, width, height)
        elif info.label_format is LabelFormat.YOLO:
            labels = self._yolo(info, width, height)
        else:
            labels = SourceLabels()
        folder = info.path.parent.name
        if info.label_format is LabelFormat.FILENAME:
            labels.value = parse_value_label(info.path.stem)
            labels.value_from = "file name"
        elif folder and (value := parse_value_label(folder)) is not None:
            labels.value = value
            labels.value_from = "folder"
        elif info.label_format is LabelFormat.FOLDER:
            labels.folder_class = folder
        return labels

    def _coco_image(self, base: PurePosixPath, file_name: str) -> PurePosixPath | None:
        """Find the image a COCO ``file_name`` names, as the audit does."""
        name = file_name.replace("\\", "/")
        exact = PurePosixPath(posixpath.normpath((base / name).as_posix()))
        if exact in self.paths:
            return exact
        inside = [
            path
            for path in self.by_name.get(PurePosixPath(name).name, [])
            if path.parts[: len(base.parts)] == base.parts
        ]
        return inside[0] if len(inside) == 1 else None

    def _coco_file(self, label: str) -> _CocoFile | str:
        if label not in self.coco:
            self.coco[label] = self._parse_coco(PurePosixPath(label))
        return self.coco[label]

    def _parse_coco(self, path: PurePosixPath) -> _CocoFile | str:
        try:
            data = json.loads((self.src / path).read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            return f"`{path}` cannot be read: {error}"
        names = {
            c["id"]: str(c.get("name", c["id"]))
            for c in data.get("categories", [])
            if isinstance(c, dict) and isinstance(c.get("id"), int | str)
        }
        by_id: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for annotation in data.get("annotations", []):
            if isinstance(annotation, dict) and isinstance(
                annotation.get("image_id"), int | str
            ):
                by_id[annotation["image_id"]].append(annotation)
        images: dict[PurePosixPath, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
        for entry in data.get("images", []):
            if isinstance(entry, dict) and isinstance(entry.get("file_name"), str):
                image = self._coco_image(path.parent, entry["file_name"])
                image_id = entry.get("id")
                annotations = by_id.get(image_id, []) if image_id is not None else []
                if image is not None:
                    images.setdefault(image, (entry, annotations))
        return _CocoFile(names, images)

    def _coco(self, info: ImageInfo, width: int, height: int) -> SourceLabels:
        parsed = self._coco_file(info.label_file)
        if isinstance(parsed, str):
            return SourceLabels(objects=[], error=parsed)
        if info.path not in parsed.images:
            return SourceLabels(objects=[], error=f"not in `{info.label_file}`")
        entry, annotations = parsed.images[info.path]
        given = (entry.get("width"), entry.get("height"))
        if problem := _size_problem(info.label_file, given, width, height):
            return SourceLabels(objects=[], error=problem)
        extra = entry.get("extra")
        original = extra.get("name") if isinstance(extra, dict) else None
        return SourceLabels(
            objects=[_coco_object(parsed.names, a) for a in annotations],
            original=original if isinstance(original, str) else None,
        )

    def _voc(self, info: ImageInfo, width: int, height: int) -> SourceLabels:
        label = info.label_file
        try:
            root = ElementTree.parse(self.src / label).getroot()
        except (OSError, ElementTree.ParseError) as error:
            return SourceLabels(objects=[], error=f"`{label}` cannot be read: {error}")
        size = root.find("size")
        if size is not None and (
            problem := _size_problem(
                label, (size.findtext("width"), size.findtext("height")), width, height
            )
        ):
            return SourceLabels(objects=[], error=problem)
        objects = []
        for item in root.findall("object"):
            name = (item.findtext("name") or "").strip()
            box = item.find("bndbox")
            corners = (
                _numbers(box.findtext(tag) for tag in ("xmin", "ymin", "xmax", "ymax"))
                if box is not None
                else None
            )
            if not name:
                objects.append(
                    SourceObject(None, None, f"`{label}`: object without name")
                )
            elif corners is None:
                objects.append(SourceObject(name, None, "no bndbox"))
            else:
                # Pixel-edge coordinates, as CVAT, LabelImg and Roboflow write.
                objects.append(SourceObject(name, Box(*corners)))
        return SourceLabels(objects=objects)

    def _yolo(self, info: ImageInfo, width: int, height: int) -> SourceLabels:
        label = PurePosixPath(info.label_file)
        try:
            text = (self.src / label).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as error:
            return SourceLabels(objects=[], error=f"`{label}` cannot be read: {error}")
        names = next(
            (self.names[folder] for folder in label.parents if folder in self.names),
            None,
        )
        return SourceLabels(
            objects=[
                _yolo_object(f"`{label}` line {n}", line.split(), names, width, height)
                for n, line in enumerate(text.splitlines(), 1)
                if line.strip()
            ]
        )


# --- Mapping to the unified scheme ---------------------------------------------------


@dataclass
class _Mapped:
    """One image's objects in the unified scheme."""

    resistors: list[Box] = field(default_factory=list)
    bands: list[tuple[Box, str | None]] = field(default_factory=list)
    whole_color: str | None = None  # folder-per-color: the image is one crop
    folder_target: str | None = None
    ignored: int = 0
    clipped: int = 0
    targets: Counter[str] = field(default_factory=Counter)  # boxed objects
    pairs: list[tuple[str, str]] = field(default_factory=list)  # (class, target)
    unmapped: list[str] = field(default_factory=list)
    broken: list[str] = field(default_factory=list)


def _map(
    label_map: LabelMap,
    config: SourceConfig,
    labels: SourceLabels,
    width: int,
    height: int,
) -> _Mapped:
    """Map an image's source classes to targets and clip its boxes."""
    mapped = _Mapped()
    if labels.folder_class is not None:
        target = label_map.target(config, labels.folder_class)
        mapped.pairs.append((labels.folder_class, target or NOT_MAPPED))
        if target is None:
            mapped.unmapped.append(labels.folder_class)
        mapped.folder_target = target
        if target in COLORS:
            mapped.whole_color = target
    for obj in labels.objects or ():
        if obj.name is None:
            mapped.broken.append(obj.error)
            continue
        target = label_map.target(config, obj.name)
        mapped.pairs.append((obj.name, target or NOT_MAPPED))
        if target is None:
            mapped.unmapped.append(obj.name)
            continue
        mapped.targets[target] += 1
        if target == IGNORE:
            mapped.ignored += 1
            continue
        if obj.box is None:
            mapped.broken.append(f"`{obj.name}`: {obj.error}")
            continue
        box = obj.box.clipped(width, height)
        if not box.has_area():
            mapped.broken.append(
                f"`{obj.name}` box {obj.box.describe()} has no area inside the "
                f"{width}x{height} image"
            )
            continue
        if box != obj.box:
            mapped.clipped += 1
        if target == RESISTOR:
            mapped.resistors.append(box)
        else:
            mapped.bands.append((box, None if target == BAND else target))
    return mapped


def _colored(mapped: _Mapped) -> int:
    """Count the image's boxed objects that map to a color."""
    return sum(mapped.targets[color] for color in COLORS)


def _tasks(labels: SourceLabels, mapped: _Mapped, config: SourceConfig) -> list[Task]:
    """Return the tasks an image's labels give, before any skip.

    A box-labelled image feeds the detector if it has a resistor box, or if it
    has no band box and is a negative: only ignored objects (other
    components), or no objects in a source with ``empty_images: negative``.
    """
    tasks: list[Task] = []
    resistors = mapped.targets[RESISTOR]
    bands = mapped.targets[BAND] + _colored(mapped)
    if labels.objects is not None:
        empty = not labels.objects and config.empty_images == NEGATIVE
        if resistors or (not bands and (mapped.ignored or empty)):
            tasks.append(Task.DETECTION)
        if bands:
            tasks.append(Task.BAND)
    if _colored(mapped) or mapped.whole_color:
        tasks.append(Task.COLOR)
    if labels.value is not None:
        tasks.append(Task.FULL_VALUE)
    return tasks


def _task_objects(mapped: _Mapped) -> dict[Task, int]:
    """Count an image's objects per task: boxes, or crops for colors."""
    return {
        Task.DETECTION: mapped.targets[RESISTOR],
        Task.BAND: mapped.targets[BAND] + _colored(mapped),
        Task.COLOR: _colored(mapped) + (mapped.whole_color is not None),
    }


def _why_no_task(info: ImageInfo, labels: SourceLabels, mapped: _Mapped) -> str:
    """Say why a readable, mapped image gives no task."""
    if mapped.folder_target is not None:
        return (
            f"folder class `{labels.folder_class}` maps to `{mapped.folder_target}`,"
            " which needs a box"
        )
    if labels.objects is not None and not labels.objects:
        return "labelled with no objects, and `empty_images` is `skip`"
    if info.label_format is LabelFormat.UNLABELED:
        return "no label"
    return "its labels give no task"


def band_colors(value: ValueLabel | None) -> tuple[Color, ...] | None:
    """Return the band colors a value label means, from the color code.

    Args:
        value: The value label, such as 4.7 kΩ ±5% with 4 bands.

    Returns:
        The colors from the first digit band, such as yellow, violet, red,
        gold; None if the tolerance or band count is unknown, or the value
        cannot be shown (6 bands also need a tempco, which names lack).
    """
    if value is None or value.tolerance is None or value.band_count is None:
        return None
    try:
        return values_to_bands(value.ohms, value.tolerance, value.band_count)
    except ValueError:
        return None


def slug(text: str) -> str:
    """Return text as a lowercase file-name part: ``Datasets`` -> ``datasets``."""
    return re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-") or "source"


def decimal_text(value: Decimal) -> str:
    """Write a Decimal without exponent or trailing zeros: 4700, 0.47."""
    return format(value.normalize(), "f")


def photo_group(
    source: str, inside: PurePosixPath, labels: SourceLabels, stem: str
) -> str:
    """Name the photo group of an image: copies of one photo, or one resistor.

    ``scripts/dedupe_and_split.py`` joins photo groups with duplicates,
    values and sessions into the groups the split keeps together.

    In order: the original photo Roboflow names (copies of one photo), the
    name before Roboflow's ``_jpg.rf.<hash>``, the value folder (one
    resistor's photos), the value in the file name within its folder, else
    the image itself.

    Args:
        source: The source dataset name.
        inside: The image path inside its source folder.
        labels: The image's labels.
        stem: The image's file name without extension.

    Returns:
        ``<source>:<key>``, such as ``4-band:4B-4K7-T5``.
    """
    if labels.original:
        key = PurePosixPath(labels.original.replace("\\", "/")).stem
    elif match := _ROBOFLOW_NAME.fullmatch(stem):
        key = match[1]
    elif labels.value is not None and labels.value_from == "folder":
        key = inside.parent.as_posix()
    elif labels.value is not None:
        key = (inside.parent / f"{decimal_text(labels.value.ohms)}ohm").as_posix()
    else:
        key = inside.with_suffix("").as_posix()
    return f"{source}:{key}"


# --- Conversion ---------------------------------------------------------------------


@dataclass(frozen=True)
class Record:
    """One converted image: its manifest row and what it adds to each task."""

    image_id: str
    file_name: str  # name in the task folders: image id and extension
    info: ImageInfo
    source: SourceConfig
    width: int
    height: int
    tasks: tuple[Task, ...]
    resistors: tuple[Box, ...]
    bands: tuple[tuple[Box, str | None], ...]
    whole_color: str | None
    value: ValueLabel | None
    band_colors: tuple[Color, ...] | None
    photo_group: str


@dataclass(frozen=True)
class Skip:
    """Files left out: one image, or a whole source (``path`` None)."""

    source: str
    path: PurePosixPath | None
    reason: Reason
    detail: str
    count: int = 1


@dataclass
class SourceResult:
    """What happened to one source dataset."""

    name: str
    config: SourceConfig | None
    found: int  # image files
    converted: int = 0
    classes_in: Counter[tuple[str, str]] = field(default_factory=Counter)
    classes_out: Counter[tuple[str, str]] = field(default_factory=Counter)


@dataclass
class Conversion:
    """Everything a conversion found and decided, before any file is written."""

    root_name: str
    sources: list[SourceResult] = field(default_factory=list)
    records: list[Record] = field(default_factory=list)
    skipped: list[Skip] = field(default_factory=list)
    images_in: Counter[Task] = field(default_factory=Counter)
    images_out: Counter[Task] = field(default_factory=Counter)
    objects_in: Counter[Task] = field(default_factory=Counter)
    objects_out: Counter[Task] = field(default_factory=Counter)
    clipped: int = 0


class _Converter:
    """Reads every source of a folder and decides what to convert."""

    def __init__(self, src: Path, label_map: LabelMap) -> None:
        self.src = src
        self.label_map = label_map
        self.conversion = Conversion(src.name)
        self.seen: dict[str, PurePosixPath] = {}  # sha256 -> converted image

    def run(self) -> Conversion:
        """Convert every source, in name order."""
        files, _ = walk(self.src)
        grouped: dict[tuple[str, PurePosixPath], list[PurePosixPath]] = defaultdict(
            list
        )
        for path in files:
            grouped[source_of(path, self.src.name)].append(path)
        for (name, root), paths in sorted(grouped.items()):
            self._source(name, root, paths)
        return self.conversion

    def _source(
        self, name: str, root: PurePosixPath, paths: list[PurePosixPath]
    ) -> None:
        config = self.label_map.sources.get(name)
        found = sum(path.suffix.lower() in IMAGE_EXTENSIONS for path in paths)
        result = SourceResult(name, config, found)
        self.conversion.sources.append(result)
        if config is None or not config.licensed:
            if found:
                reason = Reason.NOT_LISTED if config is None else Reason.NO_LICENSE
                detail = f"{found:,} images"
                self.conversion.skipped.append(Skip(name, None, reason, detail, found))
            return
        audit = audit_source(self.src, name, root, paths)
        reader = _LabelReader(self.src, audit.images, paths)
        for info in audit.images:
            self._image(result, config, root, reader, info)

    def _skip(self, info: ImageInfo, reason: Reason, detail: str) -> None:
        self.conversion.skipped.append(Skip(info.source, info.path, reason, detail))

    def _image(
        self,
        result: SourceResult,
        config: SourceConfig,
        root: PurePosixPath,
        reader: _LabelReader,
        info: ImageInfo,
    ) -> None:
        if info.error is not None or info.width is None or info.height is None:
            self._skip(info, Reason.UNREADABLE, info.error or "no image size")
            return
        width, height = info.width, info.height
        labels = reader.read(info, width, height)
        mapped = _map(self.label_map, config, labels, width, height)
        tasks = _tasks(labels, mapped, config)
        self.conversion.images_in.update(tasks)
        self.conversion.objects_in.update(_task_objects(mapped))
        result.classes_in.update(mapped.pairs)
        inside = PurePosixPath(*info.path.parts[len(root.parts) :])
        pattern = next(
            (p for p in config.exclude if fnmatch.fnmatchcase(inside.as_posix(), p)),
            None,
        )
        if pattern is not None:
            self._skip(info, Reason.EXCLUDED, f"matches `{pattern}`")
        elif labels.error or mapped.broken:
            self._skip(
                info, Reason.LABEL_PROBLEM, labels.error or "; ".join(mapped.broken)
            )
        elif mapped.unmapped:
            names = ", ".join(f"`{name}`" for name in sorted(set(mapped.unmapped)))
            self._skip(info, Reason.UNMAPPED, names)
        elif info.exif_orientation not in (None, 1) and (
            mapped.resistors or mapped.bands
        ):
            self._skip(
                info,
                Reason.EXIF,
                f"orientation {info.exif_orientation}: boxes may not match the pixels",
            )
        elif not tasks:
            self._skip(info, Reason.NO_TASK, _why_no_task(info, labels, mapped))
        elif info.sha256 in self.seen:
            self._skip(
                info, Reason.DUPLICATE, f"same bytes as `{self.seen[info.sha256]}`"
            )
        else:
            self.seen[info.sha256] = info.path
            self._record(result, info, config, labels, mapped, tasks, inside)

    def _record(
        self,
        result: SourceResult,
        info: ImageInfo,
        config: SourceConfig,
        labels: SourceLabels,
        mapped: _Mapped,
        tasks: list[Task],
        inside: PurePosixPath,
    ) -> None:
        assert info.width is not None and info.height is not None  # checked above
        image_id = f"{slug(info.source)}-{info.sha256[:ID_HASH_LENGTH]}"
        suffix = SUFFIXES.get(info.pil_format or "", info.path.suffix.lower())
        self.conversion.records.append(
            Record(
                image_id=image_id,
                file_name=image_id + suffix,
                info=info,
                source=config,
                width=info.width,
                height=info.height,
                tasks=tuple(tasks),
                resistors=tuple(mapped.resistors),
                bands=tuple(mapped.bands),
                whole_color=mapped.whole_color,
                value=labels.value,
                band_colors=band_colors(labels.value),
                photo_group=photo_group(info.source, inside, labels, info.path.stem),
            )
        )
        result.converted += 1
        result.classes_out.update(mapped.pairs)
        self.conversion.images_out.update(tasks)
        self.conversion.objects_out.update(_task_objects(mapped))
        self.conversion.clipped += mapped.clipped


def convert(src: Path, label_map: LabelMap) -> Conversion:
    """Decide what to convert from a dataset folder; write nothing.

    Args:
        src: The dataset folder. It is only read.
        label_map: The loaded ``configs/label_map.yaml``.

    Returns:
        The converted images, the skipped files and the counts per task.
    """
    return _Converter(src.resolve(), label_map).run()


# --- Output files -------------------------------------------------------------------


@dataclass(frozen=True)
class Planned:
    """A file the conversion makes: its bytes, or a source file to copy."""

    path: Path
    data: bytes | None = None
    copy_from: Path | None = None
    sha256: str = ""  # of the copied file


@dataclass(frozen=True)
class FileChange:
    """What a run does, or would do, to one file."""

    change: Change
    path: Path
    planned: Planned | None  # None for a deletion


def _png(image: Image.Image) -> bytes:
    """Encode an image as PNG, without metadata, so colors stay exact."""
    image.info = {}
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _crops(record: Record, source_file: Path, out: Path) -> list[Planned]:
    """Cut one PNG per band box with a color (or the whole folder image)."""
    with Image.open(source_file) as image:
        rgb = image.convert("RGB")
    crops: list[tuple[str, str, Image.Image]] = []
    if record.whole_color is not None:
        crops.append((record.whole_color, f"{record.image_id}.png", rgb.copy()))
    for index, (box, color) in enumerate(record.bands):
        if color is not None:
            name = f"{record.image_id}_{index}.png"
            crops.append((color, name, rgb.crop(box.pixels())))
    return [Planned(out / "colors" / color / name, _png(c)) for color, name, c in crops]


def _labels(boxes: Iterable[Box], width: int, height: int) -> bytes:
    """Return a YOLO label file: one line per box, all in class 0."""
    return "".join(yolo_line(0, box, width, height) + "\n" for box in boxes).encode()


def record_files(record: Record, src: Path, out: Path) -> list[Planned]:
    """List the files one converted image adds under ``out``.

    Args:
        record: The converted image.
        src: The dataset folder.
        out: The canonical folder, normally ``data/canonical``.

    Returns:
        Image copies and YOLO labels for detection and band, the image copy
        for full value, and the color crops.
    """
    source_file = src / record.info.path

    def copy(task: Task) -> Planned:
        path = out / TASK_FOLDERS[task] / "images" / record.file_name
        return Planned(path, copy_from=source_file, sha256=record.info.sha256)

    files: list[Planned] = []
    size = (record.width, record.height)
    if Task.DETECTION in record.tasks:
        label = out / "detection" / "labels" / f"{record.image_id}.txt"
        files += [
            copy(Task.DETECTION),
            Planned(label, _labels(record.resistors, *size)),
        ]
    if Task.BAND in record.tasks:
        label = out / "band" / "labels" / f"{record.image_id}.txt"
        boxes = (box for box, _ in record.bands)
        files += [copy(Task.BAND), Planned(label, _labels(boxes, *size))]
    if Task.FULL_VALUE in record.tasks:
        files.append(copy(Task.FULL_VALUE))
    if Task.COLOR in record.tasks:
        files += _crops(record, source_file, out)
    return files


def canonical_files(conversion: Conversion, src: Path, out: Path) -> list[Planned]:
    """List every file the conversion makes under ``out``, with a class list.

    Args:
        conversion: The result of :func:`convert`.
        src: The dataset folder.
        out: The canonical folder.

    Returns:
        The planned files, the marker file first.
    """
    files = [Planned(out / MARKER, MARKER_TEXT.encode())]
    for record in conversion.records:
        files += record_files(record, src.resolve(), out)
    for task, names in ((Task.DETECTION, DETECTOR_CLASSES), (Task.BAND, BAND_CLASSES)):
        if conversion.images_out[task]:
            classes = "".join(name + "\n" for name in names).encode()
            files.append(Planned(out / TASK_FOLDERS[task] / "classes.txt", classes))
    return files


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _status(planned: Planned) -> Change:
    if not planned.path.is_file():
        return Change.CREATE
    if planned.data is not None:
        same = planned.path.read_bytes() == planned.data
    else:
        same = _sha256(planned.path) == planned.sha256
    return Change.SAME if same else Change.UPDATE


def compare(planned: Sequence[Planned], out: Path) -> list[FileChange]:
    """Compare planned files with the disk, and find stale files in ``out``.

    Args:
        planned: Every file the run makes, inside ``out`` or not.
        out: The canonical folder. Files in it that are not planned are
            stale and will be deleted.

    Returns:
        One change per planned file, then one deletion per stale file.

    Raises:
        OutputError: If ``out`` holds files but no marker, so it was not made
            by this script and must not be cleaned.
    """
    if out.exists() and not out.is_dir():
        raise OutputError(f"{out} is a file, not a folder")
    if out.is_dir() and any(out.iterdir()) and not (out / MARKER).is_file():
        raise OutputError(
            f"{out} already holds files that this script did not make (no {MARKER}"
            " file); choose an empty or new folder for --out"
        )
    changes = [FileChange(_status(p), p.path, p) for p in planned]
    wanted = {p.path for p in planned}
    if out.is_dir():
        for folder, _, names in os.walk(out):
            for name in sorted(names):
                path = Path(folder) / name
                if path not in wanted:
                    changes.append(FileChange(Change.DELETE, path, None))
    return changes


def _write(planned: Planned) -> None:
    """Write one file through a temporary file, so no file is half written."""
    planned.path.parent.mkdir(parents=True, exist_ok=True)
    temporary = planned.path.with_name(planned.path.name + ".tmp")
    if planned.data is not None:
        temporary.write_bytes(planned.data)
    else:
        assert planned.copy_from is not None
        shutil.copyfile(planned.copy_from, temporary)
    os.replace(temporary, planned.path)


def apply(changes: Sequence[FileChange], out: Path) -> None:
    """Write created and updated files, delete stale ones, drop empty folders.

    Args:
        changes: The result of :func:`compare`.
        out: The canonical folder; only empty folders inside it are removed.
    """
    for change in changes:
        if change.change in (Change.CREATE, Change.UPDATE):
            assert change.planned is not None
            _write(change.planned)
        elif change.change is Change.DELETE:
            change.path.unlink()
    if out.is_dir():
        # Bottom up, so a folder whose subfolders were just removed goes too.
        for folder, _, _ in os.walk(out, topdown=False):
            path = Path(folder)
            if path != out and not any(path.iterdir()):
                path.rmdir()


# --- Manifest, report and licenses ---------------------------------------------------


def manifest_text(conversion: Conversion) -> str:
    """Return ``data/manifest.csv``: one row per converted image, by path.

    ``original_path`` is relative to the dataset folder; ``tasks`` and
    ``band_colors`` are separated by ``;`` and spaces; unknown values are empty.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(MANIFEST_COLUMNS)
    for record in sorted(conversion.records, key=lambda r: r.info.path):
        value = record.value
        writer.writerow(
            [
                record.image_id,
                record.info.path.as_posix(),
                record.info.source,
                record.source.author,
                record.source.license,
                ";".join(record.tasks),
                decimal_text(value.ohms) if value else "",
                decimal_text(value.tolerance) if value and value.tolerance else "",
                value.band_count if value and value.band_count else "",
                " ".join(record.band_colors or ()),
                record.photo_group,
                record.width,
                record.height,
                record.info.sha256,
            ]
        )
    return buffer.getvalue()


def _cell(text: object) -> str:
    """Make text safe for one Markdown table cell."""
    return " ".join(str(text).split()).replace("|", "\\|")


def _code(text: object) -> str:
    return "`" + str(text).replace("`", "'") + "`"


def _source_use(config: SourceConfig | None, result: SourceResult | None) -> str:
    """Say whether a source is used, and if not, why."""
    if config is None:
        return "no: not in `configs/label_map.yaml`"
    if not config.licensed:
        return "no: license UNKNOWN"
    if result is None:
        return "no: not in the converted folder"
    return "yes"


def _sources_table(conversion: Conversion) -> list[str]:
    lines = [
        "| Source | License | Images found | Converted | Skipped | Used |",
        "|---|---|--:|--:|--:|---|",
    ]
    for result in conversion.sources:
        license_name = result.config.license if result.config else UNKNOWN
        lines.append(
            f"| {_cell(result.name)} | {_cell(license_name)} | {result.found:,} "
            f"| {result.converted:,} | {result.found - result.converted:,} "
            f"| {_source_use(result.config, result)} |"
        )
    found = sum(r.found for r in conversion.sources)
    converted = sum(r.converted for r in conversion.sources)
    lines.append(
        f"| **Total** | | {found:,} | {converted:,} | {found - converted:,} | |"
    )
    return lines


_TASK_ROWS: tuple[tuple[Task, str, str], ...] = (
    (Task.DETECTION, "`data/canonical/detection/`", "resistor boxes"),
    (Task.BAND, "`data/canonical/band/`", "band boxes"),
    (Task.COLOR, "`data/canonical/colors/`", "crops"),
    (Task.FULL_VALUE, "`data/canonical/full_value/`", ""),
)


def _tasks_table(conversion: Conversion) -> list[str]:
    lines = [
        "| Task | Output | Images in | Images out | Objects | Objects in"
        " | Objects out |",
        "|---|---|--:|--:|---|--:|--:|",
    ]
    for task, folder, unit in _TASK_ROWS:
        counts = (
            f"{conversion.objects_in[task]:,} | {conversion.objects_out[task]:,}"
            if unit
            else "- | -"
        )
        lines.append(
            f"| {task} | {folder} | {conversion.images_in[task]:,} "
            f"| {conversion.images_out[task]:,} | {unit or '-'} | {counts} |"
        )
    negatives = sum(
        1 for r in conversion.records if Task.DETECTION in r.tasks and not r.resistors
    )
    lines += [
        "",
        f"Detection negatives (images with no resistor box): {negatives:,}. "
        f"Boxes clipped to the image edge: {conversion.clipped:,}.",
    ]
    return lines


def _classes_table(conversion: Conversion) -> list[str]:
    rows = [
        (result.name, name, target, count, result.classes_out[(name, target)])
        for result in conversion.sources
        for (name, target), count in sorted(result.classes_in.items())
    ]
    if not rows:
        return ["No classes: no source with a known license has labels."]
    lines = [
        "| Source | Source class | Target | Objects in | Objects out |",
        "|---|---|---|--:|--:|",
    ]
    lines += [
        f"| {_cell(source)} | {_code(name)} | {target} | {count:,} | {out:,} |"
        for source, name, target, count, out in rows
    ]
    return lines


def _colors_table(conversion: Conversion) -> list[str]:
    crops: Counter[str] = Counter()
    for record in conversion.records:
        crops.update(color for _, color in record.bands if color is not None)
        if record.whole_color is not None:
            crops[record.whole_color] += 1
    if not crops:
        return [
            "No color crops: no source used has band boxes with a color or a"
            " folder per color."
        ]
    lines = ["| Color | Crops |", "|---|--:|"]
    lines += [f"| {color} | {crops[color]:,} |" for color in COLORS]
    return lines


def _values_table(conversion: Conversion) -> list[str]:
    by_count: dict[str, list[Record]] = defaultdict(list)
    for record in conversion.records:
        if record.value is not None:
            count = record.value.band_count
            by_count[f"{count} bands" if count else "unknown"].append(record)
    if not by_count:
        return ["No full-value images: no source used has values in its names."]
    lines = [
        "| Band count | Images | Distinct values | With band colors |",
        "|---|--:|--:|--:|",
    ]
    for key in sorted(by_count):
        records = by_count[key]
        values = {r.value.ohms for r in records if r.value is not None}
        colored = sum(r.band_colors is not None for r in records)
        lines.append(f"| {key} | {len(records):,} | {len(values):,} | {colored:,} |")
    return lines


def _skipped_section(conversion: Conversion) -> list[str]:
    if not conversion.skipped:
        return ["None."]
    by_reason: dict[Reason, list[Skip]] = defaultdict(list)
    for skip in conversion.skipped:
        by_reason[skip.reason].append(skip)
    reasons = [reason for reason in Reason if reason in by_reason]
    lines = ["| Reason | Files |", "|---|--:|"]
    lines += [
        f"| {reason} | {sum(s.count for s in by_reason[reason]):,} |"
        for reason in reasons
    ]
    for reason in reasons:
        lines += ["", f"### {reason}", ""]
        for skip in sorted(by_reason[reason], key=lambda s: (s.source, str(s.path))):
            where = _code(skip.path) if skip.path else f"source {_code(skip.source)}"
            lines.append(f"- {where}: {skip.detail}")
    return lines


def render_report(conversion: Conversion, config: Path) -> str:
    """Return ``reports/conversion_summary.md``.

    Args:
        conversion: The result of :func:`convert`.
        config: The label map used, for the report's header.

    Returns:
        Sources, tasks in and out, classes, color crops, full-value images
        and every skipped file with the reason. No timestamps, so a rerun
        with the same inputs gives the same text.
    """
    lines = [
        "# Conversion summary",
        "",
        f"Made by `scripts/convert_data.py` from the folder"
        f" {_code(conversion.root_name)} with {_code(_shown(config))}."
        " Paths are relative to that folder. The same inputs give the same"
        " files: rerun with `make convert SRC=<folder>`. Outputs:"
        " `data/canonical/`, `data/manifest.csv` and `DATA_LICENSES.md`.",
        "",
        "## Sources",
        "",
        *_sources_table(conversion),
        "",
        "## Tasks",
        "",
        "In: readable images of the sources used whose labels give the task,"
        " and their objects. Out: what was written. The difference is listed"
        " under Skipped files.",
        "",
        *_tasks_table(conversion),
        "",
        "## Classes",
        "",
        *_classes_table(conversion),
        "",
        "## Color crops",
        "",
        *_colors_table(conversion),
        "",
        "## Full-value images",
        "",
        "Band colors come from the value through the color code"
        " (`ohmsight.decode.values_to_bands`), in reading order from the first"
        " digit band. The photos do not say which end that is.",
        "",
        *_values_table(conversion),
        "",
        "## Skipped files",
        "",
        *_skipped_section(conversion),
    ]
    return "\n".join(lines) + "\n"


def render_licenses(conversion: Conversion, label_map: LabelMap) -> str:
    """Return ``DATA_LICENSES.md``: every source, its license and credit.

    Lists the sources of the converted folder and those in the label map.

    Args:
        conversion: The result of :func:`convert`.
        label_map: The loaded label map, which holds the license fields.

    Returns:
        A table of sources, then the attribution each license requires.
    """
    found = {result.name: result for result in conversion.sources}
    names = sorted(set(found) | set(label_map.sources))
    lines = [
        "# Data licenses",
        "",
        "Every source dataset OhmSight converts: who made it, its license, and"
        " the credit the license requires. This file is generated by"
        " `make convert` from `configs/label_map.yaml`. Edit that file, then"
        " rerun; do not edit this one.",
        "",
        "A source whose license is UNKNOWN is left out of `data/canonical/`,"
        " and so out of every model trained from it, until its license is"
        " filled in.",
        "",
        "| Source | Title | Author | License | Used in `data/canonical/` |",
        "|---|---|---|---|---|",
    ]
    for name in names:
        config = label_map.sources.get(name)
        title, author, license_name = (
            (config.title, config.author, config.license)
            if config
            else (UNKNOWN, UNKNOWN, UNKNOWN)
        )
        lines.append(
            f"| {_code(name)} | {_cell(title)} | {_cell(author)} "
            f"| {_cell(license_name)} | {_source_use(config, found.get(name))} |"
        )
    lines += ["", "## Required attribution"]
    for name in names:
        lines += ["", f"### {_code(name)}", ""]
        config = label_map.sources.get(name)
        if config is None:
            lines.append(
                "- Not used: the source is not in `configs/label_map.yaml`. Add"
                " it with its author and license."
            )
            continue
        lines += [
            f"- Title: {config.title}",
            f"- Author: {config.author}",
            f"- Source: {config.url}",
            f"- License: {config.license}",
            f"- Required credit: {config.attribution}",
        ]
        if not config.licensed:
            lines.append(
                "- Not used: the license is UNKNOWN. Fill in `license` once it"
                " is known."
            )
        elif missing := [
            key
            for key, text in (("author", config.author), ("url", config.url))
            if not is_known(text)
        ]:
            lines.append(
                f"- To do: {' and '.join(missing)} UNKNOWN. The credit cannot be"
                " given in full; fill them in before publishing anything made"
                " from this source."
            )
    return "\n".join(lines) + "\n"


# --- Command line ---------------------------------------------------------------------


def _inside(path: Path, folder: Path) -> bool:
    """Tell whether ``path`` is ``folder`` or inside it (both resolved)."""
    try:
        common = os.path.commonpath([os.path.normcase(path), os.path.normcase(folder)])
    except ValueError:  # different drives on Windows
        return False
    return common == os.path.normcase(folder)


def _shown(path: Path) -> str:
    """Show a path with ``/``, relative to the repository when inside it."""
    resolved = path.resolve()
    if _inside(resolved, REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    return resolved.as_posix()


def _print_changes(changes: Sequence[FileChange]) -> None:
    """Print planned changes per folder, with a few file names each."""
    groups: dict[tuple[Change, str], list[str]] = defaultdict(list)
    for change in changes:
        if change.change is not Change.SAME:
            groups[(change.change, _shown(change.path.parent))].append(change.path.name)
    order = list(Change)
    for (kind, folder), names in sorted(
        groups.items(), key=lambda item: (order.index(item[0][0]), item[0][1])
    ):
        shown = ", ".join(names[:LIST_LIMIT])
        more = (
            f", ... {len(names) - LIST_LIMIT} more" if len(names) > LIST_LIMIT else ""
        )
        print(f"  {kind:<7} {len(names):>6}  {folder}/  ({shown}{more})")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the conversion from the command line.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        The exit code: 0 on success. Usage errors exit with 2.
    """
    parser = argparse.ArgumentParser(
        description="Convert the raw datasets to the unified OhmSight labels."
    )
    parser.add_argument(
        "--src", type=Path, help=f"the dataset folder (default: ${ENV_SRC}); only read"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--licenses", type=Path, default=DEFAULT_LICENSES)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print what would be written or deleted, and write nothing",
    )
    args = parser.parse_args(argv)
    raw = args.src or os.environ.get(ENV_SRC)
    if not raw:
        parser.error(f"give --src <folder> or set {ENV_SRC}")
    src = Path(raw).resolve()
    if not src.is_dir():
        parser.error(f"not a folder: {src}")
    out = args.out.resolve()
    texts = [args.manifest.resolve(), args.report.resolve(), args.licenses.resolve()]
    for path in (out, *texts):
        if _inside(path, src):
            parser.error(f"outputs must be outside the source folder: {path}")
    if _inside(src, out):
        parser.error(f"--out must not hold the source folder: {out}")
    for path in texts:
        if _inside(path, out):
            parser.error(f"{path} must be outside --out, which is cleaned each run")
    try:
        label_map = load_label_map(args.config)
    except LabelMapError as error:
        parser.error(str(error))

    conversion = convert(src, label_map)
    planned = [
        *canonical_files(conversion, src, out),
        Planned(texts[0], manifest_text(conversion).encode()),
        Planned(texts[1], render_report(conversion, args.config).encode()),
        Planned(texts[2], render_licenses(conversion, label_map).encode()),
    ]
    try:
        changes = compare(planned, out)
    except OutputError as error:
        parser.error(str(error))

    counts = Counter(change.change for change in changes)
    found = sum(result.found for result in conversion.sources)
    left_out = [
        r.name for r in conversion.sources if r.config is None or not r.config.licensed
    ]
    summary = f"Converted {len(conversion.records)} of {found} images"
    if left_out:
        summary += f"; left out (no known license): {', '.join(left_out)}"
    tally = ", ".join(f"{kind} {counts[kind]}" for kind in Change)
    if args.dry_run:
        print(f"Dry run: nothing written. {summary}.")
        print(f"Files that would change: {tally}.")
        _print_changes(changes)
        return 0
    apply(changes, out)
    print(f"{summary}.\nFiles: {tally}.\nReport: {_shown(texts[1])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
