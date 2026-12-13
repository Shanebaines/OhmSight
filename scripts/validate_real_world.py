"""Check the real-world test photos in ``data/real_world/`` and their labels.

The real-world test set is photos of the student's own resistors, taken as
``docs/capture_guide.md`` says and labelled in ``data/real_world/labels.csv``.
It is only ever tested on: never trained or tuned on. This script checks:

- **Names and labels.** Every photo is named
  ``rw_<value>_<tolerance>_<light>_<cam>_<nn>.jpg`` and has exactly one row
  in ``labels.csv``; every row has a photo; every row's values are valid and
  agree with its file name. A value that cannot be shown with its band count
  and tolerance is an error; one outside the E series its tolerance implies
  is a warning (often a misread band).
- **Images.** Every photo can be decoded. Two photos with the same bytes are
  an error; two within the duplicate threshold of ``dedupe_and_split.py``
  are a warning, to check by eye (different resistors on one plain
  background can hash alike).
- **Never trained on.** No train or val image is a real-world photo: the
  same file, a name starting with ``rw_``, or a near duplicate.
  ``make split`` runs the same check before it writes a split.

Then it prints the counts per lighting and camera, background and band
count, and which targets of the capture guide are met. Missing targets are
not errors, so the set can be checked while it is being taken.

Run it with ``make validate-real-world``. Exit code 1 if there is any error.
Why: docs/decisions/0011-real-world-test-set.md.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path

from audit_data import Issue, ValueLabel, parse_ohms, value_problems
from convert_data import REPO_ROOT
from dedupe_and_split import (
    DEFAULT_MANIFEST,
    DEFAULT_REAL_WORLD,
    DEFAULT_SPLITS,
    THRESHOLD,
    TRAIN,
    VAL,
    Item,
    RealPhoto,
    close_pairs,
    real_world_leaks,
    real_world_photos,
)
from ohmsight.splits import FrozenSplitError, read_split

LABELS_FILE = "labels.csv"
TEMPLATE_FILE = "labels.csv.template"
COLUMNS = (
    "filename",
    "value_ohms",
    "tolerance_percent",
    "band_count",
    "lighting",
    "camera",
    "background",
)
LIGHTING = ("day", "warm", "cool")
CAMERAS = ("phone", "webcam")
BAND_COUNTS = ("3", "4", "5", "6")
# The capture guide's targets. Values are told apart by value, tolerance and
# band count, so the same value twice counts once.
TARGET_PHOTOS = 100
TARGET_VALUES = 20
TARGET_VALUES_PER_BAND_COUNT = {4: 8, 5: 8}
TARGET_BACKGROUNDS = 3

# rw_4K7_5_day_phone_01.jpg: the value as an IEC 60062 RKM code (R, K or M
# takes the place of the decimal point and means x1, x1000 or x1000000, so
# 4K7 is 4.7 kΩ), the tolerance in percent with "p" for a decimal point (0p5
# is ±0.5%), then light, camera and a two-digit number.
NAME = re.compile(
    r"rw_(?P<value>\d+[RKM]\d*)_(?P<tolerance>\d+(?:p\d+)?)"
    r"_(?P<lighting>[a-z]+)_(?P<camera>[a-z]+)_\d{2}\.jpg"
)
NAME_HELP = "rw_<value>_<tolerance>_<light>_<cam>_<nn>.jpg (rw_4K7_5_day_phone_01.jpg)"
BACKGROUND = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
GENERAL = ""  # problems that belong to no single photo are listed first


@dataclass(frozen=True)
class Label:
    """One valid row of ``labels.csv``."""

    filename: str
    ohms: Decimal
    tolerance: Decimal
    band_count: int
    lighting: str
    camera: str
    background: str

    @property
    def resistor(self) -> tuple[Decimal, Decimal, int]:
        """What tells resistor values apart: value, tolerance, band count."""
        return self.ohms, self.tolerance, self.band_count


@dataclass
class Validation:
    """What the checks found."""

    errors: list[tuple[str, str]] = field(default_factory=list)  # (where, what)
    warnings: list[tuple[str, str]] = field(default_factory=list)
    photos: int = 0
    rows: int = 0
    usable: list[Label] = field(default_factory=list)  # valid row, readable photo
    training_checked: int | None = None  # train and val images compared, if run
    training_leaks: list[str] = field(default_factory=list)  # which are real-world


class ValidationError(RuntimeError):
    """A check cannot run, for example because an input file is missing."""


# --- Labels -----------------------------------------------------------------------


def _number(text: str, column: str) -> tuple[Decimal | None, str]:
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None, f"{column} {text!r} is not a number"
    if not value.is_finite() or value <= 0:
        return None, f"{column} {text!r} must be a number above 0"
    return value, ""


def name_problems(filename: str, label: Label) -> list[str]:
    """Check a file name against the convention and against its row.

    Args:
        filename: The photo's file name.
        label: Its row, already checked on its own.

    Returns:
        The problems; empty if the name follows the convention and agrees.
    """
    match = NAME.fullmatch(filename)
    if match is None:
        return [f"the name does not follow {NAME_HELP}"]
    found = []
    ohms = parse_ohms(match["value"])
    if ohms != label.ohms:
        found.append(f"the name says {match['value']} but value_ohms is {label.ohms}")
    tolerance = Decimal(match["tolerance"].replace("p", "."))
    if tolerance != label.tolerance:
        found.append(
            f"the name says {match['tolerance']} but tolerance_percent is"
            f" {label.tolerance}"
        )
    for column in ("lighting", "camera"):
        if match[column] != getattr(label, column):
            found.append(
                f"the name says {match[column]} but {column} is"
                f" {getattr(label, column)}"
            )
    return found


def parse_row(row: Mapping[str, str]) -> tuple[Label | None, list[str], list[str]]:
    """Check one row of ``labels.csv``.

    Args:
        row: The row, with every column of COLUMNS.

    Returns:
        The label (None if a field is invalid), the errors and the warnings.
    """
    ohms, ohms_error = _number(row["value_ohms"], "value_ohms")
    tolerance, tolerance_error = _number(row["tolerance_percent"], "tolerance_percent")
    errors = [text for text in (ohms_error, tolerance_error) if text]
    band_count = int(row["band_count"]) if row["band_count"] in BAND_COUNTS else None
    if band_count is None:
        errors.append(f"band_count {row['band_count']!r} must be 3, 4, 5 or 6")
    if row["lighting"] not in LIGHTING:
        errors.append(
            f"lighting {row['lighting']!r} must be one of {', '.join(LIGHTING)}"
        )
    if row["camera"] not in CAMERAS:
        errors.append(f"camera {row['camera']!r} must be one of {', '.join(CAMERAS)}")
    if not BACKGROUND.fullmatch(row["background"]):
        errors.append(
            f"background {row['background']!r} must be lowercase words joined"
            " by '-', such as white-paper"
        )
    if errors or ohms is None or tolerance is None or band_count is None:
        return None, errors, []
    label = Label(
        row["filename"],
        ohms,
        tolerance,
        band_count,
        row["lighting"],
        row["camera"],
        row["background"],
    )
    warnings = []
    # The audit's rule: an error if no band colors can show the value, a
    # warning if it is outside its tolerance's E series. 6 bands are only
    # checked for the E series, as the tempco is not in labels.csv.
    for issue, text in value_problems(
        ValueLabel(ohms, tolerance, band_count), "the row"
    ):
        if issue is Issue.NONSTANDARD_VALUE:
            warnings.append(f"{text}: check the bands and the multimeter again")
        else:
            errors.append(text)
    errors += name_problems(row["filename"], label)
    return (None if errors else label), errors, warnings


def read_labels(path: Path) -> tuple[list[dict[str, str]], str]:
    """Read ``labels.csv``.

    Spreadsheet programs may add a byte order mark and empty rows; both are
    ignored. Columns other than COLUMNS are allowed and ignored.

    Returns:
        The rows (values without surrounding spaces), and an error, or "".
    """
    if not path.is_file():
        return [], (
            f"not found: copy {TEMPLATE_FILE} to {path.name} and add one row per photo"
        )
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            return [], f"lacks the columns {', '.join(missing)}"
        rows = [{c: (row[c] or "").strip() for c in COLUMNS} for row in reader]
    return [row for row in rows if any(row.values())], ""


# --- Training splits --------------------------------------------------------------


def training_images(manifest: Path, splits: Path) -> list[Item]:
    """Return the train and val images, with their hashes and file names.

    The ids come from the split lists, read with ``read_split`` (which also
    checks the frozen test list); the hashes come from the manifest.

    Raises:
        ValidationError: If the lists or the manifest are missing or disagree.
    """
    try:
        ids = {i: split for split in (TRAIN, VAL) for i in read_split(splits, split)}
    except (FrozenSplitError, FileNotFoundError) as error:
        raise ValidationError(f"cannot read the splits: {error}") from error
    try:
        with manifest.open(encoding="utf-8", newline="") as file:
            rows = {row["image_id"]: row for row in csv.DictReader(file)}
    except FileNotFoundError as error:
        raise ValidationError(
            f"{manifest} not found: run `make convert` and `make split` first"
        ) from error
    missing = sorted(set(ids) - set(rows))
    if missing:
        raise ValidationError(
            f"the splits list images that {manifest.name} does not have, such as"
            f" {missing[0]}: run `make split` again"
        )
    images = []
    for image_id, split in ids.items():
        row = rows[image_id]
        if not row.get("phash"):
            raise ValidationError(
                f"{manifest.name} has no pHash for {image_id}: run `make split`"
            )
        item = Item(row, int(row["phash"], 16))
        item.split = split
        images.append(item)
    return images


# --- All checks -------------------------------------------------------------------


def _duplicates(photos: Sequence[RealPhoto], threshold: int, found: Validation) -> None:
    """Add an error per repeated file and a warning per near-duplicate pair."""
    by_sha256: dict[str, list[str]] = defaultdict(list)
    for photo in photos:
        by_sha256[photo.sha256].append(photo.name)
    for first, *copies in by_sha256.values():
        found.errors += [
            (name, f"the same file as {first}: delete one of them") for name in copies
        ]
    hashed = [(photo.phash, photo) for photo in photos if photo.phash is not None]
    for distance, i, j in close_pairs([value for value, _ in hashed], threshold):
        (_, one), (_, other) = hashed[i], hashed[j]
        if one.sha256 != other.sha256:
            found.warnings.append(
                (
                    other.name,
                    f"{distance} bits from {one.name}, a near duplicate: look at"
                    " both, and delete one if they are the same shot",
                )
            )


def validate(
    folder: Path, manifest: Path, splits: Path, threshold: int = THRESHOLD
) -> Validation:
    """Run every check on the real-world folder.

    Args:
        folder: Normally ``data/real_world``.
        manifest: ``data/manifest.csv``, with the split columns.
        splits: ``data/splits``.
        threshold: The near-duplicate threshold in bits.

    Returns:
        The errors, warnings and counts.
    """
    found = Validation()
    if not folder.is_dir():
        found.errors.append((GENERAL, f"{folder} does not exist"))
        return found
    rows, error = read_labels(folder / LABELS_FILE)
    if error:
        found.errors.append((LABELS_FILE, error))
    photos = real_world_photos(folder)
    found.photos, found.rows = len(photos), len(rows)
    by_name = {photo.name: photo for photo in photos}

    times = Counter(row["filename"] for row in rows)
    labels: dict[str, Label] = {}
    for row in rows:
        name = row["filename"]
        if not name:
            found.errors.append((LABELS_FILE, "a row has no filename"))
            continue
        if times[name] > 1:
            problem = (name, f"listed {times[name]} times in {LABELS_FILE}")
            if problem not in found.errors:
                found.errors.append(problem)
            continue
        label, errors, warnings = parse_row(row)
        found.errors += [(name, text) for text in errors]
        found.warnings += [(name, text) for text in warnings]
        if name not in by_name:
            found.errors.append((name, f"in {LABELS_FILE}, but there is no such file"))
        elif label is not None:
            labels[name] = label

    for photo in photos:
        if photo.error:
            found.errors.append((photo.name, f"cannot be decoded: {photo.error}"))
        if photo.name not in times:
            found.errors.append((photo.name, f"no row in {LABELS_FILE}"))
    _duplicates(photos, threshold, found)

    try:
        training = training_images(manifest, splits)
    except ValidationError as error:
        found.errors.append((GENERAL, f"TRAINING CHECK NOT RUN: {error}"))
    else:
        found.training_checked = len(training)
        found.training_leaks = real_world_leaks(training, photos, threshold)
        found.errors += [
            (GENERAL, f"REAL-WORLD PHOTO IN TRAINING: {leak}")
            for leak in found.training_leaks
        ]

    bad = {where for where, _ in found.errors}
    found.usable = [label for name, label in sorted(labels.items()) if name not in bad]
    return found


# --- Output -----------------------------------------------------------------------


def _counts(counter: Counter[str]) -> str:
    return ", ".join(f"{key} {n}" for key, n in sorted(counter.items())) or "none"


def targets(usable: Sequence[Label]) -> list[tuple[bool, str]]:
    """Compare the usable photos with the capture guide's targets.

    Returns:
        (met, sentence) per target.
    """
    values = {label.resistor for label in usable}
    per_band_count = Counter(band_count for _, _, band_count in values)
    backgrounds = {label.background for label in usable}
    lighting = {label.lighting for label in usable}
    cameras = {label.camera for label in usable}
    found = [
        (
            len(usable) >= TARGET_PHOTOS,
            f"at least {TARGET_PHOTOS} photos (now {len(usable)})",
        ),
        (
            len(values) >= TARGET_VALUES,
            f"at least {TARGET_VALUES} different resistor values (now {len(values)})",
        ),
    ]
    for band_count, target in TARGET_VALUES_PER_BAND_COUNT.items():
        now = per_band_count[band_count]
        found.append(
            (
                now >= target,
                f"at least {target} {band_count}-band values (now {now})",
            )
        )
    found += [
        (
            lighting == set(LIGHTING),
            f"every lighting: {', '.join(LIGHTING)} (now {len(lighting)})",
        ),
        (
            cameras == set(CAMERAS),
            f"both cameras: {', '.join(CAMERAS)} (now {len(cameras)})",
        ),
        (
            len(backgrounds) >= TARGET_BACKGROUNDS,
            f"at least {TARGET_BACKGROUNDS} backgrounds (now {len(backgrounds)})",
        ),
    ]
    return found


def _table(usable: Sequence[Label]) -> list[str]:
    """Return the photo counts per lighting (rows) and camera (columns)."""
    cells = Counter((label.lighting, label.camera) for label in usable)
    columns = (*CAMERAS, "total")
    width = max(len(word) for word in (*LIGHTING, *columns, "lighting"))

    def line(first: str, cells: Sequence[object]) -> str:
        return (
            "  " + first.ljust(width) + "".join(f"{c}".rjust(width + 2) for c in cells)
        )

    lines = [line("lighting", columns)]
    for light in (*LIGHTING, "total"):
        counts = [
            sum(
                n
                for (lit, cam), n in cells.items()
                if light in (lit, "total") and camera in (cam, "total")
            )
            for camera in columns
        ]
        lines.append(line(light, counts))
    return lines


def render(found: Validation, folder: Path) -> str:
    """Return the printed summary: problems, counts and targets."""
    lines = [
        f"Real-world test set in {_shown(folder)}: {_plural(found.photos, 'photo')},"
        f" {_plural(found.rows, 'row')} in {LABELS_FILE}.",
    ]
    for title, problems in (("ERRORS", found.errors), ("WARNINGS", found.warnings)):
        if problems:
            lines += ["", f"{title} ({len(problems)})"]
            for where, what in sorted(problems):
                lines.append(f"  {where}: {what}" if where else f"  {what}")
    usable = found.usable
    checked = found.training_checked
    if checked is not None and found.training_leaks:
        leaks = len(found.training_leaks)
        what = "is a real-world photo" if leaks == 1 else "are real-world photos"
        lines += [
            "",
            f"Training check: FAILED, {leaks} of the {checked} train and val images"
            f" {what} (see ERRORS).",
        ]
    elif checked is not None:
        lines += [
            "",
            f"Training check: passed, none of the {checked} train and val images is"
            " a real-world photo.",
        ]
    lines += [
        "",
        f"Usable photos (a valid row and a readable image): {len(usable)}",
        "",
        "Photos per lighting and camera:",
        *_table(usable),
        "",
        "Photos per background: "
        + _counts(Counter(label.background for label in usable)),
        "Photos per band count: "
        + _counts(Counter(f"{label.band_count}-band" for label in usable)),
        "",
        "Capture guide targets:",
        *(
            f"  {'met    ' if met else 'NOT MET'}  {text}"
            for met, text in targets(usable)
        ),
        "",
    ]
    warnings = _plural(len(found.warnings), "warning")
    if found.errors:
        lines.append(
            f"Result: FAILED, {_plural(len(found.errors), 'error')} and {warnings}."
            " Fix the errors and run again."
        )
    else:
        lines.append(f"Result: OK, no errors and {warnings}.")
    return "\n".join(lines)


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def _shown(path: Path) -> str:
    """Show a path with ``/``, relative to the repository when inside it."""
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    return resolved.as_posix()


def main(argv: Sequence[str] | None = None) -> int:
    """Check the real-world test set from the command line.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 if there is no error (warnings and missing targets are allowed),
        1 otherwise. Usage errors exit with 2.
    """
    parser = argparse.ArgumentParser(
        description="Check the real-world test photos and data/real_world/labels.csv."
    )
    parser.add_argument("--folder", type=Path, default=DEFAULT_REAL_WORLD)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--threshold", type=int, default=THRESHOLD)
    args = parser.parse_args(argv)
    if not 0 <= args.threshold < 64:
        parser.error("--threshold must be 0 to 63 bits")
    found = validate(args.folder, args.manifest, args.splits, args.threshold)
    print(render(found, args.folder))
    return 1 if found.errors else 0


if __name__ == "__main__":
    sys.exit(main())
