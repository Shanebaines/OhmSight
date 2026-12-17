"""Evaluate the whole system on the frozen test split and the real-world set.

``make eval`` runs the exported models (``models/``) through the pipeline the
app uses (``ohmsight.pipeline``) and writes only generated files:

- ``reports/metrics.json``: every number, with how it was measured;
- ``reports/evaluation.md``: the report, written from those numbers;
- ``reports/failures.md`` and ``reports/failures.png``: the worst failures,
  what they have in common and what to try next;
- ``reports/model_metrics_for_web.json``: what the web app's "Model &
  performance" page reads;
- the block between the metrics markers of ``docs/MODEL_CARD.md``.

What it measures, on every set whose labels allow it:

- **detection**: mAP, and precision and recall at the pipeline's fixed
  threshold, on the test split's labelled resistor boxes;
- **band count** and **colors**: on your labelled test crops
  (docs/band_labels.md), and on the bands the pipeline found where the true
  band count and colors are known;
- **end to end** (``ohmsight.eval.endtoend``): exact match of value and
  tolerance, within one E-series step, confidently wrong, answered and
  false alarms, broken down by set, source, band count, lighting,
  background and camera;
- **ablations**: each a separate run of the pipeline on the same photos;
- **latency** per stage, on this machine.

What the labels do not allow is reported as not measurable, with what is
missing; no number is made up. Nothing is fitted or tuned on the test split
or the real-world set: the thresholds are the pipeline's defaults, and the
classical baseline is fitted on train crops and calibrated on val crops. Why:
docs/decisions/0021-evaluation.md.

Usage:
    uv run python scripts/evaluate.py
    make eval
"""

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any, Final, Protocol

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageOps

import evaluation_report
from convert_data import REPO_ROOT
from eval_detector import _write, read_truth
from ohmsight.color import CLASSES
from ohmsight.color.baseline import BaselineClassifier, KnnBaseline, features_of
from ohmsight.color.calibration import TEMPERATURE_RANGE, calibrate
from ohmsight.color.crops import SIZE
from ohmsight.color.whitebalance import WHITE_BALANCES, Gains, WhiteBalance
from ohmsight.decode.colors import Color
from ohmsight.decode.formatting import format_resistance, format_tolerance
from ohmsight.eval.bands import evaluate_bands
from ohmsight.eval.color import ColorMetrics, confusion_matrix, evaluate_colors
from ohmsight.eval.detection import (
    IOU_THRESHOLDS,
    ImageBoxes,
    box_iou,
    evaluate,
    operating_point,
)
from ohmsight.eval.endtoend import (
    UNKNOWN,
    Case,
    Outcome,
    Summary,
    Truth,
    aligned_colors,
    failure_rank,
    group_by,
    outcome,
    summarize,
    truth_from_colors,
    truth_from_value,
)
from ohmsight.eval.latency import stage_stats
from ohmsight.paths import DATA_DIR, MODELS_DIR, REAL_WORLD_DIR, display_path
from ohmsight.pipeline import (
    STAGES,
    Detector,
    Failure,
    OhmSightPipeline,
    PipelineResult,
    PipelineSettings,
    prepare,
)
from ohmsight.runtime.onnx_models import (
    THREADING,
    ColorModel,
    ModelError,
    ModelInfo,
    YoloModel,
    load,
    read_manifest,
)
from ohmsight.splits import FrozenSplitError, read_split
from ohmsight.train.bands import LABELLED_DIR, BandsError, crop_id, labelled_crops
from ohmsight.train.color import DERIVED_DIR, BandRecord, ColorError, read_bands
from ohmsight.train.color import load_band as _load_band
from ohmsight.train.common import git_state
from ohmsight.train.yolo import image_index
from ohmsight.vision.bands import BandPredictor
from validate_real_world import validate

FloatArray = npt.NDArray[np.float64]

DEFAULT_REPORTS = REPO_ROOT / "reports"
DEFAULT_CARD = REPO_ROOT / "docs" / "MODEL_CARD.md"
DEFAULT_SPLITS = REPO_ROOT / "data" / "splits"
DEFAULT_CANONICAL = DATA_DIR / "canonical"
DEFAULT_MANIFEST = DATA_DIR / "manifest.csv"
COLOR_LABELS: Final = "colors.csv"
ABLATIONS_FOLDER: Final = "ablations"

FORMAT: Final = "ohmsight-evaluation-1"
TEST: Final = "test split"
REAL_WORLD: Final = "real-world"
NO_RESISTOR: Final = "no resistor"
MIXED: Final = "mixed"
BREAKDOWNS: Final = ("set", "source", "band_count", "lighting", "background", "camera")
"""The attributes every metric is broken down by, where they are known."""

CONFIDENCE_FLOOR: Final = 0.001
"""Lowest score kept for mAP, so the curve reaches as far as a model can."""
BAND_MAX_DETECTIONS: Final = 30  # as scripts/eval_bands.py
WARMUP: Final = 10
RUNS: Final = 200
LATENCY_PHOTOS: Final = 20
"""Test photos with a resistor the latency runs cycle through, read once."""
FAILURES_SHOWN: Final = 30
DECIMALS: Final = 4

MAIN: Final = "cnn"


class EvalError(RuntimeError):
    """The evaluation cannot run; the message says why."""


class ScoredColor(Protocol):
    """A color classifier with logits and a temperature (CNN or baseline)."""

    @property
    def white_balance(self) -> WhiteBalance:
        """``none`` or ``gray_world``."""
        ...  # pragma: no cover

    @property
    def temperature(self) -> float:
        """The temperature fitted on val."""
        ...  # pragma: no cover

    def logits(self, crops: Sequence[Image.Image], gains: Gains) -> FloatArray:
        """Return logits of band crops, shape (n, 12), in ``CLASSES`` order."""
        ...  # pragma: no cover

    def probabilities(self, crops: Sequence[Image.Image], gains: Gains) -> FloatArray:
        """Return calibrated probabilities, shape (n, 12)."""
        ...  # pragma: no cover


# --- Models ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Models:
    """The exported models of one folder, opened once.

    Attributes:
        folder: The folder with ``model_manifest.json``.
        detector: The resistor detector at the pipeline's threshold.
        detector_all: The same model keeping boxes down to
            ``CONFIDENCE_FLOOR``, for mAP.
        bands: The band localizer at the pipeline's threshold.
        bands_all: The same, down to ``CONFIDENCE_FLOOR``.
        color: The color classifier.
        info: The manifest's entries, by model name.
    """

    folder: Path
    detector: Detector
    detector_all: Detector
    bands: BandPredictor
    bands_all: BandPredictor
    color: ScoredColor
    info: Mapping[str, ModelInfo]

    def pipeline(self, settings: PipelineSettings) -> OhmSightPipeline:
        """The pipeline of these models."""
        return OhmSightPipeline(self.detector, self.bands, self.color, settings)


def load_models(folder: Path, settings: PipelineSettings) -> Models:
    """Open the exported models in ``folder`` (the tests put fakes in its place).

    Raises:
        ModelError: If a model is missing, changed or wrongly described, or
            ONNX Runtime is not installed.
    """
    info = read_manifest(folder)
    detector_session, detector_info = load(folder, "detector")
    bands_session, bands_info = load(folder, "bands")
    return Models(
        folder=folder,
        detector=YoloModel(
            detector_session, detector_info, confidence=settings.detector_confidence
        ),
        detector_all=YoloModel(
            detector_session, detector_info, confidence=CONFIDENCE_FLOOR
        ),
        bands=YoloModel(bands_session, bands_info, confidence=settings.band_confidence),
        bands_all=YoloModel(
            bands_session,
            bands_info,
            confidence=CONFIDENCE_FLOOR,
            max_detections=BAND_MAX_DETECTIONS,
        ),
        color=ColorModel.load(folder),
        info=info,
    )


def model_record(info: Mapping[str, ModelInfo]) -> dict[str, Any]:
    """Describe each model: file, checksum, size, run and input."""
    out: dict[str, Any] = {}
    for name, model in info.items():
        entry: dict[str, Any] = {
            "file": model.path.name,
            "sha256": model.sha256,
            "size_mb": round(model.path.stat().st_size / 1e6, 1)
            if model.path.is_file()
            else None,
            "version": model.version,
            "kind": model.kind,
            "precision": model.precision,
            "input": f"{model.size[0]} x {model.size[1]}",
            "classes": len(model.classes),
            "architecture": model.training.get("architecture"),
        }
        if model.kind == "color":
            entry["temperature"] = model.temperature
            entry["white_balance"] = model.white_balance
        out[name] = entry
    return out


# --- Photos ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Photo:
    """One photo to evaluate and what is labelled in it.

    Attributes:
        name: Its image id (test split) or file name (real-world).
        path: The image file.
        set: ``TEST`` or ``REAL_WORLD``.
        boxes: The labelled resistor boxes (test split); None if boxes are
            not labelled (real-world).
        truths: The truth of each labelled resistor, None where its value is
            not labelled; one truth for a real-world photo.
        attributes: What the breakdowns group by.
    """

    name: str
    path: Path
    set: str
    boxes: FloatArray | None
    truths: tuple[Truth | None, ...]
    attributes: Mapping[str, str]

    @property
    def has_resistor(self) -> bool:
        """A resistor is labelled in the photo (always, in the real-world set)."""
        return self.boxes is None or len(self.boxes) > 0

    @property
    def labelled(self) -> bool:
        """The value of every resistor in the photo is labelled."""
        return (
            self.has_resistor
            and bool(self.truths)
            and all(truth is not None for truth in self.truths)
        )


@dataclass(frozen=True)
class PhotoSet:
    """The photos of one set and what went wrong reading their labels.

    Attributes:
        photos: The photos evaluated.
        files: Photos found, evaluated or not.
        problems: Label problems, ``where: what``; those photos or labels are
            left out.
        warnings: Label warnings (real-world), to check by eye.
    """

    photos: list[Photo]
    files: int
    problems: list[str]
    warnings: int = 0


def open_photo(path: Path) -> Image.Image:
    """Read an image upright (EXIF orientation applied), fully loaded."""
    with Image.open(path) as opened:
        upright = ImageOps.exif_transpose(opened)
        upright.load()
        return upright


def read_color_labels(path: Path) -> tuple[dict[str, tuple[Color, ...]], list[str]]:
    """Read ``data/band_labels/colors.csv``: band colors per crop, left to right.

    Returns:
        The colors by crop id, and the rows that could not be read.
    """
    if not path.is_file():
        return {}, []
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    colors: dict[str, tuple[Color, ...]] = {}
    problems = []
    for number, row in enumerate(rows, start=2):
        crop = (row.get("crop_id") or "").strip()
        try:
            colors[crop] = tuple(Color(n) for n in (row.get("colors") or "").split())
        except ValueError as error:
            problems.append(f"{path.name}, line {number}: {error}")
    return colors, problems


def read_sources(manifest: Path) -> dict[str, str]:
    """Return the source of each image id in ``data/manifest.csv``."""
    if not manifest.is_file():
        return {}
    with manifest.open(encoding="utf-8", newline="") as file:
        return {row["image_id"]: row["source"] for row in csv.DictReader(file)}


def _band_count(truths: Sequence[Truth | None], has_resistor: bool) -> str | None:
    if not has_resistor:
        return NO_RESISTOR
    if not truths or any(truth is None for truth in truths):
        return None
    counts = {truth.band_count for truth in truths if truth is not None}
    return str(counts.pop()) if len(counts) == 1 else MIXED


def read_test_set(
    canonical: Path, splits: Path, manifest: Path, band_labels: Path
) -> PhotoSet:
    """Read the frozen test split's photos, boxes and labelled colors.

    Raises:
        FrozenSplitError: If the test list changed since it was frozen.
        EvalError: If a test photo is missing.
    """
    ids = read_split(splits, "test")
    images = canonical / "detection" / "images"
    index = image_index(images) if images.is_dir() else {}
    sources = read_sources(manifest)
    colors, problems = read_color_labels(band_labels / COLOR_LABELS)
    photos = []
    for image_id in ids:
        if image_id not in index:
            raise EvalError(
                f"test photo {image_id} is not in {images}: run `make convert` first"
            )
        boxes = read_truth(index[image_id])
        truths: list[Truth | None] = []
        for number in range(len(boxes)):
            crop = crop_id(image_id, number)
            truth = None
            if crop in colors:
                try:
                    truth = truth_from_colors(colors[crop])
                except ValueError as error:
                    problems.append(f"{crop}: {error}")
            truths.append(truth)
        attributes = {"set": TEST, "source": sources.get(image_id, UNKNOWN)}
        band_count = _band_count(truths, len(boxes) > 0)
        if band_count is not None:
            attributes["band_count"] = band_count
        photos.append(
            Photo(image_id, index[image_id], TEST, boxes, tuple(truths), attributes)
        )
    return PhotoSet(photos, len(ids), problems)


def read_real_world(folder: Path, manifest: Path, splits: Path) -> PhotoSet:
    """Read the real-world photos whose labels pass ``make validate-real-world``.

    Photos with an error are left out and listed.
    """
    found = validate(folder, manifest, splits)
    if not found.photos:
        return PhotoSet([], 0, [])
    photos = [
        Photo(
            label.filename,
            folder / label.filename,
            REAL_WORLD,
            None,
            (truth_from_value(label.ohms, label.tolerance, label.band_count),),
            {
                "set": REAL_WORLD,
                "source": REAL_WORLD,
                "band_count": str(label.band_count),
                "lighting": label.lighting,
                "background": label.background,
                "camera": label.camera,
            },
        )
        for label in found.usable
    ]
    problems = [f"{where or 'general'}: {what}" for where, what in found.errors]
    return PhotoSet(photos, found.photos, problems, len(found.warnings))


# --- Reading photos with the pipeline -------------------------------------------------


@dataclass(frozen=True)
class Read:
    """One photo read by one variant of the pipeline."""

    photo: Photo
    result: PipelineResult
    case: Case


def to_case(photo: Photo, result: PipelineResult) -> Case:
    """Compare a result with the photo's labels.

    On the test split, the resistor read is the labelled box the box read
    overlaps most, if their IoU is at least 0.5; its truth is that box's.
    """
    found = result.box is not None
    on_resistor: bool | None = None
    truth = None
    if photo.boxes is None:
        truth = photo.truths[0] if photo.truths else None
    elif result.box is not None:
        on_resistor = False
        if len(photo.boxes):
            overlaps = box_iou(np.array([result.box], dtype=np.float64), photo.boxes)[0]
            best = int(np.argmax(overlaps))
            if overlaps[best] >= IOU_THRESHOLDS[0]:
                on_resistor = True
                truth = photo.truths[best]
    decoded = result.decoded
    attributes = dict(photo.attributes)
    if result.failure is not None:
        attributes["failure"] = str(result.failure)
    return Case(
        name=photo.name,
        has_resistor=photo.has_resistor,
        labelled=photo.labelled,
        truth=truth,
        found=found,
        on_resistor=on_resistor,
        guess=None if decoded is None else (decoded.ohms, decoded.tolerance),
        confident=result.ok,
        confidence=None if result.confidence is None else result.confidence.overall,
        attributes=attributes,
    )


def read_photos(pipeline: OhmSightPipeline, photos: Sequence[Photo]) -> list[Read]:
    """Read every photo with one variant of the pipeline."""
    reads = []
    for photo in photos:
        result = pipeline.predict(open_photo(photo.path))
        reads.append(Read(photo, result, to_case(photo, result)))
    return reads


# --- Metric records -------------------------------------------------------------------


def _r(value: float | None, decimals: int = DECIMALS) -> float | None:
    return None if value is None else round(value, decimals)


def missing(reason: str) -> dict[str, Any]:
    """The record of a metric that cannot be measured, saying why."""
    return {"measured": False, "missing": reason}


def summary_record(summary: Summary) -> dict[str, Any]:
    """Counts and rates of ``ohmsight.eval.endtoend.summarize``."""
    return {
        "measured": True,
        "photos": summary.photos,
        "with_resistor": summary.with_resistor,
        "without_resistor": summary.without_resistor,
        "verifiable": summary.verifiable,
        "exact": summary.exact,
        "exact_rate": _r(summary.exact_rate),
        "within_one_step": summary.within_one_step,
        "within_one_step_rate": _r(summary.within_one_step_rate),
        "confidently_wrong": summary.confidently_wrong,
        "confidently_wrong_rate": _r(summary.confidently_wrong_rate),
        "answered": summary.answered,
        "answered_rate": _r(summary.answered_rate),
        "false_alarms": summary.false_alarms,
        "false_alarm_rate": _r(summary.false_alarm_rate),
        "outcomes": {str(kind): count for kind, count in summary.outcomes.items()},
    }


def breakdowns(
    reads: Sequence[Read], record: Callable[[Sequence[Read]], dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Apply ``record`` to every group of every attribute in ``BREAKDOWNS``.

    Groups are those of ``ohmsight.eval.endtoend.group_by``. An attribute
    nobody has (every photo in ``UNKNOWN``) is left out.
    """
    by_case = {id(read.case): read for read in reads}
    out = {}
    for attribute in BREAKDOWNS:
        groups = group_by([read.case for read in reads], attribute)
        if set(groups) != {UNKNOWN}:
            out[attribute] = {
                name: record([by_case[id(case)] for case in group])
                for name, group in groups.items()
            }
    return out


def detection_record(records: Sequence[ImageBoxes], threshold: float) -> dict[str, Any]:
    """MAP over all scores, and the operating point at the pipeline's threshold."""
    metrics = evaluate(records)
    point = operating_point(records, threshold)
    return {
        "measured": True,
        "images": metrics.images,
        "images_without_resistor": metrics.images_without_truth,
        "labelled_boxes": metrics.truth_boxes,
        "map50": _r(metrics.map50),
        "map50_95": _r(metrics.map50_95),
        "score_threshold": threshold,
        "precision": _r(point.precision),
        "recall": _r(point.recall),
        "f1": _r(point.f1),
        "true_positives": point.true_positives,
        "false_positives": point.false_positives,
        "missed": point.misses,
        "images_without_resistor_with_a_box": point.negatives_with_detection,
    }


def detect_all(
    detector: Detector, photos: Sequence[Photo], settings: PipelineSettings
) -> list[ImageBoxes]:
    """Run a detector, every box down to its floor, on the photos with boxes.

    Each photo is prepared as the pipeline prepares it, and the boxes are
    mapped back to the photo's pixels, where the labels are.
    """
    records = []
    for photo in photos:
        if photo.boxes is None:
            continue
        prepared = prepare(open_photo(photo.path), settings.max_side)
        boxes, scores = detector.predict(prepared.pixels)
        mapped = [
            prepared.box_to_photo((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
            for b in np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        ]
        records.append(ImageBoxes.of(photo.boxes, mapped, scores))
    return records


def detection_metrics(
    detector: Detector, test: Sequence[Photo], settings: PipelineSettings
) -> dict[str, Any]:
    """Detection on the test split: overall and by source."""
    records = detect_all(detector, test, settings)
    boxed = [photo for photo in test if photo.boxes is not None]
    if not sum(len(record.truth) for record in records):
        return missing("no labelled resistor box in the test split")
    by_source: dict[str, list[ImageBoxes]] = {}
    for photo, record in zip(boxed, records, strict=True):
        by_source.setdefault(photo.attributes["source"], []).append(record)
    return {
        **detection_record(records, settings.detector_confidence),
        "by_source": {
            source: detection_record(group, settings.detector_confidence)
            if sum(len(r.truth) for r in group)
            else missing("no labelled resistor box")
            for source, group in sorted(by_source.items())
        },
    }


def found_record(cases: Sequence[Case]) -> dict[str, Any]:
    """Of the photos with a resistor, the share where a resistor was found."""
    with_resistor = [case for case in cases if case.has_resistor]
    found = sum(case.found for case in with_resistor)
    return {
        "photos": len(with_resistor),
        "found": found,
        "rate": _r(found / len(with_resistor)) if with_resistor else None,
    }


def _band_stage_ran(read: Read) -> bool:
    return read.result.box is not None and read.result.failure not in (
        Failure.NO_RESISTOR,
        Failure.NO_COLOR,
        Failure.TOO_SMALL,
    )


def band_count_record(reads: Sequence[Read]) -> dict[str, Any]:
    """Band count accuracy on the resistors read whose band count is known."""
    checked = [
        read
        for read in reads
        if read.case.truth is not None
        and read.case.on_resistor is not False
        and _band_stage_ran(read)
    ]
    if not checked:
        return missing("no resistor with a known band count reached the band stage")
    right = sum(
        len(read.result.bands) == read.case.truth.band_count
        for read in checked
        if read.case.truth is not None
    )
    found = Counter(
        len(read.result.bands) - read.case.truth.band_count
        for read in checked
        if read.case.truth is not None
    )
    return {
        "measured": True,
        "resistors": len(checked),
        "right": right,
        "accuracy": _r(right / len(checked)),
        "found_minus_true": {str(k): v for k, v in sorted(found.items())},
    }


def color_pairs(reads: Iterable[Read]) -> list[tuple[Color, Color]]:
    """(true, found) color pairs of the resistors read with the right band count."""
    pairs = []
    for read in reads:
        truth = read.case.truth
        if truth is None or truth.colors is None or read.case.on_resistor is False:
            continue
        found = [band.color for band in read.result.bands]
        if any(color is None for color in found):
            continue
        pairs += aligned_colors([c for c in found if c is not None], truth.colors)
    return pairs


def pairs_record(pairs: Sequence[tuple[Color, Color]]) -> dict[str, Any]:
    """Accuracy, per-color recall and the confusion matrix of color pairs."""
    if not pairs:
        return missing("no band with a known color was read")
    matrix = confusion_matrix(
        [CLASSES.index(true) for true, _ in pairs],
        [CLASSES.index(found) for _, found in pairs],
    )
    return {
        "measured": True,
        "bands": len(pairs),
        "accuracy": _r(float(np.trace(matrix)) / len(pairs)),
        "per_color": {
            str(color): {
                "bands": int(matrix[i].sum()),
                "recall": _r(float(matrix[i, i]) / int(matrix[i].sum()))
                if matrix[i].sum()
                else None,
            }
            for i, color in enumerate(CLASSES)
        },
        "confusion": _confusion(matrix),
    }


def _confusion(matrix: npt.NDArray[np.int64]) -> dict[str, Any]:
    return {
        "rows": "true color",
        "columns": "predicted color",
        "order": [str(color) for color in CLASSES],
        "counts": matrix.tolist(),
    }


def color_metrics_record(metrics: ColorMetrics) -> dict[str, Any]:
    """``ohmsight.eval.color`` metrics of one classifier on labelled crops."""
    return {
        "measured": True,
        "bands": metrics.samples,
        "accuracy": _r(metrics.accuracy),
        "balanced_accuracy": _r(metrics.balanced_accuracy),
        "ece_calibrated": _r(metrics.ece_calibrated),
        "temperature": _r(metrics.temperature),
        "per_color": {
            str(color): {
                "bands": scores.support,
                "recall": _r(scores.recall),
                "precision": _r(scores.precision),
            }
            for color, scores in metrics.per_color.items()
        },
        "group_confusion": {
            name: _r(share) for name, share in metrics.group_confusion.items()
        },
        "confusion": _confusion(metrics.confusion),
    }


# --- Labelled test crops (stage metrics) ----------------------------------------------


def labelled_band_metrics(
    bands_all: BandPredictor, band_labels: Path, splits: Path, threshold: float
) -> dict[str, Any]:
    """The band localizer on your labelled test crops, at the pipeline's threshold."""
    hint = "label the band boxes of the test crops (docs/band_labels.md)"
    try:
        crops = labelled_crops(band_labels, splits).by_split["test"]
    except BandsError as error:
        return missing(f"{error}; {hint}")
    if not crops:
        return missing(f"no labelled test crop: {hint}")
    records = []
    for path in crops:
        boxes, scores = bands_all.predict(open_photo(path).convert("RGB"))
        records.append(ImageBoxes.of(read_truth(path), boxes, scores))
    try:
        metrics = evaluate_bands(records, threshold)
    except ValueError as error:
        return missing(f"{error}; {hint}")
    return {
        "measured": True,
        "crops": metrics.crops,
        "labelled_bands": metrics.labelled_bands,
        "score_threshold": threshold,
        "count_accuracy": _r(metrics.count_accuracy),
        "found_minus_true": {str(k): v for k, v in metrics.count_errors.items()},
        "order_accuracy": _r(metrics.order_accuracy),
        "mean_iou": _r(metrics.mean_iou),
        "map50": _r(metrics.detection.map50),
        "map50_95": _r(metrics.detection.map50_95),
    }


def classifier_logits(
    classifier: ScoredColor, records: Sequence[BandRecord]
) -> FloatArray:
    """Logits of band crops, photo by photo (each photo has its own gains)."""
    out = np.zeros((len(records), len(CLASSES)), dtype=np.float64)
    by_photo: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        by_photo.setdefault(record.image_id, []).append(index)
    for indexes in by_photo.values():
        crops = [Image.fromarray(_load_band(records[i], "none", SIZE)) for i in indexes]
        out[indexes] = classifier.logits(crops, records[indexes[0]].gains)
    return out


def labelled_color_metrics(
    classifiers: Mapping[str, ScoredColor], records: Sequence[BandRecord]
) -> dict[str, Any]:
    """Each classifier on your labelled test band crops."""
    test = [r for r in records if r.source == "real" and r.split == "test"]
    if not test:
        return missing(
            "no labelled test band crop: add the test crops' colors"
            " (docs/band_labels.md, section 5) and run `make color-crops`"
        )
    labels = np.array([record.label for record in test], dtype=np.int64)
    return {
        "measured": True,
        "classifiers": {
            key: color_metrics_record(
                evaluate_colors(
                    classifier_logits(classifier, test),
                    labels,
                    classifier.temperature,
                )
            )
            for key, classifier in classifiers.items()
        },
    }


def read_band_records(colors_dir: Path) -> list[BandRecord]:
    """The band crops of ``make color-crops``; none if it was not run."""
    try:
        return read_bands(colors_dir)
    except ColorError:
        return []


def fit_baselines(
    records: Sequence[BandRecord],
) -> tuple[dict[WhiteBalance, BaselineClassifier], str]:
    """Fit the classical baseline under each white balance, as eval_color does.

    It is fitted on the train crops (synthetic and real) and its temperature
    on the val crops: your real val crops if there are any, else the
    synthetic holdout, as the CNN (configs/color.yaml). Test crops are never
    used.

    Returns:
        The fitted baselines, and what their temperature was fitted on.

    Raises:
        EvalError: If there are no train or no val crops.
    """
    train = [r for r in records if r.split == "train"]
    val = [r for r in records if r.source == "real" and r.split == "val"]
    val_name = "real val"
    if not val:
        val = [r for r in records if r.source == "synthetic" and r.split == "holdout"]
        val_name = "synthetic holdout"
    if not train or not val:
        raise EvalError("no train or val band crops: run `make color-crops`")

    def labels(chosen: Sequence[BandRecord]) -> npt.NDArray[np.int64]:
        return np.array([record.label for record in chosen], dtype=np.int64)

    baselines = {}
    for white_balance in WHITE_BALANCES:

        def features(chosen: Sequence[BandRecord], wb: WhiteBalance) -> FloatArray:
            return features_of([_load_band(record, wb) for record in chosen])

        model = KnnBaseline().fit(features(train, white_balance), labels(train))
        calibration = calibrate(
            model.logits(features(val, white_balance)), labels(val), fitted_on=val_name
        )
        baselines[white_balance] = BaselineClassifier(
            model, calibration.temperature, white_balance
        )
    return baselines, val_name


# --- Variants and ablations -----------------------------------------------------------


@dataclass(frozen=True)
class Variant:
    """One configuration of the system, run on the same photos as the others.

    Attributes:
        key: Its name in metrics.json.
        name: What it is, for people.
        pipeline: The pipeline; None if it cannot run.
        detector_all: Its detector down to the floor, if it differs from the
            main one (for detection metrics).
        color: Its color classifier, if it differs (for stage color metrics).
        missing: Why it cannot run.
        how: What to do so it can.
    """

    key: str
    name: str
    pipeline: OhmSightPipeline | None
    detector_all: Detector | None = None
    color: ScoredColor | None = None
    missing: str | None = None
    how: str | None = None


ABLATIONS: Final = (
    (
        "classical_vs_cnn",
        "Classical baseline or CNN for the band colors?",
        ("cnn", "classical"),
    ),
    (
        "white_balance",
        "White balance (gray world) on or off?",
        ("classical", "classical_gray_world", "cnn", "cnn_gray_world"),
    ),
    ("e_series_prior", "E-series prior on or off in the decoder?", ("cnn", "no_prior")),
    (
        "synthetic_data",
        "Synthetic images in the detector's training or not?",
        ("cnn", "detector_synthetic"),
    ),
)
"""Each ablation: its key, its question and the variants it compares."""


def _run_weights(info: Mapping[str, ModelInfo], name: str) -> str:
    model = info.get(name)
    version = model.version if model is not None else "<time>"
    return f"runs/{name}/{version}/weights/best.pt"


def _export_command(info: Mapping[str, ModelInfo], replaced: str, out: str) -> str:
    weights = {
        name: _run_weights(info, name) for name in ("detector", "bands", "color")
    }
    weights[replaced] = f"runs/{replaced}/<new time>/weights/best.pt"
    return (
        "uv run python scripts/export_onnx.py"
        f" --detector {weights['detector']} --bands {weights['bands']}"
        f" --color {weights['color']} --out {out}"
    )


def ablation_variant(
    folder: Path,
    key: str,
    name: str,
    main: Models,
    settings: PipelineSettings,
    *,
    replaced: str,
    train: str,
) -> Variant:
    """A variant whose models need another training run, if it has been made.

    Args:
        folder: Where its export goes (``models/ablations/<name>/``).
        key: The variant's key.
        name: What it is.
        main: The main models: everything but the replaced one comes from them.
        settings: The pipeline's thresholds.
        replaced: ``detector`` or ``color``: the model this variant changes.
        train: How to train that model.
    """
    how = (
        f"{train}; then export it with the main models' other weights:"
        f" `{_export_command(main.info, replaced, display_path(folder))}`;"
        " then run `make eval` again"
    )
    if not (folder / "model_manifest.json").is_file():
        return Variant(key, name, None, missing="not trained yet", how=how)
    try:
        other = load_models(folder, settings)
    except ModelError as error:
        return Variant(key, name, None, missing=f"cannot load: {error}", how=how)
    if replaced == "detector":
        return Variant(
            key,
            name,
            replace(main.pipeline(settings), detector=other.detector),
            detector_all=other.detector_all,
        )
    if other.color.white_balance == main.color.white_balance:
        return Variant(
            key,
            name,
            None,
            missing=f"{folder}'s color model uses the same white balance as the"
            f" main one ({main.color.white_balance})",
            how=how,
        )
    return Variant(
        key,
        name,
        replace(main.pipeline(settings), color=other.color),
        color=other.color,
    )


def variants(
    main: Models,
    settings: PipelineSettings,
    baselines: Mapping[WhiteBalance, BaselineClassifier],
    baseline_problem: str | None,
    ablations: Path,
) -> list[Variant]:
    """The main system and every ablation variant."""
    pipeline = main.pipeline(settings)
    wb = main.color.white_balance
    other_wb: WhiteBalance = "gray_world" if wb == "none" else "none"
    out = [
        Variant(MAIN, f"CNN colors, white balance {wb}, E-series prior on", pipeline)
    ]
    classical: tuple[tuple[WhiteBalance, str], ...] = (
        ("none", "classical"),
        ("gray_world", "classical_gray_world"),
    )
    for white_balance, key in classical:
        name = f"classical baseline (k-NN on CIELAB), white balance {white_balance}"
        if white_balance in baselines:
            baseline = baselines[white_balance]
            out.append(
                Variant(key, name, replace(pipeline, color=baseline), color=baseline)
            )
        else:
            out.append(
                Variant(
                    key,
                    name,
                    None,
                    missing=baseline_problem,
                    how="run `make synthetic`, `make band-crops` and"
                    " `make color-crops`",
                )
            )
    out.append(
        ablation_variant(
            ablations / f"color-{other_wb.replace('_', '-')}",
            f"cnn_{other_wb}",
            f"CNN colors trained with white balance {other_wb}",
            main,
            settings,
            replaced="color",
            train=f"train the CNN with `make train-color WB={other_wb}`",
        )
    )
    out.append(
        Variant(
            "no_prior",
            "CNN colors, E-series prior off",
            replace(pipeline, settings=replace(settings, e_series_prior=False)),
        )
    )
    out.append(
        ablation_variant(
            ablations / "detector-synthetic",
            "detector_synthetic",
            "detector trained on real and synthetic images",
            main,
            settings,
            replaced="detector",
            train="set `synthetic: true` in configs/detector.yaml and run"
            " `make train-detector` (set it back afterwards)",
        )
    )
    return out


# --- Latency --------------------------------------------------------------------------


def cpu_name() -> str:
    """The processor's name, as the operating system reports it."""
    name: str | None = None
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0])
        elif sys.platform == "darwin":
            name = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            ).stdout
        else:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("model name"):
                    name = line.split(":", 1)[1]
                    break
    except (OSError, subprocess.SubprocessError):
        name = None
    return (name or "").strip() or platform.processor() or UNKNOWN


def ram_gb() -> float | None:
    """The machine's memory in GB (2^30 bytes), if the system says."""
    total: int | None = None
    try:
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("load", ctypes.c_ulong),
                    ("total", ctypes.c_ulonglong),
                    ("available", ctypes.c_ulonglong),
                    ("total_page", ctypes.c_ulonglong),
                    ("available_page", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("available_virtual", ctypes.c_ulonglong),
                    ("available_extended", ctypes.c_ulonglong),
                ]

            status = Status()
            status.length = ctypes.sizeof(Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                total = int(status.total)
        else:
            total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        total = None
    return None if total is None else round(total / 2**30, 1)


def gpu_name() -> str | None:
    """The first NVIDIA GPU's name, from ``nvidia-smi``; None if there is none."""
    tool = shutil.which("nvidia-smi")
    if tool is None:
        return None
    try:
        output = subprocess.run(
            [tool, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    names = [line.strip() for line in output.splitlines() if line.strip()]
    return names[0] if names else None


def runtime_providers() -> tuple[str | None, list[str]]:
    """ONNX Runtime's version and execution providers, if it is installed."""
    try:
        import onnxruntime
    except ImportError:
        return None, []
    return str(onnxruntime.__version__), list(onnxruntime.get_available_providers())


def machine() -> dict[str, Any]:
    """Describe the machine the latency was measured on."""
    version, providers = runtime_providers()
    return {
        "cpu": cpu_name(),
        "logical_cores": os.cpu_count(),
        "ram_gb": ram_gb(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "onnxruntime": version,
        "onnxruntime_providers": providers,
        "gpu": gpu_name(),
    }


def measure_latency(
    pipeline: OhmSightPipeline,
    photos: Sequence[Photo],
    *,
    warmup: int,
    runs: int,
) -> dict[str, Any]:
    """Time the pipeline: ``warmup`` runs, then ``runs`` timed ones.

    The runs cycle through the first ``LATENCY_PHOTOS`` photos with a
    resistor (test split first), read into memory first, so reading files is
    not timed. Each stage's numbers are over the runs it ran in: a run that
    stops early (no resistor found, too few bands, ...) skips the later
    stages.
    """
    chosen = [photo for photo in photos if photo.has_resistor][:LATENCY_PHOTOS]
    if not chosen:
        return missing("no photo with a resistor to time")
    images = [open_photo(photo.path) for photo in chosen]
    for index in range(warmup):
        pipeline.predict(images[index % len(images)])
    timings = [
        dict(pipeline.predict(images[index % len(images)]).timings)
        for index in range(runs)
    ]
    stats = stage_stats(timings, (*STAGES, "total"))
    return {
        "measured": True,
        "device": "CPU",
        "onnxruntime_threading": asdict(THREADING),
        "photos": len(images),
        "warmup": warmup,
        "runs": runs,
        "stages": {
            stage: {
                "runs": value.runs,
                "median_ms": round(value.median_ms, 2),
                "p95_ms": round(value.p95_ms, 2),
            }
            for stage, value in stats.items()
        },
    }


def gpu_record(gpu: str | None, providers: Sequence[str]) -> dict[str, Any]:
    """Why the GPU latency is not measured."""
    if gpu is None:
        return missing("no NVIDIA GPU found (nvidia-smi)")
    return missing(
        f"{gpu} is present, but the pipeline runs ONNX Runtime on the CPU only"
        " (ohmsight/runtime/onnx_models.py, open_session); the installed"
        f" onnxruntime offers {', '.join(providers) or 'no providers'}"
    )


# --- Failures -------------------------------------------------------------------------


def truth_text(truth: Truth | None) -> str:
    """The accepted readings, as the app writes values."""
    if truth is None:
        return "not labelled"
    return " or ".join(
        f"{format_resistance(ohms)} {format_tolerance(tolerance)}"
        for ohms, tolerance in truth.readings
    )


def stop_reason(read: Read) -> str:
    """Where the pipeline stopped on a photo with a resistor."""
    result = read.result
    if result.box is None:
        return "no resistor found"
    if read.case.on_resistor is False:
        return "box on something else"
    return "value" if result.failure is None else str(result.failure)


FUNNEL: Final = (
    ("resistor found", ("no resistor found", "box on something else")),
    (
        "in color and big enough",
        (str(Failure.NO_COLOR), str(Failure.TOO_SMALL)),
    ),
    ("at least 3 bands", (str(Failure.TOO_FEW_BANDS),)),
    (
        "valid reading",
        (str(Failure.TOO_MANY_BANDS), str(Failure.NO_VALID_READING)),
    ),
    ("confident value", (str(Failure.LOW_CONFIDENCE),)),
)
"""The cascade's steps and the stop reasons that end a photo before each."""


def funnel(reads: Sequence[Read]) -> dict[str, Any]:
    """How many photos with a resistor got past each step of the cascade."""
    with_resistor = [read for read in reads if read.photo.has_resistor]
    reasons = Counter(stop_reason(read) for read in with_resistor)
    left = len(with_resistor)
    steps = [{"step": "photos with a resistor", "photos": left}]
    for step, stops in FUNNEL:
        left -= sum(reasons[stop] for stop in stops)
        steps.append({"step": step, "photos": left})
    return {"steps": steps, "stopped_by": dict(reasons.most_common())}


def _long_side(box: Sequence[float] | None) -> float | None:
    if box is None:
        return None
    return float(max(box[2] - box[0], box[3] - box[1]))


def _median(values: Iterable[float | None]) -> float | None:
    kept = [value for value in values if value is not None]
    return round(float(median(kept)), 1) if kept else None


def evidence(reads: Sequence[Read], main: Models) -> dict[str, Any]:
    """Facts about the failures the diagnosis is written from."""
    with_resistor = [read for read in reads if read.photo.has_resistor]
    by_reason: dict[str, list[Read]] = {}
    for read in with_resistor:
        by_reason.setdefault(stop_reason(read), []).append(read)
    passed_bands = [
        read
        for read in with_resistor
        if stop_reason(read) not in ("no resistor found", "box on something else")
        and _band_stage_ran(read)
        and len(read.result.bands) >= 3
    ]
    few = by_reason.get(str(Failure.TOO_FEW_BANDS), [])
    missed = by_reason.get("no resistor found", [])
    labelled_sides = [
        float(max(b[2] - b[0], b[3] - b[1]))
        for read in missed
        if read.photo.boxes is not None
        for b in read.photo.boxes
    ]
    found_sides = [_long_side(read.result.box) for read in with_resistor]
    false_alarms = [
        read for read in reads if read.case.found and not read.photo.has_resistor
    ]
    unsure = by_reason.get(str(Failure.LOW_CONFIDENCE), [])
    wrong = [
        read
        for read in reads
        if outcome(read.case) in (Outcome.WRONG, Outcome.WRONG_UNSURE)
    ]
    confusions = Counter(
        f"{true} -> {found}" for true, found in color_pairs(wrong) if true != found
    )
    color = main.info.get("color")
    temperature = color.temperature if color is not None else None
    return {
        "too_few_bands": {
            "photos": len(few),
            "bands_found": {
                str(k): v
                for k, v in sorted(Counter(len(r.result.bands) for r in few).items())
            },
            "median_box_long_side_px": _median(_long_side(r.result.box) for r in few),
            "median_box_long_side_px_of_photos_with_3_bands_or_more": _median(
                _long_side(r.result.box) for r in passed_bands
            ),
            "median_band_score": _median(
                band.score for r in few for band in r.result.bands
            ),
        },
        "missed": {
            "photos": len(missed),
            "median_labelled_long_side_px": _median(labelled_sides),
            "median_found_long_side_px": _median(found_sides),
        },
        "false_alarms": {
            "photos": len(false_alarms),
            "median_score": _median(
                r.result.detection_confidence for r in false_alarms
            ),
            "with_a_value": sum(r.result.decoded is not None for r in false_alarms),
        },
        "low_confidence": {
            "photos": len(unsure),
            "decoder_unsure": sum(
                r.result.decoded is not None and r.result.decoded.unsure for r in unsure
            ),
            "median_overall_confidence": _median(r.case.confidence for r in unsure),
        },
        "wrong_values": {
            "photos": len(wrong),
            "band_count_off": sum(
                r.case.truth is not None
                and r.result.decoded is not None
                and r.result.decoded.band_count != r.case.truth.band_count
                for r in wrong
            ),
            "color_confusions": dict(confusions.most_common(5)),
        },
        "color_temperature": _r(temperature),
        "color_temperature_at_lower_bound": temperature is not None
        and temperature <= TEMPERATURE_RANGE[0] * 1.01,
    }


def failure_items(reads: Sequence[Read]) -> list[tuple[int, Read]]:
    """The failures, worst first (``ohmsight.eval.endtoend.failure_rank``)."""
    ranked = sorted(
        (rank, index)
        for index, read in enumerate(reads)
        if (rank := failure_rank(read.case)) is not None
    )
    return [(position + 1, reads[index]) for position, (_, index) in enumerate(ranked)]


def failure_record(rank: int, read: Read) -> dict[str, Any]:
    """One failure, for failures.md and metrics.json."""
    result, case = read.result, read.case
    if not read.photo.has_resistor:
        true = NO_RESISTOR
    elif case.truth is None and read.photo.labelled:
        true = " / ".join(truth_text(t) for t in read.photo.truths)
    else:
        true = truth_text(case.truth)
    return {
        "rank": rank,
        "set": read.photo.set,
        "photo": read.photo.name,
        "path": display_path(read.photo.path),
        "outcome": str(outcome(case)),
        "stopped_at": stop_reason(read)
        if read.photo.has_resistor
        else str(result.failure or "value"),
        "message": result.message,
        "predicted": None if result.decoded is None else result.decoded.text,
        "true": true,
        "confidence": _r(case.confidence, 3),
        "detector_score": _r(result.detection_confidence, 3),
        "box": None if result.box is None else [round(v, 1) for v in result.box],
        "labelled_boxes": None
        if read.photo.boxes is None
        else [[round(float(v), 1) for v in box] for box in read.photo.boxes],
        "bands": [
            {
                "color": None if band.color is None else str(band.color),
                "score": round(band.score, 3),
                "top": [
                    [str(color), round(p, 3)]
                    for color, p in sorted(
                        band.probabilities.items(), key=lambda item: -item[1]
                    )[:3]
                ],
            }
            for band in result.bands
        ],
    }


# --- Training data facts, for the model card ------------------------------------------


def synthetic_band_counts(colors_dir: Path) -> dict[str, int]:
    """Synthetic train resistors per band count, from the color crops' manifest."""
    manifest = colors_dir / "manifest.csv"
    if not manifest.is_file():
        return {}
    with manifest.open(encoding="utf-8", newline="") as file:
        bands = {
            row["crop_id"]: row["bands"]
            for row in csv.DictReader(file)
            if row["source"] == "synthetic" and row["split"] == "train"
        }
    return dict(sorted(Counter(bands.values()).items()))


def training_data(
    splits: Path, records: Sequence[BandRecord], band_labels: Path, colors_dir: Path
) -> dict[str, Any]:
    """Counts of what the models were trained and validated on."""
    sizes: dict[str, int | None] = {}
    for name in ("train", "val", "test"):
        try:
            sizes[name] = len(read_split(splits, name))
        except (FrozenSplitError, FileNotFoundError):
            sizes[name] = None
    crops = Counter(f"{r.source} {r.split}" for r in records)
    try:
        labelled = {
            split: len(paths)
            for split, paths in labelled_crops(band_labels, splits).by_split.items()
        }
    except BandsError:
        labelled = {}
    return {
        "detection_photos": sizes,
        "band_color_crops": dict(sorted(crops.items())),
        "synthetic_resistors_by_band_count": synthetic_band_counts(colors_dir),
        "labelled_real_band_crops": labelled,
    }


# --- The whole evaluation -------------------------------------------------------------


@dataclass(frozen=True)
class Paths:
    """Where the inputs are and the outputs go."""

    models: Path
    ablations: Path
    canonical: Path
    splits: Path
    manifest: Path
    real_world: Path
    band_labels: Path
    colors: Path
    reports: Path
    card: Path


def variant_record(
    variant: Variant,
    reads: Sequence[Read] | None,
    detection: dict[str, Any] | None,
) -> dict[str, Any]:
    """What metrics.json holds for one variant."""
    base: dict[str, Any] = {"name": variant.name}
    if reads is None:
        return {**base, **missing(variant.missing or "not run"), "how": variant.how}
    cases = [read.case for read in reads]
    by_set = {name: [read.case for read in group] for name, group in _by_set(reads)}
    return {
        **base,
        "measured": True,
        "end_to_end": summary_record(summarize(cases)),
        "by_set": {
            name: summary_record(summarize(group)) for name, group in by_set.items()
        },
        "by_band_count": {
            name: summary_record(summarize(group))
            for name, group in group_by(cases, "band_count").items()
        },
        **({"detection": detection} if detection is not None else {}),
    }


def _by_set(reads: Sequence[Read]) -> list[tuple[str, list[Read]]]:
    groups: dict[str, list[Read]] = {TEST: [], REAL_WORLD: []}
    for read in reads:
        groups[read.photo.set].append(read)
    return list(groups.items())


def run(
    paths: Paths,
    settings: PipelineSettings,
    *,
    warmup: int = WARMUP,
    runs: int = RUNS,
) -> tuple[dict[str, Any], list[Read]]:
    """Run the whole evaluation.

    Returns:
        The metrics record, and the main variant's reads (for the figures).

    Raises:
        EvalError, FrozenSplitError, ModelError: If it cannot run.
    """
    test = read_test_set(
        paths.canonical, paths.splits, paths.manifest, paths.band_labels
    )
    real = read_real_world(paths.real_world, paths.manifest, paths.splits)
    photos = test.photos + real.photos
    print(
        f"Photos: {len(test.photos)} in the test split, {len(real.photos)} usable"
        f" real-world photos of {real.files}."
    )
    main = load_models(paths.models, settings)
    records = read_band_records(paths.colors)
    try:
        baselines, baseline_val = fit_baselines(records)
        baseline_problem = None
    except EvalError as error:
        baselines, baseline_val, baseline_problem = {}, "", str(error)
    all_variants = variants(
        main, settings, baselines, baseline_problem, paths.ablations
    )

    reads_by_variant: dict[str, list[Read]] = {}
    variant_records = {}
    for variant in all_variants:
        if variant.pipeline is None:
            print(f"Variant {variant.key}: not run ({variant.missing}).")
            variant_records[variant.key] = variant_record(variant, None, None)
            continue
        print(f"Variant {variant.key}: reading {len(photos)} photos ...")
        reads = read_photos(variant.pipeline, photos)
        reads_by_variant[variant.key] = reads
        detection = None
        if variant.detector_all is not None:
            detection = detection_metrics(variant.detector_all, test.photos, settings)
        variant_records[variant.key] = variant_record(variant, reads, detection)

    reads = reads_by_variant[MAIN]
    cases = [read.case for read in reads]
    classifiers: dict[str, ScoredColor] = {MAIN: main.color}
    for variant in all_variants:
        if variant.color is not None and variant.pipeline is not None:
            classifiers[variant.key] = variant.color

    print("Detection, bands and colors ...")
    detection = detection_metrics(main.detector_all, test.photos, settings)
    real_cases = [case for case in cases if case.attributes["set"] == REAL_WORLD]
    print(f"Latency: {warmup} warm-up runs, then {runs} timed runs ...")
    latency = measure_latency(main.pipeline(settings), photos, warmup=warmup, runs=runs)
    description = machine()
    ranked = failure_items(reads)
    git = git_state()
    record: dict[str, Any] = {
        "format": FORMAT,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "command": "make eval",
        "models": model_record(main.info),
        "settings": asdict(settings),
        "data": {
            "test": {
                "photos": len(test.photos),
                "with_resistor": sum(p.has_resistor for p in test.photos),
                "without_resistor": sum(not p.has_resistor for p in test.photos),
                "resistor_boxes": sum(
                    len(p.boxes) for p in test.photos if p.boxes is not None
                ),
                "resistors_with_colors": sum(
                    t is not None for p in test.photos for t in p.truths
                ),
                "photos_with_values": sum(p.labelled for p in test.photos),
                "frozen": True,
                "label_problems": test.problems,
            },
            "real_world": {
                "files": real.files,
                "photos": len(real.photos),
                "problems": real.problems,
                "warnings": real.warnings,
            },
            "training": training_data(
                paths.splits, records, paths.band_labels, paths.colors
            ),
            "baseline_temperature_fitted_on": baseline_val or None,
        },
        "detection": {
            "test": detection,
            "real_world": found_record(real_cases)
            if real_cases
            else missing("no real-world photos yet (docs/capture_guide.md)"),
        },
        "bands": {
            "labelled_test_crops": labelled_band_metrics(
                main.bands_all,
                paths.band_labels,
                paths.splits,
                settings.band_confidence,
            ),
            "pipeline": band_count_record(reads),
            "by": breakdowns(reads, band_count_record),
        },
        "colors": {
            "labelled_test_crops": labelled_color_metrics(classifiers, records),
            "pipeline": pairs_record(color_pairs(reads)),
            "by": breakdowns(
                reads, lambda group: _accuracy_only(pairs_record(color_pairs(group)))
            ),
        },
        "end_to_end": {
            "all": summary_record(summarize(cases)),
            "by": breakdowns(
                reads,
                lambda group: summary_record(summarize(read.case for read in group)),
            ),
        },
        "variants": variant_records,
        "ablations": [
            {"key": key, "question": question, "variants": list(compared)}
            for key, question, compared in ABLATIONS
        ]
        + [
            {
                "key": "band_count",
                "question": "4-band or 5-band resistors?",
                "variants": [MAIN],
                "groups": ["4", "5"],
            }
        ],
        "latency": {
            "machine": description,
            "cpu": latency,
            "gpu": gpu_record(description["gpu"], description["onnxruntime_providers"]),
        },
        "failures": {
            "total": len(ranked),
            "shown": min(FAILURES_SHOWN, len(ranked)),
            "by_outcome": dict(
                Counter(str(outcome(read.case)) for _, read in ranked).most_common()
            ),
            "funnel": {name: funnel(group) for name, group in _by_set(reads) if group},
            "evidence": evidence(reads, main),
            "items": [
                failure_record(rank, read) for rank, read in ranked[:FAILURES_SHOWN]
            ],
        },
    }
    return record, reads


def _accuracy_only(record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: record[key]
        for key in ("measured", "missing", "bands", "accuracy")
        if key in record
    }


def write_outputs(
    record: Mapping[str, Any], reads: Sequence[Read], paths: Paths
) -> list[Path]:
    """Write every generated file; return their paths."""
    reports = paths.reports
    written = {
        reports / "metrics.json": (json.dumps(record, indent=2) + "\n").encode(),
        reports / "evaluation.md": evaluation_report.evaluation_markdown(
            record
        ).encode(),
        reports / "failures.md": evaluation_report.failures_markdown(record).encode(),
        reports / "failures.png": evaluation_report.failures_png(
            record, {read.photo.name: read.photo.path for read in reads}
        ),
        reports / "model_metrics_for_web.json": (
            json.dumps(evaluation_report.web_metrics(record), indent=2) + "\n"
        ).encode(),
    }
    card = evaluation_report.model_card(paths.card.read_text(encoding="utf-8"), record)
    for path, data in written.items():
        _write(path, data)
    _write(paths.card, card.encode("utf-8"))
    return [*written, paths.card]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the evaluation from the command line.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 on success; 1 if the models, the data or the splits are not ready.
        Usage errors exit with 2.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate OhmSight on the frozen test split and the"
        " real-world set; write the reports."
    )
    parser.add_argument("--models", type=Path, default=MODELS_DIR)
    parser.add_argument("--ablations", type=Path, default=None)
    parser.add_argument("--canonical", type=Path, default=DEFAULT_CANONICAL)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--real-world", type=Path, default=REAL_WORLD_DIR)
    parser.add_argument("--band-labels", type=Path, default=LABELLED_DIR)
    parser.add_argument("--colors", type=Path, default=DERIVED_DIR)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--model-card", type=Path, default=DEFAULT_CARD)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--runs", type=int, default=RUNS)
    args = parser.parse_args(argv)
    if args.runs < 1 or args.warmup < 0:
        parser.error("--runs must be at least 1 and --warmup at least 0")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    paths = Paths(
        models=args.models,
        ablations=args.ablations or args.models / ABLATIONS_FOLDER,
        canonical=args.canonical,
        splits=args.splits,
        manifest=args.manifest,
        real_world=args.real_world,
        band_labels=args.band_labels,
        colors=args.colors,
        reports=args.reports,
        card=args.model_card,
    )
    print(
        "Evaluating on the FROZEN TEST split and the real-world set. Nothing is"
        " tuned on them: any change the results suggest is a next experiment,"
        " decided on val."
    )
    try:
        if not paths.card.is_file():
            raise EvalError(f"{paths.card} not found: it holds the model card's text")
        evaluation_report.check_card(paths.card.read_text(encoding="utf-8"))
        record, reads = run(
            paths, PipelineSettings(), warmup=args.warmup, runs=args.runs
        )
        written = write_outputs(record, reads, paths)
    except (EvalError, FrozenSplitError, ModelError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    end = record["end_to_end"]["all"]
    detection = record["detection"]["test"]
    if detection.get("measured"):
        print(
            f"Detection on test: mAP@50 {detection['map50']:.3f}, mAP@50-95"
            f" {detection['map50_95']:.3f}; at score >= {detection['score_threshold']}:"
            f" precision {detection['precision']}, recall {detection['recall']}."
        )
    print(
        f"End to end: {end['verifiable']} photos with a labelled value;"
        f" exact match {end['exact_rate']}; answered {end['answered']} of"
        f" {end['with_resistor']} photos with a resistor."
    )
    for path in written:
        print(f"Wrote {display_path(path)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
