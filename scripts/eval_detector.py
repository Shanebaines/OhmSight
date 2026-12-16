"""Evaluate the resistor detector on the val split, or on test when asked.

Runs the detector on every image of the split, compares its boxes with the
labels and writes:

- ``reports/detector_metrics.json``: precision, recall, mAP@50 and
  mAP@50-95, with the split, the weights' checksum and how it was measured;
- ``reports/detector_pr_curve.png``: precision against recall at IoU 0.5;
- ``reports/detector_samples.png``: predictions on 8 images of the split.

The metrics come from ``ohmsight.eval.detection`` (COCO-style matching and
101-point AP), not from Ultralytics' validator, so this script is tested with
a stub model. The test split is used only with ``--split test``: once, for
the final model, never to tune. Why: docs/decisions/0015-resistor-detector.md.

Usage (WEIGHTS is runs/detector/<time>/weights/best.pt):
    uv run python scripts/eval_detector.py --weights WEIGHTS [--split test]
    make eval-detector WEIGHTS=WEIGHTS [SPLIT=test]
"""

import argparse
import hashlib
import io
import json
import math
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from convert_data import REPO_ROOT, Box
from crop_samples import COPPER, CORNER, GROUND, INK, NAVY, TILE_FILL
from ohmsight.eval.detection import (
    IOU_THRESHOLDS,
    DetectionMetrics,
    FloatArray,
    ImageBoxes,
    evaluate,
    match,
)
from ohmsight.paths import DATA_DIR
from ohmsight.splits import FrozenSplitError, SyntheticSplitError, read_split
from ohmsight.train.common import INSTALL_HINT, git_state, select_device
from ohmsight.train.detector import DetectorError, split_images
from ohmsight.train.yolo import (
    disable_analytics,
    image_index,
    label_path,
    ultralytics_device,
)

DEFAULT_CANONICAL = DATA_DIR / "canonical"
DEFAULT_SPLITS = REPO_ROOT / "data" / "splits"
DEFAULT_METRICS = REPO_ROOT / "reports" / "detector_metrics.json"
DEFAULT_CURVE = REPO_ROOT / "reports" / "detector_pr_curve.png"
DEFAULT_SAMPLES = REPO_ROOT / "reports" / "detector_samples.png"

CONFIDENCE_FLOOR: Final = 0.001
"""Lowest score kept, so the curve reaches as far as the detector can."""
NMS_IOU: Final = 0.7  # Ultralytics' validation default
MAX_DETECTIONS: Final = 100  # per image, as in COCO

GRID = "#D3DAE1"  # one step off the ground: hairline grid and axes
SAMPLE_COUNT = 8
COLUMNS = 4
TILE = (300, 225)  # px, the box each sample image is fitted into
CAPTION = 44  # px for two lines of text under each tile
GAP = 16  # px between tiles
HEADER = 80  # px for the title and the key
MAX_DRAWN = 10  # predictions drawn per image, highest scores first


class EvalError(RuntimeError):
    """The evaluation cannot run; the message says why."""


class Detector(Protocol):
    """Anything that finds resistors in an image file."""

    def predict(self, image: Path) -> tuple[FloatArray, FloatArray]:
        """Find resistors in one image file.

        Returns:
            The boxes, shape (n, 4) as left, top, right, bottom in pixels,
            and their scores, shape (n,).
        """
        ...  # pragma: no cover


class UltralyticsDetector:
    """A trained YOLO model, as a ``Detector``."""

    def __init__(self, weights: Path, device: str, imgsz: int) -> None:
        """Load the weights.

        Raises:
            EvalError: If Ultralytics is not installed.
        """
        try:
            from ultralytics.models import YOLO
        except ImportError as error:
            raise EvalError(f"Ultralytics is not installed; {INSTALL_HINT}") from error
        disable_analytics()
        self.model = YOLO(str(weights))
        self.device = device
        self.imgsz = imgsz

    def predict(self, image: Path) -> tuple[FloatArray, FloatArray]:
        """Find resistors in one image file."""
        results: Any = self.model.predict(
            str(image),
            conf=CONFIDENCE_FLOOR,
            iou=NMS_IOU,
            imgsz=self.imgsz,
            max_det=MAX_DETECTIONS,
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        return (
            np.asarray(boxes.xyxy.cpu().numpy(), dtype=np.float64).reshape(-1, 4),
            np.asarray(boxes.conf.cpu().numpy(), dtype=np.float64).reshape(-1),
        )


def load_detector(weights: Path, device: str, imgsz: int) -> Detector:
    """Load the detector to evaluate (the tests put a stub in its place)."""
    return UltralyticsDetector(weights, device, imgsz)


# --- Ground truth and metrics ---------------------------------------------------------


def read_truth(image: Path) -> FloatArray:
    """Return the labelled resistor boxes of an image, in pixels, shape (n, 4)."""
    with Image.open(image) as opened:
        width, height = ImageOps.exif_transpose(opened).size
    path = label_path(image)
    lines = path.read_text(encoding="utf-8").split("\n") if path.is_file() else []
    boxes = []
    for line in lines:
        parts = line.split()
        if parts:
            x, y, w, h = (float(value) for value in parts[1:5])
            box = Box.from_yolo(x, y, w, h, width, height)
            boxes.append((box.left, box.top, box.right, box.bottom))
    return np.array(boxes, dtype=np.float64).reshape(-1, 4)


def sha256(path: Path) -> str:
    """Return the sha256 of a file, as hex."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display(path: Path) -> str:
    """Return ``path`` relative to the repository if it is inside it."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def metrics_record(
    metrics: DetectionMetrics, split: str, weights: Path, imgsz: int
) -> dict[str, Any]:
    """Return what ``detector_metrics.json`` holds."""
    git = git_state()

    def rounded(value: float) -> float:
        return round(value, 4)

    return {
        "split": split,
        "weights": _display(weights),
        "weights_sha256": sha256(weights),
        "images": metrics.images,
        "images_without_resistor": metrics.images_without_truth,
        "labelled_boxes": metrics.truth_boxes,
        "predictions": metrics.predictions,
        "precision": rounded(metrics.precision),
        "recall": rounded(metrics.recall),
        "f1": rounded(metrics.f1),
        "score_threshold": None
        if metrics.threshold is None
        else rounded(metrics.threshold),
        "map50": rounded(metrics.map50),
        "map50_95": rounded(metrics.map50_95),
        "ap_by_iou": {
            f"{threshold:.2f}": rounded(ap)
            for threshold, ap in zip(IOU_THRESHOLDS, metrics.ap_by_iou, strict=True)
        },
        "method": {
            "metrics": "ohmsight.eval.detection: COCO-style matching, 101-point AP",
            "precision_recall": "at the score threshold with the best F1, IoU 0.5",
            "confidence_floor": CONFIDENCE_FLOOR,
            "nms_iou": NMS_IOU,
            "max_detections": MAX_DETECTIONS,
            "imgsz": imgsz,
        },
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }


# --- Figures --------------------------------------------------------------------------


def draw_pr_curve(metrics: DetectionMetrics, title: str) -> Image.Image:
    """Draw precision against recall at IoU 0.5, with the operating point.

    The line is the interpolated precision AP is computed from: the best
    precision at each recall or beyond. The shaded area under it is AP@50.
    """
    width, height = 760, 600
    left, top, right, bottom = 84, 96, width - 40, height - 72
    sheet = Image.new("RGB", (width, height), GROUND)
    draw = ImageDraw.Draw(sheet)
    title_font = ImageFont.load_default(size=19)
    font = ImageFont.load_default(size=14)
    small = ImageFont.load_default(size=13)
    draw.text((24, 18), title, fill=INK, font=title_font)
    draw.text(
        (24, 46),
        f"mAP@50 {metrics.map50:.3f}   mAP@50-95 {metrics.map50_95:.3f}   "
        f"{metrics.images} images, {metrics.truth_boxes} labelled resistors",
        fill=INK,
        font=font,
    )

    def x_of(recall: float) -> float:
        return left + recall * (right - left)

    def y_of(precision: float) -> float:
        return bottom - precision * (bottom - top)

    for tick in np.linspace(0, 1, 6):
        draw.line([(x_of(tick), top), (x_of(tick), bottom)], fill=GRID, width=1)
        draw.line([(left, y_of(tick)), (right, y_of(tick))], fill=GRID, width=1)
        draw.text(
            (x_of(tick), bottom + 8), f"{tick:.1f}", fill=INK, font=small, anchor="mt"
        )
        draw.text(
            (left - 10, y_of(tick)), f"{tick:.1f}", fill=INK, font=small, anchor="rm"
        )
    draw.text(
        ((left + right) / 2, bottom + 34), "Recall", fill=INK, font=font, anchor="mt"
    )
    draw.text((24, (top + bottom) / 2), "Precision", fill=INK, font=font, anchor="lm")

    recall, precision = metrics.curve_recall, metrics.curve_precision
    if len(recall):
        best_after = np.maximum.accumulate(precision[::-1])[::-1]
        points = [(x_of(0.0), y_of(float(best_after[0])))]
        for r, p in zip(recall, best_after, strict=True):
            points += [
                (x_of(float(r)), points[-1][1]),
                (x_of(float(r)), y_of(float(p))),
            ]
        wash = Image.new("RGBA", sheet.size, (0, 0, 0, 0))
        area = [*points, (points[-1][0], y_of(0.0)), (x_of(0.0), y_of(0.0))]
        navy = tuple(int(NAVY[i : i + 2], 16) for i in (1, 3, 5))
        ImageDraw.Draw(wash).polygon(area, fill=(*navy, 26))  # about 10%
        sheet.paste(wash, (0, 0), wash)
        draw = ImageDraw.Draw(sheet)
        draw.line(points, fill=NAVY, width=2, joint="curve")
    if metrics.threshold is not None:
        x, y = x_of(metrics.recall), y_of(metrics.precision)
        draw.ellipse([x - 7, y - 7, x + 7, y + 7], fill=GROUND)  # surface ring
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=COPPER)
        label = (
            f"best F1 {metrics.f1:.3f} at score >= {metrics.threshold:.3f}:"
            f" precision {metrics.precision:.3f}, recall {metrics.recall:.3f}"
        )
        anchor = "rb" if x > (left + right) / 2 else "lb"
        draw.text(
            (x + (-10 if anchor == "rb" else 10), y - 10),
            label,
            fill=INK,
            font=small,
            anchor=anchor,
        )
    return sheet


def draw_samples(
    images: Sequence[Path],
    records: Sequence[ImageBoxes],
    threshold: float | None,
    title: str,
) -> Image.Image:
    """Draw labelled and predicted boxes on sample images.

    Predictions are taken at the operating point (scores at or above
    ``threshold``) and at most ``MAX_DRAWN`` are drawn per image, highest
    first. Each tile's caption counts them all, so nothing relies on color
    alone.
    """
    rows = max(1, math.ceil(len(images) / COLUMNS))
    width = GAP + COLUMNS * (TILE[0] + GAP)
    height = HEADER + rows * (TILE[1] + CAPTION + GAP)
    sheet = Image.new("RGB", (width, height), GROUND)
    draw = ImageDraw.Draw(sheet)
    title_font = ImageFont.load_default(size=18)
    font = ImageFont.load_default(size=13)
    draw.text((GAP, 14), title, fill=INK, font=title_font)
    key = (
        "Navy box: labelled resistor. Copper box with score: prediction"
        + (
            ""
            if threshold is None
            else f" (score >= {threshold:.3f}, the best-F1 point; at most"
            f" {MAX_DRAWN} per image, highest first)"
        )
        + ". Counts below each image."
    )
    draw.text((GAP, 44), key, fill=INK, font=font)
    for index, (path, record) in enumerate(zip(images, records, strict=True)):
        left = GAP + (index % COLUMNS) * (TILE[0] + GAP)
        top = HEADER + (index // COLUMNS) * (TILE[1] + CAPTION + GAP)
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        scale = min(TILE[0] / image.width, TILE[1] / image.height)
        shown = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
        x0 = left + (TILE[0] - shown.width) // 2
        y0 = top + (TILE[1] - shown.height) // 2
        draw.rectangle(
            [left, top, left + TILE[0] - 1, top + TILE[1] - 1], fill=TILE_FILL
        )
        sheet.paste(shown, (x0, y0))
        keep = (
            np.zeros(len(record.scores), dtype=bool)
            if threshold is None
            else record.scores >= threshold
        )
        kept = ImageBoxes.of(record.truth, record.predicted[keep], record.scores[keep])
        correct = int(match(kept, IOU_THRESHOLDS[0]).sum())
        drawn = np.argsort(-kept.scores, kind="stable")[:MAX_DRAWN]
        for box, score in zip(kept.predicted[drawn], kept.scores[drawn], strict=True):
            x1, y1, x2, y2 = (float(v) * scale for v in box)
            draw.rectangle(
                [x0 + x1, y0 + y1, x0 + x2, y0 + y2], outline=COPPER, width=2
            )
            tag = f"{score:.2f}"
            corner = (x0 + x1, y0 + y1)
            draw.rectangle(
                draw.textbbox(corner, tag, font=font, anchor="lb"), fill=COPPER
            )
            draw.text(corner, tag, fill=INK, font=font, anchor="lb")
        for box in record.truth:  # on top, so predictions never hide a label
            x1, y1, x2, y2 = (float(v) * scale for v in box)
            draw.rectangle([x0 + x1, y0 + y1, x0 + x2, y0 + y2], outline=NAVY, width=3)
        _frame(draw, left, top)
        name = path.stem
        if len(kept.scores) > MAX_DRAWN:
            name += f" ({MAX_DRAWN} highest drawn)"
        counts = (
            f"{len(record.truth)} labelled, {len(kept.scores)} predicted,"
            f" {correct} correct"
        )
        draw.text((left, top + TILE[1] + 6), name, fill=INK, font=font)
        draw.text((left, top + TILE[1] + 24), counts, fill=INK, font=font)
    return sheet


def _frame(draw: ImageDraw.ImageDraw, left: int, top: int) -> None:
    """Draw copper viewfinder corners around a sample tile."""
    right, bottom = left + TILE[0] - 1, top + TILE[1] - 1
    for x, y, dx, dy in (
        (left, top, 1, 1),
        (right, top, -1, 1),
        (left, bottom, 1, -1),
        (right, bottom, -1, -1),
    ):
        draw.line([(x, y), (x + dx * CORNER, y)], fill=COPPER, width=3)
        draw.line([(x, y), (x, y + dy * CORNER)], fill=COPPER, width=3)


def sample_indexes(count: int, wanted: int = SAMPLE_COUNT) -> list[int]:
    """Return up to ``wanted`` indexes spread evenly over ``count`` items."""
    if count <= wanted:
        return list(range(count))
    return sorted({round(i) for i in np.linspace(0, count - 1, wanted)})


def _write(path: Path, data: bytes) -> None:
    """Write a file through a temporary file, so it is never half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main(argv: Sequence[str] | None = None) -> int:
    """Evaluate the detector from the command line.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 on success; 1 if the weights, the data or the splits are not
        ready. Usage errors exit with 2.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate the resistor detector on the val (or test) split."
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="test only for the final model, once (default: val)",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument("--canonical", type=Path, default=DEFAULT_CANONICAL)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--out", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--pr-curve", type=Path, default=DEFAULT_CURVE)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    args = parser.parse_args(argv)
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error("--imgsz must be a multiple of 32")
    if args.split == "test":
        print(
            "Evaluating on the FROZEN TEST split. Do this once, for the final"
            " model, and never tune anything on the result."
        )
    try:
        if not args.weights.is_file():
            raise EvalError(f"weights not found: {args.weights}")
        ids = read_split(args.splits, args.split)
        index = image_index(args.canonical / "detection" / "images")
        images = split_images(ids, index, args.split)
        device = select_device(args.device)
        print(device.summary())
        detector = load_detector(args.weights, ultralytics_device(device), args.imgsz)
        records = [
            ImageBoxes.of(read_truth(path), *detector.predict(path)) for path in images
        ]
        metrics = evaluate(records)
    except (
        EvalError,
        DetectorError,
        FrozenSplitError,
        SyntheticSplitError,
        FileNotFoundError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    record = metrics_record(metrics, args.split, args.weights, args.imgsz)
    _write(args.out, (json.dumps(record, indent=2) + "\n").encode("utf-8"))
    curve_title = f"Resistor detector: precision and recall on {args.split} (IoU 0.5)"
    _write(args.pr_curve, _png(draw_pr_curve(metrics, curve_title)))
    chosen = sample_indexes(len(images))
    samples_title = (
        f"Resistor detector on {args.split}: {len(chosen)} of {len(images)} images"
    )
    _write(
        args.samples,
        _png(
            draw_samples(
                [images[i] for i in chosen],
                [records[i] for i in chosen],
                metrics.threshold,
                samples_title,
            )
        ),
    )

    threshold = "-" if metrics.threshold is None else f"{metrics.threshold:.3f}"
    print(
        f"Detector on {args.split}: {metrics.images} images"
        f" ({metrics.images_without_truth} without a resistor),"
        f" {metrics.truth_boxes} labelled resistors, {metrics.predictions} predictions."
    )
    print(
        f"Precision {metrics.precision:.3f}, recall {metrics.recall:.3f}"
        f" (F1 {metrics.f1:.3f} at score >= {threshold});"
        f" mAP@50 {metrics.map50:.3f}, mAP@50-95 {metrics.map50_95:.3f}."
    )
    print(f"Metrics: {args.out}")
    print(f"PR curve: {args.pr_curve}")
    print(f"Samples: {args.samples}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
