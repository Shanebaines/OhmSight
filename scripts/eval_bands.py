"""Evaluate the band localizer: band count, localization and band order.

Runs the localizer on labelled level crops and writes the metrics of
``ohmsight.eval.bands`` (count accuracy, mAP@50, mAP@50-95, mean IoU, order
accuracy) to a JSON file. The crops:

- ``--data real`` (the default): your labelled real crops in
  ``data/band_labels/`` (docs/band_labels.md) whose photo is in the val
  split, or the test split only with ``--split test``. Writes
  ``reports/bands_metrics.json``.
- ``--data synthetic``: the synthetic holdout of ``make band-crops``. These
  numbers measure the renderer, not real photos, so by default they go into
  the run folder (``runs/bands/<time>/eval/``), never into ``reports/``.

Count, IoU and order are measured at one score threshold: the best-F1
threshold on val, or ``--score-threshold``. On test the threshold must come
from val (``score_threshold`` in the val metrics), never from test itself.
Why: docs/decisions/0016-band-localizer.md.

Usage (WEIGHTS is runs/bands/<time>/weights/best.pt):
    uv run python scripts/eval_bands.py --weights WEIGHTS [--data synthetic]
    make eval-bands WEIGHTS=WEIGHTS [SPLIT=test] [DATA=synthetic]
"""

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np

from convert_data import REPO_ROOT
from eval_detector import _write, read_truth, sha256
from ohmsight.eval.bands import ORDER_IOU, BandMetrics, evaluate_bands
from ohmsight.eval.detection import IOU_THRESHOLDS, FloatArray, ImageBoxes
from ohmsight.splits import FrozenSplitError, SyntheticSplitError
from ohmsight.train.bands import (
    DERIVED_DIR,
    LABELLED_DIR,
    SPLITS_DIR,
    BandsError,
    labelled_crops,
)
from ohmsight.train.common import INSTALL_HINT, git_state, select_device
from ohmsight.train.yolo import (
    disable_analytics,
    display_path,
    image_index,
    ultralytics_device,
)

DEFAULT_METRICS = REPO_ROOT / "reports" / "bands_metrics.json"
CONFIDENCE_FLOOR: Final = 0.001
"""Lowest score kept, so AP sees every band the localizer can find."""
NMS_IOU: Final = 0.7  # Ultralytics' validation default
MAX_DETECTIONS: Final = 30  # a resistor has at most 6 bands


class EvalError(RuntimeError):
    """The evaluation cannot run; the message says why."""


class BandFinder(Protocol):
    """Anything that finds bands in a level crop file."""

    def predict(self, image: Path) -> tuple[FloatArray, FloatArray]:
        """Find bands in one crop file.

        Returns:
            The boxes, shape (n, 4) as left, top, right, bottom in pixels,
            and their scores, shape (n,).
        """
        ...  # pragma: no cover


class UltralyticsBands:
    """A trained YOLO band localizer, as a ``BandFinder``."""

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
        """Find bands in one crop file."""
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


def load_finder(weights: Path, device: str, imgsz: int) -> BandFinder:
    """Load the localizer to evaluate (the tests put a stub in its place)."""
    return UltralyticsBands(weights, device, imgsz)


def crops_to_evaluate(
    data: str, split: str, *, labelled: Path, derived: Path, splits: Path
) -> list[Path]:
    """Return the labelled crop images to evaluate on.

    Raises:
        EvalError: If there are none.
    """
    if data == "synthetic":
        folder = derived / "synthetic" / "holdout" / "images"
        crops = list(image_index(folder).values()) if folder.is_dir() else []
        if not crops:
            raise EvalError(
                f"{folder} has no crops: run `make synthetic` and `make band-crops`"
            )
        return crops
    crops = labelled_crops(labelled, splits).by_split[split]
    if not crops:
        raise EvalError(
            f"{labelled} has no labelled {split} crops yet: label some first"
            " (docs/band_labels.md), or try --data synthetic"
        )
    return crops


def metrics_record(
    metrics: BandMetrics,
    *,
    data: str,
    split: str,
    weights: Path,
    imgsz: int,
    threshold_from: str,
) -> dict[str, Any]:
    """Return what ``bands_metrics.json`` holds."""
    git = git_state()

    def rounded(value: float) -> float:
        return round(value, 4)

    detection = metrics.detection
    return {
        "data": "real" if data == "real" else "synthetic (the renderer, not photos)",
        "split": split if data == "real" else "synthetic holdout",
        "weights": display_path(weights),
        "weights_sha256": sha256(weights),
        "crops": metrics.crops,
        "labelled_bands": metrics.labelled_bands,
        "predictions": detection.predictions,
        "score_threshold": None
        if metrics.threshold is None
        else rounded(metrics.threshold),
        "score_threshold_from": threshold_from,
        "count_accuracy": rounded(metrics.count_accuracy),
        "count_errors": {
            f"{difference:+d}": count
            for difference, count in metrics.count_errors.items()
        },
        "order_accuracy": rounded(metrics.order_accuracy),
        "mean_iou": rounded(metrics.mean_iou),
        "map50": rounded(detection.map50),
        "map50_95": rounded(detection.map50_95),
        "ap_by_iou": {
            f"{iou:.2f}": rounded(ap)
            for iou, ap in zip(IOU_THRESHOLDS, detection.ap_by_iou, strict=True)
        },
        "precision": rounded(detection.precision),
        "recall": rounded(detection.recall),
        "method": {
            "metrics": "ohmsight.eval.bands on ohmsight.eval.detection",
            "count_order_iou": "bands scoring at least score_threshold",
            "order": f"k-th band found overlaps k-th labelled band, IoU {ORDER_IOU}",
            "confidence_floor": CONFIDENCE_FLOOR,
            "nms_iou": NMS_IOU,
            "max_detections": MAX_DETECTIONS,
            "imgsz": imgsz,
        },
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Evaluate the band localizer from the command line.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 on success; 1 if the weights or the crops are not ready. Usage
        errors exit with 2.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate the band localizer on labelled level crops."
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", choices=("real", "synthetic"), default="real")
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="real crops only; test only for the final model, once (default: val)",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        help="threshold for count, IoU and order (default: best F1 on val)",
    )
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument("--labelled", type=Path, default=LABELLED_DIR)
    parser.add_argument("--derived", type=Path, default=DERIVED_DIR)
    parser.add_argument("--splits", type=Path, default=SPLITS_DIR)
    parser.add_argument("--out", type=Path, help="metrics JSON (default: see above)")
    args = parser.parse_args(argv)
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error("--imgsz must be a multiple of 32")
    if args.data == "synthetic" and args.split == "test":
        parser.error("--split test is for real crops; synthetic has a holdout only")
    if args.split == "test" and args.score_threshold is None:
        parser.error(
            "on test, give the threshold chosen on val: --score-threshold"
            " <score_threshold of the val metrics>"
        )
    out = args.out
    if out is None:
        out = (
            DEFAULT_METRICS
            if args.data == "real"
            else args.weights.parent.parent / "eval" / "bands_metrics.json"
        )
    if args.split == "test":
        print(
            "Evaluating on the FROZEN TEST split. Do this once, for the final"
            " model, and never tune anything on the result."
        )
    try:
        if not args.weights.is_file():
            raise EvalError(f"weights not found: {args.weights}")
        crops = crops_to_evaluate(
            args.data,
            args.split,
            labelled=args.labelled,
            derived=args.derived,
            splits=args.splits,
        )
        device = select_device(args.device)
        print(device.summary())
        finder = load_finder(args.weights, ultralytics_device(device), args.imgsz)
        records = [
            ImageBoxes.of(read_truth(path), *finder.predict(path)) for path in crops
        ]
        metrics = evaluate_bands(records, args.score_threshold)
    except (
        EvalError,
        BandsError,
        FrozenSplitError,
        SyntheticSplitError,
        FileNotFoundError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    record = metrics_record(
        metrics,
        data=args.data,
        split=args.split,
        weights=args.weights,
        imgsz=args.imgsz,
        threshold_from="given" if args.score_threshold is not None else "best F1 here",
    )
    _write(out, (json.dumps(record, indent=2) + "\n").encode("utf-8"))
    threshold = "-" if metrics.threshold is None else f"{metrics.threshold:.3f}"
    print(
        f"Band localizer on {record['split']} ({record['data']}): {metrics.crops}"
        f" crops, {metrics.labelled_bands} labelled bands."
    )
    print(
        f"At score >= {threshold}: count right on {metrics.count_accuracy:.1%},"
        f" order right on {metrics.order_accuracy:.1%}, mean IoU"
        f" {metrics.mean_iou:.3f}. mAP@50 {metrics.detection.map50:.3f},"
        f" mAP@50-95 {metrics.detection.map50_95:.3f}."
    )
    print(f"Metrics: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
