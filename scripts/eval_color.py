"""Evaluate the color classifiers: the classical baseline and the CNN.

Scores every classifier on labelled band crops of ``data/derived/colors/``
(``make color-crops``), with the metrics of ``ohmsight.eval.color``:
accuracy, balanced accuracy, precision and recall per color, the confusion
matrix, mix-ups within the confusable groups, and the expected calibration
error before and after temperature scaling. The classifiers:

- **the classical baseline** (``ohmsight.color.baseline``), fitted here on
  the train crops and calibrated on the val crops, once per white-balance
  setting (``none`` and ``gray_world``);
- **each CNN** given with ``--weights`` (``runs/color/<time>/weights/best.pt``),
  with the white balance it was trained with and the temperature fitted on
  val during training (``temperature.json``). Train one per setting to
  compare both.

The crops:

- ``--data real`` (the default): your real crops with colors
  (docs/band_labels.md) in the val split, or the test split only with
  ``--split test``. Writes ``reports/color_metrics.json`` and
  ``reports/color_confusion.png``.
- ``--data synthetic``: the synthetic holdout. These numbers measure the
  renderer, not real photos, so they go into ``runs/color/eval/<time>/``,
  never into ``reports/``.

Why: docs/decisions/0017-color-classifier.md.

Usage (WEIGHTS is runs/color/<time>/weights/best.pt; repeat --weights):
    uv run python scripts/eval_color.py [--weights WEIGHTS] [--data synthetic]
    make eval-color WEIGHTS="WEIGHTS_NONE WEIGHTS_GRAY" [SPLIT=test] [DATA=synthetic]
"""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from convert_data import REPO_ROOT
from crop_samples import COPPER, GROUND, INK, NAVY, TILE_FILL
from eval_detector import _png, _write, sha256
from ohmsight.color import CLASSES
from ohmsight.color.baseline import FEATURES, SMOOTHING, STRIP, K, KnnBaseline
from ohmsight.color.baseline import features_of as baseline_features
from ohmsight.color.calibration import ECE_BINS, Calibration, calibrate
from ohmsight.color.crops import CONTEXT, SIZE
from ohmsight.color.whitebalance import WHITE_BALANCES, WhiteBalance
from ohmsight.decode.colors import Color
from ohmsight.eval.color import CONFUSABLE, ColorMetrics, evaluate_colors
from ohmsight.splits import FrozenSplitError, read_split
from ohmsight.train.color import (
    DERIVED_DIR,
    BandRecord,
    ColorError,
    load_band,
    load_classifier,
    read_bands,
)
from ohmsight.train.common import RUNS_DIR, TIMESTAMP, git_state, select_device
from ohmsight.train.yolo import display_path

DEFAULT_REPORTS = REPO_ROOT / "reports"
DEFAULT_SPLITS = REPO_ROOT / "data" / "splits"
METRICS_FILE = "color_metrics.json"
FIGURE_FILE = "color_confusion.png"
BASELINE: Final = "baseline"
BASELINE_NAME: Final = f"k-NN (k={K}) on CIELAB of the central strip"

DISPLAY_ORDER: Final = (
    Color.BLACK,
    Color.BROWN,
    Color.RED,
    Color.ORANGE,
    Color.YELLOW,
    Color.GOLD,
    Color.GREEN,
    Color.BLUE,
    Color.VIOLET,
    Color.GREY,
    Color.WHITE,
    Color.SILVER,
)
"""The confusion figure's order: each confusable group is one block."""
CELL = 32  # px, one cell of a confusion matrix
RAMP_END = 0.55
"""Darkest cell: this share of the way from white to navy, so ink numbers on
it keep a contrast of at least 4.5:1 (5.0:1 here)."""
RAMP_START = 0.08  # lightest non-empty cell, set apart from an empty one


class EvalError(RuntimeError):
    """The evaluation cannot run; the message says why."""


class CnnClassifier(Protocol):
    """What the evaluation needs of a trained CNN (``ColorClassifier``)."""

    @property
    def model_name(self) -> str:
        """The architecture."""
        ...  # pragma: no cover

    @property
    def white_balance(self) -> WhiteBalance:
        """The white balance it was trained with."""
        ...  # pragma: no cover

    @property
    def imgsz(self) -> int:
        """Input side in pixels."""
        ...  # pragma: no cover

    @property
    def calibration(self) -> Calibration | None:
        """The temperature fitted on val."""
        ...  # pragma: no cover

    @property
    def epoch(self) -> int:
        """The epoch the weights are from."""
        ...  # pragma: no cover

    def logits(self, images: Sequence[Any]) -> Any:
        """Return the logits of band crops, shape (n, 12)."""
        ...  # pragma: no cover


def load_cnn(weights: Path, device: str) -> CnnClassifier:
    """Load a trained CNN (the tests put a stub in its place)."""
    return load_classifier(weights, device)


@dataclass(frozen=True)
class Entry:
    """One classifier with one white-balance setting, scored.

    Attributes:
        model: ``baseline`` or the CNN's architecture.
        description: What it is, for people.
        white_balance: ``none`` or ``gray_world``.
        weights: The CNN's weights; None for the baseline.
        calibration: The temperature it uses and where it was fitted.
        metrics: Its scores.
    """

    model: str
    description: str
    white_balance: WhiteBalance
    weights: Path | None
    calibration: Calibration
    metrics: ColorMetrics


@dataclass(frozen=True)
class Crops:
    """The band crops of one evaluation.

    Attributes:
        train: What the baseline is fitted on.
        val: What the baseline's temperature is fitted on.
        evaluated: What every classifier is scored on.
        val_name: What val is.
        evaluated_name: What the scored crops are.
    """

    train: list[BandRecord]
    val: list[BandRecord]
    evaluated: list[BandRecord]
    val_name: str
    evaluated_name: str


def choose_crops(records: Sequence[BandRecord], data: str, split: str) -> Crops:
    """Choose the train, val and scored crops.

    Raises:
        EvalError: If one of them is empty.
    """

    def chosen(source: str, name: str) -> list[BandRecord]:
        return [r for r in records if r.source == source and r.split == name]

    if data == "synthetic":
        train = chosen("synthetic", "train")
        val = evaluated = chosen("synthetic", "holdout")
        val_name = evaluated_name = "synthetic holdout"
    else:
        train = chosen("synthetic", "train") + chosen("real", "train")
        val, val_name = chosen("real", "val"), "real val"
        evaluated, evaluated_name = chosen("real", split), f"real {split}"
    hint = (
        "run `make synthetic`, `make band-crops` and `make color-crops`"
        if data == "synthetic"
        else "label the colors of real crops (docs/band_labels.md) and run"
        " `make color-crops`, or try --data synthetic"
    )
    for crops, name in ((train, "train"), (val, val_name), (evaluated, evaluated_name)):
        if not crops:
            raise EvalError(f"no {name} band crops: {hint}")
    return Crops(train, val, evaluated, val_name, evaluated_name)


def _labels(records: Sequence[BandRecord]) -> np.ndarray:
    return np.array([record.label for record in records], dtype=np.int64)


def baseline_entries(crops: Crops) -> list[Entry]:
    """Fit, calibrate and score the baseline under each white-balance setting."""
    entries = []
    for white_balance in WHITE_BALANCES:

        def features(records: Sequence[BandRecord], wb: WhiteBalance) -> Any:
            return baseline_features([load_band(r, wb) for r in records])

        model = KnnBaseline().fit(
            features(crops.train, white_balance), _labels(crops.train)
        )
        calibration = calibrate(
            model.logits(features(crops.val, white_balance)),
            _labels(crops.val),
            fitted_on=crops.val_name,
        )
        logits = model.logits(features(crops.evaluated, white_balance))
        entries.append(
            Entry(
                model=BASELINE,
                description=BASELINE_NAME,
                white_balance=white_balance,
                weights=None,
                calibration=calibration,
                metrics=evaluate_colors(
                    logits, _labels(crops.evaluated), calibration.temperature
                ),
            )
        )
    return entries


def cnn_entry(weights: Path, crops: Crops, device: str) -> Entry:
    """Score one trained CNN with its own white balance and temperature.

    Raises:
        EvalError: If the weights have no ``temperature.json`` beside them.
    """
    classifier = load_cnn(weights, device)
    if classifier.calibration is None:
        raise EvalError(
            f"{weights.parent / 'temperature.json'} not found: training writes it"
            " at the end; train again"
        )
    images = [
        load_band(r, classifier.white_balance, classifier.imgsz)
        for r in crops.evaluated
    ]
    logits = np.asarray(classifier.logits(images), dtype=np.float64)
    return Entry(
        model=classifier.model_name,
        description=f"{classifier.model_name} (epoch {classifier.epoch})",
        white_balance=classifier.white_balance,
        weights=weights,
        calibration=classifier.calibration,
        metrics=evaluate_colors(
            logits, _labels(crops.evaluated), classifier.calibration.temperature
        ),
    )


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def entry_record(entry: Entry, evaluated_name: str) -> dict[str, Any]:
    """Return what the metrics file holds for one classifier and setting."""
    metrics = entry.metrics
    return {
        "model": entry.model,
        "description": entry.description,
        "white_balance": entry.white_balance,
        "weights": None if entry.weights is None else display_path(entry.weights),
        "weights_sha256": None if entry.weights is None else sha256(entry.weights),
        "accuracy": _rounded(metrics.accuracy),
        "balanced_accuracy": _rounded(metrics.balanced_accuracy),
        "ece": _rounded(metrics.ece),
        "ece_calibrated": _rounded(metrics.ece_calibrated),
        "nll": _rounded(metrics.nll),
        "nll_calibrated": _rounded(metrics.nll_calibrated),
        "temperature": _rounded(entry.calibration.temperature),
        "temperature_fitted_on": entry.calibration.fitted_on,
        # True: the calibrated numbers are measured on the crops the
        # temperature was fitted on, so they flatter it.
        "temperature_fitted_on_these_crops": entry.calibration.fitted_on
        == evaluated_name,
        "group_confusion": {
            name: _rounded(share) for name, share in metrics.group_confusion.items()
        },
        "per_color": {
            str(color): {
                "precision": _rounded(scores.precision),
                "recall": _rounded(scores.recall),
                "support": scores.support,
                "predicted": scores.predicted,
            }
            for color, scores in metrics.per_color.items()
        },
        "confusion": {
            "rows": "true color",
            "columns": "predicted color",
            "order": [str(color) for color in CLASSES],
            "counts": metrics.confusion.tolist(),
        },
    }


def metrics_record(entries: Sequence[Entry], crops: Crops, data: str) -> dict[str, Any]:
    """Return what ``color_metrics.json`` holds."""
    git = git_state()
    counts = Counter(str(record.color) for record in crops.evaluated)
    return {
        "data": "real" if data == "real" else "synthetic (the renderer, not photos)",
        "split": crops.evaluated_name,
        "bands": len(crops.evaluated),
        "bands_by_color": {str(c): counts.get(str(c), 0) for c in CLASSES},
        "baseline_train_bands": len(crops.train),
        "models": [entry_record(entry, crops.evaluated_name) for entry in entries],
        "method": {
            "metrics": "ohmsight.eval.color",
            "balanced_accuracy": "mean recall over the colors present",
            "ece_bins": ECE_BINS,
            "calibration": "temperature scaling fitted on val only",
            "confusable_groups": ["/".join(group) for group in CONFUSABLE],
            "crops": f"{SIZE} x {SIZE} px, band plus {CONTEXT} band widths each side",
            "baseline": {
                "features": list(FEATURES),
                "strip": {"width_share": STRIP[0], "height_share": STRIP[1]},
                "k": K,
                "smoothing": SMOOTHING,
            },
        },
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }


# --- The figure ----------------------------------------------------------------------


def _rgb(hex_color: str) -> tuple[int, int, int]:
    return (int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16))


def cell_fill(share: float) -> tuple[int, int, int]:
    """Return a cell's color: white when empty, then lighter to darker navy."""
    if share <= 0:
        return _rgb(TILE_FILL)
    t = RAMP_START + min(share, 1.0) * (RAMP_END - RAMP_START)
    white, navy = np.array(_rgb(TILE_FILL)), np.array(_rgb(NAVY))
    mixed = np.rint(white + (navy - white) * t).astype(int)
    return (int(mixed[0]), int(mixed[1]), int(mixed[2]))


def _vertical_text(text: str, font: Any) -> Image.Image:
    box = font.getbbox(text)
    label = Image.new("RGBA", (box[2] + 2, box[3] + 2), (0, 0, 0, 0))
    ImageDraw.Draw(label).text((1, 1), text, fill=INK, font=font)
    return label.rotate(90, expand=True)


PANEL = (520, 610)  # px, one classifier's panel
LABELS = 104  # px left of a matrix for the true color names and counts
TOP = 184  # px above a matrix for the title, the numbers and column names


def draw_panel(entry: Entry) -> Image.Image:
    """Draw one classifier's confusion matrix with its numbers."""
    panel = Image.new("RGB", PANEL, GROUND)
    draw = ImageDraw.Draw(panel)
    title = ImageFont.load_default(size=16)
    font = ImageFont.load_default(size=13)
    small = ImageFont.load_default(size=12)
    metrics, calibration = entry.metrics, entry.calibration
    name = "Classical baseline" if entry.model == BASELINE else entry.model
    draw.text(
        (16, 12), f"{name}, white balance: {entry.white_balance}", fill=INK, font=title
    )
    draw.text(
        (16, 36),
        f"accuracy {metrics.accuracy:.3f}   balanced {metrics.balanced_accuracy:.3f}",
        fill=INK,
        font=font,
    )
    draw.text(
        (16, 54),
        f"ECE {metrics.ece:.3f} -> {metrics.ece_calibrated:.3f} at T ="
        f" {calibration.temperature:.2f} (fitted on {calibration.fitted_on})",
        fill=INK,
        font=font,
    )
    mixups = [
        f"{group} {share:.0%}" for group, share in metrics.group_confusion.items()
    ]
    draw.text((16, 74), "mixed up within a group:", fill=INK, font=small)
    for line, start in enumerate(range(0, max(len(mixups), 1), 2)):
        text = "   ".join(mixups[start : start + 2]) or "-"
        draw.text((32, 90 + 16 * line), text, fill=INK, font=small)

    order = [CLASSES.index(color) for color in DISPLAY_ORDER]
    matrix = metrics.confusion[np.ix_(order, order)]
    left, top = LABELS, TOP
    for column, color in enumerate(DISPLAY_ORDER):
        label = _vertical_text(str(color), small)
        panel.paste(
            label,
            (left + column * CELL + (CELL - label.width) // 2, top - label.height - 6),
            label,
        )
    for row, color in enumerate(DISPLAY_ORDER):
        support = int(matrix[row].sum())
        y = top + row * CELL
        draw.text(
            (left - 8, y + CELL // 2),
            f"{color} {support}",
            fill=INK,
            font=small,
            anchor="rm",
        )
        for column in range(len(DISPLAY_ORDER)):
            count = int(matrix[row, column])
            x = left + column * CELL
            share = count / support if support else 0.0
            draw.rectangle(
                [x + 1, y + 1, x + CELL - 1, y + CELL - 1], fill=cell_fill(share)
            )
            if count:
                draw.text(
                    (x + CELL // 2, y + CELL // 2),
                    str(count),
                    fill=INK,
                    font=small,
                    anchor="mm",
                )
    for group in CONFUSABLE:
        rows = [DISPLAY_ORDER.index(color) for color in group]
        first, last = min(rows), max(rows)
        box = [
            left + first * CELL,
            top + first * CELL,
            left + (last + 1) * CELL,
            top + (last + 1) * CELL,
        ]
        # An ink hairline, then copper inside it: copper alone is under 3:1
        # on the ground color.
        draw.rectangle(box, outline=INK, width=1)
        inset = [box[0] + 1, box[1] + 1, box[2] - 1, box[3] - 1]
        draw.rectangle(inset, outline=COPPER, width=3)
    bottom = top + len(DISPLAY_ORDER) * CELL
    draw.text(
        (left + len(DISPLAY_ORDER) * CELL // 2, bottom + 10),
        "predicted color",
        fill=INK,
        font=small,
        anchor="mt",
    )
    draw.text((16, bottom + 10), "true color, bands", fill=INK, font=small)
    return panel


def draw_confusion(entries: Sequence[Entry], title: str) -> Image.Image:
    """Draw every classifier's confusion matrix, two per row, with the key."""
    columns = 2
    rows = (len(entries) + columns - 1) // columns
    header = 96
    sheet = Image.new("RGB", (columns * PANEL[0], header + rows * PANEL[1]), GROUND)
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 14), title, fill=INK, font=ImageFont.load_default(size=19))
    font = ImageFont.load_default(size=13)
    # Key: the shading scale and the group outline.
    x, y = 16, 50
    draw.text(
        (x, y + 8), "share of a true color's bands", fill=INK, font=font, anchor="lm"
    )
    ramp_left = x + 210
    for step in range(101):
        draw.line(
            [(ramp_left + step * 2, y), (ramp_left + step * 2, y + 16)],
            fill=cell_fill(max(step, 1) / 100),
            width=2,
        )
    draw.rectangle(
        [ramp_left - 1, y - 1, ramp_left + 202, y + 17], outline=INK, width=1
    )
    for share, anchor in ((0, "lt"), (50, "mt"), (100, "rt")):
        draw.text(
            (ramp_left + share * 2, y + 21),
            f"{share}%",
            fill=INK,
            font=font,
            anchor=anchor,
        )
    key = ramp_left + 250
    draw.rectangle([key, y, key + 22, y + 16], outline=INK, width=1)
    draw.rectangle([key + 1, y + 1, key + 21, y + 15], outline=COPPER, width=3)
    draw.text(
        (key + 32, y + 8),
        "confusable group: " + ", ".join("/".join(g) for g in CONFUSABLE),
        fill=INK,
        font=font,
        anchor="lm",
    )
    for index, entry in enumerate(entries):
        sheet.paste(
            draw_panel(entry),
            ((index % columns) * PANEL[0], header + (index // columns) * PANEL[1]),
        )
    return sheet


def main(argv: Sequence[str] | None = None) -> int:
    """Evaluate the color classifiers from the command line.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 on success; 1 if the crops or the weights are not ready. Usage
        errors exit with 2.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate the color classifiers on labelled band crops."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        action="append",
        default=[],
        help="a CNN's best.pt; repeat for each (default: the baseline only)",
    )
    parser.add_argument("--data", choices=("real", "synthetic"), default="real")
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="real crops only; test only for the final models, once (default: val)",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument("--derived", type=Path, default=DERIVED_DIR)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--out", type=Path, help="output folder (default: see above)")
    args = parser.parse_args(argv)
    if args.data == "synthetic" and args.split == "test":
        parser.error("--split test is for real crops; synthetic has a holdout only")
    out = args.out
    if out is None:
        out = (
            DEFAULT_REPORTS
            if args.data == "real"
            else RUNS_DIR / "color" / "eval" / datetime.now(UTC).strftime(TIMESTAMP)
        )
    if args.split == "test":
        print(
            "Evaluating on the FROZEN TEST split. Do this once, for the final"
            " models, and never tune anything on the result."
        )
    try:
        if args.data == "real":
            read_split(args.splits, "test")  # check the frozen test list first
        for weights in args.weights:
            if not weights.is_file():
                raise EvalError(f"weights not found: {weights}")
        crops = choose_crops(read_bands(args.derived), args.data, args.split)
        entries = baseline_entries(crops)
        if args.weights:
            device = select_device(args.device)
            print(device.summary())
            entries += [cnn_entry(w, crops, device.name) for w in args.weights]
    except (
        EvalError,
        ColorError,
        FrozenSplitError,
        FileNotFoundError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    record = metrics_record(entries, crops, args.data)
    _write(out / METRICS_FILE, (json.dumps(record, indent=2) + "\n").encode("utf-8"))
    title = f"Band colors on the {crops.evaluated_name}: {len(crops.evaluated)} bands"
    if args.data == "synthetic":
        title += ". Synthetic: these numbers measure the renderer, not photos."
    _write(out / FIGURE_FILE, _png(draw_confusion(entries, title)))
    print(f"Color classifiers on {crops.evaluated_name}: {len(crops.evaluated)} bands.")
    for entry in entries:
        metrics = entry.metrics
        print(
            f"  {entry.model}, white balance {entry.white_balance}: accuracy"
            f" {metrics.accuracy:.3f}, balanced {metrics.balanced_accuracy:.3f},"
            f" ECE {metrics.ece:.3f} -> {metrics.ece_calibrated:.3f}"
            f" (T {entry.calibration.temperature:.2f})"
        )
    given = {entry.white_balance for entry in entries if entry.model != BASELINE}
    missing = [wb for wb in WHITE_BALANCES if args.weights and wb not in given]
    if missing:
        print(
            "No CNN trained with white balance "
            + " or ".join(missing)
            + ": train one with `make train-color WB=...` to compare both."
        )
    print(f"Metrics: {out / METRICS_FILE}")
    print(f"Figure: {out / FIGURE_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
