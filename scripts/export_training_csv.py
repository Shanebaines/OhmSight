"""Write the training results as plain CSV files in reports/csv/.

``make csv`` reads the run folder of each model (``runs/<model>/<time>/``,
as ``make train-local`` or ``make train-<model>`` made it): the per-epoch
``results.csv`` (Ultralytics' for the detector and the band localizer, the
color trainer's own for the color classifier), ``run.json`` and
``config.yaml``. It writes, UTF-8, comma separated, one header row, no index
column:

- ``training_detector.csv``, ``training_bands.csv``, ``training_color.csv``:
  one row per epoch: train and val loss, the main val metrics, the learning
  rate and the training time so far;
- ``final_summary.csv``: one row per model: the run, its config hash, git
  commit and hardware, the training time, the epochs trained, the best epoch
  and its val metrics.

Only validation results exist in a run folder: the test split is never
read. By default each model's newest run folder with a ``results.csv`` is
used; ``--run MODEL=PATH`` picks another (its folder or its
``weights/best.pt``). Every column is described in docs/reports_csv.md.

Usage:
    uv run python scripts/export_training_csv.py [--run detector=PATH] ...
    make csv [DETECTOR=PATH] [BANDS=PATH] [COLOR=PATH]
"""

import argparse
import csv
import hashlib
import io
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from ohmsight.paths import REPORTS_DIR, RUNS_DIR, display_path

MODELS: Final = ("detector", "bands", "color")
OUT_DIR: Final = REPORTS_DIR / "csv"
YOLO_COLUMNS: Final = (
    "epoch",
    "train_loss",
    "val_loss",
    "val_precision",
    "val_recall",
    "val_map50",
    "val_map50_95",
    "lr",
    "elapsed_seconds",
)
COLOR_COLUMNS: Final = (
    "epoch",
    "train_loss",
    "val_loss",
    "val_accuracy",
    "val_balanced_accuracy",
    "lr",
    "elapsed_seconds",
)
YOLO_METRICS: Final = {
    "val_precision": "metrics/precision(B)",
    "val_recall": "metrics/recall(B)",
    "val_map50": "metrics/mAP50(B)",
    "val_map50_95": "metrics/mAP50-95(B)",
}
"""Our column: the Ultralytics column of the box metric (B)."""
BEST_BY: Final = {
    "detector": "val_map50_95",
    "bands": "val_map50_95",
    "color": "val_balanced_accuracy",
}
"""The val metric that chose ``best.pt``: Ultralytics' fitness, or ours."""
SUMMARY_COLUMNS: Final = (
    "model",
    "run_id",
    "config_sha256",
    "git_commit",
    "git_dirty",
    "device",
    "hardware",
    "cpu",
    "os",
    "total_training_seconds",
    "epochs_trained",
    "best_epoch",
    "best_by",
    "best_val_loss",
    "best_val_precision",
    "best_val_recall",
    "best_val_map50",
    "best_val_map50_95",
    "best_val_accuracy",
    "best_val_balanced_accuracy",
)


class ExportError(Exception):
    """The results cannot be exported; the message says why."""


Row = dict[str, float]


# --- Reading a run -------------------------------------------------------------------


def read_results(path: Path) -> list[dict[str, str]]:
    """Read a ``results.csv``, with spaces around names and values removed.

    Raises:
        ExportError: If the file is missing or has no rows.
    """
    try:
        with path.open(encoding="utf-8", newline="") as file:
            rows = [
                {(k or "").strip(): (v or "").strip() for k, v in row.items()}
                for row in csv.DictReader(file)
            ]
    except OSError as error:
        raise ExportError(f"cannot read {path}: {error}") from error
    if not rows:
        raise ExportError(f"{path} has no epochs yet")
    return rows


def _number(row: Mapping[str, str], column: str, path: Path) -> float:
    try:
        return float(row[column])
    except KeyError:
        raise ExportError(f"{path} has no {column!r} column") from None
    except ValueError:
        raise ExportError(
            f"{path}: {column!r} is not a number: {row[column]!r}"
        ) from None


def elapsed(times: Sequence[float]) -> list[float]:
    """Return the training time so far at each epoch, over every resume.

    The ``time`` column counts from the start of training; Ultralytics starts
    it again from 0 when a run resumes, so a drop adds the time before it.
    """
    out, offset, previous = [], 0.0, 0.0
    for time in times:
        if time < previous:
            offset += previous
        previous = time
        out.append(offset + time)
    return out


def last_per_epoch(rows: Sequence[Row]) -> list[Row]:
    """Keep one row per epoch, the last written, in epoch order.

    A run stopped after writing an epoch's row but before saving its
    checkpoint trains that epoch again when it resumes.
    """
    kept = {int(row["epoch"]): row for row in rows}
    return [kept[epoch] for epoch in sorted(kept)]


def yolo_epochs(path: Path) -> list[Row]:
    """Read an Ultralytics ``results.csv`` into our columns.

    The losses are the sums of the ``train/`` and of the ``val/`` loss
    columns (box, class and DFL); ``lr`` is ``lr/pg0``.

    Raises:
        ExportError: If the file or a column is missing.
    """
    raw = read_results(path)
    train = [column for column in raw[0] if column.startswith("train/")]
    val = [column for column in raw[0] if column.startswith("val/")]
    if not train or not val:
        raise ExportError(f"{path} has no train/ or val/ loss columns")
    times = elapsed([_number(row, "time", path) for row in raw])
    rows = []
    for row, seconds in zip(raw, times, strict=True):
        out: Row = {
            "epoch": _number(row, "epoch", path),
            "train_loss": sum(_number(row, column, path) for column in train),
            "val_loss": sum(_number(row, column, path) for column in val),
        }
        for ours, theirs in YOLO_METRICS.items():
            out[ours] = _number(row, theirs, path)
        out["lr"] = _number(row, "lr/pg0", path)
        out["elapsed_seconds"] = seconds
        rows.append(out)
    return last_per_epoch(rows)


def color_epochs(path: Path) -> list[Row]:
    """Read the color trainer's ``results.csv`` into our columns.

    Raises:
        ExportError: If the file or a column is missing.
    """
    raw = read_results(path)
    times = elapsed([_number(row, "time", path) for row in raw])
    rows = []
    for row, seconds in zip(raw, times, strict=True):
        out = {
            column: _number(row, column, path)
            for column in COLOR_COLUMNS
            if column != "elapsed_seconds"
        }
        out["elapsed_seconds"] = seconds
        rows.append(out)
    return last_per_epoch(rows)


def best_row(model: str, rows: Sequence[Row]) -> Row:
    """Return the epoch ``best.pt`` holds: the first with the best metric."""
    metric = BEST_BY[model]
    best = rows[0]
    for row in rows[1:]:
        if row[metric] > best[metric]:
            best = row
    return best


def run_of(path: Path) -> Path:
    """Return the run folder of a path: the folder, or ``weights/best.pt``'s."""
    return path.parent.parent if path.is_file() else path


def newest_run(model: str, runs: Path = RUNS_DIR) -> Path:
    """Return the newest run folder of a model that has a ``results.csv``.

    Run folders are named by their UTC start time, so the newest sorts last.

    Raises:
        ExportError: If the model has no such run.
    """
    found = sorted(
        folder
        for folder in (runs / model).glob("*")
        if (folder / "results.csv").is_file()
    )
    if not found:
        raise ExportError(
            f"no {model} run with results.csv in {runs / model}: train it first"
            " (make train-local), or give --run"
        )
    return found[-1]


def sha256(path: Path) -> str:
    """Return the SHA-256 of a file, as ``make export-onnx`` records it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(run_dir: Path) -> dict[str, object]:
    try:
        record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ExportError(f"{run_dir} has no readable run.json: {error}") from error
    if not isinstance(record, dict):
        raise ExportError(f"{run_dir / 'run.json'} is malformed")
    return record


@dataclass(frozen=True)
class Run:
    """One model's run, read.

    Attributes:
        model: ``detector``, ``bands`` or ``color``.
        folder: The run folder.
        epochs: One row per epoch, in our columns.
    """

    model: str
    folder: Path
    epochs: list[Row]

    @property
    def columns(self) -> tuple[str, ...]:
        """The columns of ``training_<model>.csv``."""
        return COLOR_COLUMNS if self.model == "color" else YOLO_COLUMNS

    def summary(self) -> dict[str, object]:
        """Return this run's row of ``final_summary.csv``.

        Raises:
            ExportError: If ``run.json`` or ``config.yaml`` is missing.
        """
        record = _record(self.folder)
        config = self.folder / "config.yaml"
        if not config.is_file():
            raise ExportError(f"{self.folder} has no config.yaml")
        hardware = record.get("hardware")
        machine = hardware if isinstance(hardware, dict) else {}
        best = best_row(self.model, self.epochs)
        row: dict[str, object] = {
            "model": self.model,
            "run_id": f"{self.model}/{self.folder.name}",
            "config_sha256": sha256(config),
            "git_commit": record.get("git_commit", ""),
            "git_dirty": str(record.get("git_dirty", "")).lower(),
            "device": machine.get("device", ""),
            "hardware": machine.get("device_description", ""),
            "cpu": machine.get("cpu", ""),
            "os": machine.get("os", ""),
            "total_training_seconds": number(self.epochs[-1]["elapsed_seconds"]),
            "epochs_trained": len(self.epochs),
            "best_epoch": int(best["epoch"]),
            "best_by": BEST_BY[self.model],
        }
        for column in SUMMARY_COLUMNS:
            name = column.removeprefix("best_")
            if column.startswith("best_val_"):
                row[column] = number(best[name]) if name in best else ""
        return row


def read_run(model: str, folder: Path) -> Run:
    """Read a model's run folder.

    Raises:
        ExportError: If its ``results.csv`` is missing or malformed.
    """
    reader: Callable[[Path], list[Row]] = (
        color_epochs if model == "color" else yolo_epochs
    )
    return Run(model, folder, reader(folder / "results.csv"))


# --- Writing -------------------------------------------------------------------------


def number(value: float) -> str:
    """Format a number for the CSV: an integer as such, else 6 significant digits."""
    if math.isfinite(value) and value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.6g}"


def epoch_rows(run: Run) -> list[dict[str, object]]:
    """Return the rows of ``training_<model>.csv``."""
    return [
        {column: number(row[column]) for column in run.columns} for row in run.epochs
    ]


def write_csv(
    path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, object]]
) -> None:
    """Write CSV: UTF-8, comma separated, one header row, no index column."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, list(columns), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(buffer.getvalue(), encoding="utf-8", newline="\n")


def parse_run(text: str) -> tuple[str, Path]:
    """Parse ``MODEL=PATH`` of ``--run``."""
    model, sep, path = text.partition("=")
    if not sep or model not in MODELS or not path:
        raise argparse.ArgumentTypeError(
            f"expected MODEL=PATH with MODEL one of {', '.join(MODELS)}, got {text!r}"
        )
    return model, Path(path)


def main(argv: Sequence[str] | None = None) -> int:
    """Export the training results of the chosen runs.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 on success, 1 if a run is missing or malformed. Usage errors exit
        with 2.
    """
    parser = argparse.ArgumentParser(
        prog="export_training_csv.py",
        description="Write the training results as CSV files in reports/csv/.",
    )
    parser.add_argument(
        "--run",
        type=parse_run,
        action="append",
        default=[],
        metavar="MODEL=PATH",
        help="a run folder (or its weights/best.pt) to use for MODEL",
    )
    parser.add_argument(
        "--models", nargs="+", choices=MODELS, default=list(MODELS), help="models"
    )
    parser.add_argument("--runs", type=Path, default=RUNS_DIR, help="runs folder")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="output folder")
    args = parser.parse_args(argv)
    chosen = {model: run_of(path) for model, path in args.run}
    try:
        runs = [
            read_run(model, chosen.get(model) or newest_run(model, args.runs))
            for model in args.models
        ]
        summaries = [run.summary() for run in runs]
    except ExportError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    for run in runs:
        out = args.out / f"training_{run.model}.csv"
        write_csv(out, run.columns, epoch_rows(run))
        print(
            f"{run.model}: {display_path(run.folder)}, {len(run.epochs)} epochs"
            f" -> {display_path(out)}"
        )
    out = args.out / "final_summary.csv"
    write_csv(out, SUMMARY_COLUMNS, summaries)
    print(f"Summary of {len(summaries)} models -> {display_path(out)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
