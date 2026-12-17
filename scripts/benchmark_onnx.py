"""Time the pipeline on the CPU with each ONNX Runtime threading setting.

``make benchmark-onnx`` opens the exported models (``models/``) with each
setting in ``SETTINGS`` and times the app's whole pipeline
(``ohmsight.pipeline``) on val photos with a resistor, never on the test
split. The settings take turns, round after round, each time with freshly
opened models, so a change in the machine's load hits them all alike. It
writes:

- ``reports/onnx_threading.json``: each setting's times, with the machine;
- ``reports/onnx_threading.md``: the same as tables.

It decides nothing: docs/decisions/0022-onnx-threading.md reads it.

Usage:
    uv run python scripts/benchmark_onnx.py
    make benchmark-onnx
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from PIL import Image

import evaluation_report
from eval_detector import _write, read_truth
from evaluate import (
    DEFAULT_CANONICAL,
    DEFAULT_REPORTS,
    DEFAULT_SPLITS,
    machine,
    open_photo,
)
from ohmsight.eval.latency import latency_stats, stage_stats
from ohmsight.paths import MODELS_DIR, display_path
from ohmsight.pipeline import STAGES, OhmSightPipeline, PipelineSettings
from ohmsight.runtime.onnx_models import (
    EXPORT_HINT,
    THREADING,
    ColorModel,
    ModelError,
    Threading,
    YoloModel,
    checked_file,
    open_session,
    read_manifest,
)
from ohmsight.splits import FrozenSplitError, SyntheticSplitError, read_split
from ohmsight.train.common import git_state
from ohmsight.train.yolo import image_index

FORMAT: Final = "ohmsight-onnx-threading-1"
FILES: Final = ("onnx_threading.json", "onnx_threading.md")
MODELS: Final = ("detector", "bands", "color")
FIXED_THREADS: Final = 4
"""The fixed thread count tried: the i5-12450H's performance cores."""
SETTINGS: Final = (
    Threading(threads=0, spinning=True),  # ONNX Runtime's default
    Threading(threads=0, spinning=False),
    Threading(threads=FIXED_THREADS, spinning=True),
    Threading(threads=FIXED_THREADS, spinning=False),
)
PHOTOS: Final = 20
WARMUP: Final = 5
RUNS: Final = 40
ROUNDS: Final = 3
TIMED: Final = (*STAGES, "total")


class BenchmarkError(RuntimeError):
    """The benchmark cannot run; the message says why."""


def label(threading: Threading) -> str:
    """Name a setting: ``4 threads, spinning off``."""
    return evaluation_report.threading_text(threading.threads, threading.spinning)


def val_photos(canonical: Path, splits: Path, count: int = PHOTOS) -> list[Path]:
    """Return the first ``count`` val photos with a labelled resistor, in split order.

    Raises:
        FrozenSplitError: If the test list changed since it was frozen.
        BenchmarkError: If no val photo has a resistor.
    """
    images = canonical / "detection" / "images"
    index = image_index(images) if images.is_dir() else {}
    chosen: list[Path] = []
    for image_id in read_split(splits, "val"):
        if image_id in index and len(read_truth(index[image_id])):
            chosen.append(index[image_id])
            if len(chosen) == count:
                break
    if not chosen:
        raise BenchmarkError(
            f"no val photo with a resistor in {images}: run `make convert` and"
            " `make split` first"
        )
    return chosen


def open_pipeline(
    folder: Path, threading: Threading, settings: PipelineSettings
) -> OhmSightPipeline:
    """Build the app's pipeline (``OhmSightPipeline.load``), opened with ``threading``.

    Raises:
        ModelError: If a model is missing, changed or wrongly described, or
            ONNX Runtime is not installed.
    """
    info = read_manifest(folder)
    absent = [name for name in MODELS if name not in info]
    if absent:
        raise ModelError(f"{folder} has no {', '.join(absent)} model: {EXPORT_HINT}")
    sessions = {
        name: open_session(checked_file(info[name]), threading) for name in MODELS
    }
    return OhmSightPipeline(
        detector=YoloModel(
            sessions["detector"],
            info["detector"],
            confidence=settings.detector_confidence,
        ),
        bands=YoloModel(
            sessions["bands"], info["bands"], confidence=settings.band_confidence
        ),
        color=ColorModel(sessions["color"], info["color"]),
        settings=settings,
    )


def time_runs(
    pipeline: OhmSightPipeline, images: Sequence[Image.Image], *, warmup: int, runs: int
) -> list[dict[str, float]]:
    """Run ``warmup`` untimed reads, then return the timings of ``runs`` reads.

    The reads cycle through ``images``.
    """
    for index in range(warmup):
        pipeline.predict(images[index % len(images)])
    return [
        dict(pipeline.predict(images[index % len(images)]).timings)
        for index in range(runs)
    ]


def setting_record(
    threading: Threading, rounds: Sequence[Sequence[Mapping[str, float]]]
) -> dict[str, Any]:
    """Summarize one setting: each stage over all rounds, and each round's total."""
    pooled = [run for runs in rounds for run in runs]
    totals = [latency_stats([run["total"] for run in runs]) for runs in rounds]
    return {
        "label": label(threading),
        "threads": threading.threads,
        "spinning": threading.spinning,
        "used_by_app": threading == THREADING,
        "stages": {
            stage: {
                "runs": stats.runs,
                "median_ms": round(stats.median_ms, 2),
                "p95_ms": round(stats.p95_ms, 2),
            }
            for stage, stats in stage_stats(pooled, TIMED).items()
        },
        "rounds": [
            {"median_ms": round(t.median_ms, 2), "p95_ms": round(t.p95_ms, 2)}
            for t in totals
        ],
    }


def run(
    models: Path,
    canonical: Path,
    splits: Path,
    *,
    warmup: int = WARMUP,
    runs: int = RUNS,
    rounds: int = ROUNDS,
) -> dict[str, Any]:
    """Time every setting; return the record ``reports/onnx_threading.json`` holds.

    Raises:
        BenchmarkError, FrozenSplitError, ModelError: If it cannot run.
    """
    photos = val_photos(canonical, splits)
    images = [open_photo(path) for path in photos]
    print(f"Photos: {len(images)} val photos with a resistor, held in memory.")
    settings = PipelineSettings()
    timings: dict[Threading, list[list[dict[str, float]]]] = {s: [] for s in SETTINGS}
    for number in range(1, rounds + 1):
        for threading in SETTINGS:
            print(f"Round {number} of {rounds}: {label(threading)} ...")
            pipeline = open_pipeline(models, threading, settings)
            timings[threading].append(
                time_runs(pipeline, images, warmup=warmup, runs=runs)
            )
            del pipeline  # close its sessions before the next setting opens its own
    git = git_state()
    return {
        "format": FORMAT,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "command": "make benchmark-onnx",
        "machine": machine(),
        "photos": {"split": "val", "count": len(images)},
        "warmup": warmup,
        "runs": runs,
        "rounds": rounds,
        "settings": [setting_record(t, timings[t]) for t in SETTINGS],
    }


def _ms(values: Sequence[float]) -> str:
    return ", ".join(f"{value:g}" for value in values)


def markdown(record: Mapping[str, Any]) -> str:
    """Write the record as ``reports/onnx_threading.md``."""
    table = evaluation_report.table
    settings = record["settings"]
    dirty = " with uncommitted changes" if record["git_dirty"] else ""
    stages = [stage for stage in TIMED if any(stage in s["stages"] for s in settings)]

    def name(setting: Mapping[str, Any]) -> str:
        return f"{setting['label']}{' (used)' if setting['used_by_app'] else ''}"

    lines = [
        "# ONNX Runtime threading: CPU latency",
        "",
        f"Written by `{record['command']}` (scripts/benchmark_onnx.py) on"
        f" {record['created']} at commit {record['git_commit'][:7]}{dirty}; do"
        " not edit, run it again.",
        "",
        f"Machine: {evaluation_report.machine_text(record['machine'])}",
        "",
        "Each setting opens the three models (detector, bands, color) with ONNX"
        " Runtime on the CPU, then times the whole pipeline on"
        f" {record['photos']['count']} {record['photos']['split']} photos with a"
        f" resistor, held in memory: {record['warmup']} warm-up runs, then"
        f" {record['runs']} timed runs, in each of {record['rounds']} rounds. The"
        " settings take turns within each round, so a change in the machine's"
        " load hits them all alike. The app uses the setting marked (used);"
        " why: [decision 0022](../docs/decisions/0022-onnx-threading.md).",
        "",
        "## Full pipeline",
        "",
        "Median and 95th percentile over all rounds' runs, then each round's.",
        "",
        *table(
            [
                "Setting",
                "Median (ms)",
                "p95 (ms)",
                "Median per round (ms)",
                "p95 per round (ms)",
            ],
            [
                [
                    name(s),
                    s["stages"]["total"]["median_ms"],
                    s["stages"]["total"]["p95_ms"],
                    _ms([r["median_ms"] for r in s["rounds"]]),
                    _ms([r["p95_ms"] for r in s["rounds"]]),
                ]
                for s in settings
            ],
        ),
        "",
        "## Median per stage (ms)",
        "",
        "Over the runs each stage ran in: a run that stops early (no resistor"
        " found, too few bands, ...) skips the later stages.",
        "",
        *table(
            ["Setting", *(evaluation_report.STAGE_NAMES[s] for s in stages)],
            [
                [
                    name(s),
                    *(
                        s["stages"][stage]["median_ms"] if stage in s["stages"] else ""
                        for stage in stages
                    ),
                ]
                for s in settings
            ],
        ),
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark from the command line.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 on success; 1 if the models, the data or the splits are not ready.
        Usage errors exit with 2.
    """
    parser = argparse.ArgumentParser(
        description="Time the pipeline on the CPU with each ONNX Runtime"
        " threading setting, on val photos; write the reports."
    )
    parser.add_argument("--models", type=Path, default=MODELS_DIR)
    parser.add_argument("--canonical", type=Path, default=DEFAULT_CANONICAL)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    args = parser.parse_args(argv)
    if args.runs < 1 or args.rounds < 1 or args.warmup < 0:
        parser.error("--runs and --rounds must be at least 1, --warmup at least 0")
    try:
        record = run(
            args.models,
            args.canonical,
            args.splits,
            warmup=args.warmup,
            runs=args.runs,
            rounds=args.rounds,
        )
    except (BenchmarkError, FrozenSplitError, SyntheticSplitError, ModelError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    for setting in record["settings"]:
        total = setting["stages"]["total"]
        print(
            f"{setting['label']}: median {total['median_ms']} ms,"
            f" p95 {total['p95_ms']} ms"
        )
    json_file, md_file = (args.reports / name for name in FILES)
    _write(json_file, (json.dumps(record, indent=2) + "\n").encode())
    _write(md_file, markdown(record).encode())
    for path in (json_file, md_file):
        print(f"Wrote {display_path(path)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
