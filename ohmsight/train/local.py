"""Train the three models on this machine: local profiles, data and benchmark.

A *profile* sizes training to the hardware: ``configs/local/<profile>/``
holds ``detector.yaml``, ``bands.yaml`` and ``color.yaml``. ``gpu`` is for an
NVIDIA GPU with 4 GB, ``cpu`` for the processor alone. A profile changes only
the hardware settings of the base configs (``configs/<model>.yaml``):
``device``, ``amp``, ``epochs``, ``patience``, ``imgsz``, ``batch`` and
``workers``. Everything else, the color-safe augmentation above all, must
equal the base config, and ``load_profile`` refuses a profile that differs.
Mixed precision is allowed only on the GPU, and on Windows data loads in the
training process (``workers: 0``).

``make benchmark-local PROFILE=gpu`` (``python -m ohmsight.train.local
benchmark``):

1. prepares the training data if it is missing or stale: the synthetic
   images of ``configs/synth.yaml``, then the band crops and the color crops
   (``scripts/make_synthetic.py``, ``make_band_crops.py``,
   ``make_color_crops.py``);
2. trains each model for one epoch with the profile's settings, into
   ``runs/benchmark/<profile>/`` (never ``runs/<model>/``);
3. extrapolates the longest each full training can take, writes the timings
   to ``reports/csv/benchmark_<profile>.csv`` and prints them.

``make train-local PROFILE=gpu`` (``python -m ohmsight.train.local run``)
runs four stages one after another: ``data`` (as in step 1), then
``detector``, ``bands`` and ``color``, each trained with the profile into
``runs/<model>/<time>/`` like ``make train-<model>``. Each stage runs in a
process of its own (``... local stage <stage>``), so the GPU starts each one
empty; its output goes to the console and to
``runs/local/<profile>/logs/<stage>.log``. ``runs/local/<profile>/state.json``
records what is done and each model's run folder, so the run can stop at any
time: Ctrl+C keeps the last finished epoch, and the same command again skips
the stages that are done and continues the stopped one from its checkpoint.
On Windows the PC is kept out of sleep while it runs.

The test split is never used: the trainers leave it out of their data.
Why it works this way: docs/decisions/0019-local-training.md and
docs/local_training.md.
"""

import argparse
import codecs
import csv
import dataclasses
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import typing
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal, TextIO

import yaml

from ohmsight.paths import (
    DATA_DIR,
    MLRUNS_DIR,
    REPORTS_DIR,
    RUNS_DIR,
    WORKDIR,
    display_path,
)
from ohmsight.synth import ConfigError as SynthConfigError
from ohmsight.synth import SynthConfig
from ohmsight.train.bands import BandsConfig
from ohmsight.train.color import ColorConfig
from ohmsight.train.common import (
    CONFIG_DIR,
    REPO_ROOT,
    ConfigError,
    config_dict,
    load_config,
    select_device,
)
from ohmsight.train.detector import DetectorConfig
from ohmsight.train.yolo import TrainingError

ProfileName = Literal["gpu", "cpu"]
ModelName = Literal["detector", "bands", "color"]
PROFILES: Final[tuple[ProfileName, ...]] = ("gpu", "cpu")
MODELS: Final[tuple[ModelName, ...]] = ("detector", "bands", "color")
PROFILES_DIR: Final = CONFIG_DIR / "local"
SCHEMAS: Final[Mapping[ModelName, type[Any]]] = {
    "detector": DetectorConfig,
    "bands": BandsConfig,
    "color": ColorConfig,
}
HARDWARE_SETTINGS: Final = frozenset(
    {"device", "amp", "epochs", "patience", "imgsz", "batch", "workers"}
)
"""The only settings a profile may change from the base config."""
MAX_HOURS: Final = 12.0
"""Above this estimate, the benchmark says to choose a smaller plan."""
CSV_DIR: Final = REPORTS_DIR / "csv"
SCRIPTS_DIR: Final = REPO_ROOT / "scripts"
BENCHMARK_COLUMNS: Final = (
    "profile",
    "model",
    "device",
    "imgsz",
    "batch",
    "amp",
    "workers",
    "epochs",
    "patience",
    "setup_seconds",
    "epoch_seconds",
    "peak_gpu_memory_gib",
    "estimated_hours",
    "run_id",
)


class LocalTrainingError(TrainingError):
    """Local training cannot go on; the message says why."""


# --- Profiles ------------------------------------------------------------------------


@dataclass(frozen=True)
class Profile:
    """The three checked configs of one local profile.

    Attributes:
        name: ``gpu`` or ``cpu``.
        detector: The detector's config.
        bands: The band localizer's config.
        color: The color classifier's config.
    """

    name: ProfileName
    detector: DetectorConfig
    bands: BandsConfig
    color: ColorConfig

    def config(self, model: ModelName) -> Any:
        """Return the config of ``model``."""
        configs: dict[str, Any] = {
            "detector": self.detector,
            "bands": self.bands,
            "color": self.color,
        }
        return configs[model]


def profile_path(profile: str, model: str, folder: Path = PROFILES_DIR) -> Path:
    """Return ``configs/local/<profile>/<model>.yaml``."""
    return folder / profile / f"{model}.yaml"


def check_profile_config(
    profile: ProfileName,
    model: ModelName,
    config: Any,
    base: Any,
    *,
    platform: str = sys.platform,
) -> None:
    """Check one config of a profile against the rules and its base config.

    Raises:
        ConfigError: If the device does not suit the profile, mixed precision
            is asked for on the CPU, ``workers`` is not 0 on Windows, or a
            setting other than the hardware ones differs from the base.
    """
    where = f"{profile}/{model}.yaml"
    wanted_device = "cuda" if profile == "gpu" else "cpu"
    if config.device != wanted_device:
        raise ConfigError(
            f"{where}: device must be {wanted_device} in the {profile} profile,"
            f" got {config.device}"
        )
    if config.amp != (profile == "gpu"):
        raise ConfigError(
            f"{where}: amp must be {'true' if profile == 'gpu' else 'false'}:"
            " mixed precision on the GPU, never on the CPU"
        )
    if platform == "win32" and config.workers != 0:
        raise ConfigError(
            f"{where}: workers must be 0 on Windows (data loads in the training"
            f" process), got {config.workers}"
        )
    mine, theirs = config_dict(config), config_dict(base)
    for key in mine:
        if key not in HARDWARE_SETTINGS and mine[key] != theirs[key]:
            raise ConfigError(
                f"{where}: {key} differs from configs/{model}.yaml ({mine[key]!r},"
                f" not {theirs[key]!r}); a profile may change only "
                + ", ".join(sorted(HARDWARE_SETTINGS))
            )


def load_profile(
    name: str,
    *,
    folder: Path = PROFILES_DIR,
    base: Path = CONFIG_DIR,
    platform: str = sys.platform,
) -> Profile:
    """Read and check the three configs of a profile.

    Args:
        name: ``gpu`` or ``cpu``.
        folder: The folder of the profiles, normally ``configs/local``.
        base: The folder of the base configs, normally ``configs``.
        platform: ``sys.platform``, for the Windows rule.

    Returns:
        The checked profile.

    Raises:
        ConfigError: If the name is unknown, a file is missing or bad, or a
            config breaks a rule of ``check_profile_config``.
    """
    if name not in PROFILES:
        raise ConfigError(f"profile must be one of {', '.join(PROFILES)}, got {name!r}")
    profile: ProfileName = "gpu" if name == "gpu" else "cpu"
    configs: dict[str, Any] = {}
    for model in MODELS:
        schema = SCHEMAS[model]
        config = load_config(profile_path(profile, model, folder), schema)
        reference = load_config(base / f"{model}.yaml", schema)
        check_profile_config(profile, model, config, reference, platform=platform)
        configs[model] = config
    return Profile(profile, configs["detector"], configs["bands"], configs["color"])


def machine_profile() -> ProfileName:
    """Return ``gpu`` if PyTorch sees a CUDA GPU here, else ``cpu``."""
    return "gpu" if select_device("cuda").name.startswith("cuda") else "cpu"


def check_device(profile: ProfileName) -> None:
    """Refuse the ``gpu`` profile on a machine where PyTorch sees no CUDA GPU.

    Raises:
        LocalTrainingError: If the profile is ``gpu`` and there is no GPU.
    """
    if profile != "gpu":
        return
    device = select_device("cuda")
    if not device.name.startswith("cuda"):
        raise LocalTrainingError(
            f"the gpu profile needs a CUDA GPU, but {device.fallback_reason}:"
            " use PROFILE=cpu, or see docs/local_training.md"
        )


# --- Data ----------------------------------------------------------------------------


@dataclass(frozen=True)
class DataState:
    """How ready the training data is.

    Attributes:
        wanted: Images ``configs/synth.yaml`` asks for.
        seed: Its seed.
        synthetic: Synthetic images made with that seed (0 if another seed).
        band_crops_fresh: The band crops are newer than the synthetic images.
        color_crops_fresh: The color crops are newer than the band crops.
    """

    wanted: int
    seed: int
    synthetic: int
    band_crops_fresh: bool
    color_crops_fresh: bool

    def steps(self) -> list[str]:
        """Return the scripts to run, in order: none when the data is ready."""
        if self.synthetic != self.wanted:
            return ["make_synthetic.py", "make_band_crops.py", "make_color_crops.py"]
        if not self.band_crops_fresh:
            return ["make_band_crops.py", "make_color_crops.py"]
        if not self.color_crops_fresh:
            return ["make_color_crops.py"]
        return []

    def summary(self) -> str:
        """Return one line for the console."""
        steps = self.steps()
        state = "ready" if not steps else "to make: " + ", ".join(steps)
        return (
            f"Data: {self.synthetic} of {self.wanted} synthetic images (seed"
            f" {self.seed}); {state}"
        )


def _newer(path: Path, than: Path) -> bool:
    return (
        path.is_file()
        and than.is_file()
        and path.stat().st_mtime >= than.stat().st_mtime
    )


def data_state(
    data: Path = DATA_DIR, synth: Path = CONFIG_DIR / "synth.yaml"
) -> DataState:
    """Compare the training data on disk with what the configs ask for.

    Raises:
        ConfigError: If ``configs/synth.yaml`` is missing or bad.
    """
    try:
        settings = yaml.safe_load(synth.read_text(encoding="utf-8")) or {}
        wanted = SynthConfig.from_mapping(settings)
    except (OSError, yaml.YAMLError, SynthConfigError) as error:
        raise ConfigError(f"{synth}: {error}") from error
    manifest = data / "synthetic" / "manifest.csv"
    made = 0
    if manifest.is_file():
        with manifest.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        if all(row.get("seed") == str(wanted.seed) for row in rows):
            made = len(rows)
    bands = data / "derived" / "bands" / "synthetic" / "manifest.csv"
    colors = data / "derived" / "colors" / "manifest.csv"
    return DataState(
        wanted=wanted.count,
        seed=wanted.seed,
        synthetic=made,
        band_crops_fresh=_newer(bands, manifest),
        color_crops_fresh=_newer(colors, bands),
    )


Runner = Callable[[Sequence[str]], int]


def run_command(command: Sequence[str]) -> int:
    """Run a command with this environment, its output going to ours."""
    return subprocess.run(list(command), check=False, env=dict(os.environ)).returncode


def prepare_data(
    state: DataState,
    *,
    runner: Runner = run_command,
    scripts: Path = SCRIPTS_DIR,
    log: Callable[[str], None] = print,
) -> float:
    """Make the missing or stale training data; return the seconds it took.

    Raises:
        LocalTrainingError: If a script fails.
    """
    started = time.monotonic()
    for script in state.steps():
        log(f"Running scripts/{script} ...")
        code = runner([sys.executable, str(scripts / script)])
        if code != 0:
            raise LocalTrainingError(
                f"scripts/{script} failed (exit code {code}); its message is above"
            )
    return time.monotonic() - started


# --- Benchmark -----------------------------------------------------------------------


@dataclass(frozen=True)
class Timing:
    """One model's one-epoch benchmark and the full training it predicts.

    Attributes:
        model: ``detector``, ``bands`` or ``color``.
        config: The profile's config (with its real epoch cap).
        device: What trained: the GPU's name, or ``CPU``.
        total_seconds: The whole one-epoch run, from start to best weights.
        epoch_seconds: The epoch itself, training and validation.
        peak_gpu_memory_gib: The most GPU memory PyTorch held; None on the CPU.
        run_dir: The benchmark's run folder.
    """

    model: ModelName
    config: Any
    device: str
    total_seconds: float
    epoch_seconds: float
    peak_gpu_memory_gib: float | None
    run_dir: Path

    @property
    def setup_seconds(self) -> float:
        """Time outside the epoch: loading, the final validation, plots."""
        return max(self.total_seconds - self.epoch_seconds, 0.0)

    @property
    def estimated_seconds(self) -> float:
        """The longest full training can take: every epoch, no early stop."""
        return self.setup_seconds + int(self.config.epochs) * self.epoch_seconds

    def row(self, profile: str) -> dict[str, object]:
        """Return this timing as a row of ``benchmark_<profile>.csv``."""
        imgsz = self.config.imgsz
        peak = self.peak_gpu_memory_gib
        return {
            "profile": profile,
            "model": self.model,
            "device": self.device,
            "imgsz": imgsz,
            "batch": self.config.batch,
            "amp": str(bool(self.config.amp)).lower(),
            "workers": self.config.workers,
            "epochs": self.config.epochs,
            "patience": self.config.patience,
            "setup_seconds": f"{self.setup_seconds:.1f}",
            "epoch_seconds": f"{self.epoch_seconds:.1f}",
            "peak_gpu_memory_gib": "" if peak is None else f"{peak:.2f}",
            "estimated_hours": f"{self.estimated_seconds / 3600:.2f}",
            "run_id": f"{self.run_dir.parent.name}/{self.run_dir.name}",
        }


def last_epoch_seconds(results: Path) -> float:
    """Return the ``time`` of the last row of a run's ``results.csv``.

    Ultralytics and the color trainer both write the seconds since training
    started, at the end of each epoch.

    Raises:
        LocalTrainingError: If the file or the column is missing.
    """
    try:
        with results.open(encoding="utf-8", newline="") as file:
            rows = [
                {k.strip(): v for k, v in row.items()} for row in csv.DictReader(file)
            ]
        return float(rows[-1]["time"])
    except (OSError, IndexError, KeyError, ValueError) as error:
        raise LocalTrainingError(f"{results} has no epoch time: {error}") from error


def benchmark_config(model: ModelName, config: Any) -> Any:
    """Return the one-epoch version of a config.

    The detector keeps mosaic on for that epoch, as in most of its training:
    Ultralytics turns mosaic off for the last ``close_mosaic`` epochs, which
    with one epoch would be the only one.
    """
    if model == "detector":
        augment = dataclasses.replace(config.augment, close_mosaic=0)
        return dataclasses.replace(config, epochs=1, augment=augment)
    return dataclasses.replace(config, epochs=1)


Trainer = Callable[[ModelName, Any, Path, Path], Path]


def train_model(
    model: ModelName,
    config: Any,
    runs: Path,
    mlruns: Path,
    *,
    resume: Path | None = None,
    on_start: Callable[[Path], None] | None = None,
) -> Path:
    """Train one model with the given config; return its best weights.

    Args:
        model: ``detector``, ``bands`` or ``color``.
        config: Its checked config; when resuming, the run's own.
        runs: The folder of all runs.
        mlruns: The local MLflow store.
        resume: A run folder of this model to continue.
        on_start: Called with the run folder as soon as it exists.
    """
    if model == "detector":
        from ohmsight.train import detector

        return detector.train(
            config, runs=runs, mlruns=mlruns, resume=resume, on_start=on_start
        )
    if model == "bands":
        from ohmsight.train import bands

        return bands.train(
            config, runs=runs, mlruns=mlruns, resume=resume, on_start=on_start
        )
    from ohmsight.train import color

    return color.train(
        config, runs=runs, mlruns=mlruns, resume=resume, on_start=on_start
    )


class GpuMemory:
    """Peak GPU memory around a run, through PyTorch; nothing on the CPU."""

    def __init__(self, enabled: bool) -> None:
        """Watch the GPU only when ``enabled`` and PyTorch sees one."""
        self.torch: Any = None
        if enabled:
            try:
                import torch
            except ImportError:  # pragma: no cover - the gpu profile needs it
                return
            if bool(torch.cuda.is_available()):
                self.torch = torch

    def reset(self) -> None:
        """Start a new peak."""
        if self.torch is not None:
            self.torch.cuda.empty_cache()
            self.torch.cuda.reset_peak_memory_stats()

    def peak_gib(self) -> float | None:
        """Return the peak since ``reset``, in GiB; None without a GPU."""
        if self.torch is None:
            return None
        return float(self.torch.cuda.max_memory_reserved()) / 2**30


def benchmark(
    profile: Profile,
    models: Sequence[ModelName] = MODELS,
    *,
    runs: Path = RUNS_DIR / "benchmark",
    trainer: Trainer = train_model,
    memory: GpuMemory | None = None,
    log: Callable[[str], None] = print,
) -> list[Timing]:
    """Train each model for one epoch and time it.

    Args:
        profile: The checked profile.
        models: The models to time.
        runs: Where the benchmark runs go: ``<runs>/<profile>/<model>/<time>/``
            and an MLflow store of their own in ``<runs>/<profile>/mlruns/``.
        trainer: Trains a model (``train_model``); tests replace it.
        memory: Measures peak GPU memory; default on for the ``gpu`` profile.
        log: Where to print progress.

    Returns:
        One timing per model.
    """
    watch = memory if memory is not None else GpuMemory(profile.name == "gpu")
    folder = runs / profile.name
    timings = []
    for model in models:
        config = profile.config(model)
        log(f"\n=== Benchmark: {model}, profile {profile.name}, 1 epoch ===")
        watch.reset()
        started = time.monotonic()
        best = trainer(
            model, benchmark_config(model, config), folder, folder / "mlruns"
        )
        total = time.monotonic() - started
        run_dir = best.parent.parent
        record = _run_record(run_dir)
        timings.append(
            Timing(
                model=model,
                config=config,
                device=record,
                total_seconds=total,
                epoch_seconds=last_epoch_seconds(run_dir / "results.csv"),
                peak_gpu_memory_gib=watch.peak_gib(),
                run_dir=run_dir,
            )
        )
    return timings


def _run_record(run_dir: Path) -> str:
    """Return what a run trained on, from its ``run.json``."""
    try:
        record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        return str(record["hardware"]["device_description"])
    except (OSError, ValueError, KeyError, TypeError):
        return "unknown"


def write_benchmark(path: Path, profile: str, timings: Sequence[Timing]) -> None:
    """Write the timings as CSV: UTF-8, one header row, no index column.

    Rows of models not timed now (``--models``) are kept from the file.
    """
    rows = {str(timing.model): timing.row(profile) for timing in timings}
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                if row.get("model") in MODELS and row["model"] not in rows:
                    rows[row["model"]] = dict(row)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, BENCHMARK_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows[model] for model in MODELS if model in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(buffer.getvalue(), encoding="utf-8", newline="\n")


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def report(
    profile: str, timings: Sequence[Timing], data_seconds: float | None
) -> list[str]:
    """Return the console lines of the estimate, with the 12-hour verdict."""
    lines = [
        f"{'model':<9} {'device':<30} {'imgsz':>5} {'batch':>5} {'setup':>7}"
        f" {'epoch':>7} {'epochs':>6} {'at most':>8}  {'GPU memory':>10}",
    ]
    for t in timings:
        peak = (
            "" if t.peak_gpu_memory_gib is None else f"{t.peak_gpu_memory_gib:.2f} GiB"
        )
        lines.append(
            f"{t.model:<9} {t.device[:30]:<30} {t.config.imgsz:>5} {t.config.batch:>5}"
            f" {_duration(t.setup_seconds):>7} {_duration(t.epoch_seconds):>7}"
            f" {t.config.epochs:>6} {_duration(t.estimated_seconds):>8}  {peak:>10}"
        )
    total = sum(t.estimated_seconds for t in timings)
    if data_seconds:
        lines.append(f"Data preparation took {_duration(data_seconds)} (done now).")
    lines.append(
        f"Full training, profile {profile}: at most {total / 3600:.1f} hours"
        " (every epoch run; early stopping usually ends sooner)."
    )
    if total / 3600 > MAX_HOURS:
        lines.append(
            f"That is over {MAX_HOURS:.0f} hours: choose a smaller plan first"
            " (smaller images, fewer epochs, a smaller model, or the detector"
            " elsewhere); see docs/local_training.md."
        )
    else:
        lines.append(f"That is within {MAX_HOURS:.0f} hours.")
    return lines


# --- Training: make train-local ------------------------------------------------------

Stage = Literal["data", "detector", "bands", "color"]
STAGES: Final[tuple[Stage, ...]] = ("data", "detector", "bands", "color")
LOCAL_DIR: Final = RUNS_DIR / "local"
"""``<profile>/state.json`` and ``<profile>/logs/<stage>.log`` of ``run``."""
INTERRUPTED: Final = 130
"""The exit code of a run stopped with Ctrl+C, as shells give for SIGINT."""
GRACE_SECONDS: Final = 300.0
"""How long a stage may take to stop after Ctrl+C before it is killed."""
ANSI: Final = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
ES_CONTINUOUS: Final = 0x80000000
ES_SYSTEM_REQUIRED: Final = 0x00000001
"""Windows ``SetThreadExecutionState`` flags: keep the system out of sleep."""


StageTrainer = Callable[..., Path]
"""Trains one model, new or resumed, as ``train_model`` does; tests replace it."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _write_atomic(path: Path, text: str) -> None:
    """Write a file so that a stop never leaves half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def state_path(folder: Path) -> Path:
    """Return ``<folder>/state.json``: what ``run`` has done so far."""
    return folder / "state.json"


def log_path(folder: Path, stage: str) -> Path:
    """Return ``<folder>/logs/<stage>.log``."""
    return folder / "logs" / f"{stage}.log"


def read_state(path: Path) -> dict[str, Any]:
    """Return the state of every stage; all ``pending`` before the first run.

    Each stage has a ``status`` (``pending``, ``running``, ``done``,
    ``interrupted`` or ``failed``) and, once started, ``attempts``,
    ``started``, ``seconds`` (wall-clock, summed over attempts) and, for a
    model, its ``run_dir`` and ``best`` weights.

    Raises:
        LocalTrainingError: If the file is damaged.
    """
    stages: dict[str, dict[str, Any]] = {
        stage: {"status": "pending"} for stage in STAGES
    }
    if path.is_file():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))["stages"]
            for stage in STAGES:
                stages[stage].update(saved.get(stage, {}))
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise LocalTrainingError(
                f"{path} is damaged ({error!r}); delete it to start over (finished"
                " runs stay in their run folders)"
            ) from error
    return {"stages": stages}


def update_stage(path: Path, stage: Stage, **fields: object) -> dict[str, Any]:
    """Set fields of one stage in ``state.json``; return that stage's state."""
    state = read_state(path)
    record: dict[str, Any] = state["stages"][stage]
    record.update(fields)
    _write_atomic(path, json.dumps(state, indent=2) + "\n")
    return record


def clean_line(line: str) -> str:
    """Return a console line as a log keeps it.

    Colors go, and of a line redrawn with carriage returns (a progress bar)
    only its last state stays.
    """
    return ANSI.sub("", line).rstrip("\r").rsplit("\r", 1)[-1]


class LogTee:
    """Copies a stage's output to the console as it comes and to its log.

    The console gets the output unchanged; the log gets ``clean_line`` lines.
    """

    def __init__(self, console: TextIO, log: TextIO) -> None:
        """Write to ``console`` and ``log``."""
        self.console = console
        self.log = log
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.pending = ""
        self.lock = threading.Lock()

    def _console(self, text: str) -> None:
        encoding = getattr(self.console, "encoding", None) or "utf-8"
        self.console.write(text.encode(encoding, "replace").decode(encoding))
        self.console.flush()

    def write(self, chunk: bytes) -> None:
        """Pass on some bytes of output."""
        text = self.decoder.decode(chunk)
        with self.lock:
            self._console(text)
            *lines, self.pending = (self.pending + text).split("\n")
            for line in lines:
                self.log.write(clean_line(line) + "\n")
            self.log.flush()

    def note(self, line: str) -> None:
        """Add a line of our own, on a line of its own."""
        with self.lock:
            self._console("\n" + line + "\n")
            if self.pending:
                self.log.write(clean_line(self.pending) + "\n")
                self.pending = ""
            self.log.write(line + "\n")
            self.log.flush()

    def copy(self, descriptor: int) -> None:
        """Pass on everything read from a file descriptor until it closes.

        It keeps reading even if writing fails, so the stage never blocks on a
        full pipe.
        """
        while chunk := os.read(descriptor, 65536):
            try:
                self.write(chunk)
            except (OSError, ValueError):
                continue

    def close(self) -> None:
        """Write what is left of the last line."""
        rest = self.pending + self.decoder.decode(b"", final=True)
        if rest:
            self.log.write(clean_line(rest) + "\n")
        self.pending = ""
        self.log.flush()


def wait_for(
    process: "subprocess.Popen[bytes]",
    timeout: float | None = None,
    *,
    interval: float = 0.5,
) -> int:
    """Wait for a process in short steps, so Ctrl+C is noticed on Windows too.

    Returns:
        Its exit code.

    Raises:
        TimeoutError: If ``timeout`` seconds pass first.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        try:
            return process.wait(timeout=interval)
        except subprocess.TimeoutExpired:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"still running after {timeout} s") from None


Waiter = Callable[..., int]


def launch(
    command: Sequence[str],
    log: Path,
    *,
    console: TextIO | None = None,
    env: Mapping[str, str] | None = None,
    wait: Waiter = wait_for,
    grace: float = GRACE_SECONDS,
) -> int:
    """Run a stage's command, its output going to the console and to ``log``.

    On Ctrl+C the stage, which gets it too, has ``grace`` seconds to stop
    (a second Ctrl+C kills it at once).

    Returns:
        The command's exit code, or ``INTERRUPTED`` after Ctrl+C.
    """
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="\n") as log_file:
        tee = LogTee(console or sys.stdout, log_file)
        process = subprocess.Popen(
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=None if env is None else dict(env),
        )
        output = typing.cast(typing.IO[bytes], process.stdout)
        pump = threading.Thread(target=tee.copy, args=(output.fileno(),), daemon=True)
        pump.start()
        try:
            code = wait(process)
        except KeyboardInterrupt:
            code = INTERRUPTED
            tee.note(
                "Ctrl+C: the stage is stopping and keeps its last finished epoch"
                " (Ctrl+C again kills it now) ..."
            )
            try:
                wait(process, timeout=grace)
            except (KeyboardInterrupt, TimeoutError):
                process.kill()
                process.wait()
        pump.join(timeout=10)
        output.close()
        tee.close()
    return code


Launcher = Callable[[Stage, Path], int]


def stage_command(stage: Stage, profile: ProfileName) -> list[str]:
    """Return the command that runs one stage in a process of its own."""
    return [
        sys.executable,
        "-m",
        "ohmsight.train.local",
        "stage",
        stage,
        "--profile",
        profile,
    ]


def child_environment(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return the environment of a stage: unbuffered UTF-8 output, no installs."""
    base = dict(os.environ if env is None else env)
    return {
        **base,
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
        "YOLO_AUTOINSTALL": base.get("YOLO_AUTOINSTALL", "false"),
    }


def _plan(state: Mapping[str, Any]) -> str:
    parts = []
    for stage in STAGES:
        record = state["stages"][stage]
        status = str(record["status"])
        if status in ("running", "interrupted", "failed") and record.get("run_dir"):
            status += f", continues {display_path(Path(record['run_dir']))}"
        parts.append(f"{stage} ({status})")
    return "Stages: " + ", ".join(parts)


def summary(state: Mapping[str, Any], path: Path) -> list[str]:
    """Return the console lines that close a finished ``run``: times, next steps.

    Args:
        state: The state of the stages.
        path: The state file, which to delete to train again from the start.
    """
    lines, best = ["", "All stages are done:"], {}
    for stage in STAGES:
        record = state["stages"][stage]
        if record.get("best"):
            best[stage] = display_path(Path(record["best"]))
        lines.append(
            f"  {stage:<9} {_duration(float(record.get('seconds', 0.0))):>7}"
            + (f"  {best[stage]}" if stage in best else "")
        )
    weights = (
        " ".join(f'{model.upper()}="{best[model]}"' for model in MODELS)
        if all(model in best for model in MODELS)
        else "DETECTOR=... BANDS=... COLOR=... (each a run's weights/best.pt)"
    )
    return [
        *lines,
        "Next:",
        "  make csv",
        f"  make export-onnx {weights}",
        "  make parity",
        f"To train again from the start, delete {path}.",
    ]


def run_stages(
    profile: ProfileName,
    *,
    folder: Path,
    launcher: Launcher,
    log: Callable[[str], None] = print,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Run the stages not done yet, one after another, each in its own process.

    A stage that is done is skipped. A model stage that was stopped continues
    its run from the last saved epoch (``run_model_stage``).

    Args:
        profile: The profile, for the messages.
        folder: ``runs/local/<profile>/``: the state file and the logs.
        launcher: Runs a stage, given its log file; returns its exit code.
        log: Where progress lines go.
        clock: Seconds, for the stage times.

    Returns:
        0 when every stage is done, ``INTERRUPTED`` after Ctrl+C, 1 if a stage
        failed.
    """
    path = state_path(folder)
    state = read_state(path)
    log(_plan(state))
    for number, stage in enumerate(STAGES, start=1):
        record = state["stages"][stage]
        step = f"[{number}/{len(STAGES)}] {stage}"
        if record["status"] == "done":
            log(f"{step}: done already, skipped")
            continue
        attempt = int(record.get("attempts", 0)) + 1
        logfile = log_path(folder, stage)
        log("")
        log(f"=== {step}, profile {profile}, attempt {attempt} ===")
        log(f"Log: {logfile}")
        update_stage(
            path,
            stage,
            status="running",
            attempts=attempt,
            started=record.get("started") or _now(),
        )
        logfile.parent.mkdir(parents=True, exist_ok=True)
        with logfile.open("a", encoding="utf-8", newline="\n") as file:
            file.write(f"=== {stage}, profile {profile}, attempt {attempt}, {_now()}\n")
        began = clock()
        code = launcher(stage, logfile)
        seconds = round(float(record.get("seconds", 0.0)) + clock() - began, 1)
        if code == 0:
            state["stages"][stage] = update_stage(
                path, stage, status="done", seconds=seconds, finished=_now()
            )
            log(f"{step}: done in {_duration(seconds)}")
            continue
        status = "interrupted" if code == INTERRUPTED else "failed"
        update_stage(path, stage, status=status, seconds=seconds)
        if code == INTERRUPTED:
            log(
                f"\nStopped during {stage}. Run the same command again: it goes on"
                " from the last saved epoch."
            )
            return INTERRUPTED
        log(
            f"\n{stage} failed (exit code {code}). The end of {logfile} says why;"
            " fix it and run the same command again to go on."
        )
        return 1
    for line in summary(state, path):
        log(line)
    return 0


@contextmanager
def keep_awake(platform: str = sys.platform) -> Iterator[bool]:
    """Keep Windows out of sleep while the block runs; yield whether it could.

    The screen may still turn off. Closing the lid or choosing Sleep still
    sleeps: docs/local_training.md says how to stop that.
    """
    if platform != "win32":
        yield False
        return
    import ctypes

    kernel = ctypes.windll.kernel32  # type: ignore[attr-defined,unused-ignore]
    awake = bool(kernel.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
    try:
        yield awake
    finally:
        kernel.SetThreadExecutionState(ES_CONTINUOUS)


def resumable(model: ModelName, run_dir: Path) -> bool:
    """Whether a run folder has a checkpoint to go on from."""
    from ohmsight.train.color import RESUME_STATE
    from ohmsight.train.yolo import LAST_CHECKPOINT

    return (run_dir / (RESUME_STATE if model == "color" else LAST_CHECKPOINT)).is_file()


def run_data_stage(log: Callable[[str], None] = print) -> None:
    """Make the training data that is missing or stale.

    Raises:
        ConfigError: If ``configs/synth.yaml`` is bad.
        LocalTrainingError: If a script fails.
    """
    state = data_state()
    log(state.summary())
    if state.steps():
        seconds = prepare_data(state, log=log)
        log(f"Data made in {_duration(seconds)}.")
    else:
        log("Nothing to make.")


def run_model_stage(
    model: ModelName,
    profile: Profile,
    *,
    folder: Path,
    trainer: StageTrainer = train_model,
    runs: Path = RUNS_DIR,
    mlruns: Path = MLRUNS_DIR,
    log: Callable[[str], None] = print,
) -> Path:
    """Train one model with the profile, or go on with its stopped run.

    The run folder goes into ``state.json`` as soon as it exists. If the
    state names a run that saved an epoch, training continues it with its own
    config (``config.yaml`` in it); a run stopped before its first epoch
    ended is left and a new one starts.

    Returns:
        The best weights.
    """
    path = state_path(folder)
    previous = read_state(path)["stages"][model].get("run_dir")
    resume, config = None, profile.config(model)
    if previous and resumable(model, Path(previous)):
        resume = Path(previous)
        config = load_config(resume / "config.yaml", SCHEMAS[model])
    elif previous:
        log(
            f"{display_path(Path(previous))} stopped before its first epoch ended:"
            " starting a new run."
        )
    log(
        f"Settings: {config.model}, imgsz {config.imgsz}, batch {config.batch},"
        f" up to {config.epochs} epochs (patience {config.patience}), device"
        f" {config.device}, mixed precision {'on' if config.amp else 'off'}"
    )

    def started(run_dir: Path) -> None:
        update_stage(path, model, run_dir=str(run_dir))

    best = trainer(model, config, runs, mlruns, resume=resume, on_start=started)
    update_stage(path, model, best=str(best))
    log(f"Best weights: {display_path(best)}")
    return best


# --- Command line --------------------------------------------------------------------


def _profile_argument(parser: argparse.ArgumentParser, *, auto: bool = True) -> None:
    if auto:
        parser.add_argument(
            "--profile",
            choices=("auto", *PROFILES),
            default="auto",
            help="gpu, cpu, or auto: gpu if PyTorch sees a CUDA GPU",
        )
    else:
        parser.add_argument("--profile", choices=PROFILES, required=True)


def _benchmark_command(args: argparse.Namespace) -> int:
    try:
        name = machine_profile() if args.profile == "auto" else args.profile
        profile = load_profile(name)
        check_device(profile.name)
        print(WORKDIR.describe())
        state = data_state()
        print(state.summary())
        data_seconds = prepare_data(state) if state.steps() else None
        timings = benchmark(profile, args.models)
    except (ConfigError, TrainingError, FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    out = CSV_DIR / f"benchmark_{profile.name}.csv"
    write_benchmark(out, profile.name, timings)
    print()
    print("\n".join(report(profile.name, timings, data_seconds)))
    print(f"Saved: {display_path(out)}")
    return 0


def _run_command(args: argparse.Namespace) -> int:
    try:
        name = machine_profile() if args.profile == "auto" else args.profile
        profile = load_profile(name)
        check_device(profile.name)
    except (ConfigError, TrainingError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    folder = LOCAL_DIR / profile.name
    free = shutil.disk_usage(WORKDIR.path).free / 1e9
    print(WORKDIR.describe())
    print(f"Free space there: {free:.1f} GB. State and logs: {folder}")
    print("The test split is never used: models train on train and are chosen on val.")
    env = child_environment()

    def launcher(stage: Stage, log: Path) -> int:
        return launch(stage_command(stage, profile.name), log, env=env)

    with keep_awake() as awake:
        print(
            "Sleep is blocked while training runs (the screen may still turn off)."
            if awake
            else "Sleep is not blocked: keep the PC awake (docs/local_training.md)."
        )
        try:
            return run_stages(profile.name, folder=folder, launcher=launcher)
        except LocalTrainingError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("\nStopped. Run the same command again to go on.")
            return INTERRUPTED


def _stage_command(args: argparse.Namespace) -> int:
    try:
        if args.stage == "data":
            run_data_stage()
        else:
            profile = load_profile(args.profile)
            check_device(profile.name)
            model = MODELS[MODELS.index(args.stage)]
            run_model_stage(model, profile, folder=LOCAL_DIR / profile.name)
    except KeyboardInterrupt:
        print("Interrupted: the last finished epoch is saved.", file=sys.stderr)
        return INTERRUPTED
    except (ConfigError, TrainingError, FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run a local training command.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 on success; 1 if a config, the data or a training fails;
        ``INTERRUPTED`` (130) after Ctrl+C. Usage errors exit with 2.
    """
    parser = argparse.ArgumentParser(
        prog="python -m ohmsight.train.local",
        description="Train the three models on this machine.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser(
        "benchmark", help="time one epoch of each model and estimate the full run"
    )
    _profile_argument(bench)
    bench.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        default=list(MODELS),
        help="models to time",
    )
    run = commands.add_parser(
        "run",
        help="make the data, then train detector, bands and color; run it again"
        " after a stop to go on",
    )
    _profile_argument(run)
    stage = commands.add_parser("stage", help="run one stage (run does this)")
    stage.add_argument("stage", choices=STAGES)
    _profile_argument(stage, auto=False)
    args = parser.parse_args(argv)
    # Ultralytics may otherwise pip-install packages into the environment.
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    if args.command == "benchmark":
        return _benchmark_command(args)
    if args.command == "run":
        return _run_command(args)
    return _stage_command(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
