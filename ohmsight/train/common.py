"""Shared training infrastructure: seeds, device, configs, run folders, MLflow.

Every training script starts the same way::

    config = load_config("color", ColorConfig)   # configs/color.yaml, checked
    seed_everything(config.seed)
    device = select_device(config.device)         # GPU if there is one, else CPU
    print(device.summary())
    run_dir = make_run_dir("color", config)       # runs/color/<UTC time>/
    with mlflow_run("color", run_dir, config):
        ...
        log_metrics({"val_accuracy": accuracy}, step=epoch)

This module imports without torch and MLflow (the ``train`` dependency
group, ``make setup-train``); only the functions that need them import them.
MLflow keeps its runs in a SQLite file, ``mlruns/mlflow.db``, with the
artifacts beside it in ``mlruns/artifacts/``: both local and git-ignored.
``runs/`` and ``mlruns/`` are in the working folder (``ohmsight.paths``),
the repository unless ``OHMSIGHT_WORKDIR`` says otherwise. Why:
docs/decisions/0014-training-infrastructure.md.
"""

import json
import os
import platform
import random
import re
import subprocess
import sys
import types
import typing
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import MISSING, dataclass, fields, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, TypeVar

import numpy as np
import yaml

# Re-exported: the trainers and scripts import these from here.
from ohmsight.paths import MLRUNS_DIR as MLRUNS_DIR
from ohmsight.paths import REPO_ROOT as REPO_ROOT
from ohmsight.paths import RUNS_DIR as RUNS_DIR

if TYPE_CHECKING:
    from _typeshed import DataclassInstance
    from mlflow import ActiveRun

CONFIG_DIR: Final = REPO_ROOT / "configs"

INSTALL_HINT: Final = "install the train dependency group with `make setup-train`"
TIMESTAMP: Final = "%Y%m%dT%H%M%SZ"
"""Format of a run folder's name: the UTC time it was made, as 20261214T021300Z."""

_NAME: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

DevicePreference = Literal["auto", "cpu", "cuda", "mps"]
"""``auto`` takes a CUDA GPU, else Apple's MPS, else the CPU."""

T = TypeVar("T", bound="DataclassInstance")


class ConfigError(ValueError):
    """A config file is missing, not YAML, or has a bad setting."""


# --- Seeds ----------------------------------------------------------------------------


def seed_everything(seed: int, *, deterministic: bool = True) -> np.random.Generator:
    """Seed Python, NumPy and (if installed) PyTorch, so a run can be repeated.

    Args:
        seed: The seed, 0 or more.
        deterministic: Also make PyTorch pick deterministic GPU algorithms.
            They can be slower; an operation without one only warns.

    Returns:
        A NumPy generator seeded with ``seed``, for code that takes one.
    """
    random.seed(seed)
    np.random.seed(seed % 2**32)  # the legacy global generator; some libraries use it
    try:
        import torch
    except ImportError:
        return np.random.default_rng(seed)
    torch.manual_seed(seed)  # seeds the CPU and every CUDA device
    if deterministic:
        # cuBLAS needs this to be deterministic on CUDA 10.2 and later.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    return np.random.default_rng(seed)


# --- Device ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Device:
    """The device to train on.

    Attributes:
        name: The PyTorch device name: ``cuda:0``, ``mps`` or ``cpu``.
        description: What it is, such as the GPU's name and memory.
        fallback_reason: Why the CPU was chosen when a GPU was wanted or
            looked for; None otherwise.
    """

    name: str
    description: str
    fallback_reason: str | None = None

    def summary(self) -> str:
        """Return one line for the console, with the reason for a fallback."""
        line = f"Device: {self.name} ({self.description})"
        if self.fallback_reason:
            line += f"; no GPU used: {self.fallback_reason}"
        return line


def _no_cuda_reason(torch: Any) -> str:
    if torch.version.cuda is None:
        return (
            "this PyTorch build has no CUDA support (on Windows, PyPI only has"
            " CPU builds; see docs/colab.md)"
        )
    return "no CUDA GPU was found"


def select_device(preference: DevicePreference = "auto") -> Device:
    """Choose the device, falling back to the CPU when no GPU is usable.

    Asking for ``cuda`` or ``mps`` without one does not fail: the CPU is
    chosen, and ``fallback_reason`` says why.

    Args:
        preference: ``auto``, ``cpu``, ``cuda`` or ``mps``.

    Returns:
        The device.

    Raises:
        ValueError: If ``preference`` is not one of the four.
    """
    if preference not in typing.get_args(DevicePreference):
        raise ValueError(
            f"device must be one of {', '.join(typing.get_args(DevicePreference))},"
            f" got {preference!r}"
        )
    cpu = "CPU"
    if preference == "cpu":
        return Device("cpu", cpu)
    try:
        import torch
    except ImportError:
        return Device("cpu", cpu, f"PyTorch is not installed; {INSTALL_HINT}")
    if preference in ("auto", "cuda") and bool(torch.cuda.is_available()):
        name = str(torch.cuda.get_device_name(0))
        memory = float(torch.cuda.get_device_properties(0).total_memory) / 2**30
        return Device("cuda:0", f"{name}, {memory:.1f} GiB")
    if preference in ("auto", "mps") and bool(torch.backends.mps.is_available()):
        return Device("mps", "Apple GPU (MPS)")
    if preference == "mps":
        return Device("cpu", cpu, "Apple's MPS is not available")
    return Device("cpu", cpu, _no_cuda_reason(torch))


def _windows_cpu_name() -> str | None:
    if sys.platform != "win32":
        return None
    import winreg

    key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
            value = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    except OSError:
        return None
    return str(value).strip() or None


def _linux_cpu_name(cpuinfo: Path = Path("/proc/cpuinfo")) -> str | None:
    try:
        text = cpuinfo.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "model name" and value.strip():
            return value.strip()
    return None


def cpu_name() -> str:
    """Return the CPU's model name, such as ``12th Gen Intel(R) Core(TM) i5-12450H``.

    Read from the Windows registry or Linux's ``/proc/cpuinfo``; otherwise
    Python's ``platform.processor()``.
    """
    return (
        _windows_cpu_name()
        or _linux_cpu_name()
        or platform.processor()
        or platform.machine()
        or "unknown CPU"
    )


def hardware(device: Device) -> dict[str, str]:
    """Describe the machine a run trains on, as ``run.json`` records it."""
    return {
        "device": device.name,
        "device_description": device.description,
        "cpu": cpu_name(),
        "os": platform.platform(terse=True),
    }


# --- Configs --------------------------------------------------------------------------


def _parse(where: str, kind: Any, value: object) -> object:
    """Check one setting against its type hint; return it in that type."""
    origin, args = typing.get_origin(kind), typing.get_args(kind)
    if isinstance(kind, type) and is_dataclass(kind):
        if not isinstance(value, Mapping):
            raise ConfigError(
                f"{where} must hold settings (name: value), got {value!r}"
            )
        return _build(kind, value, f"{where}.")
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        (inner,) = [arg for arg in args if arg is not type(None)]
        return _parse(where, inner, value)
    if origin is Literal:
        if value not in args:
            choices = ", ".join(str(arg) for arg in args)
            raise ConfigError(f"{where} must be one of {choices}, got {value!r}")
        return value
    if origin in (tuple, list):
        if not isinstance(value, list | tuple):
            raise ConfigError(f"{where} must be a list, got {value!r}")
        if origin is list or args[-1] is Ellipsis:
            return origin(
                _parse(f"{where}[{i}]", args[0], v) for i, v in enumerate(value)
            )
        if len(value) != len(args):
            raise ConfigError(f"{where} must be a list of {len(args)}, got {value!r}")
        return tuple(
            _parse(f"{where}[{i}]", arg, v)
            for i, (arg, v) in enumerate(zip(args, value, strict=True))
        )
    if kind is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where} must be true or false, got {value!r}")
        return value
    if kind is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where} must be a whole number, got {value!r}")
        return value
    if kind is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(f"{where} must be a number, got {value!r}")
        return float(value)
    if kind is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where} must be text, got {value!r}")
        return value
    raise TypeError(f"{where}: the config loader cannot read the type {kind!r}")


def _build(schema: type[T], data: Mapping[Any, object], prefix: str) -> T:
    hints = typing.get_type_hints(schema)
    known = [item.name for item in fields(schema)]
    unknown = [str(key) for key in data if key not in known]
    if unknown:
        raise ConfigError(
            f"unknown setting {prefix}{unknown[0]}; the settings are: "
            + ", ".join(known)
        )
    missing = [
        item.name
        for item in fields(schema)
        if item.name not in data
        and item.default is MISSING
        and item.default_factory is MISSING
    ]
    if missing:
        raise ConfigError(f"missing setting {prefix}{missing[0]}")
    values = {
        key: _parse(f"{prefix}{key}", hints[key], value) for key, value in data.items()
    }
    try:
        return schema(**values)
    except ValueError as error:  # the dataclass's own checks
        raise ConfigError(f"{prefix}{error}") from error


def from_mapping(schema: type[T], data: Mapping[str, object]) -> T:
    """Build a config dataclass from a mapping, such as a parsed YAML file.

    The dataclass's type hints say what each setting must be: ``bool``,
    ``int``, ``float`` (whole numbers are accepted), ``str``, a ``Literal``,
    a tuple or list of these (a YAML list), ``X | None``, or another config
    dataclass (a nested mapping). Settings left out keep their default; the
    dataclass's ``__post_init__`` may check values further.

    Args:
        schema: The config dataclass.
        data: Setting name to value.

    Returns:
        The checked config.

    Raises:
        ConfigError: If a setting is unknown, missing, of the wrong type, or
            refused by the dataclass.
    """
    return _build(schema, data, "")


def config_path(name_or_path: str | Path) -> Path:
    """Return ``configs/<name>.yaml`` for a bare name, else the path itself."""
    text = str(name_or_path)
    if _NAME.fullmatch(text) and not text.endswith((".yaml", ".yml")):
        return CONFIG_DIR / f"{text}.yaml"
    return Path(name_or_path)


def load_config(name_or_path: str | Path, schema: type[T]) -> T:
    """Read a YAML config and check it against a config dataclass.

    Args:
        name_or_path: A name such as ``augment`` for ``configs/augment.yaml``,
            or a path to a YAML file.
        schema: The config dataclass (see ``from_mapping``).

    Returns:
        The checked config.

    Raises:
        ConfigError: If the file is missing, is not YAML or has a bad
            setting. The message starts with the file's path.
    """
    path = config_path(name_or_path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigError(f"{path} not found") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from error
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path} must hold settings (name: value), got {data!r}")
    try:
        return from_mapping(schema, data)
    except ConfigError as error:
        raise ConfigError(f"{path}: {error}") from error


def _plain(value: object) -> object:
    """Turn configs into dicts and tuples into lists, so YAML can write them."""
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


def config_dict(config: "DataclassInstance | Mapping[str, object]") -> dict[str, Any]:
    """Return every setting of a config, defaults included, as plain values.

    Nested configs become nested dicts and tuples become lists, so the result
    can be written as YAML and read back with ``from_mapping``.
    """
    plain = _plain(config)
    assert isinstance(plain, dict)
    return plain


def flatten(settings: Mapping[str, object], prefix: str = "") -> dict[str, object]:
    """Flatten nested settings to ``outer.inner`` keys, as MLflow params need."""
    flat: dict[str, object] = {}
    for key, value in settings.items():
        if isinstance(value, Mapping):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


# --- Run folders ----------------------------------------------------------------------


@dataclass(frozen=True)
class GitState:
    """The code a run used.

    Attributes:
        commit: The full hash of the checked-out commit, or ``unknown``
            outside a git repository or without git.
        dirty: Whether files differ from that commit (changed or new, not
            ignored); None when the commit is unknown.
    """

    commit: str
    dirty: bool | None


def git_state(repo: Path = REPO_ROOT) -> GitState:
    """Return the commit checked out in ``repo``, and whether files changed."""

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *args],
                cwd=repo,
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:  # git is not installed
            return None
        return done.stdout if done.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    if commit is None:
        return GitState("unknown", None)
    status = git("status", "--porcelain")
    return GitState(commit.strip(), None if status is None else bool(status.strip()))


def make_run_dir(
    name: str,
    config: "DataclassInstance | Mapping[str, object]",
    *,
    root: Path = RUNS_DIR,
    now: datetime | None = None,
    repo: Path = REPO_ROOT,
    device: Device | None = None,
) -> Path:
    """Make ``<root>/<name>/<UTC time>/`` and record what the run uses.

    The folder gets ``config.yaml``, every setting of the run with defaults
    filled in (``load_config`` reads it back), and ``run.json``, with the run's
    name, the time and the git commit and whether files differed from it.
    Two runs started in the same second get ``-1``, ``-2``... after the time.

    Args:
        name: The run's name, such as ``detector``: letters, digits, ``.``,
            ``_`` and ``-``, starting with a letter or digit.
        config: The resolved config.
        root: The folder of all runs.
        now: The time to name the folder by; default the current time.
        repo: The git repository the code comes from.
        device: The device the run trains on; with it, ``run.json`` also
            records the hardware (``hardware``).

    Returns:
        The new folder.

    Raises:
        ValueError: If ``name`` is not a valid run name.
    """
    if not _NAME.fullmatch(name):
        raise ValueError(
            f"a run name may hold letters, digits, '.', '_' and '-', got {name!r}"
        )
    created = (now or datetime.now(UTC)).astimezone(UTC)
    stamp = created.strftime(TIMESTAMP)
    parent = root / name
    parent.mkdir(parents=True, exist_ok=True)
    run_dir, number = parent / stamp, 0
    while True:
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            number += 1
            run_dir = parent / f"{stamp}-{number}"
    settings = config_dict(config)
    header = "# Resolved config of this run: every setting, defaults included.\n"
    (run_dir / "config.yaml").write_text(
        header + yaml.safe_dump(settings, sort_keys=False), encoding="utf-8"
    )
    git = git_state(repo)
    record: dict[str, object] = {
        "name": name,
        "created": created.isoformat(timespec="seconds"),
        "git_commit": git.commit,
        "git_dirty": git.dirty,
    }
    if device is not None:
        record["hardware"] = hardware(device)
    (run_dir / "run.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    return run_dir


# --- MLflow ---------------------------------------------------------------------------


PARAM_PREFIX: Final = "config."
"""Prefix of the MLflow params ``mlflow_run`` logs from the config."""


def tracking_uri(root: Path = MLRUNS_DIR) -> str:
    """Return the MLflow tracking URI of the local store in ``root``."""
    return "sqlite:///" + (root.resolve() / "mlflow.db").as_posix()


@contextmanager
def mlflow_run(
    experiment: str,
    run_dir: Path,
    config: "DataclassInstance | Mapping[str, object]",
    *,
    root: Path = MLRUNS_DIR,
) -> Iterator["ActiveRun"]:
    """Start an MLflow run in the local store and log what the run uses.

    The run is named after ``run_dir`` and gets: every setting as a param
    named ``config.<setting>`` (nested ones as ``config.outer.inner``), the git
    commit from ``run.json`` as tags, and ``config.yaml`` and ``run.json``
    from ``run_dir`` as artifacts. A library that logs into the same run
    (Ultralytics does) keeps its own param names, which never clash. Inside the
    ``with`` block, log with ``log_metrics`` or MLflow's own functions. The
    run ends when the block ends, as failed if it raised.

    Args:
        experiment: The MLflow experiment, such as ``detector``; made if new.
        run_dir: The run's folder, from ``make_run_dir``.
        config: The run's resolved config.
        root: The local store: ``mlflow.db`` and ``artifacts/`` in it. View
            it with ``uv run mlflow ui --backend-store-uri <tracking_uri()>``.

    Yields:
        The active MLflow run.

    Raises:
        RuntimeError: If MLflow is not installed.
    """
    try:
        import mlflow
    except ImportError as error:
        raise RuntimeError(f"MLflow is not installed; {INSTALL_HINT}") from error
    root.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri(root))
    client = mlflow.MlflowClient()
    found = client.get_experiment_by_name(experiment)
    experiment_id = (
        found.experiment_id
        if found is not None
        else client.create_experiment(
            experiment, artifact_location=(root.resolve() / "artifacts").as_uri()
        )
    )
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    tags = {
        "git_commit": str(record["git_commit"]),
        "git_dirty": str(record["git_dirty"]),
        "run_dir": str(run_dir),
    }
    with mlflow.start_run(
        experiment_id=experiment_id, run_name=run_dir.name, tags=tags
    ) as run:
        mlflow.log_params(flatten(config_dict(config), PARAM_PREFIX))
        for record in ("config.yaml", "run.json"):
            mlflow.log_artifact(str(run_dir / record))
        yield run


def log_metrics(metrics: Mapping[str, float], step: int | None = None) -> None:
    """Log metrics to the active MLflow run (see ``mlflow_run``).

    Args:
        metrics: Metric name to value, such as ``{"val_loss": 0.21}``.
        step: The epoch or step the values belong to.
    """
    import mlflow

    mlflow.log_metrics({key: float(value) for key, value in metrics.items()}, step=step)
