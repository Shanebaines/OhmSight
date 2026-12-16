"""Where OhmSight keeps its files: the repository and the working folder.

The repository holds the code, the configs, the committed split lists and the
small reports. The large, git-ignored working files live in the *working
folder* (the workdir), which may be on another drive:

- ``<workdir>/data/``: working copies of the datasets, synthetic and derived
  data, and your labelled band crops (``data/band_labels/``);
- ``<workdir>/runs/``: training runs (weights, logs, plots);
- ``<workdir>/mlruns/``: MLflow's local store;
- ``<workdir>/models/``: pretrained weights and the exported ONNX models.

Two folders of ``data/`` always stay in the repository, because git tracks
files in them: ``data/splits/`` (the split lists and the frozen test
checksum) and ``data/real_world/`` (its README and labels template; your
real-world test photos go beside them).

The working folder is the first of:

1. the ``OHMSIGHT_WORKDIR`` environment variable;
2. ``workdir:`` in ``configs/paths.yaml`` (the config key ``paths.workdir``);
3. the repository itself.

A relative path is taken from the repository folder. The working folder
must be the repository itself or a folder outside it: inside it, git would
see the files. This module imports nothing beyond the standard library
(PyYAML only to read ``configs/paths.yaml``). Why:
docs/decisions/0019-local-training.md.
"""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

ENV_VAR: Final = "OHMSIGHT_WORKDIR"
REPO_ROOT: Final = Path(__file__).resolve().parents[1]
PATHS_CONFIG: Final = REPO_ROOT / "configs" / "paths.yaml"
CONFIG_KEY: Final = "workdir"
DEFAULT_SOURCE: Final = "the repository (default)"


class PathsError(ValueError):
    """The working folder setting is bad; the message says why."""


@dataclass(frozen=True)
class Workdir:
    """The working folder and where its setting came from.

    Attributes:
        path: The folder, absolute. It may not exist yet.
        source: ``OHMSIGHT_WORKDIR``, ``configs/paths.yaml``, or
            ``the repository (default)``.
    """

    path: Path
    source: str

    def describe(self) -> str:
        """Return one line for the console."""
        return f"Working folder: {self.path} (from {self.source})"


def configured_workdir(config: Path = PATHS_CONFIG) -> str | None:
    """Return ``workdir:`` of the paths config, or None if it is unset.

    Args:
        config: The paths config, normally ``configs/paths.yaml``.

    Returns:
        The folder as written, or None when the file is missing or the
        setting is empty.

    Raises:
        PathsError: If the file is not YAML, has another setting, or the
            setting is not text.
    """
    if not config.is_file():
        return None
    try:
        import yaml
    except ImportError as error:  # pragma: no cover - PyYAML is in every group
        raise PathsError(f"reading {config} needs PyYAML: run `make setup`") from error
    try:
        data = yaml.safe_load(config.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise PathsError(f"{config} is not valid YAML: {error}") from error
    if data is None:
        return None
    if not isinstance(data, Mapping):
        raise PathsError(f"{config} must hold settings (name: value), got {data!r}")
    unknown = sorted(str(key) for key in data if key != CONFIG_KEY)
    if unknown:
        raise PathsError(
            f"{config}: unknown setting {unknown[0]}; the only one is workdir"
        )
    value = data.get(CONFIG_KEY)
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise PathsError(f"{config}: workdir must be a folder path, got {value!r}")
    return value


def resolve_workdir(
    env: Mapping[str, str] | None = None,
    config: Path = PATHS_CONFIG,
    repo: Path = REPO_ROOT,
    exists: Callable[[Path], bool] = Path.exists,
) -> Workdir:
    """Find the working folder: the environment, then the config, then the repo.

    Args:
        env: The environment variables; None means ``os.environ``.
        config: The paths config, normally ``configs/paths.yaml``.
        repo: The repository folder.
        exists: Tells whether a drive exists (``Path.exists``).

    Returns:
        The working folder and the source of its setting.

    Raises:
        PathsError: If the setting names a folder inside the repository (but
            not the repository itself), a drive that does not exist, or the
            config file is bad.
    """
    environ = os.environ if env is None else env
    raw, source = environ.get(ENV_VAR, "").strip(), ENV_VAR
    if not raw:
        raw, source = (configured_workdir(config) or "").strip(), "configs/paths.yaml"
    root = repo.resolve()
    if not raw:
        return Workdir(root, DEFAULT_SOURCE)
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = root / path
    if path.anchor and not exists(Path(path.anchor)):
        raise PathsError(f"{source} is {raw}, but {path.anchor} does not exist")
    path = path.resolve()
    if path != root and path.is_relative_to(root):
        raise PathsError(
            f"{source} is {raw}, a folder inside the repository, where git would see"
            " the files: leave it unset (the repository itself) or use a folder"
            " outside it, such as D:/ohmsight-work"
        )
    return Workdir(path, source)


WORKDIR: Final = resolve_workdir()
"""The working folder of this process, resolved once at import."""

DATA_DIR: Final = WORKDIR.path / "data"
RUNS_DIR: Final = WORKDIR.path / "runs"
MLRUNS_DIR: Final = WORKDIR.path / "mlruns"
MODELS_DIR: Final = WORKDIR.path / "models"
PRETRAINED_DIR: Final = MODELS_DIR / "pretrained"

SPLITS_DIR: Final = REPO_ROOT / "data" / "splits"
"""Committed: the split lists and the frozen test checksum. Never moved."""
REAL_WORLD_DIR: Final = REPO_ROOT / "data" / "real_world"
"""Committed README and labels template, with your test photos. Never moved."""
REPORTS_DIR: Final = REPO_ROOT / "reports"
"""Small, committed metric files and figures."""


def display_path(path: Path) -> str:
    """Return ``path`` relative to the repository if it is inside it."""
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    return resolved.as_posix()
