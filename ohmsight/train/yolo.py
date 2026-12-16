"""What every Ultralytics YOLO model of OhmSight trains with.

The resistor detector (``ohmsight.train.detector``) and the band localizer
(``ohmsight.train.bands``) are both Ultralytics YOLO11 models. They share:

- ``YoloConfig``: the model, seed, device, schedule and ``YoloAugment``, the
  color-safe augmentation settings, checked when a config is read;
- the image lists and ``data.yaml`` Ultralytics reads, with no test entry;
- ``train_yolo``: seed, device, run folder, MLflow run, training, best weights.

Ultralytics is AGPL-3.0 (see the README). Why it works this way:
docs/decisions/0015-resistor-detector.md and 0016-band-localizer.md.
"""

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal

import yaml

from ohmsight.paths import PRETRAINED_DIR as PRETRAINED_DIR
from ohmsight.train.augment import HUE_CAP
from ohmsight.train.common import (
    INSTALL_HINT,
    MLRUNS_DIR,
    REPO_ROOT,
    RUNS_DIR,
    Device,
    DevicePreference,
    make_run_dir,
    mlflow_run,
    seed_everything,
    select_device,
)

IMAGE_SUFFIXES: Final = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})

ULTRALYTICS_HUE_STEP: Final = 1 / 180
"""Ultralytics turns hue in whole OpenCV steps of 1/180 of the circle.

Its lookup table rounds ``hue + gain * 180`` down, so a gain of 0.01 (1.8
steps) can turn a hue down by 2 steps, 0.011 of the circle: beyond the
brief's cap. A gain of at most one step turns hue by at most one step,
0.0056."""

HSV_H_LIMIT: Final = min(HUE_CAP, ULTRALYTICS_HUE_STEP)
"""Largest ``hsv_h`` allowed: the hue actually applied stays within HUE_CAP."""

COLOR_RULES: Final[Mapping[str, float]] = MappingProxyType(
    {"bgr": 0.0, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0}
)
"""Ultralytics settings fixed by the project brief, never configurable: no
channel swap (``bgr``) and no image mixing (``mixup``, ``cutmix``,
``copy_paste``)."""


def _limits(low: float, high: float) -> Mapping[str, tuple[float, float]]:
    return MappingProxyType({"limits": (low, high)})


_SHARE: Final = _limits(0, 1)


class TrainingError(RuntimeError):
    """A YOLO model cannot be trained; the message says why."""


@dataclass(frozen=True)
class YoloAugment:
    """Ultralytics' augmentation settings, kept color-safe.

    The names and meanings are Ultralytics' own, so they map one to one.
    ``bgr``, ``mixup``, ``cutmix`` and ``copy_paste`` are always 0
    (``COLOR_RULES``).

    Attributes:
        hsv_h: Largest hue change, a share of the hue circle; at most
            ``HSV_H_LIMIT`` (1/180).
        hsv_s: Largest saturation change, as a factor 1 +- hsv_s.
        hsv_v: Largest brightness change, as a factor 1 +- hsv_v.
        degrees: Largest rotation, in degrees.
        translate: Largest shift, a share of the image size.
        scale: Largest zoom, as a factor 1 +- scale.
        shear: Largest shear, in degrees.
        perspective: Perspective distortion (Ultralytics' units; 0.001 is
            already strong).
        flipud: Chance of an upside-down flip.
        fliplr: Chance of a left-right flip.
        mosaic: Chance of a 4-image mosaic.
        close_mosaic: Epochs at the end trained without mosaic.
    """

    hsv_h: float = field(default=0.005, metadata=_limits(0, HSV_H_LIMIT))
    hsv_s: float = field(default=0.3, metadata=_SHARE)
    hsv_v: float = field(default=0.3, metadata=_SHARE)
    degrees: float = field(default=0.0, metadata=_limits(0, 180))
    translate: float = field(default=0.1, metadata=_SHARE)
    scale: float = field(default=0.5, metadata=_limits(0, 0.9))
    shear: float = field(default=0.0, metadata=_limits(0, 45))
    perspective: float = field(default=0.0, metadata=_limits(0, 0.001))
    flipud: float = field(default=0.5, metadata=_SHARE)
    fliplr: float = field(default=0.5, metadata=_SHARE)
    mosaic: float = field(default=1.0, metadata=_SHARE)
    close_mosaic: int = field(default=10, metadata=_limits(0, 1000))

    def __post_init__(self) -> None:
        """Check every setting against its limits.

        Raises:
            ValueError: If a setting is outside its limits; for ``hsv_h``,
                the message explains the hue cap.
        """
        if not 0 <= self.hsv_h <= HSV_H_LIMIT:
            raise ValueError(
                f"hsv_h is {self.hsv_h}, but at most {HSV_H_LIMIT:.4f} (1/180) keeps"
                f" the hue Ultralytics applies within the hue cap of {HUE_CAP}:"
                " it turns hue in whole steps of 1/180, rounding down"
            )
        for item in fields(self):
            low, high = item.metadata["limits"]
            value = getattr(self, item.name)
            if not low <= value <= high:
                raise ValueError(
                    f"{item.name} must lie within {low:g} to {high:g}, got {value}"
                )


@dataclass(frozen=True)
class YoloConfig:
    """The settings every YOLO model of OhmSight has.

    Attributes:
        model: ``yolo11n`` (small and fast, fine on a CPU) or ``yolo11s``
            (larger and more accurate; train it on a GPU).
        pretrained: Start from Ultralytics' COCO-pretrained weights,
            downloaded once to ``models/pretrained/``.
        seed: Seed of everything random.
        device: ``auto``, ``cpu``, ``cuda`` or ``mps``.
        epochs: Most epochs to train.
        patience: Early stopping: stop after this many epochs without a
            better val score.
        imgsz: Training image size in pixels (images are letterboxed).
        batch: Images per batch.
        workers: Data-loading worker processes.
        amp: Mixed precision (float16) on a CUDA GPU; never on the CPU,
            whatever this says (``uses_amp``).
        augment: Ultralytics' augmentation settings.
    """

    model: Literal["yolo11n", "yolo11s"] = "yolo11n"
    pretrained: bool = True
    seed: int = 0
    device: DevicePreference = "auto"
    epochs: int = 100
    patience: int = 20
    imgsz: int = 640
    batch: int = 16
    workers: int = 2
    amp: bool = True
    augment: YoloAugment = field(default_factory=YoloAugment)

    def __post_init__(self) -> None:
        """Check the numbers.

        Raises:
            ValueError: If a number is out of range.
        """
        checks = (
            ("seed", self.seed, 0, 2**32 - 1),
            ("epochs", self.epochs, 1, 10_000),
            ("patience", self.patience, 1, 10_000),
            ("imgsz", self.imgsz, 32, 4096),
            ("batch", self.batch, 1, 1024),
            ("workers", self.workers, 0, 64),
        )
        for name, value, low, high in checks:
            if not low <= value <= high:
                raise ValueError(f"{name} must be {low} to {high}, got {value}")
        if self.imgsz % 32:
            raise ValueError(f"imgsz must be a multiple of 32, got {self.imgsz}")


# --- Data ----------------------------------------------------------------------------


def image_index(images: Path) -> dict[str, Path]:
    """Map each image id (file name without suffix) to its file in a folder."""
    return {
        path.stem: path
        for path in sorted(images.iterdir())
        if path.suffix.lower() in IMAGE_SUFFIXES
    }


def label_path(image: Path) -> Path:
    """Return the YOLO label file of an image, as Ultralytics finds it."""
    return image.parent.parent / "labels" / f"{image.stem}.txt"


def is_negative(image: Path) -> bool:
    """Tell whether an image's label file has no box (or is missing)."""
    path = label_path(image)
    return not path.is_file() or not path.read_text(encoding="utf-8").strip()


def write_data_yaml(
    out: Path,
    train: Sequence[Path],
    val: Sequence[Path],
    names: Sequence[str],
    writer: str,
) -> Path:
    """Write the train and val image lists and ``data.yaml`` for Ultralytics.

    Args:
        out: The folder to write ``train.txt``, ``val.txt`` and ``data.yaml``.
        train: Train images.
        val: Val images.
        names: Class names, in class-number order.
        writer: The module writing it, for the file's header.

    Returns:
        The path of ``data.yaml``. It has no test entry, on purpose.
    """
    out.mkdir(parents=True, exist_ok=True)
    for name, paths in (("train", train), ("val", val)):
        text = "".join(f"{path.resolve().as_posix()}\n" for path in paths)
        (out / f"{name}.txt").write_text(text, encoding="utf-8")
    data = {
        "path": out.resolve().as_posix(),
        "train": "train.txt",
        "val": "val.txt",
        "names": dict(enumerate(names)),
    }
    header = (
        f"# Written by {writer} for this run. There is no test entry on\n"
        "# purpose: training never sees the test split.\n"
    )
    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        header + yaml.safe_dump(data, sort_keys=False), encoding="utf-8"
    )
    return data_yaml


# --- Ultralytics ----------------------------------------------------------------------


def disable_analytics() -> None:
    """Turn off Ultralytics' usage analytics, in this process only.

    By default Ultralytics sends anonymous usage events (versions, CPU, model
    and dataset names) to Google Analytics. OhmSight sends nothing it does
    not need to; the user's global Ultralytics settings are left unchanged.
    """
    from ultralytics.utils import events

    events.events.enabled = False


def uses_amp(amp: bool, device: Device) -> bool:
    """Tell whether to train in mixed precision: asked for, and on a CUDA GPU."""
    return amp and device.name.startswith("cuda")


def ultralytics_device(device: Device) -> str:
    """Return Ultralytics' name for a device: ``0`` for ``cuda:0``."""
    return device.name.removeprefix("cuda:")


def model_source(config: YoloConfig, weights_dir: Path = PRETRAINED_DIR) -> str:
    """Return what to build the YOLO model from.

    Pretrained weights are a path in ``weights_dir``: Ultralytics downloads
    the file there the first time. Without them, the model is built from
    Ultralytics' architecture file, with random weights.
    """
    if config.pretrained:
        return (weights_dir / f"{config.model}.pt").as_posix()
    return f"{config.model}.yaml"


def train_arguments(
    config: YoloConfig, data_yaml: Path, run_dir: Path, device: Device
) -> dict[str, Any]:
    """Map the config onto the arguments of Ultralytics' ``model.train``.

    Ultralytics writes into ``run_dir`` itself (``weights/best.pt``,
    ``results.csv`` and plots), beside the run's ``config.yaml``.
    """
    return {
        "data": data_yaml.as_posix(),
        "epochs": config.epochs,
        "patience": config.patience,
        "imgsz": config.imgsz,
        "batch": config.batch,
        "workers": config.workers,
        "device": ultralytics_device(device),
        "seed": config.seed,
        "deterministic": True,
        "amp": uses_amp(config.amp, device),
        "pretrained": config.pretrained,
        "project": run_dir.parent.resolve().as_posix(),
        "name": run_dir.name,
        "exist_ok": True,
        "plots": True,
        **dataclasses.asdict(config.augment),
        **COLOR_RULES,
    }


LAST_CHECKPOINT: Final = Path("weights") / "last.pt"
"""Where Ultralytics saves a run's latest state, after every epoch."""


def train_yolo(
    name: str,
    config: YoloConfig,
    write_data: Callable[[Path], tuple[Path, str]],
    *,
    runs: Path = RUNS_DIR,
    mlruns: Path = MLRUNS_DIR,
    weights_dir: Path = PRETRAINED_DIR,
    resume: Path | None = None,
    on_start: Callable[[Path], None] | None = None,
) -> Path:
    """Train a YOLO model and return the path of its best weights.

    Seeds everything, picks the device, makes ``runs/<name>/<UTC time>/``,
    writes the data lists into its ``data/`` with ``write_data``, then trains
    inside an MLflow run of experiment ``name``.

    With ``resume``, it continues that run folder from its ``weights/last.pt``
    instead: Ultralytics restores the epoch, the optimizer and the early
    stopping state, and keeps the run's own settings and data lists. A run
    whose training had finished (Ultralytics then marks ``last.pt`` as final)
    is not trained again.

    Args:
        name: The model's name: run folder and MLflow experiment.
        config: The checked config; when resuming, the run's own.
        write_data: Writes the data lists into the folder it is given and
            returns ``data.yaml`` and a one-line summary of the data.
        runs: The folder of all runs.
        mlruns: The local MLflow store.
        weights_dir: Where pretrained weights are kept.
        resume: A run folder of this model to continue.
        on_start: Called with the run folder as soon as it exists, so an
            interrupted run can be found again.

    Returns:
        ``<run folder>/weights/best.pt``.

    Raises:
        TrainingError: If Ultralytics is not installed, ``resume`` has no
            ``last.pt``, or training wrote no best weights. ``write_data`` may
            raise its own errors.
    """
    try:
        from ultralytics.models import YOLO
    except ImportError as error:
        raise TrainingError(f"Ultralytics is not installed; {INSTALL_HINT}") from error
    disable_analytics()
    seed_everything(config.seed)
    device = select_device(config.device)
    print(device.summary())
    if resume is None:
        run_dir = make_run_dir(name, config, root=runs, device=device)
        data_yaml, summary = write_data(run_dir / "data")
        print(summary)
        print(f"Run folder: {run_dir}")
        if on_start is not None:
            on_start(run_dir)
        model = YOLO(model_source(config, weights_dir))
        arguments = train_arguments(config, data_yaml, run_dir, device)
    else:
        run_dir, last = resume, resume / LAST_CHECKPOINT
        if not last.is_file():
            raise TrainingError(
                f"{last} not found: the run stopped before its first epoch ended,"
                " so there is nothing to resume"
            )
        print(f"Run folder: {run_dir} (resuming from {LAST_CHECKPOINT.as_posix()})")
        if on_start is not None:
            on_start(run_dir)
        model = YOLO(last.as_posix())
        checkpoint = getattr(model, "ckpt", None) or {}
        if checkpoint.get("epoch", -1) < 0 or checkpoint.get("optimizer") is None:
            print("Its training had finished already: nothing to resume.")
            return best_weights(run_dir)
        arguments = {
            "resume": True,
            "device": ultralytics_device(device),
            "workers": config.workers,
        }
    with mlflow_run(name, run_dir, config, root=mlruns):
        model.train(**arguments)
    return best_weights(run_dir)


def best_weights(run_dir: Path) -> Path:
    """Return ``<run folder>/weights/best.pt``.

    Raises:
        TrainingError: If it does not exist.
    """
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        raise TrainingError(f"training ended without best weights in {best}")
    return best


def display_path(path: Path) -> str:
    """Return ``path`` relative to the repository if it is inside it."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()
