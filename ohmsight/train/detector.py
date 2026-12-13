"""Train the resistor detector: Ultralytics YOLO11 on the canonical detection data.

``make train-detector`` (``python -m ohmsight.train.detector``) does, in order:

1. Read and check ``configs/detector.yaml`` (``DetectorConfig``), seed
   everything, choose the device (a GPU if there is one, else the CPU).
2. Make the run folder ``runs/detector/<UTC time>/`` with the resolved config
   and git commit.
3. Write the image lists and ``data.yaml`` that Ultralytics reads, into the
   run folder's ``data/``. Train and val come from ``data/splits/``; the
   test split is left out entirely, so training never sees it. Train images
   labelled with no resistor (other components, such as capacitors) stay in
   as hard negatives. With ``synthetic: true``, ``data/synthetic/`` is added
   to train only.
4. Train YOLO11n or YOLO11s from Ultralytics' pretrained weights, with early
   stopping and color-safe augmentation, logging to MLflow.

The best weights end up in ``runs/detector/<time>/weights/best.pt``; evaluate
them with ``scripts/eval_detector.py``. Ultralytics is AGPL-3.0 (see the
README). Why it works this way: docs/decisions/0015-resistor-detector.md.
"""

import argparse
import dataclasses
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal

import yaml

from ohmsight.splits import FrozenSplitError, SyntheticSplitError, read_split
from ohmsight.train.augment import HUE_CAP
from ohmsight.train.common import (
    INSTALL_HINT,
    MLRUNS_DIR,
    REPO_ROOT,
    RUNS_DIR,
    ConfigError,
    Device,
    DevicePreference,
    load_config,
    make_run_dir,
    mlflow_run,
    seed_everything,
    select_device,
)

DATA_DIR: Final = REPO_ROOT / "data"
PRETRAINED_DIR: Final = REPO_ROOT / "models" / "pretrained"
CLASS_NAMES: Final = ("resistor",)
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


class DetectorError(RuntimeError):
    """The detector cannot be trained; the message says why."""


@dataclass(frozen=True)
class DetectorAugment:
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
class DetectorConfig:
    """How to train the detector; ``configs/detector.yaml`` sets these.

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
        synthetic: Add the synthetic images of ``data/synthetic/`` to train.
        exclude: Train images to leave out, by image id.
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
    synthetic: bool = False
    exclude: tuple[str, ...] = ()
    augment: DetectorAugment = field(default_factory=DetectorAugment)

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


@dataclass(frozen=True)
class Dataset:
    """The image lists written for Ultralytics.

    Attributes:
        data_yaml: The dataset file Ultralytics reads.
        train_images: Images in the train list, synthetic ones included.
        train_negatives: Train images with no resistor (hard negatives).
        synthetic_images: Synthetic images in the train list.
        excluded: Train images left out by the config.
        val_images: Images in the val list.
        val_negatives: Val images with no resistor.
    """

    data_yaml: Path
    train_images: int
    train_negatives: int
    synthetic_images: int
    excluded: int
    val_images: int
    val_negatives: int

    def summary(self) -> str:
        """Return the counts as one line for the console."""
        return (
            f"Train: {self.train_images} images ({self.train_negatives} without a"
            f" resistor, {self.synthetic_images} synthetic, {self.excluded}"
            f" excluded by the config). Val: {self.val_images} images"
            f" ({self.val_negatives} without a resistor). Test: not used."
        )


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


def split_images(
    ids: Sequence[str], index: Mapping[str, Path], split: str
) -> list[Path]:
    """Return the image file of each id.

    Raises:
        DetectorError: If an id has no image in the detection folder.
    """
    missing = [image_id for image_id in ids if image_id not in index]
    if missing:
        raise DetectorError(
            f"{len(missing)} {split} image(s) are not in the detection data, such"
            f" as {missing[0]}: run `make convert` and `make split` again"
        )
    return [index[image_id] for image_id in ids]


def write_dataset(
    config: DetectorConfig,
    out: Path,
    *,
    canonical: Path = DATA_DIR / "canonical",
    splits: Path = DATA_DIR / "splits",
    synthetic: Path = DATA_DIR / "synthetic",
) -> Dataset:
    """Write the train and val image lists and ``data.yaml`` for Ultralytics.

    Args:
        config: The training config (``exclude`` and ``synthetic``).
        out: The folder to write ``train.txt``, ``val.txt`` and ``data.yaml``.
        canonical: The canonical data folder, with ``detection/``.
        splits: The splits folder; its frozen test list is checked first.
        synthetic: The synthetic data folder, with ``detection/``.

    Returns:
        The counts of what was written.

    Raises:
        DetectorError: If an image is missing, an excluded id is not a train
            image, or synthetic images are asked for but there are none.
    """
    index = image_index(canonical / "detection" / "images")
    train_ids = read_split(splits, "train")
    unknown = sorted(set(config.exclude) - set(train_ids))
    if unknown:
        raise DetectorError(
            f"exclude names {unknown[0]}, which is not a train image: only train"
            " images may be left out, so val stays comparable"
        )
    train = split_images(
        [image_id for image_id in train_ids if image_id not in config.exclude],
        index,
        "train",
    )
    val = split_images(read_split(splits, "val"), index, "val")
    extra: list[Path] = []
    if config.synthetic:
        folder = synthetic / "detection" / "images"
        extra = list(image_index(folder).values()) if folder.is_dir() else []
        if not extra:
            raise DetectorError(
                f"synthetic is true, but {folder} has no images: run `make synthetic`"
                " first, or set synthetic: false"
            )
    out.mkdir(parents=True, exist_ok=True)
    for name, paths in (("train", train + extra), ("val", val)):
        text = "".join(f"{path.resolve().as_posix()}\n" for path in paths)
        (out / f"{name}.txt").write_text(text, encoding="utf-8")
    data = {
        "path": out.resolve().as_posix(),
        "train": "train.txt",
        "val": "val.txt",
        "names": dict(enumerate(CLASS_NAMES)),
    }
    header = (
        "# Written by ohmsight/train/detector.py for this run. There is no test\n"
        "# entry on purpose: training never sees the test split.\n"
    )
    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        header + yaml.safe_dump(data, sort_keys=False), encoding="utf-8"
    )
    return Dataset(
        data_yaml=data_yaml,
        train_images=len(train) + len(extra),
        train_negatives=sum(is_negative(path) for path in train + extra),
        synthetic_images=len(extra),
        excluded=len(config.exclude),
        val_images=len(val),
        val_negatives=sum(is_negative(path) for path in val),
    )


# --- Ultralytics ----------------------------------------------------------------------


def disable_analytics() -> None:
    """Turn off Ultralytics' usage analytics, in this process only.

    By default Ultralytics sends anonymous usage events (versions, CPU, model
    and dataset names) to Google Analytics. OhmSight sends nothing it does
    not need to; the user's global Ultralytics settings are left unchanged.
    """
    from ultralytics.utils import events

    events.events.enabled = False


def ultralytics_device(device: Device) -> str:
    """Return Ultralytics' name for a device: ``0`` for ``cuda:0``."""
    return device.name.removeprefix("cuda:")


def model_source(config: DetectorConfig, weights_dir: Path = PRETRAINED_DIR) -> str:
    """Return what to build the YOLO model from.

    Pretrained weights are a path in ``weights_dir``: Ultralytics downloads
    the file there the first time. Without them, the model is built from
    Ultralytics' architecture file, with random weights.
    """
    if config.pretrained:
        return (weights_dir / f"{config.model}.pt").as_posix()
    return f"{config.model}.yaml"


def train_arguments(
    config: DetectorConfig, data_yaml: Path, run_dir: Path, device: Device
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
        "pretrained": config.pretrained,
        "project": run_dir.parent.resolve().as_posix(),
        "name": run_dir.name,
        "exist_ok": True,
        "plots": True,
        **dataclasses.asdict(config.augment),
        **COLOR_RULES,
    }


def train(
    config: DetectorConfig,
    *,
    data: Path = DATA_DIR,
    runs: Path = RUNS_DIR,
    mlruns: Path = MLRUNS_DIR,
    weights_dir: Path = PRETRAINED_DIR,
) -> Path:
    """Train the detector and return the path of its best weights.

    Args:
        config: The checked config.
        data: The folder with ``canonical/``, ``splits/`` and ``synthetic/``.
        runs: The folder of all runs.
        mlruns: The local MLflow store.
        weights_dir: Where pretrained weights are kept.

    Returns:
        ``<run folder>/weights/best.pt``.

    Raises:
        DetectorError: If Ultralytics is not installed, the data is not
            ready, or training wrote no best weights.
    """
    try:
        from ultralytics.models import YOLO
    except ImportError as error:
        raise DetectorError(f"Ultralytics is not installed; {INSTALL_HINT}") from error
    disable_analytics()
    seed_everything(config.seed)
    device = select_device(config.device)
    print(device.summary())
    run_dir = make_run_dir("detector", config, root=runs)
    dataset = write_dataset(
        config,
        run_dir / "data",
        canonical=data / "canonical",
        splits=data / "splits",
        synthetic=data / "synthetic",
    )
    print(dataset.summary())
    print(f"Run folder: {run_dir}")
    model = YOLO(model_source(config, weights_dir))
    with mlflow_run("detector", run_dir, config, root=mlruns):
        model.train(**train_arguments(config, dataset.data_yaml, run_dir, device))
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        raise DetectorError(f"training ended without best weights in {best}")
    return best


def _display(path: Path) -> str:
    """Return ``path`` relative to the repository if it is inside it."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def main(argv: Sequence[str] | None = None) -> int:
    """Train the detector from the command line.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 on success; 1 if the config or the data is bad (the frozen test
        split changed, say) or Ultralytics is missing. Usage errors exit
        with 2.
    """
    parser = argparse.ArgumentParser(
        prog="python -m ohmsight.train.detector",
        description="Train the resistor detector (Ultralytics YOLO11).",
    )
    parser.add_argument("--config", default="detector", help="config name or path")
    parser.add_argument("--epochs", type=int, help="override epochs (a smoke test: 1)")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), help="override device"
    )
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, DetectorConfig)
        overrides: dict[str, Any] = {
            key: value
            for key, value in (("epochs", args.epochs), ("device", args.device))
            if value is not None
        }
        config = dataclasses.replace(config, **overrides)
        best = train(config)
    except (
        ConfigError,
        ValueError,
        DetectorError,
        FrozenSplitError,
        SyntheticSplitError,
        FileNotFoundError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"Best weights: {_display(best)}")
    print(f"Evaluate them on val with: make eval-detector WEIGHTS={_display(best)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
