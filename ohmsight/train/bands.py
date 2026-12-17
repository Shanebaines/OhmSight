"""Train the band localizer: Ultralytics YOLO11 finding bands on level crops.

The localizer sees one resistor at a time, cut out of the photo and turned
level by ``ohmsight.vision.crop``, and finds a box around each band (class
``band``). Its data:

- **Synthetic crops** (``data/derived/bands/synthetic/``, made by ``make
  band-crops``): each synthetic image's resistor cut out exactly as at
  inference, with the band boxes the renderer drew. Every tenth image is
  held out (``synthetic/holdout/``).
- **Labelled real crops** (``data/band_labels/``): real crops from ``make
  band-crops`` that you labelled (docs/band_labels.md). The real photos have
  no band boxes of their own. A labelled crop belongs to the split of its
  photo: train crops are added to train, val crops can be the val set, and
  test crops are only for ``scripts/eval_bands.py --split test``.

``make train-bands`` (``python -m ohmsight.train.bands``) trains on the
synthetic train crops plus the labelled real train crops, and validates on
the synthetic holdout (``val: synthetic``) until real val crops are labelled
(then ``val: real``). The best weights end up in
``runs/bands/<time>/weights/best.pt``; evaluate them with
``scripts/eval_bands.py``. Why it works this way:
docs/decisions/0016-band-localizer.md.
"""

import argparse
import dataclasses
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from ohmsight.paths import DATA_DIR
from ohmsight.paths import SPLITS_DIR as SPLITS_DIR
from ohmsight.splits import (
    SPLITS,
    FrozenSplitError,
    SyntheticSplitError,
    read_split,
)
from ohmsight.train.common import (
    MLRUNS_DIR,
    RUNS_DIR,
    ConfigError,
    load_config,
)
from ohmsight.train.yolo import (
    PRETRAINED_DIR,
    TrainingError,
    YoloAugment,
    YoloConfig,
    display_path,
    image_index,
    label_path,
    train_yolo,
    write_data_yaml,
)

DERIVED_DIR: Final = DATA_DIR / "derived" / "bands"
"""Made by ``make band-crops``; never edited by hand."""
LABELLED_DIR: Final = DATA_DIR / "band_labels"
"""Your labelled real crops: ``images/<crop id>.png`` and ``labels/<crop id>.txt``.
No script writes here."""
CLASS_NAMES: Final = ("band",)
HOLDOUT_EVERY: Final = 10
"""Synthetic image ``i`` is held out when ``i % HOLDOUT_EVERY`` is the last."""

_CROP_ID: Final = re.compile(r"(?P<image>.+)-r(?P<number>\d+)")


def crop_id(image_id: str, number: int) -> str:
    """Return the id of resistor ``number`` (from 0) of a photo, as in file names."""
    return f"{image_id}-r{number}"


def photo_of(crop: str) -> str:
    """Return the image id of the photo a crop id comes from.

    Raises:
        ValueError: If ``crop`` is not ``<image id>-r<number>``.
    """
    found = _CROP_ID.fullmatch(crop)
    if found is None:
        raise ValueError(f"{crop!r} is not a crop id like <image id>-r<number>")
    return found["image"]


def is_holdout(index: int) -> bool:
    """Tell whether synthetic image ``index`` is held out from training."""
    return index % HOLDOUT_EVERY == HOLDOUT_EVERY - 1


class BandsError(TrainingError):
    """The band localizer cannot be trained; the message says why."""


def _band_augment() -> YoloAugment:
    return YoloAugment(translate=0.05, scale=0.2, mosaic=0.0, close_mosaic=0)


@dataclass(frozen=True)
class BandsConfig(YoloConfig):
    """How to train the band localizer; ``configs/bands.yaml`` sets these.

    The model, seed, device, schedule and augmentation settings are those of
    ``YoloConfig``, with defaults for small level crops. Also:

    Attributes:
        val: ``synthetic`` validates on the synthetic holdout; ``real`` on
            your labelled val crops, once there are some.
    """

    imgsz: int = 320
    batch: int = 32
    augment: YoloAugment = field(default_factory=_band_augment)
    val: Literal["synthetic", "real"] = "synthetic"


@dataclass(frozen=True)
class LabelledCrops:
    """Your labelled real crops, by the split of their photo.

    Attributes:
        by_split: For ``train``, ``val`` and ``test``, the crop images.
    """

    by_split: dict[str, list[Path]]


def labelled_crops(
    labelled: Path = LABELLED_DIR, splits: Path = SPLITS_DIR
) -> LabelledCrops:
    """Find your labelled real crops and the split each belongs to.

    Args:
        labelled: The folder with ``images/`` and ``labels/``.
        splits: The splits folder; its frozen test list is checked first.

    Returns:
        The crops per split; empty lists if nothing is labelled yet.

    Raises:
        BandsError: If a crop has a bad name or no label file, or its photo
            is in no split.
    """
    split_of = {
        image_id: name for name in SPLITS for image_id in read_split(splits, name)
    }
    by_split: dict[str, list[Path]] = {name: [] for name in SPLITS}
    images = labelled / "images"
    for name, path in (image_index(images) if images.is_dir() else {}).items():
        try:
            photo = photo_of(name)
        except ValueError as error:
            raise BandsError(f"{path}: {error}") from error
        if not label_path(path).is_file():
            raise BandsError(
                f"{path} has no label file {label_path(path)}: every labelled crop"
                " needs its band boxes"
            )
        if photo not in split_of:
            raise BandsError(
                f"{path} comes from {photo}, which is in no split: crops must come"
                " from `make band-crops`"
            )
        by_split[split_of[photo]].append(path)
    return LabelledCrops(by_split)


@dataclass(frozen=True)
class BandsDataset:
    """The image lists written for Ultralytics.

    Attributes:
        data_yaml: The dataset file Ultralytics reads.
        synthetic_train: Synthetic crops in train.
        real_train: Labelled real crops in train.
        val: ``synthetic`` or ``real``.
        val_images: Crops in val.
        real_test: Labelled real test crops, not used here.
    """

    data_yaml: Path
    synthetic_train: int
    real_train: int
    val: str
    val_images: int
    real_test: int

    def summary(self) -> str:
        """Return the counts as one line for the console."""
        return (
            f"Train: {self.synthetic_train + self.real_train} crops"
            f" ({self.synthetic_train} synthetic, {self.real_train} real). Val:"
            f" {self.val_images} {self.val} crops. Test: not used"
            f" ({self.real_test} labelled real test crops wait for eval_bands)."
        )


def _images(folder: Path, what: str) -> list[Path]:
    found = list(image_index(folder).values()) if folder.is_dir() else []
    if not found:
        raise BandsError(
            f"{folder} has no {what}: run `make synthetic` and `make band-crops` first"
        )
    return found


def write_dataset(
    config: BandsConfig,
    out: Path,
    *,
    derived: Path = DERIVED_DIR,
    labelled: Path = LABELLED_DIR,
    splits: Path = SPLITS_DIR,
) -> BandsDataset:
    """Write the train and val image lists and ``data.yaml`` for Ultralytics.

    Args:
        config: The training config (``val``).
        out: The folder to write ``train.txt``, ``val.txt`` and ``data.yaml``.
        derived: The folder ``make band-crops`` writes.
        labelled: Your labelled real crops.
        splits: The splits folder.

    Returns:
        The counts of what was written.

    Raises:
        BandsError: If the synthetic crops are missing, or ``val: real`` is
            asked for but no val crop is labelled.
    """
    synthetic = _images(derived / "synthetic" / "train" / "images", "synthetic crops")
    real = labelled_crops(labelled, splits).by_split
    if config.val == "synthetic":
        val = _images(
            derived / "synthetic" / "holdout" / "images", "synthetic holdout crops"
        )
    else:
        val = real["val"]
        if not val:
            raise BandsError(
                f"val is real, but {labelled} has no labelled val crops yet: label"
                " some (docs/band_labels.md) or set val: synthetic"
            )
    data_yaml = write_data_yaml(
        out, synthetic + real["train"], val, CLASS_NAMES, "ohmsight/train/bands.py"
    )
    return BandsDataset(
        data_yaml=data_yaml,
        synthetic_train=len(synthetic),
        real_train=len(real["train"]),
        val=config.val,
        val_images=len(val),
        real_test=len(real["test"]),
    )


def train(
    config: BandsConfig,
    *,
    derived: Path = DERIVED_DIR,
    labelled: Path = LABELLED_DIR,
    splits: Path = SPLITS_DIR,
    runs: Path = RUNS_DIR,
    mlruns: Path = MLRUNS_DIR,
    weights_dir: Path = PRETRAINED_DIR,
    resume: Path | None = None,
    on_start: Callable[[Path], None] | None = None,
) -> Path:
    """Train the band localizer and return the path of its best weights.

    ``resume`` continues a band localizer run folder and ``on_start`` is
    called with the run folder as soon as it exists (``train_yolo``).

    Raises:
        TrainingError: If Ultralytics is not installed, the data is not
            ready (``BandsError``), or training wrote no best weights.
    """

    def write_data(out: Path) -> tuple[Path, str]:
        dataset = write_dataset(
            config, out, derived=derived, labelled=labelled, splits=splits
        )
        return dataset.data_yaml, dataset.summary()

    return train_yolo(
        "bands",
        config,
        write_data,
        runs=runs,
        mlruns=mlruns,
        weights_dir=weights_dir,
        resume=resume,
        on_start=on_start,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Train the band localizer from the command line.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 on success; 1 if the config or the data is bad or Ultralytics is
        missing. Usage errors exit with 2.
    """
    parser = argparse.ArgumentParser(
        prog="python -m ohmsight.train.bands",
        description="Train the band localizer (Ultralytics YOLO11) on level crops.",
    )
    parser.add_argument("--config", default="bands", help="config name or path")
    parser.add_argument("--epochs", type=int, help="override epochs (a smoke test: 1)")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), help="override device"
    )
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, BandsConfig)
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
        TrainingError,
        FrozenSplitError,
        SyntheticSplitError,
        FileNotFoundError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"Best weights: {display_path(best)}")
    print(f"Evaluate them with: make eval-bands WEIGHTS={display_path(best)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
