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
them with ``scripts/eval_detector.py``. The training steps shared with the
band localizer are in ``ohmsight.train.yolo``. Ultralytics is AGPL-3.0 (see
the README). Why it works this way: docs/decisions/0015-resistor-detector.md.
"""

import argparse
import dataclasses
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from ohmsight.paths import DATA_DIR, SPLITS_DIR
from ohmsight.splits import FrozenSplitError, SyntheticSplitError, read_split
from ohmsight.train.common import (
    MLRUNS_DIR,
    RUNS_DIR,
    ConfigError,
    load_config,
)
from ohmsight.train.yolo import (
    PRETRAINED_DIR,
    TrainingError,
    YoloConfig,
    display_path,
    image_index,
    is_negative,
    train_yolo,
    write_data_yaml,
)

CLASS_NAMES: Final = ("resistor",)


class DetectorError(TrainingError):
    """The detector cannot be trained; the message says why."""


@dataclass(frozen=True)
class DetectorConfig(YoloConfig):
    """How to train the detector; ``configs/detector.yaml`` sets these.

    The model, seed, device, schedule and augmentation settings are those of
    ``YoloConfig``. Also:

    Attributes:
        synthetic: Add the synthetic images of ``data/synthetic/`` to train.
        exclude: Train images to leave out, by image id.
    """

    synthetic: bool = False
    exclude: tuple[str, ...] = ()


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
    splits: Path = SPLITS_DIR,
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
    data_yaml = write_data_yaml(
        out, train + extra, val, CLASS_NAMES, "ohmsight/train/detector.py"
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


def train(
    config: DetectorConfig,
    *,
    data: Path = DATA_DIR,
    splits: Path = SPLITS_DIR,
    runs: Path = RUNS_DIR,
    mlruns: Path = MLRUNS_DIR,
    weights_dir: Path = PRETRAINED_DIR,
    resume: Path | None = None,
    on_start: Callable[[Path], None] | None = None,
) -> Path:
    """Train the detector and return the path of its best weights.

    Args:
        config: The checked config.
        data: The folder with ``canonical/`` and ``synthetic/``.
        splits: The splits folder (in the repository: ``data/splits/``).
        runs: The folder of all runs.
        mlruns: The local MLflow store.
        weights_dir: Where pretrained weights are kept.
        resume: A detector run folder to continue (``train_yolo``).
        on_start: Called with the run folder as soon as it exists.

    Returns:
        ``<run folder>/weights/best.pt``.

    Raises:
        TrainingError: If Ultralytics is not installed, the data is not
            ready (``DetectorError``), or training wrote no best weights.
    """

    def write_data(out: Path) -> tuple[Path, str]:
        dataset = write_dataset(
            config,
            out,
            canonical=data / "canonical",
            splits=splits,
            synthetic=data / "synthetic",
        )
        return dataset.data_yaml, dataset.summary()

    return train_yolo(
        "detector",
        config,
        write_data,
        runs=runs,
        mlruns=mlruns,
        weights_dir=weights_dir,
        resume=resume,
        on_start=on_start,
    )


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
        TrainingError,
        FrozenSplitError,
        SyntheticSplitError,
        FileNotFoundError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"Best weights: {display_path(best)}")
    print(f"Evaluate them on val with: make eval-detector WEIGHTS={display_path(best)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
