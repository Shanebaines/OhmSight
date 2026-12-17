"""Train the CNN color classifier: one band crop in, 12 color scores out.

The classifier is a torchvision MobileNetV3-small (or EfficientNet-B0, by
``model:`` in ``configs/color.yaml``), started from ImageNet weights, with its
last layer replaced by one output per color of ``ohmsight.color.CLASSES``. It
sees 64 x 64 band crops (``ohmsight.color.crops``) made by
``make color-crops`` into ``data/derived/colors/``:

- **train**: the synthetic train crops, plus the real train crops whose
  colors you labelled (docs/band_labels.md);
- **val** (``val: synthetic``): the synthetic holdout, until real val crops
  have colors (then ``val: real``). Val chooses the best epoch and is the
  only data the temperature is fitted on.

Training follows the project's color rules: the color-safe augmentation of
``configs/augment.yaml`` (``ohmsight.train.augment``: hue moves by at most
0.01, no channel swaps), and no mixup. The loss is cross-entropy with label
smoothing and class weights (rare colors weigh more), the learning rate
follows a cosine curve to 0, and early stopping watches the val balanced
accuracy. ``white_balance: gray_world`` balances each crop by its photo's
gray-world gains (``ohmsight.color.whitebalance``) before anything else.

``make train-color`` (``python -m ohmsight.train.color``) writes
``runs/color/<time>/`` with ``weights/best.pt`` and
``weights/temperature.json``: the temperature fitted on val, with the
calibration error before and after. Why it works this way:
docs/decisions/0017-color-classifier.md.
"""

import argparse
import csv
import dataclasses
import io
import math
import os
import sys
import time
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt
import yaml
from PIL import Image

from ohmsight.color import CLASSES
from ohmsight.color.calibration import Calibration, calibrate
from ohmsight.color.crops import SIZE
from ohmsight.color.whitebalance import (
    NO_GAINS,
    Gains,
    WhiteBalance,
    apply_gains,
)
from ohmsight.decode.colors import Color
from ohmsight.eval.color import evaluate_colors
from ohmsight.paths import DATA_DIR
from ohmsight.train.augment import AugmentConfig, augment
from ohmsight.train.common import (
    INSTALL_HINT,
    MLRUNS_DIR,
    RUNS_DIR,
    ConfigError,
    DevicePreference,
    config_dict,
    load_config,
    log_metrics,
    make_run_dir,
    mlflow_run,
    seed_everything,
    select_device,
)
from ohmsight.train.yolo import PRETRAINED_DIR, TrainingError, display_path, uses_amp

FloatArray = npt.NDArray[np.float64]
UInt8Image = npt.NDArray[np.uint8]

DERIVED_DIR: Final = DATA_DIR / "derived" / "colors"
"""Made by ``make color-crops``; never edited by hand."""
ModelName = Literal["mobilenet_v3_small", "efficientnet_b0"]
MODELS: Final[tuple[ModelName, ...]] = typing.get_args(ModelName)
IMAGENET_MEAN: Final = (0.485, 0.456, 0.406)
IMAGENET_STD: Final = (0.229, 0.224, 0.225)
"""The ImageNet weights expect inputs normalized by these."""
CHECKPOINT_FORMAT: Final = "ohmsight-color-1"
RESULTS_COLUMNS: Final = (
    "epoch",
    "time",
    "lr",
    "train_loss",
    "val_loss",
    "val_accuracy",
    "val_balanced_accuracy",
)
RESUME_FORMAT: Final = "ohmsight-color-resume-1"
RESUME_STATE: Final = Path("weights") / "resume.pt"
"""The whole training state of a run, saved after every epoch."""


class ColorError(TrainingError):
    """The color classifier cannot be trained or loaded; the message says why."""


@dataclass(frozen=True)
class ColorConfig:
    """How to train the color classifier; ``configs/color.yaml`` sets these.

    Attributes:
        model: ``mobilenet_v3_small`` or ``efficientnet_b0``.
        pretrained: Start from torchvision's ImageNet weights, downloaded once
            to ``models/pretrained/``.
        seed: Seed of everything random.
        device: ``auto``, ``cpu``, ``cuda`` or ``mps``.
        epochs: Most epochs to train; the cosine schedule spans them all.
        patience: Early stopping: stop after this many epochs without a
            better val balanced accuracy.
        batch: Band crops per batch.
        workers: Data-loading worker processes.
        imgsz: Side of the input in pixels.
        lr: Peak learning rate (AdamW).
        weight_decay: AdamW weight decay.
        label_smoothing: Share of each label spread over the other colors.
        class_weights: Weigh each color by the inverse of its share of train.
        white_balance: ``none``, or ``gray_world`` by the photo's gains.
        val: ``synthetic`` (the holdout) or ``real`` (your labelled val crops).
        augment: The color-safe augmentation config, by name or path.
        amp: Mixed precision (float16) on a CUDA GPU; never on the CPU,
            whatever this says.
    """

    model: ModelName = "mobilenet_v3_small"
    pretrained: bool = True
    seed: int = 0
    device: DevicePreference = "auto"
    epochs: int = 60
    patience: int = 15
    batch: int = 128
    workers: int = 2
    imgsz: int = SIZE
    lr: float = 0.001
    weight_decay: float = 0.0001
    label_smoothing: float = 0.1
    class_weights: bool = True
    white_balance: WhiteBalance = "none"
    val: Literal["synthetic", "real"] = "synthetic"
    augment: str = "augment"
    amp: bool = False

    def __post_init__(self) -> None:
        """Check the numbers.

        Raises:
            ValueError: If a number is out of range.
        """
        checks: tuple[tuple[str, float, float, float], ...] = (
            ("seed", self.seed, 0, 2**32 - 1),
            ("epochs", self.epochs, 1, 10_000),
            ("patience", self.patience, 1, 10_000),
            ("batch", self.batch, 1, 4096),
            ("workers", self.workers, 0, 64),
            ("imgsz", self.imgsz, 32, 256),
            ("weight_decay", self.weight_decay, 0, 1),
            ("label_smoothing", self.label_smoothing, 0, 0.5),
        )
        for name, value, low, high in checks:
            if not low <= value <= high:
                raise ValueError(f"{name} must be {low:g} to {high:g}, got {value}")
        if not 0 < self.lr <= 1:
            raise ValueError(f"lr must be above 0 and at most 1, got {self.lr}")


# --- Data ----------------------------------------------------------------------------


@dataclass(frozen=True)
class BandRecord:
    """One band crop of ``data/derived/colors/``.

    Attributes:
        band_id: ``<crop id>-b<position>``.
        path: The crop image.
        source: ``synthetic`` or ``real``.
        split: ``train`` or ``holdout`` (synthetic); ``train``, ``val`` or
            ``test`` (real).
        color: The band's color.
        image_id: The photo it comes from.
        gains: The photo's gray-world gains.
    """

    band_id: str
    path: Path
    source: str
    split: str
    color: Color
    image_id: str
    gains: Gains

    @property
    def label(self) -> int:
        """The class number: the color's index in ``CLASSES``."""
        return CLASSES.index(self.color)


def read_bands(derived: Path = DERIVED_DIR) -> list[BandRecord]:
    """Read every band crop listed in ``manifest.csv``.

    Raises:
        ColorError: If there is no manifest, or a row is bad.
    """
    manifest = derived / "manifest.csv"
    if not manifest.is_file():
        raise ColorError(
            f"{manifest} not found: run `make synthetic`, `make band-crops` and"
            " `make color-crops` first"
        )
    with manifest.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    records = []
    for number, row in enumerate(rows, start=2):
        try:
            gains = tuple(float(g) for g in row["gains"].split())
            if len(gains) != 3:
                raise ValueError("gains must be three numbers")
            records.append(
                BandRecord(
                    band_id=row["band_id"],
                    path=derived / row["path"],
                    source=row["source"],
                    split=row["split"],
                    color=Color(row["color"]),
                    image_id=row["image_id"],
                    gains=(gains[0], gains[1], gains[2]),
                )
            )
        except (KeyError, ValueError, AttributeError) as error:
            raise ColorError(
                f"{manifest}, line {number}: {error}; run `make color-crops` again"
            ) from error
    return records


@dataclass(frozen=True)
class ColorData:
    """The band crops of one training run.

    Attributes:
        train: Train crops.
        val: Val crops.
        val_name: What val is, such as ``synthetic holdout``.
        real_test: Real test crops with colors, not used here.
    """

    train: list[BandRecord]
    val: list[BandRecord]
    val_name: str
    real_test: int

    def summary(self) -> str:
        """Return the counts as one line for the console."""
        synthetic = sum(record.source == "synthetic" for record in self.train)
        return (
            f"Train: {len(self.train)} band crops ({synthetic} synthetic,"
            f" {len(self.train) - synthetic} real). Val: {len(self.val)}"
            f" {self.val_name} crops. Test: not used ({self.real_test} real test"
            " crops wait for eval_color)."
        )


def split_bands(config: ColorConfig, records: Sequence[BandRecord]) -> ColorData:
    """Choose the train and val crops.

    Raises:
        ColorError: If there is no train crop, or no val crop for ``val``.
    """

    def chosen(source: str, split: str) -> list[BandRecord]:
        return [r for r in records if r.source == source and r.split == split]

    train = chosen("synthetic", "train") + chosen("real", "train")
    if not train:
        raise ColorError(
            "no train band crops: run `make synthetic`, `make band-crops` and"
            " `make color-crops` first"
        )
    if config.val == "synthetic":
        val, name = chosen("synthetic", "holdout"), "synthetic holdout"
    else:
        val, name = chosen("real", "val"), "real val"
    if not val:
        raise ColorError(
            f"no {name} band crops: "
            + (
                "label the colors of some real val crops (docs/band_labels.md)"
                " and run `make color-crops`, or set val: synthetic"
                if config.val == "real"
                else "run `make band-crops` and `make color-crops` again"
            )
        )
    return ColorData(train, val, name, len(chosen("real", "test")))


def class_weights(labels: Sequence[int], classes: int = len(CLASSES)) -> FloatArray:
    """Weigh each class by the inverse of its count ("balanced" weights).

    Class ``c`` with ``n_c`` of the ``n`` labels gets ``n / (k * n_c)``, ``k``
    being the number of classes present, so the mean weight over the labels
    is 1. A class with no label gets 0 (it never appears in the loss).
    """
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=classes)
    present = int(np.count_nonzero(counts))
    weights = np.zeros(classes, dtype=np.float64)
    seen = counts > 0
    weights[seen] = counts.sum() / (present * counts[seen])
    return weights


def load_band(
    record: BandRecord, white_balance: WhiteBalance, size: int = SIZE
) -> UInt8Image:
    """Read one band crop as RGB uint8, at ``size``, white-balanced if asked.

    Raises:
        FileNotFoundError: If the crop is missing.
    """
    with Image.open(record.path) as opened:
        image = opened.convert("RGB")
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BICUBIC)
    gains = record.gains if white_balance == "gray_world" else NO_GAINS
    return apply_gains(np.asarray(image), gains)


def to_input(image: UInt8Image) -> npt.NDArray[np.float32]:
    """Turn an RGB uint8 image into the network's input: CHW, ImageNet-normalized."""
    scaled = image.astype(np.float32) / 255.0
    normalized = (scaled - np.array(IMAGENET_MEAN, np.float32)) / np.array(
        IMAGENET_STD, np.float32
    )
    return np.ascontiguousarray(normalized.transpose(2, 0, 1))


class BandDataset:
    """Band crops as network inputs, for a PyTorch DataLoader.

    Item ``i`` is ``(input, label)``. With ``augment``, every item is
    augmented with a generator seeded by ``(seed, epoch, i)``: set ``epoch``
    before each epoch, and the same run draws the same augmentations, with
    any number of workers.
    """

    def __init__(
        self,
        records: Sequence[BandRecord],
        *,
        white_balance: WhiteBalance,
        size: int = SIZE,
        augment: AugmentConfig | None = None,
        seed: int = 0,
    ) -> None:
        """Keep the records and the settings."""
        self.records = list(records)
        self.white_balance = white_balance
        self.size = size
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        """Return the number of band crops."""
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[npt.NDArray[np.float32], int]:
        """Return the input and label of band crop ``index``."""
        record = self.records[index]
        image = load_band(record, self.white_balance, self.size)
        if self.augment is not None:
            rng = np.random.default_rng([self.seed, self.epoch, index])
            image = augment(image, self.augment, rng)
        return to_input(image), record.label


# --- The network ---------------------------------------------------------------------


def _torch() -> Any:
    try:
        import torch
    except ImportError as error:
        raise ColorError(f"PyTorch is not installed; {INSTALL_HINT}") from error
    return torch


def build_model(
    name: ModelName, *, pretrained: bool, weights_dir: Path = PRETRAINED_DIR
) -> Any:
    """Build the network with one output per color.

    Args:
        name: ``mobilenet_v3_small`` or ``efficientnet_b0``.
        pretrained: Load torchvision's ImageNet weights first, downloaded once
            into ``weights_dir`` (not PyTorch's cache in your home folder).
        weights_dir: Where pretrained weights are kept.

    Returns:
        The ``torch.nn.Module``.

    Raises:
        ColorError: If torchvision is not installed or ``name`` is unknown.
    """
    torch = _torch()
    try:
        from torchvision import models
    except ImportError as error:
        raise ColorError(f"torchvision is not installed; {INSTALL_HINT}") from error
    if name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small()
        weights: Any = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        head = 3
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        head = 1
    else:
        raise ColorError(f"model must be one of {', '.join(MODELS)}, got {name!r}")
    if pretrained:
        weights_dir.mkdir(parents=True, exist_ok=True)
        model.load_state_dict(
            weights.get_state_dict(
                model_dir=str(weights_dir), progress=False, check_hash=True
            )
        )
    features = model.classifier[head].in_features
    model.classifier[head] = torch.nn.Linear(features, len(CLASSES))
    return model


def cosine_factor(step: int, total: int) -> float:
    """Learning-rate factor at ``step`` of ``total``: from 1 down to 0 on a cosine."""
    if total <= 0:
        return 1.0
    return 0.5 * (1 + math.cos(math.pi * min(step, total) / total))


def optimizer_step(scaler: Any, optimizer: Any, scheduler: Any) -> bool:
    """Take one optimizer step through the gradient scaler; then move the schedule.

    In mixed precision the scaler skips a step whose gradients overflowed,
    and lowers its scale; the learning-rate schedule then waits too, so it
    moves only with steps taken. Without mixed precision every step is taken.

    Returns:
        Whether the step was taken.
    """
    scale = float(scaler.get_scale())
    scaler.step(optimizer)
    scaler.update()
    taken = float(scaler.get_scale()) >= scale
    if taken:
        scheduler.step()
    return taken


def predict_logits(model: Any, batches: Any, device: str) -> FloatArray:
    """Run the network over batches of ``(inputs, labels)``; return the logits."""
    torch = _torch()
    model.eval()
    outputs = []
    with torch.no_grad():
        for inputs, _ in batches:
            outputs.append(model(inputs.to(device)).float().cpu().numpy())
    return np.concatenate(outputs).astype(np.float64)


def save_checkpoint(path: Path, model: Any, config: ColorConfig, epoch: int) -> None:
    """Save the weights with what loading them needs."""
    torch = _torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "model": config.model,
            "classes": [str(color) for color in CLASSES],
            "imgsz": config.imgsz,
            "white_balance": config.white_balance,
            "epoch": epoch,
            "state_dict": model.state_dict(),
        },
        path,
    )


@dataclass(frozen=True)
class ColorClassifier:
    """A trained color classifier, for evaluation and inference.

    Attributes:
        model: The network, in evaluation mode.
        model_name: ``mobilenet_v3_small`` or ``efficientnet_b0``.
        white_balance: The setting it was trained with; its inputs must be
            balanced the same way (``load_band`` does).
        imgsz: Input side in pixels.
        device: The PyTorch device it runs on.
        calibration: The temperature fitted on val, if ``temperature.json``
            is next to the weights.
        epoch: The epoch the weights are from.
    """

    model: Any
    model_name: ModelName
    white_balance: WhiteBalance
    imgsz: int
    device: str
    calibration: Calibration | None
    epoch: int

    def logits(self, images: Sequence[UInt8Image], batch: int = 256) -> FloatArray:
        """Return the logits of band crops, shape (n, 12), in ``CLASSES`` order.

        Args:
            images: RGB uint8 band crops of ``imgsz`` x ``imgsz``, balanced as
                ``white_balance`` says.
            batch: Crops per forward pass.
        """
        torch = _torch()
        if not images:
            return np.zeros((0, len(CLASSES)), dtype=np.float64)
        outputs = []
        with torch.no_grad():
            for start in range(0, len(images), batch):
                inputs = np.stack(
                    [to_input(image) for image in images[start : start + batch]]
                )
                tensor = torch.from_numpy(inputs).to(self.device)
                outputs.append(self.model(tensor).float().cpu().numpy())
        return np.concatenate(outputs).astype(np.float64)


def load_classifier(weights: Path, device: str = "cpu") -> ColorClassifier:
    """Load ``best.pt`` (and ``temperature.json`` beside it) for prediction.

    Raises:
        ColorError: If PyTorch is missing, or the file is not a color
            classifier checkpoint.
        FileNotFoundError: If the weights are missing.
    """
    torch = _torch()
    if not weights.is_file():
        raise FileNotFoundError(f"weights not found: {weights}")
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("format") != CHECKPOINT_FORMAT
    ):
        raise ColorError(f"{weights} is not a color classifier checkpoint")
    if checkpoint["classes"] != [str(color) for color in CLASSES]:
        raise ColorError(f"{weights} was trained on other classes")
    model = build_model(checkpoint["model"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    temperature = weights.parent / "temperature.json"
    return ColorClassifier(
        model=model,
        model_name=checkpoint["model"],
        white_balance=checkpoint["white_balance"],
        imgsz=int(checkpoint["imgsz"]),
        device=device,
        calibration=Calibration.load(temperature) if temperature.is_file() else None,
        epoch=int(checkpoint["epoch"]),
    )


# --- Training ------------------------------------------------------------------------


def _write_results(path: Path, rows: Sequence[dict[str, float]]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, RESULTS_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(buffer.getvalue(), encoding="utf-8")


def rng_state(torch: Any, *, cuda: bool) -> dict[str, Any]:
    """Return PyTorch's random states: the CPU's, and every GPU's if ``cuda``."""
    return {
        "cpu": torch.get_rng_state(),
        "cuda": list(torch.cuda.get_rng_state_all()) if cuda else [],
    }


def restore_rng_state(torch: Any, state: Mapping[str, Any]) -> None:
    """Put back random states saved by ``rng_state``."""
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_training_state(path: Path, state: Mapping[str, Any]) -> None:
    """Save the training state so that a stop never leaves half a file.

    It is written next to ``path`` first, then renamed over it.
    """
    torch = _torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    torch.save(dict(state), partial)
    os.replace(partial, path)


def load_training_state(path: Path) -> dict[str, Any]:
    """Load a training state saved by ``train`` into ``weights/resume.pt``.

    Raises:
        ColorError: If it is missing or is not a color training state.
    """
    torch = _torch()
    if not path.is_file():
        raise ColorError(
            f"{path} not found: the run stopped before its first epoch ended,"
            " so there is nothing to resume"
        )
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != RESUME_FORMAT:
        raise ColorError(f"{path} is not a color training state")
    return state


def train(
    config: ColorConfig,
    *,
    derived: Path = DERIVED_DIR,
    runs: Path = RUNS_DIR,
    mlruns: Path = MLRUNS_DIR,
    weights_dir: Path = PRETRAINED_DIR,
    log: Callable[[str], None] = print,
    resume: Path | None = None,
    on_start: Callable[[Path], None] | None = None,
) -> Path:
    """Train the color classifier, fit its temperature, return its best weights.

    After every epoch the whole training state (weights, optimizer, schedule,
    gradient scaler, shuffle order, random states, history and early-stopping
    state) goes to ``weights/resume.pt``. With ``resume``, training continues
    that run folder from there: the epoch a stop cut short is trained again,
    the same way, and the ``time`` column goes on from where it was. A run
    that had finished is not trained again.

    Args:
        config: The checked config; when resuming, the run's own.
        derived: The band crops (``make color-crops``).
        runs: The folder of all runs.
        mlruns: The local MLflow store.
        weights_dir: Where pretrained weights are kept.
        log: Where progress lines go.
        resume: A color run folder to continue.
        on_start: Called with the run folder as soon as it exists, so an
            interrupted run can be found again.

    Raises:
        ColorError: If PyTorch is missing, the band crops are not ready, or
            ``resume`` has no training state.
        ConfigError: If the augmentation config is bad.
    """
    torch = _torch()
    data_loader = torch.utils.data.DataLoader

    state = None if resume is None else load_training_state(resume / RESUME_STATE)
    augment_settings = load_config(
        config.augment if resume is None else resume / "augment.yaml", AugmentConfig
    )
    data = split_bands(config, read_bands(derived))
    seed_everything(config.seed)
    device = select_device(config.device)
    log(device.summary())
    log(data.summary())
    if resume is None:
        run_dir = make_run_dir("color", config, root=runs, device=device)
        (run_dir / "augment.yaml").write_text(
            f"# The color-safe augmentation of this run (from {config.augment}).\n"
            + yaml.safe_dump(dataclasses.asdict(augment_settings), sort_keys=False),
            encoding="utf-8",
        )
        log(f"Run folder: {run_dir}")
    else:
        run_dir = resume
        log(f"Run folder: {run_dir} (resuming from {RESUME_STATE.as_posix()})")
    if on_start is not None:
        on_start(run_dir)
    weights = run_dir / "weights"
    best_path = weights / "best.pt"
    if state is not None and state["finished"]:
        log("Its training had finished already: nothing to resume.")
        return best_path

    model = build_model(
        config.model, pretrained=config.pretrained, weights_dir=weights_dir
    ).to(device.name)
    labels = [record.label for record in data.train]
    loss_weights = (
        torch.tensor(class_weights(labels), dtype=torch.float32, device=device.name)
        if config.class_weights
        else None
    )
    loss_function = torch.nn.CrossEntropyLoss(
        weight=loss_weights, label_smoothing=config.label_smoothing
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    steps = config.epochs * math.ceil(len(data.train) / config.batch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: cosine_factor(step, steps)
    )
    train_set = BandDataset(
        data.train,
        white_balance=config.white_balance,
        size=config.imgsz,
        augment=augment_settings,
        seed=config.seed,
    )
    val_set = BandDataset(
        data.val, white_balance=config.white_balance, size=config.imgsz
    )
    shuffle = torch.Generator().manual_seed(config.seed)
    train_batches = data_loader(
        train_set,
        batch_size=config.batch,
        shuffle=True,
        num_workers=config.workers,
        generator=shuffle,
    )
    val_batches = data_loader(
        val_set, batch_size=config.batch, shuffle=False, num_workers=config.workers
    )
    val_labels = np.array([record.label for record in data.val])
    amp = uses_amp(config.amp, device)
    cuda = device.name.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    autocast_device = "cuda" if amp else "cpu"
    tracked = {**config_dict(config), "augment_settings": config_dict(augment_settings)}
    history: list[dict[str, float]] = []
    best_score, best_epoch, done, elapsed, stopped = -1.0, 0, 0, 0.0, False
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        shuffle.set_state(state["shuffle"])
        restore_rng_state(torch, state["rng"])
        history = [dict(row) for row in state["history"]]
        best_score, best_epoch = float(state["best_score"]), int(state["best_epoch"])
        done, elapsed = int(state["epoch"]), float(state["elapsed"])
        stopped = bool(state["stopped"])

    def training_state(epoch: int, *, finished: bool = False) -> dict[str, Any]:
        return {
            "format": RESUME_FORMAT,
            "epoch": epoch,
            "elapsed": elapsed,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "stopped": stopped,
            "finished": finished,
            "history": history,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "shuffle": shuffle.get_state(),
            "rng": rng_state(torch, cuda=cuda),
        }

    with mlflow_run("color", run_dir, tracked, root=mlruns):
        started = time.monotonic() - elapsed
        for epoch in range(done + 1, config.epochs + 1):
            if stopped:
                break
            train_set.epoch = epoch
            model.train()
            total, seen = 0.0, 0
            lr = float(optimizer.param_groups[0]["lr"])
            for inputs, targets in train_batches:
                inputs, targets = inputs.to(device.name), targets.to(device.name)
                optimizer.zero_grad()
                with torch.autocast(autocast_device, torch.float16, enabled=amp):
                    loss = loss_function(model(inputs), targets)
                scaler.scale(loss).backward()
                optimizer_step(scaler, optimizer, scheduler)
                total += float(loss.item()) * len(targets)
                seen += len(targets)
            metrics = evaluate_colors(
                predict_logits(model, val_batches, device.name), val_labels
            )
            elapsed = time.monotonic() - started
            row = {
                "epoch": epoch,
                "time": round(elapsed, 3),
                "lr": lr,
                "train_loss": total / seen,
                "val_loss": metrics.nll,
                "val_accuracy": metrics.accuracy,
                "val_balanced_accuracy": metrics.balanced_accuracy,
            }
            history.append(row)
            _write_results(run_dir / "results.csv", history)
            log_metrics(
                {k: v for k, v in row.items() if k not in ("epoch", "time")}, step=epoch
            )
            log(
                f"Epoch {epoch}/{config.epochs}: train loss {row['train_loss']:.4f},"
                f" val loss {metrics.nll:.4f}, val accuracy {metrics.accuracy:.3f},"
                f" balanced {metrics.balanced_accuracy:.3f}"
            )
            save_checkpoint(weights / "last.pt", model, config, epoch)
            if metrics.balanced_accuracy > best_score:
                best_score, best_epoch = metrics.balanced_accuracy, epoch
                save_checkpoint(best_path, model, config, epoch)
            elif epoch - best_epoch >= config.patience:
                stopped = True
                log(
                    "Early stop: no better val balanced accuracy since epoch"
                    f" {best_epoch}."
                )
            save_training_state(weights / RESUME_STATE.name, training_state(epoch))
            done = epoch
        best = load_classifier(best_path, device.name)
        calibration = calibrate(
            predict_logits(best.model, val_batches, device.name),
            val_labels,
            fitted_on=data.val_name,
        )
        calibration.save(weights / "temperature.json")
        save_training_state(
            weights / RESUME_STATE.name, training_state(done, finished=True)
        )
        log_metrics(
            {
                "temperature": calibration.temperature,
                "val_ece_before": calibration.ece_before,
                "val_ece_after": calibration.ece_after,
            }
        )
    log(
        f"Best epoch {best_epoch}: val balanced accuracy {best_score:.3f}. Temperature"
        f" {calibration.temperature:.3f} (fitted on the {data.val_name}): val ECE"
        f" {calibration.ece_before:.3f} before, {calibration.ece_after:.3f} after."
    )
    return best_path


def main(argv: Sequence[str] | None = None) -> int:
    """Train the color classifier from the command line.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 on success; 1 if the config or the data is bad or PyTorch is
        missing. Usage errors exit with 2.
    """
    parser = argparse.ArgumentParser(
        prog="python -m ohmsight.train.color",
        description="Train the CNN color classifier on band crops.",
    )
    parser.add_argument("--config", default="color", help="config name or path")
    parser.add_argument("--epochs", type=int, help="override epochs (a smoke test: 1)")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), help="override device"
    )
    parser.add_argument(
        "--white-balance", choices=("none", "gray_world"), help="override white_balance"
    )
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, ColorConfig)
        overrides: dict[str, Any] = {
            key: value
            for key, value in (
                ("epochs", args.epochs),
                ("device", args.device),
                ("white_balance", args.white_balance),
            )
            if value is not None
        }
        config = dataclasses.replace(config, **overrides)
        best = train(config)
    except (ConfigError, ValueError, RuntimeError, FileNotFoundError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"Best weights: {display_path(best)}")
    print(
        "Evaluate them with: make eval-color DATA=synthetic"
        f" WEIGHTS={display_path(best)}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
