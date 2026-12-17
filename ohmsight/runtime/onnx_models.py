"""Run the exported models with ONNX Runtime: their pre- and post-processing.

``make export-onnx`` (scripts/export_onnx.py) writes the models into
``models/``, listed in ``model_manifest.json`` with their input sizes,
classes and settings. The wrappers here do what the training libraries did
around each model, with numpy and Pillow only, so serving needs neither
PyTorch nor Ultralytics:

- ``YoloModel``: the resistor detector and the band localizer. It
  letterboxes the image as Ultralytics does: scale to fit, keeping the
  aspect ratio, then pad with gray 114. It runs the model, keeps the boxes
  above a score, removes overlaps (NMS) and maps the boxes back to the
  image. Both are detection models, so there are boxes and no masks to
  decode.
- ``ColorModel``: the color classifier. It resizes the band crops,
  white-balances them if the model was trained that way, and normalizes
  them. It runs the model and turns its logits into probabilities with the
  temperature fitted on val.

``onnxruntime`` is imported only when a model is opened. Why the models are
exported this way: docs/decisions/0018-onnx-export.md. Every model is opened
with ``THREADING``: ONNX Runtime's thread count, with idle threads sleeping
instead of spinning. Why: docs/decisions/0022-onnx-threading.md.
"""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, Protocol, get_args

import numpy as np
import numpy.typing as npt
from PIL import Image

from ohmsight.color import CLASSES
from ohmsight.color.calibration import softmax
from ohmsight.color.whitebalance import (
    NO_GAINS,
    WHITE_BALANCES,
    Gains,
    WhiteBalance,
    apply_gains,
)

FloatArray = npt.NDArray[np.float64]
Float32Array = npt.NDArray[np.float32]
IntArray = npt.NDArray[np.int64]
UInt8Image = npt.NDArray[np.uint8]
ImageLike = Image.Image | UInt8Image

MANIFEST_FILE: Final = "model_manifest.json"
MANIFEST_FORMAT: Final = "ohmsight-models-1"
Kind = Literal["yolo", "color"]
KINDS: Final[tuple[Kind, ...]] = get_args(Kind)
BATCH: Final = "batch"
"""How the manifest writes a dynamic batch dimension."""

PAD_VALUE: Final = 114  # letterbox gray, as Ultralytics
CONFIDENCE: Final = 0.25  # Ultralytics' prediction default
NMS_IOU: Final = 0.7  # Ultralytics' validation default, as the eval scripts use
MAX_DETECTIONS: Final = 300
MAX_NMS: Final = 30000  # boxes into NMS at most, highest scores first
CLASS_OFFSET: Final = 7680  # px between classes in class-aware NMS
COLOR_BATCH: Final = 256  # band crops per run of the color classifier

EXPORT_HINT: Final = "export the models with `make export-onnx` (docs/models.md)"
INSTALL_HINT: Final = "install onnxruntime: `make setup-train`"
ALLOW_SPINNING: Final = "session.intra_op.allow_spinning"
"""ONNX Runtime's session setting: "1" (its default) or "0"."""


class ModelError(RuntimeError):
    """An exported model is missing, changed or wrongly described."""


class Session(Protocol):
    """What the wrappers use of an ``onnxruntime.InferenceSession``."""

    def run(
        self, output_names: Sequence[str] | None, input_feed: Mapping[str, Any]
    ) -> Sequence[Any]:
        """Run the model on the named inputs; return the named outputs."""
        ...  # pragma: no cover


# --- The manifest --------------------------------------------------------------------


@dataclass(frozen=True)
class ModelInfo:
    """One model of ``model_manifest.json``.

    Attributes:
        name: The model's key in the manifest, such as ``detector``.
        path: The ONNX file.
        kind: ``yolo`` or ``color``: which wrapper runs it.
        version: The training run it comes from (its folder name).
        precision: ``float32`` or ``int8``.
        input_name: The input tensor's name.
        input_shape: Batch, channels, height, width; a batch of None is
            dynamic.
        output_name: The output tensor's name.
        classes: Class names, in the order of the outputs.
        sha256: The file's SHA-256, checked when the model is opened.
        temperature: The color classifier's temperature, fitted on val.
        white_balance: The color classifier's white-balance setting.
        mean: Per-channel mean the color classifier's input is normalized by.
        std: Per-channel standard deviation, likewise.
        training: Where the weights come from: run, git commit, hashes.
    """

    name: str
    path: Path
    kind: Kind
    version: str
    precision: str
    input_name: str
    input_shape: tuple[int | None, int, int, int]
    output_name: str
    classes: tuple[str, ...]
    sha256: str
    temperature: float | None = None
    white_balance: WhiteBalance | None = None
    mean: tuple[float, float, float] | None = None
    std: tuple[float, float, float] | None = None
    training: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def size(self) -> tuple[int, int]:
        """The input's width and height in pixels."""
        return self.input_shape[3], self.input_shape[2]


def _triple(values: Sequence[Any]) -> tuple[float, float, float]:
    numbers = [float(v) for v in values]
    if len(numbers) != 3 or not all(math.isfinite(n) for n in numbers):
        raise ValueError(f"expected three numbers, got {list(values)}")
    return numbers[0], numbers[1], numbers[2]


def _shape(values: Sequence[Any]) -> tuple[int | None, int, int, int]:
    dims = [None if v == BATCH else int(v) for v in values]
    if len(dims) == 4 and dims[1] == 3:
        batch, _, height, width = dims
        if (
            height is not None
            and width is not None
            and min(height, width) >= 1
            and (batch is None or batch >= 1)
        ):
            return batch, 3, height, width
    raise ValueError(f"input shape must be [batch, 3, height, width], got {values}")


def check_color(info: ModelInfo) -> tuple[float, WhiteBalance]:
    """Check what a color classifier needs; return its temperature and white balance.

    Raises:
        ValueError: If the classes are not the 12 colors in order, or the
            temperature, white balance or normalization is missing or bad.
    """
    if info.classes != tuple(str(color) for color in CLASSES):
        raise ValueError(f"classes must be the 12 colors in order, got {info.classes}")
    temperature = info.temperature
    if temperature is None or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"temperature must be a positive number, got {temperature}")
    if info.white_balance is None or info.white_balance not in WHITE_BALANCES:
        raise ValueError(
            f"white_balance must be one of {', '.join(WHITE_BALANCES)},"
            f" got {info.white_balance!r}"
        )
    if info.mean is None or info.std is None or min(info.std) <= 0:
        raise ValueError("normalize must give a mean and a positive std")
    return temperature, info.white_balance


def _model_info(folder: Path, name: str, entry: Any, manifest: Path) -> ModelInfo:
    try:
        kind = entry["kind"]
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}, got {kind!r}")
        white_balance = entry.get("white_balance")
        if white_balance is not None and white_balance not in WHITE_BALANCES:
            raise ValueError(f"unknown white_balance {white_balance!r}")
        temperature = entry.get("temperature")
        normalize = entry.get("normalize")
        classes = tuple(str(c) for c in entry["classes"])
        if not classes:
            raise ValueError("classes must not be empty")
        info = ModelInfo(
            name=name,
            path=folder / Path(str(entry["file"])).name,
            kind=kind,
            version=str(entry["version"]),
            precision=str(entry["precision"]),
            input_name=str(entry["input"]["name"]),
            input_shape=_shape(entry["input"]["shape"]),
            output_name=str(entry["output"]["name"]),
            classes=classes,
            sha256=str(entry["sha256"]),
            temperature=None if temperature is None else float(temperature),
            white_balance=white_balance,
            mean=None if normalize is None else _triple(normalize["mean"]),
            std=None if normalize is None else _triple(normalize["std"]),
            training=MappingProxyType(dict(entry.get("training") or {})),
        )
        if kind == "color":
            check_color(info)
    except KeyError as error:
        raise ModelError(f"{manifest}, model {name!r}: missing {error}") from error
    except (TypeError, ValueError) as error:
        raise ModelError(f"{manifest}, model {name!r}: {error}") from error
    return info


def read_manifest(folder: Path) -> dict[str, ModelInfo]:
    """Read ``model_manifest.json`` in ``folder``.

    Returns:
        Each model's description by name.

    Raises:
        ModelError: If there is no manifest, or it is malformed.
    """
    path = folder / MANIFEST_FILE
    if not path.is_file():
        raise ModelError(f"{path} not found: {EXPORT_HINT}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ModelError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(data, dict) or data.get("format") != MANIFEST_FORMAT:
        raise ModelError(f"{path} is not a {MANIFEST_FORMAT} manifest; {EXPORT_HINT}")
    models = data.get("models")
    if not isinstance(models, dict) or not models:
        raise ModelError(f"{path} lists no models; {EXPORT_HINT}")
    return {
        str(name): _model_info(folder, str(name), entry, path)
        for name, entry in models.items()
    }


def sha256(path: Path) -> str:
    """Return the SHA-256 of a file, as hex."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_file(info: ModelInfo) -> Path:
    """Return the model's file after checking it is the one the manifest describes.

    Raises:
        ModelError: If the file is missing or its SHA-256 differs.
    """
    if not info.path.is_file():
        raise ModelError(f"{info.path} not found: {EXPORT_HINT}")
    if sha256(info.path) != info.sha256:
        raise ModelError(
            f"{info.path} is not the file {MANIFEST_FILE} describes (its SHA-256"
            f" differs): {EXPORT_HINT} again, or download both again"
        )
    return info.path


@dataclass(frozen=True)
class Threading:
    """How ONNX Runtime uses the CPU's cores for one model.

    Attributes:
        threads: Intra-op threads, which share the work of one operator; 0
            lets ONNX Runtime choose.
        spinning: Whether those threads keep spinning, waiting for work,
            after an operator instead of sleeping (ONNX Runtime's default).
    """

    threads: int = 0
    spinning: bool = False


THREADING: Final = Threading()
"""How every model is opened. Why: docs/decisions/0022-onnx-threading.md."""


def _onnxruntime() -> Any:
    try:
        import onnxruntime
    except ImportError as error:
        raise ModelError(f"onnxruntime is not installed; {INSTALL_HINT}") from error
    return onnxruntime


def session_options(threading: Threading = THREADING) -> Any:
    """Return ONNX Runtime ``SessionOptions`` with ``threading``, logging errors only.

    Raises:
        ModelError: If onnxruntime is not installed.
    """
    options = _onnxruntime().SessionOptions()
    options.log_severity_level = 3  # errors only
    options.intra_op_num_threads = threading.threads
    options.add_session_config_entry(ALLOW_SPINNING, "1" if threading.spinning else "0")
    return options


def open_session(path: Path, threading: Threading = THREADING) -> Session:
    """Open an ONNX file with ONNX Runtime on the CPU.

    Args:
        path: The ONNX file.
        threading: How the model uses the CPU's cores; the app always uses
            ``THREADING``, and only ``scripts/benchmark_onnx.py`` changes it.

    Raises:
        ModelError: If onnxruntime is not installed.
    """
    session: Session = _onnxruntime().InferenceSession(
        str(path),
        sess_options=session_options(threading),
        providers=["CPUExecutionProvider"],
    )
    return session


def load(folder: Path, name: str) -> tuple[Session, ModelInfo]:
    """Open model ``name`` of the manifest in ``folder``, after checking its file.

    Raises:
        ModelError: If the manifest has no such model, or the file is
            missing or changed.
    """
    models = read_manifest(folder)
    if name not in models:
        raise ModelError(
            f"{folder / MANIFEST_FILE} has no model {name!r}; it has"
            f" {', '.join(sorted(models))}"
        )
    info = models[name]
    return open_session(checked_file(info)), info


# --- Images --------------------------------------------------------------------------


def rgb_array(image: ImageLike) -> UInt8Image:
    """Return an image as an RGB uint8 array of shape (height, width, 3).

    Raises:
        ValueError: If an array is not uint8 of that shape.
    """
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    pixels = np.asarray(image)
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(
            f"expected an RGB uint8 image (height, width, 3), got {pixels.dtype}"
            f" {pixels.shape}"
        )
    return pixels


def _taps(size: int, out: int) -> tuple[IntArray, IntArray, Float32Array]:
    """Return the two source pixels and the weight of the second, per output pixel."""
    position = (np.arange(out, dtype=np.float64) + 0.5) * (size / out) - 0.5
    low = np.floor(position).astype(np.int64)
    weight = position - low
    before, after = low < 0, low >= size - 1
    low[before], weight[before] = 0, 0.0
    low[after], weight[after] = size - 1, 0.0
    high = np.minimum(low + 1, size - 1)
    return low, high, weight.astype(np.float32)


def resize_linear(image: UInt8Image, size: tuple[int, int]) -> UInt8Image:
    """Resize like OpenCV's ``INTER_LINEAR``, which Ultralytics' letterbox uses.

    Each output pixel is the bilinear mix of the four source pixels around
    its center, with pixel centers at half-pixel positions and no smoothing
    when shrinking. (Pillow's bilinear filter averages over a wider area when
    shrinking, so it would give the models a different image.) Results can
    differ from OpenCV's by one gray level, from rounding.

    Args:
        image: RGB uint8, shape (height, width, 3).
        size: Output width and height.
    """
    width, height = size
    if (image.shape[1], image.shape[0]) == (width, height):
        return image.copy()
    y0, y1, wy = _taps(image.shape[0], height)
    x0, x1, wx = _taps(image.shape[1], width)
    rows = (
        image[y0].astype(np.float32) * (1 - wy)[:, None, None]
        + image[y1].astype(np.float32) * wy[:, None, None]
    )
    mixed = rows[:, x0] * (1 - wx)[None, :, None] + rows[:, x1] * wx[None, :, None]
    return np.clip(np.rint(mixed), 0, 255).astype(np.uint8)


@dataclass(frozen=True)
class Letterbox:
    """Where an image went in the model's input.

    Attributes:
        source: The image's width and height.
        resized: Its width and height once resized.
        left: Padding columns to its left.
        top: Padding rows above it.
    """

    source: tuple[int, int]
    resized: tuple[int, int]
    left: int
    top: int

    def to_source(self, boxes: npt.ArrayLike) -> FloatArray:
        """Map boxes (left, top, right, bottom) from the input to the image.

        They are clipped to the image, as Ultralytics does.
        """
        out = np.array(boxes, dtype=np.float64).reshape(-1, 4)
        for axis, pad in ((0, self.left), (1, self.top)):
            gain = self.resized[axis] / self.source[axis]
            out[:, axis::2] = ((out[:, axis::2] - pad) / gain).clip(
                0, self.source[axis]
            )
        return out


def letterbox_geometry(source: tuple[int, int], size: tuple[int, int]) -> Letterbox:
    """Fit an image of ``source`` (width, height) into ``size``, centered.

    The same rounding as Ultralytics' ``LetterBox``: the scale is the
    largest that fits, each resized side is rounded, and when the padding is
    odd the extra column or row goes right or below.
    """
    width, height = source
    scale = min(size[1] / height, size[0] / width)
    resized = (max(round(width * scale), 1), max(round(height * scale), 1))
    pad_x, pad_y = (size[0] - resized[0]) / 2, (size[1] - resized[1]) / 2
    return Letterbox(source, resized, left=round(pad_x - 0.1), top=round(pad_y - 0.1))


def letterbox(
    image: ImageLike, size: tuple[int, int]
) -> tuple[Float32Array, Letterbox]:
    """Turn an image into a YOLO model's input.

    Args:
        image: The image, RGB.
        size: The model's input width and height.

    Returns:
        The input, shape (3, height, width), float32 from 0 to 1, and where
        the image went in it.
    """
    pixels = rgb_array(image)
    box = letterbox_geometry((pixels.shape[1], pixels.shape[0]), size)
    canvas = np.full((size[1], size[0], 3), PAD_VALUE, dtype=np.uint8)
    canvas[box.top : box.top + box.resized[1], box.left : box.left + box.resized[0]] = (
        resize_linear(pixels, box.resized)
    )
    tensor = canvas.transpose(2, 0, 1).astype(np.float32) / np.float32(255)
    return np.ascontiguousarray(tensor), box


# --- YOLO ----------------------------------------------------------------------------


def nms(boxes: npt.ArrayLike, scores: npt.ArrayLike, iou: float) -> IntArray:
    """Greedy non-maximum suppression, as ``torchvision.ops.nms``.

    Takes boxes from the highest score down, and drops every remaining box
    that overlaps the one taken by an IoU above ``iou``.

    Returns:
        Indices of the boxes kept, highest score first.
    """
    box = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    areas = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    keep = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(best)
        width = np.minimum(box[best, 2], box[rest, 2]) - np.maximum(
            box[best, 0], box[rest, 0]
        )
        height = np.minimum(box[best, 3], box[rest, 3]) - np.maximum(
            box[best, 1], box[rest, 1]
        )
        inter = width.clip(0) * height.clip(0)
        union = areas[best] + areas[rest] - inter
        overlap = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[overlap <= iou]
    return np.array(keep, dtype=np.int64)


def decode_yolo(
    raw: npt.ArrayLike,
    *,
    confidence: float = CONFIDENCE,
    iou: float = NMS_IOU,
    max_detections: int = MAX_DETECTIONS,
) -> tuple[FloatArray, FloatArray, IntArray]:
    """Turn one image's YOLO output into detections, as Ultralytics does.

    Args:
        raw: Shape (4 + classes, anchors): each anchor's box center x, y,
            width and height in input pixels, then a score per class.
        confidence: Keep boxes whose best class score is above this.
        iou: Overlap above which NMS drops a box of the same class.
        max_detections: Most detections kept, highest scores first.

    Returns:
        Boxes (n, 4) as left, top, right, bottom in input pixels, their
        scores (n,) and classes (n,).
    """
    predictions = np.asarray(raw, dtype=np.float64)
    if predictions.ndim != 2 or predictions.shape[0] < 5:
        raise ValueError(
            f"expected a YOLO output of shape (4 + classes, anchors), got"
            f" {predictions.shape}"
        )
    class_scores = predictions[4:]
    classes = class_scores.argmax(axis=0)
    scores = class_scores.max(axis=0)
    chosen = np.flatnonzero(scores > confidence)
    if chosen.size > MAX_NMS:
        chosen = chosen[np.argsort(-scores[chosen], kind="stable")[:MAX_NMS]]
    scores, classes = scores[chosen], classes[chosen].astype(np.int64)
    center, half = predictions[:2, chosen].T, predictions[2:4, chosen].T / 2
    boxes = np.concatenate([center - half, center + half], axis=1)
    # Class-aware: boxes of different classes are moved apart, so never overlap.
    shifted = boxes + classes[:, None] * float(CLASS_OFFSET)
    keep = nms(shifted, scores, iou)[:max_detections]
    return boxes[keep], scores[keep], classes[keep]


class YoloModel:
    """An exported YOLO detection model: the detector or the band localizer.

    ``predict`` has the signature of ``ohmsight.vision.bands.BandPredictor``,
    so the band localizer can be passed to ``locate_bands``.
    """

    def __init__(
        self,
        session: Session,
        info: ModelInfo,
        *,
        confidence: float = CONFIDENCE,
        iou: float = NMS_IOU,
        max_detections: int = MAX_DETECTIONS,
    ) -> None:
        """Wrap an open session.

        Raises:
            ModelError: If the model is not a YOLO model.
            ValueError: If a setting is out of range.
        """
        if info.kind != "yolo":
            raise ModelError(f"{info.name} is a {info.kind} model, not a YOLO model")
        if not (0 <= confidence <= 1 and 0 <= iou <= 1):
            raise ValueError("confidence and iou must be from 0 to 1")
        if max_detections < 1:
            raise ValueError("max_detections must be at least 1")
        self.session = session
        self.info = info
        self.confidence = confidence
        self.iou = iou
        self.max_detections = max_detections

    @classmethod
    def load(
        cls,
        folder: Path,
        name: str,
        *,
        confidence: float = CONFIDENCE,
        iou: float = NMS_IOU,
        max_detections: int = MAX_DETECTIONS,
    ) -> "YoloModel":
        """Open model ``name`` (``detector`` or ``bands``) from ``folder``."""
        session, info = load(folder, name)
        return cls(
            session,
            info,
            confidence=confidence,
            iou=iou,
            max_detections=max_detections,
        )

    @property
    def size(self) -> tuple[int, int]:
        """The input's width and height."""
        return self.info.size

    def raw(self, inputs: Float32Array) -> Float32Array:
        """Run the model on inputs (n, 3, height, width).

        Returns:
            The raw output, shape (n, 4 + classes, anchors).
        """
        outputs = self.session.run(
            [self.info.output_name], {self.info.input_name: inputs}
        )
        return np.asarray(outputs[0], dtype=np.float32)

    def predict(self, image: ImageLike) -> tuple[FloatArray, FloatArray]:
        """Find the objects in one image.

        Returns:
            The boxes, shape (n, 4) as left, top, right, bottom in image
            pixels, and their scores, shape (n,), highest first.
        """
        tensor, box = letterbox(image, self.size)
        boxes, scores, _ = decode_yolo(
            self.raw(tensor[None])[0],
            confidence=self.confidence,
            iou=self.iou,
            max_detections=self.max_detections,
        )
        return box.to_source(boxes), scores


# --- Color ---------------------------------------------------------------------------


class ColorModel:
    """The exported color classifier, with its temperature and white balance."""

    def __init__(self, session: Session, info: ModelInfo) -> None:
        """Wrap an open session.

        Raises:
            ModelError: If the model is not a color classifier, or its
                description is incomplete.
        """
        if info.kind != "color":
            raise ModelError(f"{info.name} is a {info.kind} model, not a color model")
        try:
            temperature, white_balance = check_color(info)
        except ValueError as error:
            raise ModelError(f"{info.name}: {error}") from error
        self.session = session
        self.info = info
        self.temperature = temperature
        self.white_balance: WhiteBalance = white_balance
        self._mean = np.array(info.mean, dtype=np.float32)
        self._std = np.array(info.std, dtype=np.float32)

    @classmethod
    def load(cls, folder: Path, name: str = "color") -> "ColorModel":
        """Open the color classifier ``name`` (``color`` or ``color_int8``)."""
        session, info = load(folder, name)
        return cls(session, info)

    @property
    def imgsz(self) -> int:
        """Input side in pixels."""
        return self.info.size[0]

    def inputs(
        self, crops: Sequence[ImageLike], gains: Gains = NO_GAINS
    ) -> Float32Array:
        """Turn band crops into the model's input, shape (n, 3, imgsz, imgsz).

        Each crop is resized to ``imgsz`` if needed (bicubic), scaled by
        ``gains`` if the model was trained with ``gray_world``, then
        normalized: the same steps as ``load_band`` and ``to_input`` in
        training.

        Args:
            crops: RGB band crops (``ohmsight.color.crops.cut_band``).
            gains: The photo's gray-world gains (``gray_world_gains``);
                ignored by a model trained without white balance.
        """
        size = self.imgsz
        rows = []
        for crop in crops:
            pixels = rgb_array(crop)
            if pixels.shape[:2] != (size, size):
                pixels = np.asarray(
                    Image.fromarray(pixels).resize(
                        (size, size), Image.Resampling.BICUBIC
                    )
                )
            if self.white_balance == "gray_world":
                pixels = apply_gains(pixels, gains)
            scaled = pixels.astype(np.float32) / 255.0
            rows.append(((scaled - self._mean) / self._std).transpose(2, 0, 1))
        if not rows:
            return np.zeros((0, 3, size, size), dtype=np.float32)
        return np.ascontiguousarray(np.stack(rows), dtype=np.float32)

    def logits(self, crops: Sequence[ImageLike], gains: Gains = NO_GAINS) -> FloatArray:
        """Return the logits of band crops, shape (n, 12), in ``CLASSES`` order."""
        inputs = self.inputs(crops, gains)
        outputs = [
            np.asarray(
                self.session.run(
                    [self.info.output_name],
                    {self.info.input_name: inputs[start : start + COLOR_BATCH]},
                )[0],
                dtype=np.float64,
            )
            for start in range(0, len(inputs), COLOR_BATCH)
        ]
        if not outputs:
            return np.zeros((0, len(CLASSES)), dtype=np.float64)
        return np.concatenate(outputs)

    def probabilities(
        self, crops: Sequence[ImageLike], gains: Gains = NO_GAINS
    ) -> FloatArray:
        """Return calibrated probabilities, shape (n, 12): softmax(logits / T).

        Each row sums to 1. ``ohmsight.color.calibration.decoder_probabilities``
        turns a row into the decoder's input.
        """
        return softmax(self.logits(crops, gains), self.temperature)
