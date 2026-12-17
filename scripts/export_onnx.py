"""Export the trained models to ONNX, with a manifest (DERIVED ARTIFACTS).

Takes the weights of three training runs and writes into ``models/``
(git-ignored), replacing what an earlier export wrote there:

- ``detector.onnx``: the YOLO11 resistor detector. Input ``images``,
  (1, 3, imgsz, imgsz) with the run's ``imgsz`` (640): RGB from 0 to 1,
  letterboxed. Output ``output0``, (1, 5, anchors): each anchor's box center,
  width and height in input pixels, then its score. NMS is not included.
- ``bands.onnx``: the YOLO11 band localizer on level crops, the same way at
  its run's ``imgsz`` (320).
- ``color.onnx``: the color classifier. Input ``images``, (batch, 3, 64, 64),
  ImageNet-normalized; output ``logits``, (batch, 12). The batch is dynamic,
  so all bands of a photo go through in one run.
- ``color_int8.onnx``, only with ``--int8``: the color classifier with the
  weights of its fully connected layers in 8-bit integers (dynamic
  quantization); the convolutions stay float32. The manifest records how
  often it agrees with the float model on the val crops.
- ``model_manifest.json``: for each model: name, version (its training run),
  input and output shapes, classes, temperature, white balance,
  normalization, the run's git commit and config SHA-256, and the file's
  SHA-256.

``ohmsight.runtime.onnx_models`` runs the files; ``make parity`` checks them
against the PyTorch weights. Why: docs/decisions/0018-onnx-export.md.

Usage (each WEIGHTS is runs/<model>/<time>/weights/best.pt):
    uv run python scripts/export_onnx.py --detector WEIGHTS --bands WEIGHTS
        --color WEIGHTS [--int8]
    make export-onnx DETECTOR=WEIGHTS BANDS=WEIGHTS COLOR=WEIGHTS [INT8=1]
"""

import argparse
import importlib.metadata
import json
import os
import shutil
import sys
import tempfile
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import yaml

from eval_detector import _write
from ohmsight import __version__
from ohmsight.color import CLASSES
from ohmsight.color.calibration import softmax
from ohmsight.paths import MODELS_DIR
from ohmsight.runtime.onnx_models import (
    BATCH,
    MANIFEST_FILE,
    MANIFEST_FORMAT,
    Kind,
    ModelError,
    sha256,
)
from ohmsight.train.bands import CLASS_NAMES as BAND_CLASSES
from ohmsight.train.color import (
    DERIVED_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ColorClassifier,
    ColorConfig,
    ColorError,
    load_band,
    load_classifier,
    read_bands,
    split_bands,
    to_input,
)
from ohmsight.train.common import INSTALL_HINT, ConfigError, git_state, load_config
from ohmsight.train.detector import CLASS_NAMES as DETECTOR_CLASSES
from ohmsight.train.yolo import disable_analytics, display_path

# Ultralytics installs missing packages by itself unless told not to; the
# environment comes from uv.lock only.
os.environ["YOLO_AUTOINSTALL"] = "false"

DEFAULT_OUT = MODELS_DIR
OPSET: Final = 17
FILES: Final = {
    "detector": "detector.onnx",
    "bands": "bands.onnx",
    "color": "color.onnx",
    "color_int8": "color_int8.onnx",
}
INT8_OPS: Final = ("Gemm", "MatMul")  # what --int8 quantizes: decision 0018
TOOLS: Final = ("torch", "torchvision", "ultralytics", "onnx", "onnxruntime")
YOLO_LICENSE: Final = "AGPL-3.0: trained with Ultralytics YOLO (see the README)"
PREPROCESS: Final[dict[Kind, str]] = {
    "yolo": (
        "letterbox: scale to fit keeping the aspect ratio (bilinear), centered,"
        " padded with gray 114; RGB divided by 255"
    ),
    "color": (
        "resize to the input size if needed (bicubic); with white_balance"
        " gray_world, scale by the photo's gray-world gains; RGB divided by 255,"
        " minus mean, divided by std"
    ),
}
OUTPUT: Final[dict[Kind, str]] = {
    "yolo": (
        "per anchor: box center x, center y, width, height in input pixels, then"
        " one score per class; NMS is not included"
    ),
    "color": "logits; probabilities are softmax(logits / temperature)",
}

Float32Array = npt.NDArray[np.float32]


class ExportError(RuntimeError):
    """The export cannot run; the message says why."""


@dataclass(frozen=True)
class Run:
    """The weights of one training run and what the manifest records of it.

    Attributes:
        weights: ``best.pt``.
        folder: The run folder, ``runs/<model>/<time>/``.
        config: The run's resolved config (``config.yaml``).
        training: Provenance for the manifest.
    """

    weights: Path
    folder: Path
    config: dict[str, Any]
    training: dict[str, Any]


def read_run(weights: Path) -> Run:
    """Find the run folder of ``weights`` and read its config and git state.

    Raises:
        ExportError: If the weights are missing, or not in a run folder
            with ``config.yaml`` and ``run.json``.
    """
    if not weights.is_file():
        raise ExportError(f"weights not found: {weights}")
    folder = weights.parent.parent
    config_file, run_file = folder / "config.yaml", folder / "run.json"
    if not (config_file.is_file() and run_file.is_file()):
        raise ExportError(
            f"{weights} is not in a training run folder: {folder} needs config.yaml"
            " and run.json, which the manifest records. Give"
            " runs/<model>/<time>/weights/best.pt"
        )
    config = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
    run = json.loads(run_file.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(run, dict):
        raise ExportError(f"{folder}: config.yaml or run.json is malformed")
    return Run(
        weights=weights,
        folder=folder,
        config=config,
        training={
            "run": display_path(folder),
            "weights": display_path(weights),
            "weights_sha256": sha256(weights),
            "config_sha256": sha256(config_file),
            "git_commit": run.get("git_commit"),
            "git_dirty": run.get("git_dirty"),
            "created": run.get("created"),
            "epochs": config.get("epochs"),
        },
    )


def io_shapes(file: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Open an ONNX file with ONNX Runtime; return its input and output.

    Each is ``{"name": ..., "shape": [...]}``; a dynamic dimension is
    ``batch``.

    Raises:
        ExportError: If onnxruntime is not installed.
    """
    try:
        import onnxruntime
    except ImportError as error:
        raise ExportError(f"onnxruntime is not installed; {INSTALL_HINT}") from error
    session = onnxruntime.InferenceSession(
        str(file), providers=["CPUExecutionProvider"]
    )

    def described(node: Any) -> dict[str, Any]:
        shape = [d if isinstance(d, int) else BATCH for d in node.shape]
        return {"name": str(node.name), "shape": shape}

    return described(session.get_inputs()[0]), described(session.get_outputs()[0])


def model_entry(
    file: Path,
    *,
    kind: Kind,
    run: Run,
    architecture: str,
    classes: Sequence[str],
    precision: str = "float32",
    **extra: Any,
) -> dict[str, Any]:
    """Describe one exported file for the manifest."""
    model_input, model_output = io_shapes(file)
    return {
        "file": file.name,
        "kind": kind,
        "version": run.folder.name,
        "architecture": architecture,
        "precision": precision,
        "input": {
            **model_input,
            "dtype": "float32",
            "layout": "NCHW, RGB",
            "preprocess": PREPROCESS[kind],
        },
        "output": {**model_output, "meaning": OUTPUT[kind]},
        "classes": list(classes),
        "temperature": None,
        "white_balance": None,
        "normalize": None,
        **extra,
        "opset": OPSET,
        "training": run.training,
        "sha256": sha256(file),
        "bytes": file.stat().st_size,
    }


# --- YOLO ----------------------------------------------------------------------------


def export_yolo(run: Run, expected: Sequence[str], out: Path) -> list[str]:
    """Export a YOLO run's weights with Ultralytics' exporter; return the classes.

    Fixed input (1, 3, imgsz, imgsz), opset ``OPSET``, no NMS, no
    simplifier (it would need onnxslim).

    Raises:
        ExportError: If Ultralytics is missing, or the classes are not
            ``expected`` (the wrong model's weights).
    """
    try:
        from ultralytics.models import YOLO
    except ImportError as error:
        raise ExportError(f"Ultralytics is not installed; {INSTALL_HINT}") from error
    disable_analytics()
    imgsz = int(run.config["imgsz"])
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        # The exporter writes next to its input: a copy, not the run folder.
        source = Path(scratch) / f"{out.stem}.pt"
        shutil.copyfile(run.weights, source)
        model = YOLO(str(source))
        names = [str(model.names[i]) for i in sorted(model.names)]
        if names != list(expected):
            raise ExportError(
                f"{run.weights} predicts {names}, not {list(expected)}: is it the"
                f" {out.stem} weights?"
            )
        exported = model.export(
            format="onnx",
            imgsz=imgsz,
            batch=1,
            dynamic=False,
            simplify=False,
            nms=False,
            opset=OPSET,
            device="cpu",
            verbose=False,
        )
        os.replace(exported, out)
    return names


def yolo_entry(
    name: str, weights: Path, expected: Sequence[str], staging: Path
) -> dict[str, Any]:
    """Export a detector or band localizer run into ``staging``; describe it."""
    run = read_run(weights)
    file = staging / FILES[name]
    classes = export_yolo(run, expected, file)
    return model_entry(
        file,
        kind="yolo",
        run=run,
        architecture=str(run.config.get("model", "yolo")),
        classes=classes,
        license=YOLO_LICENSE,
    )


# --- Color ---------------------------------------------------------------------------


def export_color(classifier: ColorClassifier, out: Path) -> None:
    """Export the color network with a dynamic batch, logits out.

    Uses PyTorch's TorchScript-based exporter (``dynamo=False``), as
    Ultralytics does; the newer exporter would need onnxscript.
    """
    import torch

    dummy = torch.zeros(1, 3, classifier.imgsz, classifier.imgsz)
    with warnings.catch_warnings():
        # The TorchScript exporter is deprecated, not removed: decision 0018.
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        torch.onnx.export(
            classifier.model.cpu().eval(),
            (dummy,),
            str(out),
            dynamo=False,
            opset_version=OPSET,
            input_names=["images"],
            output_names=["logits"],
            dynamic_axes={"images": {0: BATCH}, "logits": {0: BATCH}},
            do_constant_folding=True,
        )


def color_inputs(records: Sequence[Any], classifier: ColorClassifier) -> Float32Array:
    """Load band crops as the network's input, as training does."""
    rows = [
        to_input(load_band(r, classifier.white_balance, classifier.imgsz))
        for r in records
    ]
    return np.stack(rows).astype(np.float32)


def quantize_color(fp32: Path, out: Path) -> None:
    """Quantize the weights of the fully connected layers to int8.

    Dynamic quantization of the Gemm (fully connected) layers only: their
    weights are stored as int8, their inputs are quantized as they run, and
    the convolutions stay float32. Quantizing the convolutions too changed
    many predictions in a trial (decision 0018).

    Raises:
        ExportError: If onnxruntime's quantization tools are missing.
    """
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from onnxruntime.quantization.shape_inference import quant_pre_process
    except ImportError as error:
        raise ExportError(f"onnxruntime is not installed; {INSTALL_HINT}") from error
    prepared = out.with_name(f"{out.stem}_prepared.onnx")
    quant_pre_process(str(fp32), str(prepared))
    quantize_dynamic(
        str(prepared),
        str(out),
        op_types_to_quantize=list(INT8_OPS),
        weight_type=QuantType.QInt8,
    )
    prepared.unlink()


def logits_of(file: Path, inputs: Float32Array) -> npt.NDArray[np.float64]:
    """Run an ONNX classifier over inputs (n, 3, s, s)."""
    import onnxruntime

    session = onnxruntime.InferenceSession(
        str(file), providers=["CPUExecutionProvider"]
    )
    return np.asarray(session.run(None, {"images": inputs})[0], dtype=np.float64)


def color_entries(
    weights: Path, staging: Path, *, int8: bool, derived: Path
) -> dict[str, dict[str, Any]]:
    """Export the color classifier, and its int8 version if asked; describe them.

    Raises:
        ExportError: If the weights have no ``temperature.json``.
        ColorError: If they are not a color classifier, or ``--int8`` has no
            val band crops to check the int8 model on.
    """
    run = read_run(weights)
    classifier = load_classifier(weights, "cpu")
    calibration = classifier.calibration
    if calibration is None:
        raise ExportError(
            f"{weights.parent / 'temperature.json'} not found: training writes it"
            " at the end; train again"
        )
    file = staging / FILES["color"]
    export_color(classifier, file)
    settings: dict[str, Any] = {
        "temperature": calibration.temperature,
        "temperature_fitted_on": calibration.fitted_on,
        "white_balance": classifier.white_balance,
        "normalize": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "epoch": classifier.epoch,
    }
    classes = [str(color) for color in CLASSES]
    entries = {
        "color": model_entry(
            file,
            kind="color",
            run=run,
            architecture=classifier.model_name,
            classes=classes,
            **settings,
        )
    }
    if not int8:
        return entries
    config = load_config(run.folder / "config.yaml", ColorConfig)
    data = split_bands(config, read_bands(derived))
    quantized = staging / FILES["color_int8"]
    quantize_color(file, quantized)
    val = color_inputs(data.val, classifier)
    labels = np.array([record.label for record in data.val])
    floats = softmax(logits_of(file, val), calibration.temperature)
    ints = softmax(logits_of(quantized, val), calibration.temperature)
    check = {
        "crops": len(data.val),
        "on": data.val_name,
        "top1_agreement": round(float(np.mean(floats.argmax(1) == ints.argmax(1))), 4),
        "max_probability_difference": round(float(np.abs(floats - ints).max()), 4),
        "accuracy_float32": round(float(np.mean(floats.argmax(1) == labels)), 4),
        "accuracy_int8": round(float(np.mean(ints.argmax(1) == labels)), 4),
    }
    entries["color_int8"] = model_entry(
        quantized,
        kind="color",
        run=run,
        architecture=classifier.model_name,
        classes=classes,
        precision="int8 fully connected weights, float32 convolutions",
        **settings,
        quantization={
            "method": "dynamic, int8 weights of the fully connected layers"
            f" ({', '.join(INT8_OPS)}); convolutions stay float32",
            "check_against_float32": check,
        },
    )
    return entries


# --- The command ---------------------------------------------------------------------


def tool_versions() -> dict[str, str | None]:
    """Return the installed version of each export tool."""

    def version(package: str) -> str | None:
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {package: version(package) for package in TOOLS}


def manifest_record(models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Return what ``model_manifest.json`` holds."""
    git = git_state()
    return {
        "format": MANIFEST_FORMAT,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "ohmsight_version": __version__,
        "export_git_commit": git.commit,
        "export_git_dirty": git.dirty,
        "tools": tool_versions(),
        "models": models,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Export the models from the command line.

    Returns:
        0 on success; 1 if the weights or tools are missing or wrong.
    """
    parser = argparse.ArgumentParser(
        description="Export the trained models to ONNX with a manifest."
    )
    for name in ("detector", "bands", "color"):
        parser.add_argument(
            f"--{name}",
            type=Path,
            required=True,
            help=f"the {name} run's best.pt (runs/{name}/<time>/weights/best.pt)",
        )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="also write color_int8.onnx, the classifier quantized to int8",
    )
    parser.add_argument("--derived", type=Path, default=DERIVED_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        # Check everything the export needs before the slow part.
        for weights in (args.detector, args.bands, args.color):
            read_run(weights)
        temperature = args.color.parent / "temperature.json"
        if not temperature.is_file():
            raise ExportError(
                f"{temperature} not found: training writes it at the end; train again"
            )
        if args.int8:
            read_bands(args.derived)  # the int8 model is checked on val crops
        args.out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out, prefix=".export-") as scratch:
            staging = Path(scratch)
            models = {
                "detector": yolo_entry(
                    "detector", args.detector, DETECTOR_CLASSES, staging
                ),
                "bands": yolo_entry("bands", args.bands, BAND_CLASSES, staging),
                **color_entries(
                    args.color, staging, int8=args.int8, derived=args.derived
                ),
            }
            for entry in models.values():
                os.replace(staging / entry["file"], args.out / entry["file"])
            record = manifest_record(models)
            _write(
                args.out / MANIFEST_FILE,
                (json.dumps(record, indent=2) + "\n").encode("utf-8"),
            )
    except (
        ExportError,
        ColorError,
        ConfigError,
        ModelError,
        FileNotFoundError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    for name, file in FILES.items():
        if name not in models:  # left from an earlier export
            (args.out / file).unlink(missing_ok=True)
    print(f"Exported to {args.out}:")
    for name, entry in models.items():
        print(
            f"  {entry['file']}: {name}, input {entry['input']['shape']},"
            f" {entry['bytes'] / 1e6:.1f} MB, sha256 {entry['sha256'][:12]}"
        )
    if "color_int8" in models:
        check = models["color_int8"]["quantization"]["check_against_float32"]
        print(
            f"  int8 against float32 on {check['crops']} {check['on']} crops:"
            f" same top color {check['top1_agreement']:.1%}, largest probability"
            f" difference {check['max_probability_difference']:.3f}"
        )
    print(f"Manifest: {args.out / MANIFEST_FILE}")
    print("Check them against the PyTorch weights: make parity")
    return 0


if __name__ == "__main__":
    sys.exit(main())
