"""Check whether re-encoding a photo changes what the pipeline reads in it.

    uv run python scripts/check_encoding.py          (make encoding-check)

Writes ``reports/encoding_check.json`` and ``.md``. Each sample photo of the
Scan page (``web/src/scan/samples/``, with its true value) is decoded, encoded
again in memory, and read by the app's own pipeline (``OhmSightPipeline``
with the models in ``models/``). The encodings are the original file, a
lossless PNG, and JPEG at several qualities, all made with Pillow. Nothing
else is written.

Why: the live camera sends each frame as a JPEG, and the picture it takes for
a full reading must be sent in a form that does not change the reading. See
docs/decisions/0028-live-picture.md.
"""

import argparse
import io
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Protocol

from PIL import Image

import evaluation_report
from eval_detector import _write
from ohmsight.paths import MODELS_DIR, REPO_ROOT, REPORTS_DIR, display_path
from ohmsight.pipeline import OhmSightPipeline, PipelineResult
from ohmsight.runtime.onnx_models import ModelError
from ohmsight.train.common import git_state

DEFAULT_SAMPLES: Final = REPO_ROOT / "web" / "src" / "scan" / "samples"
FILES: Final = ("encoding_check.json", "encoding_check.md")
FORMAT: Final = "ohmsight-encoding-check-1"
JPEG_QUALITIES: Final = (95, 90, 85, 80, 75, 70)
ENCODINGS: Final = (
    "original",
    "png",
    *(f"jpeg-{quality}" for quality in JPEG_QUALITIES),
)
"""The original file, lossless PNG, then JPEG from the best quality down."""
MODEL_NAMES: Final = ("detector", "bands", "color")


class Reader(Protocol):
    """What reads a photo: the pipeline, or a stand-in in the tests."""

    def predict(self, image: Image.Image) -> PipelineResult:
        """Read the resistor in ``image``."""
        ...


def encoded(data: bytes, encoding: str) -> bytes:
    """Return the photo ``data`` encoded as ``encoding`` (one of ``ENCODINGS``).

    Raises:
        ValueError: If ``encoding`` is not one of ``ENCODINGS``.
    """
    if encoding not in ENCODINGS:
        raise ValueError(f"unknown encoding {encoding!r}; use one of {ENCODINGS}")
    if encoding == "original":
        return data
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert("RGB")
    buffer = io.BytesIO()
    if encoding == "png":
        rgb.save(buffer, format="PNG")
    else:
        rgb.save(buffer, format="JPEG", quality=int(encoding.removeprefix("jpeg-")))
    return buffer.getvalue()


def read_photo(reader: Reader, data: bytes) -> dict[str, Any]:
    """Read one encoded photo; return the bands found and the value read."""
    with Image.open(io.BytesIO(data)) as image:
        result = reader.predict(image)
    decoded = result.decoded
    return {
        "bytes": len(data),
        "bands_found": len(result.bands),
        "value": None if decoded is None else decoded.text,
        "colors": [] if decoded is None else [str(color) for color in decoded.bands],
        "outcome": "read" if result.failure is None else str(result.failure),
    }


def check(reader: Reader, samples: Path) -> list[dict[str, Any]]:
    """Read every sample in ``samples`` (with ``samples.json``) in every encoding.

    Raises:
        FileNotFoundError: If ``samples.json`` or a sample photo is missing.
    """
    described = json.loads((samples / "samples.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for sample in described:
        data = (samples / sample["file"]).read_bytes()
        for encoding in ENCODINGS:
            print(f"{sample['file']}: {encoding} ...")
            found = read_photo(reader, encoded(data, encoding))
            rows.append(
                {
                    "file": sample["file"],
                    "true_value": sample["value"],
                    "encoding": encoding,
                    **found,
                    "correct": found["value"] == sample["value"],
                }
            )
    return rows


def model_versions(models: Path) -> dict[str, str]:
    """The version of each model in ``models/model_manifest.json``."""
    manifest = json.loads((models / "model_manifest.json").read_text("utf-8"))
    return {
        name: str(manifest["models"][name]["version"])
        for name in MODEL_NAMES
        if name in manifest["models"]
    }


def record_of(rows: Sequence[Mapping[str, Any]], models: Path) -> dict[str, Any]:
    """The report's record: the rows, the models read with, and when."""
    git = git_state()
    return {
        "format": FORMAT,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "command": "make encoding-check",
        "models": model_versions(models),
        "encodings": list(ENCODINGS),
        "rows": list(rows),
    }


def _label(encoding: str) -> str:
    if encoding == "original":
        return "Original file"
    if encoding == "png":
        return "PNG (lossless)"
    return f"JPEG, quality {encoding.removeprefix('jpeg-')}"


def markdown(record: Mapping[str, Any]) -> str:
    """Write the record as ``reports/encoding_check.md``."""
    dirty = " with uncommitted changes" if record["git_dirty"] else ""
    models = ", ".join(
        f"{name} {version}" for name, version in record["models"].items()
    )
    lines = [
        "# Encoding check: the same photo, encoded again",
        "",
        f"Written by `{record['command']}` (scripts/check_encoding.py) on"
        f" {record['created']} at commit {str(record['git_commit'])[:7]}{dirty};"
        " do not edit, run it again.",
        "",
        "Each sample photo of the Scan page is decoded, encoded again with"
        " Pillow, and read by the app's pipeline. The pixels differ only by"
        " what the encoding changes. Models: " + (models or "none listed") + ".",
        "Why this is checked: [decision 0028](../docs/decisions/0028-live-picture.md).",
    ]
    files = list(dict.fromkeys(row["file"] for row in record["rows"]))
    for file in files:
        rows = [row for row in record["rows"] if row["file"] == file]
        right = sum(1 for row in rows if row["correct"])
        lines += [
            "",
            f"## {file}",
            "",
            f"True value: {rows[0]['true_value']}. The true value was read in"
            f" {right} of {len(rows)} encodings.",
            "",
            *evaluation_report.table(
                [
                    "Encoding",
                    "Size (KB)",
                    "Bands found",
                    "Value read",
                    "Outcome",
                    "True value read",
                ],
                [
                    [
                        _label(row["encoding"]),
                        f"{row['bytes'] / 1024:.0f}",
                        row["bands_found"],
                        row["value"] or "none",
                        row["outcome"],
                        "yes" if row["correct"] else "no",
                    ]
                    for row in rows
                ],
            ),
        ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the check from the command line.

    Args:
        argv: Arguments without the program name; None means ``sys.argv``.

    Returns:
        0 on success; 1 if the models or the samples are missing.
    """
    parser = argparse.ArgumentParser(
        description="Read each web sample photo in several encodings; write the"
        " reports."
    )
    parser.add_argument("--models", type=Path, default=MODELS_DIR)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--reports", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        # A console that cannot show "Ω" gets "?", not a crash.
        sys.stdout.reconfigure(errors="replace")
    try:
        pipeline = OhmSightPipeline.load(args.models)
        rows = check(pipeline, args.samples)
        record = record_of(rows, args.models)
    except (ModelError, FileNotFoundError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    for row in rows:
        print(
            f"{row['file']} {row['encoding']}: {row['bands_found']} bands,"
            f" {row['value'] or 'no value'}"
        )
    json_file, md_file = (args.reports / name for name in FILES)
    _write(
        json_file, (json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode()
    )
    _write(md_file, markdown(record).encode())
    for path in (json_file, md_file):
        print(f"Wrote {display_path(path)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
