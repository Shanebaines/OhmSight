"""Read a resistor in a photo from the command line.

    python -m ohmsight.predict photo.jpg [--models DIR]

It opens the exported models (``make export-onnx``), runs
``OhmSightPipeline`` on the photo, and prints what each stage found: the
resistor's box, the bands and their colors, the decode steps band by band,
the alternatives, the confidence and its parts, and the time per stage.

Exit status: 0 if a value was read, 1 if the pipeline gave a failure reason
(the reason is printed), 2 if the photo or the models cannot be opened.
"""

import argparse
import io
import sys
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from ohmsight.pipeline import (
    BANDS_WEIGHT,
    DECODER_WEIGHT,
    DETECTOR_WEIGHT,
    STAGES,
    OhmSightPipeline,
    PipelineResult,
)
from ohmsight.runtime.onnx_models import ModelError


def _point(x: float, y: float) -> str:
    return f"({x:.0f}, {y:.0f})"


def describe(result: PipelineResult, name: str) -> str:
    """Describe a pipeline result as readable lines of text.

    Args:
        result: What the pipeline found.
        name: The photo's name, for the first line.

    Returns:
        The text, without a final newline.
    """
    width, height = result.image_size
    lines = [f"{name} ({width} x {height} px)"]
    if result.ok:
        lines.append(f"Value: {result.message}")
    else:
        lines.append(f"Failed: {result.message}")
    if result.box is not None:
        left, top, right, bottom = result.box
        place = f"Resistor: box {_point(left, top)} to {_point(right, bottom)} px"
        place += f", detector score {result.detection_confidence:.2f}"
        if result.rotation is not None:
            place += f", long axis at {result.rotation:.1f} degrees"
        lines.append(place)
    if result.extras:
        scores = ", ".join(f"{extra.confidence:.2f}" for extra in result.extras)
        lines.append(f"Other resistors: {len(result.extras)} (scores {scores})")
    if result.bands:
        lines.append("Bands, from the left end of the level crop:")
        for number, band in enumerate(result.bands, start=1):
            color = "?" if band.color is None else str(band.color)
            line = f"  {number}. {color:<7}"
            if band.color is not None:
                line += f" p {band.probabilities[band.color]:.2f}"
            line += f"  localizer {band.score:.2f}"
            if band.gap is not None:
                line += f"  gap {band.gap:.3f}"
            lines.append(line)
    decoded = result.decoded
    if decoded is not None:
        direction = (
            "from the first band found"
            if decoded.orientation == "forward"
            else "from the last band found"
        )
        heading = f"Decode steps ({decoded.band_count} bands, read {direction}"
        if decoded.dropped_band is not None:
            heading += f", band {decoded.dropped_band + 1} left out"
        lines.append(heading + "):")
        for step in decoded.steps:
            lines.append(
                f"  band {step.band + 1}  {step.color:<7} {step.role:<10}"
                f" {step.meaning:<10} {step.equation}"
            )
        if decoded.alternatives:
            others = ", ".join(
                f"{alt.text} ({alt.score:.0%})" for alt in decoded.alternatives
            )
            lines.append(f"Alternatives: {others}")
    if result.confidence is not None:
        c = result.confidence
        lines.append(
            f"Confidence: {c.overall:.2f} = detector {c.detector:.2f}^{DETECTOR_WEIGHT}"
            f" x bands {c.bands:.2f}^{BANDS_WEIGHT}"
            f" x decoder {c.decoder:.2f}^{DECODER_WEIGHT}"
        )
    times = [
        f"{stage} {result.timings[stage]:.0f} ms"
        for stage in (*STAGES, "total")
        if stage in result.timings
    ]
    lines.append(f"Time: {', '.join(times)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return the exit status."""
    parser = argparse.ArgumentParser(
        prog="python -m ohmsight.predict",
        description="Read the resistor in a photo and print how it was decoded.",
    )
    parser.add_argument("image", type=Path, help="the photo (JPEG, PNG, ...)")
    parser.add_argument(
        "--models",
        type=Path,
        default=None,
        help="folder with model_manifest.json (default: models/ in the working"
        " folder, see docs/models.md)",
    )
    args = parser.parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        # A console or pipe that cannot show "Ω" gets "?", not a crash.
        sys.stdout.reconfigure(errors="replace")
    if not args.image.is_file():
        print(f"error: {args.image} is not a file", file=sys.stderr)
        return 2
    try:
        pipeline = OhmSightPipeline.load(args.models)
    except ModelError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    try:
        with Image.open(args.image) as image:
            result = pipeline.predict(image)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        print(f"error: cannot read {args.image}: {error}", file=sys.stderr)
        return 2
    print(describe(result, args.image.name))
    return 0 if result.ok else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
