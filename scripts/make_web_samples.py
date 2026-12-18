"""Make the web app's sample photos: three synthetic renders the Scan page offers.

    uv run python scripts/make_web_samples.py

Writes ``seed2029-*.jpg`` and ``samples.json`` to ``web/src/scan/samples/``.
The photos come from the project's own seeded renderer (``ohmsight.synth``)
on drawn backgrounds only, never ``photo`` ones, so they hold no third-party
image and carry no third-party license. The same command makes the same
files. Seed 2029 is not the training set's (0), so the models never saw them.

The three were picked from the first 400 images of this set because the
models exported on 2026-12-16 give one outcome each through the service:
one read correctly, one flagged unsure, one the detector does not find.
Their answers are saved in ``web/src/scan/fixtures/``. Retrained models may
read them differently: then pick again, and save the answers again.
"""

import argparse
import io
import json
import sys
from pathlib import Path

from ohmsight.decode import format_resistance, format_tolerance
from ohmsight.paths import REPO_ROOT
from ohmsight.synth import SynthConfig, render_sample

DEFAULT_OUTPUT = REPO_ROOT / "web" / "src" / "scan" / "samples"

CONFIG = SynthConfig(
    seed=2029,
    backgrounds=(("solid", 0.4), ("wood", 0.3), ("grid", 0.3)),
    body_length=(0.4, 0.6),
)
"""Close shots on drawn backgrounds; every other setting is the default."""

SAMPLES = (
    (
        345,
        "Five bands, at an angle",
        "A resistor with five color bands lying at an angle on a plain gray"
        " background.",
    ),
    (
        62,
        "Small, near the edge",
        "A small resistor with bent leads near the bottom-left corner of a pale"
        " blue background.",
    ),
    (
        9,
        "Close-up, side on",
        "A large resistor lying across a plain gray-green background.",
    ),
)
"""Image index in the set, title and description (alt text) of each sample."""


def samples(output: Path) -> list[dict[str, object]]:
    """Render the samples into ``output`` and return their descriptions."""
    output.mkdir(parents=True, exist_ok=True)
    described: list[dict[str, object]] = []
    for index, title, alt in SAMPLES:
        sample = render_sample(CONFIG, index)
        name = f"seed{CONFIG.seed}-{index:03d}.jpg"
        (output / name).write_bytes(sample.jpeg)
        ohms, tolerance = sample.value.ohms, sample.value.tolerance
        value = f"{format_resistance(ohms)} {format_tolerance(tolerance)}"
        bands = [str(color) for color in sample.value.bands]
        described.append(
            {
                "file": name,
                "title": title,
                "alt": alt,
                "value": value,
                "bands": bands,
                "made_by": f"ohmsight.synth seed {CONFIG.seed} index {index}",
            }
        )
        print(f"{name}: {value} ({' '.join(bands)})")
    return described


def render(described: list[dict[str, object]]) -> str:
    """The samples' descriptions as the JSON the web app imports."""
    return json.dumps(described, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> None:
    """Render the samples and write their descriptions."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        # A console or pipe that cannot show "Ω" gets "?", not a crash.
        sys.stdout.reconfigure(errors="replace")
    described = samples(args.output)
    (args.output / "samples.json").write_text(
        render(described), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
