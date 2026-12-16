"""Make the pipeline's fixture photos: five small synthetic images with known values.

    uv run python tests/fixtures/pipeline/make_fixtures.py

Writes ``clean_*.jpg``, ``hard_*.jpg`` and ``labels.csv`` next to this file.
The photos come from the project's own seeded renderer (``ohmsight.synth``),
so they carry no third-party license and the same command makes the same
files. The seeds (2027 and 2028) are not the training set's (0), so the
models never saw these images.

- **clean**: a close shot on a plain background, neutral light, sharp, little
  noise, high JPEG quality. The smoke test asserts the exact value.
- **hard**: a far shot on a busy background, a strong color cast, dim, blurred,
  noisy, low JPEG quality. The smoke test asserts that the pipeline is never
  confidently wrong: a value it reports with enough confidence is right.

Every setting is inside the ranges the training images were drawn from
(configs/synth.yaml).
"""

import csv
from pathlib import Path

from ohmsight.decode import format_resistance, format_tolerance
from ohmsight.synth import SynthConfig, render_sample

HERE = Path(__file__).resolve().parent

CLEAN = SynthConfig(
    seed=2027,
    backgrounds=(("solid", 1.0),),
    body_length=(0.45, 0.55),
    perspective=(0.0, 0.02),
    color_temperature=(5500.0, 6500.0),
    cast=(0.0, 0.1),
    exposure=(0.95, 1.05),
    blur_sigma=(0.0, 0.3),
    noise_sigma=(0.0, 1.0),
    jpeg_quality=(92, 95),
)
HARD = SynthConfig(
    seed=2028,
    backgrounds=(("grid", 0.5), ("wood", 0.5)),
    body_length=(0.2, 0.25),
    perspective=(0.05, 0.08),
    color_temperature=(2700.0, 3200.0),
    cast=(0.4, 0.5),
    exposure=(0.8, 0.85),
    blur_sigma=(0.9, 1.1),
    noise_sigma=(4.0, 5.0),
    jpeg_quality=(55, 65),
)
# Image indexes chosen for a mix: 4 and 5 bands; gold, silver, brown and
# violet tolerance bands (see labels.csv).
FIXTURES = (
    ("clean_1.jpg", "clean", CLEAN, 0),
    ("clean_2.jpg", "clean", CLEAN, 2),
    ("clean_3.jpg", "clean", CLEAN, 3),
    ("hard_1.jpg", "hard", HARD, 0),
    ("hard_2.jpg", "hard", HARD, 2),
)
COLUMNS = ("file", "kind", "value", "ohms", "tolerance", "bands", "box", "made_by")


def main() -> None:
    """Render the fixtures and write their labels."""
    rows = []
    for name, kind, config, index in FIXTURES:
        sample = render_sample(config, index)
        (HERE / name).write_bytes(sample.jpeg)
        value = sample.value
        rows.append(
            {
                "file": name,
                "kind": kind,
                "value": f"{format_resistance(value.ohms)}"
                f" {format_tolerance(value.tolerance)}",
                "ohms": f"{value.ohms:f}",
                "tolerance": f"{value.tolerance:f}",
                "bands": " ".join(str(color) for color in value.bands),
                "box": " ".join(f"{v:.1f}" for v in sample.resistor_box),
                "made_by": f"ohmsight.synth seed {config.seed} index {index},"
                f" {kind} settings in make_fixtures.py",
            }
        )
        print(f"{name}: {rows[-1]['value']} ({rows[-1]['bands']})")
    with (HERE / "labels.csv").open("w", encoding="utf-8", newline="\n") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
