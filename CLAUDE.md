# OhmSight project brief

## Mission
Reproducible system: detect resistor -> find and classify color bands -> decode value. Outputs: trained models, a decoding engine, an evaluation report, a FastAPI service and a polished React web app. The student is learning, so every important decision gets a short note in docs/decisions/ (what, why, alternatives rejected).
Example the UI must produce: yellow, violet, red, gold = 4.7 kΩ ±5%.

## Architecture (decided; challenge only with evidence)
Cascade, so each stage is testable alone:
1. Detector: Ultralytics YOLO11 (nano or small), one class "resistor", with other components as hard negatives.
2. Band localizer (YOLO11-seg or detection, class "band") on the cropped, orientation-normalized resistor, then a small CNN (MobileNetV3-small or EfficientNet-B0) classifying band crops into 12 colors: black, brown, red, orange, yellow, green, blue, violet, grey, white, gold, silver. Keep a classical baseline (scan line, LAB color, kNN or gradient boosting) as the experiment control.
3. Decoder: pure Python, no ML imports. Supports 3, 4, 5 and 6 bands (IEC 60062). Takes per-band color probabilities. Resolves orientation (tolerance band is set apart by a larger gap; gold/silver cannot be a leading digit). Applies an E-series prior (E12 to E192): choose the combination maximizing product of band probabilities times prior that the value is a standard value. Returns value, tolerance, formatted string, confidence, top-3 alternatives, an unsure flag and the reasoning steps.

Color code: digits black 0, brown 1, red 2, orange 3, yellow 4, green 5, blue 6, violet 7, grey 8, white 9. Multiplier 10^digit, gold x0.1, silver x0.01. Tolerance: brown ±1%, red ±2%, green ±0.5%, blue ±0.25%, violet ±0.1%, grey ±0.05%, gold ±5%, silver ±10%, none ±20%. 6-band temperature coefficient: brown 100, red 50, orange 15, yellow 25, blue 10, violet 5 ppm/K.

## Non-negotiable rules
- Never invent metrics. Every number in a README or report comes from a script that was run, with its output saved under reports/.
- Never modify the student's original dataset folder. Work on copies under data/.
- Color is the signal: no hue jitter beyond 0.01, no channel swaps, no mixup on the color classifier.
- Split data by group (source, resistor value or session), never randomly by image. The test split is frozen and never used for tuning.
- Large artifacts (data/, models/, runs/, mlruns/) are git-ignored. Small metric files (reports/*.json, *.md, figures) are committed.
- Ultralytics is AGPL-3.0: document this in the README.
- Webcam and uploaded frames are processed in memory and not stored unless the user opts in.

## Engineering standards
Python 3.11+, uv with lockfile, ruff (lint+format), mypy on the package, pytest, pre-commit, Makefile targets. Type hints and docstrings on public functions. Pin versions.
Web: React + TypeScript + Vite + Tailwind with CSS variable design tokens.

## Design tokens (match the OhmSight intro video)
Light: ground #EEF1F4, main navy #12355B, ink #14202E, accent copper #E0762B.
Dark: ground #0F1E2E, main #3FA7A0, ink #E6F0F2, accent #F2A541.
Type: Inter (headings heavy, tight tracking), DM Mono for labels, values, chips.
Background: faint bench-mat grid (48 px fine, 240 px strong). Signature elements: copper viewfinder corners, band chips with leader lines, decode cards, large readout. Motion gentle, respects prefers-reduced-motion, nothing flashes more than 3 times a second. Text contrast at least 4.5:1; never use color alone to convey state.

## Working agreement
- One prompt = one focused change = one commit, using Conventional Commits (feat, fix, docs, test, chore, ci, build) with a scope.
- Before finishing a step: run `make lint test` (or the checks named in the step), show `git status` and `git diff --stat`, commit with the message the step specifies, do not push, then give a 5-line summary.
- If a decision is ambiguous, ask one batched question instead of guessing.
- If a step needs something only the student can do (photos, approvals, long GPU runs), stop and say exactly what is needed.
- Prefer boring, well-tested tools. Do not add features that the current step does not ask for.
