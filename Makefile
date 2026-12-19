# OhmSight developer commands: run `make <target>`.
# Each recipe line is a plain command, so it works whether make uses
# cmd.exe (Windows) or sh (Linux, macOS, Git Bash).

.PHONY: setup lint format typecheck test \
	setup-train check-augmentation eval-detector band-crops eval-bands \
	color-crops eval-color export-onnx parity benchmark-onnx encoding-check disk \
	benchmark-local \
	train-local csv \
	audit convert crop-samples split verify-split validate-real-world synthetic \
	train-detector train-bands train-color eval serve web-setup web api-types

# Create .venv from uv.lock (fails if the lockfile is out of date)
# and install the git pre-commit hook.
setup:
	uv sync --locked
	uv run pre-commit install

# Also install the training libraries (the train group: PyTorch, Ultralytics,
# MLflow, ...). Run it instead of setup on a training machine; running setup
# afterwards removes them again. On Windows this is PyTorch's CUDA build
# (about 2.1 GB): set UV_CACHE_DIR to a drive with room first. Training on
# this PC: docs/local_training.md; on Colab or Kaggle: docs/colab.md.
setup-train:
	uv sync --locked --group train

# Report lint problems and unformatted files; changes nothing.
lint:
	uv run ruff check .
	uv run ruff format --check .

# Fix what ruff can fix, then format.
format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy

test:
	uv run pytest

# Audit the raw datasets (read only): make audit SRC=<folder>, or set
# OHMSIGHT_SRC. Writes data/manifest_raw.csv and reports/data_audit.md.
audit:
	uv run python scripts/audit_data.py $(if $(SRC),--src "$(SRC)")

# Convert the datasets to the unified labels in configs/label_map.yaml:
# make convert SRC=<folder> (or set OHMSIGHT_SRC). Writes data/canonical/,
# data/manifest.csv, reports/conversion_summary.md and DATA_LICENSES.md.
# Add DRY_RUN=1 to print what would change and write nothing.
convert:
	uv run python scripts/convert_data.py $(if $(SRC),--src "$(SRC)") $(if $(DRY_RUN),--dry-run)

# Draw 12 random crops with their labels into reports/crop_samples.png.
# TASK=color (default), detection or band.
crop-samples:
	uv run python scripts/crop_samples.py $(if $(TASK),--task $(TASK))

# Remove duplicates, group related images and split them about 70/15/15
# without leakage. Writes data/splits/, the split columns of
# data/manifest.csv, reports/split_report.md and reports/dedupe_examples.png.
# The first run freezes the test split; later runs keep it, or stop if it
# changed. SEED=<n> picks another split. REFREEZE=1 chooses and freezes a new
# test split: only while no model has been tuned or evaluated on the old one.
split:
	uv run python scripts/dedupe_and_split.py $(if $(SEED),--seed $(SEED)) $(if $(REFREEZE),--refreeze)

# Check that data/splits/test.txt still matches data/splits/test.sha256.
verify-split:
	uv run python scripts/dedupe_and_split.py --verify

# Check the real-world test photos in data/real_world/ against labels.csv,
# and that none of them is in train or val (docs/capture_guide.md).
validate-real-world:
	uv run python scripts/validate_real_world.py

# Make synthetic training images from configs/synth.yaml into data/synthetic/,
# and a preview into reports/synthetic_samples.png. COUNT=<n> and SEED=<n>
# override the config. Synthetic images are for training only.
synthetic:
	uv run python scripts/make_synthetic.py $(if $(COUNT),--count $(COUNT)) $(if $(SEED),--seed $(SEED))

# Apply every augmentation of configs/augment.yaml to band crops of all 12
# colors and check that each color stays recognizable. Writes
# reports/augmentation_check.png and reports/augmentation_check.md.
check-augmentation:
	uv run python scripts/check_augmentation.py

# Train the resistor detector (configs/detector.yaml): YOLO11 on the canonical
# detection data, into runs/detector/<UTC time>/. Needs `make setup-train`.
# EPOCHS=<n> and DEVICE=cpu|cuda|mps override the config; a smoke test:
# make train-detector EPOCHS=1 DEVICE=cpu. GPU on Colab: docs/colab.md.
train-detector:
	uv run python -m ohmsight.train.detector $(if $(EPOCHS),--epochs $(EPOCHS)) $(if $(DEVICE),--device $(DEVICE))

# Evaluate detector weights on val: make eval-detector WEIGHTS=<best.pt>.
# SPLIT=test evaluates on the frozen test split: once, for the final model.
# Writes reports/detector_metrics.json, detector_pr_curve.png and
# detector_samples.png.
eval-detector:
	uv run python scripts/eval_detector.py --weights "$(WEIGHTS)" $(if $(SPLIT),--split $(SPLIT))

# Cut level resistor crops for the band localizer into data/derived/bands/
# (derived data, rewritten each run): synthetic crops with band boxes, and
# real crops without, to label (docs/band_labels.md). Needs `make synthetic`.
band-crops:
	uv run python scripts/make_band_crops.py

# Train the band localizer (configs/bands.yaml): YOLO11 on level crops, into
# runs/bands/<UTC time>/. Needs `make setup-train` and `make band-crops`.
# EPOCHS=<n> and DEVICE=cpu|cuda|mps override the config; a smoke test:
# make train-bands EPOCHS=1 DEVICE=cpu.
train-bands:
	uv run python -m ohmsight.train.bands $(if $(EPOCHS),--epochs $(EPOCHS)) $(if $(DEVICE),--device $(DEVICE))

# Evaluate band localizer weights on your labelled real val crops:
# make eval-bands WEIGHTS=<best.pt>. SPLIT=test uses the frozen test split
# (once, for the final model) and needs THRESHOLD=<score_threshold of the val
# metrics>; DATA=synthetic uses the synthetic holdout and writes into the run
# folder, not reports/. Writes reports/bands_metrics.json.
eval-bands:
	uv run python scripts/eval_bands.py --weights "$(WEIGHTS)" $(if $(SPLIT),--split $(SPLIT)) $(if $(DATA),--data $(DATA)) $(if $(THRESHOLD),--score-threshold $(THRESHOLD))

# Cut one 64 x 64 crop per band for the color classifiers into
# data/derived/colors/ (derived data, rewritten each run): synthetic bands,
# and real bands with colors in data/band_labels/colors.csv. Needs
# `make band-crops`.
color-crops:
	uv run python scripts/make_color_crops.py

# Train the CNN color classifier (configs/color.yaml) into
# runs/color/<UTC time>/, with its temperature fitted on val. Needs
# `make setup-train` and `make color-crops`. EPOCHS=<n>, DEVICE=cpu|cuda|mps
# and WB=none|gray_world override the config; a smoke test:
# make train-color EPOCHS=1 DEVICE=cpu.
train-color:
	uv run python -m ohmsight.train.color $(if $(EPOCHS),--epochs $(EPOCHS)) $(if $(DEVICE),--device $(DEVICE)) $(if $(WB),--white-balance $(WB))

# Evaluate the color classifiers: the classical baseline under both white
# balance settings, and each CNN in WEIGHTS (space-separated best.pt paths).
# Real val crops by default, writing reports/color_metrics.json and
# reports/color_confusion.png; SPLIT=test uses the frozen test split (once, for
# the final models); DATA=synthetic uses the synthetic holdout and writes
# into runs/color/eval/<UTC time>/, not reports/.
eval-color:
	uv run python scripts/eval_color.py $(foreach w,$(WEIGHTS),--weights "$(w)") $(if $(SPLIT),--split $(SPLIT)) $(if $(DATA),--data $(DATA))

# Export the trained models to ONNX in models/ with model_manifest.json
# (needs `make setup-train`). Each of DETECTOR, BANDS and COLOR is a run's
# best.pt (runs/<model>/<UTC time>/weights/best.pt); INT8=1 also writes
# color_int8.onnx, the color classifier quantized to int8.
export-onnx:
	uv run python scripts/export_onnx.py --detector "$(DETECTOR)" --bands "$(BANDS)" --color "$(COLOR)" $(if $(INT8),--int8)

# Check the exported models against their PyTorch weights (the parity tests;
# they skip, saying why, without exported models or the train group).
parity:
	uv run pytest -m parity -v --no-cov

# Time the whole pipeline on the CPU with each ONNX Runtime threading setting
# (ONNX Runtime's default, the app's, and 4 threads with and without spinning)
# on 20 val photos with a resistor, never the test split. Writes
# reports/onnx_threading.json and onnx_threading.md
# (docs/decisions/0022-onnx-threading.md). Needs the exported models and ONNX
# Runtime (make setup-train). ROUNDS=<n> and RUNS=<n> override the defaults:
# 3 rounds of 40 timed runs per setting.
benchmark-onnx:
	uv run python scripts/benchmark_onnx.py $(if $(ROUNDS),--rounds $(ROUNDS)) $(if $(RUNS),--runs $(RUNS))

# Read each web sample photo (web/src/scan/samples/) with the app's pipeline,
# as the original file, as lossless PNG and as JPEG at several qualities, to
# see whether encoding it again changes the reading. Writes
# reports/encoding_check.json and encoding_check.md
# (docs/decisions/0028-live-picture.md). Needs the exported models.
encoding-check:
	uv run python scripts/check_encoding.py

# Where the large working files go (data/, runs/, mlruns/, models/: the
# repository, or OHMSIGHT_WORKDIR / configs/paths.yaml), how much room each
# stage needs and how much each drive has. Fails if no drive has enough room.
disk:
	uv run python scripts/disk_plan.py

# Time one epoch of each model with a local profile (configs/local/<profile>/)
# and estimate the full training: writes reports/csv/benchmark_<profile>.csv.
# PROFILE=gpu or cpu (default: gpu if PyTorch sees a CUDA GPU). Makes the
# synthetic images and crops first if they are missing or stale. Needs
# `make setup-train`. docs/local_training.md.
benchmark-local:
	uv run python -m ohmsight.train.local benchmark $(if $(PROFILE),--profile $(PROFILE))

# Train the three models on this PC, one after another, with a local profile:
# data, detector, bands, color. Logs: runs/local/<profile>/logs/<stage>.log.
# Resumable: Ctrl+C is safe, and running it again skips the finished stages and
# continues the stopped one from its last epoch. Never uses the test split.
# PROFILE=gpu or cpu (default: gpu if PyTorch sees a CUDA GPU). Run it in your
# own terminal; docs/local_training.md.
train-local:
	uv run python -m ohmsight.train.local run $(if $(PROFILE),--profile $(PROFILE))

# Write the training results as plain CSV files in reports/csv/: one file per
# model with a row per epoch, and final_summary.csv with a row per model (val
# metrics only). Uses each model's newest run, or DETECTOR, BANDS, COLOR: a
# run folder or its weights/best.pt. Columns: docs/reports_csv.md.
csv:
	uv run python scripts/export_training_csv.py $(if $(DETECTOR),--run detector="$(DETECTOR)") $(if $(BANDS),--run bands="$(BANDS)") $(if $(COLOR),--run color="$(COLOR)")

# Evaluate the whole system on the frozen test split and the real-world set:
# detection, band count, colors, end to end, ablations, latency and the worst
# failures (docs/decisions/0021-evaluation.md). Writes reports/metrics.json,
# evaluation.md, failures.md, failures.png, model_metrics_for_web.json and the
# metrics block of docs/MODEL_CARD.md. Needs the exported models
# (make export-onnx) and ONNX Runtime (make setup-train). Tunes nothing.
# RUNS=<n> sets the timed latency runs (default 200).
eval:
	uv run python scripts/evaluate.py $(if $(RUNS),--runs $(RUNS))

# Run the inference service (ohmsight.api) on http://127.0.0.1:8000, reloading
# when code in ohmsight/ changes. API docs: http://127.0.0.1:8000/api/docs.
# Needs the exported models (make export-onnx); it does not start without
# them, and says which file is missing. Settings: OHMSIGHT_API_* environment
# variables (README, API section). HOST=<address> and PORT=<n> override the
# address; uvicorn's access log is off because the service logs each request
# with its request ID instead (docs/decisions/0023-inference-service.md).
serve:
	uv run uvicorn ohmsight.api.app:create_app --factory --reload --reload-dir ohmsight --host $(or $(HOST),127.0.0.1) --port $(or $(PORT),8000) --no-access-log

# Install the web app's packages from web/package-lock.json (Node 22.22 or
# later). Set npm_config_cache to a drive with room first, as for uv.
web-setup:
	cd web && npm ci

# Run the web app's dev server on http://localhost:5173, reloading on change.
# It forwards /api, the WebSocket stream included, to the service: run
# make serve in another terminal (OHMSIGHT_API_URL=<url> forwards elsewhere).
# The design system is at /design. Checks: README, Web app section.
web:
	cd web && npm run dev

# Refresh the web app's API types after a change to the API's models: write
# web/src/api/openapi.json from ohmsight.api, then web/src/api/schema.ts
# from it. Tests on both sides fail while either file is out of date.
api-types:
	uv run python scripts/export_openapi.py
	cd web && npm run api:types
