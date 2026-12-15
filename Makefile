# OhmSight developer commands: run `make <target>`.
# Each recipe line is a plain command, so it works whether make uses
# cmd.exe (Windows) or sh (Linux, macOS, Git Bash).

.PHONY: setup lint format typecheck test \
	setup-train check-augmentation eval-detector band-crops eval-bands \
	color-crops eval-color \
	audit convert crop-samples split verify-split validate-real-world synthetic \
	train-detector train-bands train-color eval serve web

# Create .venv from uv.lock (fails if the lockfile is out of date)
# and install the git pre-commit hook.
setup:
	uv sync --locked
	uv run pre-commit install

# Also install the training libraries (the train group: PyTorch, Ultralytics,
# MLflow, ...). Run it instead of setup on a training machine; running setup
# afterwards removes them again. GPU training on Colab or Kaggle: docs/colab.md.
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

# Reserved for later steps.
eval serve web:
	@echo $@: not implemented yet
