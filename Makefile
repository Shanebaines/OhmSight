# OhmSight developer commands: run `make <target>`.
# Each recipe line is a plain command, so it works whether make uses
# cmd.exe (Windows) or sh (Linux, macOS, Git Bash).

.PHONY: setup lint format typecheck test \
	audit convert crop-samples train-detector train-bands train-color eval serve web

# Create .venv from uv.lock (fails if the lockfile is out of date)
# and install the git pre-commit hook.
setup:
	uv sync --locked
	uv run pre-commit install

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

# Reserved for later steps.
train-detector train-bands train-color eval serve web:
	@echo $@: not implemented yet
