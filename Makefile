# OhmSight developer commands: run `make <target>`.
# Each recipe line is a plain command, so it works whether make uses
# cmd.exe (Windows) or sh (Linux, macOS, Git Bash).

.PHONY: setup lint format typecheck test \
	audit train-detector train-bands train-color eval serve web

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

# Reserved for later steps.
train-detector train-bands train-color eval serve web:
	@echo $@: not implemented yet
