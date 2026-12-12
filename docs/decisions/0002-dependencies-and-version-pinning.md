# 0002: Where dependencies live and how they are pinned

- Date: 2026-12-13
- Status: accepted

## What

- Runtime dependencies (numpy, pillow) are in `[project].dependencies` in
  `pyproject.toml`, so they install with the `ohmsight` package.
- Everything else is a uv dependency group: `dev` (tests, lint, type
  checking, git hooks), `train` and `serve` (empty until those steps).
  `uv sync` installs the package plus `dev`.
- `pyproject.toml` states minimum versions. `uv.lock` pins the exact version
  of every package, including indirect ones. `uv.lock` is committed, and
  `make setup` installs from it with `uv sync --locked`.
- The ruff `rev` in `.pre-commit-config.yaml` matches the ruff version in
  `uv.lock`.

## Why

- Anyone who installs ohmsight gets what it needs to run. Training libraries
  stay out of environments that do not train.
- The lockfile makes every machine (yours, CI, a server) run the same
  versions, so results can be reproduced. `--locked` fails loudly when
  `pyproject.toml` and `uv.lock` disagree, instead of quietly re-resolving.
- Two ruff versions can format the same code differently. Matching them
  stops the git hook and `make lint` from disagreeing.

## Alternatives rejected

- **numpy and pillow in a `core` dependency group**: groups are not part of
  the installed package, so `pip install ohmsight` would miss them.
- **Exact `==` pins in `pyproject.toml`**: duplicates the lockfile and makes
  every upgrade a manual edit.
- **pip with `requirements.txt`**: does not pin indirect dependencies without
  an extra tool; uv does it in one tool and is what the brief chose.

## Consequences

- Add packages with `uv add <pkg>` (or `uv add --group train <pkg>`), so the
  lockfile changes in the same commit. Commit both files.
- When ruff is upgraded, update the `rev` in `.pre-commit-config.yaml` too.
