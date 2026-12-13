# 0004: Continuous integration with GitHub Actions and uv

- Date: 2026-12-13
- Status: accepted

## What

`.github/workflows/ci.yml` runs on every push and pull request. One job,
`python`, runs on `ubuntu-latest` once for Python 3.11 and once for 3.12:

1. install uv (pinned to the version used locally) with its download cache;
2. `uv sync --locked` to install exactly what `uv.lock` lists;
3. `ruff check`, `ruff format --check`, `mypy`, then `pytest` with coverage;
4. upload `coverage.xml` and `htmlcov/` as an artifact named
   `coverage-py3.11` or `coverage-py3.12`.

The workflow has read-only permissions. Each action is pinned to a full
commit SHA, with the version in a comment. A commented `web` job marks where
the React app's checks will go.

## Why

- The lockfile and the pinned uv version make CI install the same packages
  as your machine. A failure in CI then points at the code, not at different
  package versions.
- 3.11 is the oldest version `pyproject.toml` allows (`requires-python`), and
  3.12 is the one used for development (`.python-version`). Testing both
  catches code that only works on the newer one.
- One step per check, so the run page shows which check failed.
- A tag such as `v7` can be moved to point at different code, so a
  compromised action could change what CI runs. A commit SHA cannot change.
- Nothing in CI needs `data/`, `models/` or a GPU. Those are not in git, and
  CI should stay fast and free.

## Alternatives rejected

- **Run `make lint typecheck test` in CI**: one step hides which check
  failed, and CI needs extra flags (ruff annotations, coverage files).
  The cost: the commands in `ci.yml` and the `Makefile` must be kept in step.
- **actions/setup-python with pip**: pip does not install from `uv.lock`, so
  CI could get different versions than your machine.
- **tox or nox**: a second tool for something uv and a matrix already do.
- **Codecov or a similar service**: needs an account and a token. The
  artifact is enough until coverage is tracked over time.
- **Actions pinned by tag (`@v7`)**: simpler to read, but the code behind a
  tag can change (see Why).

## Consequences

- When you upgrade uv locally, change `version:` in `ci.yml` too.
- Pinned SHAs do not update themselves. Update them by hand, or add
  Dependabot for GitHub Actions in a later step.
- Download the coverage report from the run's Summary page, under Artifacts.
- The web app step adds the `web` job.
