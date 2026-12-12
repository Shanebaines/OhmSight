"""Smoke test: the package imports and exposes its version."""

from importlib.metadata import version

import ohmsight


def test_package_exposes_version() -> None:
    assert ohmsight.__version__ == version("ohmsight")
