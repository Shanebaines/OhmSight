"""The decoder imports only the standard library and itself: no ML imports."""

import ast
import sys
from pathlib import Path

import pytest

import ohmsight.decode

DECODE_DIR = Path(ohmsight.decode.__file__).parent


def imported_top_level_modules(path: Path) -> set[str]:
    modules = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.add(node.module.split(".")[0])
    return modules


@pytest.mark.parametrize(
    "path", sorted(DECODE_DIR.glob("*.py")), ids=lambda path: path.name
)
def test_decode_imports_only_the_standard_library(path: Path) -> None:
    allowed = sys.stdlib_module_names | {"ohmsight"}
    assert imported_top_level_modules(path) <= allowed
