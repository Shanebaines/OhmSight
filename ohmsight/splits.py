"""Read the train/val/test lists, and refuse to run if the test list changed.

``scripts/dedupe_and_split.py`` writes ``data/splits/{train,val,test}.txt``
(one image id per line) and freezes the test list in ``test.sha256``. Every
script that trains, tunes or evaluates reads its lists with
:func:`read_split`, which checks the frozen test list first: a changed test
list stops the script with a loud error instead of silently giving numbers
that cannot be compared. Why: docs/decisions/0010-group-split-no-leakage.md.
"""

import hashlib
from pathlib import Path
from typing import Final

SPLITS: Final = ("train", "val", "test")
FROZEN_FILE: Final = "test.sha256"
TEST_FILE: Final = "test.txt"


class FrozenSplitError(RuntimeError):
    """The frozen test list is missing or no longer matches its checksum."""


def digest(data: bytes) -> str:
    """Return the sha256 of a split list's bytes, as hex."""
    return hashlib.sha256(data).hexdigest()


def frozen_line(data: bytes) -> str:
    """Return the ``test.sha256`` line for a test list, in sha256sum format.

    ``sha256sum -c test.sha256``, run inside the splits folder, checks it.
    """
    return f"{digest(data)}  {TEST_FILE}\n"


def _read_list(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]


def read_split(folder: Path, name: str) -> list[str]:
    """Check the frozen test list, then return one split's image ids.

    The check runs for every split, not only for test: if the test list
    changed, the split was redone and train and val cannot be trusted either.

    Args:
        folder: The splits folder, normally ``data/splits``.
        name: ``train``, ``val`` or ``test``.

    Returns:
        The image ids, in file order.

    Raises:
        ValueError: If ``name`` is not a split name.
        FrozenSplitError: If the frozen test list is missing or changed.
        FileNotFoundError: If the list does not exist.
    """
    if name not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}, got {name!r}")
    verify_frozen_test(folder)
    return _read_list(folder / f"{name}.txt")


def verify_frozen_test(folder: Path) -> list[str]:
    """Check the test list against its frozen checksum; return its image ids.

    Args:
        folder: The splits folder, normally ``data/splits``.

    Returns:
        The test image ids.

    Raises:
        FrozenSplitError: If ``test.sha256`` or ``test.txt`` is missing, or
            the list's sha256 differs from the frozen one. The message says
            how to recover.
    """
    frozen_path = folder / FROZEN_FILE
    test_path = folder / TEST_FILE
    if not frozen_path.is_file():
        raise FrozenSplitError(
            f"The test split is not frozen: {frozen_path} is missing. Run"
            " `make split` once to create and freeze the splits."
        )
    if not test_path.is_file():
        raise FrozenSplitError(
            f"FROZEN TEST SPLIT MISSING: {test_path} is gone but {frozen_path}"
            " exists. Restore test.txt (it is committed in git)."
        )
    expected = frozen_path.read_text(encoding="utf-8").split()[:1]
    actual = digest(test_path.read_bytes())
    if expected != [actual]:
        raise FrozenSplitError(
            f"FROZEN TEST SPLIT CHANGED: the sha256 of {test_path} is {actual},"
            f" but {frozen_path} says {expected[0] if expected else '(empty)'}."
            " The test split must never change once frozen. Restore test.txt"
            " from git. Only if no model has been tuned or evaluated on it yet,"
            " re-split on purpose with `make split REFREEZE=1`."
        )
    return _read_list(test_path)
