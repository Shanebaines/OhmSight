"""Guard: no synthetic image may ever be in the val or test split.

Synthetic images are for training only (docs/decisions/0012). This test reads
the committed split lists in data/splits/ and fails if val or test lists a
synthetic image id. If synthetic images have been made on this machine
(data/synthetic/manifest.csv), it also checks that none of their ids is in
val or test, whatever the id looks like, and that each is marked synthetic
and train-only.
"""

import csv
from pathlib import Path

import pytest

from ohmsight.splits import is_synthetic, read_split

REPO = Path(__file__).resolve().parents[1]
SPLITS = REPO / "data" / "splits"
SYNTHETIC_MANIFEST = REPO / "data" / "synthetic" / "manifest.csv"


@pytest.mark.parametrize("split", ["val", "test"])
def test_no_synthetic_image_in_val_or_test(split):
    # read_split itself refuses a synthetic id in val or test; the explicit
    # check below still fails if that refusal were ever removed.
    ids = read_split(SPLITS, split)
    assert ids, f"data/splits/{split}.txt is empty"
    assert [image_id for image_id in ids if is_synthetic(image_id)] == []
    if SYNTHETIC_MANIFEST.is_file():
        with SYNTHETIC_MANIFEST.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        assert set(ids).isdisjoint(row["image_id"] for row in rows)
        for row in rows:
            assert is_synthetic(row["image_id"]), row["image_id"]
            assert (row["source"], row["split"]) == ("synthetic", "train")
