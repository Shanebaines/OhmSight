"""Tests for ohmsight.splits: reading split lists and the frozen test check."""

import pytest

from ohmsight import splits


@pytest.fixture
def frozen(tmp_path):
    data = b"a-000000000001\nb-000000000002\n"
    (tmp_path / "test.txt").write_bytes(data)
    (tmp_path / "test.sha256").write_text(splits.frozen_line(data))
    return tmp_path


def test_frozen_line_is_sha256sum_format():
    line = splits.frozen_line(b"x\n")
    assert line == f"{splits.digest(b'x' + bytes([10]))}  test.txt\n"
    assert len(line.split()[0]) == 64


def test_verify_returns_the_test_ids(frozen):
    assert splits.verify_frozen_test(frozen) == ["a-000000000001", "b-000000000002"]


@pytest.mark.parametrize(
    "change",
    [
        b"a-000000000001\n",  # an image removed
        b"a-000000000001\nb-000000000002\nc-000000000003\n",  # one added
        b"b-000000000002\na-000000000001\n",  # reordered
        b"a-000000000001\nb-000000000002",  # even the final newline
    ],
)
def test_verify_catches_a_modified_test_list(frozen, change):
    (frozen / "test.txt").write_bytes(change)
    with pytest.raises(splits.FrozenSplitError, match="FROZEN TEST SPLIT CHANGED"):
        splits.verify_frozen_test(frozen)


def test_verify_catches_an_edited_checksum(frozen):
    (frozen / "test.sha256").write_text("0" * 64 + "  test.txt\n")
    with pytest.raises(splits.FrozenSplitError, match="CHANGED"):
        splits.verify_frozen_test(frozen)


def test_verify_catches_an_empty_checksum_file(frozen):
    (frozen / "test.sha256").write_text("")
    with pytest.raises(splits.FrozenSplitError, match=r"says \(empty\)"):
        splits.verify_frozen_test(frozen)


def test_verify_needs_both_files(frozen):
    (frozen / "test.txt").unlink()
    with pytest.raises(splits.FrozenSplitError, match="MISSING"):
        splits.verify_frozen_test(frozen)
    (frozen / "test.sha256").unlink()
    with pytest.raises(splits.FrozenSplitError, match="not frozen"):
        splits.verify_frozen_test(frozen)


def test_read_split(frozen):
    (frozen / "train.txt").write_text("x-1\n\n y-2 \n")
    assert splits.read_split(frozen, "train") == ["x-1", "y-2"]
    assert splits.read_split(frozen, "test") == ["a-000000000001", "b-000000000002"]
    with pytest.raises(ValueError, match="split must be one of"):
        splits.read_split(frozen, "validation")
    with pytest.raises(FileNotFoundError):
        splits.read_split(frozen, "val")


@pytest.mark.parametrize("name", splits.SPLITS)
def test_read_split_refuses_every_list_once_test_changed(frozen, name):
    """A later script reading even train stops if the test list changed."""
    (frozen / "train.txt").write_text("x-1\n")
    (frozen / "val.txt").write_text("y-1\n")
    (frozen / "test.txt").write_text("a-000000000001\n")
    with pytest.raises(splits.FrozenSplitError, match="FROZEN TEST SPLIT CHANGED"):
        splits.read_split(frozen, name)


def test_is_synthetic_tells_synthetic_ids_from_real_ones():
    assert splits.is_synthetic("synthetic-0-000001")
    assert not splits.is_synthetic("datasets-302da781faf5")
    assert not splits.is_synthetic("a-synthetic-1")


def test_read_split_allows_synthetic_images_in_train(frozen):
    (frozen / "train.txt").write_text("x-1\nsynthetic-0-000001\n")
    assert splits.read_split(frozen, "train") == ["x-1", "synthetic-0-000001"]


def test_read_split_refuses_synthetic_images_in_val(frozen):
    (frozen / "val.txt").write_text("y-1\nsynthetic-0-000001\nsynthetic-0-000002\n")
    with pytest.raises(
        splits.SyntheticSplitError,
        match=r"SYNTHETIC IMAGE IN VAL: .* lists 2 synthetic image\(s\), such as"
        r" synthetic-0-000001\. Synthetic images are for training only",
    ):
        splits.read_split(frozen, "val")


def test_read_split_refuses_synthetic_images_in_test(tmp_path):
    data = b"a-000000000001\nsynthetic-0-000003\n"
    (tmp_path / "test.txt").write_bytes(data)
    (tmp_path / "test.sha256").write_text(splits.frozen_line(data))
    with pytest.raises(splits.SyntheticSplitError, match="SYNTHETIC IMAGE IN TEST"):
        splits.read_split(tmp_path, "test")
