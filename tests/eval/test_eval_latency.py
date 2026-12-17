"""Tests for ohmsight.eval.latency on times computed by hand."""

import math

import pytest

from ohmsight.eval.latency import latency_stats, stage_stats


def test_one_to_ten_milliseconds():
    stats = latency_stats([10, 1, 9, 2, 8, 3, 7, 4, 6, 5])
    assert stats.runs == 10
    assert stats.median_ms == pytest.approx(5.5)
    # Rank 0.95 x 9 = 8.55: between 9 and 10 ms.
    assert stats.p95_ms == pytest.approx(9.55)
    assert stats.mean_ms == pytest.approx(5.5)
    assert (stats.min_ms, stats.max_ms) == (1.0, 10.0)


def test_one_run():
    stats = latency_stats([3.0])
    assert stats.median_ms == stats.p95_ms == 3.0


@pytest.mark.parametrize("bad", [[], [1.0, -1.0], [math.nan], [[1.0]]])
def test_bad_times_are_refused(bad):
    with pytest.raises(ValueError, match="time"):
        latency_stats(bad)


def test_each_stage_over_the_runs_it_ran_in():
    runs = [
        {"detect": 10.0, "bands": 4.0, "total": 20.0},
        {"detect": 20.0, "total": 25.0},
        {"detect": 30.0, "bands": 6.0, "total": 40.0},
    ]
    stats = stage_stats(runs, ("detect", "bands", "color", "total"))
    assert list(stats) == ["detect", "bands", "total"]  # color never ran
    assert stats["detect"].median_ms == 20.0
    assert stats["bands"].runs == 2
    assert stats["bands"].median_ms == 5.0
    assert stats["total"].p95_ms == pytest.approx(38.5)  # rank 1.9: 25 + 0.9 x 15
