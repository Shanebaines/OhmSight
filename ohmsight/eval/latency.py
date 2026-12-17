"""Latency statistics: the median and 95th percentile of repeated runs.

The percentile is numpy's default ("linear"): with the n times sorted, the
q-th percentile is at rank q / 100 * (n - 1), interpolated between the two
nearest times. For 1, 2, ..., 10 ms the median is 5.5 ms and the 95th
percentile 9.55 ms. Why: docs/decisions/0021-evaluation.md.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LatencyStats:
    """The times of one stage over repeated runs, in milliseconds.

    Attributes:
        runs: Runs the stage ran in.
        median_ms: The 50th percentile.
        p95_ms: The 95th percentile.
        mean_ms: The mean.
        min_ms: The fastest run.
        max_ms: The slowest run.
    """

    runs: int
    median_ms: float
    p95_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float


def latency_stats(samples: Sequence[float]) -> LatencyStats:
    """Summarize the times of one stage.

    Raises:
        ValueError: If there is no time, or one is negative or not finite.
    """
    times = np.asarray(samples, dtype=np.float64)
    if times.ndim != 1 or not len(times):
        raise ValueError("need at least one time")
    if not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("times must be finite and not negative")
    median, p95 = np.percentile(times, [50, 95])
    return LatencyStats(
        runs=len(times),
        median_ms=float(median),
        p95_ms=float(p95),
        mean_ms=float(times.mean()),
        min_ms=float(np.min(times)),
        max_ms=float(np.max(times)),
    )


def stage_stats(
    runs: Iterable[Mapping[str, float]], stages: Sequence[str]
) -> dict[str, LatencyStats]:
    """Summarize each stage over the runs it ran in.

    Args:
        runs: Per run, the milliseconds of each stage that ran
            (``PipelineResult.timings``).
        stages: The stages to summarize, in order.

    Returns:
        The stats of each stage that ran at least once, in ``stages`` order.
    """
    times: dict[str, list[float]] = {stage: [] for stage in stages}
    for run in runs:
        for stage in stages:
            if stage in run:
                times[stage].append(run[stage])
    return {stage: latency_stats(t) for stage, t in times.items() if t}
