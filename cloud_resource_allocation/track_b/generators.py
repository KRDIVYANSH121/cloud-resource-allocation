"""
Synthetic Interval Instance Generators for Track B (Weighted Interval Scheduling).
Supports uniform, bursty (Pareto), and duration-correlated workloads.
"""

from __future__ import annotations
import math
import random
from typing import Optional
from cloud_resource_allocation.core.models import JobInterval, IntervalInstance
from cloud_resource_allocation.core.seed_manager import SeedManager


def generate_interval_instance(
    n: int,
    distribution: str = "uniform",
    time_horizon: float = 100.0,
    max_duration: float = 20.0,
    seed: Optional[int] = None,
    unweighted: bool = False,
) -> IntervalInstance:
    """
    Generates an IntervalInstance with n jobs under various scheduling workload patterns.

    Args:
        n: Number of job requests.
        distribution: One of 'uniform', 'bursty', 'pareto', 'correlated'.
        time_horizon: Maximum start time span.
        max_duration: Maximum job duration.
        seed: Random seed for deterministic reproducibility.
        unweighted: If True, sets all job weights to 1.0.
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an int (not bool), got {type(n).__name__}")
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if isinstance(time_horizon, bool) or not isinstance(time_horizon, (int, float)):
        raise TypeError(
            f"time_horizon must be a real number (not bool), got {type(time_horizon).__name__}"
        )
    if not math.isfinite(time_horizon) or float(time_horizon) <= 0.0:
        raise ValueError(f"time_horizon must be finite and > 0, got {time_horizon}")
    if isinstance(max_duration, bool) or not isinstance(max_duration, (int, float)):
        raise TypeError(
            f"max_duration must be a real number (not bool), got {type(max_duration).__name__}"
        )
    if not math.isfinite(max_duration) or float(max_duration) <= 0.0:
        raise ValueError(f"max_duration must be finite and > 0, got {max_duration}")

    rng = SeedManager.get_rng(seed)
    jobs = []
    dist = distribution.lower().replace("-", "_")
    use_rounded = (max_duration >= 1.0 and time_horizon >= 1.0)

    def _sample_duration() -> float:
        if max_duration >= 1.0:
            return round(rng.uniform(1.0, max_duration), 2)
        return rng.uniform(0.1 * max_duration, max_duration)

    def _make_finish(s: float, dur: float) -> float:
        if use_rounded:
            return round(s + dur, 2)
        f = s + dur
        if f - s > max_duration:
            cand = math.nextafter(f, -math.inf)
            if cand > s:
                f = cand
        if f <= s:
            f = math.nextafter(s, math.inf)
        return f

    for i in range(1, n + 1):
        if dist == "uniform":
            raw_s = rng.uniform(0.0, time_horizon)
            s = round(raw_s, 2) if time_horizon >= 1.0 else raw_s
            dur = _sample_duration()
            f = _make_finish(s, dur)
            w = 1.0 if unweighted else round(rng.uniform(10.0, 100.0), 2)

        elif dist in ("bursty", "pareto", "burst"):
            # Pareto burst arrivals
            burst_offset = rng.paretovariate(alpha=1.5)
            raw_s = (burst_offset * 5.0) % time_horizon
            s = round(raw_s, 2) if time_horizon >= 1.0 else raw_s
            dur = _sample_duration()
            f = _make_finish(s, dur)
            w = 1.0 if unweighted else round(rng.uniform(5.0, 50.0), 2)

        elif dist == "correlated":
            raw_s = rng.uniform(0.0, time_horizon)
            s = round(raw_s, 2) if time_horizon >= 1.0 else raw_s
            dur = _sample_duration()
            f = _make_finish(s, dur)
            if unweighted:
                w = 1.0
            else:
                raw_w = round(dur * 5.0 + rng.uniform(0.0, 10.0), 2)
                w = raw_w if raw_w > 0.0 else max(0.01, dur * 5.0)

        else:
            raise ValueError(
                f"Unknown distribution '{distribution}'. Expected one of: "
                f"'uniform', 'bursty', 'pareto', 'correlated'."
            )

        jobs.append(JobInterval(id=i, start=s, finish=f, weight=w))

    return IntervalInstance(jobs=jobs)


def generate_uniform_intervals(
    n: int,
    time_horizon: float = 100.0,
    max_duration: float = 20.0,
    seed: Optional[int] = None,
    unweighted: bool = False,
) -> IntervalInstance:
    """Convenience generator for uniform interval scheduling instances."""
    return generate_interval_instance(
        n=n,
        distribution="uniform",
        time_horizon=time_horizon,
        max_duration=max_duration,
        seed=seed,
        unweighted=unweighted,
    )


def generate_pareto_intervals(
    n: int,
    time_horizon: float = 100.0,
    max_duration: float = 20.0,
    seed: Optional[int] = None,
    unweighted: bool = False,
) -> IntervalInstance:
    """Convenience generator for bursty (Pareto) interval scheduling instances."""
    return generate_interval_instance(
        n=n,
        distribution="pareto",
        time_horizon=time_horizon,
        max_duration=max_duration,
        seed=seed,
        unweighted=unweighted,
    )


def generate_correlated_intervals(
    n: int,
    time_horizon: float = 100.0,
    max_duration: float = 20.0,
    seed: Optional[int] = None,
    unweighted: bool = False,
) -> IntervalInstance:
    """Convenience generator for duration-correlated interval scheduling instances."""
    return generate_interval_instance(
        n=n,
        distribution="correlated",
        time_horizon=time_horizon,
        max_duration=max_duration,
        seed=seed,
        unweighted=unweighted,
    )
