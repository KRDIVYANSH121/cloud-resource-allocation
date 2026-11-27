"""
Synthetic Knapsack Instance Generators (Martello-Toth & Pisinger benchmark suites).
Supports uncorrelated, weakly correlated, strongly correlated, inverse strongly correlated,
and subset-sum distributions.
"""

from __future__ import annotations
import math
import random
from typing import Optional
from cloud_resource_allocation.core.models import VMRequest, KnapsackInstance
from cloud_resource_allocation.core.seed_manager import SeedManager


def _validate_gen_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    return value


def generate_knapsack_instance(
    n: int,
    capacity: Optional[int] = None,
    distribution: str = "uncorrelated",
    capacity_ratio: float = 0.5,
    r_range: int = 100,
    offset: Optional[int] = None,
    seed: Optional[int] = None,
) -> KnapsackInstance:
    """
    Generates a KnapsackInstance with n requests under standard benchmark distributions.

    Args:
        n: Number of VM requests.
        capacity: Explicit capacity W (overrides capacity_ratio if provided).
        distribution: One of 'uncorrelated', 'weakly_correlated', 'strongly_correlated',
                      'inverse_strongly_correlated', 'subset_sum'.
        capacity_ratio: Fraction of total demand to set host capacity (if capacity is None).
        r_range: Maximum range R for demand generation (default: 100).
        offset: Offset for strongly correlated instances (default: r_range // 10).
        seed: Random seed for deterministic reproducibility.
    """
    n = _validate_gen_int(n, "n")
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if capacity is not None:
        capacity = _validate_gen_int(capacity, "capacity")
        if capacity < 0:
            raise ValueError(f"Knapsack capacity cannot be negative, got {capacity}")
    if isinstance(capacity_ratio, bool) or not isinstance(capacity_ratio, (int, float)):
        raise TypeError(
            f"capacity_ratio must be a real number (not bool), got {type(capacity_ratio).__name__}"
        )
    if not math.isfinite(capacity_ratio) or not (0.0 <= float(capacity_ratio) <= 1.0):
        raise ValueError(
            f"capacity_ratio must be finite and in [0.0, 1.0], got {capacity_ratio}"
        )
    r_range = _validate_gen_int(r_range, "r_range")
    if r_range < 1:
        raise ValueError(f"r_range must be >= 1, got {r_range}")
    if offset is not None:
        offset = _validate_gen_int(offset, "offset")
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset}")

    rng = SeedManager.get_rng(seed)
    requests = []
    r_tenth = offset if offset is not None else max(1, r_range // 10)

    dist = distribution.lower().replace("-", "_")

    for i in range(1, n + 1):
        if dist == "uncorrelated":
            w = rng.randint(1, r_range)
            v = float(rng.randint(1, r_range))
        elif dist in ("weakly_correlated", "weak"):
            w = rng.randint(1, r_range)
            v_low = max(1, w - r_tenth)
            v_high = w + r_tenth
            v = float(rng.randint(v_low, v_high))
        elif dist in ("strongly_correlated", "strong"):
            w = rng.randint(1, r_range)
            v = float(w + r_tenth)
        elif dist in ("inverse_strongly_correlated", "inverse_strong"):
            v_val = rng.randint(1, r_range)
            v = float(v_val)
            w = v_val + r_tenth
        elif dist in ("subset_sum", "subset"):
            w = rng.randint(1, r_range)
            v = float(w)
        else:
            raise ValueError(
                f"Unknown distribution '{distribution}'. Expected one of: "
                f"'uncorrelated', 'weakly_correlated', 'strongly_correlated', "
                f"'inverse_strongly_correlated', 'subset_sum'."
            )

        requests.append(VMRequest(id=i, demand=w, value=v))

    total_demand = sum(r.demand for r in requests)
    if capacity is None:
        eff_capacity = (
            0
            if float(capacity_ratio) == 0.0
            else max(1, int(round(total_demand * float(capacity_ratio))))
        )
    else:
        eff_capacity = capacity

    return KnapsackInstance(requests=requests, capacity=eff_capacity)


def generate_uncorrelated(
    n: int,
    capacity: Optional[int] = None,
    r_range: int = 100,
    seed: Optional[int] = None,
    capacity_ratio: float = 0.5,
) -> KnapsackInstance:
    """Convenience generator for uncorrelated knapsack instances."""
    return generate_knapsack_instance(
        n=n,
        capacity=capacity,
        distribution="uncorrelated",
        capacity_ratio=capacity_ratio,
        r_range=r_range,
        seed=seed,
    )


def generate_weakly_correlated(
    n: int,
    capacity: Optional[int] = None,
    r_range: int = 100,
    seed: Optional[int] = None,
    capacity_ratio: float = 0.5,
) -> KnapsackInstance:
    """Convenience generator for weakly correlated knapsack instances."""
    return generate_knapsack_instance(
        n=n,
        capacity=capacity,
        distribution="weakly_correlated",
        capacity_ratio=capacity_ratio,
        r_range=r_range,
        seed=seed,
    )


def generate_strongly_correlated(
    n: int,
    capacity: Optional[int] = None,
    offset: Optional[int] = None,
    r_range: int = 100,
    seed: Optional[int] = None,
    capacity_ratio: float = 0.5,
) -> KnapsackInstance:
    """Convenience generator for strongly correlated knapsack instances."""
    return generate_knapsack_instance(
        n=n,
        capacity=capacity,
        distribution="strongly_correlated",
        capacity_ratio=capacity_ratio,
        offset=offset,
        r_range=r_range,
        seed=seed,
    )


def generate_inverse_strongly_correlated(
    n: int,
    capacity: Optional[int] = None,
    offset: Optional[int] = None,
    r_range: int = 100,
    seed: Optional[int] = None,
    capacity_ratio: float = 0.5,
) -> KnapsackInstance:
    """Convenience generator for inverse strongly correlated knapsack instances (v_i ~ U[1, R], w_i = v_i + K)."""
    return generate_knapsack_instance(
        n=n,
        capacity=capacity,
        distribution="inverse_strongly_correlated",
        capacity_ratio=capacity_ratio,
        offset=offset,
        r_range=r_range,
        seed=seed,
    )


def generate_subset_sum(
    n: int,
    capacity: Optional[int] = None,
    r_range: int = 100,
    seed: Optional[int] = None,
    capacity_ratio: float = 0.5,
) -> KnapsackInstance:
    """Convenience generator for subset-sum knapsack instances (v_i == w_i)."""
    return generate_knapsack_instance(
        n=n,
        capacity=capacity,
        distribution="subset_sum",
        capacity_ratio=capacity_ratio,
        r_range=r_range,
        seed=seed,
    )
