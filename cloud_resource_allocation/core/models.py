"""
Core data models for Cloud Resource Allocation.
Provides immutable dataclasses for VM requests, knapsack instances,
job intervals, interval instances, and solver results.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import Any, List, Dict, Optional


def _validate_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    return value


def _validate_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number (int or float, not bool), got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value}")
    return val


@dataclass(frozen=True)
class VMRequest:
    """Represents an incoming VM resource allocation request."""
    id: int
    demand: int
    value: float

    def __post_init__(self) -> None:
        _validate_int(self.id, "VMRequest id")
        demand = _validate_int(self.demand, "VMRequest demand")
        if demand <= 0:
            raise ValueError(f"VMRequest demand must be positive, got {self.demand}")
        value = _validate_finite_number(self.value, "VMRequest value")
        if value <= 0:
            raise ValueError(f"VMRequest value must be positive, got {self.value}")

    @property
    def density(self) -> float:
        """Value per unit resource demand."""
        return self.value / self.demand


@dataclass(frozen=True)
class KnapsackInstance:
    """Represents a spatial resource packing instance."""
    requests: List[VMRequest]
    capacity: int

    def __post_init__(self) -> None:
        capacity = _validate_int(self.capacity, "Knapsack capacity")
        if capacity < 0:
            raise ValueError(f"Knapsack capacity cannot be negative, got {self.capacity}")
        seen_ids: set[int] = set()
        for req in self.requests:
            if not isinstance(req, VMRequest):
                raise TypeError(
                    f"KnapsackInstance requests must contain VMRequest, got {type(req).__name__}"
                )
            if req.id in seen_ids:
                raise ValueError(f"Duplicate VMRequest id {req.id} in KnapsackInstance")
            seen_ids.add(req.id)

    @property
    def total_demand(self) -> int:
        return sum(r.demand for r in self.requests)

    @property
    def total_value(self) -> float:
        return sum(r.value for r in self.requests)

    @property
    def n(self) -> int:
        return len(self.requests)


@dataclass
class AllocationResult:
    """Result of a spatial resource allocation solver."""
    selected_ids: List[int]
    total_demand: int
    total_value: float
    execution_time_ns: int
    is_exact: bool
    fractional_allocations: Dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class JobInterval:
    """Represents a temporal job execution interval request."""
    id: int
    start: float
    finish: float
    weight: float

    def __post_init__(self) -> None:
        _validate_int(self.id, "JobInterval id")
        start = _validate_finite_number(self.start, "JobInterval start")
        finish = _validate_finite_number(self.finish, "JobInterval finish")
        if start >= finish:
            raise ValueError(
                f"JobInterval start must be strictly less than finish: start={self.start}, finish={self.finish}"
            )
        weight = _validate_finite_number(self.weight, "JobInterval weight")
        if weight <= 0:
            raise ValueError(f"JobInterval weight must be positive, got {self.weight}")

    @property
    def duration(self) -> float:
        return self.finish - self.start

    @property
    def density(self) -> float:
        """Weight per unit duration."""
        return self.weight / self.duration


@dataclass(frozen=True)
class IntervalInstance:
    """Represents a temporal job scheduling instance."""
    jobs: List[JobInterval]

    def __post_init__(self) -> None:
        seen_ids: set[int] = set()
        for job in self.jobs:
            if not isinstance(job, JobInterval):
                raise TypeError(
                    f"IntervalInstance jobs must contain JobInterval, got {type(job).__name__}"
                )
            if job.id in seen_ids:
                raise ValueError(f"Duplicate JobInterval id {job.id} in IntervalInstance")
            seen_ids.add(job.id)

    @property
    def n(self) -> int:
        return len(self.jobs)

    @property
    def total_weight(self) -> float:
        return sum(j.weight for j in self.jobs)


@dataclass
class IntervalResult:
    """Result of a temporal interval scheduling solver."""
    selected_ids: List[int]
    total_weight: float
    execution_time_ns: int
    is_exact: bool


@dataclass
class PartitioningResult:
    """Result of a multi-machine interval partitioning solver."""
    machines: Dict[int, List[int]]
    num_machines: int
    max_concurrency: int
    utilization: float
    execution_time_ns: int
    is_exact: bool = True
