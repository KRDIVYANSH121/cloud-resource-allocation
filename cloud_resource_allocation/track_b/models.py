"""
Track B (Temporal Scheduling / Weighted Interval Scheduling) data models.
Re-exports core models for Track B.
"""

from cloud_resource_allocation.core.models import (
    JobInterval,
    IntervalInstance,
    IntervalResult,
    PartitioningResult,
)

__all__ = [
    "JobInterval",
    "IntervalInstance",
    "IntervalResult",
    "PartitioningResult",
]
