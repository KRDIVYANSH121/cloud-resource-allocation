"""
Track A (Spatial Resource Packing / Knapsack) data models.
Re-exports core models for Track A.
"""

from cloud_resource_allocation.core.models import (
    VMRequest,
    KnapsackInstance,
    AllocationResult,
)

__all__ = [
    "VMRequest",
    "KnapsackInstance",
    "AllocationResult",
]
