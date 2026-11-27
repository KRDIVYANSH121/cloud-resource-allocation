"""
Cloud Resource Allocation Framework
Dual-Perspective Spatial Capacity Packing and Temporal Interval Scheduling
"""

__version__ = "0.1.0"

from cloud_resource_allocation.core.models import (
    VMRequest,
    KnapsackInstance,
    AllocationResult,
    JobInterval,
    IntervalInstance,
    IntervalResult,
    PartitioningResult,
)
from cloud_resource_allocation.core.seed_manager import SeedManager
from cloud_resource_allocation.core.oracle_verifier import OracleVerifier

__all__ = [
    "VMRequest",
    "KnapsackInstance",
    "AllocationResult",
    "JobInterval",
    "IntervalInstance",
    "IntervalResult",
    "PartitioningResult",
    "SeedManager",
    "OracleVerifier",
]
