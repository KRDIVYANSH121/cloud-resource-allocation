"""
Centralized Seed Manager for deterministic pseudo-random number generation.
Guarantees reproducible experimental runs across all tracks and benchmarks.
"""

from __future__ import annotations
import hashlib
import random
from typing import Optional


class SeedManager:
    """Manages global and localized random number generator state."""

    _current_seed: Optional[int] = None

    @classmethod
    def set_seed(cls, seed: int) -> None:
        """Sets the global random seed for the standard random module."""
        cls._current_seed = seed
        random.seed(seed)

    @classmethod
    def get_seed(cls) -> Optional[int]:
        """Returns the last set global seed."""
        return cls._current_seed

    @classmethod
    def derive_seed(cls, base_seed: int, run_idx: int, stage: str) -> int:
        """
        Derives a deterministic, statistically independent child seed
        from a base seed, run index, and stage label using SHA-256.
        """
        token = f"{base_seed}:{run_idx}:{stage}".encode("utf-8")
        digest = hashlib.sha256(token).hexdigest()
        # Constrain to a positive 31-bit integer suitable for random.seed
        return int(digest[:8], 16) & 0x7FFFFFFF

    @classmethod
    def get_rng(cls, seed: Optional[int] = None) -> random.Random:
        """Returns an isolated random.Random instance seeded deterministically."""
        rng = random.Random()
        if seed is not None:
            rng.seed(seed)
        elif cls._current_seed is not None:
            rng.seed(cls._current_seed)
        return rng
