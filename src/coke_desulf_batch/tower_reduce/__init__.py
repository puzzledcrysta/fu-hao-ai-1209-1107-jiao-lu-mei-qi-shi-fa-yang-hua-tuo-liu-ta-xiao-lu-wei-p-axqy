"""Deterministic exact-precision multi-stage reducer guaranteeing 5-way parity."""

from .contracts import (
    ParityComparison,
    ShardReduction,
    TowerReductionResult,
)
from .service import (
    TowerReduceService,
    canonical_sample_key,
    compare_reductions,
)

__all__ = [
    "ParityComparison",
    "ShardReduction",
    "TowerReduceService",
    "TowerReductionResult",
    "canonical_sample_key",
    "compare_reductions",
]
