"""Shift-invariant feature scaling, sentinel isolation, and formula version pinning."""

from .contracts import (
    FEATURE_ORDER,
    FeatureNormStats,
    FormulaPinMismatchError,
    NormalizedMicroBatch,
    NormalizedSpraySample,
)
from .service import (
    AlkaliNormService,
    compute_shift_invariant_stats,
    extract_raw_features,
    is_analyzer_sentinel,
)

__all__ = [
    "AlkaliNormService",
    "FEATURE_ORDER",
    "FeatureNormStats",
    "FormulaPinMismatchError",
    "NormalizedMicroBatch",
    "NormalizedSpraySample",
    "compute_shift_invariant_stats",
    "extract_raw_features",
    "is_analyzer_sentinel",
]
