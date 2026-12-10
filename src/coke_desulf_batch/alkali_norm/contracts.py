"""Contracts for shift-invariant alkali/gas feature normalization."""

from __future__ import annotations

from dataclasses import asdict, dataclass

FEATURE_ORDER: tuple[str, ...] = (
    "inlet_h2s_mg_nm3",
    "alkali_ph",
    "catalyst_conc_ppm",
    "gas_flow_k_nm3h",
    "liquid_gas_ratio",
    "tower_temp_c",
)


class FormulaPinMismatchError(RuntimeError):
    """Raised when normalization targets a stale or rolled-back formula version."""


@dataclass(frozen=True)
class FeatureNormStats:
    """Shift-invariant weighted statistics for a single tower process feature."""

    feature_name: str
    active_count: int
    mean: float
    variance: float
    scale: float
    shift_anchor: float
    zero_variance_guarded: bool
    sentinel_replaced_count: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class NormalizedSpraySample:
    """Normalized spray-stage sample pinned to a specific AlkaliFormula version."""

    reading_id: str
    tower_id: str
    spray_level: int
    meter_ts: int
    formula_version: int
    features: tuple[float, ...]
    target_eff_pct: float
    effective_weight: float
    is_active: bool
    has_sentinel_dropout: bool
    dropout_fields: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["features"] = list(self.features)
        data["dropout_fields"] = list(self.dropout_fields)
        return data


@dataclass(frozen=True)
class NormalizedMicroBatch:
    """Normalized micro-batch bound to an AlkaliFormula snapshot."""

    batch_index: int
    shard_key: str
    tower_id: str
    formula_version: int
    samples: tuple[NormalizedSpraySample, ...]
    sentinel_dropout_count: int
    active_count: int
    bypass_count: int
