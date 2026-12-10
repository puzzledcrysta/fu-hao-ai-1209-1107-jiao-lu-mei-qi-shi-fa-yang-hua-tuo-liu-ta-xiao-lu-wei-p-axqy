"""Contracts for SQLite WAL tower state, alkali formula versions, and rollbacks."""

from __future__ import annotations

from dataclasses import asdict, dataclass


class OptimisticLockError(RuntimeError):
    """Raised when a formula update targets a stale expected_version."""


class BatchConflictError(RuntimeError):
    """Raised when an existing batch_id is replayed with a mismatched digest."""


@dataclass(frozen=True)
class AlkaliFormula:
    """Versioned normalization and regression parameters for a desulfurization tower."""

    formula_version: int
    tower_id: str
    feature_names: tuple[str, ...]
    centers: tuple[float, ...]
    scales: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    base_alkali_g_l: float
    status: str
    created_ts: int
    note: str = ""

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        for key in ("feature_names", "centers", "scales", "weights"):
            data[key] = list(getattr(self, key))
        return data


@dataclass(frozen=True)
class DesulfCheckpoint:
    """Immutable parameter checkpoint snapshot aligned with a formula version."""

    checkpoint_id: str
    tower_id: str
    formula_version: int
    step_index: int
    weights: tuple[float, ...]
    bias: float
    grad_norm: float
    effective_samples: int
    digest_hex: str
    created_ts: int

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class BatchCommitRecord:
    """Idempotent commit log entry for a processed spray-stage micro-batch."""

    batch_id: str
    tower_id: str
    formula_version: int
    target_version: int
    sample_count: int
    active_count: int
    bypass_count: int
    loss_value: float
    grad_digest: str
    status: str
    payload: dict[str, object]
    created_ts: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class QuarantinedStageRecord:
    """Persisted record for a flooded, choked, or non-compliant spray stage."""

    quarantine_id: str
    batch_id: str
    tower_id: str
    spray_level: int
    reading_id: str
    reason_code: str
    severity: str
    downweight_factor: float
    outlet_h2s_mg_nm3: float
    created_ts: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class FormulaRollbackResult:
    """Result summary after rolling a tower back to a prior alkali formula version."""

    tower_id: str
    restored_version: int
    rolled_back_versions: tuple[int, ...]
    rolled_back_batches: tuple[str, ...]
    reason: str

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["rolled_back_versions"] = list(self.rolled_back_versions)
        data["rolled_back_batches"] = list(self.rolled_back_batches)
        return data
