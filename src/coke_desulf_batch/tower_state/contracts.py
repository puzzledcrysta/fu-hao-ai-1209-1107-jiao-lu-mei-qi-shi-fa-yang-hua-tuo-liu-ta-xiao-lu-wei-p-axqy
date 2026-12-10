"""Contracts for SQLite WAL tower state, alkali formula versions, and rollbacks."""

from __future__ import annotations

from dataclasses import asdict, dataclass


class OptimisticLockError(RuntimeError):
    """Raised when a formula update targets a stale expected_version."""


class BatchConflictError(RuntimeError):
    """Raised when an existing batch_id is replayed with a mismatched digest."""


class ReviewStateError(RuntimeError):
    """Raised when a batch review transition violates its persisted lifecycle state."""


# Batch review lifecycle statuses.
REVIEW_PENDING = "pending_review"
REVIEW_APPROVED_PUBLISHED = "approved_published"
REVIEW_REJECTED = "rejected"
REVIEW_VOIDED_ROLLBACK = "voided_rollback"

# System adjudication decisions.
DECISION_APPROVE_PUBLISH = "approve_publish"
DECISION_REJECT_STALE = "reject_version_skew"
DECISION_AUTO_VOID_ROLLBACK = "auto_voided_formula_rollback"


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
    voided_review_batches: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["rolled_back_versions"] = list(self.rolled_back_versions)
        data["rolled_back_batches"] = list(self.rolled_back_batches)
        data["voided_review_batches"] = list(self.voided_review_batches)
        return data


@dataclass(frozen=True)
class BatchReviewRecord:
    """Persistent review lifecycle row for a batch suspended by reconciliation."""

    batch_id: str
    tower_id: str
    base_formula_version: int
    hold_reasons: tuple[str, ...]
    drift_pct: float
    commit_status: str
    status: str
    decision: str
    publish_version: int | None
    candidate: dict[str, object]
    lab_payload: dict[str, object]
    adjudication: dict[str, object]
    evidence_digest: str
    created_ts: int
    updated_ts: int
    resolved_ts: int | None

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["hold_reasons"] = list(self.hold_reasons)
        return data


@dataclass(frozen=True)
class ReviewEvidenceEvent:
    """Append-only, digest-chained evidence entry for a review decision basis."""

    evidence_id: str
    batch_id: str
    tower_id: str
    event_type: str
    actor: str
    detail: dict[str, object]
    evidence_digest: str
    created_ts: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)
