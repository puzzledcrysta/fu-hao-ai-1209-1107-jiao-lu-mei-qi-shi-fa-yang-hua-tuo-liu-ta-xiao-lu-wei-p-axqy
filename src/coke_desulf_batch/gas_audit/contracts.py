"""Contracts for desulfurization parity reconciliation and cross-stage drift audit."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CrossStageDriftMetric:
    """Per-spray-level efficiency and outlet H2S aggregation metric."""

    spray_level: int
    active_count: int
    bypass_count: int
    mean_desulf_eff_pct: float
    mean_outlet_h2s_mg_nm3: float
    min_eff_pct: float
    max_eff_pct: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ParityAuditReport:
    """Pre/post-batch reconciliation digest with drift metrics and hold verdict."""

    batch_id: str
    tower_id: str
    pre_formula_version: int
    post_formula_version: int
    pre_param_digest: str
    post_param_digest: str
    reduction_digest: str
    weight_l2_delta: float
    bias_delta: float
    parity_max_diff: float
    stage_eff_dispersion_pct: float
    stage_metrics: tuple[CrossStageDriftMetric, ...]
    verdict: str
    hold_reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["stage_metrics"] = [m.as_dict() for m in self.stage_metrics]
        data["hold_reasons"] = list(self.hold_reasons)
        return data


@dataclass(frozen=True)
class TowerAuditDigest:
    """Consolidated audit summary for a tower's active formula lineage and quarantine."""

    tower_id: str
    active_version: int
    active_param_digest: str
    active_commit_count: int
    held_commit_count: int
    rolled_back_commit_count: int
    quarantined_stage_count: int
    latest_checkpoint_version: int | None
    stage_metrics: tuple[CrossStageDriftMetric, ...]
    recent_active_batches: tuple[dict[str, object], ...]
    pending_review_count: int = 0
    closed_review_count: int = 0
    voided_review_count: int = 0

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["stage_metrics"] = [m.as_dict() for m in self.stage_metrics]
        data["recent_active_batches"] = list(self.recent_active_batches)
        return data
