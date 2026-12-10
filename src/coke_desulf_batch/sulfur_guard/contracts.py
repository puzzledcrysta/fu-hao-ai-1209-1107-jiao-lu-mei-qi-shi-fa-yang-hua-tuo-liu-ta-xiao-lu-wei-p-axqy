"""Contracts for spray-stage outlier quarantine and emission compliance gating."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ComplianceThresholds:
    """Process and environmental limits for wet oxidative desulfurization stages."""

    warn_outlet_h2s_mg_nm3: float = 50.0
    hard_outlet_h2s_mg_nm3: float = 150.0
    min_eff_pct: float = 82.0
    critical_eff_pct: float = 65.0
    min_lg_ratio: float = 6.0
    max_lg_ratio: float = 34.0
    min_alkali_ph: float = 7.5
    max_alkali_ph: float = 10.2
    min_temp_c: float = 18.0
    max_temp_c: float = 52.0
    soft_downweight_factor: float = 0.25
    max_quarantine_ratio: float = 0.45


@dataclass(frozen=True)
class StageRiskAssessment:
    """Deterministic risk verdict for a single spray-stage telemetry reading."""

    reading_id: str
    tower_id: str
    spray_level: int
    severity: str
    reason_codes: tuple[str, ...]
    downweight_factor: float
    quarantined: bool
    outlet_h2s_mg_nm3: float

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["reason_codes"] = list(self.reason_codes)
        return data


@dataclass(frozen=True)
class BatchGuardReport:
    """Aggregated compliance and quarantine decision for a tower micro-batch set."""

    batch_id: str
    tower_id: str
    total_active: int
    healthy_count: int
    downweighted_count: int
    quarantined_count: int
    bypass_ignored_count: int
    max_outlet_h2s_mg_nm3: float
    quarantine_ratio: float
    compliance_passed: bool
    gate_reason: str
    assessments: dict[str, StageRiskAssessment]

    def factor_for(self, reading_id: str) -> float:
        item = self.assessments.get(reading_id)
        return item.downweight_factor if item is not None else 1.0

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data.pop("assessments", None)
        return data
