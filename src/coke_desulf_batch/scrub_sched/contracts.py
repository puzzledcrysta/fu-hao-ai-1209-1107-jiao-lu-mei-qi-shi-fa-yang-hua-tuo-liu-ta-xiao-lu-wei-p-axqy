"""Contracts for micro-batch gradient accumulation and alkali dosage scheduling."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ..spray_intake.contracts import IntakeSummary, SprayReading
from ..sulfur_guard.contracts import BatchGuardReport
from ..tower_reduce.contracts import TowerReductionResult
from ..tower_state.contracts import AlkaliFormula


@dataclass(frozen=True)
class ScrubScheduleConfig:
    """Hyperparameters for gradient clipping, decay schedule, and dosage tuning."""

    base_lr: float = 0.015
    lr_decay: float = 0.08
    l2_reg: float = 0.005
    max_grad_norm: float = 4.0
    target_eff_pct: float = 96.5
    min_alkali_g_l: float = 12.0
    max_alkali_g_l: float = 32.0
    alkali_gain_per_pct: float = 0.45
    max_hold_loss: float = 250.0
    # Inter-spray-stage efficiency dispersion limit (percentage points).  When
    # exceeded the batch is suspended before any formula/advice change.
    max_stage_dispersion_pct: float = 18.0


@dataclass(frozen=True)
class PlannedFormulaUpdate:
    """The deterministic parameter update a batch computed but may not have committed."""

    weights: tuple[float, ...]
    bias: float
    base_alkali_g_l: float
    grad_norm: float
    learning_rate: float

    def as_dict(self) -> dict[str, object]:
        return {
            "weights": list(self.weights),
            "bias": self.bias,
            "base_alkali_g_l": self.base_alkali_g_l,
            "grad_norm": self.grad_norm,
            "learning_rate": self.learning_rate,
        }


@dataclass(frozen=True)
class AlkaliDosageAdvice:
    """Operational circulating carbonate/alkali dosage recommendation for a tower."""

    tower_id: str
    previous_alkali_g_l: float
    recommended_alkali_g_l: float
    delta_alkali_g_l: float
    predicted_mean_eff_pct: float
    observed_mean_eff_pct: float
    target_eff_pct: float
    action_label: str
    frozen: bool = False
    freeze_reason: str = ""

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BatchExecutionRequest:
    """Parameters for processing a desulfurization tower micro-batch."""

    batch_id: str
    tower_id: str
    readings: tuple[SprayReading, ...]
    cutoff_ts: int | None = None
    micro_batch_size: int = 8
    pad_to_width: int = 0
    execution_mode: str = "micro_batch"
    expected_version: int | None = None
    commit: bool = True
    now_ts: int | None = None


@dataclass(frozen=True)
class BatchStepResult:
    """Full structured result of a micro-batch scheduling and update step."""

    batch_id: str
    tower_id: str
    execution_mode: str
    base_formula_version: int
    applied_formula_version: int
    idempotent_replay: bool
    commit_status: str
    learning_rate: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    intake_summary: IntakeSummary
    guard_report: BatchGuardReport
    reduction: TowerReductionResult
    updated_formula: AlkaliFormula
    dosage_advice: AlkaliDosageAdvice
    planned_update: PlannedFormulaUpdate | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "batch_id": self.batch_id,
            "tower_id": self.tower_id,
            "execution_mode": self.execution_mode,
            "base_formula_version": self.base_formula_version,
            "applied_formula_version": self.applied_formula_version,
            "idempotent_replay": self.idempotent_replay,
            "commit_status": self.commit_status,
            "learning_rate": self.learning_rate,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "intake_summary": self.intake_summary.as_dict(),
            "guard_report": self.guard_report.as_dict(),
            "reduction": self.reduction.as_dict(),
            "updated_formula": self.updated_formula.as_dict(),
            "dosage_advice": self.dosage_advice.as_dict(),
            "planned_update": self.planned_update.as_dict() if self.planned_update is not None else None,
        }
