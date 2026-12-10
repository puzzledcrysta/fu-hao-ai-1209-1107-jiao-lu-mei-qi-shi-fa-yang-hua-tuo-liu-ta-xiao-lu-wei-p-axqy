"""Micro-batch gradient accumulation, norm clipping, and alkali dosage scheduler."""

from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Iterable, Mapping

from ..alkali_norm.service import AlkaliNormService
from ..spray_intake.contracts import IntakeSummary, IntakeWindowPolicy, MaskedMicroBatch, SprayReading
from ..spray_intake.service import SprayIntakeService, coerce_spray_reading
from ..stage_drift import compute_stage_drift_metrics
from ..sulfur_guard.service import SulfurGuardService
from ..tower_reduce.service import TowerReduceService
from ..tower_state.contracts import AlkaliFormula, OptimisticLockError
from ..tower_state.service import TowerStateStore
from .contracts import (
    AlkaliDosageAdvice, BatchExecutionRequest, BatchStepResult,
    PlannedFormulaUpdate, ScrubScheduleConfig,
)


def compute_decayed_lr(base_lr: float, lr_decay: float, step_index: int) -> float:
    """Inverse-time step-decay learning rate schedule."""
    return float(base_lr) / (1.0 + float(lr_decay) * max(0, int(step_index)))


def clip_gradient_vector(
    weight_grads: tuple[float, ...],
    bias_grad: float,
    max_grad_norm: float,
) -> tuple[tuple[float, ...], float, float, float, bool]:
    """Deterministically clip combined (weight_grads, bias_grad) by L2 norm."""
    sq_sum = float(bias_grad) ** 2 + sum(float(g) ** 2 for g in weight_grads)
    raw_norm = math.sqrt(sq_sum)
    if max_grad_norm > 0.0 and raw_norm > max_grad_norm:
        factor = max_grad_norm / raw_norm
        return tuple(g * factor for g in weight_grads), bias_grad * factor, raw_norm, max_grad_norm, True
    return weight_grads, bias_grad, raw_norm, raw_norm, False


class ScrubSchedulerService:
    """Coordinates intake, normalization, guarding, reduction, and versioned updates."""

    def __init__(
        self,
        state_store: TowerStateStore,
        config: ScrubScheduleConfig | None = None,
        intake_service: SprayIntakeService | None = None,
        norm_service: AlkaliNormService | None = None,
        guard_service: SulfurGuardService | None = None,
        reduce_service: TowerReduceService | None = None,
    ) -> None:
        self._store = state_store
        self._config = config or ScrubScheduleConfig()
        self._intake = intake_service or SprayIntakeService()
        self._norm = norm_service or AlkaliNormService(state_store=state_store)
        self._guard = guard_service or SulfurGuardService(state_store=state_store)
        self._reducer = reduce_service or TowerReduceService()

    @property
    def config(self) -> ScrubScheduleConfig:
        return self._config

    def _partition_batches(
        self,
        readings: list[SprayReading],
        request: BatchExecutionRequest,
    ) -> tuple[list[MaskedMicroBatch], IntakeSummary]:
        mode = request.execution_mode
        if mode == "single_sample":
            policy = IntakeWindowPolicy(request.tower_id, request.cutoff_ts, None, 1, 0, True)
            return self._intake.slice_micro_batches(readings, policy)
        if mode == "full_tower":
            policy = IntakeWindowPolicy(request.tower_id, request.cutoff_ts, None, max(1, len(readings) + 1), request.pad_to_width, True)
            return self._intake.slice_micro_batches(readings, policy)
        if mode == "spray_stage_sharded":
            policy = IntakeWindowPolicy(request.tower_id, request.cutoff_ts, None, max(1, request.micro_batch_size), request.pad_to_width, True)
            return self._intake.shard_by_spray_level(readings, policy)
        if mode == "micro_batch":
            policy = IntakeWindowPolicy(request.tower_id, request.cutoff_ts, None, max(1, request.micro_batch_size), request.pad_to_width, True)
            return self._intake.slice_micro_batches(readings, policy)
        raise ValueError(f"Unsupported execution_mode: {mode}")

    def compute_dosage_advice(
        self,
        formula: AlkaliFormula,
        predicted_mean_eff_pct: float,
        observed_mean_eff_pct: float,
        max_outlet_h2s: float,
        has_active_samples: bool,
    ) -> AlkaliDosageAdvice:
        """Compute bounded circulating alkali dosage adjustment from tower efficiency gap."""
        cfg = self._config
        prev = float(formula.base_alkali_g_l)
        if not has_active_samples:
            return AlkaliDosageAdvice(
                formula.tower_id, prev, prev, 0.0, predicted_mean_eff_pct,
                observed_mean_eff_pct, cfg.target_eff_pct, "hold_no_active_samples",
            )

        gap = cfg.target_eff_pct - 0.5 * (predicted_mean_eff_pct + observed_mean_eff_pct)
        raw_delta = gap * cfg.alkali_gain_per_pct + (0.6 if max_outlet_h2s > 50.0 else 0.0)
        recommended = max(cfg.min_alkali_g_l, min(cfg.max_alkali_g_l, round(prev + max(-2.5, min(2.5, raw_delta)), 4)))
        actual_delta = round(recommended - prev, 4)
        action = (
            "increase_alkali_make_up" if actual_delta > 0.15
            else "trim_alkali_circulation" if actual_delta < -0.15
            else "maintain_current_dosage"
        )
        return AlkaliDosageAdvice(
            formula.tower_id, prev, recommended, actual_delta,
            predicted_mean_eff_pct, observed_mean_eff_pct, cfg.target_eff_pct, action,
        )

    def run_batch(
        self,
        request: BatchExecutionRequest,
        raw_readings: Iterable[SprayReading | Mapping[str, object]] | None = None,
    ) -> BatchStepResult:
        """Execute a batch, resolving unpinned concurrent version races by re-basing.

        Callers that explicitly pin ``expected_version`` keep strict optimistic-lock
        semantics (a stale pin raises ``OptimisticLockError`` -> HTTP 409).  Unpinned
        submissions (``expected_version is None``), such as concurrent qualified
        batches arriving while an old batch is under review, recompute against the
        newest active lineage and retry until the commit lands, so every qualified
        batch takes effect.
        """
        max_attempts = 64
        last_error: OptimisticLockError | None = None
        for attempt in range(max_attempts):
            try:
                return self._run_batch_once(request, raw_readings)
            except OptimisticLockError as exc:
                last_error = exc
                if request.expected_version is not None:
                    raise
                # Another concurrent qualified batch advanced the lineage.  Re-read
                # the active formula on the next attempt and recompute the update.
                time.sleep(min(0.002 * attempt, 0.02))
        assert last_error is not None
        raise last_error

    def _run_batch_once(
        self,
        request: BatchExecutionRequest,
        raw_readings: Iterable[SprayReading | Mapping[str, object]] | None = None,
    ) -> BatchStepResult:
        """Execute full micro-batch alignment, reduction, clipping, and versioned commit."""
        formula = self._store.ensure_tower_formula(request.tower_id, now_ts=request.now_ts)
        existing_commit = self._store.get_commit(request.batch_id) if request.commit else None
        if (
            existing_commit is not None
            and existing_commit.tower_id == request.tower_id
            and existing_commit.status != "rolled_back"
        ):
            formula = self._store.get_formula_by_version(request.tower_id, existing_commit.formula_version)
        expected_version = formula.formula_version if request.expected_version is None else int(request.expected_version)

        source_items = request.readings if raw_readings is None else raw_readings
        coerced = [coerce_spray_reading(item) for item in source_items]
        micro_batches, intake_summary = self._partition_batches(coerced, request)

        guard_report = self._guard.evaluate_batches(
            request.batch_id, request.tower_id, micro_batches,
            persist_quarantine=request.commit, now_ts=request.now_ts,
        )
        shards = [
            self._reducer.reduce_micro_batch(
                self._norm.normalize_batch(mb, formula=formula, pinned_version=formula.formula_version),
                weights=formula.weights,
                bias=formula.bias,
                guard_report=guard_report,
            )
            for mb in micro_batches
        ]
        merged = (
            self._reducer.merge_shards(shards)
            if shards
            else self._reducer.empty_shard(request.tower_id, formula.formula_version, len(formula.weights))
        )
        reduction = self._reducer.finalize_reduction(merged)

        cfg = self._config
        reg_grads = tuple(g + cfg.l2_reg * w for g, w in zip(reduction.weight_gradients, formula.weights))
        clipped_w, clipped_b, raw_norm, clipped_norm, was_clipped = clip_gradient_vector(
            reg_grads, reduction.bias_gradient, cfg.max_grad_norm
        )
        lr = compute_decayed_lr(cfg.base_lr, cfg.lr_decay, max(0, formula.formula_version - 1))
        has_effective = reduction.effective_weight_sum > 0.0
        candidate_weights = tuple(w - lr * g for w, g in zip(formula.weights, clipped_w)) if has_effective else formula.weights
        candidate_bias = (formula.bias - lr * clipped_b) if has_effective else formula.bias

        # Inter-stage efficiency dispersion is a pre-commit gate: when it exceeds
        # the limit the batch must suspend without changing the effective formula
        # or issuing a new alkali recommendation.
        _stage_metrics, dispersion = compute_stage_drift_metrics(coerced, request.cutoff_ts)
        drift_excessive = dispersion > cfg.max_stage_dispersion_pct

        dosage = self.compute_dosage_advice(
            formula, reduction.predicted_mean_eff_pct, reduction.observed_mean_eff_pct,
            guard_report.max_outlet_h2s_mg_nm3, has_effective,
        )
        if drift_excessive:
            # Freeze the published alkali advice at the bound formula's current
            # base concentration; the field must not receive a changed suggestion.
            dosage = replace(
                dosage,
                recommended_alkali_g_l=float(formula.base_alkali_g_l),
                delta_alkali_g_l=0.0,
                action_label="maintain_current_dosage",
                frozen=True,
                freeze_reason=f"stage_dispersion_excessive:{dispersion:.2f}pct>{cfg.max_stage_dispersion_pct:.2f}pct",
            )

        hold_reasons: list[str] = []
        if not guard_report.compliance_passed:
            hold_reasons.append(f"compliance_gate:{guard_report.gate_reason}")
        if not has_effective:
            hold_reasons.append("no_active_spray_readings")
        if reduction.weighted_loss > cfg.max_hold_loss:
            hold_reasons.append(f"loss_threshold_exceeded:{reduction.weighted_loss:.3f}")
        if drift_excessive:
            hold_reasons.append(
                f"stage_dispersion_excessive:{dispersion:.2f}pct>{cfg.max_stage_dispersion_pct:.2f}pct"
            )
        should_hold = bool(hold_reasons)
        commit_status = "held" if should_hold else "committed"

        planned_update = PlannedFormulaUpdate(
            tuple(candidate_weights), float(candidate_bias), float(dosage.recommended_alkali_g_l),
            float(clipped_norm), float(lr),
        )

        if request.commit:
            payload = {
                "execution_mode": request.execution_mode,
                "compliance_passed": guard_report.compliance_passed,
                "gate_reason": guard_report.gate_reason,
                "dosage_action": dosage.action_label,
                "recommended_alkali_g_l": dosage.recommended_alkali_g_l,
                "dosage_frozen": dosage.frozen,
                "freeze_reason": dosage.freeze_reason,
                "quarantined_count": guard_report.quarantined_count,
                "weighted_loss": reduction.weighted_loss,
                "stage_dispersion_pct": dispersion,
                "stage_dispersion_limit_pct": cfg.max_stage_dispersion_pct,
                "hold_reasons": hold_reasons,
                "planned_update": planned_update.as_dict(),
            }
            updated_formula, commit_rec, is_replay = self._store.commit_batch_update(
                request.batch_id, request.tower_id, expected_version, candidate_weights, candidate_bias,
                dosage.recommended_alkali_g_l, None, None, intake_summary.accepted_count,
                reduction.active_samples, reduction.bypass_samples, reduction.weighted_loss,
                clipped_norm, reduction.reduction_digest, commit_status, payload,
                f"batch:{request.batch_id}:{commit_status}", request.now_ts,
            )
            applied_version, final_status = commit_rec.target_version, commit_rec.status
        else:
            is_replay, applied_version, final_status = False, formula.formula_version, "dry_run"
            updated_formula = AlkaliFormula(
                formula.formula_version, formula.tower_id, formula.feature_names, formula.centers,
                formula.scales, candidate_weights, candidate_bias, dosage.recommended_alkali_g_l,
                formula.status, formula.created_ts, "dry_run",
            )

        return BatchStepResult(
            request.batch_id, request.tower_id, request.execution_mode, formula.formula_version,
            applied_version, is_replay, final_status, lr, raw_norm, clipped_norm, was_clipped,
            intake_summary, guard_report, reduction, updated_formula, dosage, planned_update,
        )
