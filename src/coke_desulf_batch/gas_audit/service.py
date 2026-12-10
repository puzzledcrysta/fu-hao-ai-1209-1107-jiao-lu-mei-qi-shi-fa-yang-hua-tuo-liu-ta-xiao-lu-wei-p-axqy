"""Parity reconciliation digest, cross-stage drift analysis, and anomalous run hold."""

from __future__ import annotations

import hashlib
import math
from fractions import Fraction
from typing import Iterable

from ..scrub_sched.contracts import BatchStepResult
from ..spray_intake.contracts import SprayReading
from ..tower_reduce.contracts import TowerReductionResult
from ..tower_reduce.service import compare_reductions
from ..tower_state.contracts import AlkaliFormula
from ..tower_state.service import TowerStateStore
from .contracts import CrossStageDriftMetric, ParityAuditReport, TowerAuditDigest


def formula_parameter_digest(formula: AlkaliFormula) -> str:
    """Compute deterministic SHA-256 fingerprint of an AlkaliFormula's parameters."""
    parts = [
        formula.tower_id, f"v{formula.formula_version}", f"b={formula.bias:.12f}",
        f"alk={formula.base_alkali_g_l:.6f}",
        *(f"w{idx}={w:.12f}" for idx, w in enumerate(formula.weights)),
        *(f"c{idx}={c:.8f}" for idx, c in enumerate(formula.centers)),
        *(f"s{idx}={s:.8f}" for idx, s in enumerate(formula.scales)),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


class GasAuditService:
    """Reconciles pre/post-batch updates, stage drift, and active lineage audits."""

    def __init__(
        self,
        state_store: TowerStateStore,
        parity_tol: float = 1e-12,
        max_stage_dispersion_pct: float = 18.0,
        max_loss_threshold: float = 250.0,
    ) -> None:
        self._store = state_store
        self._parity_tol = float(parity_tol)
        self._max_stage_dispersion_pct = float(max_stage_dispersion_pct)
        self._max_loss_threshold = float(max_loss_threshold)

    def compute_stage_drift(
        self,
        readings: Iterable[SprayReading],
        cutoff_ts: int | None = None,
    ) -> tuple[tuple[CrossStageDriftMetric, ...], float]:
        """Compute exact weighted per-spray-level metrics and inter-stage dispersion."""
        grouped: dict[int, list[SprayReading]] = {}
        for item in readings:
            if cutoff_ts is not None and item.meter_ts > cutoff_ts:
                continue
            grouped.setdefault(item.spray_level, []).append(item)

        metrics: list[CrossStageDriftMetric] = []
        active_stage_means: list[float] = []
        for level in sorted(grouped):
            w_sum = eff_num = out_num = Fraction(0)
            active_cnt = bypass_cnt = 0
            eff_vals: list[float] = []

            for r in grouped[level]:
                if r.is_bypass_slot or (not math.isfinite(r.stage_weight)) or r.stage_weight <= 0.0:
                    bypass_cnt += 1
                    continue
                if not (math.isfinite(r.desulf_eff_pct) and math.isfinite(r.outlet_h2s_mg_nm3)):
                    continue
                wf = Fraction(float(r.stage_weight))
                w_sum += wf
                eff_num += wf * Fraction(float(r.desulf_eff_pct))
                out_num += wf * Fraction(float(r.outlet_h2s_mg_nm3))
                eff_vals.append(float(r.desulf_eff_pct))
                active_cnt += 1

            if active_cnt > 0 and w_sum > 0:
                mean_eff, mean_out = float(eff_num / w_sum), float(out_num / w_sum)
                min_eff, max_eff = min(eff_vals), max(eff_vals)
                active_stage_means.append(mean_eff)
            else:
                mean_eff = mean_out = min_eff = max_eff = 0.0

            metrics.append(CrossStageDriftMetric(level, active_cnt, bypass_cnt, mean_eff, mean_out, min_eff, max_eff))

        dispersion = (max(active_stage_means) - min(active_stage_means)) if len(active_stage_means) >= 2 else 0.0
        return tuple(metrics), dispersion

    def reconcile_batch(
        self,
        pre_formula: AlkaliFormula,
        step_result: BatchStepResult,
        readings: Iterable[SprayReading],
        cutoff_ts: int | None = None,
        reference_reduction: TowerReductionResult | None = None,
    ) -> ParityAuditReport:
        """Produce pre/post-batch reconciliation digest and PASS/HOLD verdict."""
        pre_digest = formula_parameter_digest(pre_formula)
        post_digest = formula_parameter_digest(step_result.updated_formula)
        weight_l2_delta = math.sqrt(sum((b - a) ** 2 for a, b in zip(pre_formula.weights, step_result.updated_formula.weights)))
        bias_delta = abs(step_result.updated_formula.bias - pre_formula.bias)
        stage_metrics, dispersion = self.compute_stage_drift(readings, cutoff_ts)

        hold_reasons: list[str] = []
        parity_max_diff = 0.0
        if reference_reduction is not None:
            cmp_res = compare_reductions(
                step_result.execution_mode, step_result.reduction, "reference", reference_reduction, self._parity_tol
            )
            parity_max_diff = cmp_res.max_abs_diff
            if not cmp_res.passed:
                hold_reasons.append(f"parity_mismatch:{parity_max_diff:.3e}")

        if not step_result.guard_report.compliance_passed:
            hold_reasons.append(f"compliance_gate:{step_result.guard_report.gate_reason}")
        if step_result.commit_status == "held":
            hold_reasons.append("scheduler_commit_held")
        if step_result.reduction.weighted_loss > self._max_loss_threshold:
            hold_reasons.append(f"loss_threshold_exceeded:{step_result.reduction.weighted_loss:.3f}")
        if dispersion > self._max_stage_dispersion_pct:
            hold_reasons.append(f"stage_dispersion_excessive:{dispersion:.2f}pct")

        return ParityAuditReport(
            step_result.batch_id, step_result.tower_id, pre_formula.formula_version,
            step_result.updated_formula.formula_version, pre_digest, post_digest,
            step_result.reduction.reduction_digest, weight_l2_delta, bias_delta, parity_max_diff,
            dispersion, stage_metrics, "HOLD" if hold_reasons else "PASS", tuple(hold_reasons),
        )

    def build_tower_audit_digest(
        self,
        tower_id: str,
        recent_readings: Iterable[SprayReading] | None = None,
        recent_limit: int = 10,
    ) -> TowerAuditDigest:
        """Assemble consolidated audit digest excluding rolled-back commits from active lineage."""
        active_formula = self._store.ensure_tower_formula(tower_id)
        all_commits = self._store.list_commits(tower_id, include_rolled_back=True)
        active_commits = [c for c in all_commits if c.status == "committed"]
        held_commits = [c for c in all_commits if c.status == "held"]
        rolled_commits = [c for c in all_commits if c.status == "rolled_back"]
        quarantined = self._store.list_quarantined_stages(tower_id)
        latest_ckpt = self._store.get_latest_active_checkpoint(tower_id)
        stage_metrics = self.compute_stage_drift(recent_readings)[0] if recent_readings is not None else ()

        recent_dicts = tuple(
            {
                "batch_id": c.batch_id, "formula_version": c.formula_version, "target_version": c.target_version,
                "active_count": c.active_count, "bypass_count": c.bypass_count,
                "loss_value": c.loss_value, "grad_digest": c.grad_digest, "status": c.status,
            }
            for c in [c for c in all_commits if c.status != "rolled_back"][-recent_limit:]
        )
        return TowerAuditDigest(
            tower_id, active_formula.formula_version, formula_parameter_digest(active_formula),
            len(active_commits), len(held_commits), len(rolled_commits), len(quarantined),
            latest_ckpt.formula_version if latest_ckpt is not None else None, stage_metrics, recent_dicts,
        )
