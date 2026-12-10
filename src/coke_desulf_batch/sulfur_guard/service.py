"""Flooded/choked spray-stage detection, down-weighting, and compliance gate."""

from __future__ import annotations

import math
import time
from typing import Iterable

from ..spray_intake.contracts import MaskedMicroBatch, SprayReading
from ..tower_state.contracts import QuarantinedStageRecord
from ..tower_state.service import TowerStateStore
from .contracts import BatchGuardReport, ComplianceThresholds, StageRiskAssessment

SENTINEL_MARKER_VALUES: frozenset[float] = frozenset({-999.0, -9999.0, 99999.0})


class SulfurGuardService:
    """Evaluates spray-stage hydraulics and H2S emission compliance per micro-batch."""

    def __init__(
        self,
        thresholds: ComplianceThresholds | None = None,
        state_store: TowerStateStore | None = None,
    ) -> None:
        self._thresholds = thresholds or ComplianceThresholds()
        self._state_store = state_store

    @property
    def thresholds(self) -> ComplianceThresholds:
        return self._thresholds

    def assess_reading(self, reading: SprayReading, is_active: bool) -> StageRiskAssessment:
        """Classify a single spray reading as bypass, ok, warning, or critical quarantine."""
        if (not is_active) or reading.is_bypass_slot or reading.stage_weight <= 0.0:
            return StageRiskAssessment(
                reading.reading_id, reading.tower_id, reading.spray_level,
                "bypass", ("bypass_slot",), 0.0, False, 0.0,
            )

        t = self._thresholds
        hard_reasons: list[str] = []
        soft_reasons: list[str] = []
        outlet, eff = float(reading.outlet_h2s_mg_nm3), float(reading.desulf_eff_pct)
        lg, ph, temp = float(reading.liquid_gas_ratio), float(reading.alkali_ph), float(reading.tower_temp_c)

        if (not math.isfinite(outlet)) or (outlet in SENTINEL_MARKER_VALUES) or outlet < 0.0:
            hard_reasons.append("outlet_analyzer_fault")
        elif outlet > t.hard_outlet_h2s_mg_nm3:
            hard_reasons.append("outlet_h2s_hard_breach")
        elif outlet > t.warn_outlet_h2s_mg_nm3:
            soft_reasons.append("outlet_h2s_elevated")

        if (not math.isfinite(eff)) or (eff in SENTINEL_MARKER_VALUES) or eff < 0.0 or eff > 100.5:
            hard_reasons.append("efficiency_sensor_fault")
        elif eff < t.critical_eff_pct:
            hard_reasons.append("stage_efficiency_collapse")
        elif eff < t.min_eff_pct:
            soft_reasons.append("stage_efficiency_sag")

        if math.isfinite(lg) and lg not in SENTINEL_MARKER_VALUES:
            if lg > t.max_lg_ratio:
                (hard_reasons if (math.isfinite(eff) and eff < t.min_eff_pct) else soft_reasons).append(
                    "spray_flooding_choked" if (math.isfinite(eff) and eff < t.min_eff_pct) else "high_lg_ratio"
                )
            elif lg < t.min_lg_ratio:
                (hard_reasons if (math.isfinite(eff) and eff < t.min_eff_pct) else soft_reasons).append(
                    "spray_channeling_dry" if (math.isfinite(eff) and eff < t.min_eff_pct) else "low_lg_ratio"
                )

        if math.isfinite(ph) and ph not in SENTINEL_MARKER_VALUES and (ph < t.min_alkali_ph or ph > t.max_alkali_ph):
            soft_reasons.append("alkali_ph_excursion")
        if math.isfinite(temp) and temp not in SENTINEL_MARKER_VALUES and (temp < t.min_temp_c or temp > t.max_temp_c):
            soft_reasons.append("tower_temp_excursion")

        safe_outlet = outlet if (math.isfinite(outlet) and outlet >= 0.0) else -1.0
        if hard_reasons:
            return StageRiskAssessment(
                reading.reading_id, reading.tower_id, reading.spray_level,
                "critical", tuple(hard_reasons + soft_reasons), 0.0, True, safe_outlet,
            )
        if soft_reasons:
            return StageRiskAssessment(
                reading.reading_id, reading.tower_id, reading.spray_level,
                "warning", tuple(soft_reasons), float(t.soft_downweight_factor), False, safe_outlet,
            )
        return StageRiskAssessment(
            reading.reading_id, reading.tower_id, reading.spray_level,
            "ok", (), 1.0, False, safe_outlet,
        )

    def evaluate_batches(
        self,
        batch_id: str,
        tower_id: str,
        micro_batches: Iterable[MaskedMicroBatch],
        persist_quarantine: bool = True,
        now_ts: int | None = None,
    ) -> BatchGuardReport:
        """Assess all micro-batches, persist quarantined spray stages, and compute gate."""
        assessments: dict[str, StageRiskAssessment] = {}
        quarantine_records: list[QuarantinedStageRecord] = []
        healthy = downweighted = quarantined = bypass_ignored = hard_breaches = 0
        max_outlet = 0.0
        ts = int(time.time()) if now_ts is None else int(now_ts)

        for mb in micro_batches:
            for reading, active in zip(mb.readings, mb.active_mask):
                verdict = self.assess_reading(reading, active)
                assessments[reading.reading_id] = verdict
                if verdict.severity == "bypass":
                    bypass_ignored += 1
                    continue
                if verdict.outlet_h2s_mg_nm3 > max_outlet:
                    max_outlet = verdict.outlet_h2s_mg_nm3
                if verdict.quarantined:
                    quarantined += 1
                    if "outlet_h2s_hard_breach" in verdict.reason_codes:
                        hard_breaches += 1
                    quarantine_records.append(
                        QuarantinedStageRecord(
                            f"Q-{batch_id}-{reading.reading_id}", batch_id, tower_id, reading.spray_level,
                            reading.reading_id, ",".join(verdict.reason_codes), verdict.severity,
                            verdict.downweight_factor, verdict.outlet_h2s_mg_nm3, ts,
                        )
                    )
                elif verdict.severity == "warning":
                    downweighted += 1
                else:
                    healthy += 1

        total_active = healthy + downweighted + quarantined
        quarantine_ratio = (quarantined / total_active) if total_active > 0 else 0.0
        compliance_passed, gate_reason = True, "compliant"
        if total_active == 0:
            compliance_passed, gate_reason = False, "no_active_spray_readings"
        elif quarantine_ratio > self._thresholds.max_quarantine_ratio:
            compliance_passed = False
            gate_reason = f"quarantine_ratio_exceeded:{quarantine_ratio:.3f}>{self._thresholds.max_quarantine_ratio:.3f}"
        elif hard_breaches > 0 and (healthy + downweighted) == 0:
            compliance_passed, gate_reason = False, "all_active_stages_quarantined"

        if persist_quarantine and self._state_store is not None and quarantine_records:
            self._state_store.record_quarantined_stages(quarantine_records)

        return BatchGuardReport(
            batch_id, tower_id, total_active, healthy, downweighted, quarantined,
            bypass_ignored, max_outlet, quarantine_ratio, compliance_passed, gate_reason, assessments,
        )
