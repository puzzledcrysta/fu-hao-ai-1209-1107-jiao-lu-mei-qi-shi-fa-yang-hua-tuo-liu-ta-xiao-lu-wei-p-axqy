"""Unit tests for sulfur_guard anomaly detection, down-weighting, and compliance gate."""

from __future__ import annotations

import unittest

from coke_desulf_batch.spray_intake import MaskedMicroBatch, SprayReading
from coke_desulf_batch.sulfur_guard import ComplianceThresholds, SulfurGuardService
from coke_desulf_batch.tower_state import TowerStateStore


def _stage_reading(
    idx: int,
    outlet_h2s: float = 15.0,
    eff: float = 96.5,
    lg: float = 18.5,
    ph: float = 8.65,
    temp: float = 33.0,
    bypass: bool = False,
) -> SprayReading:
    return SprayReading(
        reading_id=f"G-{idx:03d}",
        tower_id="T-01",
        spray_level=(idx % 4) + 1,
        inlet_h2s_mg_nm3=5100.0,
        outlet_h2s_mg_nm3=outlet_h2s,
        alkali_ph=ph,
        catalyst_conc_ppm=28.0,
        gas_flow_k_nm3h=74.0,
        liquid_gas_ratio=lg,
        tower_temp_c=temp,
        desulf_eff_pct=eff,
        stage_weight=0.0 if bypass else 1.0,
        is_bypass_slot=bypass,
        meter_ts=1700000000 + idx * 10,
    )


class TestSulfurGuard(unittest.TestCase):
    def test_healthy_stage_full_weight(self) -> None:
        guard = SulfurGuardService()
        r = _stage_reading(1, outlet_h2s=14.0, eff=97.0, lg=19.0)
        mb = MaskedMicroBatch(0, "mb-0", "T-01", (r,), (True,), (1.0,))
        rep = guard.evaluate_batches("B-OK", "T-01", (mb,), persist_quarantine=False)
        self.assertTrue(rep.compliance_passed)
        self.assertEqual(rep.healthy_count, 1)
        self.assertEqual(rep.factor_for("G-001"), 1.0)

    def test_flooded_spray_stage_quarantined(self) -> None:
        guard = SulfurGuardService()
        flooded = _stage_reading(2, outlet_h2s=120.0, eff=72.0, lg=38.0)
        verdict = guard.assess_reading(flooded, True)
        self.assertTrue(verdict.quarantined)
        self.assertEqual(verdict.downweight_factor, 0.0)
        self.assertIn("spray_flooding_choked", verdict.reason_codes)

    def test_elevated_h2s_soft_downweight_vs_hard_breach(self) -> None:
        guard = SulfurGuardService(thresholds=ComplianceThresholds(soft_downweight_factor=0.25))
        warn_r = _stage_reading(1, outlet_h2s=75.0, eff=91.0)
        hard_r = _stage_reading(2, outlet_h2s=185.0, eff=88.0)
        v_warn = guard.assess_reading(warn_r, True)
        v_hard = guard.assess_reading(hard_r, True)
        self.assertEqual(v_warn.severity, "warning")
        self.assertEqual(v_warn.downweight_factor, 0.25)
        self.assertFalse(v_warn.quarantined)
        self.assertEqual(v_hard.severity, "critical")
        self.assertEqual(v_hard.downweight_factor, 0.0)
        self.assertTrue(v_hard.quarantined)

    def test_bypass_slot_ignored_no_false_alarm(self) -> None:
        guard = SulfurGuardService()
        r_ok = _stage_reading(1, outlet_h2s=12.0, eff=97.2)
        r_bypass = _stage_reading(2, outlet_h2s=9999.0, eff=1.0, lg=99.0, bypass=True)
        mb = MaskedMicroBatch(0, "mb-0", "T-01", (r_ok, r_bypass), (True, False), (1.0, 0.0))
        rep = guard.evaluate_batches("B-BP", "T-01", (mb,), persist_quarantine=False)
        self.assertTrue(rep.compliance_passed)
        self.assertEqual(rep.quarantined_count, 0)
        self.assertEqual(rep.bypass_ignored_count, 1)
        self.assertEqual(rep.max_outlet_h2s_mg_nm3, 12.0)

    def test_quarantine_ratio_trips_compliance_gate(self) -> None:
        guard = SulfurGuardService(thresholds=ComplianceThresholds(max_quarantine_ratio=0.4))
        readings = (
            _stage_reading(1, outlet_h2s=12.0, eff=96.8),
            _stage_reading(2, outlet_h2s=210.0, eff=58.0, lg=39.0),
            _stage_reading(3, outlet_h2s=220.0, eff=55.0, lg=40.0),
        )
        mb = MaskedMicroBatch(0, "mb-0", "T-01", readings, (True, True, True), (1.0, 1.0, 1.0))
        rep = guard.evaluate_batches("B-FAIL", "T-01", (mb,), persist_quarantine=False)
        self.assertFalse(rep.compliance_passed)
        self.assertEqual(rep.quarantined_count, 2)
        self.assertIn("quarantine_ratio_exceeded", rep.gate_reason)

    def test_quarantined_stages_persisted_to_state_store(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            guard = SulfurGuardService(state_store=store)
            readings = (
                _stage_reading(1, outlet_h2s=15.0, eff=96.9),
                _stage_reading(2, outlet_h2s=18.0, eff=96.5),
                _stage_reading(3, outlet_h2s=195.0, eff=60.0, lg=37.5),
            )
            mb = MaskedMicroBatch(0, "mb-0", "T-01", readings, (True, True, True), (1.0, 1.0, 1.0))
            rep = guard.evaluate_batches("B-PERSIST", "T-01", (mb,), persist_quarantine=True, now_ts=500)
            self.assertTrue(rep.compliance_passed)
            saved = store.list_quarantined_stages("T-01")
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved[0].reading_id, "G-003")
            self.assertEqual(saved[0].batch_id, "B-PERSIST")
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
