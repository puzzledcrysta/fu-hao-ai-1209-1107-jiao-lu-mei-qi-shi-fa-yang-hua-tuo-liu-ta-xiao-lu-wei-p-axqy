"""Unit tests for scrub_sched gradient accumulation, clipping, decay, and dosage advice."""

from __future__ import annotations

import unittest

from coke_desulf_batch.scrub_replay import generate_tower_telemetry
from coke_desulf_batch.scrub_sched import (
    BatchExecutionRequest,
    ScrubScheduleConfig,
    ScrubSchedulerService,
    clip_gradient_vector,
    compute_decayed_lr,
)
from coke_desulf_batch.spray_intake import SprayReading
from coke_desulf_batch.tower_state import TowerStateStore


class TestScrubSched(unittest.TestCase):
    def test_micro_batch_vs_full_tower_weight_parity(self) -> None:
        readings, cutoff_ts = generate_tower_telemetry(
            tower_id="T-01", count=18, seed=51, bypass_ratio=0.15, future_count=2
        )
        store = TowerStateStore(":memory:")
        try:
            store.ensure_tower_formula("T-01", now_ts=1700000000)
            sched = ScrubSchedulerService(state_store=store)
            r_full = sched.run_batch(
                BatchExecutionRequest(
                    batch_id="S-FULL",
                    tower_id="T-01",
                    readings=tuple(readings),
                    cutoff_ts=cutoff_ts,
                    execution_mode="full_tower",
                    commit=False,
                )
            )
            r_mb = sched.run_batch(
                BatchExecutionRequest(
                    batch_id="S-MB",
                    tower_id="T-01",
                    readings=tuple(readings),
                    cutoff_ts=cutoff_ts,
                    micro_batch_size=4,
                    pad_to_width=6,
                    execution_mode="micro_batch",
                    commit=False,
                )
            )
            r_sharded = sched.run_batch(
                BatchExecutionRequest(
                    batch_id="S-SHARD",
                    tower_id="T-01",
                    readings=tuple(readings),
                    cutoff_ts=cutoff_ts,
                    execution_mode="spray_stage_sharded",
                    commit=False,
                )
            )
            self.assertEqual(r_full.updated_formula.weights, r_mb.updated_formula.weights)
            self.assertEqual(r_full.updated_formula.weights, r_sharded.updated_formula.weights)
            self.assertEqual(r_full.updated_formula.bias, r_mb.updated_formula.bias)
            self.assertEqual(r_full.updated_formula.bias, r_sharded.updated_formula.bias)
        finally:
            store.close()

    def test_gradient_norm_clipping_bounds_step(self) -> None:
        w_grads = (6.0, 8.0, 0.0, 0.0, 0.0, 0.0)
        clipped_w, clipped_b, raw_norm, clipped_norm, was_clipped = clip_gradient_vector(
            w_grads, 0.0, max_grad_norm=2.5
        )
        self.assertTrue(was_clipped)
        self.assertAlmostEqual(raw_norm, 10.0, places=12)
        self.assertAlmostEqual(clipped_norm, 2.5, places=12)
        self.assertAlmostEqual(clipped_w[0], 1.5, places=12)
        self.assertAlmostEqual(clipped_w[1], 2.0, places=12)
        self.assertEqual(clipped_b, 0.0)

    def test_learning_rate_decay_monotonic(self) -> None:
        lrs = [compute_decayed_lr(0.02, 0.1, step) for step in range(5)]
        self.assertEqual(lrs[0], 0.02)
        for prev, curr in zip(lrs, lrs[1:]):
            self.assertGreater(prev, curr)

    def test_alkali_dosage_advice_responds_to_eff_gap(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            f1 = store.ensure_tower_formula("T-01", base_alkali_g_l=18.5)
            sched = ScrubSchedulerService(
                state_store=store, config=ScrubScheduleConfig(target_eff_pct=96.5)
            )
            low_eff = sched.compute_dosage_advice(f1, 93.0, 92.8, 65.0, True)
            self.assertEqual(low_eff.action_label, "increase_alkali_make_up")
            self.assertGreater(low_eff.recommended_alkali_g_l, f1.base_alkali_g_l)

            high_eff = sched.compute_dosage_advice(f1, 98.8, 99.0, 8.0, True)
            self.assertEqual(high_eff.action_label, "trim_alkali_circulation")
            self.assertLess(high_eff.recommended_alkali_g_l, f1.base_alkali_g_l)
        finally:
            store.close()

    def test_idempotent_batch_resubmission_preserves_version(self) -> None:
        readings, cutoff_ts = generate_tower_telemetry(tower_id="T-01", count=12, seed=62)
        store = TowerStateStore(":memory:")
        try:
            store.ensure_tower_formula("T-01", now_ts=1700000000)
            sched = ScrubSchedulerService(state_store=store)
            req = BatchExecutionRequest(
                batch_id="SCHED-IDEM-1",
                tower_id="T-01",
                readings=tuple(readings),
                cutoff_ts=cutoff_ts,
                micro_batch_size=4,
                expected_version=1,
                commit=True,
                now_ts=1700000500,
            )
            first = sched.run_batch(req)
            second = sched.run_batch(req)
            self.assertFalse(first.idempotent_replay)
            self.assertTrue(second.idempotent_replay)
            self.assertEqual(first.applied_formula_version, 2)
            self.assertEqual(store.get_active_formula("T-01").formula_version, 2)
        finally:
            store.close()

    def test_compliance_failure_holds_batch_without_advancing_version(self) -> None:
        bad_readings = tuple(
            SprayReading(
                reading_id=f"BAD-{i}",
                tower_id="T-01",
                spray_level=1 + (i % 2),
                inlet_h2s_mg_nm3=5500.0,
                outlet_h2s_mg_nm3=240.0,
                alkali_ph=8.4,
                catalyst_conc_ppm=22.0,
                gas_flow_k_nm3h=80.0,
                liquid_gas_ratio=40.0,
                tower_temp_c=35.0,
                desulf_eff_pct=55.0,
                stage_weight=1.0,
                is_bypass_slot=False,
                meter_ts=1700000000 + i * 10,
            )
            for i in range(4)
        )
        store = TowerStateStore(":memory:")
        try:
            store.ensure_tower_formula("T-01", now_ts=1700000000)
            sched = ScrubSchedulerService(state_store=store)
            res = sched.run_batch(
                BatchExecutionRequest(
                    batch_id="SCHED-HOLD-1",
                    tower_id="T-01",
                    readings=bad_readings,
                    micro_batch_size=2,
                    expected_version=1,
                    commit=True,
                    now_ts=1700000500,
                )
            )
            self.assertEqual(res.commit_status, "held")
            self.assertFalse(res.guard_report.compliance_passed)
            self.assertEqual(store.get_active_formula("T-01").formula_version, 1)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
