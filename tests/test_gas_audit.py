"""Unit tests for gas_audit reconciliation digests, stage drift, and anomalous holds."""

from __future__ import annotations

import unittest

from coke_desulf_batch.gas_audit import GasAuditService, formula_parameter_digest
from coke_desulf_batch.scrub_replay import generate_tower_telemetry
from coke_desulf_batch.scrub_sched import BatchExecutionRequest, ScrubSchedulerService
from coke_desulf_batch.spray_intake import SprayReading
from coke_desulf_batch.tower_reduce import TowerReductionResult
from coke_desulf_batch.tower_state import TowerStateStore


class TestGasAudit(unittest.TestCase):
    def test_reconcile_clean_batch_verdict_pass(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            pre = store.ensure_tower_formula("T-01", now_ts=1700000000)
            sched = ScrubSchedulerService(state_store=store)
            audit = GasAuditService(state_store=store)
            readings, cutoff_ts = generate_tower_telemetry(
                tower_id="T-01", count=16, seed=71, include_flooded=False
            )
            step = sched.run_batch(
                BatchExecutionRequest(
                    batch_id="AUD-OK-1",
                    tower_id="T-01",
                    readings=tuple(readings),
                    cutoff_ts=cutoff_ts,
                    micro_batch_size=4,
                    commit=True,
                    now_ts=1700000400,
                )
            )
            rep = audit.reconcile_batch(
                pre_formula=pre,
                step_result=step,
                readings=readings,
                cutoff_ts=cutoff_ts,
                reference_reduction=step.reduction,
            )
            self.assertEqual(rep.verdict, "PASS")
            self.assertEqual(rep.hold_reasons, ())
            self.assertNotEqual(rep.pre_param_digest, rep.post_param_digest)
            self.assertEqual(rep.parity_max_diff, 0.0)
        finally:
            store.close()

    def test_cross_stage_drift_excludes_bypass_and_future(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            audit = GasAuditService(state_store=store)
            readings = [
                SprayReading("A1", "T-01", 1, 5000, 15, 8.6, 28, 70, 18, 32, 96.0, 1.0, False, 100),
                SprayReading("A2", "T-01", 1, 5000, 999, 8.6, 28, 70, 18, 32, 10.0, 0.0, True, 105),
                SprayReading("A3", "T-01", 2, 5000, 12, 8.7, 29, 70, 20, 32, 98.0, 1.0, False, 110),
                SprayReading("A4", "T-01", 2, 5000, 500, 8.7, 29, 70, 20, 32, 40.0, 1.0, False, 500),
            ]
            metrics, dispersion = audit.compute_stage_drift(readings, cutoff_ts=120)
            self.assertEqual(len(metrics), 2)
            self.assertEqual(metrics[0].mean_desulf_eff_pct, 96.0)
            self.assertEqual(metrics[0].bypass_count, 1)
            self.assertEqual(metrics[1].mean_desulf_eff_pct, 98.0)
            self.assertAlmostEqual(dispersion, 2.0, places=12)
        finally:
            store.close()

    def test_parity_mismatch_triggers_hold_verdict(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            pre = store.ensure_tower_formula("T-01", now_ts=1700000000)
            sched = ScrubSchedulerService(state_store=store)
            audit = GasAuditService(state_store=store)
            readings, cutoff_ts = generate_tower_telemetry(tower_id="T-01", count=12, seed=72)
            step = sched.run_batch(
                BatchExecutionRequest(
                    batch_id="AUD-MIS-1",
                    tower_id="T-01",
                    readings=tuple(readings),
                    cutoff_ts=cutoff_ts,
                    commit=False,
                )
            )
            tampered_ref = TowerReductionResult(
                tower_id="T-01",
                formula_version=1,
                shard_count=1,
                active_samples=step.reduction.active_samples,
                bypass_samples=step.reduction.bypass_samples,
                quarantined_samples=0,
                effective_weight_sum=step.reduction.effective_weight_sum,
                weighted_loss=step.reduction.weighted_loss + 0.05,
                bias_gradient=step.reduction.bias_gradient,
                weight_gradients=step.reduction.weight_gradients,
                predicted_mean_eff_pct=step.reduction.predicted_mean_eff_pct,
                observed_mean_eff_pct=step.reduction.observed_mean_eff_pct,
                reduction_digest="tampered-digest",
            )
            rep = audit.reconcile_batch(
                pre_formula=pre,
                step_result=step,
                readings=readings,
                cutoff_ts=cutoff_ts,
                reference_reduction=tampered_ref,
            )
            self.assertEqual(rep.verdict, "HOLD")
            self.assertTrue(any(r.startswith("parity_mismatch:") for r in rep.hold_reasons))
        finally:
            store.close()

    def test_excessive_stage_dispersion_triggers_hold(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            pre = store.ensure_tower_formula("T-01", now_ts=1700000000)
            sched = ScrubSchedulerService(state_store=store)
            audit = GasAuditService(state_store=store, max_stage_dispersion_pct=10.0)
            readings = (
                SprayReading("D1", "T-01", 1, 5000, 12, 8.7, 28, 70, 19, 32, 98.0, 1.0, False, 100),
                SprayReading("D2", "T-01", 2, 5000, 42, 8.5, 26, 70, 17, 34, 83.0, 1.0, False, 110),
            )
            step = sched.run_batch(
                BatchExecutionRequest(
                    batch_id="AUD-DISP-1",
                    tower_id="T-01",
                    readings=readings,
                    commit=False,
                )
            )
            rep = audit.reconcile_batch(pre_formula=pre, step_result=step, readings=readings)
            self.assertEqual(rep.verdict, "HOLD")
            self.assertAlmostEqual(rep.stage_eff_dispersion_pct, 15.0, places=6)
            self.assertTrue(any("stage_dispersion_excessive" in r for r in rep.hold_reasons))
        finally:
            store.close()

    def test_tower_audit_digest_excludes_rolled_back_lineage(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            store.ensure_tower_formula("T-01", now_ts=1700000000)
            sched = ScrubSchedulerService(state_store=store)
            audit = GasAuditService(state_store=store)

            r1, c1 = generate_tower_telemetry(tower_id="T-01", count=10, seed=81)
            r2, c2 = generate_tower_telemetry(tower_id="T-01", count=10, seed=82)
            sched.run_batch(BatchExecutionRequest("AUD-B1", "T-01", tuple(r1), c1, commit=True, now_ts=100))
            sched.run_batch(BatchExecutionRequest("AUD-B2", "T-01", tuple(r2), c2, commit=True, now_ts=200))
            store.rollback_formula("T-01", target_version=2, reason="audit_check")

            digest = audit.build_tower_audit_digest("T-01")
            self.assertEqual(digest.active_version, 2)
            self.assertEqual(digest.active_commit_count, 1)
            self.assertEqual(digest.rolled_back_commit_count, 1)
            self.assertEqual(digest.latest_checkpoint_version, 2)
            self.assertEqual([b["batch_id"] for b in digest.recent_active_batches], ["AUD-B1"])
        finally:
            store.close()

    def test_formula_parameter_digest_deterministic(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            f1 = store.ensure_tower_formula("T-01", now_ts=100)
            d1 = formula_parameter_digest(f1)
            d2 = formula_parameter_digest(f1)
            self.assertEqual(len(d1), 24)
            self.assertEqual(d1, d2)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
