"""Unit tests for scrub_replay parity fuzzer, rollback replay, and memory benchmark."""

from __future__ import annotations

import unittest

from coke_desulf_batch.scrub_replay import (
    ScrubReplayService,
    generate_tower_telemetry,
)


class TestScrubReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.replay = ScrubReplayService()

    def test_five_way_parity_fuzz_passes(self) -> None:
        report = self.replay.run_five_way_parity_fuzz(seeds=2, samples_per_seed=12)
        self.assertTrue(report.all_passed)
        self.assertEqual(report.seeds_tested, 2)
        self.assertEqual(report.digest_mismatches, 0)
        self.assertEqual(report.max_abs_diff, 0.0)
        self.assertEqual(report.weight_max_diff, 0.0)

    def test_rollback_isolation_replay_passes(self) -> None:
        report = self.replay.run_rollback_isolation_replay()
        self.assertTrue(report.passed)
        self.assertTrue(report.stale_lock_rejected)
        self.assertTrue(report.idempotent_replay_verified)
        self.assertTrue(report.dirty_state_isolated)
        self.assertEqual(report.rollback_restored_version, 2)
        self.assertEqual(report.rolled_back_versions, (3,))

    def test_memory_scaling_bench_bounded(self) -> None:
        report = self.replay.run_memory_scaling_bench(items=80, batches=4)
        self.assertEqual(report.total_items, 80)
        self.assertEqual(report.total_batches, 4)
        self.assertTrue(report.memory_bounded)
        self.assertGreater(report.items_per_sec, 0.0)
        self.assertGreater(report.peak_memory_kib, 0.0)

    def test_generator_respects_future_and_bypass_counts(self) -> None:
        readings, cutoff_ts = generate_tower_telemetry(
            tower_id="T-GEN", count=12, seed=9, future_count=3, bypass_ratio=0.25
        )
        self.assertEqual(len(readings), 15)
        future_rows = [r for r in readings if r.meter_ts > cutoff_ts]
        self.assertEqual(len(future_rows), 3)

    def test_fault_replay_bundle_all_passed(self) -> None:
        summary = self.replay.run_fault_replay(seeds=2)
        self.assertTrue(summary.all_passed)
        self.assertTrue(summary.parity.all_passed)
        self.assertTrue(summary.rollback.passed)

    def test_generator_deterministic_across_same_seed(self) -> None:
        a, ca = generate_tower_telemetry(tower_id="T-DET", count=10, seed=123)
        b, cb = generate_tower_telemetry(tower_id="T-DET", count=10, seed=123)
        self.assertEqual(ca, cb)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
