"""Unit tests for tower_state SQLite WAL persistence, locking, idempotency, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from coke_desulf_batch.tower_state import (
    BatchConflictError,
    OptimisticLockError,
    QuarantinedStageRecord,
    TowerStateStore,
)


class TestTowerState(unittest.TestCase):
    def _commit(self, store: TowerStateStore, batch_id: str, exp_ver: int, weights: tuple[float, ...], bias: float, digest: str, ts: int):
        return store.commit_batch_update(
            batch_id, "T-01", exp_ver, weights, bias, 19.0, None, None,
            8, 8, 0, 1.0, 0.3, digest, "committed", {"ok": True}, "", ts,
        )

    def test_wal_mode_and_initial_formula_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TowerStateStore(Path(tmp) / "desulf.sqlite3")
            try:
                self.assertEqual(store.journal_mode, "wal")
                f1 = store.ensure_tower_formula("T-01", now_ts=1700000000)
                self.assertEqual((f1.formula_version, f1.status), (1, "active"))
                self.assertEqual(store.ensure_tower_formula("T-01", now_ts=1700000010).formula_version, 1)
            finally:
                store.close()

    def test_optimistic_lock_rejects_stale_version(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            f1 = store.ensure_tower_formula("T-01", now_ts=100)
            f2, _, _ = self._commit(store, "B-1", 1, tuple(w + 0.1 for w in f1.weights), 96.0, "dig-1", 110)
            self.assertEqual(f2.formula_version, 2)
            with self.assertRaises(OptimisticLockError):
                self._commit(store, "B-STALE", 1, f1.weights, 95.0, "dig-stale", 120)
            self.assertEqual(store.get_active_formula("T-01").formula_version, 2)
        finally:
            store.close()

    def test_idempotent_batch_commit_replay(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            f1 = store.ensure_tower_formula("T-01", now_ts=100)
            f2, rec1, replay1 = self._commit(store, "B-IDEM", 1, f1.weights, 96.1, "digest-abc", 105)
            f2_dup, rec2, replay2 = self._commit(store, "B-IDEM", 1, f1.weights, 96.1, "digest-abc", 106)
            self.assertFalse(replay1)
            self.assertTrue(replay2)
            self.assertEqual((f2.formula_version, rec1.batch_id), (f2_dup.formula_version, rec2.batch_id))
        finally:
            store.close()

    def test_conflicting_batch_id_digest_rejected(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            f1 = store.ensure_tower_formula("T-01", now_ts=100)
            self._commit(store, "B-CONF", 1, f1.weights, 96.1, "digest-orig", 105)
            with self.assertRaises(BatchConflictError):
                self._commit(store, "B-CONF", 1, f1.weights, 95.0, "digest-tampered", 106)
        finally:
            store.close()

    def test_rollback_isolates_higher_versions_and_commits(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            f1 = store.ensure_tower_formula("T-01", now_ts=100)
            f2, _, _ = self._commit(store, "B-V2", 1, tuple(w + 0.05 for w in f1.weights), 96.3, "dig-v2", 110)
            self._commit(store, "B-V3-BAD", 2, tuple(w + 5.0 for w in f2.weights), 80.0, "dig-v3", 120)
            rb = store.rollback_formula("T-01", target_version=2, reason="bad_batch")
            self.assertEqual((rb.restored_version, rb.rolled_back_versions, rb.rolled_back_batches), (2, (3,), ("B-V3-BAD",)))
            active = store.get_active_formula("T-01")
            self.assertEqual((active.formula_version, active.weights), (2, f2.weights))
            ckpt = store.get_latest_active_checkpoint("T-01")
            self.assertIsNotNone(ckpt)
            assert ckpt is not None
            self.assertEqual(ckpt.formula_version, 2)
            self.assertEqual([c.batch_id for c in store.list_commits("T-01", include_rolled_back=False)], ["B-V2"])
        finally:
            store.close()

    def test_quarantined_stage_persistence_and_listing(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            rec = QuarantinedStageRecord("Q-B1-R9", "B1", "T-01", 3, "R9", "spray_flooding_choked", "critical", 0.0, 192.5, 1700000100)
            self.assertEqual(store.record_quarantined_stages([rec]), 1)
            rows = store.list_quarantined_stages("T-01")
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0].reading_id, rows[0].reason_code), ("R9", "spray_flooding_choked"))
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
