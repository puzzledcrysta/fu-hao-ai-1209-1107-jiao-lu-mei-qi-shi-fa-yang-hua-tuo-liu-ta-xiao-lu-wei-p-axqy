"""Unit tests for tower_reduce exact rational 5-way parity and shard commutativity."""

from __future__ import annotations

import random
import unittest

from coke_desulf_batch.alkali_norm import AlkaliNormService, NormalizedSpraySample
from coke_desulf_batch.spray_intake import (
    IntakeWindowPolicy,
    SprayIntakeService,
    SprayReading,
    make_bypass_padding_slot,
)
from coke_desulf_batch.tower_reduce import TowerReduceService, compare_reductions
from coke_desulf_batch.tower_state import TowerStateStore


def _build_readings(count: int = 16) -> list[SprayReading]:
    rng = random.Random(314)
    out: list[SprayReading] = []
    for idx in range(count):
        out.append(
            SprayReading(
                reading_id=f"TR-{idx:03d}",
                tower_id="T-01",
                spray_level=(idx % 4) + 1,
                inlet_h2s_mg_nm3=4400.0 + rng.uniform(0.0, 1800.0),
                outlet_h2s_mg_nm3=14.0 + rng.uniform(0.0, 12.0),
                alkali_ph=8.5 + rng.uniform(0.0, 0.4),
                catalyst_conc_ppm=24.0 + rng.uniform(0.0, 9.0),
                gas_flow_k_nm3h=65.0 + rng.uniform(0.0, 22.0),
                liquid_gas_ratio=16.0 + rng.uniform(0.0, 6.0),
                tower_temp_c=31.0 + rng.uniform(0.0, 5.0),
                desulf_eff_pct=94.5 + rng.uniform(0.0, 4.2),
                stage_weight=0.75 + rng.uniform(0.0, 0.8),
                is_bypass_slot=(idx in {3, 11}),
                meter_ts=1700000000 + idx * 15,
            )
        )
    return out


class TestTowerReduce(unittest.TestCase):
    def setUp(self) -> None:
        self.store = TowerStateStore(":memory:")
        self.formula = self.store.ensure_tower_formula("T-01", now_ts=1700000000)
        self.intake = SprayIntakeService()
        self.norm = AlkaliNormService(state_store=self.store)
        self.reducer = TowerReduceService()

    def tearDown(self) -> None:
        self.store.close()

    def _run_mode(self, readings: list[SprayReading], mode: str):
        if mode == "single":
            mbs, _ = self.intake.slice_micro_batches(
                readings, IntakeWindowPolicy(tower_id="T-01", micro_batch_size=1)
            )
        elif mode == "micro":
            mbs, _ = self.intake.slice_micro_batches(
                readings, IntakeWindowPolicy(tower_id="T-01", micro_batch_size=5, pad_to_width=6)
            )
        elif mode == "full":
            mbs, _ = self.intake.slice_micro_batches(
                readings, IntakeWindowPolicy(tower_id="T-01", micro_batch_size=len(readings) + 5)
            )
        elif mode == "sharded":
            mbs, _ = self.intake.shard_by_spray_level(
                readings, IntakeWindowPolicy(tower_id="T-01")
            )
        else:
            shuffled = list(readings)
            random.Random(999).shuffle(shuffled)
            mbs, _ = self.intake.slice_micro_batches(
                shuffled, IntakeWindowPolicy(tower_id="T-01", micro_batch_size=3, pad_to_width=4)
            )
        shards = [
            self.reducer.reduce_micro_batch(
                self.norm.normalize_batch(mb, formula=self.formula),
                weights=self.formula.weights,
                bias=self.formula.bias,
            )
            for mb in mbs
        ]
        return self.reducer.finalize_reduction(self.reducer.merge_shards(shards))

    def test_five_way_execution_parity_exact(self) -> None:
        readings = _build_readings(18)
        full = self._run_mode(readings, "full")
        for mode in ("single", "micro", "shuffled", "sharded"):
            other = self._run_mode(readings, mode)
            cmp_res = compare_reductions("full", full, mode, other, tol=1e-15)
            self.assertTrue(cmp_res.passed, msg=f"Parity failed for {mode}: {cmp_res}")
            self.assertEqual(cmp_res.max_abs_diff, 0.0)
            self.assertTrue(cmp_res.digest_match)

    def test_bypass_padding_exact_zero_contribution(self) -> None:
        readings = _build_readings(10)
        res_base = self._run_mode(readings, "full")
        padded = list(readings) + [
            make_bypass_padding_slot("T-01", 1, i, 1700000000 + i, decoy_h2s=5.5e9)
            for i in range(6)
        ]
        res_padded = self._run_mode(padded, "full")
        cmp_res = compare_reductions("base", res_base, "padded", res_padded, tol=0.0)
        self.assertTrue(cmp_res.passed)
        self.assertEqual(res_base.effective_weight_sum, res_padded.effective_weight_sum)
        self.assertEqual(res_padded.bypass_samples, res_base.bypass_samples + 6)

    def test_shard_merge_order_commutativity(self) -> None:
        readings = _build_readings(16)
        mbs, _ = self.intake.shard_by_spray_level(readings, IntakeWindowPolicy(tower_id="T-01"))
        shards = [
            self.reducer.reduce_micro_batch(
                self.norm.normalize_batch(mb, formula=self.formula),
                weights=self.formula.weights,
                bias=self.formula.bias,
            )
            for mb in mbs
        ]
        fwd = self.reducer.finalize_reduction(self.reducer.merge_shards(shards))
        rev = self.reducer.finalize_reduction(self.reducer.merge_shards(list(reversed(shards))))
        self.assertEqual(fwd.reduction_digest, rev.reduction_digest)
        self.assertEqual(fwd.weight_gradients, rev.weight_gradients)
        self.assertEqual(fwd.weighted_loss, rev.weighted_loss)

    def test_mixed_formula_version_samples_rejected(self) -> None:
        s1 = NormalizedSpraySample(
            reading_id="S1",
            tower_id="T-01",
            spray_level=1,
            meter_ts=100,
            formula_version=1,
            features=(0.1, 0.2, 0.0, -0.1, 0.3, 0.0),
            target_eff_pct=96.0,
            effective_weight=1.0,
            is_active=True,
            has_sentinel_dropout=False,
            dropout_fields=(),
        )
        s2 = NormalizedSpraySample(
            reading_id="S2",
            tower_id="T-01",
            spray_level=2,
            meter_ts=110,
            formula_version=2,
            features=(0.1, 0.2, 0.0, -0.1, 0.3, 0.0),
            target_eff_pct=96.0,
            effective_weight=1.0,
            is_active=True,
            has_sentinel_dropout=False,
            dropout_fields=(),
        )
        with self.assertRaises(ValueError):
            self.reducer.reduce_samples(
                [s1, s2],
                tower_id="T-01",
                formula_version=1,
                weights=self.formula.weights,
                bias=self.formula.bias,
            )

    def test_quarantined_sample_excluded_from_weight_sum(self) -> None:
        readings = _build_readings(6)
        mbs, _ = self.intake.slice_micro_batches(
            readings, IntakeWindowPolicy(tower_id="T-01", micro_batch_size=10)
        )
        norm_mb = self.norm.normalize_batch(mbs[0], formula=self.formula)
        shard = self.reducer.reduce_micro_batch(
            norm_mb,
            weights=self.formula.weights,
            bias=self.formula.bias,
            guard_factors={"TR-000": 0.0, "TR-001": 0.25},
        )
        res = self.reducer.finalize_reduction(shard)
        self.assertEqual(res.quarantined_samples, 1)
        self.assertEqual(res.active_samples, 4)

    def test_all_bypass_batch_returns_zero_reduction(self) -> None:
        pads = [make_bypass_padding_slot("T-01", 1, i, 100 + i) for i in range(4)]
        res = self._run_mode(pads, "full")
        self.assertEqual(res.active_samples, 0)
        self.assertEqual(res.effective_weight_sum, 0.0)
        self.assertEqual(res.weighted_loss, 0.0)
        self.assertEqual(res.weight_gradients, (0.0,) * 6)


if __name__ == "__main__":
    unittest.main()
