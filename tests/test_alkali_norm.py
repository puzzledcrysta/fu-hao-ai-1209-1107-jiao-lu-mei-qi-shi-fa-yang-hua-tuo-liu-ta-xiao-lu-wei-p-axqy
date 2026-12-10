"""Unit tests for alkali_norm shift-invariant scaling, sentinel isolation, and pinning."""

from __future__ import annotations

import math
import unittest

from coke_desulf_batch.alkali_norm import (
    AlkaliNormService,
    FormulaPinMismatchError,
    compute_shift_invariant_stats,
)
from coke_desulf_batch.spray_intake import MaskedMicroBatch, SprayReading
from coke_desulf_batch.tower_state import AlkaliFormula, TowerStateStore


def _reading(
    idx: int,
    inlet: float = 5000.0,
    ph: float = 8.6,
    catalyst: float = 28.0,
    flow: float = 75.0,
    lg: float = 18.0,
    temp: float = 33.0,
    eff: float = 96.2,
    weight: float = 1.0,
    bypass: bool = False,
) -> SprayReading:
    return SprayReading(
        reading_id=f"N-{idx:03d}",
        tower_id="T-01",
        spray_level=(idx % 4) + 1,
        inlet_h2s_mg_nm3=inlet,
        outlet_h2s_mg_nm3=16.0,
        alkali_ph=ph,
        catalyst_conc_ppm=catalyst,
        gas_flow_k_nm3h=flow,
        liquid_gas_ratio=lg,
        tower_temp_c=temp,
        desulf_eff_pct=eff,
        stage_weight=weight,
        is_bypass_slot=bypass,
        meter_ts=1700000000 + idx * 10,
    )


class TestAlkaliNorm(unittest.TestCase):
    def test_shift_invariant_large_offset_h2s(self) -> None:
        base_readings = [
            _reading(1, inlet=5000.0, flow=70.0),
            _reading(2, inlet=5250.0, flow=75.0),
            _reading(3, inlet=4800.0, flow=82.0),
            _reading(4, inlet=5400.0, flow=68.0),
        ]
        offset = 1e9
        shifted_readings = [
            _reading(
                idx,
                inlet=r.inlet_h2s_mg_nm3 + offset,
                flow=r.gas_flow_k_nm3h + offset,
            )
            for idx, r in enumerate(base_readings, 1)
        ]
        svc = AlkaliNormService()
        vecs_base, stats_base = svc.normalize_with_batch_stats(base_readings)
        vecs_shift, stats_shift = svc.normalize_with_batch_stats(shifted_readings)

        self.assertAlmostEqual(stats_base[0].variance, stats_shift[0].variance, places=12)
        self.assertAlmostEqual(stats_base[3].variance, stats_shift[3].variance, places=12)
        for vb, vs in zip(vecs_base, vecs_shift):
            self.assertAlmostEqual(vb[0], vs[0], places=12)
            self.assertAlmostEqual(vb[3], vs[3], places=12)

    def test_zero_variance_constant_feature_guard(self) -> None:
        readings = [
            _reading(1, inlet=5200.0, ph=8.7, temp=33.0),
            _reading(2, inlet=5200.0, ph=8.7, temp=33.0),
            _reading(3, inlet=5200.0, ph=8.7, temp=33.0),
        ]
        svc = AlkaliNormService()
        vecs, stats = svc.normalize_with_batch_stats(readings)
        for st in stats:
            self.assertTrue(st.zero_variance_guarded)
            self.assertEqual(st.scale, 1.0)
            self.assertEqual(st.variance, 0.0)
        for vec in vecs:
            self.assertEqual(vec, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_analyzer_dropout_sentinel_isolation(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            formula = store.ensure_tower_formula("T-01")
            svc = AlkaliNormService(state_store=store)
            faulty = _reading(
                1,
                inlet=float("nan"),
                ph=-999.0,
                catalyst=float("inf"),
                flow=-5.0,
                lg=99999.0,
                temp=34.0,
            )
            mb = MaskedMicroBatch(
                batch_index=0,
                shard_key="mb-0",
                tower_id="T-01",
                readings=(faulty,),
                active_mask=(True,),
                effective_weights=(1.0,),
            )
            out = svc.normalize_batch(mb, formula=formula)
            self.assertEqual(out.sentinel_dropout_count, 1)
            sample = out.samples[0]
            self.assertTrue(sample.has_sentinel_dropout)
            self.assertEqual(len(sample.dropout_fields), 5)
            self.assertTrue(all(math.isfinite(v) for v in sample.features))
            self.assertEqual(sample.features[:5], (0.0, 0.0, 0.0, 0.0, 0.0))
        finally:
            store.close()

    def test_bypass_slot_zero_contribution_to_stats_and_vectors(self) -> None:
        clean = [_reading(1, inlet=5000.0), _reading(2, inlet=5600.0)]
        with_bypass = list(clean) + [
            _reading(3, inlet=1e11, ph=float("nan"), weight=0.0, bypass=True),
            _reading(4, inlet=-9999.0, flow=-9999.0, weight=5.0, bypass=True),
        ]
        stats_clean = compute_shift_invariant_stats(clean)
        stats_mixed = compute_shift_invariant_stats(with_bypass)
        self.assertEqual(stats_clean[0].mean, stats_mixed[0].mean)
        self.assertEqual(stats_clean[0].variance, stats_mixed[0].variance)

        store = TowerStateStore(":memory:")
        try:
            formula = store.ensure_tower_formula("T-01")
            svc = AlkaliNormService(state_store=store)
            sample = svc.normalize_sample(
                reading=with_bypass[2],
                is_active=False,
                effective_weight=0.0,
                formula=formula,
            )
            self.assertFalse(sample.is_active)
            self.assertEqual(sample.features, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            self.assertEqual(sample.effective_weight, 0.0)
        finally:
            store.close()

    def test_formula_version_pinning_rejects_mismatch(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            formula = store.ensure_tower_formula("T-01")
            svc = AlkaliNormService(state_store=store)
            mb = MaskedMicroBatch(
                batch_index=0,
                shard_key="mb-0",
                tower_id="T-01",
                readings=(_reading(1),),
                active_mask=(True,),
                effective_weights=(1.0,),
            )
            with self.assertRaises(FormulaPinMismatchError):
                svc.normalize_batch(mb, formula=formula, pinned_version=99)

            rolled = AlkaliFormula(
                formula_version=2,
                tower_id="T-01",
                feature_names=formula.feature_names,
                centers=formula.centers,
                scales=formula.scales,
                weights=formula.weights,
                bias=formula.bias,
                base_alkali_g_l=formula.base_alkali_g_l,
                status="rolled_back",
                created_ts=formula.created_ts,
            )
            with self.assertRaises(FormulaPinMismatchError):
                svc.normalize_batch(mb, formula=rolled)
        finally:
            store.close()

    def test_extreme_scale_values_clipped_finitely(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            formula = store.ensure_tower_formula("T-01")
            svc = AlkaliNormService(state_store=store, clip_z=10.0)
            huge = _reading(1, inlet=1e11, flow=1e10)
            sample = svc.normalize_sample(huge, True, 1.0, formula)
            self.assertTrue(all(math.isfinite(v) for v in sample.features))
            self.assertEqual(sample.features[0], 10.0)
            self.assertEqual(sample.features[3], 10.0)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
