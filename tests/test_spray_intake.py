"""Unit tests for spray_intake window cutoff, bypass masking, and sharding."""

from __future__ import annotations

import random
import unittest

from coke_desulf_batch.spray_intake import (
    IntakeWindowPolicy,
    SprayIntakeService,
    SprayReading,
    coerce_spray_reading,
)


def _make_reading(
    idx: int,
    spray_level: int = 1,
    meter_ts: int = 1700000100,
    is_bypass: bool = False,
    stage_weight: float = 1.0,
    tower_id: str = "T-01",
) -> SprayReading:
    return SprayReading(
        reading_id=f"R-{idx:03d}",
        tower_id=tower_id,
        spray_level=spray_level,
        inlet_h2s_mg_nm3=4800.0 + idx * 35.0,
        outlet_h2s_mg_nm3=18.0 + idx * 0.4,
        alkali_ph=8.65,
        catalyst_conc_ppm=28.0,
        gas_flow_k_nm3h=74.0,
        liquid_gas_ratio=18.5,
        tower_temp_c=33.0,
        desulf_eff_pct=96.4,
        stage_weight=stage_weight,
        is_bypass_slot=is_bypass,
        meter_ts=meter_ts,
    )


class TestSprayIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SprayIntakeService()

    def test_future_meter_window_exclusion(self) -> None:
        readings = [
            _make_reading(1, meter_ts=1000),
            _make_reading(2, meter_ts=1050),
            _make_reading(3, meter_ts=1100),
            _make_reading(4, meter_ts=1101),
            _make_reading(5, meter_ts=1500),
        ]
        policy = IntakeWindowPolicy(tower_id="T-01", cutoff_ts=1100, micro_batch_size=4)
        accepted, summary = self.svc.filter_readings(readings, policy)
        self.assertEqual(len(accepted), 3)
        self.assertEqual(summary.future_excluded_count, 2)
        self.assertEqual(summary.excluded_future_ids, ("R-004", "R-005"))

    def test_bypass_and_zero_weight_slots_masked(self) -> None:
        readings = [
            _make_reading(1, stage_weight=1.2, is_bypass=False),
            _make_reading(2, stage_weight=1.5, is_bypass=True),
            _make_reading(3, stage_weight=0.0, is_bypass=False),
            _make_reading(4, stage_weight=-0.5, is_bypass=False),
        ]
        policy = IntakeWindowPolicy(tower_id="T-01", micro_batch_size=4)
        batches, summary = self.svc.slice_micro_batches(readings, policy)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].active_mask, (True, False, False, False))
        self.assertEqual(batches[0].effective_weights, (1.2, 0.0, 0.0, 0.0))
        self.assertEqual(summary.active_count, 1)
        self.assertEqual(summary.bypass_count, 3)

    def test_padding_slots_carry_zero_weight(self) -> None:
        readings = [_make_reading(1, stage_weight=1.0), _make_reading(2, stage_weight=1.4)]
        policy = IntakeWindowPolicy(tower_id="T-01", micro_batch_size=4, pad_to_width=6)
        batches, _ = self.svc.slice_micro_batches(readings, policy, decoy_pad_h2s=9.5e8)
        self.assertEqual(len(batches), 1)
        mb = batches[0]
        self.assertEqual(len(mb.readings), 6)
        self.assertEqual(mb.active_count, 2)
        self.assertEqual(mb.bypass_count, 4)
        self.assertTrue(all(w == 0.0 for w in mb.effective_weights[2:]))
        self.assertTrue(all(r.is_bypass_slot for r in mb.readings[2:]))

    def test_canonical_ordering_across_shuffled_arrivals(self) -> None:
        base = [
            _make_reading(i, spray_level=(i % 4) + 1, meter_ts=2000 + (i // 2) * 10)
            for i in range(1, 13)
        ]
        shuffled = list(base)
        random.Random(77).shuffle(shuffled)
        policy = IntakeWindowPolicy(tower_id="T-01", micro_batch_size=5, sort_canonical=True)
        a_out, _ = self.svc.filter_readings(base, policy)
        b_out, _ = self.svc.filter_readings(shuffled, policy)
        self.assertEqual([r.reading_id for r in a_out], [r.reading_id for r in b_out])

    def test_shard_by_spray_level_preserves_counts(self) -> None:
        readings = [
            _make_reading(1, spray_level=1),
            _make_reading(2, spray_level=3),
            _make_reading(3, spray_level=2, is_bypass=True),
            _make_reading(4, spray_level=1),
            _make_reading(5, spray_level=3),
            _make_reading(6, spray_level=2, tower_id="T-OTHER"),
        ]
        policy = IntakeWindowPolicy(tower_id="T-01")
        shards, summary = self.svc.shard_by_spray_level(readings, policy)
        self.assertEqual([s.shard_key for s in shards], ["spray-L1", "spray-L2", "spray-L3"])
        self.assertEqual(summary.other_tower_excluded_count, 1)
        self.assertEqual(sum(s.active_count for s in shards), summary.active_count)
        self.assertEqual(sum(s.bypass_count for s in shards), summary.bypass_count)

    def test_invalid_payload_rejected(self) -> None:
        with self.assertRaises(ValueError):
            coerce_spray_reading({"reading_id": "X", "tower_id": "T-01"})
        bad = _make_reading(1).as_dict()
        bad["spray_level"] = 0
        with self.assertRaises(ValueError):
            coerce_spray_reading(bad)


if __name__ == "__main__":
    unittest.main()
