"""Spray-stage telemetry intake, window cutoff filtering, and micro-batch sharding."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Iterable, Mapping

from .contracts import IntakeSummary, IntakeWindowPolicy, MaskedMicroBatch, SprayReading

REQUIRED_READING_KEYS: tuple[str, ...] = (
    "reading_id", "tower_id", "spray_level", "inlet_h2s_mg_nm3", "outlet_h2s_mg_nm3",
    "alkali_ph", "catalyst_conc_ppm", "gas_flow_k_nm3h", "liquid_gas_ratio",
    "tower_temp_c", "desulf_eff_pct", "stage_weight", "is_bypass_slot", "meter_ts",
)


def canonical_reading_key(reading: SprayReading) -> tuple[int, str, int, str]:
    """Deterministic ordering key across spray stages and arrival permutations."""
    return (int(reading.meter_ts), str(reading.tower_id), int(reading.spray_level), str(reading.reading_id))


def is_slot_active(reading: SprayReading) -> bool:
    """Return True iff the reading represents an active, non-bypass spray slot."""
    if reading.is_bypass_slot:
        return False
    return math.isfinite(reading.stage_weight) and reading.stage_weight > 0.0


def make_bypass_padding_slot(
    tower_id: str,
    spray_level: int,
    slot_index: int,
    meter_ts: int,
    decoy_h2s: float = 0.0,
) -> SprayReading:
    """Create a deterministic bypass/padding slot carrying zero effective weight."""
    return SprayReading(
        reading_id=f"PAD-{tower_id}-L{spray_level}-{slot_index:04d}",
        tower_id=tower_id,
        spray_level=spray_level,
        inlet_h2s_mg_nm3=decoy_h2s,
        outlet_h2s_mg_nm3=decoy_h2s,
        alkali_ph=0.0,
        catalyst_conc_ppm=0.0,
        gas_flow_k_nm3h=0.0,
        liquid_gas_ratio=0.0,
        tower_temp_c=0.0,
        desulf_eff_pct=0.0,
        stage_weight=0.0,
        is_bypass_slot=True,
        meter_ts=meter_ts,
    )


def coerce_spray_reading(raw: SprayReading | Mapping[str, object]) -> SprayReading:
    """Validate and coerce raw telemetry payload into an immutable SprayReading."""
    if isinstance(raw, SprayReading):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError(f"Expected SprayReading or Mapping, got {type(raw).__name__}")
    missing = [key for key in REQUIRED_READING_KEYS if key not in raw]
    if missing:
        raise ValueError(f"Missing required spray telemetry fields: {', '.join(missing)}")

    spray_level = int(raw["spray_level"])
    if spray_level < 1:
        raise ValueError(f"spray_level must be >= 1, got {spray_level}")
    reading_id = str(raw["reading_id"]).strip()
    tower_id = str(raw["tower_id"]).strip()
    if not reading_id or not tower_id:
        raise ValueError("reading_id and tower_id must be non-empty strings")

    return SprayReading(
        reading_id=reading_id,
        tower_id=tower_id,
        spray_level=spray_level,
        inlet_h2s_mg_nm3=float(raw["inlet_h2s_mg_nm3"]),
        outlet_h2s_mg_nm3=float(raw["outlet_h2s_mg_nm3"]),
        alkali_ph=float(raw["alkali_ph"]),
        catalyst_conc_ppm=float(raw["catalyst_conc_ppm"]),
        gas_flow_k_nm3h=float(raw["gas_flow_k_nm3h"]),
        liquid_gas_ratio=float(raw["liquid_gas_ratio"]),
        tower_temp_c=float(raw["tower_temp_c"]),
        desulf_eff_pct=float(raw["desulf_eff_pct"]),
        stage_weight=float(raw["stage_weight"]),
        is_bypass_slot=bool(raw["is_bypass_slot"]),
        meter_ts=int(raw["meter_ts"]),
    )


class SprayIntakeService:
    """Filters future/stale meter windows, masks bypass slots, and slices batches."""

    def filter_readings(
        self,
        readings: Iterable[SprayReading | Mapping[str, object]],
        policy: IntakeWindowPolicy,
    ) -> tuple[list[SprayReading], IntakeSummary]:
        """Apply tower match, meter-window cutoff, and optional canonical sorting."""
        coerced = [coerce_spray_reading(item) for item in readings]
        accepted: list[SprayReading] = []
        future_ids: list[str] = []
        stale_count = 0
        other_tower_count = 0

        for item in coerced:
            if item.tower_id != policy.tower_id:
                other_tower_count += 1
                continue
            if policy.cutoff_ts is not None and item.meter_ts > policy.cutoff_ts:
                future_ids.append(item.reading_id)
                continue
            if policy.min_ts is not None and item.meter_ts < policy.min_ts:
                stale_count += 1
                continue
            accepted.append(item)

        if policy.sort_canonical:
            accepted.sort(key=canonical_reading_key)

        active_count = sum(1 for item in accepted if is_slot_active(item))
        summary = IntakeSummary(
            tower_id=policy.tower_id,
            total_received=len(coerced),
            accepted_count=len(accepted),
            active_count=active_count,
            bypass_count=len(accepted) - active_count,
            future_excluded_count=len(future_ids),
            stale_excluded_count=stale_count,
            other_tower_excluded_count=other_tower_count,
            excluded_future_ids=tuple(sorted(future_ids)),
            micro_batch_count=0,
        )
        return accepted, summary

    def build_masked_batch(
        self,
        batch_index: int,
        shard_key: str,
        tower_id: str,
        readings: list[SprayReading],
        pad_to_width: int = 0,
        decoy_h2s: float = 0.0,
    ) -> MaskedMicroBatch:
        """Tag active masks, enforce exact zero weight on bypass slots, and pad."""
        padded = list(readings)
        if pad_to_width > 0 and len(padded) < pad_to_width:
            pad_ts = padded[-1].meter_ts if padded else 0
            pad_level = padded[-1].spray_level if padded else 1
            for pad_idx in range(len(padded), pad_to_width):
                padded.append(
                    make_bypass_padding_slot(
                        tower_id, pad_level, batch_index * 1000 + pad_idx, pad_ts, decoy_h2s
                    )
                )

        active_flags = tuple(is_slot_active(item) for item in padded)
        weights = tuple(float(item.stage_weight) if flag else 0.0 for item, flag in zip(padded, active_flags))
        return MaskedMicroBatch(
            batch_index=batch_index,
            shard_key=shard_key,
            tower_id=tower_id,
            readings=tuple(padded),
            active_mask=active_flags,
            effective_weights=weights,
        )

    def slice_micro_batches(
        self,
        readings: Iterable[SprayReading | Mapping[str, object]],
        policy: IntakeWindowPolicy,
        decoy_pad_h2s: float = 0.0,
    ) -> tuple[list[MaskedMicroBatch], IntakeSummary]:
        """Filter readings by window policy and slice into masked micro-batches."""
        if policy.micro_batch_size < 1:
            raise ValueError("micro_batch_size must be >= 1")
        accepted, base_summary = self.filter_readings(readings, policy)
        step = policy.micro_batch_size
        batches = [
            self.build_masked_batch(
                idx, f"mb-{idx:04d}", policy.tower_id, accepted[offset : offset + step],
                policy.pad_to_width, decoy_pad_h2s,
            )
            for idx, offset in enumerate(range(0, len(accepted), step))
        ]
        return batches, replace(base_summary, micro_batch_count=len(batches))

    def shard_by_spray_level(
        self,
        readings: Iterable[SprayReading | Mapping[str, object]],
        policy: IntakeWindowPolicy,
    ) -> tuple[list[MaskedMicroBatch], IntakeSummary]:
        """Partition filtered telemetry into independent spray-level shards."""
        accepted, base_summary = self.filter_readings(readings, policy)
        grouped: dict[int, list[SprayReading]] = {}
        for item in accepted:
            grouped.setdefault(item.spray_level, []).append(item)

        shards = [
            self.build_masked_batch(
                idx, f"spray-L{level}", policy.tower_id, grouped[level], policy.pad_to_width
            )
            for idx, level in enumerate(sorted(grouped))
        ]
        return shards, replace(base_summary, micro_batch_count=len(shards))
