"""Shift-invariant scaling, analyzer sentinel isolation, and zero-variance guard."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable

from ..spray_intake.contracts import MaskedMicroBatch, SprayReading
from ..tower_state.contracts import AlkaliFormula
from ..tower_state.service import TowerStateStore
from .contracts import (
    FEATURE_ORDER, FeatureNormStats, FormulaPinMismatchError,
    NormalizedMicroBatch, NormalizedSpraySample,
)

DCS_SENTINEL_CODES: frozenset[float] = frozenset({-999.0, -9999.0, 99999.0})
PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "inlet_h2s_mg_nm3": (0.0, 1e12),
    "alkali_ph": (0.1, 14.0),
    "catalyst_conc_ppm": (0.0, 1e9),
    "gas_flow_k_nm3h": (1e-6, 1e12),
    "liquid_gas_ratio": (1e-6, 1e9),
    "tower_temp_c": (-20.0, 150.0),
}


def is_analyzer_sentinel(feature_name: str, value: float) -> bool:
    """Detect non-finite values, DCS dropout codes, or physically impossible readings."""
    if (not math.isfinite(value)) or (value in DCS_SENTINEL_CODES):
        return True
    low, high = PHYSICAL_BOUNDS[feature_name]
    return value < low or value > high


def extract_raw_features(reading: SprayReading) -> tuple[float, ...]:
    """Extract ordered feature tuple from a SprayReading."""
    return (
        float(reading.inlet_h2s_mg_nm3), float(reading.alkali_ph), float(reading.catalyst_conc_ppm),
        float(reading.gas_flow_k_nm3h), float(reading.liquid_gas_ratio), float(reading.tower_temp_c),
    )


def compute_shift_invariant_stats(
    readings: Iterable[SprayReading],
    fallback_centers: tuple[float, ...] | None = None,
    eps_var: float = 1e-18,
) -> tuple[FeatureNormStats, ...]:
    """Compute exact shifted weighted mean/variance over active non-bypass readings."""
    active_items = [
        item for item in readings
        if (not item.is_bypass_slot) and math.isfinite(item.stage_weight) and item.stage_weight > 0.0
    ]
    centers = fallback_centers if fallback_centers is not None else (0.0,) * len(FEATURE_ORDER)
    stats: list[FeatureNormStats] = []

    for col_idx, name in enumerate(FEATURE_ORDER):
        clean_pairs: list[tuple[Fraction, Fraction]] = []
        sentinel_count = 0
        for item in active_items:
            raw_val = extract_raw_features(item)[col_idx]
            if is_analyzer_sentinel(name, raw_val):
                sentinel_count += 1
                val = centers[col_idx]
            else:
                val = raw_val
            clean_pairs.append((Fraction(val), Fraction(float(item.stage_weight))))

        if not clean_pairs:
            stats.append(FeatureNormStats(name, 0, float(centers[col_idx]), 0.0, 1.0, float(centers[col_idx]), True, sentinel_count))
            continue

        anchor = clean_pairs[0][0]
        weight_sum = Fraction(0)
        shifted_sum = Fraction(0)
        shifted_sq_sum = Fraction(0)
        for val_f, w_f in clean_pairs:
            delta = val_f - anchor
            weight_sum += w_f
            shifted_sum += w_f * delta
            shifted_sq_sum += w_f * delta * delta

        mean_delta = shifted_sum / weight_sum
        mean_exact = anchor + mean_delta
        var_exact = max(Fraction(0), (shifted_sq_sum / weight_sum) - (mean_delta * mean_delta))
        var_float = float(var_exact)
        if var_float <= eps_var:
            stats.append(FeatureNormStats(name, len(clean_pairs), float(mean_exact), 0.0, 1.0, float(anchor), True, sentinel_count))
        else:
            stats.append(FeatureNormStats(name, len(clean_pairs), float(mean_exact), var_float, math.sqrt(var_float), float(anchor), False, sentinel_count))
    return tuple(stats)


class AlkaliNormService:
    """Pins normalization to an active AlkaliFormula and isolates bypass/sentinel slots."""

    def __init__(
        self,
        state_store: TowerStateStore | None = None,
        eps_scale: float = 1e-12,
        clip_z: float = 12.0,
    ) -> None:
        self._state_store = state_store
        self._eps_scale = float(eps_scale)
        self._clip_z = float(clip_z)

    def resolve_formula(
        self,
        tower_id: str,
        formula: AlkaliFormula | None = None,
        pinned_version: int | None = None,
    ) -> AlkaliFormula:
        """Load and validate active AlkaliFormula against optional pinned version."""
        resolved = formula
        if resolved is None:
            if self._state_store is None:
                raise ValueError("Either formula or state_store must be provided")
            resolved = self._state_store.get_active_formula(tower_id)
        if resolved.tower_id != tower_id:
            raise FormulaPinMismatchError(f"Formula tower {resolved.tower_id} does not match batch tower {tower_id}")
        if resolved.status == "rolled_back":
            raise FormulaPinMismatchError(f"Formula v{resolved.formula_version} for {tower_id} has been rolled back")
        if pinned_version is not None and resolved.formula_version != pinned_version:
            raise FormulaPinMismatchError(f"Pinned formula v{pinned_version} mismatches active v{resolved.formula_version}")
        return resolved

    def _scale_value(self, raw_val: float, center: float, scale: float) -> float:
        denom = scale if (math.isfinite(scale) and abs(scale) > self._eps_scale) else 1.0
        z_val = float((Fraction(raw_val) - Fraction(center)) / Fraction(denom))
        return max(-self._clip_z, min(self._clip_z, z_val))

    def normalize_sample(
        self,
        reading: SprayReading,
        is_active: bool,
        effective_weight: float,
        formula: AlkaliFormula,
    ) -> NormalizedSpraySample:
        """Normalize a single spray reading; bypass slots produce exact zero vectors."""
        if (not is_active) or reading.is_bypass_slot or effective_weight <= 0.0:
            return NormalizedSpraySample(
                reading.reading_id, reading.tower_id, reading.spray_level, reading.meter_ts,
                formula.formula_version, (0.0,) * len(FEATURE_ORDER), 0.0, 0.0, False, False, (),
            )

        raw_vals = extract_raw_features(reading)
        norm_vals: list[float] = []
        dropouts: list[str] = []
        for idx, name in enumerate(FEATURE_ORDER):
            raw_v = raw_vals[idx]
            if is_analyzer_sentinel(name, raw_v):
                dropouts.append(name)
                norm_vals.append(0.0)
            else:
                norm_vals.append(self._scale_value(raw_v, formula.centers[idx], formula.scales[idx]))

        target = float(reading.desulf_eff_pct)
        if not math.isfinite(target):
            dropouts.append("desulf_eff_pct")
            target = float(formula.bias)

        return NormalizedSpraySample(
            reading.reading_id, reading.tower_id, reading.spray_level, reading.meter_ts,
            formula.formula_version, tuple(norm_vals), target, float(effective_weight),
            True, bool(dropouts), tuple(dropouts),
        )

    def normalize_batch(
        self,
        micro_batch: MaskedMicroBatch,
        formula: AlkaliFormula | None = None,
        pinned_version: int | None = None,
    ) -> NormalizedMicroBatch:
        """Normalize every slot in a MaskedMicroBatch under a single formula version."""
        resolved = self.resolve_formula(micro_batch.tower_id, formula, pinned_version)
        samples = tuple(
            self.normalize_sample(reading, active, weight, resolved)
            for reading, active, weight in zip(micro_batch.readings, micro_batch.active_mask, micro_batch.effective_weights)
        )
        dropout_count = sum(1 for sample in samples if sample.has_sentinel_dropout)
        return NormalizedMicroBatch(
            micro_batch.batch_index, micro_batch.shard_key, micro_batch.tower_id,
            resolved.formula_version, samples, dropout_count, micro_batch.active_count, micro_batch.bypass_count,
        )

    def normalize_with_batch_stats(
        self,
        readings: Iterable[SprayReading],
        eps_var: float = 1e-18,
    ) -> tuple[list[tuple[float, ...]], tuple[FeatureNormStats, ...]]:
        """Shift-invariant self-normalization helper for standalone scaling diagnostics."""
        reading_list = list(readings)
        stats = compute_shift_invariant_stats(reading_list, eps_var=eps_var)
        vectors: list[tuple[float, ...]] = []
        for item in reading_list:
            if item.is_bypass_slot or (not math.isfinite(item.stage_weight)) or item.stage_weight <= 0.0:
                vectors.append((0.0,) * len(FEATURE_ORDER))
                continue
            raw_vals = extract_raw_features(item)
            scaled = [
                0.0 if (is_analyzer_sentinel(st.feature_name, raw_vals[idx]) or st.zero_variance_guarded)
                else float(((Fraction(raw_vals[idx]) - Fraction(st.shift_anchor)) - (Fraction(st.mean) - Fraction(st.shift_anchor))) / Fraction(st.scale))
                for idx, st in enumerate(stats)
            ]
            vectors.append(tuple(scaled))
        return vectors, stats
