"""Shared exact-weighted cross-spray-stage efficiency drift kernel.

The drift metric is owned semantically by ``gas_audit``, but the scheduling
layer must apply the same dispersion gate *before* a batch advances a formula
version.  Keeping the pure calculation in this leaf module lets both layers
share one exact rational implementation without introducing a dependency
cycle in the package DAG.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable

from .gas_audit.contracts import CrossStageDriftMetric
from .spray_intake.contracts import SprayReading


def compute_stage_drift_metrics(
    readings: Iterable[SprayReading],
    cutoff_ts: int | None = None,
) -> tuple[tuple[CrossStageDriftMetric, ...], float]:
    """Compute weighted per-spray-level efficiency metrics and inter-stage dispersion.

    Weights use exact ``Fraction`` accumulation so the dispersion verdict is
    independent of micro-batch slicing and floating-point summation order.
    Bypass / non-positive-weight slots are counted but contribute nothing.
    """
    grouped: dict[int, list[SprayReading]] = {}
    for item in readings:
        if cutoff_ts is not None and item.meter_ts > cutoff_ts:
            continue
        grouped.setdefault(item.spray_level, []).append(item)

    metrics: list[CrossStageDriftMetric] = []
    active_stage_means: list[float] = []
    for level in sorted(grouped):
        w_sum = eff_num = out_num = Fraction(0)
        active_cnt = bypass_cnt = 0
        eff_vals: list[float] = []

        for r in grouped[level]:
            if r.is_bypass_slot or (not math.isfinite(r.stage_weight)) or r.stage_weight <= 0.0:
                bypass_cnt += 1
                continue
            if not (math.isfinite(r.desulf_eff_pct) and math.isfinite(r.outlet_h2s_mg_nm3)):
                continue
            wf = Fraction(float(r.stage_weight))
            w_sum += wf
            eff_num += wf * Fraction(float(r.desulf_eff_pct))
            out_num += wf * Fraction(float(r.outlet_h2s_mg_nm3))
            eff_vals.append(float(r.desulf_eff_pct))
            active_cnt += 1

        if active_cnt > 0 and w_sum > 0:
            mean_eff, mean_out = float(eff_num / w_sum), float(out_num / w_sum)
            min_eff, max_eff = min(eff_vals), max(eff_vals)
            active_stage_means.append(mean_eff)
        else:
            mean_eff = mean_out = min_eff = max_eff = 0.0

        metrics.append(
            CrossStageDriftMetric(level, active_cnt, bypass_cnt, mean_eff, mean_out, min_eff, max_eff)
        )

    dispersion = (max(active_stage_means) - min(active_stage_means)) if len(active_stage_means) >= 2 else 0.0
    return tuple(metrics), dispersion
