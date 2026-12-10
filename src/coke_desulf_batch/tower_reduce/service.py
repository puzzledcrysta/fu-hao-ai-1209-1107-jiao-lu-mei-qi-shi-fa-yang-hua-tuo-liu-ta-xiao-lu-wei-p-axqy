"""Exact rational canonical reducer ensuring bit-stable 5-way execution parity."""

from __future__ import annotations

import hashlib
import math
from fractions import Fraction
from typing import Iterable, Mapping

from ..alkali_norm.contracts import NormalizedMicroBatch, NormalizedSpraySample
from ..sulfur_guard.contracts import BatchGuardReport
from .contracts import ParityComparison, ShardReduction, TowerReductionResult


def canonical_sample_key(sample: NormalizedSpraySample) -> tuple[int, str, int, str]:
    """Canonical ordering key guaranteeing order-invariant shard accumulation."""
    return (int(sample.meter_ts), str(sample.tower_id), int(sample.spray_level), str(sample.reading_id))


def _format_fraction(val: Fraction) -> str:
    return f"{val.numerator}/{val.denominator}"


def compare_reductions(
    left_mode: str,
    left: TowerReductionResult,
    right_mode: str,
    right: TowerReductionResult,
    tol: float = 1e-13,
) -> ParityComparison:
    """Compare two TowerReductionResult instances for strict numerical parity."""
    loss_diff = abs(left.weighted_loss - right.weighted_loss)
    bias_diff = abs(left.bias_gradient - right.bias_gradient)
    weight_sum_diff = abs(left.effective_weight_sum - right.effective_weight_sum)
    if len(left.weight_gradients) != len(right.weight_gradients):
        max_grad_diff = float("inf")
    else:
        max_grad_diff = max((abs(a - b) for a, b in zip(left.weight_gradients, right.weight_gradients)), default=0.0)
    max_abs = max(loss_diff, bias_diff, weight_sum_diff, max_grad_diff)
    digest_match = left.reduction_digest == right.reduction_digest
    return ParityComparison(
        left_mode, right_mode, digest_match, loss_diff, bias_diff,
        max_grad_diff, weight_sum_diff, max_abs, digest_match and (max_abs <= tol),
    )


class TowerReduceService:
    """Accumulates normalized spray samples with exact rational arithmetic."""

    def empty_shard(self, tower_id: str, formula_version: int, feature_dim: int, shard_key: str = "empty") -> ShardReduction:
        zero = Fraction(0)
        return ShardReduction(
            tower_id, formula_version, (shard_key,), feature_dim, 0, 0, 0,
            zero, zero, zero, tuple(zero for _ in range(feature_dim)), zero, zero,
        )

    def reduce_samples(
        self,
        samples: Iterable[NormalizedSpraySample],
        tower_id: str,
        formula_version: int,
        weights: tuple[float, ...],
        bias: float,
        shard_key: str = "shard",
        guard_factors: Mapping[str, float] | None = None,
        guard_report: BatchGuardReport | None = None,
    ) -> ShardReduction:
        """Reduce a sequence of normalized samples into an associative ShardReduction."""
        dim = len(weights)
        w_exact = [Fraction(float(w)) for w in weights]
        b_exact = Fraction(float(bias))
        two = Fraction(2)

        weight_sum = loss_num = bias_grad_num = pred_sum = target_sum = Fraction(0)
        grad_nums = [Fraction(0) for _ in range(dim)]
        active_samples = bypass_samples = quarantined_samples = 0

        for sample in sorted(samples, key=canonical_sample_key):
            if sample.tower_id != tower_id:
                raise ValueError(f"Sample {sample.reading_id} tower {sample.tower_id} != {tower_id}")
            if sample.formula_version != formula_version:
                raise ValueError(f"Sample {sample.reading_id} pinned to v{sample.formula_version}, expected v{formula_version}")
            if (not sample.is_active) or sample.effective_weight <= 0.0:
                bypass_samples += 1
                continue

            factor = (
                guard_report.factor_for(sample.reading_id)
                if guard_report is not None
                else float(guard_factors.get(sample.reading_id, 1.0)) if guard_factors is not None else 1.0
            )
            if (not math.isfinite(factor)) or factor <= 0.0:
                quarantined_samples += 1
                continue
            if len(sample.features) != dim:
                raise ValueError(f"Feature dimension mismatch for {sample.reading_id}: got {len(sample.features)}, expected {dim}")

            eff_w = Fraction(float(sample.effective_weight)) * Fraction(float(factor))
            x_exact = [Fraction(float(v)) for v in sample.features]
            target_exact = Fraction(float(sample.target_eff_pct))
            pred = b_exact + sum((w_exact[j] * x_exact[j] for j in range(dim)), Fraction(0))
            residual = pred - target_exact

            weight_sum += eff_w
            loss_num += eff_w * residual * residual
            grad_scale = two * eff_w * residual
            bias_grad_num += grad_scale
            for j in range(dim):
                grad_nums[j] += grad_scale * x_exact[j]
            pred_sum += eff_w * pred
            target_sum += eff_w * target_exact
            active_samples += 1

        return ShardReduction(
            tower_id, formula_version, (shard_key,), dim, active_samples, bypass_samples,
            quarantined_samples, weight_sum, loss_num, bias_grad_num, tuple(grad_nums), pred_sum, target_sum,
        )

    def reduce_micro_batch(
        self,
        batch: NormalizedMicroBatch,
        weights: tuple[float, ...],
        bias: float,
        guard_report: BatchGuardReport | None = None,
        guard_factors: Mapping[str, float] | None = None,
    ) -> ShardReduction:
        """Reduce a single NormalizedMicroBatch into a ShardReduction."""
        return self.reduce_samples(
            batch.samples, batch.tower_id, batch.formula_version, weights, bias,
            batch.shard_key, guard_factors, guard_report,
        )

    def merge_shards(self, shards: Iterable[ShardReduction]) -> ShardReduction:
        """Associatively merge any number of ShardReductions in arbitrary order."""
        shard_list = list(shards)
        if not shard_list:
            raise ValueError("Cannot merge empty shard sequence")
        first = shard_list[0]
        tower_id, version, dim = first.tower_id, first.formula_version, first.feature_dim

        weight_sum = loss_num = bias_grad_num = pred_sum = target_sum = Fraction(0)
        grad_nums = [Fraction(0) for _ in range(dim)]
        active = bypass = quarantined = 0
        keys: list[str] = []

        for shard in shard_list:
            if shard.tower_id != tower_id:
                raise ValueError(f"Cannot merge shards from different towers: {shard.tower_id} vs {tower_id}")
            if shard.formula_version != version:
                raise ValueError(f"Cannot merge shards from different formula versions: v{shard.formula_version} vs v{version}")
            if shard.feature_dim != dim:
                raise ValueError("Cannot merge shards with different feature dimensions")
            weight_sum += shard.weight_sum
            loss_num += shard.loss_num
            bias_grad_num += shard.bias_grad_num
            for j in range(dim):
                grad_nums[j] += shard.grad_nums[j]
            pred_sum += shard.pred_weighted_sum
            target_sum += shard.target_weighted_sum
            active += shard.active_samples
            bypass += shard.bypass_samples
            quarantined += shard.quarantined_samples
            keys.extend(shard.shard_keys)

        return ShardReduction(
            tower_id, version, tuple(sorted(keys)), dim, active, bypass, quarantined,
            weight_sum, loss_num, bias_grad_num, tuple(grad_nums), pred_sum, target_sum,
        )

    def finalize_reduction(self, merged: ShardReduction) -> TowerReductionResult:
        """Finalize exact rational accumulators to float once and compute SHA-256 digest."""
        if merged.weight_sum == 0:
            digest = hashlib.sha256(f"{merged.tower_id}|v{merged.formula_version}|empty".encode("utf-8")).hexdigest()[:24]
            return TowerReductionResult(
                merged.tower_id, merged.formula_version, len(merged.shard_keys),
                merged.active_samples, merged.bypass_samples, merged.quarantined_samples,
                0.0, 0.0, 0.0, tuple(0.0 for _ in range(merged.feature_dim)), 0.0, 0.0, digest,
            )

        loss_ex = merged.loss_num / merged.weight_sum
        bias_ex = merged.bias_grad_num / merged.weight_sum
        grads_ex = tuple(g / merged.weight_sum for g in merged.grad_nums)
        pred_ex = merged.pred_weighted_sum / merged.weight_sum
        target_ex = merged.target_weighted_sum / merged.weight_sum
        digest_parts = [
            merged.tower_id, f"v{merged.formula_version}", _format_fraction(merged.weight_sum),
            _format_fraction(loss_ex), _format_fraction(bias_ex), *(_format_fraction(g) for g in grads_ex),
        ]
        digest = hashlib.sha256("|".join(digest_parts).encode("utf-8")).hexdigest()[:24]
        return TowerReductionResult(
            merged.tower_id, merged.formula_version, len(merged.shard_keys),
            merged.active_samples, merged.bypass_samples, merged.quarantined_samples,
            float(merged.weight_sum), float(loss_ex), float(bias_ex),
            tuple(float(g) for g in grads_ex), float(pred_ex), float(target_ex), digest,
        )
