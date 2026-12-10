"""Contracts for exact-precision spray-stage shard reduction and parity checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction


@dataclass(frozen=True)
class ShardReduction:
    """Associative, commutative exact rational accumulator for one shard or micro-batch."""

    tower_id: str
    formula_version: int
    shard_keys: tuple[str, ...]
    feature_dim: int
    active_samples: int
    bypass_samples: int
    quarantined_samples: int
    weight_sum: Fraction
    loss_num: Fraction
    bias_grad_num: Fraction
    grad_nums: tuple[Fraction, ...]
    pred_weighted_sum: Fraction
    target_weighted_sum: Fraction


@dataclass(frozen=True)
class TowerReductionResult:
    """Finalized floating-point reduction output with exact rational digest."""

    tower_id: str
    formula_version: int
    shard_count: int
    active_samples: int
    bypass_samples: int
    quarantined_samples: int
    effective_weight_sum: float
    weighted_loss: float
    bias_gradient: float
    weight_gradients: tuple[float, ...]
    predicted_mean_eff_pct: float
    observed_mean_eff_pct: float
    reduction_digest: str

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["weight_gradients"] = list(self.weight_gradients)
        return data


@dataclass(frozen=True)
class ParityComparison:
    """Numerical parity comparison between two reduction execution paths."""

    left_mode: str
    right_mode: str
    digest_match: bool
    loss_diff: float
    bias_grad_diff: float
    max_weight_grad_diff: float
    weight_sum_diff: float
    max_abs_diff: float
    passed: bool

    def as_dict(self) -> dict[str, object]:
        return asdict(self)
