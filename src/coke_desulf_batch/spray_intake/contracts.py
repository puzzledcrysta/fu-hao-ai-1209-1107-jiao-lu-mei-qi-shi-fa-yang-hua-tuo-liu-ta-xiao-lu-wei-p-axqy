"""Data contracts for coke-oven gas spray-stage telemetry intake."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class SprayReading:
    """Single meter telemetry reading from a desulfurization tower spray stage."""

    reading_id: str
    tower_id: str
    spray_level: int
    inlet_h2s_mg_nm3: float
    outlet_h2s_mg_nm3: float
    alkali_ph: float
    catalyst_conc_ppm: float
    gas_flow_k_nm3h: float
    liquid_gas_ratio: float
    tower_temp_c: float
    desulf_eff_pct: float
    stage_weight: float
    is_bypass_slot: bool
    meter_ts: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class IntakeWindowPolicy:
    """Meter timestamp cutoff, micro-batch sizing, and slot padding rules."""

    tower_id: str
    cutoff_ts: int | None = None
    min_ts: int | None = None
    micro_batch_size: int = 8
    pad_to_width: int = 0
    sort_canonical: bool = True


@dataclass(frozen=True)
class MaskedMicroBatch:
    """A sliced telemetry micro-batch with explicit active/bypass masks."""

    batch_index: int
    shard_key: str
    tower_id: str
    readings: tuple[SprayReading, ...]
    active_mask: tuple[bool, ...]
    effective_weights: tuple[float, ...]

    @property
    def active_count(self) -> int:
        return sum(1 for flag in self.active_mask if flag)

    @property
    def bypass_count(self) -> int:
        return len(self.active_mask) - self.active_count


@dataclass(frozen=True)
class IntakeSummary:
    """Summary emitted after intake window filtering and micro-batch slicing."""

    tower_id: str
    total_received: int
    accepted_count: int
    active_count: int
    bypass_count: int
    future_excluded_count: int
    stale_excluded_count: int
    other_tower_excluded_count: int
    excluded_future_ids: tuple[str, ...] = field(default_factory=tuple)
    micro_batch_count: int = 0

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["excluded_future_ids"] = list(self.excluded_future_ids)
        return data
