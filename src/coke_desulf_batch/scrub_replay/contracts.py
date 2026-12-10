"""Contracts for parity fuzzing, rollback dirty-state replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class FiveWayParityReport:
    """Result of comparing single, micro-batch, full, shuffled, and sharded modes."""

    seeds_tested: int
    modes_checked: tuple[str, ...]
    all_passed: bool
    max_abs_diff: float
    digest_mismatches: int
    weight_max_diff: float

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["modes_checked"] = list(self.modes_checked)
        return data


@dataclass(frozen=True)
class RollbackIsolationReport:
    """Verification report for optimistic locking, idempotency, and rollback isolation."""

    stale_lock_rejected: bool
    idempotent_replay_verified: bool
    rollback_restored_version: int
    rolled_back_versions: tuple[int, ...]
    rolled_back_batches: tuple[str, ...]
    post_rollback_version: int
    dirty_state_isolated: bool
    passed: bool

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["rolled_back_versions"] = list(self.rolled_back_versions)
        data["rolled_back_batches"] = list(self.rolled_back_batches)
        return data


@dataclass(frozen=True)
class MemoryScalingReport:
    """Throughput, tail latency, and tracemalloc peak memory report."""

    total_items: int
    total_batches: int
    items_per_batch: int
    elapsed_sec: float
    items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    memory_bounded: bool

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class FaultReplaySummary:
    """Combined output of parity fuzzing and rollback dirty-state replay."""

    parity: FiveWayParityReport
    rollback: RollbackIsolationReport
    all_passed: bool

    def as_dict(self) -> dict[str, object]:
        return {"parity": self.parity.as_dict(), "rollback": self.rollback.as_dict(), "all_passed": self.all_passed}
