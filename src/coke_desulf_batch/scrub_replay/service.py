"""5-way parity fuzzer, rollback dirty-state replay, and O(N) memory benchmark."""

from __future__ import annotations

import random
import threading
import time
import tracemalloc

from ..alkali_norm.service import AlkaliNormService
from ..gas_audit.service import GasAuditService
from ..review_flow import ReviewFlowService
from ..scrub_sched.contracts import BatchExecutionRequest
from ..scrub_sched.service import ScrubSchedulerService
from ..spray_intake.contracts import MaskedMicroBatch, SprayReading
from ..sulfur_guard.service import SulfurGuardService
from ..tower_reduce.service import TowerReduceService, compare_reductions
from ..tower_state.contracts import (
    DECISION_APPROVE_PUBLISH,
    DECISION_REJECT_STALE,
    OptimisticLockError,
    REVIEW_VOIDED_ROLLBACK,
)
from ..tower_state.service import TowerStateStore
from .contracts import (
    FaultReplaySummary,
    FiveWayParityReport,
    MemoryScalingReport,
    ReviewLifecycleReport,
    RollbackIsolationReport,
)


def build_drift_scenario_readings(
    tower_id: str,
    tag: str,
    stage_means: tuple[tuple[int, float], ...] = ((1, 98.5), (2, 77.0), (3, 97.5), (4, 79.0)),
    per_level: int = 3,
    base_ts: int = 1700000000,
) -> tuple[SprayReading, ...]:
    """Build healthy-but-highly-dispersed stage readings that trip the drift gate.

    All outlets/features stay inside the guard compliance envelope; only the
    per-stage efficiency means diverge beyond the default 18 percentage points.
    """
    readings: list[SprayReading] = []
    idx = 0
    for level, mean_eff in stage_means:
        for k in range(per_level):
            eff = round(float(mean_eff) + (k - (per_level - 1) / 2.0) * 0.6, 4)
            readings.append(
                SprayReading(
                    f"{tower_id}-DRIFT-{tag}-L{level}-{k}", tower_id, level,
                    5200.0, 12.0, 8.7, 28.0, 75.0, 18.0 + float(level), 33.0,
                    eff, round(1.2 + 0.1 * level, 4), False, base_ts + idx * 10,
                )
            )
            idx += 1
    return tuple(readings)


def generate_tower_telemetry(
    tower_id: str = "T-01",
    count: int = 24,
    seed: int = 42,
    base_ts: int = 1700000000,
    spray_levels: int = 4,
    bypass_ratio: float = 0.15,
    future_count: int = 2,
    inlet_offset: float = 0.0,
    include_flooded: bool = False,
) -> tuple[list[SprayReading], int]:
    """Generate deterministic coke-oven gas wet desulfurization spray telemetry."""
    rng = random.Random(seed)
    readings: list[SprayReading] = []
    cutoff_ts = base_ts + count * 10

    for idx in range(count):
        level = (idx % spray_levels) + 1
        meter_ts = base_ts + idx * 10
        if (idx > 0) and (rng.random() < bypass_ratio):
            readings.append(
                SprayReading(
                    f"{tower_id}-R{seed:03d}-{idx:04d}", tower_id, level, 9.9e7, 8.8e6,
                    1.2, -999.0, 99999.0, 75.0, 140.0, 5.0, 0.0, True, meter_ts,
                )
            )
            continue

        inlet = round(4200.0 + rng.uniform(-700.0, 1800.0) + inlet_offset, 3)
        alkali_ph = round(8.55 + rng.uniform(-0.25, 0.35), 3)
        catalyst = round(26.0 + rng.uniform(-5.0, 8.0), 3)
        gas_flow = round(72.0 + rng.uniform(-12.0, 18.0), 3)
        lg_ratio = round(16.5 + level * 1.1 + rng.uniform(-2.0, 2.5), 3)
        temp_c = round(32.5 + rng.uniform(-3.0, 4.5), 3)
        eff = max(
            84.0,
            min(
                99.6,
                round(
                    96.0 + 0.9 * (alkali_ph - 8.6) + 0.08 * (catalyst - 26.0)
                    + 0.14 * (lg_ratio - 18.0) - 0.00025 * ((inlet - inlet_offset) - 5000.0)
                    - 0.03 * (gas_flow - 72.0) + rng.uniform(-0.35, 0.35),
                    4,
                ),
            ),
        )
        outlet = round(max(4.0, (inlet - inlet_offset) * (1.0 - eff / 100.0) * 0.18), 3)
        stage_weight = round(0.8 + 0.15 * level + rng.uniform(0.0, 0.3), 4)
        if include_flooded and idx == count - 1:
            lg_ratio, eff, outlet = 38.5, 58.0, 215.0

        readings.append(
            SprayReading(
                f"{tower_id}-R{seed:03d}-{idx:04d}", tower_id, level, inlet, outlet,
                alkali_ph, catalyst, gas_flow, lg_ratio, temp_c, eff, stage_weight, False, meter_ts,
            )
        )

    for f_idx in range(future_count):
        readings.append(
            SprayReading(
                f"{tower_id}-FUT{seed:03d}-{f_idx:03d}", tower_id, (f_idx % spray_levels) + 1,
                7800.0, 12.0, 8.9, 32.0, 65.0, 21.0, 31.0, 99.2, 1.5, False, cutoff_ts + 60 * (f_idx + 1),
            )
        )
    return readings, cutoff_ts


class ScrubReplayService:
    """Executes 5-way parity fuzzing, rollback isolation replay, and memory benchmarks."""

    def run_five_way_parity_fuzz(self, seeds: int = 8, samples_per_seed: int = 24, tol: float = 1e-13) -> FiveWayParityReport:
        """Verify exact parity across single, micro-batch, full, shuffled, and sharded runs."""
        modes = ("single_sample", "micro_batch", "full_tower", "shuffled_arrival", "spray_stage_sharded")
        max_abs_diff = weight_max_diff = 0.0
        digest_mismatches = 0
        all_passed = True

        for seed in range(1, seeds + 1):
            readings, cutoff_ts = generate_tower_telemetry(
                "T-PARITY", samples_per_seed, seed * 17, bypass_ratio=0.2, future_count=2, include_flooded=(seed % 2 == 0)
            )
            store = TowerStateStore(":memory:")
            try:
                store.ensure_tower_formula("T-PARITY", now_ts=1700000000)
                sched = ScrubSchedulerService(state_store=store)
                results = {}
                for mode in modes:
                    if mode == "shuffled_arrival":
                        shuffled = list(readings)
                        random.Random(seed * 991).shuffle(shuffled)
                        req = BatchExecutionRequest(f"P-{seed}-{mode}", "T-PARITY", tuple(shuffled), cutoff_ts, 5, 6, "micro_batch", None, False)
                    else:
                        req = BatchExecutionRequest(
                            f"P-{seed}-{mode}", "T-PARITY", tuple(readings), cutoff_ts, 7,
                            8 if mode == "micro_batch" else 0, mode, None, False,
                        )
                    results[mode] = sched.run_batch(req)

                baseline = results["full_tower"]
                for mode in modes:
                    if mode == "full_tower":
                        continue
                    cmp_res = compare_reductions("full_tower", baseline.reduction, mode, results[mode].reduction, tol)
                    max_abs_diff = max(max_abs_diff, cmp_res.max_abs_diff)
                    digest_mismatches += 0 if cmp_res.digest_match else 1
                    w_diff = max(abs(a - b) for a, b in zip(baseline.updated_formula.weights, results[mode].updated_formula.weights))
                    b_diff = abs(baseline.updated_formula.bias - results[mode].updated_formula.bias)
                    weight_max_diff = max(weight_max_diff, w_diff, b_diff)
                    if (not cmp_res.passed) or (max(w_diff, b_diff) > tol):
                        all_passed = False
            finally:
                store.close()

        return FiveWayParityReport(seeds, modes, all_passed, max_abs_diff, digest_mismatches, weight_max_diff)

    def run_rollback_isolation_replay(self) -> RollbackIsolationReport:
        """Replay concurrent version conflict, poisoned commit, rollback, and clean recovery."""
        store = TowerStateStore(":memory:")
        try:
            tower_id = "T-RB"
            store.ensure_tower_formula(tower_id, now_ts=1700000000)
            sched = ScrubSchedulerService(state_store=store)
            audit = GasAuditService(state_store=store)

            b1_rows, c1 = generate_tower_telemetry(tower_id, 16, 101, 1700000100)
            step1 = sched.run_batch(BatchExecutionRequest("RB-B1", tower_id, tuple(b1_rows), c1, 4, 0, "micro_batch", 1, True, 1700000500))
            v2 = store.get_active_formula(tower_id)

            replay1 = sched.run_batch(BatchExecutionRequest("RB-B1", tower_id, tuple(b1_rows), c1, 4, 0, "micro_batch", 1, True, 1700000510))
            idempotent_ok = replay1.idempotent_replay and store.get_active_formula(tower_id).formula_version == v2.formula_version

            stale_rejected = False
            try:
                sched.run_batch(BatchExecutionRequest("RB-STALE", tower_id, tuple(b1_rows), c1, 4, 0, "micro_batch", 1, True, 1700000520))
            except OptimisticLockError:
                stale_rejected = True

            b2_rows, c2 = generate_tower_telemetry(tower_id, 16, 202, 1700001000)
            step2 = sched.run_batch(BatchExecutionRequest("RB-B2-DRIFT", tower_id, tuple(b2_rows), c2, 4, 0, "micro_batch", step1.applied_formula_version, True, 1700001500))
            rb_res = store.rollback_formula(tower_id, v2.formula_version, "drift_isolation_replay")

            restored = store.get_active_formula(tower_id)
            audit_post = audit.build_tower_audit_digest(tower_id)
            b3_rows, c3 = generate_tower_telemetry(tower_id, 16, 303, 1700002000)
            step3 = sched.run_batch(BatchExecutionRequest("RB-B3-CLEAN", tower_id, tuple(b3_rows), c3, 4, 0, "micro_batch", restored.formula_version, True, 1700002500))

            dirty_isolated = (
                restored.formula_version == v2.formula_version
                and restored.weights == v2.weights
                and audit_post.rolled_back_commit_count == 1
                and audit_post.active_commit_count == 1
                and step3.applied_formula_version == step2.applied_formula_version + 1
            )
            return RollbackIsolationReport(
                stale_rejected, idempotent_ok, rb_res.restored_version, rb_res.rolled_back_versions,
                rb_res.rolled_back_batches, step3.applied_formula_version, dirty_isolated,
                stale_rejected and idempotent_ok and dirty_isolated,
            )
        finally:
            store.close()

    def run_memory_scaling_bench(self, items: int = 600, batches: int = 30, max_memory_kib: float = 16384.0) -> MemoryScalingReport:
        """Benchmark streaming micro-batch reduction throughput and bounded memory."""
        safe_batches = max(1, int(batches))
        items_per_batch = max(1, int(items) // safe_batches)
        total_items = items_per_batch * safe_batches

        store = TowerStateStore(":memory:")
        norm = AlkaliNormService(state_store=store)
        guard = SulfurGuardService(state_store=None)
        reducer = TowerReduceService()
        formula = store.ensure_tower_formula("T-BENCH", now_ts=1700000000)

        latencies_ms: list[float] = []
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()

        t_start = time.perf_counter()
        try:
            running = reducer.empty_shard("T-BENCH", formula.formula_version, len(formula.weights), "stream")
            for b_idx in range(safe_batches):
                bt0 = time.perf_counter()
                readings, _ = generate_tower_telemetry("T-BENCH", items_per_batch, 1000 + b_idx, 1700000000 + b_idx * 1000, future_count=0)
                active_flags = tuple((not r.is_bypass_slot) and r.stage_weight > 0.0 for r in readings)
                eff_weights = tuple(r.stage_weight if flag else 0.0 for r, flag in zip(readings, active_flags))
                mb = MaskedMicroBatch(b_idx, f"bench-{b_idx}", "T-BENCH", tuple(readings), active_flags, eff_weights)
                guard_rep = guard.evaluate_batches(f"BENCH-{b_idx}", "T-BENCH", (mb,), persist_quarantine=False)
                shard = reducer.reduce_micro_batch(norm.normalize_batch(mb, formula=formula), formula.weights, formula.bias, guard_rep)
                running = reducer.merge_shards((running, shard))
                latencies_ms.append((time.perf_counter() - bt0) * 1000.0)

            reducer.finalize_reduction(running)
            elapsed = max(1e-6, time.perf_counter() - t_start)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            if not was_tracing:
                tracemalloc.stop()
            store.close()

        sorted_lat = sorted(latencies_ms)
        peak_kib = peak_bytes / 1024.0
        return MemoryScalingReport(
            total_items, safe_batches, items_per_batch, round(elapsed, 6), round(total_items / elapsed, 2),
            round(sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))], 4),
            round(peak_kib, 2), peak_kib <= max_memory_kib,
        )

    def run_review_lifecycle_replay(self, concurrent_batches: int = 6) -> ReviewLifecycleReport:
        """Replay the full review incident: drift freeze, concurrency, rollback void,
        lab-skew adjudication, and same-lineage publication with evidence."""
        store = TowerStateStore(":memory:")
        checks: list[str] = []
        try:
            flow = ReviewFlowService(state_store=store)

            # ---- Tower A: dispersion hold freezes formula + advice -------------
            tower_a = "T-REV-LIFE"
            store.ensure_tower_formula(tower_a, now_ts=1700000000)
            disp_rows = build_drift_scenario_readings(tower_a, "A1", base_ts=1700000100)
            disp_req = BatchExecutionRequest(
                "REV-DISP-1", tower_a, disp_rows, None, 3, 0, "micro_batch", None, True, 1700000200
            )
            disp_out = flow.submit_batch(disp_req)
            disp_step = disp_out.step
            disp_report = disp_out.report
            disp_review = disp_out.review
            dispersion_pct = float(disp_report.stage_eff_dispersion_pct)
            dispersion_verdict = disp_report.verdict
            formula_frozen_version = store.get_active_formula(tower_a).formula_version
            advice = disp_step.dosage_advice
            advice_frozen = bool(advice.frozen and advice.action_label == "maintain_current_dosage")
            advice_recommended = float(advice.recommended_alkali_g_l)
            review_opened = disp_review is not None and disp_review.status == "pending_review"
            checks.append(
                f"dispersion_hold:verdict={dispersion_verdict},disp={dispersion_pct:.2f},"
                f"reasons={list(disp_report.hold_reasons)}"
            )
            checks.append(
                f"freeze:formula_v{formula_frozen_version},advice_frozen={advice_frozen},"
                f"recommended={advice_recommended}"
            )

            # ---- Concurrent qualified batches while the old review is pending ----
            n = max(2, int(concurrent_batches))
            barrier = threading.Barrier(n)
            outcomes: list[object] = []
            errors: list[BaseException] = []
            outcome_lock = threading.Lock()

            def _worker(idx: int) -> None:
                try:
                    rows, cutoff = generate_tower_telemetry(
                        tower_a, 12, seed=500 + idx, base_ts=1700001000 + idx * 1000
                    )
                    req = BatchExecutionRequest(
                        f"REV-Q-{idx:02d}", tower_a, tuple(rows), cutoff, 4, 0,
                        "micro_batch", None, True, 1700002000 + idx,
                    )
                    barrier.wait(timeout=10)
                    out = flow.submit_batch(req)
                    with outcome_lock:
                        outcomes.append(out.step)
                except BaseException as exc:  # captured for the replay verdict
                    with outcome_lock:
                        errors.append(exc)

            threads = [
                threading.Thread(target=_worker, args=(i,), name=f"rev-q-{i}")
                for i in range(n)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)

            committed_ids = {c.batch_id for c in store.list_commits(tower_a) if c.status == "committed"}
            applied_versions = sorted(int(s.applied_formula_version) for s in outcomes if hasattr(s, "applied_formula_version"))
            concurrent_all_effective = (
                not errors
                and len(outcomes) == n
                and all(f"REV-Q-{i:02d}" in committed_ids for i in range(n))
                and applied_versions == list(range(2, 2 + n))
            )
            concurrent_final_version = store.get_active_formula(tower_a).formula_version
            checks.append(
                f"concurrency:batches={n},effective={concurrent_all_effective},"
                f"applied={applied_versions},final_v{concurrent_final_version},errors={len(errors)}"
            )

            # ---- Lab supplement after version change -> system rejects stale publish
            lab_review, skew_ruling = flow.supplement_and_adjudicate(
                "REV-DISP-1",
                lab_payload={"lab_eff_pct": 91.2, "lab_outlet_h2s": 18.0, "analyst": "LAB-7", "confirmed": True},
                actor="lab_assay", now_ts=1700003000,
            )
            skew_evidence = store.list_review_evidence("REV-DISP-1")
            active_after_skew = store.get_active_formula(tower_a).formula_version
            skew_rejected_with_evidence = (
                skew_ruling.decision == DECISION_REJECT_STALE
                and skew_ruling.publishable is False
                and lab_review.status == "rejected"
                and active_after_skew == 1 + n
                and len(skew_evidence) >= 3
                and any(e.event_type == "lab_supplemented" for e in skew_evidence)
                and any(e.event_type == "review_adjudicated_reject" for e in skew_evidence)
                and bool(skew_ruling.evidence_digest)
            )
            checks.append(
                f"skew_adjudication:decision={skew_ruling.decision},"
                f"rule={skew_ruling.rule_code},review_status={lab_review.status},"
                f"active_v{active_after_skew},evidence_events={len(skew_evidence)}"
            )

            # ---- Tower B: review pinned to a version the rollback withdraws -------
            tower_b = "T-REV-RB"
            store.ensure_tower_formula(tower_b, now_ts=1700004000)
            qb_rows, qb_cutoff = generate_tower_telemetry(tower_b, 14, seed=701, base_ts=1700004100)
            flow.submit_batch(BatchExecutionRequest(
                "REV-RB-Q1", tower_b, tuple(qb_rows), qb_cutoff, 4, 0,
                "micro_batch", None, True, 1700004500,
            ))
            rb_v2 = store.get_active_formula(tower_b).formula_version
            drift_b = build_drift_scenario_readings(tower_b, "B1", base_ts=1700005000)
            flow.submit_batch(BatchExecutionRequest(
                "REV-RB-DISP-2", tower_b, drift_b, None, 3, 0,
                "micro_batch", None, True, 1700005100,
            ))
            rb_review_before = store.get_batch_review("REV-RB-DISP-2")
            rb_res = store.rollback_formula(tower_b, 1, "review_lifecycle_rollback", now_ts=1700006000)
            rb_review_after = store.get_batch_review("REV-RB-DISP-2")
            rb_evidence = store.list_review_evidence("REV-RB-DISP-2")
            rollback_auto_void_verified = (
                rb_v2 == 2
                and rb_review_before is not None and rb_review_before.status == "pending_review"
                and rb_review_before.base_formula_version == 2
                and rb_res.voided_review_batches == ("REV-RB-DISP-2",)
                and rb_review_after is not None
                and rb_review_after.status == REVIEW_VOIDED_ROLLBACK
                and any(e.event_type == "review_auto_voided_rollback" for e in rb_evidence)
            )
            # Lab arrives after the rollback: the system keeps the batch closed.
            _rb_lab_review, rb_ruling = flow.supplement_and_adjudicate(
                "REV-RB-DISP-2", {"lab_eff_pct": 88.0}, actor="lab_assay", now_ts=1700006100
            )
            rollback_auto_void_verified = rollback_auto_void_verified and (
                rb_ruling.decision == "auto_voided_formula_rollback" and rb_ruling.publishable is False
            )
            checks.append(
                f"rollback_void:target=v{rb_res.restored_version},"
                f"voided={list(rb_res.voided_review_batches)},"
                f"status={rb_review_after.status if rb_review_after else None},"
                f"post_lab_decision={rb_ruling.decision}"
            )

            # ---- Tower C: same lineage at lab time -> system publishes ------------
            tower_c = "T-REV-OK"
            store.ensure_tower_formula(tower_c, now_ts=1700007000)
            drift_c = build_drift_scenario_readings(
                tower_c, "C1", ((1, 99.0), (2, 76.5), (3, 98.0), (4, 78.5)), base_ts=1700007100
            )
            ok_out = flow.submit_batch(BatchExecutionRequest(
                "REV-OK-DISP", tower_c, drift_c, None, 3, 0,
                "micro_batch", None, True, 1700007200,
            ))
            ok_review_before = ok_out.review
            assert ok_review_before is not None
            candidate_weights = tuple(float(w) for w in ok_review_before.candidate.get("weights", ()))
            ok_review_after, ok_ruling = flow.supplement_and_adjudicate(
                "REV-OK-DISP",
                lab_payload={"lab_eff_pct": 90.6, "lab_outlet_h2s": 16.0, "analyst": "LAB-9"},
                actor="lab_assay", now_ts=1700008000,
            )
            active_c = store.get_active_formula(tower_c)
            ok_evidence = store.list_review_evidence("REV-OK-DISP")
            same_lineage_publish = (
                ok_ruling.decision == DECISION_APPROVE_PUBLISH
                and ok_ruling.publishable is True
                and ok_review_after.status == "approved_published"
                and ok_review_after.publish_version == 2
                and active_c.formula_version == 2
                and tuple(active_c.weights) == candidate_weights
                and float(active_c.base_alkali_g_l) == 18.5
                and any(e.event_type == "review_adjudicated_publish" for e in ok_evidence)
                and any(e.event_type == "batch_published" for e in ok_evidence)
            )
            checks.append(
                f"same_lineage_publish:decision={ok_ruling.decision},"
                f"publish_v{ok_review_after.publish_version},"
                f"weights_match={tuple(active_c.weights) == candidate_weights},"
                f"evidence_events={len(ok_evidence)}"
            )

            evidence_event_count = len(store.list_review_evidence("REV-DISP-1"))
            passed = (
                dispersion_verdict == "HOLD"
                and dispersion_pct > 18.0
                and formula_frozen_version == 1
                and advice_frozen
                and abs(advice_recommended - 18.5) < 1e-9
                and review_opened
                and concurrent_all_effective
                and concurrent_final_version == 1 + n
                and rollback_auto_void_verified
                and skew_rejected_with_evidence
                and same_lineage_publish
            )
            return ReviewLifecycleReport(
                dispersion_batch_id="REV-DISP-1",
                dispersion_verdict=dispersion_verdict,
                dispersion_pct=round(dispersion_pct, 6),
                formula_frozen_at_version=formula_frozen_version,
                advice_frozen=advice_frozen,
                advice_recommended_g_l=advice_recommended,
                review_opened_pending=review_opened,
                concurrent_batch_count=n,
                concurrent_all_effective=concurrent_all_effective,
                concurrent_final_version=concurrent_final_version,
                rollback_target_version=1,
                rollback_voided_batches=rb_res.voided_review_batches,
                rollback_auto_void_verified=rollback_auto_void_verified,
                skew_adjudication_decision=skew_ruling.decision,
                skew_rejected_with_evidence=skew_rejected_with_evidence,
                same_lineage_publish_decision=ok_ruling.decision,
                same_lineage_publish_version=ok_review_after.publish_version,
                publish_with_evidence=same_lineage_publish,
                evidence_event_count=evidence_event_count,
                passed=passed,
                checks=tuple(checks),
            )
        finally:
            store.close()

    def run_fault_replay(self, seeds: int = 6) -> FaultReplaySummary:
        """Run combined 5-way parity fuzzer, rollback isolation replay, and review lifecycle."""
        parity = self.run_five_way_parity_fuzz(seeds=seeds)
        rollback = self.run_rollback_isolation_replay()
        review = self.run_review_lifecycle_replay()
        return FaultReplaySummary(
            parity, rollback,
            parity.all_passed and rollback.passed and review.passed,
            review,
        )

    def run_review_replay(self, concurrent_batches: int = 6) -> ReviewLifecycleReport:
        """Short alias for :meth:`run_review_lifecycle_replay`."""
        return self.run_review_lifecycle_replay(concurrent_batches=concurrent_batches)
