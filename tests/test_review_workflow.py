"""Tests for the batch review lifecycle: drift freeze, concurrent effectivity,
rollback-driven voiding, lab-supplement system adjudication, and evidence."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout

from coke_desulf_batch.cli import main as cli_main
from coke_desulf_batch.http_api import DesulfApiRouter
from coke_desulf_batch.review_flow import ReviewFlowService
from coke_desulf_batch.scrub_replay import (
    ScrubReplayService,
    build_drift_scenario_readings,
    generate_tower_telemetry,
)
from coke_desulf_batch.scrub_sched import BatchExecutionRequest
from coke_desulf_batch.tower_state import (
    REVIEW_PENDING,
    REVIEW_REJECTED,
    REVIEW_VOIDED_ROLLBACK,
    TowerStateStore,
)


def _drift_payload(tower_id: str, tag: str, batch_id: str) -> list[dict]:
    readings = build_drift_scenario_readings(tower_id, tag)
    return [r.as_dict() for r in readings]


class TestReviewWorkflowService(unittest.TestCase):
    def setUp(self) -> None:
        self.store = TowerStateStore(":memory:")
        self.flow = ReviewFlowService(state_store=self.store)
        self.tower = "T-REVIEW"
        self.store.ensure_tower_formula(self.tower, now_ts=1700000000)

    def tearDown(self) -> None:
        self.store.close()

    def _submit_dispersion(self, batch_id: str = "REV-DISP-1", now_ts: int = 1700000200):
        readings = build_drift_scenario_readings(self.tower, batch_id)
        req = BatchExecutionRequest(
            batch_id, self.tower, readings, None, 3, 0,
            "micro_batch", None, True, now_ts,
        )
        return self.flow.submit_batch(req)

    def test_dispersion_hold_freezes_formula_advice_and_opens_review(self) -> None:
        outcome = self._submit_dispersion()
        step, report, review = outcome.step, outcome.report, outcome.review

        self.assertEqual(report.verdict, "HOLD")
        self.assertGreater(report.stage_eff_dispersion_pct, 18.0)
        self.assertTrue(any("stage_dispersion_excessive" in r for r in report.hold_reasons))

        # The effective formula must not move.
        self.assertEqual(step.commit_status, "held")
        self.assertEqual(step.applied_formula_version, 1)
        self.assertEqual(self.store.get_active_formula(self.tower).formula_version, 1)

        # The alkali recommendation is frozen at the bound formula's base value.
        advice = step.dosage_advice
        self.assertTrue(advice.frozen)
        self.assertEqual(advice.action_label, "maintain_current_dosage")
        self.assertEqual(advice.previous_alkali_g_l, 18.5)
        self.assertEqual(advice.recommended_alkali_g_l, 18.5)
        self.assertEqual(advice.delta_alkali_g_l, 0.0)

        # A pending review with an opening evidence record exists.
        self.assertIsNotNone(review)
        assert review is not None
        self.assertEqual(review.status, REVIEW_PENDING)
        self.assertEqual(review.base_formula_version, 1)
        evidence = self.store.list_review_evidence(batch_id=review.batch_id)
        self.assertTrue(any(e.event_type == "review_opened" for e in evidence))
        self.assertIn("weights", review.candidate)

        audit = self.flow.audit.build_tower_audit_digest(self.tower)
        self.assertEqual(audit.pending_review_count, 1)

    def test_held_batch_resubmission_is_idempotent_review(self) -> None:
        outcome = self._submit_dispersion("REV-IDEM")
        self.assertEqual(outcome.review.status, REVIEW_PENDING)
        second = self._submit_dispersion("REV-IDEM", now_ts=1700000210)
        self.assertTrue(second.step.idempotent_replay)
        reviews = self.store.list_batch_reviews(tower_id=self.tower)
        self.assertEqual([r.batch_id for r in reviews], ["REV-IDEM"])
        opened = [e for e in self.store.list_review_evidence("REV-IDEM") if e.event_type == "review_opened"]
        self.assertEqual(len(opened), 1)

    def test_concurrent_qualified_batches_all_take_effect(self) -> None:
        self._submit_dispersion("REV-OLD-PENDING")
        n = 6
        barrier = threading.Barrier(n)
        results: list[str] = []
        errors: list[BaseException] = []
        lock = threading.Lock()

        def worker(idx: int) -> None:
            try:
                rows, cutoff = generate_tower_telemetry(
                    self.tower, 12, seed=900 + idx, base_ts=1700001000 + idx * 1000
                )
                req = BatchExecutionRequest(
                    f"REV-Q-{idx:02d}", self.tower, tuple(rows), cutoff, 4, 0,
                    "micro_batch", None, True, 1700002000 + idx,
                )
                barrier.wait(timeout=10)
                outcome = self.flow.submit_batch(req)
                with lock:
                    results.append(outcome.step.commit_status)
            except BaseException as exc:  # pragma: no cover - reported below
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        self.assertEqual(errors, [])
        self.assertEqual(results, ["committed"] * n)
        committed = {c.batch_id for c in self.store.list_commits(self.tower) if c.status == "committed"}
        for i in range(n):
            self.assertIn(f"REV-Q-{i:02d}", committed)
        # Old held batch stayed at v1; every qualified batch advanced the lineage once.
        self.assertEqual(self.store.get_active_formula(self.tower).formula_version, 1 + n)
        pending = self.flow.list_pending(self.tower)
        self.assertEqual([r.batch_id for r in pending], ["REV-OLD-PENDING"])

    def test_lab_after_version_change_system_rejects_with_evidence(self) -> None:
        self._submit_dispersion("REV-SKEW")
        # Concurrent-style sequential qualified advances move the lineage to v3.
        for i, seed in enumerate((911, 912)):
            rows, cutoff = generate_tower_telemetry(self.tower, 12, seed=seed, base_ts=1700001000 + i * 1000)
            out = self.flow.submit_batch(BatchExecutionRequest(
                f"REV-SKEW-Q{i}", self.tower, tuple(rows), cutoff, 4, 0,
                "micro_batch", None, True, 1700002000 + i,
            ))
            self.assertEqual(out.step.commit_status, "committed")
        self.assertEqual(self.store.get_active_formula(self.tower).formula_version, 3)

        review, ruling = self.flow.supplement_and_adjudicate(
            "REV-SKEW",
            lab_payload={"lab_eff_pct": 90.4, "lab_outlet_h2s": 17.5, "analyst": "LAB-3"},
            now_ts=1700003000,
        )
        self.assertEqual(ruling.decision, "reject_version_skew")
        self.assertFalse(ruling.publishable)
        self.assertEqual(ruling.rule_code, "version_changed_stale_batch")
        self.assertEqual(ruling.base_formula_version, 1)
        self.assertEqual(ruling.active_formula_version, 3)
        self.assertTrue(ruling.evidence_digest)
        self.assertEqual(review.status, REVIEW_REJECTED)
        # The stale old batch must not have moved the active formula.
        self.assertEqual(self.store.get_active_formula(self.tower).formula_version, 3)
        commit = self.store.get_commit("REV-SKEW")
        self.assertEqual(commit.status, "review_rejected")
        events = self.store.list_review_evidence("REV-SKEW")
        event_types = [e.event_type for e in events]
        self.assertIn("lab_supplemented", event_types)
        self.assertIn("review_adjudicated_reject", event_types)
        lab_event = next(e for e in events if e.event_type == "lab_supplemented")
        self.assertEqual(lab_event.detail["lab_payload"]["analyst"], "LAB-3")

        # A second lab supplement is idempotent with respect to the terminal ruling.
        review2, ruling2 = self.flow.supplement_and_adjudicate(
            "REV-SKEW", {"lab_eff_pct": 91.0}, now_ts=1700003100
        )
        self.assertEqual(review2.status, REVIEW_REJECTED)
        self.assertEqual(ruling2.decision, "reject_version_skew")

    def test_rollback_auto_voids_review_depending_on_withdrawn_formula(self) -> None:
        # A qualified batch advances the tower from v1 to v2.
        rows, cutoff = generate_tower_telemetry(self.tower, 14, seed=701, base_ts=1700004100)
        q = self.flow.submit_batch(BatchExecutionRequest(
            "REV-RB-Q1", self.tower, tuple(rows), cutoff, 4, 0,
            "micro_batch", None, True, 1700004500,
        ))
        self.assertEqual(q.step.applied_formula_version, 2)

        # The dispersed batch is evaluated against active v2 and suspended there.
        drift = build_drift_scenario_readings(self.tower, "RBDEP", base_ts=1700005000)
        disp = self.flow.submit_batch(BatchExecutionRequest(
            "REV-RB-DEP", self.tower, drift, None, 3, 0,
            "micro_batch", None, True, 1700005100,
        ))
        self.assertEqual(disp.step.commit_status, "held")
        self.assertEqual(self.store.get_active_formula(self.tower).formula_version, 2)
        review_before = disp.review
        self.assertEqual(review_before.status, REVIEW_PENDING)
        self.assertEqual(review_before.base_formula_version, 2)

        rb = self.store.rollback_formula(self.tower, 1, "test_rollback_void", now_ts=1700006000)
        self.assertEqual(rb.restored_version, 1)
        self.assertIn("REV-RB-Q1", rb.rolled_back_batches)
        self.assertEqual(rb.voided_review_batches, ("REV-RB-DEP",))

        record = self.store.get_batch_review("REV-RB-DEP")
        self.assertEqual(record.status, REVIEW_VOIDED_ROLLBACK)
        self.assertTrue(any(
            e.event_type == "review_auto_voided_rollback"
            for e in self.store.list_review_evidence("REV-RB-DEP")
        ))

        # Lab arrival after the rollback cannot resurrect the batch.
        review, ruling = self.flow.supplement_and_adjudicate(
            "REV-RB-DEP", {"lab_eff_pct": 88.0}, now_ts=1700006100
        )
        self.assertEqual(review.status, REVIEW_VOIDED_ROLLBACK)
        self.assertEqual(ruling.decision, "auto_voided_formula_rollback")
        self.assertFalse(ruling.publishable)
        self.assertEqual(self.store.get_active_formula(self.tower).formula_version, 1)

    def test_lab_on_current_lineage_publishes_captured_candidate(self) -> None:
        outcome = self._submit_dispersion("REV-OK-PUB", now_ts=1700007200)
        review_before = outcome.review
        candidate_weights = tuple(float(w) for w in review_before.candidate["weights"])

        review, ruling = self.flow.supplement_and_adjudicate(
            "REV-OK-PUB",
            lab_payload={"lab_eff_pct": 90.6, "analyst": "LAB-9"},
            now_ts=1700008000,
        )
        self.assertEqual(ruling.decision, "approve_publish")
        self.assertTrue(ruling.publishable)
        self.assertEqual(review.status, "approved_published")
        self.assertEqual(review.publish_version, 2)

        active = self.store.get_active_formula(self.tower)
        self.assertEqual(active.formula_version, 2)
        self.assertEqual(tuple(active.weights), candidate_weights)
        # Dispersion freeze keeps the alkali recommendation at the previous value.
        self.assertEqual(float(active.base_alkali_g_l), 18.5)
        commit = self.store.get_commit("REV-OK-PUB")
        self.assertEqual(commit.status, "committed")
        self.assertEqual(commit.target_version, 2)
        event_types = [e.event_type for e in self.store.list_review_evidence("REV-OK-PUB")]
        self.assertIn("review_adjudicated_publish", event_types)
        self.assertIn("batch_published", event_types)

        # Publishing again is idempotent.
        _f, review_again, already = self.store.publish_reviewed_batch("REV-OK-PUB")
        self.assertTrue(already)
        self.assertEqual(review_again.status, "approved_published")

    def test_explicit_reject_decision_closes_review(self) -> None:
        self._submit_dispersion("REV-MANUAL")
        review, ruling = self.flow.decide(
            "REV-MANUAL", "reject", actor="reviewer-1", reason="lab confirms collapse", now_ts=1700009000
        )
        self.assertEqual(review.status, REVIEW_REJECTED)
        self.assertEqual(ruling.rule_code, "manual_review_decision")
        self.assertEqual(self.store.get_commit("REV-MANUAL").status, "review_rejected")


class TestReviewHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.store = TowerStateStore(":memory:")
        self.router = DesulfApiRouter(state_store=self.store)
        self.tower = "T-HTTP-REV"

    def tearDown(self) -> None:
        self.store.close()

    def _post(self, path: str, body: dict) -> tuple[int, dict]:
        return self.router.dispatch("POST", path, json.dumps(body).encode("utf-8"))

    def _get(self, path: str) -> tuple[int, dict]:
        return self.router.dispatch("GET", path)

    def test_dispersion_batch_http_review_and_endpoints(self) -> None:
        body = {
            "tower_id": self.tower,
            "batch_id": "HTTP-DISP-1",
            "micro_batch_size": 3,
            "readings": _drift_payload(self.tower, "H1", "HTTP-DISP-1"),
        }
        status, payload = self._post("/api/desulf/batches", body)
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["commit_status"], "held")
        self.assertEqual(payload["applied_version"], 1)
        self.assertTrue(payload["dosage_advice"]["frozen"])
        self.assertEqual(payload["dosage_advice"]["recommended_alkali_g_l"], 18.5)
        self.assertEqual(payload["audit_report"]["verdict"], "HOLD")
        self.assertIsNotNone(payload["review"])
        self.assertEqual(payload["review"]["status"], REVIEW_PENDING)
        self.assertTrue(payload["requires_review"])

        f_status, f_body = self._get(f"/api/desulf/formulas?tower_id={self.tower}")
        self.assertEqual(f_status, 200)
        self.assertEqual(f_body["active_formula"]["formula_version"], 1)

        l_status, l_body = self._get(f"/api/desulf/reviews?tower_id={self.tower}&status=pending")
        self.assertEqual(l_status, 200)
        self.assertEqual(l_body["count"], 1)
        self.assertEqual(l_body["reviews"][0]["batch_id"], "HTTP-DISP-1")

        d_status, d_body = self._get("/api/desulf/reviews/HTTP-DISP-1")
        self.assertEqual(d_status, 200)
        self.assertTrue(any(e["event_type"] == "review_opened" for e in d_body["evidence"]))

        a_status, a_body = self._get(f"/api/desulf/audit?tower_id={self.tower}")
        self.assertEqual(a_status, 200)
        self.assertEqual(a_body["audit"]["pending_review_count"], 1)
        self.assertEqual(len(a_body["pending_reviews"]), 1)

    def test_http_lab_skew_reject_and_conflict_mapping(self) -> None:
        disp = {
            "tower_id": self.tower, "batch_id": "HTTP-SKEW", "micro_batch_size": 3,
            "readings": _drift_payload(self.tower, "HS", "HTTP-SKEW"),
        }
        self.assertEqual(self._post("/api/desulf/batches", disp)[0], 200)

        for i, seed in enumerate((931, 932)):
            rows, cutoff = generate_tower_telemetry(self.tower, 12, seed=seed, base_ts=1700001000 + i * 1000)
            q_body = {
                "tower_id": self.tower, "batch_id": f"HTTP-Q-{i}", "cutoff_ts": cutoff,
                "micro_batch_size": 4, "readings": [r.as_dict() for r in rows],
            }
            status, q_payload = self._post("/api/desulf/batches", q_body)
            self.assertEqual(status, 200, q_payload)
            self.assertEqual(q_payload["commit_status"], "committed")

        status, lab = self._post("/api/desulf/reviews/HTTP-SKEW/lab", {
            "lab": {"lab_eff_pct": 90.1, "analyst": "LAB-H"}, "actor": "lab_assay",
        })
        self.assertEqual(status, 200, lab)
        self.assertEqual(lab["adjudication"]["decision"], "reject_version_skew")
        self.assertFalse(lab["adjudication"]["publishable"])
        self.assertEqual(lab["review"]["status"], REVIEW_REJECTED)

        f_status, f_body = self._get(f"/api/desulf/formulas?tower_id={self.tower}")
        self.assertEqual(f_body["active_formula"]["formula_version"], 3)

        # Approving an already-skew-rejected review maps to 409.
        c_status, c_body = self._post("/api/desulf/reviews/HTTP-SKEW/decide", {"decision": "approve_publish"})
        self.assertEqual(c_status, 409)
        self.assertIn("rejected", c_body["error"])

        missing_status, _ = self._get("/api/desulf/reviews/DOES-NOT-EXIST")
        self.assertEqual(missing_status, 404)
        lab_missing, _ = self._post("/api/desulf/reviews/DOES-NOT-EXIST/lab", {"lab": {}})
        self.assertEqual(lab_missing, 404)

    def test_http_rollback_voids_dependent_review(self) -> None:
        rows, cutoff = generate_tower_telemetry(self.tower, 14, seed=801, base_ts=1700004100)
        q = self._post("/api/desulf/batches", {
            "tower_id": self.tower, "batch_id": "HTTP-RB-Q", "cutoff_ts": cutoff,
            "micro_batch_size": 4, "readings": [r.as_dict() for r in rows],
        })
        self.assertEqual(q[0], 200, q[1])
        self.assertEqual(q[1]["applied_version"], 2)

        disp = {
            "tower_id": self.tower, "batch_id": "HTTP-RB-DEP", "micro_batch_size": 3,
            "readings": _drift_payload(self.tower, "HRB", "HTTP-RB-DEP"),
        }
        self.assertEqual(self._post("/api/desulf/batches", disp)[0], 200)
        review = self.store.get_batch_review("HTTP-RB-DEP")
        self.assertEqual(review.base_formula_version, 2)

        rb_status, rb_body = self._post("/api/desulf/rollback", {
            "tower_id": self.tower, "target_version": 1, "reason": "http_review_rollback",
        })
        self.assertEqual(rb_status, 200, rb_body)
        self.assertEqual(rb_body["rollback"]["voided_review_batches"], ["HTTP-RB-DEP"])
        self.assertEqual(rb_body["active_formula"]["formula_version"], 1)

        detail_status, detail = self._get("/api/desulf/reviews/HTTP-RB-DEP")
        self.assertEqual(detail_status, 200)
        self.assertEqual(detail["review"]["status"], REVIEW_VOIDED_ROLLBACK)
        self.assertIn("review_auto_voided_rollback", [e["event_type"] for e in detail["evidence"]])

        lab_status, lab = self._post("/api/desulf/reviews/HTTP-RB-DEP/lab", {"lab": {"eff": 87.0}})
        self.assertEqual(lab_status, 200, lab)
        self.assertEqual(lab["adjudication"]["decision"], "auto_voided_formula_rollback")
        self.assertFalse(lab["adjudication"]["publishable"])

    def test_http_same_lineage_lab_publishes(self) -> None:
        disp = {
            "tower_id": self.tower, "batch_id": "HTTP-OK-PUB", "micro_batch_size": 3,
            "readings": _drift_payload(self.tower, "HOK", "HTTP-OK-PUB"),
        }
        self.assertEqual(self._post("/api/desulf/batches", disp)[0], 200)
        status, body = self._post("/api/desulf/reviews/HTTP-OK-PUB/lab", {
            "lab": {"lab_eff_pct": 91.5},
        })
        self.assertEqual(status, 200, body)
        self.assertEqual(body["adjudication"]["decision"], "approve_publish")
        self.assertEqual(body["review"]["status"], "approved_published")
        self.assertEqual(body["review"]["publish_version"], 2)

        f_status, f_body = self._get(f"/api/desulf/formulas?tower_id={self.tower}")
        self.assertEqual(f_status, 200)
        active = f_body["active_formula"]
        self.assertEqual(active["formula_version"], 2)
        self.assertEqual(active["base_alkali_g_l"], 18.5)
        self.assertEqual(active["weights"], body["review"]["candidate"]["weights"])

        # Collection-style lab action is also routed.
        disp2 = {
            "tower_id": self.tower, "batch_id": "HTTP-OK-PUB2", "micro_batch_size": 3,
            "readings": _drift_payload(self.tower, "HOK2", "HTTP-OK-PUB2"),
        }
        self.assertEqual(self._post("/api/desulf/batches", disp2)[0], 200)
        status, body2 = self._post("/api/desulf/reviews/lab", {
            "batch_id": "HTTP-OK-PUB2", "action": "lab", "lab": {"lab_eff_pct": 90.0},
        })
        self.assertEqual(status, 200, body2)
        self.assertEqual(body2["adjudication"]["decision"], "approve_publish")


class TestReviewReplayAndCli(unittest.TestCase):
    def test_lifecycle_replay_report_passes(self) -> None:
        report = ScrubReplayService().run_review_lifecycle_replay(concurrent_batches=4)
        self.assertTrue(report.passed, msg="\n".join(report.checks))
        self.assertTrue(report.dispersion_verdict == "HOLD")
        self.assertTrue(report.advice_frozen)
        self.assertTrue(report.concurrent_all_effective)
        self.assertEqual(report.concurrent_final_version, 5)
        self.assertTrue(report.rollback_auto_void_verified)
        self.assertTrue(report.skew_rejected_with_evidence)
        self.assertEqual(report.skew_adjudication_decision, "reject_version_skew")
        self.assertEqual(report.same_lineage_publish_decision, "approve_publish")
        self.assertTrue(report.publish_with_evidence)

    def test_fault_replay_bundle_includes_review(self) -> None:
        summary = ScrubReplayService().run_fault_replay(seeds=1)
        self.assertTrue(summary.all_passed)
        self.assertIsNotNone(summary.review)
        self.assertTrue(summary.review.passed)
        self.assertTrue(summary.parity.all_passed)
        self.assertEqual(summary.parity.max_abs_diff, 0.0)

    def test_review_replay_cli_exit_zero(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["review-replay", "--concurrency", "3"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "review-replay")
        self.assertTrue(payload["report"]["passed"])


if __name__ == "__main__":
    unittest.main()
