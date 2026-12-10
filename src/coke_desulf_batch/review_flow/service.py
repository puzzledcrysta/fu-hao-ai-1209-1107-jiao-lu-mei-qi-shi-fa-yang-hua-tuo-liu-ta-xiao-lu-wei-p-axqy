"""Review queue workflow: suspended-batch registration, lab supplement, and
system adjudication with an append-only evidence basis.

The adjudication policy is the deterministic version-lineage gate required by
the incident scenario:

* A review pinned to a formula lineage that rollback withdrew is closed as
  ``voided_rollback`` and can never be published.
* When the lab supplement arrives and the tower has since moved to another
  formula version (``active != pinned``), the stale old batch is rejected as a
  publish candidate; the concurrent qualified batches that advanced the
  lineage remain in effect.
* When the pinned version is still the active lineage, the system publishes
  the batch's captured candidate update atomically and records every step as
  evidence.
"""

from __future__ import annotations

import time
from typing import Any, Iterable, Mapping

from ..gas_audit.service import GasAuditService
from ..scrub_sched.contracts import (
    BatchExecutionRequest,
    BatchStepResult,
    ScrubScheduleConfig,
)
from ..scrub_sched.service import ScrubSchedulerService
from ..spray_intake.service import coerce_spray_reading
from ..tower_state.contracts import (
    DECISION_APPROVE_PUBLISH,
    DECISION_AUTO_VOID_ROLLBACK,
    DECISION_REJECT_STALE,
    REVIEW_APPROVED_PUBLISHED,
    REVIEW_PENDING,
    REVIEW_REJECTED,
    REVIEW_VOIDED_ROLLBACK,
    AlkaliFormula,
    BatchReviewRecord,
    OptimisticLockError,
    ReviewEvidenceEvent,
    ReviewStateError,
)
from ..tower_state.service import TowerStateStore, stable_json_digest
from .contracts import (
    BatchSubmissionOutcome,
    ReviewAdjudication,
    ReviewNotPublishableError,
    ReviewNotFoundError,
)

# Canonical manual decision vocabulary accepted by the decide endpoint.
MANUAL_APPROVE = {"approve_publish", "approve", "approved", "publish"}
MANUAL_REJECT = {"reject", "rejected", "review_rejected"}


def build_adjudication(
    review: BatchReviewRecord,
    current_formula: AlkaliFormula | None,
    pinned_formula: AlkaliFormula | None,
    now_ts: int | None = None,
) -> ReviewAdjudication:
    """Pure deterministic ruling for a pending review against current lineage."""
    ts = int(time.time()) if now_ts is None else int(now_ts)
    base_ver = review.base_formula_version
    active_ver = current_formula.formula_version if current_formula is not None else None
    pinned_status = pinned_formula.status if pinned_formula is not None else None
    active_status = current_formula.status if current_formula is not None else None
    basis: dict[str, object] = {
        "policy": "version_lineage_gate_v1",
        "base_formula_version": int(base_ver),
        "active_formula_version": active_ver,
        "pinned_formula_status": pinned_status,
        "active_formula_status": active_status,
        "hold_reasons": list(review.hold_reasons),
        "stage_dispersion_pct": float(review.drift_pct),
        "lab_payload_digest": stable_json_digest(review.lab_payload),
    }

    if review.status == REVIEW_VOIDED_ROLLBACK or pinned_status == REVIEW_VOIDED_ROLLBACK or pinned_status == "rolled_back":
        return ReviewAdjudication(
            review.batch_id, DECISION_AUTO_VOID_ROLLBACK, False,
            "review_dependency_formula_rollback", base_ver, active_ver, pinned_status,
            ("pinned formula lineage was withdrawn by rollback; batch cannot be published",),
            basis, "", ts,
        )

    if active_ver != base_ver or (active_status is not None and active_status != "active"):
        return ReviewAdjudication(
            review.batch_id, DECISION_REJECT_STALE, False,
            "version_changed_stale_batch", base_ver, active_ver, pinned_status,
            (f"formula_version_changed:base=v{base_ver},active=v{active_ver}; "
             "old batch must be re-based as a new submission",),
            basis, "", ts,
        )

    return ReviewAdjudication(
        review.batch_id, DECISION_APPROVE_PUBLISH, True,
        "lineage_current_publish", base_ver, active_ver, pinned_status,
        (), basis, "", ts,
    )


def ruling_from_record(review: BatchReviewRecord) -> ReviewAdjudication:
    """Reconstruct the API ruling from a persisted review row."""
    adj = dict(review.adjudication or {})
    basis = dict(adj.get("basis") or {})
    base_ver = adj.get("base_formula_version", basis.get("base_formula_version", review.base_formula_version))
    active_ver = adj.get("active_formula_version", basis.get("active_formula_version"))
    pinned_status = adj.get("pinned_formula_status", basis.get("pinned_formula_status"))
    reasons = adj.get("reasons") or tuple(review.hold_reasons)
    decision = str(adj.get("decision") or review.decision or review.status)
    return ReviewAdjudication(
        review.batch_id, decision, bool(adj.get("publishable", review.status == REVIEW_APPROVED_PUBLISHED)),
        str(adj.get("rule_code", "")), int(base_ver) if base_ver is not None else None,
        int(active_ver) if active_ver is not None else None,
        str(pinned_status) if pinned_status is not None else None,
        tuple(str(r) for r in reasons), basis, review.evidence_digest,
        int(review.resolved_ts or review.updated_ts),
    )


class ReviewFlowService:
    """Orchestrates batch submission, review registration, lab adjudication, and publish."""

    def __init__(
        self,
        state_store: TowerStateStore,
        scheduler: ScrubSchedulerService | None = None,
        audit: GasAuditService | None = None,
        max_stage_dispersion_pct: float | None = None,
    ) -> None:
        self._store = state_store
        if audit is None:
            audit_kwargs: dict[str, float] = {}
            if max_stage_dispersion_pct is not None:
                audit_kwargs["max_stage_dispersion_pct"] = float(max_stage_dispersion_pct)
            self._audit = GasAuditService(state_store=state_store, **audit_kwargs)
        else:
            self._audit = audit
        if scheduler is None:
            # Keep the pre-commit scheduler gate and the post-run audit verdict on
            # exactly the same dispersion threshold.
            drift_limit = (
                float(max_stage_dispersion_pct)
                if max_stage_dispersion_pct is not None
                else self._audit.max_stage_dispersion_pct
            )
            self._scheduler = ScrubSchedulerService(
                state_store=state_store,
                config=ScrubScheduleConfig(max_stage_dispersion_pct=drift_limit),
            )
        else:
            self._scheduler = scheduler

    @property
    def store(self) -> TowerStateStore:
        return self._store

    @property
    def scheduler(self) -> ScrubSchedulerService:
        return self._scheduler

    @property
    def audit(self) -> GasAuditService:
        return self._audit

    # ------------------------------------------------------------------
    # Submission path (report -> align/reduce/commit -> reconcile -> review)
    # ------------------------------------------------------------------

    def submit_batch(
        self,
        request: BatchExecutionRequest,
        raw_readings: Iterable[Any] | None = None,
    ) -> BatchSubmissionOutcome:
        """Run the full submission chain and open a review when reconciliation holds."""
        pre_formula = self._store.ensure_tower_formula(request.tower_id, now_ts=request.now_ts)
        step = self._scheduler.run_batch(request, raw_readings)

        # The retry path may have re-based the attempt onto a newer lineage; use
        # the exact pinned snapshot the successful execution actually used.
        if pre_formula.formula_version == step.base_formula_version:
            report_base = pre_formula
        else:
            report_base = self._store.get_formula_by_version(request.tower_id, step.base_formula_version)

        source_items = request.readings if raw_readings is None else raw_readings
        audit_readings = tuple(coerce_spray_reading(item) for item in source_items)
        report = self._audit.reconcile_batch(report_base, step, audit_readings, request.cutoff_ts)
        # Dry-run probes never touch the persisted review queue.
        review = self.register_outcome(step, report, now_ts=request.now_ts) if request.commit else None
        return BatchSubmissionOutcome(step=step, report=report, review=review)

    def register_outcome(
        self,
        step: BatchStepResult,
        report: Any,
        now_ts: int | None = None,
    ) -> BatchReviewRecord | None:
        """Open (or return the existing) review row for a HOLD verdict."""
        existing = self._store.get_batch_review(step.batch_id)
        is_hold = getattr(report, "verdict", None) == "HOLD" or step.commit_status == "held"
        if not is_hold:
            return existing
        candidate: dict[str, object] = {}
        if step.planned_update is not None:
            candidate.update(step.planned_update.as_dict())
        candidate.update({
            "batch_id": step.batch_id,
            "reduction_digest": step.reduction.reduction_digest,
            "active_samples": step.reduction.active_samples,
            "bypass_samples": step.reduction.bypass_samples,
            "weighted_loss": step.reduction.weighted_loss,
        })
        reasons = tuple(getattr(report, "hold_reasons", ()) or ())
        drift = float(getattr(report, "stage_eff_dispersion_pct", 0.0) or 0.0)
        return self._store.open_batch_review(
            batch_id=step.batch_id,
            tower_id=step.tower_id,
            base_formula_version=step.base_formula_version,
            hold_reasons=reasons or (f"scheduler_commit_{step.commit_status}",),
            drift_pct=drift,
            commit_status=step.commit_status,
            candidate=candidate,
            now_ts=now_ts,
        )

    # ------------------------------------------------------------------
    # Query / evidence
    # ------------------------------------------------------------------

    def get_review(self, batch_id: str) -> BatchReviewRecord:
        review = self._store.get_batch_review(batch_id)
        if review is None:
            raise ReviewNotFoundError(f"No batch review for batch_id={batch_id}")
        return review

    def get_review_detail(self, batch_id: str) -> tuple[BatchReviewRecord, tuple[ReviewEvidenceEvent, ...]]:
        review = self.get_review(batch_id)
        return review, self._store.list_review_evidence(batch_id)

    def list_reviews(
        self, tower_id: str | None = None, status: str | None = None,
    ) -> tuple[BatchReviewRecord, ...]:
        return self._store.list_batch_reviews(tower_id=tower_id, status=status)

    def list_pending(self, tower_id: str) -> tuple[BatchReviewRecord, ...]:
        return self._store.list_batch_reviews(tower_id=tower_id, status=REVIEW_PENDING)

    # Descriptive aliases for callers using the operational vocabulary.
    def submit_review_batch(
        self,
        request: BatchExecutionRequest,
        raw_readings: Iterable[Any] | None = None,
    ) -> BatchSubmissionOutcome:
        return self.submit_batch(request, raw_readings)

    def submit_lab_result(
        self,
        batch_id: str,
        lab_payload: Mapping[str, object] | dict[str, object] | None = None,
        actor: str = "lab_assay",
        now_ts: int | None = None,
    ) -> tuple[BatchReviewRecord, ReviewAdjudication]:
        return self.supplement_and_adjudicate(batch_id, lab_payload, actor=actor, now_ts=now_ts)

    def complete_review(
        self,
        batch_id: str,
        lab_payload: Mapping[str, object] | dict[str, object] | None = None,
        actor: str = "reviewer",
        now_ts: int | None = None,
    ) -> tuple[BatchReviewRecord, ReviewAdjudication]:
        return self.supplement_and_adjudicate(batch_id, lab_payload, actor=actor, now_ts=now_ts)

    def resolve_review(
        self,
        batch_id: str,
        decision: str,
        *,
        actor: str = "operator",
        reason: str = "",
        now_ts: int | None = None,
    ) -> tuple[BatchReviewRecord, ReviewAdjudication]:
        return self.decide(batch_id, decision, actor=actor, reason=reason, now_ts=now_ts)

    def adjudicate(
        self,
        batch_id: str,
        *,
        actor: str = "system_adjudicator",
        now_ts: int | None = None,
    ) -> ReviewAdjudication:
        return self.adjudicate_review(batch_id, actor=actor, now_ts=now_ts)

    def approve_review(
        self, batch_id: str, *, actor: str = "operator", reason: str = "", now_ts: int | None = None
    ) -> tuple[BatchReviewRecord, ReviewAdjudication]:
        return self.decide(batch_id, "approve_publish", actor=actor, reason=reason, now_ts=now_ts)

    def reject_review(
        self, batch_id: str, *, actor: str = "operator", reason: str = "", now_ts: int | None = None
    ) -> tuple[BatchReviewRecord, ReviewAdjudication]:
        return self.decide(batch_id, "reject", actor=actor, reason=reason, now_ts=now_ts)

    def list_pending_reviews(self, tower_id: str) -> tuple[BatchReviewRecord, ...]:
        return self.list_pending(tower_id)

    # ------------------------------------------------------------------
    # Lab supplement -> system adjudication -> publish/reject
    # ------------------------------------------------------------------

    def supplement_and_adjudicate(
        self,
        batch_id: str,
        lab_payload: Mapping[str, object] | dict[str, object] | None = None,
        actor: str = "lab_assay",
        now_ts: int | None = None,
    ) -> tuple[BatchReviewRecord, ReviewAdjudication]:
        """Record the lab assay completion and let the system rule on publication."""
        review = self.get_review(batch_id)
        if lab_payload is not None:
            review = self._store.save_lab_supplement(
                batch_id, dict(lab_payload), actor=actor, now_ts=now_ts
            )
        ruling = self.adjudicate_review(batch_id, actor="system_adjudicator", now_ts=now_ts)
        updated = self.get_review(batch_id)
        return updated, ruling

    def adjudicate_review(
        self,
        batch_id: str,
        *,
        actor: str = "system_adjudicator",
        now_ts: int | None = None,
    ) -> ReviewAdjudication:
        """Run the deterministic lineage gate and persist its consequence."""
        review = self.get_review(batch_id)
        ts = int(time.time()) if now_ts is None else int(now_ts)

        if review.status != REVIEW_PENDING:
            return ruling_from_record(review)

        current = self._store.get_active_formula(review.tower_id)
        pinned = self._store.get_formula_by_version(review.tower_id, review.base_formula_version)
        ruling = build_adjudication(review, current, pinned, ts)

        if ruling.decision == DECISION_APPROVE_PUBLISH:
            _formula, updated, _already = self._store.publish_reviewed_batch(
                batch_id, actor=actor, now_ts=ts
            )
        elif ruling.rule_code == "review_dependency_formula_rollback":
            updated = self._store.resolve_review_decision(
                batch_id, REVIEW_VOIDED_ROLLBACK, DECISION_AUTO_VOID_ROLLBACK,
                ruling.as_dict(), commit_log_status="rolled_back", actor=actor,
                event_type="review_adjudicated_void", now_ts=ts,
            )
        else:
            updated = self._store.resolve_review_decision(
                batch_id, REVIEW_REJECTED, DECISION_REJECT_STALE,
                ruling.as_dict(), commit_log_status="review_rejected", actor=actor,
                event_type="review_adjudicated_reject", now_ts=ts,
            )
        return ruling_from_record(updated)

    def decide(
        self,
        batch_id: str,
        decision: str,
        *,
        actor: str = "operator",
        reason: str = "",
        now_ts: int | None = None,
    ) -> tuple[BatchReviewRecord, ReviewAdjudication]:
        """Explicit review decision hook (operator or downstream workflow)."""
        review = self.get_review(batch_id)
        ts = int(time.time()) if now_ts is None else int(now_ts)
        normalized = str(decision).strip().lower()

        if normalized in MANUAL_APPROVE:
            try:
                _formula, updated, _already = self._store.publish_reviewed_batch(
                    batch_id, actor=actor, now_ts=ts
                )
            except OptimisticLockError as exc:
                raise ReviewNotPublishableError(str(exc)) from exc
            except ReviewStateError as exc:
                raise ReviewNotPublishableError(str(exc)) from exc
            return updated, ruling_from_record(updated)

        if normalized in MANUAL_REJECT:
            adjudication = ReviewAdjudication(
                batch_id=batch_id,
                decision="manual_reject",
                publishable=False,
                rule_code="manual_review_decision",
                base_formula_version=review.base_formula_version,
                active_formula_version=self._safe_active_version(review.tower_id),
                pinned_formula_status=None,
                reasons=(reason or "manual review rejected the batch",),
                basis={"actor": actor, "reason": reason, "policy": "manual_decision"},
                evidence_digest="",
                decided_ts=ts,
            )
            updated = self._store.resolve_review_decision(
                batch_id, REVIEW_REJECTED, "manual_reject", adjudication.as_dict(),
                commit_log_status="review_rejected", actor=actor,
                event_type="review_manual_decision", now_ts=ts,
            )
            return updated, ruling_from_record(updated)

        raise ValueError(f"Unsupported review decision: {decision!r}")

    def _safe_active_version(self, tower_id: str) -> int | None:
        try:
            return self._store.get_active_formula(tower_id).formula_version
        except KeyError:
            return None


# Descriptive aliases for callers that prefer the "batch review" domain name.
BatchReviewService = ReviewFlowService
ReviewWorkflowService = ReviewFlowService
ReviewService = ReviewFlowService
BatchReviewWorkflow = ReviewFlowService
