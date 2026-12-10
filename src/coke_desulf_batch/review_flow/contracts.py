"""Contracts for the batch review queue, lab-supplement adjudication, and evidence."""

from __future__ import annotations

from dataclasses import dataclass

from ..gas_audit.contracts import ParityAuditReport
from ..scrub_sched.contracts import BatchStepResult
from ..tower_state.contracts import BatchReviewRecord


class ReviewFlowError(RuntimeError):
    """Base class for review workflow failures."""


class ReviewNotFoundError(ReviewFlowError, KeyError):
    """Raised when a review is requested for an unknown batch."""


class ReviewNotPublishableError(ReviewFlowError):
    """Raised when an explicit publish decision cannot satisfy the lineage gate."""


@dataclass(frozen=True)
class ReviewAdjudication:
    """System ruling on whether a suspended old batch may still be published."""

    batch_id: str
    decision: str
    publishable: bool
    rule_code: str
    base_formula_version: int | None
    active_formula_version: int | None
    pinned_formula_status: str | None
    reasons: tuple[str, ...]
    basis: dict[str, object]
    evidence_digest: str
    decided_ts: int

    def as_dict(self) -> dict[str, object]:
        return {
            "batch_id": self.batch_id,
            "decision": self.decision,
            "publishable": self.publishable,
            "rule_code": self.rule_code,
            "base_formula_version": self.base_formula_version,
            "active_formula_version": self.active_formula_version,
            "pinned_formula_status": self.pinned_formula_status,
            "reasons": list(self.reasons),
            "basis": self.basis,
            "evidence_digest": self.evidence_digest,
            "decided_ts": self.decided_ts,
        }


@dataclass(frozen=True)
class BatchSubmissionOutcome:
    """Everything the review-aware submission path produces for one batch report."""

    step: BatchStepResult
    report: ParityAuditReport
    review: BatchReviewRecord | None
    adjudication: ReviewAdjudication | None = None

    @property
    def requires_review(self) -> bool:
        return self.review is not None and self.review.status == "pending_review"

    def as_dict(self) -> dict[str, object]:
        return {
            "batch_id": self.step.batch_id,
            "tower_id": self.step.tower_id,
            "step": self.step.as_dict(),
            "audit_report": self.report.as_dict(),
            "review": self.review.as_dict() if self.review is not None else None,
            "adjudication": self.adjudication.as_dict() if self.adjudication is not None else None,
            "requires_review": self.requires_review,
        }
