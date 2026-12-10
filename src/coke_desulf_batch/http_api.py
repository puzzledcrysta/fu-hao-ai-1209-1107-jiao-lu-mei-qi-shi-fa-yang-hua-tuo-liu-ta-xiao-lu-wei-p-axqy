"""Standard-library ThreadingHTTPServer API for coke-oven gas desulfurization batches."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .alkali_norm.contracts import FormulaPinMismatchError
from .gas_audit.service import GasAuditService
from .review_flow import ReviewFlowService
from .review_flow.contracts import ReviewNotPublishableError, ReviewNotFoundError
from .scrub_sched.contracts import BatchExecutionRequest
from .scrub_sched.service import ScrubSchedulerService
from .spray_intake.service import coerce_spray_reading
from .tower_state.contracts import BatchConflictError, OptimisticLockError, ReviewStateError
from .tower_state.service import TowerStateStore

ROUTES_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service health and SQLite WAL status"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/desulf/batches", "summary": "Submit spray-stage telemetry micro-batch"},
    {"method": "GET", "path": "/api/desulf/formulas", "summary": "Inspect active alkali formula and version history"},
    {"method": "POST", "path": "/api/desulf/rollback", "summary": "Roll back a tower alkali formula version"},
    {"method": "GET", "path": "/api/desulf/audit", "summary": "Retrieve tower audit digest and quarantine metrics"},
    {"method": "GET", "path": "/api/desulf/reviews", "summary": "List batch review queue (pending/closed/voided)"},
    {"method": "GET", "path": "/api/desulf/reviews/{batch_id}", "summary": "Get one review record and its evidence chain"},
    {"method": "POST", "path": "/api/desulf/reviews/{batch_id}/lab", "summary": "Supplement lab assay and trigger system adjudication"},
    {"method": "POST", "path": "/api/desulf/reviews/{batch_id}/adjudicate", "summary": "Re-run deterministic system adjudication"},
    {"method": "POST", "path": "/api/desulf/reviews/{batch_id}/decide", "summary": "Apply an explicit approve/reject review decision"},
    {"method": "POST", "path": "/api/desulf/reviews/lab", "summary": "Collection-style lab supplement with batch_id in body"},
)


class DesulfApiRouter:
    """Framework-free HTTP router supporting direct in-process dispatch and server serving."""

    def __init__(self, state_store: TowerStateStore) -> None:
        self._store = state_store
        self._scheduler = ScrubSchedulerService(state_store=state_store)
        self._audit = GasAuditService(state_store=state_store)
        self._reviews = ReviewFlowService(
            state_store=state_store, scheduler=self._scheduler, audit=self._audit
        )

    @property
    def state_store(self) -> TowerStateStore:
        return self._store

    @property
    def review_flow(self) -> ReviewFlowService:
        return self._reviews

    def _parse_json_body(self, raw_body: bytes) -> dict[str, Any]:
        if not raw_body:
            return {}
        decoded = json.loads(raw_body.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("Request JSON body must be an object")
        return decoded

    def handle_healthz(self) -> tuple[int, dict[str, Any]]:
        return int(HTTPStatus.OK), {
            "status": "ok",
            "service": "coke_desulf_batch",
            "db_mode": self._store.journal_mode,
            "towers": self._store.list_towers(),
        }

    def handle_routes(self) -> tuple[int, dict[str, Any]]:
        return int(HTTPStatus.OK), {"routes": list(ROUTES_MANIFEST)}

    def handle_post_batch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        tower_id = str(body.get("tower_id", "")).strip()
        batch_id = str(body.get("batch_id", "")).strip()
        raw_readings = body.get("readings")
        if not tower_id or not batch_id:
            raise ValueError("tower_id and batch_id are required")
        if not isinstance(raw_readings, list):
            raise ValueError("readings must be a list of telemetry objects")

        readings = tuple(coerce_spray_reading(item) for item in raw_readings)
        cutoff_ts = body.get("cutoff_ts")
        expected_version = body.get("expected_version")
        req = BatchExecutionRequest(
            batch_id=batch_id,
            tower_id=tower_id,
            readings=readings,
            cutoff_ts=int(cutoff_ts) if cutoff_ts is not None else None,
            micro_batch_size=int(body.get("micro_batch_size", 8)),
            pad_to_width=int(body.get("pad_to_width", 0)),
            execution_mode=str(body.get("execution_mode", "micro_batch")),
            expected_version=int(expected_version) if expected_version is not None else None,
            commit=bool(body.get("commit", True)),
        )
        outcome = self._reviews.submit_batch(req)
        step = outcome.step
        reconcile = outcome.report
        return int(HTTPStatus.OK), {
            "batch_id": step.batch_id,
            "tower_id": step.tower_id,
            "base_version": step.base_formula_version,
            "applied_version": step.applied_formula_version,
            "idempotent_replay": step.idempotent_replay,
            "commit_status": step.commit_status,
            "reduction_digest": step.reduction.reduction_digest,
            "weighted_loss": step.reduction.weighted_loss,
            "dosage_advice": step.dosage_advice.as_dict(),
            "guard_summary": step.guard_report.as_dict(),
            "audit_report": reconcile.as_dict(),
            "review": outcome.review.as_dict() if outcome.review is not None else None,
            "requires_review": outcome.requires_review,
        }

    def handle_get_formulas(self, query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        tower_id = (query.get("tower_id") or ["T-01"])[0].strip()
        if not tower_id:
            raise ValueError("tower_id query parameter must be non-empty")
        active = self._store.ensure_tower_formula(tower_id)
        return int(HTTPStatus.OK), {
            "tower_id": tower_id,
            "active_formula": active.as_dict(),
            "history": [item.as_dict() for item in self._store.list_formulas(tower_id)],
        }

    def handle_post_rollback(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        tower_id = str(body.get("tower_id", "")).strip()
        if not tower_id or "target_version" not in body:
            raise ValueError("tower_id and target_version are required")
        reason = str(body.get("reason", "api_rollback")).strip() or "api_rollback"
        res = self._store.rollback_formula(tower_id, int(body["target_version"]), reason)
        return int(HTTPStatus.OK), {
            "rollback": res.as_dict(),
            "active_formula": self._store.get_active_formula(tower_id).as_dict(),
        }

    def handle_get_audit(self, query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        tower_id = (query.get("tower_id") or ["T-01"])[0].strip()
        if not tower_id:
            raise ValueError("tower_id query parameter must be non-empty")
        pending_reviews = self._reviews.list_pending(tower_id)
        return int(HTTPStatus.OK), {
            "audit": self._audit.build_tower_audit_digest(tower_id).as_dict(),
            "quarantined_stages": [q.as_dict() for q in self._store.list_quarantined_stages(tower_id)],
            "pending_reviews": [r.as_dict() for r in pending_reviews],
        }

    def handle_get_reviews(self, query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        tower_id = (query.get("tower_id") or ["T-01"])[0].strip()
        raw_status = (query.get("status") or [None])[0]
        if not tower_id:
            raise ValueError("tower_id query parameter must be non-empty")
        status_aliases = {
            "pending": "pending_review",
            "pending_review": "pending_review",
            "reviewing": "pending_review",
            "approved": "approved_published",
            "approved_published": "approved_published",
            "published": "approved_published",
            "rejected": "rejected",
            "voided": "voided_rollback",
            "voided_rollback": "voided_rollback",
            "cancelled": "voided_rollback",
            "canceled": "voided_rollback",
        }
        status = status_aliases.get(str(raw_status).strip().lower()) if raw_status is not None else None
        reviews = self._reviews.list_reviews(tower_id=tower_id, status=status)
        return int(HTTPStatus.OK), {
            "tower_id": tower_id,
            "status_filter": status,
            "count": len(reviews),
            "reviews": [r.as_dict() for r in reviews],
        }

    def handle_get_review_detail(self, batch_id: str) -> tuple[int, dict[str, Any]]:
        review, evidence = self._reviews.get_review_detail(batch_id)
        return int(HTTPStatus.OK), {
            "review": review.as_dict(),
            "evidence": [e.as_dict() for e in evidence],
        }

    def handle_post_review_lab(self, batch_id: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        lab_payload = body.get("lab")
        if lab_payload is None:
            lab_payload = body.get("lab_payload") or body.get("lab_result")
        if lab_payload is None:
            lab_payload = {k: v for k, v in body.items() if k not in ("actor", "now_ts")}
        if not isinstance(lab_payload, dict):
            raise ValueError("lab supplement must be a JSON object")
        actor = str(body.get("actor", "lab_assay")).strip() or "lab_assay"
        now_ts = body.get("now_ts")
        review, ruling = self._reviews.supplement_and_adjudicate(
            batch_id, lab_payload=lab_payload, actor=actor,
            now_ts=int(now_ts) if now_ts is not None else None,
        )
        return int(HTTPStatus.OK), {
            "review": review.as_dict(),
            "adjudication": ruling.as_dict(),
            "evidence": [e.as_dict() for e in self._store.list_review_evidence(batch_id)],
        }

    def handle_post_review_adjudicate(self, batch_id: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        now_ts = body.get("now_ts")
        review, ruling = self._reviews.supplement_and_adjudicate(
            batch_id,
            lab_payload=body.get("lab") if isinstance(body.get("lab"), dict) else None,
            actor=str(body.get("actor", "system_adjudicator")).strip() or "system_adjudicator",
            now_ts=int(now_ts) if now_ts is not None else None,
        )
        return int(HTTPStatus.OK), {"review": review.as_dict(), "adjudication": ruling.as_dict()}

    def handle_post_review_decision(self, batch_id: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        decision = body.get("decision")
        if not decision:
            raise ValueError("decision is required (approve_publish or reject)")
        now_ts = body.get("now_ts")
        review, ruling = self._reviews.decide(
            batch_id, str(decision),
            actor=str(body.get("actor", "operator")).strip() or "operator",
            reason=str(body.get("reason", "")),
            now_ts=int(now_ts) if now_ts is not None else None,
        )
        return int(HTTPStatus.OK), {"review": review.as_dict(), "adjudication": ruling.as_dict()}

    def handle_post_reviews_collection(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_id = str(body.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("batch_id is required for collection review actions")
        action = str(body.get("action", "lab")).strip().lower()
        if action in ("lab", "supplement", "lab_supplement"):
            return self.handle_post_review_lab(batch_id, body)
        if action in ("adjudicate", "ruling"):
            return self.handle_post_review_adjudicate(batch_id, body)
        if action in ("decide", "decision"):
            return self.handle_post_review_decision(batch_id, body)
        raise ValueError(f"Unsupported review action: {action}")

    def dispatch(self, method: str, raw_path: str, raw_body: bytes = b"") -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request in-process and map domain exceptions to status codes."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper = method.upper()
        try:
            if upper == "GET" and path == "/healthz":
                return self.handle_healthz()
            if upper == "GET" and path == "/routes":
                return self.handle_routes()
            if upper == "POST" and path == "/api/desulf/batches":
                return self.handle_post_batch(self._parse_json_body(raw_body))
            if upper == "GET" and path == "/api/desulf/formulas":
                return self.handle_get_formulas(query)
            if upper == "POST" and path == "/api/desulf/rollback":
                return self.handle_post_rollback(self._parse_json_body(raw_body))
            if upper == "GET" and path == "/api/desulf/audit":
                return self.handle_get_audit(query)
            if upper == "GET" and path == "/api/desulf/reviews":
                return self.handle_get_reviews(query)
            if upper == "POST" and path == "/api/desulf/reviews/lab":
                return self.handle_post_reviews_collection(self._parse_json_body(raw_body))

            review_parts = [segment for segment in path.split("/") if segment]
            if len(review_parts) >= 4 and review_parts[:3] == ["api", "desulf", "reviews"]:
                batch_id = review_parts[3]
                action = review_parts[4] if len(review_parts) >= 5 else ""
                if upper == "GET" and len(review_parts) == 4:
                    return self.handle_get_review_detail(batch_id)
                body = self._parse_json_body(raw_body) if upper == "POST" else {}
                if upper == "POST" and action == "lab" and len(review_parts) == 5:
                    return self.handle_post_review_lab(batch_id, body)
                if upper == "POST" and action == "adjudicate" and len(review_parts) == 5:
                    return self.handle_post_review_adjudicate(batch_id, body)
                if upper == "POST" and action == "decide" and len(review_parts) == 5:
                    return self.handle_post_review_decision(batch_id, body)
            return int(HTTPStatus.NOT_FOUND), {"error": f"Route not found: {upper} {path}"}
        except (OptimisticLockError, BatchConflictError, ReviewStateError, ReviewNotPublishableError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc)}
        except KeyError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": str(exc)}
        except (ValueError, TypeError, json.JSONDecodeError, FormulaPinMismatchError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc)}


class DesulfHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared DesulfApiRouter instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], router: DesulfApiRouter) -> None:
        self.router = router
        super().__init__(server_address, _DesulfRequestHandler)


class _DesulfRequestHandler(BaseHTTPRequestHandler):
    server: DesulfHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        return None

    def _handle(self, method: str) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else b""
        status, payload = self.server.router.dispatch(method, self.path, body)
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18486,
    db_path: str | Path | None = None,
) -> DesulfHTTPServer:
    """Build a configured DesulfHTTPServer backed by SQLite WAL storage."""
    resolved_db = db_path if db_path is not None else os.environ.get("DESULF_DB_PATH", ":memory:")
    store = TowerStateStore(resolved_db)
    store.ensure_tower_formula("T-01")
    return DesulfHTTPServer((host, int(port)), DesulfApiRouter(state_store=store))
