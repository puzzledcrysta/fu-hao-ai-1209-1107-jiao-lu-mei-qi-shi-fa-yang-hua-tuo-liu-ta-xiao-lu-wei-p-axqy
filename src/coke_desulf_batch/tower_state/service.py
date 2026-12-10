"""SQLite WAL persistence for alkali formulas, checkpoints, commits, and quarantine."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from .contracts import (
    REVIEW_APPROVED_PUBLISHED,
    REVIEW_PENDING,
    REVIEW_VOIDED_ROLLBACK,
    AlkaliFormula, BatchCommitRecord, BatchConflictError, BatchReviewRecord,
    DesulfCheckpoint, FormulaRollbackResult, OptimisticLockError,
    QuarantinedStageRecord, ReviewEvidenceEvent, ReviewStateError,
)


def stable_json_digest(payload: object) -> str:
    """Deterministic SHA-256 fingerprint for a JSON-serializable evidence payload."""
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]

DEFAULT_FEATURE_NAMES: tuple[str, ...] = (
    "inlet_h2s_mg_nm3", "alkali_ph", "catalyst_conc_ppm",
    "gas_flow_k_nm3h", "liquid_gas_ratio", "tower_temp_c",
)
DEFAULT_CENTERS: tuple[float, ...] = (5200.0, 8.65, 28.0, 75.0, 18.0, 33.0)
DEFAULT_SCALES: tuple[float, ...] = (1200.0, 0.35, 8.0, 20.0, 4.0, 5.0)
DEFAULT_WEIGHTS: tuple[float, ...] = (-0.65, 1.45, 0.85, -0.55, 1.25, -0.35)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS alkali_formulas ("
    "tower_id TEXT NOT NULL, formula_version INTEGER NOT NULL, feature_names_json TEXT NOT NULL, "
    "center_json TEXT NOT NULL, scale_json TEXT NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, "
    "base_alkali_g_l REAL NOT NULL, status TEXT NOT NULL, created_ts INTEGER NOT NULL, note TEXT NOT NULL DEFAULT '', "
    "PRIMARY KEY (tower_id, formula_version));"
    "CREATE TABLE IF NOT EXISTS desulf_checkpoints ("
    "checkpoint_id TEXT PRIMARY KEY, tower_id TEXT NOT NULL, formula_version INTEGER NOT NULL, "
    "step_index INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, grad_norm REAL NOT NULL, "
    "effective_samples INTEGER NOT NULL, digest_hex TEXT NOT NULL, created_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS tower_commit_log ("
    "batch_id TEXT PRIMARY KEY, tower_id TEXT NOT NULL, formula_version INTEGER NOT NULL, "
    "target_version INTEGER NOT NULL, sample_count INTEGER NOT NULL, active_count INTEGER NOT NULL, "
    "bypass_count INTEGER NOT NULL, loss_value REAL NOT NULL, grad_digest TEXT NOT NULL, "
    "status TEXT NOT NULL, payload_json TEXT NOT NULL, created_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS quarantined_stages ("
    "quarantine_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, tower_id TEXT NOT NULL, "
    "spray_level INTEGER NOT NULL, reading_id TEXT NOT NULL, reason_code TEXT NOT NULL, "
    "severity TEXT NOT NULL, downweight_factor REAL NOT NULL, outlet_h2s_mg_nm3 REAL NOT NULL, created_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS batch_reviews ("
    "batch_id TEXT PRIMARY KEY, tower_id TEXT NOT NULL, base_formula_version INTEGER NOT NULL, "
    "hold_reasons_json TEXT NOT NULL, drift_pct REAL NOT NULL DEFAULT 0, commit_status TEXT NOT NULL, "
    "status TEXT NOT NULL, decision TEXT NOT NULL DEFAULT '', publish_version INTEGER, "
    "candidate_json TEXT NOT NULL DEFAULT '{}', lab_payload_json TEXT NOT NULL DEFAULT '{}', "
    "adjudication_json TEXT NOT NULL DEFAULT '{}', evidence_digest TEXT NOT NULL DEFAULT '', "
    "created_ts INTEGER NOT NULL, updated_ts INTEGER NOT NULL, resolved_ts INTEGER);"
    "CREATE TABLE IF NOT EXISTS review_evidence ("
    "evidence_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, tower_id TEXT NOT NULL, "
    "event_type TEXT NOT NULL, actor TEXT NOT NULL DEFAULT 'system', detail_json TEXT NOT NULL, "
    "evidence_digest TEXT NOT NULL, created_ts INTEGER NOT NULL);"
)


class TowerStateStore:
    """Thread-safe SQLite WAL persistence for tower formula state and commit logs."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            mode_row = self._conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            self._journal_mode = str(mode_row[0]).lower() if mode_row else "memory"
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(SCHEMA_SQL)

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_formula(self, r: sqlite3.Row) -> AlkaliFormula:
        return AlkaliFormula(
            int(r["formula_version"]), str(r["tower_id"]), tuple(json.loads(r["feature_names_json"])),
            tuple(float(v) for v in json.loads(r["center_json"])),
            tuple(float(v) for v in json.loads(r["scale_json"])),
            tuple(float(v) for v in json.loads(r["weights_json"])),
            float(r["bias"]), float(r["base_alkali_g_l"]), str(r["status"]), int(r["created_ts"]), str(r["note"]),
        )

    def _row_to_commit(self, r: sqlite3.Row) -> BatchCommitRecord:
        return BatchCommitRecord(
            str(r["batch_id"]), str(r["tower_id"]), int(r["formula_version"]), int(r["target_version"]),
            int(r["sample_count"]), int(r["active_count"]), int(r["bypass_count"]), float(r["loss_value"]),
            str(r["grad_digest"]), str(r["status"]), json.loads(r["payload_json"]), int(r["created_ts"]),
        )

    def _select_active_row(self, tower_id: str) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT * FROM alkali_formulas WHERE tower_id=? AND status='active' ORDER BY formula_version DESC LIMIT 1",
            (tower_id,),
        ).fetchone()

    def ensure_tower_formula(
        self, tower_id: str, centers: tuple[float, ...] = DEFAULT_CENTERS,
        scales: tuple[float, ...] = DEFAULT_SCALES, weights: tuple[float, ...] = DEFAULT_WEIGHTS,
        bias: float = 96.2, base_alkali_g_l: float = 18.5, now_ts: int | None = None,
    ) -> AlkaliFormula:
        """Return active formula for tower_id, seeding version 1 if absent."""
        with self._lock:
            row = self._select_active_row(tower_id)
            if row is not None:
                return self._row_to_formula(row)
            ts = int(time.time()) if now_ts is None else int(now_ts)
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                if self._select_active_row(tower_id) is None:
                    self._conn.execute(
                        "INSERT INTO alkali_formulas VALUES (?,1,?,?,?,?,?,?,'active',?,'initial_seed')",
                        (tower_id, json.dumps(list(DEFAULT_FEATURE_NAMES)), json.dumps(list(centers)),
                         json.dumps(list(scales)), json.dumps(list(weights)), float(bias), float(base_alkali_g_l), ts),
                    )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
            return self.get_active_formula(tower_id)

    def get_active_formula(self, tower_id: str) -> AlkaliFormula:
        with self._lock:
            row = self._select_active_row(tower_id)
            if row is None:
                raise KeyError(f"No active alkali formula for tower {tower_id}")
            return self._row_to_formula(row)

    def get_formula_by_version(self, tower_id: str, formula_version: int) -> AlkaliFormula:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM alkali_formulas WHERE tower_id=? AND formula_version=?", (tower_id, int(formula_version))
            ).fetchone()
            if row is None:
                raise KeyError(f"Formula v{formula_version} not found for tower {tower_id}")
            return self._row_to_formula(row)

    def list_formulas(self, tower_id: str) -> list[AlkaliFormula]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM alkali_formulas WHERE tower_id=? ORDER BY formula_version ASC", (tower_id,)).fetchall()
            return [self._row_to_formula(row) for row in rows]

    def list_towers(self) -> list[str]:
        with self._lock:
            return [str(r["tower_id"]) for r in self._conn.execute("SELECT DISTINCT tower_id FROM alkali_formulas ORDER BY tower_id ASC").fetchall()]

    def get_commit(self, batch_id: str) -> BatchCommitRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tower_commit_log WHERE batch_id=?", (batch_id,)).fetchone()
            return self._row_to_commit(row) if row is not None else None

    def commit_batch_update(
        self, batch_id: str, tower_id: str, expected_version: int, new_weights: tuple[float, ...],
        new_bias: float, new_base_alkali_g_l: float, new_centers: tuple[float, ...] | None,
        new_scales: tuple[float, ...] | None, sample_count: int, active_count: int, bypass_count: int,
        loss_value: float, grad_norm: float, grad_digest: str, commit_status: str,
        payload: dict[str, object], note: str = "", now_ts: int | None = None,
    ) -> tuple[AlkaliFormula, BatchCommitRecord, bool]:
        """Atomically commit a batch with optimistic version lock and batch_id idempotency."""
        ts = int(time.time()) if now_ts is None else int(now_ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute("SELECT * FROM tower_commit_log WHERE batch_id=?", (batch_id,)).fetchone()
                if existing is not None:
                    rec = self._row_to_commit(existing)
                    if rec.grad_digest != grad_digest:
                        raise BatchConflictError(f"Batch {batch_id} already committed with digest {rec.grad_digest}, got {grad_digest}")
                    active_row = self._select_active_row(tower_id)
                    self._conn.execute("COMMIT;")
                    assert active_row is not None
                    return self._row_to_formula(active_row), rec, True

                active_row = self._select_active_row(tower_id)
                if active_row is None:
                    raise KeyError(f"Tower {tower_id} has no active formula")
                current = self._row_to_formula(active_row)
                if current.formula_version != expected_version:
                    raise OptimisticLockError(f"Optimistic lock failed for {tower_id}: expected v{expected_version}, active is v{current.formula_version}")

                mv_row = self._conn.execute("SELECT MAX(formula_version) AS mv FROM alkali_formulas WHERE tower_id=?", (tower_id,)).fetchone()
                next_ver = int(mv_row["mv"]) + 1 if mv_row and mv_row["mv"] else 2
                target_ver = current.formula_version
                if commit_status == "committed":
                    self._conn.execute("UPDATE alkali_formulas SET status='superseded' WHERE tower_id=? AND formula_version=?", (tower_id, current.formula_version))
                    self._conn.execute(
                        "INSERT INTO alkali_formulas VALUES (?,?,?,?,?,?,?,?,'active',?,?)",
                        (tower_id, next_ver, json.dumps(list(current.feature_names)),
                         json.dumps(list(current.centers if new_centers is None else new_centers)),
                         json.dumps(list(current.scales if new_scales is None else new_scales)),
                         json.dumps(list(new_weights)), float(new_bias), float(new_base_alkali_g_l), ts, note or f"batch:{batch_id}"),
                    )
                    self._conn.execute(
                        "INSERT OR REPLACE INTO desulf_checkpoints VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (f"{tower_id}-v{next_ver}-{batch_id}", tower_id, next_ver, next_ver - 1,
                         json.dumps(list(new_weights)), float(new_bias), float(grad_norm), int(active_count), grad_digest, ts),
                    )
                    target_ver = next_ver

                self._conn.execute(
                    "INSERT INTO tower_commit_log VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (batch_id, tower_id, current.formula_version, target_ver, int(sample_count), int(active_count),
                     int(bypass_count), float(loss_value), grad_digest, commit_status, json.dumps(payload, sort_keys=True), ts),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
            rec = self.get_commit(batch_id)
            assert rec is not None
            return self.get_active_formula(tower_id), rec, False

    def rollback_formula(
        self, tower_id: str, target_version: int, reason: str = "operator_rollback",
        now_ts: int | None = None,
    ) -> FormulaRollbackResult:
        """Roll tower back to target_version and isolate commits from higher versions."""
        ts = int(time.time()) if now_ts is None else int(now_ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                target_row = self._conn.execute(
                    "SELECT * FROM alkali_formulas WHERE tower_id=? AND formula_version=?", (tower_id, target_version)
                ).fetchone()
                if target_row is None:
                    raise KeyError(f"Formula v{target_version} not found for tower {tower_id}")
                if str(target_row["status"]) == "rolled_back":
                    raise ValueError(f"Cannot roll back to already rolled_back version v{target_version}")
                rolled_versions = tuple(
                    int(r["formula_version"])
                    for r in self._conn.execute(
                        "SELECT formula_version FROM alkali_formulas WHERE tower_id=? AND formula_version>? AND status!='rolled_back' ORDER BY formula_version ASC",
                        (tower_id, target_version),
                    ).fetchall()
                )
                self._conn.execute("UPDATE alkali_formulas SET status='rolled_back' WHERE tower_id=? AND formula_version>?", (tower_id, target_version))
                self._conn.execute("UPDATE alkali_formulas SET status='superseded' WHERE tower_id=? AND formula_version<? AND status='active'", (tower_id, target_version))
                self._conn.execute("UPDATE alkali_formulas SET status='active', note=? WHERE tower_id=? AND formula_version=?", (f"restored:{reason}", tower_id, target_version))
                rolled_batches = tuple(
                    str(r["batch_id"])
                    for r in self._conn.execute(
                        "SELECT batch_id FROM tower_commit_log WHERE tower_id=? AND target_version>? AND status='committed' ORDER BY created_ts ASC, batch_id ASC",
                        (tower_id, target_version),
                    ).fetchall()
                )
                self._conn.execute("UPDATE tower_commit_log SET status='rolled_back' WHERE tower_id=? AND target_version>? AND status='committed'", (tower_id, target_version))

                # Pending reviews pinned to a withdrawn (higher) formula lineage must
                # not remain waiting for review: the rollback is the system adjudication
                # that closes them, and the full basis is appended to the evidence log.
                voided_reviews = self._conn.execute(
                    "SELECT batch_id, base_formula_version, hold_reasons_json, drift_pct "
                    "FROM batch_reviews WHERE tower_id=? AND status=? AND base_formula_version>? "
                    "ORDER BY created_ts ASC, batch_id ASC",
                    (tower_id, REVIEW_PENDING, target_version),
                ).fetchall()
                voided_review_batches: list[str] = []
                rb_ts = ts
                for rv in voided_reviews:
                    rb_batch_id = str(rv["batch_id"])
                    base_ver = int(rv["base_formula_version"])
                    basis = {
                        "rule_code": "review_dependency_formula_rollback",
                        "decision": "auto_voided_formula_rollback",
                        "publishable": False,
                        "base_formula_version": base_ver,
                        "target_version": target_version,
                        "rolled_back_versions": list(rolled_versions),
                        "rollback_reason": reason,
                        "hold_reasons": json.loads(str(rv["hold_reasons_json"])),
                        "drift_pct": float(rv["drift_pct"]),
                    }
                    adjudication = {
                        "decision": "auto_voided_formula_rollback",
                        "publishable": False,
                        "rule_code": "review_dependency_formula_rollback",
                        "basis": basis,
                        "decided_by": "system",
                        "decided_ts": rb_ts,
                    }
                    adj_digest = stable_json_digest(adjudication)
                    self._conn.execute(
                        "UPDATE batch_reviews SET status=?, decision=?, adjudication_json=?, "
                        "evidence_digest=?, updated_ts=?, resolved_ts=? WHERE batch_id=?",
                        (REVIEW_VOIDED_ROLLBACK, "auto_voided_formula_rollback",
                         json.dumps(adjudication, ensure_ascii=False, sort_keys=True), adj_digest,
                         rb_ts, rb_ts, rb_batch_id),
                    )
                    # The suspended commit row belongs to the withdrawn lineage too.
                    self._conn.execute(
                        "UPDATE tower_commit_log SET status='rolled_back' WHERE batch_id=? AND status='held'",
                        (rb_batch_id,),
                    )
                    self._insert_evidence_row(
                        batch_id=rb_batch_id, tower_id=tower_id, event_type="review_auto_voided_rollback",
                        actor="system_rollback", detail=basis, now_ts=rb_ts,
                    )
                    voided_review_batches.append(rb_batch_id)

                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
            return FormulaRollbackResult(
                tower_id, target_version, rolled_versions, rolled_batches, reason,
                tuple(voided_review_batches),
            )

    def record_quarantined_stages(self, records: list[QuarantinedStageRecord]) -> int:
        if not records:
            return 0
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO quarantined_stages VALUES (?,?,?,?,?,?,?,?,?,?)",
                    [(r.quarantine_id, r.batch_id, r.tower_id, int(r.spray_level), r.reading_id,
                      r.reason_code, r.severity, float(r.downweight_factor), float(r.outlet_h2s_mg_nm3), int(r.created_ts)) for r in records],
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
        return len(records)

    def list_commits(self, tower_id: str, include_rolled_back: bool = True) -> list[BatchCommitRecord]:
        with self._lock:
            clause = "" if include_rolled_back else " AND status!='rolled_back'"
            rows = self._conn.execute(f"SELECT * FROM tower_commit_log WHERE tower_id=?{clause} ORDER BY created_ts ASC, batch_id ASC", (tower_id,)).fetchall()
            return [self._row_to_commit(r) for r in rows]

    def list_quarantined_stages(self, tower_id: str) -> list[QuarantinedStageRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM quarantined_stages WHERE tower_id=? ORDER BY created_ts ASC, quarantine_id ASC", (tower_id,)).fetchall()
            return [
                QuarantinedStageRecord(
                    str(r["quarantine_id"]), str(r["batch_id"]), str(r["tower_id"]), int(r["spray_level"]),
                    str(r["reading_id"]), str(r["reason_code"]), str(r["severity"]),
                    float(r["downweight_factor"]), float(r["outlet_h2s_mg_nm3"]), int(r["created_ts"]),
                )
                for r in rows
            ]

    def get_latest_active_checkpoint(self, tower_id: str) -> DesulfCheckpoint | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT c.* FROM desulf_checkpoints c INNER JOIN alkali_formulas f "
                "ON c.tower_id=f.tower_id AND c.formula_version=f.formula_version "
                "WHERE c.tower_id=? AND f.status!='rolled_back' ORDER BY c.formula_version DESC LIMIT 1",
                (tower_id,),
            ).fetchone()
            if r is None:
                return None
            return DesulfCheckpoint(
                str(r["checkpoint_id"]), str(r["tower_id"]), int(r["formula_version"]), int(r["step_index"]),
                tuple(float(v) for v in json.loads(r["weights_json"])), float(r["bias"]),
                float(r["grad_norm"]), int(r["effective_samples"]), str(r["digest_hex"]), int(r["created_ts"]),
            )

    # ------------------------------------------------------------------
    # Batch review lifecycle (pending review, lab supplement adjudication,
    # publication, rejection, and rollback-driven voiding with evidence).
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_review(r: sqlite3.Row) -> BatchReviewRecord:
        return BatchReviewRecord(
            str(r["batch_id"]), str(r["tower_id"]), int(r["base_formula_version"]),
            tuple(str(x) for x in json.loads(r["hold_reasons_json"])), float(r["drift_pct"]),
            str(r["commit_status"]), str(r["status"]), str(r["decision"]),
            int(r["publish_version"]) if r["publish_version"] is not None else None,
            dict(json.loads(r["candidate_json"])), dict(json.loads(r["lab_payload_json"])),
            dict(json.loads(r["adjudication_json"])), str(r["evidence_digest"]),
            int(r["created_ts"]), int(r["updated_ts"]),
            int(r["resolved_ts"]) if r["resolved_ts"] is not None else None,
        )

    @staticmethod
    def _row_to_evidence(r: sqlite3.Row) -> ReviewEvidenceEvent:
        return ReviewEvidenceEvent(
            str(r["evidence_id"]), str(r["batch_id"]), str(r["tower_id"]), str(r["event_type"]),
            str(r["actor"]), dict(json.loads(r["detail_json"])), str(r["evidence_digest"]), int(r["created_ts"]),
        )

    def _insert_evidence_row(
        self, *, batch_id: str, tower_id: str, event_type: str, actor: str,
        detail: dict[str, object], now_ts: int,
    ) -> ReviewEvidenceEvent:
        """Insert one evidence row on the current connection/transaction."""
        evidence_id = f"EV-{batch_id}-{event_type}-{uuid.uuid4().hex[:12]}"
        digest = stable_json_digest(
            {"evidence_id": evidence_id, "batch_id": batch_id, "event_type": event_type,
             "actor": actor, "detail": detail, "created_ts": now_ts}
        )
        self._conn.execute(
            "INSERT INTO review_evidence VALUES (?,?,?,?,?,?,?,?)",
            (evidence_id, batch_id, tower_id, event_type, actor,
             json.dumps(detail, ensure_ascii=False, sort_keys=True), digest, now_ts),
        )
        return ReviewEvidenceEvent(evidence_id, batch_id, tower_id, event_type, actor, dict(detail), digest, now_ts)

    def record_review_evidence(
        self, batch_id: str, tower_id: str, event_type: str, detail: dict[str, object],
        actor: str = "system", now_ts: int | None = None,
    ) -> ReviewEvidenceEvent:
        """Append a standalone evidence event in its own transaction."""
        ts = int(time.time()) if now_ts is None else int(now_ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                event = self._insert_evidence_row(
                    batch_id=batch_id, tower_id=tower_id, event_type=event_type,
                    actor=actor, detail=detail, now_ts=ts,
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
        return event

    def list_review_evidence(self, batch_id: str) -> tuple[ReviewEvidenceEvent, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM review_evidence WHERE batch_id=? ORDER BY created_ts ASC, evidence_id ASC",
                (batch_id,),
            ).fetchall()
            return tuple(self._row_to_evidence(r) for r in rows)

    def get_batch_review(self, batch_id: str) -> BatchReviewRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM batch_reviews WHERE batch_id=?", (batch_id,)
            ).fetchone()
            return self._row_to_review(row) if row is not None else None

    def list_batch_reviews(
        self, tower_id: str | None = None, status: str | None = None,
    ) -> tuple[BatchReviewRecord, ...]:
        sql = "SELECT * FROM batch_reviews WHERE 1=1"
        params: list[object] = []
        if tower_id is not None:
            sql += " AND tower_id=?"
            params.append(tower_id)
        if status is not None:
            sql += " AND status=?"
            params.append(status)
        sql += " ORDER BY created_ts ASC, batch_id ASC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return tuple(self._row_to_review(r) for r in rows)

    def count_batch_reviews(self, tower_id: str, status: str | None = None) -> int:
        sql = "SELECT COUNT(*) AS n FROM batch_reviews WHERE tower_id=?"
        params: list[object] = [tower_id]
        if status is not None:
            sql += " AND status=?"
            params.append(status)
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            return int(row["n"])

    def open_batch_review(
        self, *, batch_id: str, tower_id: str, base_formula_version: int,
        hold_reasons: tuple[str, ...] | list[str], drift_pct: float, commit_status: str,
        candidate: dict[str, object] | None = None, now_ts: int | None = None,
    ) -> BatchReviewRecord:
        """Open a pending review for a suspended batch; idempotent per batch_id."""
        ts = int(time.time()) if now_ts is None else int(now_ts)
        reasons = tuple(str(r) for r in hold_reasons)
        candidate_snapshot = dict(candidate or {})
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM batch_reviews WHERE batch_id=?", (batch_id,)
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT;")
                    return self._row_to_review(existing)

                opening_basis = {
                    "event": "review_opened",
                    "tower_id": tower_id,
                    "base_formula_version": int(base_formula_version),
                    "commit_status": commit_status,
                    "hold_reasons": list(reasons),
                    "stage_dispersion_pct": float(drift_pct),
                    "candidate_digest": stable_json_digest(candidate_snapshot),
                }
                review_digest = stable_json_digest(opening_basis)
                self._conn.execute(
                    "INSERT INTO batch_reviews ("
                    "batch_id, tower_id, base_formula_version, hold_reasons_json, drift_pct, "
                    "commit_status, status, decision, publish_version, candidate_json, lab_payload_json, " "adjudication_json, evidence_digest, created_ts, updated_ts, resolved_ts) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (batch_id, tower_id, int(base_formula_version),
                     json.dumps(list(reasons), ensure_ascii=False, sort_keys=True), float(drift_pct),
                     commit_status, REVIEW_PENDING, "", None,
                     json.dumps(candidate_snapshot, ensure_ascii=False, sort_keys=True),
                     "{}", "{}", review_digest, ts, ts, None),
                )
                self._insert_evidence_row(
                    batch_id=batch_id, tower_id=tower_id, event_type="review_opened",
                    actor="system", detail=opening_basis, now_ts=ts,
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
        review = self.get_batch_review(batch_id)
        assert review is not None
        return review

    def save_lab_supplement(
        self, batch_id: str, lab_payload: dict[str, object], actor: str = "lab_assay",
        now_ts: int | None = None,
    ) -> BatchReviewRecord:
        """Persist a laboratory supplement payload and its evidence event."""
        ts = int(time.time()) if now_ts is None else int(now_ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute("SELECT * FROM batch_reviews WHERE batch_id=?", (batch_id,)).fetchone()
                if row is None:
                    raise KeyError(f"Batch review {batch_id} not found")
                merged = dict(json.loads(row["lab_payload_json"]))
                merged.update(lab_payload or {})
                self._conn.execute(
                    "UPDATE batch_reviews SET lab_payload_json=?, updated_ts=? WHERE batch_id=?",
                    (json.dumps(merged, ensure_ascii=False, sort_keys=True), ts, batch_id),
                )
                self._insert_evidence_row(
                    batch_id=batch_id, tower_id=str(row["tower_id"]),
                    event_type="lab_supplemented", actor=actor,
                    detail={"lab_payload": lab_payload or {}, "lab_digest": stable_json_digest(lab_payload or {})},
                    now_ts=ts,
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
        review = self.get_batch_review(batch_id)
        assert review is not None
        return review

    def resolve_review_decision(
        self, batch_id: str, status: str, decision: str, adjudication: dict[str, object],
        *, commit_log_status: str | None = None, actor: str = "system",
        event_type: str = "review_adjudicated", now_ts: int | None = None,
    ) -> BatchReviewRecord:
        """Transition a pending review to a terminal rejected/voided decision with evidence."""
        ts = int(time.time()) if now_ts is None else int(now_ts)
        adj = dict(adjudication)
        adj.setdefault("decided_by", actor)
        adj.setdefault("decided_ts", ts)
        adj_digest = stable_json_digest(adj)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute("SELECT * FROM batch_reviews WHERE batch_id=?", (batch_id,)).fetchone()
                if row is None:
                    raise KeyError(f"Batch review {batch_id} not found")
                if str(row["status"]) != REVIEW_PENDING:
                    # Idempotent terminal state: return the stored record untouched.
                    self._conn.execute("COMMIT;")
                    return self._row_to_review(row)
                self._conn.execute(
                    "UPDATE batch_reviews SET status=?, decision=?, adjudication_json=?, evidence_digest=?, "
                    "updated_ts=?, resolved_ts=? WHERE batch_id=?",
                    (status, decision, json.dumps(adj, ensure_ascii=False, sort_keys=True),
                     adj_digest, ts, ts, batch_id),
                )
                if commit_log_status is not None:
                    self._conn.execute(
                        "UPDATE tower_commit_log SET status=? WHERE batch_id=?",
                        (commit_log_status, batch_id),
                    )
                self._insert_evidence_row(
                    batch_id=batch_id, tower_id=str(row["tower_id"]), event_type=event_type,
                    actor=actor, detail=adj, now_ts=ts,
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
        review = self.get_batch_review(batch_id)
        assert review is not None
        return review

    def publish_reviewed_batch(
        self, batch_id: str, *, actor: str = "system_adjudicator", now_ts: int | None = None,
    ) -> tuple[AlkaliFormula, BatchReviewRecord, bool]:
        """Publish an approved review batch onto its still-current pinned lineage.

        Atomically advances the formula with the candidate update captured when
        the batch was suspended, promotes the held commit log row, and closes the
        review as ``approved_published`` with a full evidence chain.
        Returns ``(new_active_formula, review, already_published)``.
        """
        ts = int(time.time()) if now_ts is None else int(now_ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute("SELECT * FROM batch_reviews WHERE batch_id=?", (batch_id,)).fetchone()
                if row is None:
                    raise KeyError(f"Batch review {batch_id} not found")
                review = self._row_to_review(row)
                if review.status == REVIEW_APPROVED_PUBLISHED:
                    active = self.get_active_formula(review.tower_id)
                    self._conn.execute("COMMIT;")
                    return active, review, True
                if review.status != REVIEW_PENDING:
                    raise ReviewStateError(
                        f"Review {batch_id} is {review.status}; only pending reviews can be published"
                    )

                active_row = self._select_active_row(review.tower_id)
                if active_row is None:
                    raise KeyError(f"Tower {review.tower_id} has no active formula")
                current = self._row_to_formula(active_row)
                if current.formula_version != review.base_formula_version:
                    raise OptimisticLockError(
                        f"Cannot publish reviewed batch {batch_id}: pinned v{review.base_formula_version} "
                        f"but active is v{current.formula_version}"
                    )
                if current.status != "active":
                    raise ReviewStateError(
                        f"Active formula v{current.formula_version} for {review.tower_id} is {current.status}"
                    )

                candidate = review.candidate or {}
                weights = tuple(float(w) for w in candidate.get("weights", current.weights))
                bias = float(candidate.get("bias", current.bias))
                base_alkali = float(candidate.get("base_alkali_g_l", current.base_alkali_g_l))
                grad_norm = float(candidate.get("grad_norm", 0.0))
                grad_digest = str(candidate.get("reduction_digest", "")) or review.evidence_digest

                mv_row = self._conn.execute(
                    "SELECT MAX(formula_version) AS mv FROM alkali_formulas WHERE tower_id=?",
                    (review.tower_id,),
                ).fetchone()
                next_ver = int(mv_row["mv"]) + 1 if mv_row and mv_row["mv"] else 2

                self._conn.execute(
                    "UPDATE alkali_formulas SET status='superseded' WHERE tower_id=? AND formula_version=?",
                    (review.tower_id, current.formula_version),
                )
                self._conn.execute(
                    "INSERT INTO alkali_formulas VALUES (?,?,?,?,?,?,?,?,'active',?,?)",
                    (review.tower_id, next_ver, json.dumps(list(current.feature_names)),
                     json.dumps(list(current.centers)), json.dumps(list(current.scales)),
                     json.dumps(list(weights)), float(bias), float(base_alkali), ts,
                     f"review_publish:{batch_id}"),
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO desulf_checkpoints VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (f"{review.tower_id}-v{next_ver}-{batch_id}", review.tower_id, next_ver, next_ver - 1,
                     json.dumps(list(weights)), float(bias), grad_norm,
                     int(candidate.get("active_samples", 0) or 0), grad_digest, ts),
                )
                self._conn.execute(
                    "UPDATE tower_commit_log SET status='committed', target_version=? WHERE batch_id=?",
                    (next_ver, batch_id),
                )

                adjudication = {
                    "decision": "approve_publish",
                    "publishable": True,
                    "rule_code": "lineage_current_publish",
                    "basis": {
                        "base_formula_version": review.base_formula_version,
                        "active_formula_version": current.formula_version,
                        "publish_version": next_ver,
                        "candidate_digest": stable_json_digest(candidate),
                        "lab_payload_digest": stable_json_digest(review.lab_payload),
                    },
                    "decided_by": actor,
                    "decided_ts": ts,
                }
                adj_digest = stable_json_digest(adjudication)
                self._conn.execute(
                    "UPDATE batch_reviews SET status=?, decision=?, publish_version=?, "
                    "adjudication_json=?, evidence_digest=?, updated_ts=?, resolved_ts=? WHERE batch_id=?",
                    (REVIEW_APPROVED_PUBLISHED, "approve_publish", next_ver,
                     json.dumps(adjudication, ensure_ascii=False, sort_keys=True), adj_digest, ts, ts, batch_id),
                )
                self._insert_evidence_row(
                    batch_id=batch_id, tower_id=review.tower_id, event_type="review_adjudicated_publish",
                    actor=actor, detail=adjudication, now_ts=ts,
                )
                self._insert_evidence_row(
                    batch_id=batch_id, tower_id=review.tower_id, event_type="batch_published",
                    actor=actor,
                    detail={"publish_version": next_ver, "weights": list(weights), "bias": bias,
                            "base_alkali_g_l": base_alkali},
                    now_ts=ts,
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
        new_formula = self.get_active_formula(review.tower_id)
        updated = self.get_batch_review(batch_id)
        assert updated is not None
        return new_formula, updated, False
