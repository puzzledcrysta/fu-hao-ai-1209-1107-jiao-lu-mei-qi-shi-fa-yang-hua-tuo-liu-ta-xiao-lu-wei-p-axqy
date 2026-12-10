"""SQLite WAL persistence for alkali formulas, checkpoints, commits, and quarantine."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from .contracts import (
    AlkaliFormula, BatchCommitRecord, BatchConflictError, DesulfCheckpoint,
    FormulaRollbackResult, OptimisticLockError, QuarantinedStageRecord,
)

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

    def rollback_formula(self, tower_id: str, target_version: int, reason: str = "operator_rollback") -> FormulaRollbackResult:
        """Roll tower back to target_version and isolate commits from higher versions."""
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
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
            return FormulaRollbackResult(tower_id, target_version, rolled_versions, rolled_batches, reason)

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
