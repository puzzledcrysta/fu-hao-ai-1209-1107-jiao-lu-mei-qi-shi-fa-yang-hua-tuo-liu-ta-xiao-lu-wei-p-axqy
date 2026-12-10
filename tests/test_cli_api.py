"""Unit tests for HTTP API router, CLI entry points, and ephemeral-port smoke test."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from coke_desulf_batch.cli import (
    run_bench_command,
    run_demo_command,
    run_fault_replay_command,
)
from coke_desulf_batch.http_api import DesulfApiRouter, create_http_server
from coke_desulf_batch.scrub_replay import generate_tower_telemetry
from coke_desulf_batch.tower_state import TowerStateStore


class TestCliAndApi(unittest.TestCase):
    def test_router_healthz_and_routes(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            store.ensure_tower_formula("T-01")
            router = DesulfApiRouter(state_store=store)
            status_h, body_h = router.dispatch("GET", "/healthz")
            self.assertEqual(status_h, 200)
            self.assertEqual(body_h["status"], "ok")
            self.assertIn("T-01", body_h["towers"])

            status_r, body_r = router.dispatch("GET", "/routes")
            self.assertEqual(status_r, 200)
            paths = {r["path"] for r in body_r["routes"]}
            self.assertTrue(
                {"/healthz", "/routes", "/api/desulf/batches", "/api/desulf/formulas",
                 "/api/desulf/rollback", "/api/desulf/audit"}.issubset(paths)
            )
        finally:
            store.close()

    def test_router_batch_commit_formulas_and_audit(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            router = DesulfApiRouter(state_store=store)
            readings, cutoff_ts = generate_tower_telemetry(tower_id="T-01", count=14, seed=401)
            payload = json.dumps(
                {
                    "tower_id": "T-01",
                    "batch_id": "API-B1",
                    "cutoff_ts": cutoff_ts,
                    "micro_batch_size": 4,
                    "expected_version": 1,
                    "readings": [r.as_dict() for r in readings],
                }
            ).encode("utf-8")
            status, body = router.dispatch("POST", "/api/desulf/batches", payload)
            self.assertEqual(status, 200)
            self.assertEqual(body["applied_version"], 2)
            self.assertEqual(body["commit_status"], "committed")

            f_status, f_body = router.dispatch("GET", "/api/desulf/formulas?tower_id=T-01")
            self.assertEqual(f_status, 200)
            self.assertEqual(f_body["active_formula"]["formula_version"], 2)
            self.assertEqual(len(f_body["history"]), 2)

            a_status, a_body = router.dispatch("GET", "/api/desulf/audit?tower_id=T-01")
            self.assertEqual(a_status, 200)
            self.assertEqual(a_body["audit"]["active_commit_count"], 1)
        finally:
            store.close()

    def test_router_rollback_and_stale_version_conflict(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            router = DesulfApiRouter(state_store=store)
            readings, cutoff_ts = generate_tower_telemetry(tower_id="T-01", count=12, seed=402)
            req_body = {
                "tower_id": "T-01",
                "batch_id": "API-RB-1",
                "cutoff_ts": cutoff_ts,
                "expected_version": 1,
                "readings": [r.as_dict() for r in readings],
            }
            s1, _ = router.dispatch("POST", "/api/desulf/batches", json.dumps(req_body).encode())
            self.assertEqual(s1, 200)

            stale_body = dict(req_body)
            stale_body["batch_id"] = "API-RB-STALE"
            s_conflict, conflict_payload = router.dispatch(
                "POST", "/api/desulf/batches", json.dumps(stale_body).encode()
            )
            self.assertEqual(s_conflict, 409)
            self.assertIn("Optimistic lock", conflict_payload["error"])

            rb_status, rb_body = router.dispatch(
                "POST",
                "/api/desulf/rollback",
                json.dumps({"tower_id": "T-01", "target_version": 1, "reason": "test_rb"}).encode(),
            )
            self.assertEqual(rb_status, 200)
            self.assertEqual(rb_body["rollback"]["restored_version"], 1)
            self.assertEqual(rb_body["active_formula"]["formula_version"], 1)
        finally:
            store.close()

    def test_router_invalid_payload_and_404(self) -> None:
        store = TowerStateStore(":memory:")
        try:
            router = DesulfApiRouter(state_store=store)
            s_bad, _ = router.dispatch("POST", "/api/desulf/batches", b"{bad-json")
            self.assertEqual(s_bad, 400)
            s_404, _ = router.dispatch("GET", "/api/desulf/unknown")
            self.assertEqual(s_404, 404)
        finally:
            store.close()

    def test_cli_demo_bench_and_fault_replay_commands(self) -> None:
        demo_out = run_demo_command()
        self.assertEqual(demo_out["command"], "demo")
        self.assertEqual(demo_out["applied_version"], 2)

        bench_out = run_bench_command(items=100, batches=5)
        self.assertTrue(bench_out["report"]["memory_bounded"])

        replay_out = run_fault_replay_command(seeds=2)
        self.assertTrue(replay_out["summary"]["all_passed"])

    def test_ephemeral_port_http_smoke(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/routes", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                routes_data = json.loads(resp.read().decode("utf-8"))
                self.assertGreaterEqual(len(routes_data["routes"]), 6)
        finally:
            server.shutdown()
            server.server_close()
            server.router.state_store.close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
