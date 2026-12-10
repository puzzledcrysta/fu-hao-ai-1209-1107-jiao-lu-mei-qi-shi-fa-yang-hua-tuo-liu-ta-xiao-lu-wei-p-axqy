"""Command-line entry point for demo, bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .gas_audit.service import GasAuditService
from .http_api import create_http_server
from .scrub_replay.service import ScrubReplayService, generate_tower_telemetry
from .scrub_sched.contracts import BatchExecutionRequest
from .scrub_sched.service import ScrubSchedulerService
from .tower_state.service import TowerStateStore


def run_demo_command() -> dict[str, object]:
    """Run an end-to-end multi-spray-stage desulfurization demonstration."""
    store = TowerStateStore(":memory:")
    try:
        tower_id = "T-01"
        pre_formula = store.ensure_tower_formula(tower_id, now_ts=1700000000)
        scheduler = ScrubSchedulerService(state_store=store)
        audit = GasAuditService(state_store=store)
        readings, cutoff_ts = generate_tower_telemetry(
            tower_id, 24, 2026, 1700000000, bypass_ratio=0.18, future_count=2, include_flooded=True
        )
        req = BatchExecutionRequest(
            "DEMO-BATCH-001", tower_id, tuple(readings), cutoff_ts, 6, 6,
            "micro_batch", pre_formula.formula_version, True, 1700001000,
        )
        step = scheduler.run_batch(req)
        reconcile = audit.reconcile_batch(pre_formula, step, readings, cutoff_ts)
        return {
            "command": "demo",
            "tower_id": tower_id,
            "base_version": step.base_formula_version,
            "applied_version": step.applied_formula_version,
            "commit_status": step.commit_status,
            "intake_summary": step.intake_summary.as_dict(),
            "guard_summary": step.guard_report.as_dict(),
            "reduction": step.reduction.as_dict(),
            "dosage_advice": step.dosage_advice.as_dict(),
            "audit_verdict": reconcile.verdict,
            "stage_eff_dispersion_pct": reconcile.stage_eff_dispersion_pct,
            "tower_audit": audit.build_tower_audit_digest(tower_id, readings).as_dict(),
        }
    finally:
        store.close()


def run_bench_command(items: int, batches: int) -> dict[str, object]:
    """Run O(N) streaming throughput and tracemalloc bounded-memory benchmark."""
    return {"command": "bench", "report": ScrubReplayService().run_memory_scaling_bench(items, batches).as_dict()}


def run_fault_replay_command(seeds: int = 8) -> dict[str, object]:
    """Run 5-way numeric parity fuzzing and rollback dirty-state isolation replay."""
    return {"command": "fault-replay", "summary": ScrubReplayService().run_fault_replay(seeds).as_dict()}


def run_review_replay_command(concurrency: int = 6) -> dict[str, object]:
    """Run the pending-review / version-skew / rollback-void / lab adjudication replay."""
    report = ScrubReplayService().run_review_lifecycle_replay(concurrent_batches=concurrency)
    return {"command": "review-replay", "report": report.as_dict()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coke_desulf_batch",
        description="Coke-oven gas wet oxidative desulfurization tower micro-batch alignment CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)
    sub.add_parser("demo", help="Run end-to-end spray-stage batch demo")
    bench_p = sub.add_parser("bench", help="Run streaming memory and latency benchmark")
    bench_p.add_argument("--items", type=int, default=600, help="Total telemetry items")
    bench_p.add_argument("--batches", type=int, default=30, help="Total streaming micro-batches")
    replay_p = sub.add_parser("fault-replay", help="Run 5-way parity fuzzer and rollback replay")
    replay_p.add_argument("--seeds", type=int, default=8, help="Parity fuzz seed count")
    review_p = sub.add_parser(
        "review-replay",
        help="Replay review hold/freeze, concurrent qualified batches, rollback void, and lab adjudication",
    )
    review_p.add_argument("--concurrency", type=int, default=6, help="Concurrent qualified batches")
    serve_p = sub.add_parser("serve", help="Start standard-library HTTP API server")
    serve_p.add_argument("--host", default=os.environ.get("DESULF_HOST", "127.0.0.1"), help="Bind host")
    serve_p.add_argument("--port", type=int, default=int(os.environ.get("DESULF_PORT", "18486")), help="Bind port")
    serve_p.add_argument("--db-path", default=os.environ.get("DESULF_DB_PATH", ":memory:"), help="SQLite DB path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.subcommand == "demo":
        print(json.dumps(run_demo_command(), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.subcommand == "bench":
        payload = run_bench_command(args.items, args.batches)
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if payload["report"]["memory_bounded"] else 1
    if args.subcommand == "fault-replay":
        payload = run_fault_replay_command(args.seeds)
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if payload["summary"]["all_passed"] else 1
    if args.subcommand == "review-replay":
        payload = run_review_replay_command(args.concurrency)
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if payload["report"]["passed"] else 1
    if args.subcommand == "serve":
        server = create_http_server(args.host, args.port, args.db_path)
        print(
            json.dumps({"status": "listening", "host": args.host, "port": server.server_address[1], "db_mode": server.router.state_store.journal_mode}),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.router.state_store.close()
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
