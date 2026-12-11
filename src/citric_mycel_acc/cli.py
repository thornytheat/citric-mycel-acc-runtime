"""Command-line interface for citric_mycel_acc: demo, bench, fault-replay, and serve."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from citric_mycel_acc.broth_capture import GrowthWindow
from citric_mycel_acc.http_api import create_http_server
from citric_mycel_acc.pipeline import CitricAlignmentPipeline, generate_synthetic_broth


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="citric_mycel_acc",
        description="Citric acid submerged aerated broth mycelial dry-weight micro-batch accumulation CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end alignment demo with five-way invariance audit")
    p_demo.add_argument("--samples", type=int, default=48, help="Number of synthetic broth samples")
    p_demo.add_argument("--batch-size", type=int, default=8, help="Micro-batch slice size")
    p_demo.add_argument("--db", type=str, default=":memory:", help="SQLite database path")

    p_bench = sub.add_parser("bench", help="Run O(N) throughput, P95 latency, and tracemalloc memory benchmark")
    p_bench.add_argument("--samples", type=int, default=600, help="Total synthetic samples to process")
    p_bench.add_argument("--batch-size", type=int, default=12, help="Micro-batch slice size")

    p_fault = sub.add_parser("fault-replay", help="Replay contamination, lock conflict, rollback, and formula switch")
    p_fault.add_argument("--db", type=str, default=":memory:", help="SQLite database path")

    p_serve = sub.add_parser("serve", help="Start zero-dependency HTTP diagnostic server")
    p_serve.add_argument("--host", type=str, default="0.0.0.0", help="Bind host address")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port")
    p_serve.add_argument(
        "--db",
        type=str,
        default=os.environ.get("CITRIC_DB_PATH", ":memory:"),
        help="SQLite WAL file path",
    )
    return parser


def _cmd_demo(args: argparse.Namespace) -> int:
    pipeline = CitricAlignmentPipeline(db_path=args.db)
    try:
        records = generate_synthetic_broth(
            num_samples=args.samples,
            seed=202611,
            formula_version="citric-f2026.1",
            base_ts=10_000,
            include_anomalies=True,
        )
        window = GrowthWindow(start_ts=10_000, end_ts=10_000 + (args.samples + 10) * 900)
        result = pipeline.align_batch(
            records=records,
            batch_id="demo-batch-001",
            formula_version="citric-f2026.1",
            window=window,
            microbatch_size=args.batch_size,
            expected_rev=0,
            verify_invariance=True,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    finally:
        pipeline.close()


def _cmd_bench(args: argparse.Namespace) -> int:
    pipeline = CitricAlignmentPipeline(db_path=":memory:")
    try:
        report = pipeline.run_benchmark(samples_count=args.samples, batch_size=args.batch_size)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    finally:
        pipeline.close()


def _cmd_fault_replay(args: argparse.Namespace) -> int:
    pipeline = CitricAlignmentPipeline(db_path=args.db)
    try:
        report = pipeline.run_fault_replay()
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    finally:
        pipeline.close()


def _cmd_serve(args: argparse.Namespace) -> int:
    server = create_http_server(host=args.host, port=args.port, db_path=args.db)
    banner = {
        "event": "server_started",
        "host": args.host,
        "port": server.server_address[1],
        "db": args.db,
    }
    print(json.dumps(banner, ensure_ascii=False), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.pipeline.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "demo":
        return _cmd_demo(args)
    if args.command == "bench":
        return _cmd_bench(args)
    if args.command == "fault-replay":
        return _cmd_fault_replay(args)
    if args.command == "serve":
        return _cmd_serve(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
