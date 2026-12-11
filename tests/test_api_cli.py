"""Integration tests for CLI commands and zero-dependency HTTP diagnostic API."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from citric_mycel_acc.cli import main as cli_main
from citric_mycel_acc.http_api import create_http_server
from citric_mycel_acc.pipeline import generate_synthetic_broth


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestApiCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._db_path = Path(self._tmpdir.name) / "api_test.sqlite3"
        self._server = create_http_server(host="127.0.0.1", port=0, db_path=self._db_path)
        self._port = self._server.server_address[1]
        self._base = f"http://127.0.0.1:{self._port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self._thread.start()

    def tearDown(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._server.pipeline.close()
        self._thread.join(timeout=2)
        self._tmpdir.cleanup()

    def test_healthz_and_routes_endpoints(self) -> None:
        status, health = _http_json(f"{self._base}/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["journal_mode"].lower(), "wal")

        status_r, routes = _http_json(f"{self._base}/routes")
        self.assertEqual(status_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/citric/broth/align", paths)
        self.assertIn("/citric/checkpoints", paths)
        self.assertIn("/citric/shards/retract", paths)
        self.assertIn("/citric/rules", paths)

    def test_align_checkpoints_conflict_and_retract_http_flow(self) -> None:
        samples = generate_synthetic_broth(num_samples=16, seed=77, include_anomalies=True)
        status, res = _http_json(
            f"{self._base}/citric/broth/align",
            method="POST",
            body={
                "batch_id": "http-b1",
                "formula_version": "citric-f2026.1",
                "microbatch_size": 4,
                "expected_rev": 0,
                "verify_invariance": True,
                "samples": samples,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(res["checkpoint"]["optimistic_rev"], 1)
        self.assertTrue(res["five_way_invariance"]["is_invariant"])

        # Optimistic lock conflict on stale rev=0 with new batch
        samples2 = generate_synthetic_broth(num_samples=8, seed=88)
        status_c, err_c = _http_json(
            f"{self._base}/citric/broth/align",
            method="POST",
            body={
                "batch_id": "http-b2",
                "formula_version": "citric-f2026.1",
                "expected_rev": 0,
                "samples": samples2,
            },
        )
        self.assertEqual(status_c, 409)
        self.assertEqual(err_c["actual_rev"], 1)

        # Query checkpoints and retract one active shard
        status_q, ckpts = _http_json(f"{self._base}/citric/checkpoints")
        self.assertEqual(status_q, 200)
        self.assertGreaterEqual(len(ckpts["active_shards"]), 1)
        target_shard = ckpts["active_shards"][0]["shard_id"]

        status_ret, ret = _http_json(
            f"{self._base}/citric/shards/retract",
            method="POST",
            body={"shard_id": target_shard, "reason": "late tank QA hold"},
        )
        self.assertEqual(status_ret, 200)
        self.assertEqual(ret["status"], "RETRACTED")
        self.assertEqual(ret["checkpoint"]["optimistic_rev"], 2)

    def test_rules_update_endpoint_and_bad_request(self) -> None:
        status, updated = _http_json(
            f"{self._base}/citric/rules",
            method="POST",
            body={
                "rule_version": "guard-v3",
                "contamination_triggers": {"downweight_factor": 0.1},
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(updated["updated"])
        self.assertEqual(updated["rule_version"], "guard-v3")

        bad_status, _ = _http_json(
            f"{self._base}/citric/broth/align",
            method="POST",
            body={"samples": "not-a-list"},
        )
        self.assertEqual(bad_status, 400)

    def test_cli_demo_command(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["demo", "--samples", "24", "--batch-size", "6"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["five_way_invariance"]["is_invariant"])
        self.assertEqual(payload["checkpoint"]["optimistic_rev"], 1)

    def test_cli_bench_command(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["bench", "--samples", "120", "--batch-size", "10"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["samples"], 120)
        self.assertGreater(payload["throughput_samples_per_sec"], 0.0)
        self.assertGreater(payload["peak_kb"], 0.0)
        self.assertTrue(payload["invariance_passed"])

    def test_cli_fault_replay_command(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["fault-replay"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["batch1_five_way_invariant"])
        self.assertTrue(payload["idempotent_replay_detected"])
        self.assertTrue(payload["optimistic_lock_conflict_caught"])
        self.assertTrue(payload["formula_switch_reset_triggered"])
        self.assertIsNotNone(payload["late_shard_retracted"])


if __name__ == "__main__":
    unittest.main()
