"""Zero-dependency HTTP diagnostic API built on http.server.ThreadingHTTPServer."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from citric_mycel_acc.broth_capture import GrowthWindow
from citric_mycel_acc.ferment_store import OptimisticLockConflict
from citric_mycel_acc.pipeline import CitricAlignmentPipeline

MAX_BODY_BYTES = 4 * 1024 * 1024

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service and SQLite WAL health check"},
    {"method": "GET", "path": "/routes", "summary": "List available diagnostic routes"},
    {"method": "POST", "path": "/citric/broth/align", "summary": "Align broth batch and commit checkpoint"},
    {"method": "GET", "path": "/citric/checkpoints", "summary": "List checkpoints and active tower shards"},
    {"method": "POST", "path": "/citric/shards/retract", "summary": "Retract a late shard and roll back checkpoint"},
    {"method": "POST", "path": "/citric/rules", "summary": "Update spores guard bounds and tail policy"},
)


class CitricHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server holding a shared CitricAlignmentPipeline instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        pipeline: CitricAlignmentPipeline,
    ) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, CitricRequestHandler)


class CitricRequestHandler(BaseHTTPRequestHandler):
    """JSON request handler for citric acid fermentation alignment endpoints."""

    server: CitricHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: HTTPStatus | int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            return {}
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0 or length > MAX_BODY_BYTES:
            raise OverflowError(f"Request body size {length} exceeds limit {MAX_BODY_BYTES}")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON request payload must be an object")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path
        params = parse_qs(parsed.query)

        if route == "/healthz":
            self._send_json(HTTPStatus.OK, self.server.pipeline.health_status())
            return

        if route == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)})
            return

        if route == "/citric/checkpoints":
            raw_limit = params.get("limit", ["20"])[0]
            try:
                limit = max(1, min(200, int(raw_limit)))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid limit parameter"})
                return
            formula = params.get("formula_version", [None])[0]
            checkpoints = [c.to_dict() for c in self.server.pipeline.store.list_checkpoints(limit=limit)]
            shards = [
                s.to_dict()
                for s in self.server.pipeline.store.list_active_shards(formula_version=formula)
            ]
            self._send_json(
                HTTPStatus.OK,
                {
                    "current_rev": self.server.pipeline.store.current_rev(),
                    "checkpoints": checkpoints,
                    "active_shards": shards,
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown GET route: {route}"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path

        try:
            body = self._read_json_body()
        except OverflowError as exc:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
            return
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if route == "/citric/broth/align":
            self._handle_align(body)
            return
        if route == "/citric/shards/retract":
            self._handle_retract(body)
            return
        if route == "/citric/rules":
            self._handle_rules(body)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST route: {route}"})

    def _handle_align(self, body: dict[str, Any]) -> None:
        samples = body.get("samples")
        if not isinstance(samples, list):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Field 'samples' must be a list"})
            return
        batch_id = str(body.get("batch_id") or "api-batch")
        formula = body.get("formula_version")
        microbatch_size = int(body.get("microbatch_size", 8))
        expected_rev = body.get("expected_rev")
        if expected_rev is not None:
            expected_rev = int(expected_rev)
        verify_inv = bool(body.get("verify_invariance", False))

        window: GrowthWindow | None = None
        if "window_start" in body and "window_end" in body:
            try:
                window = GrowthWindow(int(body["window_start"]), int(body["window_end"]))
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

        try:
            result = self.server.pipeline.align_batch(
                records=samples,
                batch_id=batch_id,
                formula_version=str(formula) if formula is not None else None,
                window=window,
                microbatch_size=microbatch_size,
                expected_rev=expected_rev,
                verify_invariance=verify_inv,
            )
        except OptimisticLockConflict as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": str(exc),
                    "expected_rev": exc.expected_rev,
                    "actual_rev": exc.actual_rev,
                },
            )
            return
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.OK, result)

    def _handle_retract(self, body: dict[str, Any]) -> None:
        shard_id = body.get("shard_id")
        batch_id = body.get("batch_id")
        if not shard_id and not batch_id:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Field 'shard_id' (or 'batch_id') is required"})
            return
        reason = str(body.get("reason") or "manual retraction")
        try:
            if shard_id:
                result = self.server.pipeline.retract_shard(str(shard_id), reason=reason)
            else:
                result = self.server.pipeline.retract_batch(str(batch_id), reason=reason)
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            return
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self._send_json(HTTPStatus.OK, result)

    def _handle_rules(self, body: dict[str, Any]) -> None:
        try:
            result = self.server.pipeline.update_guard_rules(body)
        except (ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self._send_json(HTTPStatus.OK, result)


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: str | Path = ":memory:",
) -> CitricHTTPServer:
    pipeline = CitricAlignmentPipeline(db_path=db_path)
    return CitricHTTPServer((host, int(port)), pipeline=pipeline)
