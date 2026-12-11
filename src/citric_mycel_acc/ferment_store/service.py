"""SQLite WAL checkpoint store with idempotent batch receipts, optimistic locks, and shard rollbacks."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Sequence

from citric_mycel_acc.aerator_agg.contracts import TowerMomentShard
from citric_mycel_acc.biomass_step.contracts import BiomassModelState
from citric_mycel_acc.ferment_store.contracts import (
    BatchReceipt,
    CheckpointSnapshot,
    OptimisticLockConflict,
    ShardLedgerEntry,
)
from citric_mycel_acc.spores_guard.contracts import GuardSummary


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS formula_versions ("
    "formula_version TEXT PRIMARY KEY, description TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS checkpoint_snapshots ("
    "optimistic_rev INTEGER PRIMARY KEY, checkpoint_id TEXT NOT NULL UNIQUE, formula_version TEXT NOT NULL, "
    "batch_id TEXT NOT NULL, model_state_json TEXT NOT NULL, active_shards_json TEXT NOT NULL, "
    "guard_rule_version TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, "
    "FOREIGN KEY (formula_version) REFERENCES formula_versions(formula_version));"
    "CREATE TABLE IF NOT EXISTS batch_receipts ("
    "batch_fingerprint TEXT PRIMARY KEY, batch_id TEXT NOT NULL, formula_version TEXT NOT NULL, "
    "checkpoint_rev INTEGER NOT NULL, valid_count INTEGER NOT NULL, created_at TEXT NOT NULL, "
    "FOREIGN KEY (formula_version) REFERENCES formula_versions(formula_version), "
    "FOREIGN KEY (checkpoint_rev) REFERENCES checkpoint_snapshots(optimistic_rev));"
    "CREATE TABLE IF NOT EXISTS shard_ledger ("
    "shard_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, formula_version TEXT NOT NULL, "
    "status TEXT NOT NULL, valid_count INTEGER NOT NULL, total_weight TEXT NOT NULL, "
    "shard_payload_json TEXT NOT NULL, retract_reason TEXT, updated_at TEXT NOT NULL, "
    "FOREIGN KEY (formula_version) REFERENCES formula_versions(formula_version));"
)


class FermentStoreService:
    """Thread-safe SQLite WAL persistence engine for checkpoints and shard rollbacks."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA busy_timeout = 5000;")
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)

    def _safe_rollback(self) -> None:
        if self._conn.in_transaction:
            self._conn.execute("ROLLBACK;")

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]) if row else ""

    def register_formula_version(self, formula_version: str, description: str = "") -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO formula_versions (formula_version, description, created_at) VALUES (?, ?, ?)",
                (formula_version, description, _utc_now()),
            )

    def _row_to_checkpoint(self, row: sqlite3.Row) -> CheckpointSnapshot:
        return CheckpointSnapshot(
            str(row["checkpoint_id"]), str(row["formula_version"]), int(row["optimistic_rev"]),
            str(row["batch_id"]), BiomassModelState.from_dict(json.loads(row["model_state_json"])),
            tuple(json.loads(row["active_shards_json"])), str(row["guard_rule_version"]),
            str(row["created_at"]), str(row["note"]),
        )

    def _row_to_shard(self, row: sqlite3.Row) -> ShardLedgerEntry:
        return ShardLedgerEntry(
            str(row["shard_id"]), str(row["batch_id"]), str(row["formula_version"]),
            str(row["status"]), int(row["valid_count"]), str(row["total_weight"]),
            json.loads(row["shard_payload_json"]), row["retract_reason"], str(row["updated_at"]),
        )

    def _active_shard_ids_tx(self, formula_version: str) -> tuple[str, ...]:
        rows = self._conn.execute(
            "SELECT shard_id FROM shard_ledger WHERE status = 'ACTIVE' AND formula_version = ? ORDER BY shard_id ASC",
            (formula_version,),
        ).fetchall()
        return tuple(str(r["shard_id"]) for r in rows)

    def _insert_checkpoint_tx(
        self,
        new_rev: int,
        ckpt_id: str,
        batch_id: str,
        model_state: BiomassModelState,
        guard_rule_version: str,
        note: str,
        now: str,
    ) -> CheckpointSnapshot:
        active_ids = self._active_shard_ids_tx(model_state.formula_version)
        self._conn.execute(
            "INSERT INTO checkpoint_snapshots (optimistic_rev, checkpoint_id, formula_version, batch_id, "
            "model_state_json, active_shards_json, guard_rule_version, note, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (new_rev, ckpt_id, model_state.formula_version, batch_id, json.dumps(model_state.to_dict(), sort_keys=True),
             json.dumps(list(active_ids)), guard_rule_version, note, now),
        )
        return CheckpointSnapshot(ckpt_id, model_state.formula_version, new_rev, batch_id, model_state, active_ids, guard_rule_version, now, note)

    def current_rev(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(MAX(optimistic_rev), 0) AS rev FROM checkpoint_snapshots").fetchone()
            return int(row["rev"]) if row else 0

    def find_receipt(self, batch_fingerprint: str) -> BatchReceipt | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_fingerprint = ?", (batch_fingerprint,)).fetchone()
            if row is None:
                return None
            return BatchReceipt(
                str(row["batch_fingerprint"]), str(row["batch_id"]), str(row["formula_version"]),
                int(row["checkpoint_rev"]), int(row["valid_count"]), True, str(row["created_at"]),
            )

    def get_checkpoint_by_rev(self, optimistic_rev: int) -> CheckpointSnapshot | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM checkpoint_snapshots WHERE optimistic_rev = ?", (optimistic_rev,)).fetchone()
            return None if row is None else self._row_to_checkpoint(row)

    def latest_checkpoint(self, formula_version: str | None = None) -> CheckpointSnapshot | None:
        with self._lock:
            sql = "SELECT * FROM checkpoint_snapshots "
            params: tuple[object, ...] = ()
            if formula_version is not None:
                sql += "WHERE formula_version = ? "
                params = (formula_version,)
            row = self._conn.execute(sql + "ORDER BY optimistic_rev DESC LIMIT 1", params).fetchone()
            return None if row is None else self._row_to_checkpoint(row)

    def list_checkpoints(self, limit: int = 20) -> list[CheckpointSnapshot]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM checkpoint_snapshots ORDER BY optimistic_rev DESC LIMIT ?", (int(limit),)).fetchall()
            return [self._row_to_checkpoint(r) for r in rows]

    def list_active_shards(self, formula_version: str | None = None) -> list[ShardLedgerEntry]:
        with self._lock:
            sql = "SELECT * FROM shard_ledger WHERE status = 'ACTIVE' "
            params: tuple[object, ...] = ()
            if formula_version is not None:
                sql += "AND formula_version = ? "
                params = (formula_version,)
            rows = self._conn.execute(sql + "ORDER BY shard_id ASC", params).fetchall()
            return [self._row_to_shard(r) for r in rows]

    def get_shard(self, shard_id: str) -> ShardLedgerEntry | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM shard_ledger WHERE shard_id = ?", (shard_id,)).fetchone()
            return None if row is None else self._row_to_shard(row)

    def commit_batch_checkpoint(
        self,
        batch_id: str,
        batch_fingerprint: str,
        model_state: BiomassModelState,
        shards: Sequence[TowerMomentShard],
        guard_summary: GuardSummary,
        expected_rev: int | None = None,
        note: str = "",
    ) -> tuple[BatchReceipt, CheckpointSnapshot]:
        now = _utc_now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_fingerprint = ?", (batch_fingerprint,)).fetchone()
                if existing is not None:
                    ckpt_row = self._conn.execute(
                        "SELECT * FROM checkpoint_snapshots WHERE optimistic_rev = ?", (int(existing["checkpoint_rev"]),)
                    ).fetchone()
                    self._conn.execute("COMMIT;")
                    receipt = BatchReceipt(
                        str(existing["batch_fingerprint"]), str(existing["batch_id"]), str(existing["formula_version"]),
                        int(existing["checkpoint_rev"]), int(existing["valid_count"]), True, str(existing["created_at"]),
                    )
                    return receipt, self._row_to_checkpoint(ckpt_row)

                rev_row = self._conn.execute("SELECT COALESCE(MAX(optimistic_rev), 0) AS rev FROM checkpoint_snapshots").fetchone()
                actual_rev = int(rev_row["rev"]) if rev_row else 0
                if expected_rev is not None and expected_rev != actual_rev:
                    raise OptimisticLockConflict(expected_rev=expected_rev, actual_rev=actual_rev)

                self._conn.execute(
                    "INSERT OR IGNORE INTO formula_versions (formula_version, description, created_at) VALUES (?, ?, ?)",
                    (model_state.formula_version, f"auto-registered via {batch_id}", now),
                )
                for shard in shards:
                    if not shard.is_empty():
                        self._conn.execute(
                            "INSERT OR REPLACE INTO shard_ledger (shard_id, batch_id, formula_version, status, valid_count, "
                            "total_weight, shard_payload_json, retract_reason, updated_at) VALUES (?, ?, ?, 'ACTIVE', ?, ?, ?, NULL, ?)",
                            (shard.shard_id, batch_id, shard.formula_version, shard.valid_count, shard.total_weight, json.dumps(shard.to_dict(), sort_keys=True), now),
                        )

                new_rev = actual_rev + 1
                snapshot = self._insert_checkpoint_tx(
                    new_rev, f"ckpt-{model_state.formula_version}-r{new_rev:04d}", batch_id,
                    model_state, guard_summary.rule_version, note, now,
                )
                valid_total = sum(s.valid_count for s in shards if not s.is_empty())
                self._conn.execute(
                    "INSERT INTO batch_receipts (batch_fingerprint, batch_id, formula_version, checkpoint_rev, valid_count, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (batch_fingerprint, batch_id, model_state.formula_version, new_rev, valid_total, now),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._safe_rollback()
                raise
        return BatchReceipt(batch_fingerprint, batch_id, model_state.formula_version, new_rev, valid_total, False, now), snapshot

    def retract_shard(
        self,
        shard_id: str,
        reason: str,
        rebuilt_state: BiomassModelState | None = None,
        guard_rule_version: str = "guard-v1",
    ) -> tuple[ShardLedgerEntry, CheckpointSnapshot | None]:
        now = _utc_now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                if self._conn.execute("SELECT 1 FROM shard_ledger WHERE shard_id = ?", (shard_id,)).fetchone() is None:
                    raise KeyError(f"Shard not found in ledger: {shard_id}")
                self._conn.execute(
                    "UPDATE shard_ledger SET status = 'RETRACTED', retract_reason = ?, updated_at = ? WHERE shard_id = ?",
                    (reason, now, shard_id),
                )
                updated_entry = self._row_to_shard(
                    self._conn.execute("SELECT * FROM shard_ledger WHERE shard_id = ?", (shard_id,)).fetchone()
                )
                rollback_snapshot: CheckpointSnapshot | None = None
                if rebuilt_state is not None:
                    rev_row = self._conn.execute("SELECT COALESCE(MAX(optimistic_rev), 0) AS rev FROM checkpoint_snapshots").fetchone()
                    new_rev = (int(rev_row["rev"]) if rev_row else 0) + 1
                    rollback_snapshot = self._insert_checkpoint_tx(
                        new_rev, f"ckpt-{rebuilt_state.formula_version}-r{new_rev:04d}-rb", f"rollback:{shard_id}",
                        rebuilt_state, guard_rule_version, f"retracted {shard_id}: {reason}", now,
                    )
                self._conn.execute("COMMIT;")
                return updated_entry, rollback_snapshot
            except Exception:
                self._safe_rollback()
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()
