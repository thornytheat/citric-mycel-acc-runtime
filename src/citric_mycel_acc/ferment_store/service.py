"""SQLite WAL checkpoint store with idempotent batch receipts, optimistic locks, and shard rollbacks."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Sequence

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


# Checkpoints produced by a retraction publication carry this batch_id prefix;
# genuine per-batch alignment checkpoints never do.
ROLLBACK_BATCH_PREFIX = "rollback:"
ROLLBACK_CHECKPOINT_SUFFIX = "-rb"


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

    def latest_alignment_checkpoint(self) -> CheckpointSnapshot | None:
        """Return the newest checkpoint produced by a real batch alignment (not a retraction rollback).

        The formula version of this checkpoint is the service's current/active recipe generation:
        retracting an old recipe's shard publishes a rollback checkpoint for that old formula and
        must not move the active recipe pointer on process restart.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM checkpoint_snapshots WHERE batch_id NOT LIKE ? "
                "ORDER BY optimistic_rev DESC LIMIT 1",
                (ROLLBACK_BATCH_PREFIX + "%",),
            ).fetchone()
            return None if row is None else self._row_to_checkpoint(row)

    def latest_checkpoint_for_batch(self, batch_id: str) -> CheckpointSnapshot | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM checkpoint_snapshots WHERE batch_id = ? ORDER BY optimistic_rev DESC LIMIT 1",
                (batch_id,),
            ).fetchone()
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

    def list_active_shard_groups(
        self, formula_version: str | None = None
    ) -> list[tuple[str, list[ShardLedgerEntry]]]:
        """Return ACTIVE ledger shards grouped by originating batch in original commit order.

        Ordering follows the optimistic revision of the alignment checkpoint that registered each
        batch (``rowid`` is the fallback for rows written outside the pipeline). All tower shards
        of one batch stay in a single group so replay issues exactly one optimizer commit per
        historical batch, matching the incremental ``align_batch`` trajectory.
        """
        with self._lock:
            sql = (
                "SELECT l.*, COALESCE((SELECT MIN(c.optimistic_rev) FROM checkpoint_snapshots c "
                "WHERE c.batch_id = l.batch_id), l.rowid) AS batch_seq "
                "FROM shard_ledger l WHERE l.status = 'ACTIVE' "
            )
            params: list[object] = []
            if formula_version is not None:
                sql += "AND l.formula_version = ? "
                params.append(formula_version)
            sql += "ORDER BY batch_seq ASC, l.rowid ASC"
            rows = self._conn.execute(sql, tuple(params)).fetchall()

        groups: dict[str, list[ShardLedgerEntry]] = {}
        order: list[str] = []
        for row in rows:
            entry = self._row_to_shard(row)
            if entry.batch_id not in groups:
                groups[entry.batch_id] = []
                order.append(entry.batch_id)
            groups[entry.batch_id].append(entry)
        return [(batch_id, groups[batch_id]) for batch_id in order]

    def ledger_summary(self) -> dict[str, Any]:
        """Accounting view of the ledger: only ACTIVE shards enter the new workshop ledger."""
        with self._lock:
            status_rows = self._conn.execute(
                "SELECT status, formula_version, COUNT(*) AS shard_count, COALESCE(SUM(valid_count), 0) AS valid_count "
                "FROM shard_ledger GROUP BY status, formula_version"
            ).fetchall()
            weight_rows = self._conn.execute(
                "SELECT status, formula_version, total_weight FROM shard_ledger"
            ).fetchall()

        active_weight = Decimal(0)
        retracted_weight = Decimal(0)
        by_formula: dict[str, dict[str, Any]] = {}
        for row in status_rows:
            formula = str(row["formula_version"])
            slot = by_formula.setdefault(
                formula,
                {"active_shards": 0, "retracted_shards": 0, "active_valid_samples": 0,
                 "retracted_valid_samples": 0, "active_total_weight": "0", "retracted_total_weight": "0"},
            )
            if row["status"] == "ACTIVE":
                slot["active_shards"] = int(row["shard_count"])
                slot["active_valid_samples"] = int(row["valid_count"])
            else:
                slot["retracted_shards"] = int(row["shard_count"])
                slot["retracted_valid_samples"] = int(row["valid_count"])
        for row in weight_rows:
            weight = Decimal(str(row["total_weight"]))
            formula = str(row["formula_version"])
            slot = by_formula.setdefault(
                formula,
                {"active_shards": 0, "retracted_shards": 0, "active_valid_samples": 0,
                 "retracted_valid_samples": 0, "active_total_weight": "0", "retracted_total_weight": "0"},
            )
            if row["status"] == "ACTIVE":
                active_weight += weight
                slot["active_total_weight"] = str(Decimal(slot["active_total_weight"]) + weight)
            else:
                retracted_weight += weight
                slot["retracted_total_weight"] = str(Decimal(slot["retracted_total_weight"]) + weight)
        active_shards = sum(item["active_shards"] for item in by_formula.values())
        retracted_shards = sum(item["retracted_shards"] for item in by_formula.values())
        active_valid = sum(item["active_valid_samples"] for item in by_formula.values())
        retracted_valid = sum(item["retracted_valid_samples"] for item in by_formula.values())
        return {
            "active_shards": active_shards,
            "retracted_shards": retracted_shards,
            "active_valid_samples": active_valid,
            "retracted_valid_samples": retracted_valid,
            "active_total_weight": str(active_weight),
            "retracted_total_weight": str(retracted_weight),
            "by_formula": by_formula,
        }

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
        entries, snapshot = self.retract_ledger_shards(
            [shard_id], reason, rebuilt_state=rebuilt_state, guard_rule_version=guard_rule_version
        )
        return entries[0], snapshot

    def retract_ledger_shards(
        self,
        shard_ids: Sequence[str],
        reason: str,
        rebuilt_state: BiomassModelState | None = None,
        guard_rule_version: str = "guard-v1",
        publication_batch_id: str | None = None,
        note: str | None = None,
    ) -> tuple[tuple[ShardLedgerEntry, ...], CheckpointSnapshot | None]:
        """Atomically mark one or more ledger shards RETRACTED and publish one rollback checkpoint.

        The ledger status flip and the checkpoint insert share a single ``BEGIN IMMEDIATE``
        transaction, so readers never observe a ledger whose valid set differs from the set
        embedded in the published checkpoint.
        """
        ids = tuple(dict.fromkeys(str(sid) for sid in shard_ids))
        if not ids:
            raise ValueError("retract_ledger_shards requires at least one shard_id")
        now = _utc_now()
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                found_rows = self._conn.execute(
                    f"SELECT shard_id FROM shard_ledger WHERE shard_id IN ({placeholders})", ids
                ).fetchall()
                found_ids = {str(r["shard_id"]) for r in found_rows}
                missing = [sid for sid in ids if sid not in found_ids]
                if missing:
                    raise KeyError(f"Shard not found in ledger: {missing[0]}")
                self._conn.execute(
                    f"UPDATE shard_ledger SET status = 'RETRACTED', retract_reason = ?, updated_at = ? "
                    f"WHERE shard_id IN ({placeholders})",
                    (reason, now, *ids),
                )
                updated_rows = self._conn.execute(
                    f"SELECT * FROM shard_ledger WHERE shard_id IN ({placeholders}) ORDER BY shard_id ASC", ids
                ).fetchall()
                updated_entries = tuple(self._row_to_shard(row) for row in updated_rows)

                rollback_snapshot: CheckpointSnapshot | None = None
                if rebuilt_state is not None:
                    rev_row = self._conn.execute("SELECT COALESCE(MAX(optimistic_rev), 0) AS rev FROM checkpoint_snapshots").fetchone()
                    new_rev = (int(rev_row["rev"]) if rev_row else 0) + 1
                    ckpt_batch_id = publication_batch_id or f"{ROLLBACK_BATCH_PREFIX}{ids[0]}"
                    ckpt_note = note or f"retracted {','.join(ids)}: {reason}"
                    rollback_snapshot = self._insert_checkpoint_tx(
                        new_rev, f"ckpt-{rebuilt_state.formula_version}-r{new_rev:04d}{ROLLBACK_CHECKPOINT_SUFFIX}",
                        ckpt_batch_id,
                        rebuilt_state, guard_rule_version, ckpt_note, now,
                    )
                self._conn.execute("COMMIT;")
                return updated_entries, rollback_snapshot
            except Exception:
                self._safe_rollback()
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()
