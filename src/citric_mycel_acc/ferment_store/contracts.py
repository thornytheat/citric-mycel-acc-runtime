"""Public data contracts for SQLite WAL checkpoint persistence and shard rollback ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from citric_mycel_acc.biomass_step.contracts import BiomassModelState


class OptimisticLockConflict(RuntimeError):
    """Raised when a checkpoint commit supplies a stale optimistic_rev."""

    def __init__(self, expected_rev: int, actual_rev: int) -> None:
        super().__init__(f"Checkpoint optimistic lock conflict: expected_rev={expected_rev}, actual_rev={actual_rev}")
        self.expected_rev = expected_rev
        self.actual_rev = actual_rev


@dataclass(frozen=True)
class BatchReceipt:
    """Idempotent deduplication receipt for an ingested fermentation batch."""

    batch_fingerprint: str
    batch_id: str
    formula_version: str
    checkpoint_rev: int
    valid_count: int
    replayed: bool
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_fingerprint": self.batch_fingerprint, "batch_id": self.batch_id,
            "formula_version": self.formula_version, "checkpoint_rev": self.checkpoint_rev,
            "valid_count": self.valid_count, "replayed": self.replayed, "created_at": self.created_at,
        }


@dataclass(frozen=True)
class CheckpointSnapshot:
    """Persisted batch-invariant model checkpoint with optimistic concurrency revision."""

    checkpoint_id: str
    formula_version: str
    optimistic_rev: int
    batch_id: str
    model_state: BiomassModelState
    active_shard_ids: tuple[str, ...]
    guard_rule_version: str
    created_at: str
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id, "formula_version": self.formula_version,
            "optimistic_rev": self.optimistic_rev, "batch_id": self.batch_id,
            "model_state": self.model_state.to_dict(), "active_shard_ids": list(self.active_shard_ids),
            "guard_rule_version": self.guard_rule_version, "created_at": self.created_at, "note": self.note,
        }


@dataclass(frozen=True)
class ShardLedgerEntry:
    """Tracked tower shard record supporting retraction and checkpoint rollback."""

    shard_id: str
    batch_id: str
    formula_version: str
    status: str
    valid_count: int
    total_weight: str
    shard_payload: dict[str, Any]
    retract_reason: str | None
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id, "batch_id": self.batch_id, "formula_version": self.formula_version,
            "status": self.status, "valid_count": self.valid_count, "total_weight": self.total_weight,
            "retract_reason": self.retract_reason, "updated_at": self.updated_at,
        }
