"""Unit tests for ferment_store: SQLite WAL mode, idempotent receipts, optimistic locks, and shard rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from citric_mycel_acc.aerator_agg import AeratorAggService
from citric_mycel_acc.biomass_step import BiomassModelState
from citric_mycel_acc.ferment_store import FermentStoreService, OptimisticLockConflict
from citric_mycel_acc.spores_guard import GuardSummary
from citric_mycel_acc.sugar_rescale import ScaledBrothSample


def _dummy_guard() -> GuardSummary:
    return GuardSummary(
        rule_version="guard-v1",
        total_evaluated=2,
        passed_count=2,
        tail_preserved_count=0,
        downweighted_count=0,
        rejected_count=0,
        verdicts=(),
        adjusted_weights=(1.0, 1.0),
    )


def _dummy_shard(shard_id: str, tank: str, y: float, formula: str = "citric-f2026.1"):
    agg = AeratorAggService()
    sample = ScaledBrothSample(
        canonical_key=(tank, 1000, 1),
        tank_id=tank,
        harvest_ts=1000,
        sample_seq=1,
        formula_version=formula,
        features=(0.5, -0.2, 0.3, 0.1, -0.1),
        missing_mask=(False,) * 5,
        target_biomass=y,
        effective_weight=1.0,
        is_valid=True,
        recipe_version="scaler-v1",
    )
    return agg.reduce_samples([sample], shard_id=shard_id, formula_version=formula)


class TestFermentStore(unittest.TestCase):
    def test_file_backed_sqlite_enables_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ferment.sqlite3"
            store = FermentStoreService(db_path=db_path)
            try:
                self.assertEqual(store.journal_mode().lower(), "wal")
                self.assertEqual(store.current_rev(), 0)
            finally:
                store.close()

    def test_idempotent_receipt_and_optimistic_lock_conflict(self) -> None:
        store = FermentStoreService(":memory:")
        try:
            state1 = BiomassModelState("citric-f2026.1", (0.2, 0.1, 0.0, 0.0, 0.0), 10.0, (0.1,) * 5, 0.5, 1)
            sh1 = _dummy_shard("b1:TANK-A01", "TANK-A01", 20.0)
            r1, c1 = store.commit_batch_checkpoint(
                batch_id="b1",
                batch_fingerprint="fp-batch-1",
                model_state=state1,
                shards=[sh1],
                guard_summary=_dummy_guard(),
                expected_rev=0,
            )
            self.assertFalse(r1.replayed)
            self.assertEqual(c1.optimistic_rev, 1)

            # Replaying same fingerprint must return existing checkpoint without incrementing rev
            r_dup, c_dup = store.commit_batch_checkpoint(
                batch_id="b1-retry",
                batch_fingerprint="fp-batch-1",
                model_state=state1,
                shards=[sh1],
                guard_summary=_dummy_guard(),
                expected_rev=0,
            )
            self.assertTrue(r_dup.replayed)
            self.assertEqual(c_dup.optimistic_rev, 1)
            self.assertEqual(store.current_rev(), 1)

            # New batch with stale expected_rev=0 must raise OptimisticLockConflict
            sh2 = _dummy_shard("b2:TANK-A02", "TANK-A02", 24.0)
            with self.assertRaises(OptimisticLockConflict) as ctx:
                store.commit_batch_checkpoint(
                    batch_id="b2",
                    batch_fingerprint="fp-batch-2",
                    model_state=state1,
                    shards=[sh2],
                    guard_summary=_dummy_guard(),
                    expected_rev=0,
                )
            self.assertEqual(ctx.exception.expected_rev, 0)
            self.assertEqual(ctx.exception.actual_rev, 1)
        finally:
            store.close()

    def test_late_shard_retraction_rolls_back_checkpoint(self) -> None:
        store = FermentStoreService(":memory:")
        try:
            s1 = BiomassModelState("citric-f2026.1", (0.4, 0.2, 0.1, 0.0, 0.0), 15.0, (0.0,) * 5, 0.0, 1)
            sh_a = _dummy_shard("b1:TANK-A01", "TANK-A01", 21.0)
            sh_b = _dummy_shard("b1:TANK-B01", "TANK-B01", 29.0)
            store.commit_batch_checkpoint("b1", "fp-1", s1, [sh_a, sh_b], _dummy_guard(), expected_rev=0)
            self.assertEqual(len(store.list_active_shards()), 2)

            rebuilt = BiomassModelState("citric-f2026.1", (0.2, 0.1, 0.05, 0.0, 0.0), 12.0, (0.0,) * 5, 0.0, 1)
            entry, rb_ckpt = store.retract_shard(
                "b1:TANK-B01",
                reason="late lab contamination flag",
                rebuilt_state=rebuilt,
            )
            self.assertEqual(entry.status, "RETRACTED")
            self.assertEqual(entry.retract_reason, "late lab contamination flag")
            self.assertIsNotNone(rb_ckpt)
            assert rb_ckpt is not None
            self.assertEqual(rb_ckpt.optimistic_rev, 2)
            self.assertEqual(rb_ckpt.active_shard_ids, ("b1:TANK-A01",))
            self.assertEqual(len(store.list_active_shards()), 1)
        finally:
            store.close()

    def test_retract_unknown_shard_raises_key_error(self) -> None:
        store = FermentStoreService(":memory:")
        try:
            with self.assertRaises(KeyError):
                store.retract_shard("missing-shard", reason="invalid")
        finally:
            store.close()

    def test_checkpoint_listing_and_formula_filtering(self) -> None:
        store = FermentStoreService(":memory:")
        try:
            s1 = BiomassModelState("citric-f2026.1", (0.1,) * 5, 8.0, (0.0,) * 5, 0.0, 1)
            s2 = BiomassModelState("citric-f2026.2", (0.3,) * 5, 11.0, (0.0,) * 5, 0.0, 1)
            store.commit_batch_checkpoint("b1", "fp-a", s1, [_dummy_shard("s1", "T1", 18.0, "citric-f2026.1")], _dummy_guard(), expected_rev=0)
            store.commit_batch_checkpoint("b2", "fp-b", s2, [_dummy_shard("s2", "T2", 22.0, "citric-f2026.2")], _dummy_guard(), expected_rev=1)

            all_ckpts = store.list_checkpoints(limit=10)
            self.assertEqual([c.optimistic_rev for c in all_ckpts], [2, 1])
            latest_f1 = store.latest_checkpoint(formula_version="citric-f2026.1")
            self.assertIsNotNone(latest_f1)
            assert latest_f1 is not None
            self.assertEqual(latest_f1.optimistic_rev, 1)
            self.assertEqual(len(store.list_active_shards(formula_version="citric-f2026.2")), 1)
        finally:
            store.close()

    def test_find_receipt_returns_none_for_unseen_fingerprint(self) -> None:
        store = FermentStoreService(":memory:")
        try:
            self.assertIsNone(store.find_receipt("nonexistent-fp"))
            self.assertIsNone(store.latest_checkpoint())
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
