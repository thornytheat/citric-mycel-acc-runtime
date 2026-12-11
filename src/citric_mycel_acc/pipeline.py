"""Top-level orchestration pipeline wiring all seven citric acid fermentation subpackages."""

from __future__ import annotations

import json
from pathlib import Path
import random
import threading
from typing import Any, Mapping, Sequence

from citric_mycel_acc.aerator_agg import AeratorAggService, TowerMomentShard
from citric_mycel_acc.biomass_step import BiomassModelState, BiomassStepService, OptimizerConfig
from citric_mycel_acc.broth_capture import BrothCaptureService, BrothSample, GrowthWindow
from citric_mycel_acc.ferment_store import FermentStoreService, OptimisticLockConflict
from citric_mycel_acc.spores_guard import GuardPolicy, SporesGuardService
from citric_mycel_acc.sugar_rescale import ScalerRecipe, SugarRescaleService
from citric_mycel_acc.yield_reconcile import YieldReconcileService


def _default_config_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "config"


def generate_synthetic_broth(
    num_samples: int = 48,
    seed: int = 202611,
    formula_version: str = "citric-f2026.1",
    base_ts: int = 10_000,
    include_anomalies: bool = False,
) -> list[dict[str, Any]]:
    """Generate deterministic citric acid fed-batch fermentation telemetry records."""
    rng = random.Random(seed)
    tanks = ("TANK-A01", "TANK-A02", "TANK-B01", "TANK-B02")
    records: list[dict[str, Any]] = []
    for idx in range(num_samples):
        sugar = rng.uniform(55.0, 175.0)
        aeration = rng.uniform(0.55, 1.45)
        agitation = rng.uniform(1.2, 4.2)
        o2 = rng.uniform(22.0, 62.0)
        ph = rng.uniform(2.4, 4.1)
        biomass = max(4.0, min(68.0, 6.5 + 0.085 * sugar + 4.2 * aeration + 1.65 * agitation + 0.12 * o2 - 1.15 * ph + rng.uniform(-0.35, 0.35)))
        records.append({
            "tank_id": tanks[idx % len(tanks)], "harvest_ts": base_ts + idx * 900, "sample_seq": idx + 1,
            "formula_version": formula_version, "residual_sugar_g_l": round(sugar, 4),
            "aeration_vvm": round(aeration, 4), "agitation_kw_m3": round(agitation, 4),
            "dissolved_o2_pct": round(o2, 4), "broth_ph": round(ph, 4),
            "dry_biomass_g_l": round(biomass, 4), "sample_weight": round(rng.uniform(0.8, 1.4), 4), "is_padding": False,
        })

    if include_anomalies and num_samples >= 8:
        records.extend([
            {"tank_id": "TANK-A01", "harvest_ts": base_ts + 3600, "sample_seq": 9001, "formula_version": formula_version,
             "residual_sugar_g_l": 265.0, "aeration_vvm": 1.65, "agitation_kw_m3": 3.4, "dissolved_o2_pct": 34.0,
             "broth_ph": 2.9, "dry_biomass_g_l": 41.5, "sample_weight": 1.1, "is_padding": False},
            {"tank_id": "TANK-B02", "harvest_ts": base_ts + 4500, "sample_seq": 9002, "formula_version": formula_version,
             "residual_sugar_g_l": 240.0, "aeration_vvm": 0.65, "agitation_kw_m3": 1.1, "dissolved_o2_pct": 3.2,
             "broth_ph": 1.75, "dry_biomass_g_l": 5.1, "sample_weight": 1.0, "is_padding": False},
            {"tank_id": "__PAD__", "harvest_ts": base_ts + 5000, "sample_seq": 9003, "formula_version": formula_version,
             "residual_sugar_g_l": 0.0, "aeration_vvm": 0.0, "agitation_kw_m3": 0.0, "dissolved_o2_pct": 0.0,
             "broth_ph": 0.0, "dry_biomass_g_l": 0.0, "sample_weight": 0.0, "is_padding": True},
        ])
    return records


class CitricAlignmentPipeline:
    """End-to-end orchestrator for citric acid mycelial dry-weight alignment and checkpointing."""

    def __init__(self, db_path: str | Path = ":memory:", config_dir: str | Path | None = None) -> None:
        cfg_root = Path(config_dir) if config_dir is not None else _default_config_dir()
        broth_cfg = self._load_json_if_exists(cfg_root / "broth_spec.json")
        guard_cfg = self._load_json_if_exists(cfg_root / "aeration_limits.json")

        self._default_formula = str(broth_cfg.get("formula_version", "citric-f2026.1"))
        self._precision = int(broth_cfg.get("precision_digits", 50))
        self._opt_config = OptimizerConfig(
            float(broth_cfg.get("learning_rate", 0.08)), float(broth_cfg.get("ridge_lambda", 0.01)),
            float(broth_cfg.get("momentum_beta", 0.65)), float(broth_cfg.get("grad_clip_norm", 12.0)), self._precision,
        )
        sentinels = tuple(float(s) for s in broth_cfg.get("missing_sentinels", (-999.0, -9999.0, -1e9)))
        self._capture = BrothCaptureService(default_formula=self._default_formula)
        self._rescale = SugarRescaleService(sentinels=sentinels, precision_digits=self._precision)
        self._agg = AeratorAggService(precision_digits=self._precision)
        self._guard = SporesGuardService(GuardPolicy.from_dict(guard_cfg) if guard_cfg else GuardPolicy.default_policy(), sentinels)
        self._store = FermentStoreService(db_path=db_path)
        self._reconcile = YieldReconcileService(precision_digits=self._precision)
        self._lock = threading.RLock()

        # The active recipe generation is the formula of the newest genuine alignment
        # checkpoint. A retraction of an older recipe's shard publishes a rollback
        # checkpoint tagged with that old formula; it must not become the boot state or
        # move the live recipe pointer after a restart.
        latest_alignment = self._store.latest_alignment_checkpoint()
        boot_formula = latest_alignment.formula_version if latest_alignment is not None else self._default_formula
        latest = self._store.latest_checkpoint(formula_version=boot_formula)
        initial_state = latest.model_state if latest is not None else BiomassModelState.initial(boot_formula, 5)
        self._stepper = BiomassStepService(initial_state.formula_version, len(initial_state.weights), self._opt_config, initial_state)
        self._recipes: dict[str, ScalerRecipe] = {}

    def _rebuild_formula_state(
        self,
        formula_version: str,
        exclude_shard_id: str | Sequence[str] | None = None,
    ) -> tuple[BiomassModelState, int]:
        """Replay every still-active ledger batch of one formula in commit order.

        Each originating batch is replayed as a single optimizer commit over all of its
        active tower shards, exactly mirroring one ``align_batch`` call. The result is the
        state a pipeline would have reached if the retracted shard(s)/batch had never been
        entered. Returns ``(rebuilt_state, replayed_batch_count)``.
        """
        if exclude_shard_id is None:
            excluded: frozenset[str] = frozenset()
        elif isinstance(exclude_shard_id, str):
            excluded = frozenset((exclude_shard_id,))
        else:
            excluded = frozenset(exclude_shard_id)
        groups = self._store.list_active_shard_groups(formula_version=formula_version)
        dim = len(self._stepper.state.weights)
        for _batch_id, entries in groups:
            for entry in entries:
                dim = int(entry.shard_payload.get("feature_dim", dim))
                break
            break
        # Preserve the recipe-generation switch counter recorded by the formula's
        # most recent checkpoint; optimizer math itself starts from zero weights/momentum
        # because a formula generation always begins with a hard reset.
        seed_switches = 0
        latest_for_formula = self._store.latest_checkpoint(formula_version=formula_version)
        if latest_for_formula is not None:
            seed_switches = int(latest_for_formula.model_state.version_switches)
        zero_weights = tuple(0.0 for _ in range(dim))
        seed_state = BiomassModelState(
            formula_version, zero_weights, 0.0, zero_weights, 0.0, 0, seed_switches
        )
        rebuilder = BiomassStepService(formula_version, dim, self._opt_config, seed_state)
        replayed_batches = 0
        for batch_id, entries in groups:
            batch_shards: list[TowerMomentShard] = []
            for entry in entries:
                if entry.shard_id in excluded:
                    continue
                shard = TowerMomentShard.from_dict(entry.shard_payload)
                if not shard.is_empty():
                    batch_shards.append(shard)
            if not batch_shards:
                continue
            for shard in batch_shards:
                rebuilder.accumulate_shard(shard)
            rebuilder.commit_step(expected_formula_version=formula_version)
            replayed_batches += 1
        return rebuilder.state, replayed_batches

    @staticmethod
    def _load_json_if_exists(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    @property
    def store(self) -> FermentStoreService:
        return self._store

    @property
    def guard(self) -> SporesGuardService:
        return self._guard

    @property
    def stepper(self) -> BiomassStepService:
        return self._stepper

    def health_status(self) -> dict[str, Any]:
        with self._lock:
            latest = self._store.latest_checkpoint()
            return {
                "status": "ok", "formula_version": self._stepper.state.formula_version,
                "checkpoint_rev": self._store.current_rev(), "active_shards": len(self._store.list_active_shards()),
                "guard_rule_version": self._guard.policy.rule_version, "journal_mode": self._store.journal_mode(),
                "latest_checkpoint_id": latest.checkpoint_id if latest else None,
            }

    def align_batch(
        self,
        records: Sequence[Mapping[str, Any] | BrothSample],
        batch_id: str,
        formula_version: str | None = None,
        window: GrowthWindow | None = None,
        microbatch_size: int = 8,
        expected_rev: int | None = None,
        verify_invariance: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            active_formula = formula_version or self._default_formula
            capture = self._capture.ingest_raw(records, window=window, default_formula=active_formula)
            fingerprint = self._capture.compute_batch_fingerprint(capture.slots, active_formula)

            existing = self._store.find_receipt(fingerprint)
            if existing is not None:
                ckpt = self._store.get_checkpoint_by_rev(existing.checkpoint_rev)
                return {
                    "receipt": existing.to_dict(), "checkpoint": ckpt.to_dict() if ckpt else None, "replayed": True,
                    "capture": {"total_received": capture.total_received, "valid_count": capture.valid_count,
                                "trimmed_out_count": capture.trimmed_out_count, "masked_count": capture.masked_count},
                }

            if expected_rev is not None and expected_rev != self._store.current_rev():
                raise OptimisticLockConflict(expected_rev=expected_rev, actual_rev=self._store.current_rev())

            guard_summary = self._guard.evaluate_batch(capture.slots)
            recipe = self._recipes.get(active_formula)
            if recipe is None:
                recipe = self._rescale.fit_recipe(capture.slots, active_formula, f"scaler-{active_formula}")
                self._recipes[active_formula] = recipe

            scaled = self._rescale.transform_slots(capture.slots, recipe=recipe, weight_overrides=guard_summary.adjusted_weights)
            by_tower: dict[str, list[Any]] = {}
            for item in scaled:
                if item.is_valid and item.effective_weight > 0.0:
                    by_tower.setdefault(item.tank_id, []).append(item)
            tower_shards = [
                self._agg.reduce_samples(by_tower[tid], f"{batch_id}:{tid}", active_formula)
                for tid in sorted(by_tower)
            ]

            pre_state = self._stepper.state
            reset_triggered = self._stepper.ensure_formula_version(active_formula)
            if reset_triggered:
                pre_state = self._stepper.state

            step_chunk = max(1, int(microbatch_size))
            for idx in range(0, len(scaled), step_chunk):
                self._stepper.accumulate_samples(scaled[idx : idx + step_chunk], formula_version=active_formula)
            step_res = self._stepper.commit_step(expected_formula_version=active_formula)

            receipt, checkpoint = self._store.commit_batch_checkpoint(
                batch_id, fingerprint, step_res.new_state, tower_shards, guard_summary,
                expected_rev=expected_rev, note=f"aligned {len(tower_shards)} tower shards",
            )
            reconcile = self._reconcile.reconcile_step(scaled, pre_state, step_res.new_state, checkpoint)

            result: dict[str, Any] = {
                "receipt": receipt.to_dict(), "checkpoint": checkpoint.to_dict(), "replayed": receipt.replayed,
                "version_reset_triggered": reset_triggered or step_res.version_reset_triggered,
                "capture": {
                    "total_received": capture.total_received, "in_window_count": capture.in_window_count,
                    "trimmed_out_count": capture.trimmed_out_count, "valid_count": capture.valid_count,
                    "masked_count": capture.masked_count, "dropped_reasons": dict(capture.dropped_reasons),
                },
                "guard_summary": {
                    "rule_version": guard_summary.rule_version, "passed_count": guard_summary.passed_count,
                    "tail_preserved_count": guard_summary.tail_preserved_count,
                    "downweighted_count": guard_summary.downweighted_count, "rejected_count": guard_summary.rejected_count,
                },
                "step": {
                    "valid_sample_count": step_res.valid_sample_count,
                    "total_effective_weight": round(step_res.total_effective_weight, 6),
                    "grad_norm_before_clip": round(step_res.grad_norm_before_clip, 6), "was_clipped": step_res.was_clipped,
                },
                "reconciliation": reconcile.to_dict(),
            }
            if verify_invariance:
                inv = self._reconcile.verify_five_way_invariance(scaled, pre_state, self._opt_config, max(2, microbatch_size // 2))
                result["five_way_invariance"] = inv.to_dict()
            return result

    def retract_shard(self, shard_id: str, reason: str) -> dict[str, Any]:
        with self._lock:
            target = self._store.get_shard(shard_id)
            if target is None:
                raise KeyError(f"Unknown shard_id: {shard_id}")
            if target.status == "RETRACTED":
                # Duplicate withdrawal of an already voided shard must not publish a
                # new revision: the service adjudicates publication exactly once.
                snapshot = self._store.latest_checkpoint_for_batch(f"rollback:{shard_id}")
                formula = target.formula_version
                return {
                    "retracted_shard_id": shard_id, "retracted_shard_ids": [shard_id],
                    "retracted_batch_id": target.batch_id, "status": "RETRACTED",
                    "reason": target.retract_reason or reason, "formula_version": formula,
                    "remaining_active_shards": len(self._store.list_active_shards(formula_version=formula)),
                    "replayed_batch_count": None, "idempotent": True,
                    "checkpoint": snapshot.to_dict() if snapshot is not None else None,
                    "ledger_summary": self._store.ledger_summary(),
                }
            return self._retract_ledger_ids([shard_id], reason)

    def retract_batch(self, batch_id: str, reason: str) -> dict[str, Any]:
        """Void every ACTIVE tower shard belonging to one submitted tank-batch atomically."""
        with self._lock:
            active_entries = [entry for entry in self._store.list_active_shards() if entry.batch_id == batch_id]
            if not active_entries:
                raise KeyError(f"Unknown or fully retracted batch_id: {batch_id}")
            return self._retract_ledger_ids(
                [entry.shard_id for entry in active_entries], reason, publication_batch_id=batch_id
            )

    def _retract_ledger_ids(
        self, shard_ids: Sequence[str], reason: str, publication_batch_id: str | None = None
    ) -> dict[str, Any]:
        """Rebuild the affected recipe trajectory from the surviving ledger and publish."""
        ids = tuple(dict.fromkeys(str(sid) for sid in shard_ids))
        formula: str | None = None
        for sid in ids:
            entry = self._store.get_shard(sid)
            if entry is None:
                raise KeyError(f"Unknown shard_id: {sid}")
            if entry.status != "ACTIVE":
                raise ValueError(f"Shard {sid} is not ACTIVE (status={entry.status})")
            if formula is None:
                formula = entry.formula_version
            elif entry.formula_version != formula:
                raise ValueError("Cannot retract shards from different formula versions in one publication")
        assert formula is not None

        # Rebuild from exactly the ledger rows that remain valid after this withdrawal,
        # replaying batches in their original commit order with one step per batch.
        rebuilt_state, replayed_batches = self._rebuild_formula_state(formula, exclude_shard_id=ids)

        entries, snapshot = self._store.retract_ledger_shards(
            ids, reason, rebuilt_state=rebuilt_state,
            guard_rule_version=self._guard.policy.rule_version,
            publication_batch_id=publication_batch_id,
        )

        # Only the recipe currently live in this process may replace the live stepper.
        # Withdrawing an old recipe's shard leaves the current recipe's own weights untouched.
        if self._stepper.state.formula_version == formula:
            self._stepper.load_state(rebuilt_state)

        remaining = self._store.list_active_shards(formula_version=formula)
        primary = entries[0]
        return {
            "retracted_shard_id": primary.shard_id,
            "retracted_shard_ids": [entry.shard_id for entry in entries],
            "retracted_batch_id": publication_batch_id or primary.batch_id,
            "status": primary.status,
            "reason": primary.retract_reason or reason,
            "formula_version": formula,
            "remaining_active_shards": len(remaining),
            "replayed_batch_count": replayed_batches,
            "idempotent": False,
            "checkpoint": snapshot.to_dict() if snapshot is not None else None,
            "ledger_summary": self._store.ledger_summary(),
        }

    def update_guard_rules(self, patch: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            updated = self._guard.update_policy(patch)
            return {"updated": True, "rule_version": updated.rule_version, "policy": updated.to_dict()}

    def run_benchmark(self, samples_count: int = 600, batch_size: int = 12) -> dict[str, Any]:
        raw = generate_synthetic_broth(num_samples=samples_count, seed=202611, formula_version=self._default_formula)
        capture = self._capture.ingest_raw(raw, default_formula=self._default_formula)
        recipe = self._rescale.fit_recipe(capture.slots, formula_version=self._default_formula)
        scaled = self._rescale.transform_slots(capture.slots, recipe=recipe)
        return self._reconcile.run_benchmark(scaled, batch_size=batch_size, formula_version=self._default_formula).to_dict()

    def run_fault_replay(self) -> dict[str, Any]:
        """Replay contamination downweighting, formula reset, idempotency, lock conflict, and rollback."""
        batch1_raw = generate_synthetic_broth(24, seed=141401, formula_version="citric-f2026.1", base_ts=10_000, include_anomalies=True)
        window = GrowthWindow(start_ts=10_000, end_ts=40_000)
        res1 = self.align_batch(batch1_raw, "fault-b1", "citric-f2026.1", window, 6, expected_rev=0, verify_invariance=True)
        replay_dup = self.align_batch(batch1_raw, "fault-b1-dup", "citric-f2026.1", window, 6)

        conflict_caught = False
        try:
            batch_extra = generate_synthetic_broth(8, seed=141402, formula_version="citric-f2026.1", base_ts=15_000)
            self.align_batch(batch_extra, "fault-conflict", "citric-f2026.1", expected_rev=0)
        except OptimisticLockConflict:
            conflict_caught = True

        shards = self._store.list_active_shards(formula_version="citric-f2026.1")
        retract_res = self.retract_shard(shards[-1].shard_id, "late QA contamination audit") if shards else None
        batch2_raw = generate_synthetic_broth(16, seed=141403, formula_version="citric-f2026.2", base_ts=20_000)
        res2 = self.align_batch(batch2_raw, "fault-b2", "citric-f2026.2", microbatch_size=4, verify_invariance=True)

        return {
            "batch1_guard": res1["guard_summary"],
            "batch1_five_way_invariant": res1["five_way_invariance"]["is_invariant"],
            "idempotent_replay_detected": bool(replay_dup["replayed"]),
            "optimistic_lock_conflict_caught": conflict_caught,
            "late_shard_retracted": retract_res["retracted_shard_id"] if retract_res else None,
            "formula_switch_reset_triggered": bool(res2["version_reset_triggered"]),
            "final_checkpoint_rev": self._store.current_rev(),
        }

    def close(self) -> None:
        self._store.close()
