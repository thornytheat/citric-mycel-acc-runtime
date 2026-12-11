"""Yield reconciliation service: residual auditing, five-way invariance verification, and benchmarking."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from citric_mycel_acc.aerator_agg.service import AeratorAggService
from citric_mycel_acc.biomass_step.contracts import BiomassModelState, OptimizerConfig, StepResult
from citric_mycel_acc.biomass_step.service import BiomassStepService
from citric_mycel_acc.ferment_store.contracts import CheckpointSnapshot
from citric_mycel_acc.sugar_rescale.contracts import ScaledBrothSample
from citric_mycel_acc.yield_reconcile.contracts import (
    BenchmarkReport,
    FiveWayInvarianceReport,
    ReconciliationReport,
    ResidualMetrics,
)


class YieldReconcileService:
    """Audits pre/post mycelial biomass residuals and proves five-mode batch invariance."""

    def __init__(self, precision_digits: int = 50) -> None:
        self._agg = AeratorAggService(precision_digits=precision_digits)

    def compute_residual_metrics(self, samples: Sequence[ScaledBrothSample], state: BiomassModelState) -> ResidualMetrics:
        valid = [s for s in samples if s.is_valid and s.effective_weight > 0.0]
        if not valid:
            return ResidualMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0)
        total_w = sum_abs = sum_sq = sum_signed = max_err = 0.0
        for item in valid:
            err = state.predict_one(item.features) - item.target_biomass
            abs_err, w = abs(err), item.effective_weight
            total_w += w
            sum_abs += w * abs_err
            sum_sq += w * err * err
            sum_signed += w * err
            max_err = max(max_err, abs_err)
        return ResidualMetrics(len(valid), total_w, sum_abs / total_w, math.sqrt(sum_sq / total_w), sum_signed / total_w, max_err)

    def reconcile_step(
        self,
        samples: Sequence[ScaledBrothSample],
        before_state: BiomassModelState,
        after_state: BiomassModelState,
        checkpoint: CheckpointSnapshot | None = None,
    ) -> ReconciliationReport:
        before_m = self.compute_residual_metrics(samples, before_state)
        after_m = self.compute_residual_metrics(samples, after_state)
        rev = checkpoint.optimistic_rev if checkpoint is not None else 0
        return ReconciliationReport(
            after_state.formula_version, rev, before_m, after_m,
            after_m.weighted_rmse - before_m.weighted_rmse, after_m.weighted_rmse <= before_m.weighted_rmse + 1e-12,
        )

    def _run_step_on_chunks(
        self, chunks: Sequence[Sequence[ScaledBrothSample]], initial_state: BiomassModelState, config: OptimizerConfig
    ) -> StepResult:
        stepper = BiomassStepService(initial_state.formula_version, len(initial_state.weights), config, initial_state)
        for chunk in chunks:
            stepper.accumulate_samples(chunk, formula_version=initial_state.formula_version)
        return stepper.commit_step(expected_formula_version=initial_state.formula_version)

    def verify_five_way_invariance(
        self,
        samples: Sequence[ScaledBrothSample],
        initial_state: BiomassModelState | None = None,
        config: OptimizerConfig | None = None,
        microbatch_size: int = 4,
        tolerance: float = 1e-12,
        shuffle_seed: int = 202611,
    ) -> FiveWayInvarianceReport:
        valid = [s for s in samples if s.is_valid and s.effective_weight > 0.0]
        formula = initial_state.formula_version if initial_state else (valid[0].formula_version if valid else "citric-f2026.1")
        dim = len(valid[0].features) if valid else (len(initial_state.weights) if initial_state else 5)
        base_state = initial_state or BiomassModelState.initial(formula, dim)
        opt_cfg = config or OptimizerConfig()
        modes = ("single", "microbatch", "full_batch", "shuffled", "sharded_towers")
        if not valid:
            return FiveWayInvarianceReport(formula, 0, modes, 0.0, 0.0, 0.0, 0.0, tolerance, True)

        res_full = self._run_step_on_chunks([samples], base_state, opt_cfg)
        full_moments = self._agg.summarize_moments(self._agg.reduce_samples(samples, "full", formula))
        res_single = self._run_step_on_chunks([[s] for s in samples], base_state, opt_cfg)
        mb = max(1, int(microbatch_size))
        res_micro = self._run_step_on_chunks([samples[i : i + mb] for i in range(0, len(samples), mb)], base_state, opt_cfg)

        shuffled = list(samples)
        random.Random(shuffle_seed).shuffle(shuffled)
        res_shuffled = self._run_step_on_chunks([shuffled[i : i + mb] for i in range(0, len(shuffled), mb)], base_state, opt_cfg)

        by_tower: dict[str, list[ScaledBrothSample]] = {}
        for item in shuffled:
            by_tower.setdefault(item.tank_id, []).append(item)
        tower_shards = [self._agg.reduce_samples(items, f"tower:{tid}", formula) for tid, items in sorted(by_tower.items(), reverse=True)]
        merged_shard = self._agg.merge_shards(tower_shards, "merged-towers")
        merged_moments = self._agg.summarize_moments(merged_shard)

        shard_stepper = BiomassStepService(formula, dim, opt_cfg, base_state)
        shard_stepper.accumulate_shard(merged_shard)
        res_sharded = shard_stepper.commit_step(expected_formula_version=formula)

        max_w = max_b = max_g = 0.0
        for cand in (res_single, res_micro, res_shuffled, res_sharded):
            max_w = max(max_w, *(abs(a - b) for a, b in zip(res_full.new_state.weights, cand.new_state.weights)))
            max_b = max(max_b, abs(res_full.new_state.bias - cand.new_state.bias))
            max_g = max(max_g, abs(res_full.raw_grad_b - cand.raw_grad_b), *(abs(a - b) for a, b in zip(res_full.raw_grad_w, cand.raw_grad_w)))

        max_m = max(
            abs(full_moments.mean_y - merged_moments.mean_y), abs(full_moments.variance_y - merged_moments.variance_y),
            *(abs(a - b) for a, b in zip(full_moments.mean_x, merged_moments.mean_x)),
            *(abs(a - b) for a, b in zip(full_moments.variance_x, merged_moments.variance_x)),
            *(abs(a - b) for a, b in zip(full_moments.covariance_xy, merged_moments.covariance_xy)),
        )
        is_ok = max(max_w, max_b, max_g, max_m) <= tolerance
        return FiveWayInvarianceReport(formula, len(valid), modes, max_w, max_b, max_g, max_m, tolerance, is_ok)

    def run_benchmark(
        self, samples: Sequence[ScaledBrothSample], batch_size: int = 12, formula_version: str = "citric-f2026.1"
    ) -> BenchmarkReport:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        dim = len(samples[0].features) if samples else 5
        started_tracer = not tracemalloc.is_tracing()
        if started_tracer:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()

        slice_latencies_ms: list[float] = []
        t0 = time.perf_counter()
        stepper = BiomassStepService(formula_version=formula_version, feature_dim=dim)
        shards = []
        for idx in range(0, len(samples), batch_size):
            s0 = time.perf_counter()
            shard = self._agg.reduce_samples(samples[idx : idx + batch_size], f"bench-{idx}", formula_version)
            stepper.accumulate_shard(shard)
            shards.append(shard)
            slice_latencies_ms.append((time.perf_counter() - s0) * 1000.0)

        merged = self._agg.merge_shards(shards, "bench-merged")
        stepper.commit_step(expected_formula_version=formula_version)
        elapsed_s = max(time.perf_counter() - t0, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if started_tracer:
            tracemalloc.stop()

        slice_latencies_ms.sort()
        p95_ms = slice_latencies_ms[min(len(slice_latencies_ms) - 1, int(math.ceil(0.95 * len(slice_latencies_ms))) - 1)] if slice_latencies_ms else 0.0
        inv = self.verify_five_way_invariance(samples[: min(len(samples), 64)], microbatch_size=max(2, batch_size // 2))
        return BenchmarkReport(len(samples), batch_size, elapsed_s * 1000.0, len(samples) / elapsed_s, p95_ms, peak_bytes / 1024.0, merged.valid_count, inv.is_invariant)
