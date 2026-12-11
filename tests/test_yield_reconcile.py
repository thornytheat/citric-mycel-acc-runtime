"""Unit tests for yield_reconcile: five-way batch invariance, residual reconciliation, and benchmarking."""

from __future__ import annotations

import unittest

from citric_mycel_acc.biomass_step import BiomassModelState, BiomassStepService, OptimizerConfig
from citric_mycel_acc.broth_capture import BrothCaptureService
from citric_mycel_acc.pipeline import generate_synthetic_broth
from citric_mycel_acc.sugar_rescale import SugarRescaleService
from citric_mycel_acc.yield_reconcile import YieldReconcileService


def _prepare_scaled(count: int = 32, seed: int = 1414):
    raw = generate_synthetic_broth(num_samples=count, seed=seed, formula_version="citric-f2026.1")
    cap = BrothCaptureService().ingest_raw(raw)
    rescaler = SugarRescaleService()
    recipe = rescaler.fit_recipe(cap.slots, "citric-f2026.1")
    return rescaler.transform_slots(cap.slots, recipe)


class TestYieldReconcile(unittest.TestCase):
    def setUp(self) -> None:
        self.reconcile = YieldReconcileService(precision_digits=50)

    def test_five_way_invariance_under_split_and_shuffle(self) -> None:
        scaled = _prepare_scaled(count=36, seed=141401)
        init = BiomassModelState(
            formula_version="citric-f2026.1",
            weights=(0.4, -0.2, 0.3, 0.1, -0.25),
            bias=14.0,
            momentum_w=(0.05, -0.02, 0.01, 0.0, 0.03),
            momentum_b=0.1,
            step_count=3,
        )
        report = self.reconcile.verify_five_way_invariance(
            scaled,
            initial_state=init,
            config=OptimizerConfig(learning_rate=0.08, ridge_lambda=0.01, momentum_beta=0.65, grad_clip_norm=12.0),
            microbatch_size=5,
            tolerance=1e-12,
        )
        self.assertTrue(report.is_invariant)
        self.assertEqual(len(report.modes_checked), 5)
        self.assertLessEqual(report.max_weight_diff, 1e-12)
        self.assertLessEqual(report.max_bias_diff, 1e-12)
        self.assertLessEqual(report.max_grad_diff, 1e-12)
        self.assertLessEqual(report.max_moment_diff, 1e-12)

    def test_reconcile_step_shows_rmse_improvement(self) -> None:
        scaled = _prepare_scaled(count=28, seed=141402)
        init = BiomassModelState.initial("citric-f2026.1", 5)
        stepper = BiomassStepService("citric-f2026.1", initial_state=init)
        stepper.accumulate_samples(scaled)
        res = stepper.commit_step()

        rep = self.reconcile.reconcile_step(scaled, before_state=init, after_state=res.new_state)
        self.assertTrue(rep.improved)
        self.assertLess(rep.after_metrics.weighted_rmse, rep.before_metrics.weighted_rmse)
        self.assertLess(rep.rmse_delta, 0.0)

    def test_residual_metrics_empty_input_safe(self) -> None:
        state = BiomassModelState.initial("citric-f2026.1", 5)
        metrics = self.reconcile.compute_residual_metrics([], state)
        self.assertEqual(metrics.sample_count, 0)
        self.assertEqual(metrics.weighted_rmse, 0.0)
        self.assertEqual(metrics.weighted_mae, 0.0)

    def test_five_way_invariance_empty_input_safe(self) -> None:
        rep = self.reconcile.verify_five_way_invariance([])
        self.assertTrue(rep.is_invariant)
        self.assertEqual(rep.sample_count, 0)

    def test_benchmark_reports_throughput_p95_and_peak_memory(self) -> None:
        scaled = _prepare_scaled(count=120, seed=141403)
        bench = self.reconcile.run_benchmark(scaled, batch_size=12, formula_version="citric-f2026.1")
        self.assertEqual(bench.samples, 120)
        self.assertEqual(bench.valid_count, 120)
        self.assertGreater(bench.throughput_samples_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_ms, 0.0)
        self.assertGreater(bench.peak_kb, 0.0)
        self.assertTrue(bench.invariance_passed)

    def test_benchmark_rejects_non_positive_batch_size(self) -> None:
        with self.assertRaises(ValueError):
            self.reconcile.run_benchmark([], batch_size=0)


if __name__ == "__main__":
    unittest.main()
