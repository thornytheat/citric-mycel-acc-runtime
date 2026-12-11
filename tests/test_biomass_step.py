"""Unit tests for biomass_step: formula isolation, micro-batch accumulation parity, padding mask, and clipping."""

from __future__ import annotations

import math
import unittest

from citric_mycel_acc.aerator_agg import AeratorAggService
from citric_mycel_acc.biomass_step import (
    BiomassModelState,
    BiomassStepService,
    OptimizerConfig,
)
from citric_mycel_acc.sugar_rescale import ScaledBrothSample


def _sample(
    idx: int,
    features: tuple[float, ...],
    y: float,
    w: float = 1.0,
    valid: bool = True,
    formula: str = "citric-f2026.1",
) -> ScaledBrothSample:
    return ScaledBrothSample(
        canonical_key=(f"TANK-{idx % 2}", 1000 + idx * 60, idx),
        tank_id=f"TANK-{idx % 2}",
        harvest_ts=1000 + idx * 60,
        sample_seq=idx,
        formula_version=formula,
        features=features,
        missing_mask=(False, False, False, False, False),
        target_biomass=y,
        effective_weight=w,
        is_valid=valid,
        recipe_version="scaler-v1",
    )


class TestBiomassStep(unittest.TestCase):
    def test_microbatch_accumulation_matches_full_batch_and_clips_gradient(self) -> None:
        samples = [
            _sample(i, (0.4 * i - 1.0, -0.3 * i + 0.5, 0.2 * i, -0.1 * i, 0.5), 18.0 + 2.5 * i, w=0.8 + 0.2 * i)
            for i in range(8)
        ]
        cfg = OptimizerConfig(learning_rate=0.05, ridge_lambda=0.02, momentum_beta=0.5, grad_clip_norm=5.0)
        init = BiomassModelState(
            formula_version="citric-f2026.1",
            weights=(0.3, -0.2, 0.1, 0.05, -0.15),
            bias=10.0,
            momentum_w=(0.1, 0.1, 0.0, 0.0, 0.0),
            momentum_b=0.2,
            step_count=2,
        )

        full_svc = BiomassStepService("citric-f2026.1", config=cfg, initial_state=init)
        full_svc.accumulate_samples(samples)
        res_full = full_svc.commit_step()

        mb_svc = BiomassStepService("citric-f2026.1", config=cfg, initial_state=init)
        for i in range(0, len(samples), 3):
            mb_svc.accumulate_samples(samples[i : i + 3])
        res_mb = mb_svc.commit_step()

        self.assertTrue(res_full.was_clipped)
        self.assertTrue(res_mb.was_clipped)
        clipped_norm = math.sqrt(sum(g * g for g in res_mb.clipped_grad_w) + res_mb.clipped_grad_b ** 2)
        self.assertAlmostEqual(clipped_norm, 5.0, places=11)

        for w1, w2 in zip(res_full.new_state.weights, res_mb.new_state.weights):
            self.assertAlmostEqual(w1, w2, places=12)
        self.assertAlmostEqual(res_full.new_state.bias, res_mb.new_state.bias, places=12)

    def test_padding_and_masked_samples_excluded_from_gradient_norm(self) -> None:
        clean = [
            _sample(1, (1.0, 0.5, -0.5, 0.2, 0.1), 22.0, w=1.5),
            _sample(2, (-0.5, 1.0, 0.3, -0.4, 0.2), 19.0, w=0.5),
        ]
        padded = clean + [
            _sample(99, (500.0, -500.0, 500.0, 500.0, 500.0), 9999.0, w=10.0, valid=False),
            _sample(100, (0.0, 0.0, 0.0, 0.0, 0.0), 0.0, w=0.0, valid=True),
        ]
        s_clean = BiomassStepService("citric-f2026.1")
        s_clean.accumulate_samples(clean)
        r_clean = s_clean.commit_step()

        s_pad = BiomassStepService("citric-f2026.1")
        s_pad.accumulate_samples(padded)
        buf = s_pad.buffer_snapshot()
        self.assertEqual(buf.masked_skipped, 2)
        r_pad = s_pad.commit_step()

        self.assertAlmostEqual(r_clean.total_effective_weight, 2.0, places=12)
        self.assertAlmostEqual(r_pad.total_effective_weight, 2.0, places=12)
        self.assertEqual(r_clean.new_state.weights, r_pad.new_state.weights)
        self.assertEqual(r_clean.new_state.bias, r_pad.new_state.bias)

    def test_formula_version_switch_resets_accumulator_and_momentum(self) -> None:
        svc = BiomassStepService("citric-f2026.1")
        batch_v1 = [_sample(i, (0.5, -0.2, 0.3, 0.1, -0.4), 25.0, formula="citric-f2026.1") for i in range(4)]
        svc.accumulate_samples(batch_v1)
        res_v1 = svc.commit_step()
        self.assertNotEqual(res_v1.new_state.momentum_b, 0.0)
        self.assertNotEqual(res_v1.new_state.bias, 0.0)

        # Accumulate partial v1 then switch to v2 before commit
        svc.accumulate_samples(batch_v1[:2])
        batch_v2 = [_sample(10 + i, (0.2, 0.4, -0.1, 0.5, 0.0), 30.0, formula="citric-f2026.2") for i in range(3)]
        reset_happened = svc.accumulate_samples(batch_v2, formula_version="citric-f2026.2")
        self.assertTrue(reset_happened)
        res_v2 = svc.commit_step()
        self.assertTrue(res_v2.version_reset_triggered)
        self.assertEqual(res_v2.new_state.formula_version, "citric-f2026.2")
        self.assertEqual(res_v2.new_state.step_count, 1)
        self.assertEqual(res_v2.new_state.version_switches, 1)

        # Compare against a brand-new fresh v2 stepper to prove zero leakage from v1 momentum/buffer
        fresh_v2 = BiomassStepService("citric-f2026.2")
        fresh_v2.accumulate_samples(batch_v2)
        res_fresh = fresh_v2.commit_step()
        self.assertEqual(res_v2.new_state.weights, res_fresh.new_state.weights)
        self.assertEqual(res_v2.new_state.bias, res_fresh.new_state.bias)
        self.assertEqual(res_v2.new_state.momentum_w, res_fresh.new_state.momentum_w)

    def test_shard_accumulation_matches_direct_sample_accumulation(self) -> None:
        samples = [
            _sample(i, (0.6 - 0.1 * i, 0.2 * i, -0.3, 0.4 * i - 0.5, 0.1), 16.0 + 1.8 * i, w=1.0 + 0.3 * i)
            for i in range(6)
        ]
        init = BiomassModelState("citric-f2026.1", (0.5, -0.3, 0.2, 0.4, -0.1), 12.0, (0.0,) * 5, 0.0)
        agg = AeratorAggService()
        shard = agg.reduce_samples(samples, "sh-1", "citric-f2026.1")

        s_direct = BiomassStepService("citric-f2026.1", initial_state=init)
        s_direct.accumulate_samples(samples)
        r_direct = s_direct.commit_step()

        s_shard = BiomassStepService("citric-f2026.1", initial_state=init)
        s_shard.accumulate_shard(shard)
        r_shard = s_shard.commit_step()

        for g1, g2 in zip(r_direct.raw_grad_w, r_shard.raw_grad_w):
            self.assertAlmostEqual(g1, g2, places=12)
        self.assertAlmostEqual(r_direct.raw_grad_b, r_shard.raw_grad_b, places=12)
        for w1, w2 in zip(r_direct.new_state.weights, r_shard.new_state.weights):
            self.assertAlmostEqual(w1, w2, places=12)

    def test_empty_commit_is_safe_noop(self) -> None:
        svc = BiomassStepService("citric-f2026.1")
        res = svc.commit_step()
        self.assertEqual(res.valid_sample_count, 0)
        self.assertEqual(res.new_state.step_count, 0)

    def test_mixed_formula_within_microbatch_raises(self) -> None:
        svc = BiomassStepService("citric-f2026.1")
        mixed = [
            _sample(1, (0.1, 0.2, 0.3, 0.4, 0.5), 20.0, formula="citric-f2026.1"),
            _sample(2, (0.1, 0.2, 0.3, 0.4, 0.5), 20.0, formula="citric-f2026.2"),
        ]
        with self.assertRaises(ValueError):
            svc.accumulate_samples(mixed)


if __name__ == "__main__":
    unittest.main()
