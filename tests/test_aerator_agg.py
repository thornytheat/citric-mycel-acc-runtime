"""Unit tests for aerator_agg: canonical high-precision anchor-shifted moment reduction and merging."""

from __future__ import annotations

import random
import unittest

from citric_mycel_acc.aerator_agg import AeratorAggService, TowerMomentShard
from citric_mycel_acc.sugar_rescale import ScaledBrothSample


def _scaled(
    tank: str,
    ts: int,
    seq: int,
    features: tuple[float, ...],
    y: float,
    w: float = 1.0,
    formula: str = "citric-f2026.1",
    valid: bool = True,
) -> ScaledBrothSample:
    return ScaledBrothSample(
        canonical_key=(tank, ts, seq),
        tank_id=tank,
        harvest_ts=ts,
        sample_seq=seq,
        formula_version=formula,
        features=features,
        missing_mask=tuple(False for _ in features),
        target_biomass=y,
        effective_weight=w,
        is_valid=valid,
        recipe_version="scaler-v1",
    )


class TestAeratorAgg(unittest.TestCase):
    def setUp(self) -> None:
        self.agg = AeratorAggService(precision_digits=50)

    def test_large_offset_second_moment_precision(self) -> None:
        base = 1e9
        deltas = (-2.0, -1.0, 0.0, 1.0, 2.0)
        samples = [
            _scaled("TANK-A01", 1000 + i, i, (base + d, 2.0 * base + 0.5 * d, 0.0, 0.0, 0.0), base + 3.0 * d)
            for i, d in enumerate(deltas)
        ]
        shard = self.agg.reduce_samples(samples, shard_id="offset-test", formula_version="citric-f2026.1")
        summary = self.agg.summarize_moments(shard)
        # Exact population variance of (-2,-1,0,1,2) is 2.0; of 0.5*d is 0.5; of 3*d is 18.0
        self.assertAlmostEqual(summary.variance_x[0], 2.0, places=12)
        self.assertAlmostEqual(summary.variance_x[1], 0.5, places=12)
        self.assertAlmostEqual(summary.variance_y, 18.0, places=12)
        self.assertAlmostEqual(summary.covariance_xy[0], 6.0, places=12)

    def test_associative_and_commutative_shard_merging(self) -> None:
        rng = random.Random(42)
        samples = [
            _scaled(
                f"TANK-{i % 3}",
                1000 + i * 10,
                i,
                tuple(1e9 + rng.uniform(-5.0, 5.0) for _ in range(5)),
                20.0 + rng.uniform(-3.0, 3.0),
                w=rng.uniform(0.5, 2.5),
            )
            for i in range(18)
        ]
        full_shard = self.agg.reduce_samples(samples, "full", "citric-f2026.1")
        s_a = self.agg.reduce_samples(samples[:5], "a", "citric-f2026.1")
        s_b = self.agg.reduce_samples(samples[5:11], "b", "citric-f2026.1")
        s_c = self.agg.reduce_samples(samples[11:], "c", "citric-f2026.1")

        left_tree = self.agg.merge_shards([self.agg.merge_shards([s_a, s_b], "ab"), s_c], "left")
        right_tree = self.agg.merge_shards([s_c, self.agg.merge_shards([s_b, s_a], "ba")], "right")

        m_full = self.agg.summarize_moments(full_shard)
        m_left = self.agg.summarize_moments(left_tree)
        m_right = self.agg.summarize_moments(right_tree)

        for a, b, c in zip(m_full.variance_x, m_left.variance_x, m_right.variance_x):
            self.assertAlmostEqual(a, b, places=12)
            self.assertAlmostEqual(a, c, places=12)
        self.assertAlmostEqual(m_full.mean_y, m_left.mean_y, places=12)
        self.assertAlmostEqual(m_full.variance_y, m_right.variance_y, places=12)

    def test_permutation_invariance_within_shard(self) -> None:
        samples = [
            _scaled("TANK-A01", 1000 + i * 30, i, (i * 0.7, -i * 0.3, 1.5, 0.2 * i, 3.0), 15.0 + i * 1.1, w=1.0 + 0.1 * i)
            for i in range(10)
        ]
        shuffled = list(samples)
        random.Random(99).shuffle(shuffled)
        sh_orig = self.agg.reduce_samples(samples, "orig", "citric-f2026.1")
        sh_perm = self.agg.reduce_samples(shuffled, "perm", "citric-f2026.1")
        self.assertEqual(sh_orig.canonical_digest, sh_perm.canonical_digest)
        self.assertEqual(sh_orig.sum_dx, sh_perm.sum_dx)
        self.assertEqual(sh_orig.sum_dxx, sh_perm.sum_dxx)

    def test_empty_and_invalid_samples_ignored(self) -> None:
        samples = [
            _scaled("TANK-A01", 1000, 1, (1.0, 2.0, 3.0, 4.0, 5.0), 20.0, w=0.0, valid=False),
            _scaled("TANK-A01", 1001, 2, (9.0, 9.0, 9.0, 9.0, 9.0), 99.0, w=1.0, valid=False),
        ]
        shard = self.agg.reduce_samples(samples, "empty-ish", "citric-f2026.1")
        self.assertTrue(shard.is_empty())
        summary = self.agg.summarize_moments(shard)
        self.assertEqual(summary.valid_count, 0)
        self.assertEqual(summary.total_weight, 0.0)

    def test_cross_formula_merge_rejected(self) -> None:
        s1 = self.agg.reduce_samples(
            [_scaled("T1", 100, 1, (1.0, 0.0, 0.0, 0.0, 0.0), 10.0, formula="f1")],
            "s1",
            "f1",
        )
        s2 = self.agg.reduce_samples(
            [_scaled("T2", 100, 1, (2.0, 0.0, 0.0, 0.0, 0.0), 12.0, formula="f2")],
            "s2",
            "f2",
        )
        with self.assertRaises(ValueError):
            self.agg.merge_shards([s1, s2], "bad")

    def test_shard_roundtrip_serialization(self) -> None:
        samples = [
            _scaled("TANK-A01", 1000, 1, (0.5, -0.5, 1.0, 0.2, -0.1), 19.5, w=1.2),
            _scaled("TANK-A02", 1030, 2, (-0.3, 0.7, -0.4, 0.8, 0.5), 24.3, w=0.8),
        ]
        shard = self.agg.reduce_samples(samples, "ser-1", "citric-f2026.1")
        restored = TowerMomentShard.from_dict(shard.to_dict())
        self.assertEqual(restored, shard)


if __name__ == "__main__":
    unittest.main()
