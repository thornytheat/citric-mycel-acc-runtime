"""Unit tests for sugar_rescale: sentinel isolation, extreme-scale handling, and zero-variance protection."""

from __future__ import annotations

import math
import unittest

from citric_mycel_acc.broth_capture import BrothCaptureService, BrothSample
from citric_mycel_acc.sugar_rescale import ScalerRecipe, SugarRescaleService


def _slot_list(rows: list[tuple[float | None, float | None, float | None, float | None, float | None, float]]):
    capture = BrothCaptureService()
    samples = [
        BrothSample(
            tank_id="TANK-A01",
            harvest_ts=1000 + i * 60,
            sample_seq=i + 1,
            formula_version="citric-f2026.1",
            residual_sugar_g_l=r[0],
            aeration_vvm=r[1],
            agitation_kw_m3=r[2],
            dissolved_o2_pct=r[3],
            broth_ph=r[4],
            dry_biomass_g_l=r[5],
        )
        for i, r in enumerate(rows)
    ]
    return capture.trim_and_mask(samples).slots


class TestSugarRescale(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SugarRescaleService()

    def test_missing_sentinels_isolated_from_statistics(self) -> None:
        clean_slots = _slot_list(
            [
                (100.0, 1.0, 2.0, 30.0, 3.0, 20.0),
                (120.0, 1.2, 2.5, 40.0, 3.2, 24.0),
                (140.0, 1.4, 3.0, 50.0, 3.4, 28.0),
            ]
        )
        noisy_slots = _slot_list(
            [
                (100.0, 1.0, 2.0, 30.0, 3.0, 20.0),
                (120.0, 1.2, 2.5, 40.0, 3.2, 24.0),
                (140.0, 1.4, 3.0, 50.0, 3.4, 28.0),
                (-999.0, -9999.0, None, math.nan, 3.2, 24.0),
            ]
        )
        recipe_clean = self.svc.fit_recipe(clean_slots, "citric-f2026.1")
        recipe_noisy = self.svc.fit_recipe(noisy_slots, "citric-f2026.1")

        # Residual sugar parameter must be untouched by -999.0 sentinel
        p_clean = recipe_clean.param_for("residual_sugar_g_l")
        p_noisy = recipe_noisy.param_for("residual_sugar_g_l")
        self.assertAlmostEqual(p_clean.mean_scaled, p_noisy.mean_scaled, places=12)
        self.assertAlmostEqual(p_clean.std_scaled, p_noisy.std_scaled, places=12)
        self.assertEqual(p_noisy.missing_count, 1)

        scaled = self.svc.transform_slots(noisy_slots, recipe_noisy)
        self.assertEqual(scaled[3].missing_mask, (True, True, True, True, False))
        self.assertEqual(scaled[3].features[:4], (0.0, 0.0, 0.0, 0.0))

    def test_extreme_scale_no_overflow_underflow(self) -> None:
        slots = _slot_list(
            [
                (1.0e120, 1.0e-120, 2.0, 30.0, 3.0, 18.0),
                (2.0e120, 2.0e-120, 2.5, 40.0, 3.2, 22.0),
                (3.0e120, 3.0e-120, 3.0, 50.0, 3.4, 26.0),
            ]
        )
        recipe = self.svc.fit_recipe(slots, "citric-f2026.1")
        p_huge = recipe.param_for("residual_sugar_g_l")
        p_tiny = recipe.param_for("aeration_vvm")
        self.assertGreaterEqual(p_huge.scale_exp, 119)
        self.assertLessEqual(p_tiny.scale_exp, -119)
        self.assertFalse(p_huge.is_degenerate)
        self.assertFalse(p_tiny.is_degenerate)

        scaled = self.svc.transform_slots(slots, recipe)
        expected_z = (-math.sqrt(1.5), 0.0, math.sqrt(1.5))
        for idx, item in enumerate(scaled):
            self.assertTrue(all(math.isfinite(v) for v in item.features))
            self.assertAlmostEqual(item.features[0], expected_z[idx], places=10)
            self.assertAlmostEqual(item.features[1], expected_z[idx], places=10)

    def test_zero_variance_feature_safe(self) -> None:
        slots = _slot_list(
            [
                (110.0, 1.25, 2.0, 35.0, 3.1, 20.0),
                (130.0, 1.25, 2.8, 45.0, 3.1, 25.0),
                (150.0, 1.25, 3.6, 55.0, 3.1, 30.0),
            ]
        )
        recipe = self.svc.fit_recipe(slots, "citric-f2026.1")
        self.assertIn("aeration_vvm", recipe.degenerate_features)
        self.assertIn("broth_ph", recipe.degenerate_features)
        scaled = self.svc.transform_slots(slots, recipe)
        for item in scaled:
            self.assertEqual(item.features[1], 0.0)
            self.assertEqual(item.features[4], 0.0)
            self.assertTrue(all(math.isfinite(v) for v in item.features))

    def test_recipe_serialization_roundtrip(self) -> None:
        slots = _slot_list(
            [
                (90.0, 0.8, 1.5, 28.0, 2.8, 16.0),
                (150.0, 1.3, 3.2, 48.0, 3.5, 29.0),
            ]
        )
        recipe = self.svc.fit_recipe(slots, "citric-f2026.2", recipe_version="scaler-v2")
        restored = ScalerRecipe.from_dict(recipe.to_dict())
        self.assertEqual(restored, recipe)

    def test_weight_override_and_invalid_slot_passthrough(self) -> None:
        slots = _slot_list(
            [
                (100.0, 1.0, 2.0, 30.0, 3.0, 20.0),
                (140.0, 1.4, 3.0, 50.0, 3.4, 28.0),
            ]
        )
        recipe = self.svc.fit_recipe(slots, "citric-f2026.1")
        scaled = self.svc.transform_slots(slots, recipe, weight_overrides=[0.5, 0.0])
        self.assertTrue(scaled[0].is_valid)
        self.assertEqual(scaled[0].effective_weight, 0.5)
        self.assertFalse(scaled[1].is_valid)
        self.assertEqual(scaled[1].effective_weight, 0.0)

    def test_all_missing_feature_column_marks_degenerate(self) -> None:
        slots = _slot_list(
            [
                (-999.0, 1.0, 2.0, 30.0, 3.0, 20.0),
                (-9999.0, 1.2, 2.5, 40.0, 3.2, 24.0),
            ]
        )
        recipe = self.svc.fit_recipe(slots, "citric-f2026.1")
        p_sugar = recipe.param_for("residual_sugar_g_l")
        self.assertTrue(p_sugar.is_degenerate)
        self.assertEqual(p_sugar.valid_count, 0)
        self.assertEqual(p_sugar.missing_count, 2)


if __name__ == "__main__":
    unittest.main()
