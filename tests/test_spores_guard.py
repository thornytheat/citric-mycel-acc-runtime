"""Unit tests for spores_guard: contamination downweighting, physical bounds, tail retention, and rule updates."""

from __future__ import annotations

import unittest

from citric_mycel_acc.broth_capture import BrothCaptureService, BrothSample
from citric_mycel_acc.spores_guard import GuardPolicy, SporesGuardService


def _make_slot(
    seq: int = 1,
    sugar: float = 120.0,
    aeration: float = 1.1,
    agitation: float = 2.4,
    o2: float = 38.0,
    ph: float = 3.0,
    biomass: float = 21.0,
    weight: float = 1.0,
    is_padding: bool = False,
):
    cap = BrothCaptureService()
    sample = BrothSample(
        tank_id="TANK-A01",
        harvest_ts=1000 + seq * 60,
        sample_seq=seq,
        formula_version="citric-f2026.1",
        residual_sugar_g_l=sugar,
        aeration_vvm=aeration,
        agitation_kw_m3=agitation,
        dissolved_o2_pct=o2,
        broth_ph=ph,
        dry_biomass_g_l=biomass,
        sample_weight=weight,
        is_padding=is_padding,
    )
    return cap.evaluate_slot(sample)


class TestSporesGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = SporesGuardService(policy=GuardPolicy.default_policy())

    def test_contamination_spike_downweighted_and_tail_preserved(self) -> None:
        nominal = _make_slot(seq=1, sugar=120.0, o2=35.0, ph=3.1, biomass=22.0, weight=1.0)
        contam = _make_slot(seq=2, sugar=245.0, o2=3.0, ph=1.7, biomass=4.5, weight=1.0)
        high_sugar_tail = _make_slot(
            seq=3,
            sugar=290.0,
            aeration=1.8,
            agitation=3.8,
            o2=34.0,
            ph=2.9,
            biomass=44.0,
            weight=1.2,
        )
        summary = self.guard.evaluate_batch([nominal, contam, high_sugar_tail])
        self.assertEqual(summary.passed_count, 1)
        self.assertEqual(summary.downweighted_count, 1)
        self.assertEqual(summary.tail_preserved_count, 1)
        self.assertEqual(summary.rejected_count, 0)

        self.assertEqual(summary.verdicts[1].status, "DOWNWEIGHTED")
        self.assertAlmostEqual(summary.verdicts[1].adjusted_weight, 0.05, places=12)
        self.assertEqual(summary.verdicts[2].status, "TAIL_PRESERVED")
        self.assertGreaterEqual(summary.verdicts[2].adjusted_weight, 1.2)

    def test_o2_probe_drift_spike_downweighted(self) -> None:
        drift_slot = _make_slot(seq=10, o2=112.0, ph=3.1, biomass=20.0, weight=2.0)
        verdict = self.guard.evaluate_slot(drift_slot)
        self.assertEqual(verdict.status, "DOWNWEIGHTED")
        self.assertIn("O2_PROBE_DRIFT_SPIKE", verdict.flags)
        self.assertAlmostEqual(verdict.adjusted_weight, 0.1, places=12)

    def test_physical_bound_violation_rejected_with_zero_weight(self) -> None:
        impossible_sugar = _make_slot(seq=11, sugar=650.0, weight=1.5)
        impossible_ph = _make_slot(seq=12, ph=9.5, weight=1.5)
        v1 = self.guard.evaluate_slot(impossible_sugar)
        v2 = self.guard.evaluate_slot(impossible_ph)
        self.assertEqual(v1.status, "REJECTED")
        self.assertEqual(v1.adjusted_weight, 0.0)
        self.assertIn("OUT_OF_BOUNDS:residual_sugar_g_l", v1.flags)
        self.assertEqual(v2.status, "REJECTED")
        self.assertIn("OUT_OF_BOUNDS:broth_ph", v2.flags)

    def test_sentinel_missing_value_not_rejected_as_bound_violation(self) -> None:
        slot = _make_slot(seq=13, sugar=-999.0, o2=35.0, ph=3.0, biomass=21.0, weight=1.0)
        verdict = self.guard.evaluate_slot(slot)
        self.assertEqual(verdict.status, "PASS")
        self.assertEqual(verdict.adjusted_weight, 1.0)

    def test_padding_slot_rejected_cleanly(self) -> None:
        pad = _make_slot(seq=14, is_padding=True, weight=0.0)
        verdict = self.guard.evaluate_slot(pad)
        self.assertEqual(verdict.status, "REJECTED")
        self.assertEqual(verdict.adjusted_weight, 0.0)
        self.assertEqual(verdict.reason, "PADDING_SLOT")

    def test_policy_hot_update_and_validation(self) -> None:
        updated = self.guard.update_policy(
            {
                "rule_version": "guard-v2",
                "contamination_triggers": {"downweight_factor": 0.15},
            }
        )
        self.assertEqual(updated.rule_version, "guard-v2")
        self.assertAlmostEqual(updated.downweight_factor, 0.15, places=12)
        contam = _make_slot(seq=15, o2=110.0, weight=1.0)
        self.assertAlmostEqual(self.guard.evaluate_slot(contam).adjusted_weight, 0.15, places=12)

        with self.assertRaises(ValueError):
            self.guard.update_policy({"contamination_triggers": {"downweight_factor": 1.5}})


if __name__ == "__main__":
    unittest.main()
