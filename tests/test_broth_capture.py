"""Unit tests for broth_capture: window trimming, slot masking, canonical ordering, and micro-batching."""

from __future__ import annotations

import math
import unittest

from citric_mycel_acc.broth_capture import (
    BrothCaptureService,
    BrothSample,
    GrowthWindow,
)


def _sample(
    tank_id: str = "TANK-A01",
    ts: int = 1000,
    seq: int = 1,
    sugar: float | None = 120.0,
    biomass: float | None = 22.5,
    weight: float = 1.0,
    is_padding: bool = False,
    formula: str = "citric-f2026.1",
) -> BrothSample:
    return BrothSample(
        tank_id=tank_id,
        harvest_ts=ts,
        sample_seq=seq,
        formula_version=formula,
        residual_sugar_g_l=sugar,
        aeration_vvm=1.1,
        agitation_kw_m3=2.5,
        dissolved_o2_pct=38.0,
        broth_ph=3.1,
        dry_biomass_g_l=biomass,
        sample_weight=weight,
        is_padding=is_padding,
    )


class TestBrothCapture(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = BrothCaptureService()

    def test_growth_window_half_open_boundary_trim(self) -> None:
        window = GrowthWindow(start_ts=1000, end_ts=2000)
        samples = [
            _sample(ts=999, seq=1),
            _sample(ts=1000, seq=2),
            _sample(ts=1500, seq=3),
            _sample(ts=1999, seq=4),
            _sample(ts=2000, seq=5),
            _sample(ts=2500, seq=6),
        ]
        report = self.svc.trim_and_mask(samples, window=window)
        self.assertEqual(report.in_window_count, 3)
        self.assertEqual(report.trimmed_out_count, 3)
        kept_ts = [slot.sample.harvest_ts for slot in report.slots]
        self.assertEqual(kept_ts, [1000, 1500, 1999])
        self.assertEqual(report.dropped_reasons["BEFORE_WINDOW"], 1)
        self.assertEqual(report.dropped_reasons["AT_OR_AFTER_WINDOW_END"], 2)

    def test_padded_slots_masked_from_valid_stream(self) -> None:
        samples = [
            _sample(seq=1, weight=1.5),
            _sample(seq=2, is_padding=True, weight=1.0),
            _sample(seq=3, weight=0.0),
            _sample(seq=4, biomass=math.nan),
            _sample(seq=5, weight=2.0),
        ]
        report = self.svc.trim_and_mask(samples)
        self.assertEqual(report.valid_count, 2)
        self.assertEqual(report.masked_count, 3)
        self.assertEqual(report.dropped_reasons["PADDING_SLOT"], 1)
        self.assertEqual(report.dropped_reasons["NON_POSITIVE_WEIGHT"], 1)
        self.assertEqual(report.dropped_reasons["INVALID_TARGET"], 1)
        for slot in report.slots:
            if not slot.is_valid:
                self.assertEqual(slot.effective_weight, 0.0)

    def test_empty_feature_row_is_masked(self) -> None:
        empty = BrothSample(
            tank_id="TANK-A02",
            harvest_ts=1200,
            sample_seq=9,
            formula_version="citric-f2026.1",
            residual_sugar_g_l=None,
            aeration_vvm=None,
            agitation_kw_m3=math.inf,
            dissolved_o2_pct=math.nan,
            broth_ph=None,
            dry_biomass_g_l=18.0,
        )
        slot = self.svc.evaluate_slot(empty)
        self.assertFalse(slot.is_valid)
        self.assertEqual(slot.mask_reason, "EMPTY_FEATURES")
        self.assertEqual(slot.effective_weight, 0.0)

    def test_canonical_sorting_and_fingerprint_order_invariant(self) -> None:
        s1 = _sample(tank_id="TANK-B01", ts=1200, seq=2, sugar=110.0)
        s2 = _sample(tank_id="TANK-A01", ts=1100, seq=1, sugar=130.0)
        s3 = _sample(tank_id="TANK-A01", ts=1100, seq=3, sugar=140.0)
        pad = _sample(tank_id="__PAD__", ts=1150, seq=9, is_padding=True)

        rep_a = self.svc.trim_and_mask([s1, s2, s3])
        rep_b = self.svc.trim_and_mask([s3, pad, s1, s2])
        keys_a = [slot.canonical_key for slot in rep_a.slots if slot.is_valid]
        keys_b = [slot.canonical_key for slot in rep_b.slots if slot.is_valid]
        self.assertEqual(keys_a, keys_b)
        self.assertEqual(keys_a[0], ("TANK-A01", 1100, 1))

        fp_a = self.svc.compute_batch_fingerprint(rep_a.slots, "citric-f2026.1")
        fp_b = self.svc.compute_batch_fingerprint(rep_b.slots, "citric-f2026.1")
        self.assertEqual(fp_a, fp_b)

    def test_microbatch_split_with_padding_preserves_valid_weight(self) -> None:
        samples = [_sample(seq=i, weight=1.25) for i in range(5)]
        report = self.svc.trim_and_mask(samples)
        slices = self.svc.split_microbatches(report.slots, batch_size=4, pad_to_multiple=True)
        self.assertEqual(len(slices), 2)
        self.assertEqual(slices[0].valid_count, 4)
        self.assertEqual(slices[0].padded_count, 0)
        self.assertEqual(slices[1].valid_count, 1)
        self.assertEqual(slices[1].padded_count, 3)
        self.assertAlmostEqual(sum(sl.total_weight for sl in slices), 6.25, places=12)

    def test_partition_by_tower_and_invalid_window_guard(self) -> None:
        with self.assertRaises(ValueError):
            GrowthWindow(start_ts=2000, end_ts=2000)
        samples = [
            _sample(tank_id="TANK-C", seq=2),
            _sample(tank_id="TANK-A", seq=1),
            _sample(tank_id="TANK-C", seq=1),
        ]
        rep = self.svc.trim_and_mask(samples)
        towers = self.svc.partition_by_tower(rep.slots)
        self.assertEqual(list(towers.keys()), ["tower:TANK-A", "tower:TANK-C"])
        self.assertEqual([s.sample.sample_seq for s in towers["tower:TANK-C"]], [1, 2])


if __name__ == "__main__":
    unittest.main()
