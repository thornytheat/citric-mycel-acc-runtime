"""Spores guard service: contamination spike downweighting, physical boundary checks, and tail retention."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from citric_mycel_acc.broth_capture.contracts import MaskedBrothSlot
from citric_mycel_acc.spores_guard.contracts import GuardPolicy, GuardSummary, GuardVerdict
from citric_mycel_acc.sugar_rescale.contracts import DEFAULT_SENTINELS


class SporesGuardService:
    """Adjudicates broth slots against physical limits, contamination spikes, and high-sugar tails."""

    def __init__(self, policy: GuardPolicy | None = None, sentinels: Iterable[float] = DEFAULT_SENTINELS) -> None:
        self._policy = policy or GuardPolicy.default_policy()
        self._sentinels = tuple(float(s) for s in sentinels)

    @classmethod
    def from_json_file(cls, path: str | Path) -> SporesGuardService:
        return cls(policy=GuardPolicy.from_dict(json.loads(Path(path).read_text(encoding="utf-8"))))

    @property
    def policy(self) -> GuardPolicy:
        return self._policy

    def update_policy(self, patch: Mapping[str, Any]) -> GuardPolicy:
        merged = self._policy.to_dict()
        if "rule_version" in patch:
            merged["rule_version"] = str(patch["rule_version"])
        for nested_key in ("physical_bounds", "contamination_triggers", "high_sugar_tail_policy"):
            if nested_key in patch and isinstance(patch[nested_key], Mapping):
                merged[nested_key].update(patch[nested_key])
        updated = GuardPolicy.from_dict(merged)
        if not (0.0 <= updated.downweight_factor <= 1.0):
            raise ValueError("downweight_factor must lie in [0.0, 1.0]")
        if not (0.0 < updated.tail_preserved_weight_floor <= 1.0):
            raise ValueError("tail_preserved_weight_floor must lie in (0.0, 1.0]")
        self._policy = updated
        return self._policy

    def _is_sentinel_or_missing(self, value: float | None) -> bool:
        if value is None or not math.isfinite(value):
            return True
        return any(math.isclose(value, marker, rel_tol=0.0, abs_tol=1e-9) for marker in self._sentinels)

    def _check_physical_bounds(self, slot: MaskedBrothSlot) -> list[str]:
        values: dict[str, float | None] = slot.sample.feature_map()
        values["dry_biomass_g_l"] = slot.sample.dry_biomass_g_l
        violations: list[str] = []
        for field_name, (low, high) in self._policy.physical_bounds.items():
            val = values.get(field_name)
            if not self._is_sentinel_or_missing(val):
                assert val is not None
                if val < low or val > high:
                    violations.append(f"OUT_OF_BOUNDS:{field_name}")
        return violations

    def _is_high_sugar_tail(self, slot: MaskedBrothSlot) -> bool:
        s, p = slot.sample, self._policy
        fields = (s.residual_sugar_g_l, s.dissolved_o2_pct, s.agitation_kw_m3, s.dry_biomass_g_l)
        if any(self._is_sentinel_or_missing(v) for v in fields):
            return False
        sugar, o2, agit, biomass = fields
        assert sugar is not None and o2 is not None and agit is not None and biomass is not None
        return (
            p.tail_min_sugar <= sugar <= p.tail_max_sugar
            and o2 >= p.tail_min_o2
            and agit >= p.tail_min_agitation
            and biomass >= p.tail_min_biomass
        )

    def _detect_contamination_flags(self, slot: MaskedBrothSlot) -> list[str]:
        s, p = slot.sample, self._policy
        flags: list[str] = []
        o2 = None if self._is_sentinel_or_missing(s.dissolved_o2_pct) else s.dissolved_o2_pct
        ph = None if self._is_sentinel_or_missing(s.broth_ph) else s.broth_ph
        sugar = None if self._is_sentinel_or_missing(s.residual_sugar_g_l) else s.residual_sugar_g_l
        biomass = None if self._is_sentinel_or_missing(s.dry_biomass_g_l) else s.dry_biomass_g_l

        if o2 is not None and o2 >= p.probe_drift_o2_spike:
            flags.append("O2_PROBE_DRIFT_SPIKE")
        if ph is not None and o2 is not None and ph <= p.ph_floor_with_low_o2 and o2 <= p.low_o2_pct_threshold:
            flags.append("ACIDIC_ANOXIC_CONTAMINATION")
        if o2 is not None and sugar is not None and biomass is not None and o2 <= p.low_o2_pct_threshold and sugar >= p.high_sugar_g_l_threshold and biomass < 8.0:
            flags.append("STALLED_SUGAR_CONTAMINATION")
        return flags

    def evaluate_slot(self, slot: MaskedBrothSlot) -> GuardVerdict:
        orig_w = float(slot.effective_weight)
        key, tank = slot.canonical_key, slot.sample.tank_id
        if not slot.is_valid or orig_w <= 0.0:
            return GuardVerdict(key, tank, "REJECTED", slot.mask_reason, orig_w, 0.0, (slot.mask_reason,))

        bound_violations = self._check_physical_bounds(slot)
        if bound_violations:
            return GuardVerdict(key, tank, "REJECTED", "PHYSICAL_BOUND_VIOLATION", orig_w, 0.0, tuple(bound_violations))

        contam_flags = self._detect_contamination_flags(slot)
        if contam_flags:
            return GuardVerdict(key, tank, "DOWNWEIGHTED", contam_flags[0], orig_w, orig_w * self._policy.downweight_factor, tuple(contam_flags))

        if self._is_high_sugar_tail(slot):
            preserved_w = max(orig_w * self._policy.tail_preserved_weight_floor, orig_w)
            return GuardVerdict(key, tank, "TAIL_PRESERVED", "HIGH_SUGAR_FED_BATCH_TAIL", orig_w, preserved_w, ("HIGH_SUGAR_TAIL",))

        return GuardVerdict(key, tank, "PASS", "NOMINAL_AERATION", orig_w, orig_w, ())

    def evaluate_batch(self, slots: Sequence[MaskedBrothSlot]) -> GuardSummary:
        verdicts = tuple(self.evaluate_slot(slot) for slot in slots)
        return GuardSummary(
            rule_version=self._policy.rule_version,
            total_evaluated=len(verdicts),
            passed_count=sum(1 for v in verdicts if v.status == "PASS"),
            tail_preserved_count=sum(1 for v in verdicts if v.status == "TAIL_PRESERVED"),
            downweighted_count=sum(1 for v in verdicts if v.status == "DOWNWEIGHTED"),
            rejected_count=sum(1 for v in verdicts if v.status == "REJECTED"),
            verdicts=verdicts,
            adjusted_weights=tuple(v.adjusted_weight for v in verdicts),
        )
