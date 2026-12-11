"""Public data contracts for fermentation contamination guarding and tail-regime preservation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class GuardPolicy:
    """Configurable physical bounds, contamination triggers, and high-sugar tail retention rules."""

    rule_version: str
    physical_bounds: dict[str, tuple[float, float]]
    ph_floor_with_low_o2: float
    low_o2_pct_threshold: float
    high_sugar_g_l_threshold: float
    probe_drift_o2_spike: float
    downweight_factor: float
    tail_min_sugar: float
    tail_max_sugar: float
    tail_min_o2: float
    tail_min_agitation: float
    tail_min_biomass: float
    tail_preserved_weight_floor: float

    @classmethod
    def default_policy(cls) -> GuardPolicy:
        return cls(
            rule_version="guard-v1",
            physical_bounds={
                "residual_sugar_g_l": (0.0, 420.0), "aeration_vvm": (0.05, 3.5),
                "agitation_kw_m3": (0.1, 15.0), "dissolved_o2_pct": (1.0, 120.0),
                "broth_ph": (1.5, 6.8), "dry_biomass_g_l": (0.0, 85.0),
            },
            ph_floor_with_low_o2=2.0, low_o2_pct_threshold=6.0, high_sugar_g_l_threshold=210.0,
            probe_drift_o2_spike=105.0, downweight_factor=0.05, tail_min_sugar=180.0,
            tail_max_sugar=360.0, tail_min_o2=18.0, tail_min_agitation=1.8,
            tail_min_biomass=24.0, tail_preserved_weight_floor=0.75,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GuardPolicy:
        base = cls.default_policy()
        bounds = dict(base.physical_bounds)
        for key, pair in (data.get("physical_bounds") or {}).items():
            bounds[str(key)] = (float(pair[0]), float(pair[1]))
        contam = data.get("contamination_triggers") or {}
        tail = data.get("high_sugar_tail_policy") or {}
        return cls(
            rule_version=str(data.get("rule_version", base.rule_version)),
            physical_bounds=bounds,
            ph_floor_with_low_o2=float(contam.get("ph_floor_with_low_o2", base.ph_floor_with_low_o2)),
            low_o2_pct_threshold=float(contam.get("low_o2_pct_threshold", base.low_o2_pct_threshold)),
            high_sugar_g_l_threshold=float(contam.get("high_sugar_g_l_threshold", base.high_sugar_g_l_threshold)),
            probe_drift_o2_spike=float(contam.get("probe_drift_o2_spike", base.probe_drift_o2_spike)),
            downweight_factor=float(contam.get("downweight_factor", base.downweight_factor)),
            tail_min_sugar=float(tail.get("min_sugar_g_l", base.tail_min_sugar)),
            tail_max_sugar=float(tail.get("max_sugar_g_l", base.tail_max_sugar)),
            tail_min_o2=float(tail.get("min_o2_pct", base.tail_min_o2)),
            tail_min_agitation=float(tail.get("min_agitation_kw_m3", base.tail_min_agitation)),
            tail_min_biomass=float(tail.get("min_dry_biomass_g_l", base.tail_min_biomass)),
            tail_preserved_weight_floor=float(tail.get("preserved_weight_floor", base.tail_preserved_weight_floor)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "physical_bounds": {k: [v[0], v[1]] for k, v in self.physical_bounds.items()},
            "contamination_triggers": {
                "ph_floor_with_low_o2": self.ph_floor_with_low_o2,
                "low_o2_pct_threshold": self.low_o2_pct_threshold,
                "high_sugar_g_l_threshold": self.high_sugar_g_l_threshold,
                "probe_drift_o2_spike": self.probe_drift_o2_spike,
                "downweight_factor": self.downweight_factor,
            },
            "high_sugar_tail_policy": {
                "min_sugar_g_l": self.tail_min_sugar, "max_sugar_g_l": self.tail_max_sugar,
                "min_o2_pct": self.tail_min_o2, "min_agitation_kw_m3": self.tail_min_agitation,
                "min_dry_biomass_g_l": self.tail_min_biomass,
                "preserved_weight_floor": self.tail_preserved_weight_floor,
            },
        }


@dataclass(frozen=True)
class GuardVerdict:
    """Auditable per-slot decision emitted by SporesGuardService."""

    canonical_key: tuple[str, int, int]
    tank_id: str
    status: str
    reason: str
    original_weight: float
    adjusted_weight: float
    flags: tuple[str, ...]


@dataclass(frozen=True)
class GuardSummary:
    """Batch-level summary of contamination interceptions and preserved tail samples."""

    rule_version: str
    total_evaluated: int
    passed_count: int
    tail_preserved_count: int
    downweighted_count: int
    rejected_count: int
    verdicts: tuple[GuardVerdict, ...]
    adjusted_weights: tuple[float, ...]
