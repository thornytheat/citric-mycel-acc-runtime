"""Public data contracts for submerged aerated citric acid broth sampling capture."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

FEATURE_NAMES: tuple[str, ...] = (
    "residual_sugar_g_l",
    "aeration_vvm",
    "agitation_kw_m3",
    "dissolved_o2_pct",
    "broth_ph",
)


def _optional_float(value: Any) -> float | None:
    return None if value is None or value == "" else float(value)


@dataclass(frozen=True)
class GrowthWindow:
    """Half-open fermentation growth window [start_ts, end_ts) in Unix seconds."""

    start_ts: int
    end_ts: int

    def __post_init__(self) -> None:
        if self.end_ts <= self.start_ts:
            raise ValueError(f"GrowthWindow requires end_ts > start_ts, got [{self.start_ts}, {self.end_ts})")

    def contains(self, timestamp: int) -> bool:
        return self.start_ts <= timestamp < self.end_ts

    def duration_seconds(self) -> int:
        return self.end_ts - self.start_ts


@dataclass(frozen=True)
class BrothSample:
    """Single fed-batch sampling observation from an aerated citric acid fermenter."""

    tank_id: str
    harvest_ts: int
    sample_seq: int
    formula_version: str
    residual_sugar_g_l: float | None
    aeration_vvm: float | None
    agitation_kw_m3: float | None
    dissolved_o2_pct: float | None
    broth_ph: float | None
    dry_biomass_g_l: float | None
    sample_weight: float = 1.0
    is_padding: bool = False
    extras: dict[str, float] = field(default_factory=dict)

    def canonical_key(self) -> tuple[str, int, int]:
        return (self.tank_id, self.harvest_ts, self.sample_seq)

    def feature_values(self) -> tuple[float | None, ...]:
        return (self.residual_sugar_g_l, self.aeration_vvm, self.agitation_kw_m3, self.dissolved_o2_pct, self.broth_ph)

    def feature_map(self) -> dict[str, float | None]:
        return dict(zip(FEATURE_NAMES, self.feature_values()))

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any], default_formula: str = "citric-f2026.1") -> BrothSample:
        raw_extras = payload.get("extras") or {}
        return cls(
            tank_id=str(payload.get("tank_id", "TANK-00")),
            harvest_ts=int(payload.get("harvest_ts", 0)),
            sample_seq=int(payload.get("sample_seq", 0)),
            formula_version=str(payload.get("formula_version") or default_formula),
            residual_sugar_g_l=_optional_float(payload.get("residual_sugar_g_l")),
            aeration_vvm=_optional_float(payload.get("aeration_vvm")),
            agitation_kw_m3=_optional_float(payload.get("agitation_kw_m3")),
            dissolved_o2_pct=_optional_float(payload.get("dissolved_o2_pct")),
            broth_ph=_optional_float(payload.get("broth_ph")),
            dry_biomass_g_l=_optional_float(payload.get("dry_biomass_g_l")),
            sample_weight=float(payload.get("sample_weight", 1.0)),
            is_padding=bool(payload.get("is_padding", False)),
            extras={str(k): float(v) for k, v in raw_extras.items()},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tank_id": self.tank_id, "harvest_ts": self.harvest_ts, "sample_seq": self.sample_seq,
            "formula_version": self.formula_version, "residual_sugar_g_l": self.residual_sugar_g_l,
            "aeration_vvm": self.aeration_vvm, "agitation_kw_m3": self.agitation_kw_m3,
            "dissolved_o2_pct": self.dissolved_o2_pct, "broth_ph": self.broth_ph,
            "dry_biomass_g_l": self.dry_biomass_g_l, "sample_weight": self.sample_weight,
            "is_padding": self.is_padding, "extras": dict(self.extras),
        }


@dataclass(frozen=True)
class MaskedBrothSlot:
    """Capture-stage slot carrying deterministic validity mask and effective prior weight."""

    sample: BrothSample
    is_valid: bool
    effective_weight: float
    mask_reason: str
    canonical_key: tuple[str, int, int]


@dataclass(frozen=True)
class MicroBatchSlice:
    """Deterministic canonically ordered micro-batch slice."""

    slice_id: str
    formula_version: str
    slots: tuple[MaskedBrothSlot, ...]
    valid_count: int
    padded_count: int
    total_weight: float


@dataclass(frozen=True)
class CaptureReport:
    """Summary of growth-window trimming and slot masking over an ingested batch."""

    total_received: int
    in_window_count: int
    trimmed_out_count: int
    valid_count: int
    masked_count: int
    dropped_reasons: dict[str, int]
    slots: tuple[MaskedBrothSlot, ...]
