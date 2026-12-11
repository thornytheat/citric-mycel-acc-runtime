"""Public data contracts for deterministic multi-tower sufficient moment reduction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

DEFAULT_PRECISION_DIGITS: int = 50


@dataclass(frozen=True)
class TowerMomentShard:
    """Associative, anchor-shifted high-precision sufficient statistics for one shard."""

    shard_id: str
    formula_version: str
    feature_dim: int
    valid_count: int
    total_weight: str
    min_canonical_key: tuple[str, int, int] | None
    anchor_x: tuple[str, ...]
    anchor_y: str
    sum_dx: tuple[str, ...]
    sum_dy: str
    sum_dxx: tuple[tuple[str, ...], ...]
    sum_dxy: tuple[str, ...]
    sum_dyy: str
    canonical_digest: str

    def is_empty(self) -> bool:
        return self.valid_count == 0 or self.total_weight == "0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id, "formula_version": self.formula_version, "feature_dim": self.feature_dim,
            "valid_count": self.valid_count, "total_weight": self.total_weight,
            "min_canonical_key": list(self.min_canonical_key) if self.min_canonical_key else None,
            "anchor_x": list(self.anchor_x), "anchor_y": self.anchor_y, "sum_dx": list(self.sum_dx),
            "sum_dy": self.sum_dy, "sum_dxx": [list(row) for row in self.sum_dxx],
            "sum_dxy": list(self.sum_dxy), "sum_dyy": self.sum_dyy, "canonical_digest": self.canonical_digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TowerMomentShard:
        raw_key = data.get("min_canonical_key")
        min_key = (str(raw_key[0]), int(raw_key[1]), int(raw_key[2])) if raw_key is not None else None
        return cls(
            str(data["shard_id"]), str(data["formula_version"]), int(data["feature_dim"]),
            int(data["valid_count"]), str(data["total_weight"]), min_key,
            tuple(str(v) for v in data["anchor_x"]), str(data["anchor_y"]),
            tuple(str(v) for v in data["sum_dx"]), str(data["sum_dy"]),
            tuple(tuple(str(c) for c in row) for row in data["sum_dxx"]),
            tuple(str(v) for v in data["sum_dxy"]), str(data["sum_dyy"]), str(data["canonical_digest"]),
        )


@dataclass(frozen=True)
class MomentSummary:
    """Float-projected weighted first and second central moments extracted from a shard."""

    formula_version: str
    valid_count: int
    total_weight: float
    mean_x: tuple[float, ...]
    variance_x: tuple[float, ...]
    mean_y: float
    variance_y: float
    covariance_xy: tuple[float, ...]
    canonical_digest: str
