"""Public data contracts for versioned broth feature rescaling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

DEFAULT_SENTINELS: tuple[float, ...] = (-999.0, -9999.0, -1e9)


@dataclass(frozen=True)
class FeatureScaleParam:
    """Scale parameters for one broth feature with decimal power pre-scaling."""

    name: str
    scale_exp: int
    mean_scaled: float
    std_scaled: float
    valid_count: int
    missing_count: int
    is_degenerate: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "scale_exp": self.scale_exp, "mean_scaled": self.mean_scaled,
            "std_scaled": self.std_scaled, "valid_count": self.valid_count,
            "missing_count": self.missing_count, "is_degenerate": self.is_degenerate,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FeatureScaleParam:
        return cls(
            str(data["name"]), int(data["scale_exp"]), float(data["mean_scaled"]), float(data["std_scaled"]),
            int(data["valid_count"]), int(data["missing_count"]), bool(data["is_degenerate"]),
        )


@dataclass(frozen=True)
class ScalerRecipe:
    """Versioned immutable scaling recipe locked to a fermentation formula version."""

    recipe_version: str
    formula_version: str
    feature_names: tuple[str, ...]
    params: tuple[FeatureScaleParam, ...]
    sentinels: tuple[float, ...] = DEFAULT_SENTINELS
    degenerate_features: tuple[str, ...] = ()

    def param_for(self, name: str) -> FeatureScaleParam:
        for param in self.params:
            if param.name == name:
                return param
        raise KeyError(f"Unknown feature in ScalerRecipe: {name}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version,
            "formula_version": self.formula_version,
            "feature_names": list(self.feature_names),
            "params": [p.to_dict() for p in self.params],
            "sentinels": list(self.sentinels),
            "degenerate_features": list(self.degenerate_features),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScalerRecipe:
        return cls(
            recipe_version=str(data["recipe_version"]),
            formula_version=str(data["formula_version"]),
            feature_names=tuple(str(x) for x in data["feature_names"]),
            params=tuple(FeatureScaleParam.from_dict(p) for p in data["params"]),
            sentinels=tuple(float(s) for s in data.get("sentinels", DEFAULT_SENTINELS)),
            degenerate_features=tuple(str(x) for x in data.get("degenerate_features", ())),
        )


@dataclass(frozen=True)
class ScaledBrothSample:
    """Standardized broth observation with explicit missingness mask and validity flags."""

    canonical_key: tuple[str, int, int]
    tank_id: str
    harvest_ts: int
    sample_seq: int
    formula_version: str
    features: tuple[float, ...]
    missing_mask: tuple[bool, ...]
    target_biomass: float
    effective_weight: float
    is_valid: bool
    recipe_version: str
