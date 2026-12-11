"""Public data contracts for formula-version-locked mycelial biomass regression stepping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class OptimizerConfig:
    """Hyperparameters for weighted ridge regression micro-batch gradient stepping."""

    learning_rate: float = 0.08
    ridge_lambda: float = 0.01
    momentum_beta: float = 0.65
    grad_clip_norm: float = 12.0
    precision_digits: int = 50

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0 or self.ridge_lambda < 0.0 or not (0.0 <= self.momentum_beta < 1.0) or self.grad_clip_norm <= 0.0:
            raise ValueError("Invalid OptimizerConfig hyperparameters")


@dataclass(frozen=True)
class BiomassModelState:
    """Immutable snapshot of formula-locked linear weights, bias, and optimizer momentum."""

    formula_version: str
    weights: tuple[float, ...]
    bias: float
    momentum_w: tuple[float, ...]
    momentum_b: float
    step_count: int = 0
    version_switches: int = 0

    @classmethod
    def initial(cls, formula_version: str, feature_dim: int = 5) -> BiomassModelState:
        zeros = tuple(0.0 for _ in range(feature_dim))
        return cls(formula_version, zeros, 0.0, zeros, 0.0, 0, 0)

    def predict_one(self, features: Sequence[float]) -> float:
        if len(features) != len(self.weights):
            raise ValueError(f"Feature dimension mismatch: expected {len(self.weights)}, got {len(features)}")
        return sum(w * x for w, x in zip(self.weights, features)) + self.bias

    def to_dict(self) -> dict[str, Any]:
        return {
            "formula_version": self.formula_version, "weights": list(self.weights), "bias": self.bias,
            "momentum_w": list(self.momentum_w), "momentum_b": self.momentum_b,
            "step_count": self.step_count, "version_switches": self.version_switches,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BiomassModelState:
        return cls(
            str(data["formula_version"]), tuple(float(v) for v in data["weights"]), float(data["bias"]),
            tuple(float(v) for v in data["momentum_w"]), float(data["momentum_b"]),
            int(data.get("step_count", 0)), int(data.get("version_switches", 0)),
        )


@dataclass(frozen=True)
class AccumulatedGradBuffer:
    """Inspectable view of pending micro-batch gradient numerators before commit."""

    formula_version: str
    accumulated_slices: int
    valid_count: int
    masked_skipped: int
    total_weight: str
    grad_w_num: tuple[str, ...]
    grad_b_num: str


@dataclass(frozen=True)
class StepResult:
    """Result of committing accumulated micro-batch gradients into a model update."""

    previous_state: BiomassModelState
    new_state: BiomassModelState
    raw_grad_w: tuple[float, ...]
    raw_grad_b: float
    clipped_grad_w: tuple[float, ...]
    clipped_grad_b: float
    grad_norm_before_clip: float
    was_clipped: bool
    total_effective_weight: float
    valid_sample_count: int
    version_reset_triggered: bool
