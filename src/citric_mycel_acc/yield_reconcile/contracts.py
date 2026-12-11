"""Public data contracts for biomass residual reconciliation, invariance checks, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ResidualMetrics:
    """Weighted prediction error metrics for mycelial dry-weight regression."""

    sample_count: int
    total_weight: float
    weighted_mae: float
    weighted_rmse: float
    mean_bias: float
    max_abs_error: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count, "total_weight": round(self.total_weight, 8),
            "weighted_mae": round(self.weighted_mae, 8), "weighted_rmse": round(self.weighted_rmse, 8),
            "mean_bias": round(self.mean_bias, 8), "max_abs_error": round(self.max_abs_error, 8),
        }


@dataclass(frozen=True)
class ReconciliationReport:
    """Pre-step vs post-step biomass yield residual reconciliation summary."""

    formula_version: str
    checkpoint_rev: int
    before_metrics: ResidualMetrics
    after_metrics: ResidualMetrics
    rmse_delta: float
    improved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "formula_version": self.formula_version, "checkpoint_rev": self.checkpoint_rev,
            "before": self.before_metrics.to_dict(), "after": self.after_metrics.to_dict(),
            "rmse_delta": round(self.rmse_delta, 8), "improved": self.improved,
        }


@dataclass(frozen=True)
class FiveWayInvarianceReport:
    """Numerical parity report across single, micro-batch, full-batch, shuffled, and sharded modes."""

    formula_version: str
    sample_count: int
    modes_checked: tuple[str, ...]
    max_weight_diff: float
    max_bias_diff: float
    max_grad_diff: float
    max_moment_diff: float
    tolerance: float
    is_invariant: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "formula_version": self.formula_version, "sample_count": self.sample_count,
            "modes_checked": list(self.modes_checked), "max_weight_diff": self.max_weight_diff,
            "max_bias_diff": self.max_bias_diff, "max_grad_diff": self.max_grad_diff,
            "max_moment_diff": self.max_moment_diff, "tolerance": self.tolerance, "is_invariant": self.is_invariant,
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Linear-time throughput, P95 slice latency, and tracemalloc peak memory metrics."""

    samples: int
    batch_size: int
    elapsed_ms: float
    throughput_samples_per_sec: float
    p95_ms: float
    peak_kb: float
    valid_count: int
    invariance_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "samples": self.samples, "batch_size": self.batch_size, "elapsed_ms": round(self.elapsed_ms, 4),
            "throughput_samples_per_sec": round(self.throughput_samples_per_sec, 2),
            "p95_ms": round(self.p95_ms, 4), "peak_kb": round(self.peak_kb, 2),
            "valid_count": self.valid_count, "invariance_passed": self.invariance_passed,
        }
