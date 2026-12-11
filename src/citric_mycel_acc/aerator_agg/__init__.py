"""Aerator aggregation subpackage: deterministic canonical-key high-precision moment reduction."""

from citric_mycel_acc.aerator_agg.contracts import (
    DEFAULT_PRECISION_DIGITS,
    MomentSummary,
    TowerMomentShard,
)
from citric_mycel_acc.aerator_agg.service import AeratorAggService

__all__ = [
    "DEFAULT_PRECISION_DIGITS",
    "MomentSummary",
    "TowerMomentShard",
    "AeratorAggService",
]
