"""Spores guard subpackage: contamination anomaly downweighting, physical limits, and tail preservation."""

from citric_mycel_acc.spores_guard.contracts import (
    GuardPolicy,
    GuardSummary,
    GuardVerdict,
)
from citric_mycel_acc.spores_guard.service import SporesGuardService

__all__ = [
    "GuardPolicy",
    "GuardSummary",
    "GuardVerdict",
    "SporesGuardService",
]
