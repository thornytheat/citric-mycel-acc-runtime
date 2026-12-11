"""Broth capture service: window trimming, padding/empty slot masking, and deterministic batching."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable, Mapping, Sequence

from citric_mycel_acc.broth_capture.contracts import (
    BrothSample,
    CaptureReport,
    GrowthWindow,
    MaskedBrothSlot,
    MicroBatchSlice,
)


def _is_finite_number(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def _canonical_tie_key(sample: BrothSample) -> tuple[Any, ...]:
    vals = tuple("" if v is None else (f"{v:.12g}" if math.isfinite(v) else str(v)) for v in sample.feature_values())
    y = sample.dry_biomass_g_l
    target = "" if y is None else (f"{y:.12g}" if math.isfinite(y) else str(y))
    return (sample.tank_id, sample.harvest_ts, sample.sample_seq, sample.formula_version, int(sample.is_padding), target, vals)


class BrothCaptureService:
    """Ingests citric acid fed-batch broth records into canonically ordered masked slots."""

    def __init__(self, default_formula: str = "citric-f2026.1") -> None:
        self._default_formula = default_formula

    def ingest_raw(
        self,
        records: Iterable[Mapping[str, Any] | BrothSample],
        window: GrowthWindow | None = None,
        default_formula: str | None = None,
    ) -> CaptureReport:
        formula = default_formula or self._default_formula
        parsed = [item if isinstance(item, BrothSample) else BrothSample.from_mapping(item, default_formula=formula) for item in records]
        return self.trim_and_mask(parsed, window=window)

    def evaluate_slot(self, sample: BrothSample) -> MaskedBrothSlot:
        key = sample.canonical_key()
        if sample.is_padding:
            return MaskedBrothSlot(sample, False, 0.0, "PADDING_SLOT", key)
        if not math.isfinite(sample.sample_weight) or sample.sample_weight <= 0.0:
            return MaskedBrothSlot(sample, False, 0.0, "NON_POSITIVE_WEIGHT", key)
        if not _is_finite_number(sample.dry_biomass_g_l):
            return MaskedBrothSlot(sample, False, 0.0, "INVALID_TARGET", key)
        if not any(_is_finite_number(v) for v in sample.feature_values()):
            return MaskedBrothSlot(sample, False, 0.0, "EMPTY_FEATURES", key)
        return MaskedBrothSlot(sample, True, float(sample.sample_weight), "OK", key)

    def trim_and_mask(self, samples: Sequence[BrothSample], window: GrowthWindow | None = None) -> CaptureReport:
        in_window: list[BrothSample] = []
        dropped_reasons: dict[str, int] = {}
        trimmed_out = 0
        for sample in samples:
            if window is not None and not window.contains(sample.harvest_ts):
                trimmed_out += 1
                reason = "BEFORE_WINDOW" if sample.harvest_ts < window.start_ts else "AT_OR_AFTER_WINDOW_END"
                dropped_reasons[reason] = dropped_reasons.get(reason, 0) + 1
                continue
            in_window.append(sample)

        ordered = sorted(in_window, key=_canonical_tie_key)
        slots: list[MaskedBrothSlot] = []
        valid_count = 0
        masked_count = 0
        for sample in ordered:
            slot = self.evaluate_slot(sample)
            slots.append(slot)
            if slot.is_valid:
                valid_count += 1
            else:
                masked_count += 1
                dropped_reasons[slot.mask_reason] = dropped_reasons.get(slot.mask_reason, 0) + 1

        return CaptureReport(
            total_received=len(samples),
            in_window_count=len(in_window),
            trimmed_out_count=trimmed_out,
            valid_count=valid_count,
            masked_count=masked_count,
            dropped_reasons=dropped_reasons,
            slots=tuple(slots),
        )

    def make_padding_slot(self, formula_version: str, seq_index: int) -> MaskedBrothSlot:
        sample = BrothSample(
            "__PAD__", 0, seq_index, formula_version, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, sample_weight=0.0, is_padding=True
        )
        return MaskedBrothSlot(sample, False, 0.0, "PADDING_SLOT", sample.canonical_key())

    def split_microbatches(
        self,
        slots: Sequence[MaskedBrothSlot],
        batch_size: int,
        formula_version: str | None = None,
        pad_to_multiple: bool = False,
        prefix: str = "mb",
    ) -> list[MicroBatchSlice]:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if not slots:
            return []
        ordered = sorted(slots, key=lambda s: _canonical_tie_key(s.sample))
        active_formula = formula_version or ordered[0].sample.formula_version
        working = list(ordered)
        if pad_to_multiple and (len(working) % batch_size != 0):
            for idx in range(batch_size - (len(working) % batch_size)):
                working.append(self.make_padding_slot(active_formula, idx + 1))

        slices: list[MicroBatchSlice] = []
        for idx in range(0, len(working), batch_size):
            chunk = tuple(working[idx : idx + batch_size])
            valid_cnt = sum(1 for item in chunk if item.is_valid)
            total_w = sum(item.effective_weight for item in chunk if item.is_valid)
            slices.append(
                MicroBatchSlice(f"{prefix}-{idx // batch_size:04d}", active_formula, chunk, valid_cnt, len(chunk) - valid_cnt, total_w)
            )
        return slices

    def partition_by_tower(
        self, slots: Sequence[MaskedBrothSlot], shard_prefix: str = "tower"
    ) -> dict[str, tuple[MaskedBrothSlot, ...]]:
        buckets: dict[str, list[MaskedBrothSlot]] = {}
        for slot in slots:
            if slot.is_valid:
                buckets.setdefault(f"{shard_prefix}:{slot.sample.tank_id}", []).append(slot)
        return {sid: tuple(sorted(buckets[sid], key=lambda s: _canonical_tie_key(s.sample))) for sid in sorted(buckets)}

    def compute_batch_fingerprint(self, slots: Sequence[MaskedBrothSlot], formula_version: str) -> str:
        valid_slots = sorted((s for s in slots if s.is_valid), key=lambda s: _canonical_tie_key(s.sample))
        payload = {
            "formula_version": formula_version,
            "records": [
                {
                    "key": list(s.canonical_key),
                    "w": round(s.effective_weight, 12),
                    "y": round(float(s.sample.dry_biomass_g_l or 0.0), 12),
                    "x": [None if v is None else (round(v, 12) if math.isfinite(v) else str(v)) for v in s.sample.feature_values()],
                }
                for s in valid_slots
            ],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
