"""Versioned broth feature rescaler with sentinel isolation, extreme-scale handling, and zero-variance guard."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Iterable, Sequence

from citric_mycel_acc.broth_capture.contracts import FEATURE_NAMES, MaskedBrothSlot
from citric_mycel_acc.sugar_rescale.contracts import (
    DEFAULT_SENTINELS,
    FeatureScaleParam,
    ScaledBrothSample,
    ScalerRecipe,
)


class SugarRescaleService:
    """Fits and applies formula-versioned scaling recipes safely across extreme numeric ranges."""

    def __init__(
        self,
        sentinels: Iterable[float] = DEFAULT_SENTINELS,
        zero_var_eps: float = 1e-15,
        precision_digits: int = 50,
    ) -> None:
        self._sentinels = tuple(float(s) for s in sentinels)
        self._zero_var_eps = float(zero_var_eps)
        self._precision_digits = int(precision_digits)

    @property
    def sentinels(self) -> tuple[float, ...]:
        return self._sentinels

    def is_missing_value(self, value: float | None, sentinels: Sequence[float] | None = None) -> bool:
        if value is None or not math.isfinite(value):
            return True
        active_sentinels = self._sentinels if sentinels is None else sentinels
        return any(math.isclose(value, marker, rel_tol=0.0, abs_tol=1e-9) for marker in active_sentinels)

    def _choose_scale_exponent(self, values: Sequence[float]) -> int:
        nonzero_abs = [abs(v) for v in values if v != 0.0 and math.isfinite(v)]
        if not nonzero_abs:
            return 0
        max_abs, min_abs = max(nonzero_abs), min(nonzero_abs)
        return int(math.floor(math.log10(max_abs))) if (max_abs >= 1e18 or min_abs <= 1e-18) else 0

    def _to_prescaled_decimal(self, value: float, scale_exp: int) -> Decimal:
        raw_dec = Decimal(repr(float(value)))
        return raw_dec if scale_exp == 0 else raw_dec.scaleb(-scale_exp)

    def fit_recipe(
        self, slots: Sequence[MaskedBrothSlot], formula_version: str, recipe_version: str = "scaler-v1"
    ) -> ScalerRecipe:
        valid_slots = [slot for slot in slots if slot.is_valid]
        params: list[FeatureScaleParam] = []
        degenerate: list[str] = []

        for col_idx, name in enumerate(FEATURE_NAMES):
            raw_vals: list[float] = []
            missing_cnt = 0
            for slot in valid_slots:
                val = slot.sample.feature_values()[col_idx]
                if self.is_missing_value(val):
                    missing_cnt += 1
                else:
                    assert val is not None
                    raw_vals.append(float(val))

            valid_cnt = len(raw_vals)
            if valid_cnt == 0:
                degenerate.append(name)
                params.append(FeatureScaleParam(name, 0, 0.0, 1.0, 0, missing_cnt, True))
                continue

            scale_exp = self._choose_scale_exponent(raw_vals)
            with localcontext() as ctx:
                ctx.prec = self._precision_digits
                dec_vals = [self._to_prescaled_decimal(v, scale_exp) for v in raw_vals]
                anchor = dec_vals[0]
                n_dec = Decimal(valid_cnt)
                mean_dec = anchor + sum((d - anchor for d in dec_vals), Decimal(0)) / n_dec
                var_dec = sum(((d - mean_dec) * (d - mean_dec) for d in dec_vals), Decimal(0)) / n_dec
                std_dec = var_dec.sqrt() if var_dec > Decimal(0) else Decimal(0)
                mean_float, std_float = float(mean_dec), float(std_dec)

            is_deg = valid_cnt < 2 or (not math.isfinite(std_float)) or std_float < self._zero_var_eps
            if is_deg:
                degenerate.append(name)
                std_float = 1.0
            params.append(FeatureScaleParam(name, scale_exp, mean_float, std_float, valid_cnt, missing_cnt, is_deg))

        return ScalerRecipe(recipe_version, formula_version, FEATURE_NAMES, tuple(params), self._sentinels, tuple(degenerate))

    def transform_slot(
        self, slot: MaskedBrothSlot, recipe: ScalerRecipe, override_weight: float | None = None
    ) -> ScaledBrothSample:
        raw_values = slot.sample.feature_values()
        scaled_features: list[float] = []
        missing_flags: list[bool] = []

        with localcontext() as ctx:
            ctx.prec = self._precision_digits
            for idx, param in enumerate(recipe.params):
                raw_val = raw_values[idx]
                if self.is_missing_value(raw_val, recipe.sentinels):
                    missing_flags.append(True)
                    scaled_features.append(0.0)
                    continue
                missing_flags.append(False)
                if param.is_degenerate:
                    scaled_features.append(0.0)
                    continue
                assert raw_val is not None
                prescaled = self._to_prescaled_decimal(raw_val, param.scale_exp)
                z_val = float((prescaled - Decimal(repr(param.mean_scaled))) / Decimal(repr(param.std_scaled)))
                if not math.isfinite(z_val):
                    z_val = 0.0
                else:
                    z_val = max(-1e6, min(1e6, z_val))
                scaled_features.append(z_val)

        weight = slot.effective_weight if override_weight is None else float(override_weight)
        is_valid = slot.is_valid and math.isfinite(weight) and weight > 0.0
        y_raw = slot.sample.dry_biomass_g_l
        target = float(y_raw) if (y_raw is not None and math.isfinite(y_raw)) else 0.0

        return ScaledBrothSample(
            canonical_key=slot.canonical_key,
            tank_id=slot.sample.tank_id,
            harvest_ts=slot.sample.harvest_ts,
            sample_seq=slot.sample.sample_seq,
            formula_version=slot.sample.formula_version,
            features=tuple(scaled_features),
            missing_mask=tuple(missing_flags),
            target_biomass=target,
            effective_weight=weight if is_valid else 0.0,
            is_valid=is_valid,
            recipe_version=recipe.recipe_version,
        )

    def transform_slots(
        self, slots: Sequence[MaskedBrothSlot], recipe: ScalerRecipe, weight_overrides: Sequence[float] | None = None
    ) -> list[ScaledBrothSample]:
        if weight_overrides is not None and len(weight_overrides) != len(slots):
            raise ValueError("weight_overrides length must match slots length")
        return [
            self.transform_slot(slot, recipe, None if weight_overrides is None else weight_overrides[idx])
            for idx, slot in enumerate(slots)
        ]
