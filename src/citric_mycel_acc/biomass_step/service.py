"""Biomass step service: formula-locked weighted ridge micro-batch accumulation and clipped updates."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from citric_mycel_acc.aerator_agg.contracts import TowerMomentShard
from citric_mycel_acc.biomass_step.contracts import (
    AccumulatedGradBuffer,
    BiomassModelState,
    OptimizerConfig,
    StepResult,
)
from citric_mycel_acc.sugar_rescale.contracts import ScaledBrothSample


def _dec(value: float | str | Decimal) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(value) if isinstance(value, str) else Decimal(repr(float(value)))


class BiomassStepService:
    """Accumulates micro-batch gradients across arbitrary splits with strict formula-version isolation."""

    def __init__(
        self,
        formula_version: str = "citric-f2026.1",
        feature_dim: int = 5,
        config: OptimizerConfig | None = None,
        initial_state: BiomassModelState | None = None,
    ) -> None:
        self._config = config or OptimizerConfig()
        self._state = initial_state or BiomassModelState.initial(formula_version, feature_dim)
        self._feature_dim = len(self._state.weights)
        self._pending_version_reset = False
        self._clear_buffer()

    def _clear_buffer(self) -> None:
        self._accumulated_slices = 0
        self._valid_count = 0
        self._masked_skipped = 0
        self._total_weight = Decimal(0)
        self._grad_w_num = [Decimal(0) for _ in range(self._feature_dim)]
        self._grad_b_num = Decimal(0)

    @property
    def state(self) -> BiomassModelState:
        return self._state

    @property
    def config(self) -> OptimizerConfig:
        return self._config

    def load_state(self, state: BiomassModelState) -> None:
        self._state = state
        self._feature_dim = len(state.weights)
        self._pending_version_reset = False
        self._clear_buffer()

    def buffer_snapshot(self) -> AccumulatedGradBuffer:
        return AccumulatedGradBuffer(
            self._state.formula_version, self._accumulated_slices, self._valid_count, self._masked_skipped,
            str(self._total_weight), tuple(str(v) for v in self._grad_w_num), str(self._grad_b_num),
        )

    def ensure_formula_version(self, formula_version: str) -> bool:
        if formula_version == self._state.formula_version:
            return False
        zeros = tuple(0.0 for _ in range(self._feature_dim))
        self._state = BiomassModelState(
            formula_version, zeros, 0.0, zeros, 0.0, step_count=0, version_switches=self._state.version_switches + 1
        )
        self._clear_buffer()
        self._pending_version_reset = True
        return True

    def accumulate_samples(self, samples: Sequence[ScaledBrothSample], formula_version: str | None = None) -> bool:
        target_formula = formula_version or next((item.formula_version for item in samples if item.is_valid), None)
        reset_happened = self.ensure_formula_version(target_formula) if target_formula is not None else False
        dim = self._feature_dim

        with localcontext() as ctx:
            ctx.prec = self._config.precision_digits
            w_dec = [_dec(v) for v in self._state.weights]
            b_dec = _dec(self._state.bias)
            slice_valid = 0
            for item in samples:
                if not item.is_valid or not math.isfinite(item.effective_weight) or item.effective_weight <= 0.0:
                    self._masked_skipped += 1
                    continue
                if item.formula_version != self._state.formula_version:
                    raise ValueError(f"Mixed formula versions: {item.formula_version} != {self._state.formula_version}")
                if len(item.features) != dim:
                    raise ValueError(f"Expected {dim} features, got {len(item.features)}")

                weight = _dec(item.effective_weight)
                x_dec = [_dec(v) for v in item.features]
                pred = b_dec + sum((w_dec[j] * x_dec[j] for j in range(dim)), Decimal(0))
                wr = weight * (pred - _dec(item.target_biomass))
                self._total_weight += weight
                self._grad_b_num += wr
                for j in range(dim):
                    self._grad_w_num[j] += wr * x_dec[j]
                slice_valid += 1
            self._valid_count += slice_valid
            self._accumulated_slices += 1
        return reset_happened

    def accumulate_shard(self, shard: TowerMomentShard) -> bool:
        reset_happened = self.ensure_formula_version(shard.formula_version)
        if shard.is_empty():
            self._accumulated_slices += 1
            return reset_happened
        if shard.feature_dim != self._feature_dim:
            raise ValueError(f"Shard feature_dim {shard.feature_dim} != {self._feature_dim}")

        dim = self._feature_dim
        with localcontext() as ctx:
            ctx.prec = self._config.precision_digits
            w_model = [_dec(v) for v in self._state.weights]
            b_model = _dec(self._state.bias)
            w_total = _dec(shard.total_weight)
            ax = [_dec(v) for v in shard.anchor_x]
            ay = _dec(shard.anchor_y)
            sx = [_dec(v) for v in shard.sum_dx]
            sy = _dec(shard.sum_dy)
            sxx = [[_dec(c) for c in row] for row in shard.sum_dxx]
            sxy = [_dec(v) for v in shard.sum_dxy]

            anchor_res = b_model - ay + sum((w_model[j] * ax[j] for j in range(dim)), Decimal(0))
            grad_b_shard = sum((w_model[j] * sx[j] for j in range(dim)), Decimal(0)) - sy + w_total * anchor_res
            for i in range(dim):
                sxx_w_i = sum((sxx[i][j] * w_model[j] for j in range(dim)), Decimal(0))
                self._grad_w_num[i] += (sxx_w_i - sxy[i] + anchor_res * sx[i]) + ax[i] * grad_b_shard
            self._total_weight += w_total
            self._grad_b_num += grad_b_shard
            self._valid_count += shard.valid_count
            self._accumulated_slices += 1
        return reset_happened

    def commit_step(self, expected_formula_version: str | None = None) -> StepResult:
        reset_flag = self._pending_version_reset
        if expected_formula_version is not None and expected_formula_version != self._state.formula_version:
            self.ensure_formula_version(expected_formula_version)
            reset_flag = True

        prev_state = self._state
        dim = self._feature_dim
        if self._total_weight <= 0 or self._valid_count == 0:
            zeros = tuple(0.0 for _ in range(dim))
            self._pending_version_reset = False
            self._clear_buffer()
            return StepResult(prev_state, prev_state, zeros, 0.0, zeros, 0.0, 0.0, False, 0.0, 0, reset_flag)

        with localcontext() as ctx:
            ctx.prec = self._config.precision_digits
            lam, lr = _dec(self._config.ridge_lambda), _dec(self._config.learning_rate)
            beta, clip_norm = _dec(self._config.momentum_beta), _dec(self._config.grad_clip_norm)

            raw_gw = [(self._grad_w_num[j] / self._total_weight) + lam * _dec(prev_state.weights[j]) for j in range(dim)]
            raw_gb = self._grad_b_num / self._total_weight
            sq_norm = raw_gb * raw_gb + sum((g * g for g in raw_gw), Decimal(0))
            grad_norm = sq_norm.sqrt() if sq_norm > 0 else Decimal(0)

            was_clipped = grad_norm > clip_norm
            scale = (clip_norm / grad_norm) if was_clipped else Decimal(1)
            clipped_gw = [g * scale for g in raw_gw]
            clipped_gb = raw_gb * scale

            new_mw = [beta * _dec(prev_state.momentum_w[j]) + clipped_gw[j] for j in range(dim)]
            new_mb = beta * _dec(prev_state.momentum_b) + clipped_gb
            new_w = [_dec(prev_state.weights[j]) - lr * new_mw[j] for j in range(dim)]
            new_b = _dec(prev_state.bias) - lr * new_mb

            new_state = BiomassModelState(
                prev_state.formula_version, tuple(float(v) for v in new_w), float(new_b),
                tuple(float(v) for v in new_mw), float(new_mb), prev_state.step_count + 1, prev_state.version_switches,
            )
            result = StepResult(
                prev_state, new_state, tuple(float(v) for v in raw_gw), float(raw_gb),
                tuple(float(v) for v in clipped_gw), float(clipped_gb), float(grad_norm),
                was_clipped, float(self._total_weight), self._valid_count, reset_flag,
            )

        self._state = new_state
        self._pending_version_reset = False
        self._clear_buffer()
        return result

    def predict_batch(self, samples: Sequence[ScaledBrothSample], state: BiomassModelState | None = None) -> list[float]:
        active = state or self._state
        return [active.predict_one(item.features) for item in samples]
