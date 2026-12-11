"""Deterministic anchor-shifted high-precision multi-tower moment reduction service."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
from typing import Sequence

from citric_mycel_acc.aerator_agg.contracts import (
    DEFAULT_PRECISION_DIGITS,
    MomentSummary,
    TowerMomentShard,
)
from citric_mycel_acc.broth_capture.contracts import FEATURE_NAMES
from citric_mycel_acc.sugar_rescale.contracts import ScaledBrothSample


def _dec(value: float | str | Decimal) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(value) if isinstance(value, str) else Decimal(repr(float(value)))


def _fmt_dec(value: Decimal) -> str:
    if value == 0:
        return "0"
    norm = value.normalize()
    return format(norm, "f") if abs(norm.adjusted()) < 30 else str(norm)


class AeratorAggService:
    """Reduces scaled broth samples into order- and split-invariant high-precision moment shards."""

    def __init__(self, precision_digits: int = DEFAULT_PRECISION_DIGITS) -> None:
        self._precision_digits = int(precision_digits)

    def empty_shard(self, shard_id: str, formula_version: str, feature_dim: int = len(FEATURE_NAMES)) -> TowerMomentShard:
        zeros = tuple("0" for _ in range(feature_dim))
        digest = hashlib.sha256(f"empty:{formula_version}".encode("utf-8")).hexdigest()
        return TowerMomentShard(
            shard_id, formula_version, feature_dim, 0, "0", None, zeros, "0", zeros, "0",
            tuple(zeros for _ in range(feature_dim)), zeros, "0", digest,
        )

    def reduce_samples(
        self, samples: Sequence[ScaledBrothSample], shard_id: str, formula_version: str
    ) -> TowerMomentShard:
        valid = [s for s in samples if s.is_valid and s.effective_weight > 0.0]
        dim = len(samples[0].features) if samples else len(FEATURE_NAMES)
        if not valid:
            return self.empty_shard(shard_id, formula_version, dim)

        ordered = sorted(valid, key=lambda s: (s.canonical_key, s.target_biomass, s.features))
        anchor_sample = ordered[0]
        with localcontext() as ctx:
            ctx.prec = self._precision_digits
            anchor_x = [_dec(v) for v in anchor_sample.features]
            anchor_y = _dec(anchor_sample.target_biomass)
            total_w, sum_dy, sum_dyy = Decimal(0), Decimal(0), Decimal(0)
            sum_dx = [Decimal(0) for _ in range(dim)]
            sum_dxy = [Decimal(0) for _ in range(dim)]
            sum_dxx = [[Decimal(0) for _ in range(dim)] for _ in range(dim)]
            digest_hasher = hashlib.sha256(formula_version.encode("utf-8"))

            for item in ordered:
                w = _dec(item.effective_weight)
                dx = [_dec(item.features[i]) - anchor_x[i] for i in range(dim)]
                dy = _dec(item.target_biomass) - anchor_y
                total_w += w
                sum_dy += w * dy
                sum_dyy += w * dy * dy
                for i in range(dim):
                    wdx_i = w * dx[i]
                    sum_dx[i] += wdx_i
                    sum_dxy[i] += wdx_i * dy
                    for j in range(dim):
                        sum_dxx[i][j] += wdx_i * dx[j]
                digest_hasher.update(f"|{item.canonical_key[0]}:{item.canonical_key[1]}:{item.canonical_key[2]}".encode("utf-8"))

            return TowerMomentShard(
                shard_id=shard_id, formula_version=formula_version, feature_dim=dim, valid_count=len(ordered),
                total_weight=_fmt_dec(total_w), min_canonical_key=anchor_sample.canonical_key,
                anchor_x=tuple(_fmt_dec(v) for v in anchor_x), anchor_y=_fmt_dec(anchor_y),
                sum_dx=tuple(_fmt_dec(v) for v in sum_dx), sum_dy=_fmt_dec(sum_dy),
                sum_dxx=tuple(tuple(_fmt_dec(c) for c in row) for row in sum_dxx),
                sum_dxy=tuple(_fmt_dec(v) for v in sum_dxy), sum_dyy=_fmt_dec(sum_dyy),
                canonical_digest=digest_hasher.hexdigest(),
            )

    def shift_shard_anchor(
        self, shard: TowerMomentShard, target_anchor_x: Sequence[Decimal], target_anchor_y: Decimal
    ) -> tuple[Decimal, list[Decimal], Decimal, list[list[Decimal]], list[Decimal], Decimal]:
        dim = shard.feature_dim
        with localcontext() as ctx:
            ctx.prec = self._precision_digits
            w = _dec(shard.total_weight)
            ax = [_dec(v) for v in shard.anchor_x]
            ay = _dec(shard.anchor_y)
            sx = [_dec(v) for v in shard.sum_dx]
            sy = _dec(shard.sum_dy)
            sxx = [[_dec(c) for c in row] for row in shard.sum_dxx]
            sxy = [_dec(v) for v in shard.sum_dxy]
            syy = _dec(shard.sum_dyy)
            delta_x = [ax[i] - target_anchor_x[i] for i in range(dim)]
            delta_y = ay - target_anchor_y

            new_sx = [sx[i] + w * delta_x[i] for i in range(dim)]
            new_sy = sy + w * delta_y
            new_sxx = [
                [sxx[i][j] + sx[i] * delta_x[j] + delta_x[i] * sx[j] + w * delta_x[i] * delta_x[j] for j in range(dim)]
                for i in range(dim)
            ]
            new_sxy = [sxy[i] + sx[i] * delta_y + delta_x[i] * sy + w * delta_x[i] * delta_y for i in range(dim)]
            new_syy = syy + Decimal(2) * sy * delta_y + w * delta_y * delta_y
            return w, new_sx, new_sy, new_sxx, new_sxy, new_syy

    def merge_shards(self, shards: Sequence[TowerMomentShard], merged_shard_id: str = "merged") -> TowerMomentShard:
        non_empty = [s for s in shards if not s.is_empty()]
        if not non_empty:
            formula = shards[0].formula_version if shards else "citric-f2026.1"
            return self.empty_shard(merged_shard_id, formula, shards[0].feature_dim if shards else len(FEATURE_NAMES))

        formula_set = {s.formula_version for s in non_empty}
        if len(formula_set) > 1:
            raise ValueError(f"Cannot merge shards across different formula versions: {sorted(formula_set)}")
        formula_version = next(iter(formula_set))
        dim = non_empty[0].feature_dim
        ordered = sorted(non_empty, key=lambda s: (s.min_canonical_key or ("", 0, 0), s.shard_id))
        base = ordered[0]

        with localcontext() as ctx:
            ctx.prec = self._precision_digits
            target_ax = [_dec(v) for v in base.anchor_x]
            target_ay = _dec(base.anchor_y)
            total_count = 0
            total_w, acc_sy, acc_syy = Decimal(0), Decimal(0), Decimal(0)
            acc_sx = [Decimal(0) for _ in range(dim)]
            acc_sxy = [Decimal(0) for _ in range(dim)]
            acc_sxx = [[Decimal(0) for _ in range(dim)] for _ in range(dim)]
            digest_hasher = hashlib.sha256(formula_version.encode("utf-8"))

            for shard in ordered:
                w, sx, sy, sxx, sxy, syy = self.shift_shard_anchor(shard, target_ax, target_ay)
                total_count += shard.valid_count
                total_w += w
                acc_sy += sy
                acc_syy += syy
                for i in range(dim):
                    acc_sx[i] += sx[i]
                    acc_sxy[i] += sxy[i]
                    for j in range(dim):
                        acc_sxx[i][j] += sxx[i][j]
                digest_hasher.update(f"|{shard.min_canonical_key}:{shard.valid_count}".encode("utf-8"))

            return TowerMomentShard(
                shard_id=merged_shard_id, formula_version=formula_version, feature_dim=dim, valid_count=total_count,
                total_weight=_fmt_dec(total_w), min_canonical_key=base.min_canonical_key,
                anchor_x=tuple(_fmt_dec(v) for v in target_ax), anchor_y=_fmt_dec(target_ay),
                sum_dx=tuple(_fmt_dec(v) for v in acc_sx), sum_dy=_fmt_dec(acc_sy),
                sum_dxx=tuple(tuple(_fmt_dec(c) for c in row) for row in acc_sxx),
                sum_dxy=tuple(_fmt_dec(v) for v in acc_sxy), sum_dyy=_fmt_dec(acc_syy),
                canonical_digest=digest_hasher.hexdigest(),
            )

    def summarize_moments(self, shard: TowerMomentShard) -> MomentSummary:
        dim = shard.feature_dim
        if shard.is_empty():
            zeros = tuple(0.0 for _ in range(dim))
            return MomentSummary(shard.formula_version, 0, 0.0, zeros, zeros, 0.0, 0.0, zeros, shard.canonical_digest)

        with localcontext() as ctx:
            ctx.prec = self._precision_digits
            w = _dec(shard.total_weight)
            ax = [_dec(v) for v in shard.anchor_x]
            ay = _dec(shard.anchor_y)
            sx = [_dec(v) for v in shard.sum_dx]
            sy = _dec(shard.sum_dy)
            sxx = [[_dec(c) for c in row] for row in shard.sum_dxx]
            sxy = [_dec(v) for v in shard.sum_dxy]
            syy = _dec(shard.sum_dyy)

            mu_dx = [sx[i] / w for i in range(dim)]
            mu_dy = sy / w
            mean_x = tuple(float(ax[i] + mu_dx[i]) for i in range(dim))
            var_x = tuple(float(max(Decimal(0), (sxx[i][i] / w) - (mu_dx[i] * mu_dx[i]))) for i in range(dim))
            var_y = float(max(Decimal(0), (syy / w) - (mu_dy * mu_dy)))
            cov_xy = tuple(float((sxy[i] / w) - (mu_dx[i] * mu_dy)) for i in range(dim))
            return MomentSummary(
                shard.formula_version, shard.valid_count, float(w), mean_x, var_x, float(ay + mu_dy), var_y, cov_xy, shard.canonical_digest
            )
