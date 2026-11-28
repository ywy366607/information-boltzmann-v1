"""Primal sufficient-statistics engine for constant-time O(d^3) causal mechanism & DL solving.

Compresses arbitrarily large evidence sets (n = 128, 1024+) in a given encoder
coordinate frame into four fixed-size sufficient statistics:
    S_xx = X^T W X        (d, d)
    S_xy = X^T W Y        (d, D)
    s_yy = sum w_i y_i^2  (D,)
    n_eff = sum w_i       (scalar)

All posterior mean, Student-t predictive variance, leverage, NIG marginal log
evidence, and all-cut split search match the O(n^3)/O(n^4) dual formulation
identically via Woodbury + Sylvester determinant identities, in O(d^3) time.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any

import torch


@dataclass(frozen=True)
class PrimalSufficientStats:
    """Lossless conjugate NIG sufficient statistics in feature coordinates `(d, D)`."""

    s_xx: torch.Tensor
    s_xy: torch.Tensor
    s_yy: torch.Tensor
    n_eff: float
    raw_count: int
    coord_ver: str = ''
    mapping_ver: str = ''
    evidence_eids: tuple[int, ...] = ()
    evidence_weights: tuple[tuple[int, float], ...] = ()
    updated_clock: int = 0
    structure_sig: str = ''
    feature_mask: str | None = None

    @property
    def feat_dim(self) -> int:
        return int(self.s_xx.shape[0])

    @property
    def out_dim(self) -> int:
        return int(self.s_xy.shape[1])

    @property
    def weight_map(self) -> dict[int, float]:
        if self.evidence_weights:
            return {int(e): float(w) for e, w in self.evidence_weights}
        return {int(e): 1.0 for e in self.evidence_eids}

    @classmethod
    def empty(
        cls,
        feat_dim: int,
        out_dim: int,
        *,
        coord_ver: str = '',
        mapping_ver: str = '',
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        clock: int = 0,
        structure_sig: str = '',
        feature_mask: str | None = None,
    ) -> PrimalSufficientStats:
        d = int(feat_dim)
        d_out = int(out_dim)
        m_ver = str(mapping_ver or coord_ver)
        return cls(
            s_xx=torch.zeros((d, d), device=device, dtype=dtype),
            s_xy=torch.zeros((d, d_out), device=device, dtype=dtype),
            s_yy=torch.zeros((d_out,), device=device, dtype=dtype),
            n_eff=0.0,
            raw_count=0,
            coord_ver=str(coord_ver),
            mapping_ver=m_ver,
            evidence_eids=(),
            evidence_weights=(),
            updated_clock=int(clock),
            structure_sig=str(structure_sig),
            feature_mask=feature_mask,
        )

    @classmethod
    def from_design(
        cls,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        weights: torch.Tensor | float | None = None,
        coord_ver: str = '',
        mapping_ver: str = '',
        evidence_eids: tuple[int, ...] | list[int] = (),
        clock: int = 0,
        structure_sig: str = '',
        feature_mask: str | None = None,
    ) -> PrimalSufficientStats:
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise ValueError('from_design expects matching 2D tensors (N, d) and (N, D)')
        n = int(x.shape[0])
        m_ver = str(mapping_ver or coord_ver)
        if n == 0:
            return cls.empty(
                x.shape[1], y.shape[1],
                coord_ver=coord_ver, mapping_ver=m_ver,
                device=x.device, dtype=x.dtype, clock=clock,
                structure_sig=structure_sig, feature_mask=feature_mask,
            )

        # Deduplicate repeated positive evidence_eids within the same design call.
        eids_in = [int(e) for e in evidence_eids]
        keep_idx = list(range(n))
        dedup_eids: list[int] = []
        if eids_in and len(eids_in) == n:
            seen_eids: set[int] = set()
            keep_idx = []
            for idx, eid in enumerate(eids_in):
                if eid > 0:
                    if eid in seen_eids:
                        continue
                    seen_eids.add(eid)
                    dedup_eids.append(eid)
                keep_idx.append(idx)
            x = x[keep_idx]
            y = y[keep_idx]
            if torch.is_tensor(weights) and weights.ndim >= 1 and len(weights) == n:
                weights = weights[keep_idx]
            n = int(x.shape[0])
        elif eids_in:
            dedup_eids = list(dict.fromkeys(e for e in eids_in if e > 0))

        xd = x.detach().double()
        yd = y.detach().double()
        if weights is None:
            xw = xd
            s_yy = yd.square().sum(0)
            n_eff = float(n)
            row_w = [1.0] * n
        elif torch.is_tensor(weights):
            w = weights.detach().double().reshape(-1, 1)
            xw = xd * w
            s_yy = (yd.square() * w).sum(0)
            n_eff = float(w.sum())
            row_w = [float(v) for v in w.reshape(-1).tolist()]
        elif isinstance(weights, (list, tuple)):
            w = torch.tensor(weights, device=x.device, dtype=torch.float64).reshape(-1, 1)
            if len(w) != n:
                w = w[:n]
            xw = xd * w
            s_yy = (yd.square() * w).sum(0)
            n_eff = float(w.sum())
            row_w = [float(v) for v in w.reshape(-1).tolist()]
        else:
            w_s = float(weights)
            xw = xd * w_s
            s_yy = yd.square().sum(0) * w_s
            n_eff = float(n) * w_s
            row_w = [w_s] * n
        s_xx = xw.T @ xd
        s_xy = xw.T @ yd
        eids = tuple(dedup_eids)
        ev_weights = tuple(
            (int(e), float(row_w[i] if i < len(row_w) else 1.0))
            for i, e in enumerate(eids)
        )
        return cls(
            s_xx=s_xx.to(device=x.device, dtype=x.dtype),
            s_xy=s_xy.to(device=x.device, dtype=x.dtype),
            s_yy=s_yy.to(device=y.device, dtype=y.dtype),
            n_eff=float(n_eff),
            raw_count=n,
            coord_ver=str(coord_ver),
            mapping_ver=m_ver,
            evidence_eids=eids,
            evidence_weights=ev_weights,
            updated_clock=int(clock),
            structure_sig=str(structure_sig),
            feature_mask=feature_mask,
        )

    def scale(self, weight: float) -> PrimalSufficientStats:
        w = float(weight)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError('sufficient statistic weight must be finite and non-negative')
        scaled_w = tuple((int(e), float(v) * w) for e, v in self.weight_map.items())
        return PrimalSufficientStats(
            s_xx=self.s_xx * w,
            s_xy=self.s_xy * w,
            s_yy=self.s_yy * w,
            n_eff=float(self.n_eff) * w,
            raw_count=int(self.raw_count),
            coord_ver=self.coord_ver,
            mapping_ver=self.mapping_ver,
            evidence_eids=self.evidence_eids,
            evidence_weights=scaled_w,
            updated_clock=self.updated_clock,
            structure_sig=self.structure_sig,
            feature_mask=self.feature_mask,
        )

    def merge(self, other: PrimalSufficientStats) -> PrimalSufficientStats:
        if self.s_xx.shape != other.s_xx.shape or self.s_xy.shape != other.s_xy.shape:
            raise ValueError('cannot merge sufficient statistics with differing feature/output dimensions')
        if self.mapping_ver and other.mapping_ver and self.mapping_ver != other.mapping_ver:
            raise ValueError(f'mapping mismatch during merge: {self.mapping_ver} != {other.mapping_ver}')
        if self.coord_ver and other.coord_ver and self.coord_ver != other.coord_ver:
            raise ValueError(f'coordinate mismatch during merge: {self.coord_ver} != {other.coord_ver}')
        if self.feature_mask != other.feature_mask:
            raise ValueError(f'feature_mask mismatch during merge: {self.feature_mask} != {other.feature_mask}')
        if self.structure_sig and other.structure_sig and self.structure_sig != other.structure_sig:
            raise ValueError(f'structure_sig mismatch during merge: {self.structure_sig} != {other.structure_sig}')
        overlap = set(self.evidence_eids) & set(other.evidence_eids)
        if overlap:
            raise ValueError(
                f'overlapping evidence_eids {sorted(overlap)[:4]} cannot be blindly summed; use merge_deduplicated'
            )
        dev = self.s_xx.device
        dt = self.s_xx.dtype
        eids = tuple(dict.fromkeys((*self.evidence_eids, *other.evidence_eids)))
        wmap = self.weight_map
        wmap.update(other.weight_map)
        ev_weights = tuple((int(e), float(wmap[e])) for e in eids if e in wmap)
        return PrimalSufficientStats(
            s_xx=self.s_xx + other.s_xx.to(device=dev, dtype=dt),
            s_xy=self.s_xy + other.s_xy.to(device=dev, dtype=dt),
            s_yy=self.s_yy + other.s_yy.to(device=dev, dtype=dt),
            n_eff=float(self.n_eff) + float(other.n_eff),
            raw_count=int(self.raw_count) + int(other.raw_count),
            coord_ver=self.coord_ver or other.coord_ver,
            mapping_ver=self.mapping_ver or other.mapping_ver,
            evidence_eids=eids,
            evidence_weights=ev_weights,
            updated_clock=max(int(self.updated_clock), int(other.updated_clock)),
            structure_sig=self.structure_sig or other.structure_sig,
            feature_mask=(self.feature_mask if self.feature_mask is not None else other.feature_mask),
        )

    def merge_deduplicated(
        self,
        other: PrimalSufficientStats,
        *,
        model=None,
        archive=None,
        kind: str = 'mother',
        transport: bool = False,
    ) -> PrimalSufficientStats:
        overlap = set(self.evidence_eids) & set(other.evidence_eids)
        m_diff = bool(self.mapping_ver and other.mapping_ver and self.mapping_ver != other.mapping_ver)
        c_diff = bool(self.coord_ver and other.coord_ver and self.coord_ver != other.coord_ver)
        if not overlap and not m_diff and not c_diff:
            return self.merge(other)
        wmap = self.weight_map
        for eid, w in other.weight_map.items():
            wmap[eid] = w
        if model is None or archive is None:
            raise ValueError('merge_deduplicated on overlapping or mismatched versions requires model and archive')
        ordered_eids = list(dict.fromkeys((*self.evidence_eids, *other.evidence_eids)))
        ordered_weights = [float(wmap.get(e, 1.0)) for e in ordered_eids]
        return rebuild_from_archive(
            model, archive, ordered_eids,
            weights=ordered_weights, kind=kind, transport=transport,
            clock=max(int(self.updated_clock), int(other.updated_clock)),
        )

    def add_observations(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        weights: torch.Tensor | float | None = None,
        evidence_eids: tuple[int, ...] | list[int] = (),
        clock: int | None = None,
    ) -> PrimalSufficientStats:
        eids_in = [int(e) for e in evidence_eids]
        existing = set(self.evidence_eids)
        if eids_in and len(eids_in) == len(x) and existing:
            keep = [i for i, eid in enumerate(eids_in) if eid <= 0 or eid not in existing]
            if not keep:
                return self
            x = x[keep]
            y = y[keep]
            eids_in = [eids_in[i] for i in keep]
            if torch.is_tensor(weights) and weights.ndim >= 1:
                weights = weights[keep]
            elif isinstance(weights, (list, tuple)):
                weights = [weights[i] for i in keep]
        inc = PrimalSufficientStats.from_design(
            x,
            y,
            weights=weights,
            coord_ver=self.coord_ver,
            mapping_ver=self.mapping_ver,
            evidence_eids=eids_in,
            structure_sig=self.structure_sig,
            feature_mask=self.feature_mask,
            clock=(self.updated_clock if clock is None else int(clock)),
        )
        return self.merge(inc)

    def remove_observations(
        self,
        remove_eids: tuple[int, ...] | list[int] | set[int],
        *,
        x_removed: torch.Tensor | None = None,
        y_removed: torch.Tensor | None = None,
        weights_removed: torch.Tensor | float | None = None,
        model=None,
        archive=None,
        kind: str = 'mother',
        transport: bool = False,
        clock: int | None = None,
    ) -> PrimalSufficientStats:
        rem_set = {int(e) for e in remove_eids if int(e) in self.evidence_eids}
        if not rem_set:
            return self
        rem_eids = [e for e in self.evidence_eids if e not in rem_set]
        wmap = self.weight_map
        rem_weights = [float(wmap.get(e, 1.0)) for e in rem_eids]
        new_clock = self.updated_clock if clock is None else int(clock)

        if x_removed is not None and y_removed is not None and len(x_removed) == len(y_removed):
            dec = PrimalSufficientStats.from_design(
                x_removed, y_removed,
                weights=weights_removed,
                coord_ver=self.coord_ver, mapping_ver=self.mapping_ver,
                structure_sig=self.structure_sig,
                feature_mask=self.feature_mask,
                clock=new_clock,
            )
            s_xx_d = self.s_xx.detach().double() - dec.s_xx.detach().double().to(device=self.s_xx.device)
            s_xy_d = self.s_xy.detach().double() - dec.s_xy.detach().double().to(device=self.s_xy.device)
            s_yy_d = self.s_yy.detach().double() - dec.s_yy.detach().double().to(device=self.s_yy.device)
            n_eff_new = float(self.n_eff) - float(dec.n_eff)
            min_eig = float(torch.linalg.eigvalsh(0.5 * (s_xx_d + s_xx_d.T)).min())
            if min_eig >= -1e-6 and float(s_yy_d.min()) >= -1e-6 and n_eff_new >= -1e-6:
                dt = self.s_xx.dtype
                return PrimalSufficientStats(
                    s_xx=(0.5 * (s_xx_d + s_xx_d.T)).to(dtype=dt),
                    s_xy=s_xy_d.to(dtype=dt),
                    s_yy=s_yy_d.clamp_min(0.0).to(dtype=self.s_yy.dtype),
                    n_eff=max(0.0, n_eff_new),
                    raw_count=max(0, int(self.raw_count) - len(rem_set)),
                    coord_ver=self.coord_ver,
                    mapping_ver=self.mapping_ver,
                    evidence_eids=tuple(rem_eids),
                    evidence_weights=tuple((e, w) for e, w in zip(rem_eids, rem_weights)),
                    updated_clock=new_clock,
                    structure_sig=self.structure_sig,
                    feature_mask=self.feature_mask,
                )

        if model is not None and archive is not None:
            return rebuild_from_archive(
                model, archive, rem_eids,
                weights=rem_weights, kind=kind, transport=transport, clock=new_clock,
                structure_sig=self.structure_sig,
                feature_mask=self.feature_mask,
            )
        raise ValueError('downdate failed stability or lacks vectors; provide model and archive for exact rebuild')

    def replace_observation(
        self,
        eid: int,
        x_new: torch.Tensor,
        y_new: torch.Tensor,
        *,
        weight_new: float = 1.0,
        x_old: torch.Tensor | None = None,
        y_old: torch.Tensor | None = None,
        model=None,
        archive=None,
        kind: str = 'mother',
        transport: bool = False,
        clock: int | None = None,
    ) -> PrimalSufficientStats:
        eid_i = int(eid)
        if model is not None and archive is not None and (x_old is None or y_old is None):
            wmap = self.weight_map
            rem_eids = [e for e in self.evidence_eids if e != eid_i]
            rem_w = [float(wmap.get(e, 1.0)) for e in rem_eids]
            base = rebuild_from_archive(
                model, archive, rem_eids, weights=rem_w, kind=kind, transport=transport,
                clock=(self.updated_clock if clock is None else int(clock)),
                structure_sig=self.structure_sig,
                feature_mask=self.feature_mask,
            )
            return base.add_observations(x_new, y_new, weights=weight_new, evidence_eids=(eid_i,), clock=clock)
        w_old = self.weight_map.get(eid_i, 1.0)
        base = self.remove_observations(
            (eid_i,), x_removed=x_old, y_removed=y_old, weights_removed=w_old,
            model=model, archive=archive, kind=kind, transport=transport, clock=clock,
        )
        return base.add_observations(x_new, y_new, weights=weight_new, evidence_eids=(eid_i,), clock=clock)

    def to_record(self) -> dict[str, Any]:
        return dict(
            schema=2,
            feat_dim=self.feat_dim,
            out_dim=self.out_dim,
            n_eff=float(self.n_eff),
            raw_count=int(self.raw_count),
            coord_ver=str(self.coord_ver),
            mapping_ver=str(self.mapping_ver or self.coord_ver),
            evidence_eids=[int(e) for e in self.evidence_eids],
            evidence_weights=[[int(e), float(w)] for e, w in self.evidence_weights],
            updated_clock=int(self.updated_clock),
            structure_sig=str(self.structure_sig or ''),
            feature_mask=(None if self.feature_mask is None else str(self.feature_mask)),
            s_xx=self.s_xx.detach().cpu().double().tolist(),
            s_xy=self.s_xy.detach().cpu().double().tolist(),
            s_yy=self.s_yy.detach().cpu().double().tolist(),
        )

    @classmethod
    def from_record(
        cls,
        rec: dict[str, Any],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> PrimalSufficientStats:
        cver = str(rec.get('coord_ver', ''))
        mver = str(rec.get('mapping_ver', '') or cver)
        fmask_raw = rec.get('feature_mask', None)
        return cls(
            s_xx=torch.tensor(rec['s_xx'], device=device, dtype=dtype),
            s_xy=torch.tensor(rec['s_xy'], device=device, dtype=dtype),
            s_yy=torch.tensor(rec['s_yy'], device=device, dtype=dtype),
            n_eff=float(rec['n_eff']),
            raw_count=int(rec.get('raw_count', 0)),
            coord_ver=cver,
            mapping_ver=mver,
            evidence_eids=tuple(int(e) for e in rec.get('evidence_eids', ())),
            evidence_weights=tuple((int(pair[0]), float(pair[1])) for pair in rec.get('evidence_weights', ())),
            updated_clock=int(rec.get('updated_clock', 0)),
            structure_sig=str(rec.get('structure_sig', '') or ''),
            feature_mask=(None if fmask_raw in (None, '') else str(fmask_raw)),
        )


def _ridge_scalar(ridge: float | torch.Tensor) -> float:
    val = float(ridge.detach()) if torch.is_tensor(ridge) else float(ridge)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError('positive precision ridge required')
    return val


def primal_posterior(
    stats: PrimalSufficientStats,
    query: torch.Tensor,
    ridge: float | torch.Tensor,
    *,
    noise_prior: torch.Tensor | None = None,
) -> dict[str, Any]:
    """O(d^3) exact primal conjugate NIG posterior matching `causal_relation_program.posterior`."""
    if query.ndim != 2 or query.shape[1] != stats.feat_dim:
        raise ValueError('query must be 2D (B, d) matching sufficient statistics feature dim')
    r_val = _ridge_scalar(ridge)
    dev = query.device
    dt = query.dtype
    d = stats.feat_dim

    s_xx = stats.s_xx.to(device=dev, dtype=torch.float64)
    s_xy = stats.s_xy.to(device=dev, dtype=torch.float64)
    s_yy = stats.s_yy.to(device=dev, dtype=torch.float64)
    q_d = query.to(dtype=torch.float64)

    eye_d = torch.eye(d, device=dev, dtype=torch.float64)
    precision = s_xx + r_val * eye_d
    # Batched d x d solve for weights B = A^-1 S_xy and projected queries Q_inv = A^-1 Q^T
    rhs = torch.cat((s_xy, q_d.T), dim=1)
    solved = torch.linalg.solve(precision, rhs)
    weights, q_inv = solved.split((stats.out_dim, len(query)), dim=1)

    mean = (q_d @ weights).to(dtype=dt)
    leverage = (q_d * q_inv.T).sum(-1).clamp_min(0.0).to(dtype=dt)

    n_eff = float(stats.n_eff)
    alpha = 1.0 + n_eff / 2.0
    residual_sum = (s_yy - (s_xy * weights).sum(0)).clamp_min(0.0)
    if noise_prior is None:
        eps_val = float(torch.finfo(dt).eps)
        beta = (1.0 + 0.5 * residual_sum).clamp_min(eps_val)
        noise = (beta / alpha).detach().to(dtype=dt)
    else:
        np_d = noise_prior.to(device=dev, dtype=torch.float64)
        if np_d.shape != (stats.out_dim,) or not bool((np_d > 0).all()):
            raise ValueError('one positive shared prior scale per observed output required')
        beta = np_d + 0.5 * residual_sum.detach().clamp_min(0.0)
        noise = (beta / alpha).to(dtype=dt)

    scale2 = (1.0 + leverage[:, None]) * noise
    return dict(
        mean=mean,
        scale2=scale2,
        noise=noise,
        leverage=leverage,
        df=2.0 * alpha,
        weights=weights.to(dtype=dt),
        precision=precision.to(dtype=dt),
        residual_sum=residual_sum.to(dtype=dt),
        n_eff=n_eff,
    )


def primal_marginal(
    stats: PrimalSufficientStats,
    ridge: float | torch.Tensor,
    *,
    noise_prior: torch.Tensor | None = None,
) -> torch.Tensor:
    """O(d^3) exact conjugate NIG log marginal likelihood via Sylvester determinant identity."""
    n_eff = float(stats.n_eff)
    if n_eff <= 0.0 and stats.raw_count == 0:
        return stats.s_yy.new_zeros(())
    r_val = _ridge_scalar(ridge)
    d = stats.feat_dim
    d_out = stats.out_dim
    dev = stats.s_xx.device

    s_xx = stats.s_xx.to(dtype=torch.float64)
    s_xy = stats.s_xy.to(dtype=torch.float64)
    s_yy = stats.s_yy.to(dtype=torch.float64)
    eye_d = torch.eye(d, device=dev, dtype=torch.float64)
    precision = s_xx + r_val * eye_d

    sign, logdet_a = torch.linalg.slogdet(precision)
    if float(sign) <= 0.0:
        raise ValueError('non-positive definite primal precision matrix')
    # Sylvester identity: logdet(X X^T + r I_n) - n log(r) == logdet(S_xx + r I_d) - d log(r)
    logdet_diff = logdet_a - float(d) * math.log(r_val)
    weights = torch.linalg.solve(precision, s_xy)

    if noise_prior is None:
        prior = torch.ones(d_out, device=dev, dtype=torch.float64)
    else:
        prior = noise_prior.to(device=dev, dtype=torch.float64)
        if prior.shape != (d_out,) or not bool(torch.isfinite(prior).all() and (prior > 0).all()):
            raise ValueError('one positive prior noise scale per output required')

    eps_val = float(torch.finfo(stats.s_yy.dtype).eps)
    beta = (prior + 0.5 * (s_yy - (s_xy * weights).sum(0))).clamp_min(eps_val)
    alpha = torch.tensor(1.0 + n_eff / 2.0, device=dev, dtype=torch.float64)
    score = (
        -0.5 * float(d_out) * logdet_diff
        + float(d_out) * torch.lgamma(alpha)
        + prior.log().sum()
        - alpha * beta.log().sum()
        - 0.5 * n_eff * float(d_out) * math.log(2.0 * math.pi)
    )
    return score.to(dtype=stats.s_yy.dtype)


def primal_partition_evidence(
    x: torch.Tensor,
    y: torch.Tensor,
    order: torch.Tensor,
    ridge: float | torch.Tensor,
    *,
    noise_prior: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score every legal split `2 .. n-2` in O(n d^3) instead of O(n^4) via prefix sums."""
    n, d_out = y.shape
    if n < 4:
        return x.new_empty(0)
    r_val = _ridge_scalar(ridge)
    d = int(x.shape[1])
    dev = x.device

    xo = x[order].detach().double()
    yo = y[order].detach().double()

    xx_cum = torch.einsum('ni,nj->nij', xo, xo).cumsum(0)
    xy_cum = torch.einsum('ni,nj->nij', xo, yo).cumsum(0)
    yy_cum = yo.square().cumsum(0)

    cuts = torch.arange(2, n - 1, device=dev)  # cut indices k in [2, n-2]; left takes [:k], right takes [k:]
    idx = cuts - 1
    s_xx_left = xx_cum[idx]
    s_xy_left = xy_cum[idx]
    s_yy_left = yy_cum[idx]

    s_xx_right = xx_cum[-1].unsqueeze(0) - s_xx_left
    s_xy_right = xy_cum[-1].unsqueeze(0) - s_xy_left
    s_yy_right = yy_cum[-1].unsqueeze(0) - s_yy_left

    s_xx_all = torch.cat((s_xx_left, s_xx_right), dim=0)
    s_xy_all = torch.cat((s_xy_left, s_xy_right), dim=0)
    s_yy_all = torch.cat((s_yy_left, s_yy_right), dim=0)

    eye_d = torch.eye(d, device=dev, dtype=torch.float64).unsqueeze(0)
    prec_all = s_xx_all + r_val * eye_d
    weights_all = torch.linalg.solve(prec_all, s_xy_all)
    _, logdet_all = torch.linalg.slogdet(prec_all)
    logdet_diff = logdet_all - float(d) * math.log(r_val)

    if noise_prior is None:
        prior = torch.ones(d_out, device=dev, dtype=torch.float64)
    else:
        prior = noise_prior.to(device=dev, dtype=torch.float64)
        if prior.shape != (d_out,) or not bool(torch.isfinite(prior).all() and (prior > 0).all()):
            raise ValueError('one positive prior noise scale per output required')

    eps_val = float(torch.finfo(x.dtype).eps)
    beta = (prior.unsqueeze(0) + 0.5 * (s_yy_all - (s_xy_all * weights_all).sum(1))).clamp_min(eps_val)
    count_left = cuts.to(torch.float64)
    count_right = float(n) - count_left
    count = torch.cat((count_left, count_right), dim=0)
    alpha = 1.0 + count / 2.0

    scores = (
        -0.5 * float(d_out) * logdet_diff
        + float(d_out) * torch.lgamma(alpha)
        + prior.log().sum()
        - alpha * beta.log().sum(-1)
        - 0.5 * count * float(d_out) * math.log(2.0 * math.pi)
    )
    m = len(cuts)
    return (scores[:m] + scores[m:]).to(dtype=x.dtype)


def _elias_gamma_nats(k: int) -> float:
    """Prefix-free Elias-gamma integer code length in nats for positive integer k >= 1."""
    n = max(1, int(k))
    return float(2 * (n.bit_length() - 1) + 1) * math.log(2.0)


def decodable_program_code_length(
    calls=None,
    *,
    num_calls: int = 1,
    num_scope_axes: int = 0,
    active_scope_dims: int = 1,
    library_size: int = 6,
    d_eff: float = 0.0,
    n_eff: float = 2.0,
) -> float:
    """Prefix-free decodable program MDL cost (nats) covering opcodes, bindings, scope, and effective dof."""
    seq = tuple(calls or ())
    k_calls = len(seq) if seq else max(1, int(num_calls))
    cost = _elias_gamma_nats(k_calls)
    per_op_nats = math.log(max(2, int(library_size)))
    if seq:
        produced: set = set()
        externs: set = set()
        for c in seq:
            cost += per_op_nats
            for arg in c.arguments:
                if arg not in produced:
                    externs.add(arg)
            scope_cnt = max(2, len(produced) + len(externs))
            cost += float(len(c.arguments)) * math.log(float(scope_cnt)) + math.log(6.0)
            produced.add(c.result)
        cost += _elias_gamma_nats(max(1, len(externs)))
    else:
        cost += float(k_calls) * (per_op_nats + 2.0 * math.log(max(2.0, float(k_calls + 2))) + math.log(6.0))
    s_axes = max(0, int(num_scope_axes))
    if s_axes > 0:
        dims = max(1, int(active_scope_dims))
        # Upper/lower scope halfspace bounds carry 0.5 * log(n) BIC-MDL nats per scalar threshold/axis coord.
        cost += _elias_gamma_nats(s_axes) + 0.5 * float(s_axes) * float(dims) * math.log(max(2.0, float(n_eff)))
    if float(d_eff) > 0.0 and float(n_eff) > 1.0:
        cost += 0.5 * float(d_eff) * math.log(max(2.0, float(n_eff)))
    return float(cost)


def primal_description_length_gain(
    stats_a: PrimalSufficientStats,
    stats_b: PrimalSufficientStats,
    *,
    ridge: float = 0.1,
    noise_prior: torch.Tensor | None = None,
    min_dl_gain_nats: float = 0.5,
    num_calls: int = 1,
    num_scope_axes: int = 0,
    calls=None,
    active_scope_dims: int = 1,
) -> dict[str, Any]:
    """O(d^3) DL gain and transfer-kernel alignment `e_j^T T_ji e_i` from sufficient statistics."""
    if stats_a.n_eff <= 0.0 or stats_b.n_eff <= 0.0:
        return dict(
            dl_gain_nats=-1e9,
            delta_dl_nats=1e9,
            transfer_alignment=0.0,
            negative_transfer=True,
            accepted=False,
            reason='empty_stats',
        )
    pool = stats_a.merge(stats_b)
    ev_a = float(primal_marginal(stats_a, ridge, noise_prior=noise_prior))
    ev_b = float(primal_marginal(stats_b, ridge, noise_prior=noise_prior))
    ev_pool = float(primal_marginal(pool, ridge, noise_prior=noise_prior))
    code_overhead = decodable_program_code_length(
        calls=calls,
        num_calls=num_calls,
        num_scope_axes=num_scope_axes,
        active_scope_dims=active_scope_dims,
        n_eff=float(pool.n_eff),
    )
    dl_gain = float(ev_pool - ev_a - ev_b - code_overhead)

    # Exact O(d^3) identity: mean_{i in A, j in B} (x_j^T A_pool^-1 x_i)(y_j^T y_i)
    # == tr(S_xy_b^T A_pool^-1 S_xy_a) / (n_a * n_b)
    r_val = _ridge_scalar(ridge)
    d = pool.feat_dim
    dev = pool.s_xx.device
    a_pool = pool.s_xx.to(dtype=torch.float64) + r_val * torch.eye(d, device=dev, dtype=torch.float64)
    s_xy_a = stats_a.s_xy.to(device=dev, dtype=torch.float64)
    s_xy_b = stats_b.s_xy.to(device=dev, dtype=torch.float64)
    proj_a = torch.linalg.solve(a_pool, s_xy_a)
    transfer_align = float((s_xy_b * proj_a).sum()) / max(float(stats_a.n_eff * stats_b.n_eff), 1e-12)

    neg_transfer = transfer_align < 0.0
    accepted = (not neg_transfer) and (dl_gain >= float(min_dl_gain_nats))
    return dict(
        ev_a=ev_a,
        ev_b=ev_b,
        ev_pool=ev_pool,
        code_overhead=code_overhead,
        dl_gain_nats=dl_gain,
        delta_dl_nats=-dl_gain,
        transfer_alignment=transfer_align,
        negative_transfer=neg_transfer,
        accepted=accepted,
    )


def primal_posterior_with_prior_stats(
    x_local: torch.Tensor,
    y_local: torch.Tensor,
    query: torch.Tensor,
    ridge: float | torch.Tensor,
    *,
    prior_stats: PrimalSufficientStats,
    prior_weight: float = 1.0,
    noise_prior: torch.Tensor | None = None,
    local_fact_ids: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    """Solve O(d^3) posterior combining persistent `prior_stats` and local `(x_local, y_local)` with exact dedup."""
    pw = max(0.0, float(prior_weight))
    scaled_prior = prior_stats.scale(pw)
    prior_wmap = prior_stats.weight_map
    prior_eid_set = set(prior_stats.evidence_eids)

    n_loc = int(x_local.shape[0])
    if n_loc == 0 or pw <= 0.0:
        if n_loc == 0:
            combined = scaled_prior
        else:
            combined = PrimalSufficientStats.from_design(
                x_local, y_local, coord_ver=prior_stats.coord_ver, mapping_ver=prior_stats.mapping_ver,
            )
        return primal_posterior(combined, query, ridge, noise_prior=noise_prior)

    row_weights: list[float] = []
    for i in range(n_loc):
        fid = str(local_fact_ids[i]) if i < len(local_fact_ids) else ''
        eid = None
        if fid.startswith('episode:'):
            try:
                eid = int(fid.split(':', 1)[1])
            except ValueError:
                eid = None
        if eid is not None and eid in prior_eid_set:
            # Local observation has total weight 1.0; prior already contributed pw * prior_wmap[eid].
            already = min(1.0, pw * float(prior_wmap.get(eid, 1.0)))
            row_weights.append(max(0.0, 1.0 - already))
        else:
            row_weights.append(1.0)

    loc_stats = PrimalSufficientStats.from_design(
        x_local,
        y_local,
        weights=row_weights,
        coord_ver=prior_stats.coord_ver,
        mapping_ver=prior_stats.mapping_ver,
    )
    dev = query.device
    dt = query.dtype
    combined = PrimalSufficientStats(
        s_xx=loc_stats.s_xx.to(device=dev, dtype=dt) + scaled_prior.s_xx.to(device=dev, dtype=dt),
        s_xy=loc_stats.s_xy.to(device=dev, dtype=dt) + scaled_prior.s_xy.to(device=dev, dtype=dt),
        s_yy=loc_stats.s_yy.to(device=dev, dtype=dt) + scaled_prior.s_yy.to(device=dev, dtype=dt),
        n_eff=float(loc_stats.n_eff) + float(scaled_prior.n_eff),
        raw_count=int(loc_stats.raw_count) + int(scaled_prior.raw_count),
        coord_ver=prior_stats.coord_ver,
        mapping_ver=prior_stats.mapping_ver,
        evidence_eids=prior_stats.evidence_eids,
        evidence_weights=scaled_prior.evidence_weights,
        updated_clock=prior_stats.updated_clock,
    )
    res = primal_posterior(combined, query, ridge, noise_prior=noise_prior)
    res['prior_count'] = int(prior_stats.raw_count)
    res['used_persistent_stats'] = True
    return res


@torch.no_grad()
def conjugate_relation_transfer(
    model,
    facts_a,
    facts_b,
    *,
    ridge: float = 0.1,
    counterexample_tol: float = 0.5,
    feature_mask: str | None = None,
) -> dict[str, Any]:
    """Measure true pre/post conjugate log-score transfer including per-fact counterexample guard."""
    from scripts.ib_local.causal_relation_program import log_score
    from scripts.ib_local.stage2_generative_templates import _encode_facts

    fa = tuple(facts_a or ())
    fb = tuple(facts_b or ())
    if not fa or not fb:
        return dict(
            gain_a_to_b=0.0, gain_b_to_a=0.0, mean_transfer_gain=0.0,
            min_fact_delta=0.0, counterexample_rejected=True,
        )
    noise_prior = model.relation_basis.noise(mother=True, transport=False) if hasattr(model, 'relation_basis') else None
    xa, ya, _ = _encode_facts(model, fa, feature_mask=feature_mask)
    xb, yb, _ = _encode_facts(model, fb, feature_mask=feature_mask)
    st_a = PrimalSufficientStats.from_design(xa, ya)
    st_b = PrimalSufficientStats.from_design(xb, yb)
    st_zero = PrimalSufficientStats.empty(xa.shape[1], ya.shape[1], device=xa.device, dtype=xa.dtype)

    d_ab = primal_posterior(st_a, xb, ridge, noise_prior=noise_prior)
    d_b0 = primal_posterior(st_zero, xb, ridge, noise_prior=noise_prior)
    deltas_ab = log_score(d_ab, yb) - log_score(d_b0, yb)

    d_ba = primal_posterior(st_b, xa, ridge, noise_prior=noise_prior)
    d_a0 = primal_posterior(st_zero, xa, ridge, noise_prior=noise_prior)
    deltas_ba = log_score(d_ba, ya) - log_score(d_a0, ya)

    gain_ab = float(deltas_ab.mean())
    gain_ba = float(deltas_ba.mean())
    mean_gain = 0.5 * (gain_ab + gain_ba)
    min_delta = min(float(deltas_ab.min()), float(deltas_ba.min()))
    rejected = bool((mean_gain < 0.0) or (min_delta < -float(counterexample_tol)))
    return dict(
        gain_a_to_b=gain_ab,
        gain_b_to_a=gain_ba,
        mean_transfer_gain=mean_gain,
        min_fact_delta=min_delta,
        counterexample_rejected=rejected,
    )


def neural_jvp_transfer(
    model,
    loss_i: torch.Tensor,
    loss_j: torch.Tensor,
    params,
    *,
    optimizer=None,
) -> float:
    """Compute preconditioned neural first-order transfer <grad_j L_j, P grad_i L_i>."""
    p_list = [p for p in params if p.requires_grad]
    if not p_list:
        return 0.0
    g_i = torch.autograd.grad(loss_i, p_list, retain_graph=True, allow_unused=True)
    g_j = torch.autograd.grad(loss_j, p_list, retain_graph=True, allow_unused=True)
    opt_state = getattr(optimizer, 'state', {}) if optimizer is not None else {}
    total = 0.0
    for p, gi, gj in zip(p_list, g_i, g_j):
        if gi is None or gj is None:
            continue
        gi_f = gi.detach().float()
        gj_f = gj.detach().float()
        st = opt_state.get(p) if isinstance(opt_state, dict) else None
        if isinstance(st, dict) and 'exp_avg_sq' in st and torch.is_tensor(st['exp_avg_sq']):
            pre = 1.0 / (st['exp_avg_sq'].detach().float().to(gi_f.device).sqrt() + 1e-8)
            if 'cpd_gate' in st and torch.is_tensor(st['cpd_gate']):
                pre = pre * st['cpd_gate'].detach().float().to(gi_f.device)
            total += float((gj_f * pre * gi_f).sum())
        else:
            total += float((gj_f * gi_f).sum())
    return float(total)


@torch.no_grad()
def add_evidence_to_template_stats(
    model,
    archive,
    template_id: str,
    evidence,
    *,
    weight: float = 1.0,
    clock: int = 0,
) -> PrimalSufficientStats | None:
    """Incrementally add one Evidence observation (with responsibility weight) to persistent stats."""
    if archive is None or evidence is None:
        return None
    w_val = float(weight)
    if w_val <= 0.0:
        return load_template_sufficient_stats(archive, str(template_id))
    from scripts.ib_local.stage2_generative_templates import (
        _encode_facts,
        _template_feature_mask,
        load_template,
    )
    tmpl = load_template(archive, str(template_id))
    if tmpl is None:
        return None
    fmask = _template_feature_mask(tmpl)
    ssig = str(tmpl.structure_signature)
    base = get_or_rebuild_template_stats(model, archive, tmpl, clock=clock)
    eid = 0
    if isinstance(evidence.fact_id, str) and evidence.fact_id.startswith('episode:'):
        try:
            eid = int(evidence.fact_id.split(':', 1)[1])
        except ValueError:
            eid = 0
    x_new, y_new, _ = _encode_facts(model, (evidence,), feature_mask=fmask)
    if base is None:
        from scripts.ib_local.stage1_prior_and_ledger import coordinate_version, mapping_version
        updated = PrimalSufficientStats.from_design(
            x_new, y_new,
            weights=w_val,
            coord_ver=coordinate_version(model),
            mapping_ver=mapping_version(model, kind='mother', transport=False),
            evidence_eids=([eid] if eid > 0 else ()),
            structure_sig=ssig,
            feature_mask=fmask,
            clock=clock,
        )
    else:
        updated = base.add_observations(
            x_new, y_new, weights=w_val, evidence_eids=([eid] if eid > 0 else ()), clock=clock,
        )
    save_template_sufficient_stats(archive, str(template_id), updated)
    return updated


@torch.no_grad()
def retract_evidence_from_template_stats(
    model,
    archive,
    template_id: str,
    fact_id: str,
    *,
    clock: int = 0,
) -> PrimalSufficientStats | None:
    """Retract an episode from a template's persistent sufficient stats cleanly."""
    if archive is None or not str(fact_id).startswith('episode:'):
        return None
    try:
        eid = int(str(fact_id).split(':', 1)[1])
    except ValueError:
        return None
    cached = load_template_sufficient_stats(
        archive, str(template_id), device=model.encoder.weight.device, dtype=model.encoder.weight.dtype,
    )
    if cached is None or eid not in cached.evidence_eids:
        return cached
    updated = cached.remove_observations((eid,), model=model, archive=archive, clock=clock)
    save_template_sufficient_stats(archive, str(template_id), updated)
    return updated


def ensure_sufficient_stats_table(archive) -> None:
    if archive is None:
        return
    archive.db.executescript('''
        CREATE TABLE IF NOT EXISTS template_sufficient_stats (
            template_id TEXT PRIMARY KEY,
            coord_ver TEXT NOT NULL,
            raw_count INTEGER NOT NULL DEFAULT 0,
            n_eff REAL NOT NULL DEFAULT 0.0,
            updated_clock INTEGER NOT NULL DEFAULT 0,
            payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS template_belief_snapshots (
            snapshot_key TEXT PRIMARY KEY,
            template_id TEXT NOT NULL,
            template_version INTEGER NOT NULL,
            evidence_digest TEXT NOT NULL,
            mapping_version TEXT NOT NULL,
            updated_clock INTEGER NOT NULL DEFAULT 0,
            payload TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_belief_snapshots_tid_ver
            ON template_belief_snapshots(template_id, template_version);
    ''')


def save_belief_snapshot(archive, ref, stats: PrimalSufficientStats) -> None:
    if archive is None or ref is None or stats is None:
        return
    ensure_sufficient_stats_table(archive)
    payload = json.dumps(stats.to_record(), sort_keys=True, separators=(',', ':'), allow_nan=False)
    with archive.db:
        archive.db.execute(
            'INSERT OR REPLACE INTO template_belief_snapshots VALUES (?,?,?,?,?,?,?)',
            (
                str(ref.snapshot_key),
                str(ref.template_id),
                int(ref.template_version),
                str(ref.evidence_digest),
                str(ref.mapping_version),
                int(stats.updated_clock),
                payload,
            ),
        )


def load_belief_snapshot(
    archive,
    snapshot_key: str,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> PrimalSufficientStats | None:
    if archive is None or not snapshot_key:
        return None
    ensure_sufficient_stats_table(archive)
    row = archive.db.execute(
        'SELECT payload FROM template_belief_snapshots WHERE snapshot_key=?',
        (str(snapshot_key),),
    ).fetchone()
    if row is None:
        return None
    return PrimalSufficientStats.from_record(json.loads(row[0]), device=device, dtype=dtype)


def save_template_sufficient_stats(archive, template_id: str, stats: PrimalSufficientStats) -> None:
    if archive is None:
        return
    ensure_sufficient_stats_table(archive)
    payload = json.dumps(stats.to_record(), sort_keys=True, separators=(',', ':'), allow_nan=False)
    with archive.db:
        archive.db.execute(
            'INSERT OR REPLACE INTO template_sufficient_stats VALUES (?,?,?,?,?,?)',
            (
                str(template_id),
                str(stats.coord_ver),
                int(stats.raw_count),
                float(stats.n_eff),
                int(stats.updated_clock),
                payload,
            ),
        )


def load_template_sufficient_stats(
    archive,
    template_id: str,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> PrimalSufficientStats | None:
    if archive is None:
        return None
    ensure_sufficient_stats_table(archive)
    row = archive.db.execute(
        'SELECT payload FROM template_sufficient_stats WHERE template_id=?',
        (str(template_id),),
    ).fetchone()
    if row is None:
        return None
    return PrimalSufficientStats.from_record(json.loads(row[0]), device=device, dtype=dtype)


@torch.no_grad()
def is_coord_fresh(
    stats: PrimalSufficientStats,
    model,
    *,
    kind: str = 'mother',
    transport: bool = False,
    structure_sig: str = '',
    feature_mask: str | None = None,
) -> bool:
    from scripts.ib_local.stage1_prior_and_ledger import coordinate_version, mapping_version
    if structure_sig and stats.structure_sig and str(stats.structure_sig) != str(structure_sig):
        return False
    if (stats.feature_mask or None) != (feature_mask or None):
        return False
    if stats.mapping_ver:
        return str(stats.mapping_ver) == str(mapping_version(model, kind=kind, transport=transport))
    return bool(stats.coord_ver) and str(stats.coord_ver) == str(coordinate_version(model))


@torch.no_grad()
def build_sufficient_stats_from_facts(
    model,
    facts,
    *,
    weights=None,
    kind: str = 'mother',
    transport: bool = False,
    feature_mask: str | None = None,
    structure_sig: str = '',
    clock: int = 0,
) -> PrimalSufficientStats:
    from scripts.ib_local.stage1_prior_and_ledger import coordinate_version, mapping_version
    from scripts.ib_local.stage2_generative_templates import _encode_facts

    fact_list = tuple(facts or ())
    cver = coordinate_version(model)
    mver = mapping_version(model, kind=kind, transport=transport)
    if not fact_list:
        d_out = int(model.encoder.out_features)
        d_feat = 4 if hasattr(model, 'relation_basis') else d_out
        dev = model.encoder.weight.device
        dt = model.encoder.weight.dtype
        return PrimalSufficientStats.empty(
            d_feat, d_out,
            coord_ver=cver, mapping_ver=mver,
            structure_sig=structure_sig, feature_mask=feature_mask,
            device=dev, dtype=dt, clock=clock,
        )
    x, y, _ = _encode_facts(model, fact_list, feature_mask=feature_mask)
    eids = []
    for f in fact_list:
        if f.fact_id.startswith('episode:'):
            try:
                eids.append(int(f.fact_id.split(':', 1)[1]))
            except ValueError:
                pass
    return PrimalSufficientStats.from_design(
        x, y,
        weights=weights,
        coord_ver=cver, mapping_ver=mver,
        evidence_eids=eids,
        structure_sig=structure_sig, feature_mask=feature_mask,
        clock=clock,
    )


@torch.no_grad()
def rebuild_from_archive(
    model,
    archive,
    eids: tuple[int, ...] | list[int],
    *,
    weights: list[float] | tuple[float, ...] | None = None,
    kind: str = 'mother',
    transport: bool = False,
    feature_mask: str | None = None,
    structure_sig: str = '',
    clock: int = 0,
) -> PrimalSufficientStats:
    from scripts.ib_local.causal_relation_program import is_response_port
    from scripts.ib_local.shared_unknown_bindings import _evidence
    from scripts.ib_local.stage1_prior_and_ledger import coordinate_version, mapping_version

    cver = coordinate_version(model)
    mver = mapping_version(model, kind=kind, transport=transport)
    facts = []
    kept_weights = []
    seen: set[int] = set()
    w_seq = list(weights) if weights is not None else None
    for idx, raw_eid in enumerate(eids):
        eid_i = int(raw_eid)
        if eid_i <= 0 or eid_i in seen:
            continue
        seen.add(eid_i)
        try:
            evs = _evidence(archive, eid_i)
        except (ValueError, KeyError):
            continue
        ev = next((x for x in evs if is_response_port(x.kind) and x.observed), None)
        if ev is not None:
            facts.append(ev)
            if w_seq is not None and idx < len(w_seq):
                kept_weights.append(float(w_seq[idx]))
    w_arg = kept_weights if (w_seq is not None and kept_weights) else None
    stats = build_sufficient_stats_from_facts(
        model, tuple(facts),
        weights=w_arg, kind=kind, transport=transport,
        feature_mask=feature_mask, structure_sig=structure_sig, clock=clock,
    )
    return PrimalSufficientStats(
        s_xx=stats.s_xx,
        s_xy=stats.s_xy,
        s_yy=stats.s_yy,
        n_eff=stats.n_eff,
        raw_count=stats.raw_count,
        coord_ver=cver,
        mapping_ver=mver,
        evidence_eids=stats.evidence_eids,
        evidence_weights=stats.evidence_weights,
        updated_clock=int(clock),
        structure_sig=str(structure_sig or ''),
        feature_mask=feature_mask,
    )


@torch.no_grad()
def belief_at(
    model,
    archive,
    template,
    *,
    snapshot_ref=None,
    clock: int = 0,
) -> PrimalSufficientStats | None:
    """Exact version- and evidence-locked belief snapshot for historical replay and counterfactual attribution."""
    if archive is None or template is None:
        return None
    from scripts.ib_local.compositional_contracts import belief_snapshot_ref_for_template
    from scripts.ib_local.stage1_prior_and_ledger import mapping_version
    from scripts.ib_local.stage2_generative_templates import _template_feature_mask

    fmask = _template_feature_mask(template)
    ssig = str(getattr(template, 'structure_signature', '') or '')
    mver = mapping_version(model, kind='mother', transport=False)
    ref = (
        snapshot_ref
        if snapshot_ref is not None
        else belief_snapshot_ref_for_template(
            template, mapping_ver=mver, structure_sig=ssig, feature_mask=fmask,
        )
    )
    dev = model.encoder.weight.device
    dt = model.encoder.weight.dtype
    if not ref.evidence_eids:
        cached_snap = load_belief_snapshot(archive, ref.snapshot_key, device=dev, dtype=dt)
        if cached_snap is not None and is_coord_fresh(cached_snap, model, structure_sig=ssig, feature_mask=fmask):
            return cached_snap
        cached_cur = load_template_sufficient_stats(archive, template.template_id, device=dev, dtype=dt)
        if (
            cached_cur is not None
            and not cached_cur.evidence_eids
            and is_coord_fresh(cached_cur, model, structure_sig=ssig, feature_mask=fmask)
        ):
            return cached_cur
        return None
    cached = load_belief_snapshot(archive, ref.snapshot_key, device=dev, dtype=dt)
    if (
        cached is not None
        and is_coord_fresh(cached, model, structure_sig=ssig, feature_mask=fmask)
        and set(int(e) for e in cached.evidence_eids) == set(int(e) for e in ref.evidence_eids)
    ):
        return cached
    rebuilt = rebuild_from_archive(
        model, archive, ref.evidence_eids,
        weights=None, feature_mask=fmask, structure_sig=ssig, clock=clock,
    )
    save_belief_snapshot(archive, ref, rebuilt)
    return rebuilt


@torch.no_grad()
def current_belief(
    model,
    archive,
    template,
    *,
    clock: int = 0,
) -> PrimalSufficientStats | None:
    """Live growing belief for the current latest version of a structure."""
    if archive is None or template is None:
        return None
    from scripts.ib_local.compositional_contracts import extract_template_eids
    from scripts.ib_local.stage2_generative_templates import _template_feature_mask

    fmask = _template_feature_mask(template)
    ssig = str(getattr(template, 'structure_signature', '') or '')
    dev = model.encoder.weight.device
    dt = model.encoder.weight.dtype
    cached = load_template_sufficient_stats(archive, template.template_id, device=dev, dtype=dt)
    req_eids = extract_template_eids(template)
    if cached is not None and is_coord_fresh(cached, model, structure_sig=ssig, feature_mask=fmask):
        cached_set = {int(e) for e in cached.evidence_eids}
        if not req_eids or set(req_eids).issubset(cached_set):
            return cached
    if cached is not None:
        wmap = cached.weight_map
        eids = [int(e) for e in cached.evidence_eids if int(e) > 0]
        weights: list[float] | None = [float(wmap.get(e, 1.0)) for e in eids]
        seen_eids = set(eids)
        for reid in req_eids:
            if reid > 0 and reid not in seen_eids:
                seen_eids.add(reid)
                eids.append(reid)
                weights.append(1.0)
    else:
        eids = list(req_eids)
        weights = None
    if not eids:
        return None
    rebuilt = rebuild_from_archive(
        model, archive, eids,
        weights=weights, feature_mask=fmask, structure_sig=ssig, clock=clock,
    )
    save_template_sufficient_stats(archive, template.template_id, rebuilt)
    return rebuilt


@torch.no_grad()
def get_or_rebuild_template_stats(
    model,
    archive,
    template,
    *,
    exact_snapshot: bool = False,
    clock: int = 0,
) -> PrimalSufficientStats | None:
    """Dispatch cleanly between immutable historical `belief_at` and live `current_belief`."""
    if archive is None or template is None:
        return None
    if exact_snapshot:
        return belief_at(model, archive, template, clock=clock)
    req_ver = int(getattr(template, 'version', 1) or 1)
    latest_ver = None
    try:
        row = archive.db.execute(
            'SELECT version FROM generative_templates WHERE template_id=?',
            (str(template.template_id),),
        ).fetchone()
        if row is not None:
            latest_ver = int(row[0])
    except Exception:
        latest_ver = None
    if latest_ver is not None and req_ver < latest_ver:
        return belief_at(model, archive, template, clock=clock)
    return current_belief(model, archive, template, clock=clock)


@torch.no_grad()
def compute_data_evidence_certificate(
    stats: PrimalSufficientStats,
    *,
    target_basis: torch.Tensor | None = None,
    basis_source: str = 'full_feature_identity',
    ridge: float = 0.1,
    belief_snapshot_key: str = '',
    null_rel_tol: float = 1e-10,
):
    """Export bare un-ridged `S_xx` data-evidence & target-coverage certificate.

    Strictly separates:
      1. Un-ridged data evidence `S_xx` evaluated on a sourced target basis `B`
         via generalized Rayleigh quotient `z^T B^T S_xx B z >= g z^T B^T B z`
         (with explicit numerical eigen-residual margin and nullspace count).
      2. Ridged numerical conditioning `precision = S_xx + ridge * I`, flagging
         `ridge_only_artifact=True` whenever `g_data_estimate == 0` yet `ridge * I`
         creates a positive precision floor (`ridge_gap_without_evidence`).
    """
    from scripts.ib_local.compositional_contracts import DataEvidenceCertificate

    r_val = _ridge_scalar(ridge)
    d = int(stats.feat_dim)
    s_xx = stats.s_xx.detach().to(dtype=torch.float64)
    s_xx = 0.5 * (s_xx + s_xx.T)
    dev = s_xx.device
    s_xx_trace = float(torch.trace(s_xx).item()) if d > 0 else 0.0
    # Stored FP32 sufficient statistics have already been rounded, even when
    # the decomposition below runs in FP64. Carry that input uncertainty too.
    input_roundoff = (2. * float(torch.finfo(stats.s_xx.dtype).eps)
                      * max(1., float(torch.linalg.matrix_norm(s_xx, ord='fro')))) if d else 0.

    # Separately measure ridged numerical conditioning of precision = S_xx + ridge * I.
    if d > 0:
        prec = s_xx + r_val * torch.eye(d, device=dev, dtype=torch.float64)
        prec_eigs = torch.linalg.eigvalsh(prec)
        prec_min = float(prec_eigs.min().item())
        prec_max = float(prec_eigs.max().item())
        prec_cond = float(prec_max / max(prec_min, 1e-18))
        if not bool(torch.isfinite(s_xx).all()) or prec_min - r_val < -max(input_roundoff, 1e-12):
            raise ValueError('data certificate requires finite positive semidefinite raw evidence Gram')
    else:
        prec_min = r_val
        prec_max = r_val
        prec_cond = 1.0

    if target_basis is None:
        b_mat = torch.eye(d, device=dev, dtype=torch.float64)
        b_src = str(basis_source or 'full_feature_identity')
    else:
        b_mat = target_basis.detach().to(device=dev, dtype=torch.float64)
        if b_mat.ndim == 1:
            b_mat = b_mat.unsqueeze(1)
        if b_mat.ndim != 2 or int(b_mat.shape[0]) != d:
            raise ValueError(f'target_basis must have shape ({d}, k), got {tuple(b_mat.shape)}')
        b_src = str(basis_source or 'sourced_target_basis')

    k_target = int(b_mat.shape[1])
    if d == 0 or k_target == 0:
        return DataEvidenceCertificate(
            feat_dim=d,
            target_dim=k_target,
            basis_rank=0,
            basis_source=b_src,
            g_data_estimate=0.0,
            g_data_residual_margin=0.0,
            g_data_certified_lower=0.0,
            s_xx_trace=s_xx_trace,
            target_pullback_trace=0.0,
            trace_budget_upper=0.0,
            covered_target_dim=0,
            nullspace_dim=k_target,
            has_unseen_target_direction=(k_target > 0),
            ridge=r_val,
            precision_min_eig_estimate=prec_min,
            precision_max_eig_estimate=prec_max,
            precision_cond_estimate=prec_cond,
            ridge_only_artifact=bool(prec_min > 0.0),
            n_eff=float(stats.n_eff),
            raw_count=int(stats.raw_count),
            evidence_count=len(stats.evidence_eids),
            coordinate_version=str(stats.coord_ver),
            mapping_version=str(stats.mapping_ver),
            belief_snapshot_key=str(belief_snapshot_key),
            is_numerical_estimate=True,
        )

    # Pullback matrices A = B^T S_xx B and metric M = B^T B (un-ridged!).
    a_pb = b_mat.T @ s_xx @ b_mat
    a_pb = 0.5 * (a_pb + a_pb.T)
    m_pb = b_mat.T @ b_mat
    m_pb = 0.5 * (m_pb + m_pb.T)
    pb_trace = float(torch.trace(a_pb).item())

    m_evals, m_evecs = torch.linalg.eigh(m_pb)
    m_max = float(m_evals.max().item()) if m_evals.numel() else 0.0
    m_tol = max(1e-12, 1e-12 * m_max)
    keep = m_evals > m_tol
    basis_rank = int(keep.sum().item())
    if basis_rank == 0:
        return DataEvidenceCertificate(
            feat_dim=d,
            target_dim=k_target,
            basis_rank=0,
            basis_source=b_src,
            g_data_estimate=0.0,
            g_data_residual_margin=0.0,
            g_data_certified_lower=0.0,
            s_xx_trace=s_xx_trace,
            target_pullback_trace=pb_trace,
            trace_budget_upper=0.0,
            covered_target_dim=0,
            nullspace_dim=k_target,
            has_unseen_target_direction=True,
            ridge=r_val,
            precision_min_eig_estimate=prec_min,
            precision_max_eig_estimate=prec_max,
            precision_cond_estimate=prec_cond,
            ridge_only_artifact=bool(prec_min > 0.0),
            n_eff=float(stats.n_eff),
            raw_count=int(stats.raw_count),
            evidence_count=len(stats.evidence_eids),
            coordinate_version=str(stats.coord_ver),
            mapping_version=str(stats.mapping_ver),
            belief_snapshot_key=str(belief_snapshot_key),
            is_numerical_estimate=True,
        )

    # Exact symmetric whitening on the non-degenerate range of B: W = U_r diag(lam_r^{-1/2}).
    u_r = m_evecs[:, keep]
    inv_sqrt = m_evals[keep].rsqrt()
    whitener = u_r * inv_sqrt.unsqueeze(0)
    a_white = whitener.T @ a_pb @ whitener
    a_white = 0.5 * (a_white + a_white.T)
    w_evals, w_evecs = torch.linalg.eigh(a_white)

    # Un-ridged generalized eigenvalues (do NOT filter out zeros!).
    lam_min_raw = float(w_evals[0].item())
    lam_max_raw = float(w_evals[-1].item())
    g_est = max(0.0, lam_min_raw)

    # Full eigendecomposition backward error, not just the residual of one
    # eigenpair (which only proves closeness to SOME eigenvalue).
    v_min = whitener @ w_evecs[:, 0]
    mv = m_pb @ v_min
    mv_norm = float(mv.norm().item())
    res_vec = (a_pb @ v_min) - (lam_min_raw * mv)
    res_margin = float(res_vec.norm().item()) / max(mv_norm, 1e-15)
    # Also include symmetry/roundoff floor ~ 16 * eps * max(|lam_max|, 1).
    roundoff = 16.0 * float(torch.finfo(torch.float64).eps) * max(abs(lam_max_raw), 1.0)
    reconstruction = w_evecs @ torch.diag(w_evals) @ w_evecs.T
    reconstruction_error = float(torch.linalg.matrix_norm(a_white - reconstruction, ord='fro'))
    orthogonality_error = float(torch.linalg.matrix_norm(
        w_evecs @ w_evecs.T - torch.eye(basis_rank, device=dev, dtype=torch.float64), ord='fro'))
    total_margin = max(res_margin, reconstruction_error + abs(lam_min_raw) * orthogonality_error) + roundoff + input_roundoff
    g_cert_lower = max(0.0, g_est - total_margin)

    null_thresh = max(1e-12, total_margin, float(null_rel_tol) * max(abs(lam_max_raw), 1.0))
    covered_dim = int((w_evals > null_thresh).sum().item())
    nullspace_dim = int(max(0, basis_rank - covered_dim))
    has_unseen = bool(nullspace_dim > 0)
    tr_white = float(torch.trace(a_white).item())
    trace_budget_upper = max(0.0, tr_white) / float(max(1, basis_rank))
    ridge_artifact = bool((g_est <= null_thresh) and (prec_min > 0.0))

    return DataEvidenceCertificate(
        feat_dim=d,
        target_dim=k_target,
        basis_rank=basis_rank,
        basis_source=b_src,
        g_data_estimate=g_est,
        g_data_residual_margin=total_margin,
        g_data_certified_lower=g_cert_lower,
        s_xx_trace=s_xx_trace,
        target_pullback_trace=pb_trace,
        trace_budget_upper=trace_budget_upper,
        covered_target_dim=covered_dim,
        nullspace_dim=nullspace_dim,
        has_unseen_target_direction=has_unseen,
        ridge=r_val,
        precision_min_eig_estimate=prec_min,
        precision_max_eig_estimate=prec_max,
        precision_cond_estimate=prec_cond,
        ridge_only_artifact=ridge_artifact,
        n_eff=float(stats.n_eff),
        raw_count=int(stats.raw_count),
        evidence_count=len(stats.evidence_eids),
        coordinate_version=str(stats.coord_ver),
        mapping_version=str(stats.mapping_ver),
        belief_snapshot_key=str(belief_snapshot_key),
        is_numerical_estimate=True,
    )


@torch.no_grad()
def compute_shared_evidence_gain_certificate(
    stats_base: PrimalSufficientStats,
    stats_added: PrimalSufficientStats,
    *,
    target_basis: torch.Tensor | None = None,
    basis_source: str = 'full_feature_identity',
    ridge: float = 0.1,
) -> dict[str, Any]:
    """Verify `shared_evidence_preserves_coercivity` and `shared_evidence_adds_target_gap` on bare `S_xx`."""
    c_base = compute_data_evidence_certificate(
        stats_base, target_basis=target_basis, basis_source=basis_source, ridge=ridge,
    )
    c_add = compute_data_evidence_certificate(
        stats_added, target_basis=target_basis, basis_source=basis_source, ridge=ridge,
    )
    # Reject overlapping event identities and incompatible coordinate/mapping
    # versions. Without per-event rows an overlap cannot be subtracted safely.
    combined = stats_base.merge(stats_added)
    c_comb = compute_data_evidence_certificate(
        combined, target_basis=target_basis, basis_source=basis_source, ridge=ridge,
    )
    delta_g = float(c_comb.g_data_estimate - c_base.g_data_estimate)
    nullspace_reduced = int(c_base.nullspace_dim - c_comb.nullspace_dim)
    return dict(
        base=c_base.to_record(),
        added=c_add.to_record(),
        combined=c_comb.to_record(),
        delta_g_data=delta_g,
        nullspace_reduced=nullspace_reduced,
        coercivity_preserved=(c_comb.g_data_estimate + 1e-12 >= c_base.g_data_estimate),
        shared_evidence_helped=(delta_g > 1e-12 or nullspace_reduced > 0),
    )
