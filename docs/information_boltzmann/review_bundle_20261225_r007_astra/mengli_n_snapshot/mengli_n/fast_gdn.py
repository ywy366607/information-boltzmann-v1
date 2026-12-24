"""Fused recurrence for the trunk's Gated DeltaNet layers (infra, 12-22; behaviour-preserving).

T0/T1 and the small-body probe showed that a tick's cost is set by the per-position Python loop
in ``GatedDeltaNetLayer.forward`` (about a dozen tiny GPU kernels per byte and layer), not by the
width of the trunk. This module runs the whole loop of one layer inside one Triton kernel, forward
and backward, with the same mathematics step for step, including the per-step content budget
(``admit_association_content``, Lean reference reviews/budgeted_association_write_20261103.lean):

    e_t = v_t - (a_t S_{t-1})^T k_t
    P_t = a_t S_{t-1} + b_t k_t e_t^T
    S_t = P_t * budget / max(row_i |P_t|, col_j |P_t|, budget)
    o_t = S_t^T q_t

The backward is hand-derived BPTT over stored states, with PyTorch's conventions at ties
(``torch.maximum`` splits the gradient, ``clamp_min`` passes it at equality, ``abs`` has slope 0
at 0). Only the ``decay_then_delta`` recurrence with a positive budget and no shares is fused;
everything else falls back to the original forward. The protected source tree is never edited:
``install()`` replaces the layer class's forward at run time. Equivalence is checked against the
original loop (tests/test_fast_gdn.py) and adopted with a declared tolerance.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fwd(Q, K, V, A, Bt, S0, O, ST, ERR, PLAST, SALL, T, H, budget,
         DK: tl.constexpr, DV: tl.constexpr, SAVE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    ri = tl.arange(0, DK)
    cj = tl.arange(0, DV)
    s_off = ((b * H + h) * DK + ri[:, None]) * DV + cj[None, :]
    S = tl.load(S0 + s_off)
    P = S
    for t in range(T):
        bt = (b * T + t) * H + h
        k = tl.load(K + bt * DK + ri)
        q = tl.load(Q + bt * DK + ri)
        v = tl.load(V + bt * DV + cj)
        a = tl.load(A + bt)
        bb = tl.load(Bt + bt)
        vhat = tl.sum((a * S) * k[:, None], axis=0)
        e = v - vhat
        P = a * S + bb * (k[:, None] * e[None, :])
        m = tl.abs(P)
        row = tl.sum(m, axis=1)
        col = tl.sum(m, axis=0)
        den = tl.maximum(tl.maximum(row[:, None], col[None, :]), budget)
        S = P * (budget / den)
        o = tl.sum(S * q[:, None], axis=0)
        tl.store(O + bt * DV + cj, o)
        tl.store(ERR + bt, tl.sum(e * e, axis=0) / DV)
        if SAVE:
            tl.store(SALL + (bt * DK + ri[:, None]) * DV + cj[None, :], S)
    tl.store(ST + s_off, S)
    tl.store(PLAST + s_off, P)


@triton.jit
def _bwd(Q, K, V, A, Bt, S0, SALL, DO, DST, DQ, DK_, DV_, DA, DB, DS0, T, H, budget,
         DK: tl.constexpr, DV: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    ri = tl.arange(0, DK)
    cj = tl.arange(0, DV)
    s_off = ((b * H + h) * DK + ri[:, None]) * DV + cj[None, :]
    dS = tl.load(DST + s_off)
    for i in range(T):
        t = T - 1 - i
        bt = (b * T + t) * H + h
        if t == 0:
            Sp = tl.load(S0 + s_off)
        else:
            Sp = tl.load(SALL + ((bt - H) * DK + ri[:, None]) * DV + cj[None, :])
        k = tl.load(K + bt * DK + ri)
        q = tl.load(Q + bt * DK + ri)
        v = tl.load(V + bt * DV + cj)
        a = tl.load(A + bt)
        bb = tl.load(Bt + bt)
        # recompute the step
        kS = tl.sum(Sp * k[:, None], axis=0)          # S_prev^T k
        e = v - a * kS
        P = a * Sp + bb * (k[:, None] * e[None, :])
        m = tl.abs(P)
        row = tl.sum(m, axis=1)
        col = tl.sum(m, axis=0)
        rowb = row[:, None] + 0.0 * P
        colb = col[None, :] + 0.0 * P
        mx = tl.maximum(rowb, colb)
        den = tl.maximum(mx, budget)
        c = budget / den
        S = P * c
        # readout o = S^T q
        do = tl.load(DO + bt * DV + cj)
        dS = dS + q[:, None] * do[None, :]
        tl.store(DQ + bt * DK + ri, tl.sum(S * do[None, :], axis=1))
        # admit: S = P * budget / den
        dP = dS * c
        g = -dS * P * c / den
        passed = tl.where(mx >= budget, 1.0, 0.0)
        to_row = tl.where(rowb > colb, 1.0, tl.where(rowb == colb, 0.5, 0.0)) * passed
        to_col = tl.where(colb > rowb, 1.0, tl.where(rowb == colb, 0.5, 0.0)) * passed
        drow = tl.sum(g * to_row, axis=1)
        dcol = tl.sum(g * to_col, axis=0)
        sgn = tl.where(P > 0, 1.0, tl.where(P < 0, -1.0, 0.0))
        dP = dP + sgn * (drow[:, None] + dcol[None, :])
        # P = a S_prev + bb k e^T
        dSp = a * dP
        da = tl.sum(tl.sum(dP * Sp, axis=1), axis=0)
        dbb = tl.sum(tl.sum(dP * (k[:, None] * e[None, :]), axis=1), axis=0)
        dk = bb * tl.sum(dP * e[None, :], axis=1)
        de = bb * tl.sum(dP * k[:, None], axis=0)
        # e = v - a S_prev^T k
        dv = de
        dSp = dSp - a * (k[:, None] * de[None, :])
        dk = dk - a * tl.sum(Sp * de[None, :], axis=1)
        da = da - tl.sum(de * kS, axis=0)
        tl.store(DK_ + bt * DK + ri, dk)
        tl.store(DV_ + bt * DV + cj, dv)
        tl.store(DA + bt, da)
        tl.store(DB + bt, dbb)
        dS = dSp
    tl.store(DS0 + s_off, dS)


class _Recurrence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, a, bt, s0, budget):
        B, T, H, DK = q.shape
        DV = v.shape[-1]
        O = torch.empty(B, T, H, DV, device=q.device, dtype=torch.float32)
        ST = torch.empty(B, H, DK, DV, device=q.device, dtype=torch.float32)
        PL = torch.empty_like(ST)
        ERR = torch.empty(B, T, H, device=q.device, dtype=torch.float32)
        save = any(x.requires_grad for x in (q, k, v, a, bt, s0))
        SALL = torch.empty(B, T, H, DK, DV, device=q.device, dtype=torch.float32) if save else ST
        _fwd[(B * H,)](q, k, v, a, bt, s0, O, ST, ERR, PL, SALL, T, H, float(budget), DK=DK, DV=DV, SAVE=save)
        if save:
            ctx.save_for_backward(q, k, v, a, bt, s0, SALL)
        ctx.budget = float(budget)
        ctx.mark_non_differentiable(ERR, PL)
        return O, ST, ERR, PL

    @staticmethod
    def backward(ctx, dO, dST, dERR, dPL):
        q, k, v, a, bt, s0, SALL = ctx.saved_tensors
        B, T, H, DK = q.shape
        DV = v.shape[-1]
        dO = torch.zeros_like(SALL[..., 0, :]) if dO is None else dO.contiguous().float()
        dST = torch.zeros_like(s0) if dST is None else dST.contiguous().float()
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        da, db, ds0 = torch.empty_like(a), torch.empty_like(bt), torch.empty_like(s0)
        _bwd[(B * H,)](q, k, v, a, bt, s0, SALL, dO, dST, dq, dk, dv, da, db, ds0, T, H, ctx.budget, DK=DK, DV=DV)
        return dq, dk, dv, da, db, ds0, None


def recurrence(q, k, v, a, bt, s0, budget):
    """q, k: [B,T,H,DK]; v: [B,T,H,DV]; a, bt: [B,T,H]; s0: [B,H,DK,DV] (all float32, CUDA).
    Returns outputs [B,T,H,DV], final state, per-step squared error mean [B,T,H], last proposal."""
    return _Recurrence.apply(q.contiguous().float(), k.contiguous().float(), v.contiguous().float(),
                             a.contiguous().float(), bt.contiguous().float(), s0.contiguous().float(), budget)


@triton.jit
def _conv_chan(U, HIST, CONVW, HN, ch, tap, KW: tl.constexpr):
    """Depthwise causal conv for channels ``ch`` over (history, now); writes the next history."""
    lane = tap < KW - 1
    now = tl.load(U + ch)
    hist = tl.load(HIST + ch[:, None] * (KW - 1) + tap[None, :], mask=lane[None, :], other=0.0)
    w_hist = tl.load(CONVW + ch[:, None] * KW + tap[None, :], mask=lane[None, :], other=0.0)
    w_now = tl.load(CONVW + ch * KW + (KW - 1))
    pre = tl.sum(hist * w_hist, axis=1) + w_now * now
    nxt = tl.load(HIST + ch[:, None] * (KW - 1) + tap[None, :] + 1, mask=(tap[None, :] < KW - 2), other=0.0)
    nxt = tl.where(tap[None, :] == KW - 2, now[:, None] + 0.0 * nxt, nxt)
    tl.store(HN + ch[:, None] * (KW - 1) + tap[None, :], nxt, mask=lane[None, :])
    return pre / (1.0 + tl.exp(-pre))


@triton.jit
def _decode_head(U, BETAB, ALOG, DTB, CONVW, HIST, S0, Z, SN, HN, budget, d, H,
                 DK: tl.constexpr, KW: tl.constexpr, KP: tl.constexpr):
    """One byte, one head: depthwise causal conv over (history, now), q/k normalisation,
    retention and write strength, the budgeted delta step, readout gated by silu(g)."""
    h = tl.program_id(0)
    ri = tl.arange(0, DK)
    tap = tl.arange(0, KP)
    q = _conv_chan(U, HIST, CONVW, HN, h * DK + ri, tap, KW)
    k = _conv_chan(U, HIST, CONVW, HN, d + h * DK + ri, tap, KW)
    v = _conv_chan(U, HIST, CONVW, HN, 2 * d + h * DK + ri, tap, KW)
    q = q / tl.maximum(tl.sqrt(tl.sum(q * q, axis=0)), 1e-12)
    k = k / tl.maximum(tl.sqrt(tl.sum(k * k, axis=0)), 1e-12)
    ua = tl.load(U + 4 * d + h) + tl.load(DTB + h)
    soft = tl.where(ua > 20.0, ua, tl.log(1.0 + tl.exp(ua)))
    a = tl.exp(-tl.exp(tl.load(ALOG + h)) * soft)
    ub = tl.load(U + 4 * d + H + h) + tl.load(BETAB + h)
    bb = 1.0 / (1.0 + tl.exp(-ub))
    cj = tl.arange(0, DK)
    s_off = (h * DK + ri[:, None]) * DK + cj[None, :]
    S = tl.load(S0 + s_off)
    vhat = tl.sum((a * S) * k[:, None], axis=0)
    e = v - vhat
    P = a * S + bb * (k[:, None] * e[None, :])
    m = tl.abs(P)
    den = tl.maximum(tl.maximum(tl.sum(m, axis=1)[:, None], tl.sum(m, axis=0)[None, :]), budget)
    S = P * (budget / den)
    tl.store(SN + s_off, S)
    o = tl.sum(S * q[:, None], axis=0)
    g = tl.load(U + 3 * d + h * DK + cj)
    tl.store(Z + h * DK + cj, o * (g / (1.0 + tl.exp(-g))))


_WEIGHTS = {}
DECODE_STEP = True  # one-byte no-grad path; False for comparisons


def _cached(layer, names):
    """Concatenated projection weights, rebuilt only when a parameter changed (once per tick)."""
    params = [getattr(layer, n).weight for n in names]
    key = (id(layer), tuple(names))
    stamp = tuple((p.data_ptr(), p._version) for p in params)
    hit = _WEIGHTS.get(key)
    if hit is None or hit[0] != stamp:
        hit = (stamp, torch.cat([p.detach() for p in params], 0).contiguous())
        _WEIGHTS[key] = hit
    return hit[1]


def _decode_step(self, x, state):
    """T == 1, no gradient, B == 1: a handful of kernels per layer instead of about sixty."""
    d, H, dk = self.d, self.heads, self.dk
    x_norm = self.norm(x)
    u = F.linear(x_norm, _cached(self, ('q_proj', 'k_proj', 'v_proj', 'g_proj', 'alpha_proj', 'beta_proj'))).reshape(-1)
    S = state[:, :self.matrix_size].contiguous()
    hist = state[:, self.matrix_size:].contiguous()
    z = torch.empty(d, device=x.device, dtype=torch.float32)
    S_next = torch.empty_like(S)
    h_next = torch.empty_like(hist)
    kp = triton.next_power_of_2(max(2, self.conv_kernel - 1))
    _decode_head[(H,)](u, self.beta_proj.bias, self.A_log, self.dt_bias, self.qkv_conv.weight, hist, S, z,
                       S_next, h_next, self.content_budget, d, H, DK=dk, KW=self.conv_kernel, KP=kp)
    result = x + F.linear(z.view(1, 1, d), self.o_proj.weight)
    if self.mlp is not None:
        normalized = self.mlp_norm(result)
        gu = F.linear(normalized, _cached(self.mlp, ('gate', 'up')))
        half = gu.shape[-1] // 2
        result = result + F.linear(F.silu(gu[..., :half]) * gu[..., half:], self.mlp['down'].weight)
    return result, torch.cat((S_next, h_next), dim=-1), {}


ORIGINAL = {}


def _fused_forward(self, x, state):
    if (self.recurrence != 'decay_then_delta' or not self.content_budget or self.share_size
            or not x.is_cuda or x.dtype != torch.float32):
        return ORIGINAL['forward'](self, x, state)
    B, T, d = x.shape
    if T == 0:
        raise ValueError("at least one input event is required")
    if (DECODE_STEP and T == 1 and B == 1 and not torch.is_grad_enabled() and self.conv_kernel >= 2 and self.decay_init != 'constant'
            and self.dk == self.dv and self.dk in (16, 32, 64)):
        return _decode_step(self, x, state)
    x_norm = self.norm(x)
    q = self.q_proj(x_norm).view(B, T, self.heads, self.dk)
    k = self.k_proj(x_norm).view(B, T, self.heads, self.dk)
    v = self.v_proj(x_norm).view(B, T, self.heads, self.dv)
    next_history = None
    if self.conv_kernel:
        S = state[:, :self.matrix_size].reshape(B, self.heads, self.dk, self.dv)
        history = state[:, self.matrix_size:].reshape(B, 3 * d, self.conv_kernel - 1)
        projected = torch.cat((q.reshape(B, T, d), k.reshape(B, T, d), v.reshape(B, T, d)), dim=-1).transpose(1, 2)
        mixed, next_history = self._mix_qkv(projected, history)
        q, k, v = [part.reshape(B, T, self.heads, self.dk) for part in mixed.transpose(1, 2).split(d, dim=-1)]
    else:
        S = state
    g = self.g_proj(x_norm)
    alpha = self.retention(x_norm)
    beta = torch.sigmoid(self.beta_proj(x_norm))
    q = F.normalize(q, dim=-1)
    k = F.normalize(k, dim=-1)
    out, S, err, proposed = recurrence(q, k, v, alpha, beta, S, self.content_budget)
    correction = (S.detach() - proposed).square().mean().sqrt()
    out = self.o_proj(out.reshape(B, T, d) * F.silu(g))
    result = x + out
    if self.mlp is not None:
        normalized = self.mlp_norm(result)
        result = result + self.mlp["down"](F.silu(self.mlp["gate"](normalized)) * self.mlp["up"](normalized))
    diagnostics = {
        "alpha_mean": alpha.detach().mean(), "beta_mean": beta.detach().mean(),
        "error_norm": err.mean().sqrt(), "state_norm": S.detach().square().mean().sqrt(),
        "budget_correction_rms": correction,
        "content_mass_max": torch.maximum(S.detach().abs().sum(-1).max(), S.detach().abs().sum(-2).max()),
    }
    if self.conv_kernel:
        S = torch.cat([S.reshape(B, self.matrix_size), next_history.reshape(B, self.history_size)], dim=-1)
    return result, S, diagnostics


def install(layer_cls) -> None:
    """Replace ``layer_cls.forward`` by the fused forward (idempotent); ``uninstall`` restores."""
    if 'forward' not in ORIGINAL:
        ORIGINAL['forward'] = layer_cls.forward
        ORIGINAL['cls'] = layer_cls
    layer_cls.forward = _fused_forward


def uninstall() -> None:
    if 'forward' in ORIGINAL:
        ORIGINAL['cls'].forward = ORIGINAL['forward']
