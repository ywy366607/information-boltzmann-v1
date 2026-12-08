"""Unified Continuous Language-Causal Body on a Single Associative/Co-evolutionary Substrate.

Implements Equations (1)-(5) and physical computability bounds (§1.6-1.7) of
``LANGUAGE_CAUSAL_UNIFIED_BODY_BLUEPRINT_20261207.md``:

- **Retains the Three Verified Hybrid Crown Jewels from `16025`**:
  1. CPU/memmap `RetrievedCreditTable` (Byte n-gram Fast Table, 0 GPU VRAM);
  2. Lightweight Hot/Cold `UnifiedExperienceArchive` (~4 KiB anchors + sufficient
     commitment context, zero tens-of-MB full-layer `S_t` snapshots);
  3. Full-layer `PastPresentField` (`M_{l,t}`) + `HNetDynamicChunker` + 32-layer
     `TableGDN` (`~30.16M` parameters).
- **Strips Out All Fragmented Exoskeleton & Dead Kinetic Baggage**:
  Zero `comp_buf`, zero SQLite `disc_rel` rules, zero 6-role feature templates,
  zero `_open` string deduplication, zero detached draft-pool recipient router,
  and zero `BFSS` commutator / matrix momentum `P` / `PhaseSpaceBoltzmann` thermostat.
- **Unified Closed-Loop Generative Dynamics**:
  * Eq (1): Fast-table gating + full-layer `M_{l,t}` co-evolution + bounded multi-hop
    associative re-entry (`R_CC`) + symmetry-broken `K_H` latent receipt-prediction
    modes (differentiated via posterior responsibility + `SIGReg` anti-collapse)
    + directional latent tension trace `u_t^{open}`.
  * Eq (3): Closed-form Jensen-Shannon modal disagreement `I(H; Z_E) - C_full`,
    collective-surprisal blind-spot mode recruitment, and empty-prefix silence gate
    `Psi(S_t, r) = psi(S_{t,0}, r)` with pre-locked port `ACT(id, r*)`.
  * Eq (4): Single-VJP Doob h-transform byte pullback `(E_vocab - e_bar) @ g_e / tau`
    plus constant-`K_fork` low-rank slice lookahead at high-disagreement forks.
  * Eq (5): Cross-window commitment reactivation into `M_{l,t}` ("yesterday's projected
    future settled side-by-side with today's receipt"), multi-step preconditioned
    constrained evidence minimization inside `ker J_prot(S_t^-) cap B(B_max)`, and
    enlarged-radius (`rho * B_max`) three-source discrepancy split.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import uuid
import weakref

import numba
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from scripts.ib_local.compressed_checkpoint import checkpoint_stream
from scripts.ib_local.gated_deltanet import GatedDeltaNetLM
from scripts.ib_local.hnet_chunking import HNetDynamicChunker, hnet_step_scope
from scripts.ib_local.language_navigation_kanli_v4l import live_sigreg
from scripts.ib_local.ngram_fast_table import MASK64, _mix
from scripts.ib_local.past_present_coevolution import PastPresentField
from scripts.ib_local.retrieved_table_credit import RetrievedCreditTable
from scripts.ib_local.table_gdn import TableGDN
from scripts.ib_local.unified_membrane_archive import (
    MembraneAct,
    MembraneDo,
    MembraneIdle,
    MembraneObs,
    UmweltMembraneHost,
    UnifiedExperienceArchive,
)


END_BYTE = 10  # '\n'


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


@numba.njit(cache=True)
def _query_table_readonly(
    tokens: np.ndarray,
    rows: np.ndarray,
    count: np.ndarray,
    tag: np.ndarray,
    err: np.ndarray,
    orders: np.ndarray,
    heads: int,
    slots: int,
    err_floor: float,
    prior_weight: float,
    history: np.uint64,
    out_logp: np.ndarray,
) -> np.uint64:
    """Read-only byte n-gram fast-table log-prior evaluation (zero mutation of slots)."""
    n_orders = orders.shape[0]
    vocab = rows.shape[1]
    p = np.empty(vocab, dtype=np.float64)
    for t in range(tokens.shape[0]):
        history = ((history << np.uint64(8)) | np.uint64(tokens[t])) & MASK64
        for j in range(vocab):
            p[j] = prior_weight / vocab
        total = prior_weight
        for o in range(n_orders):
            n = orders[o]
            key = history & ((np.uint64(1) << np.uint64(8 * n)) - np.uint64(1)) if n < 8 else history
            for h in range(heads):
                code = _mix(key ^ _mix(np.uint64(o * 131 + h * 7919 + 1)))
                slot = (o * heads + h) * slots + np.int64(code & np.uint64(slots - 1))
                fp = np.uint16(((code >> np.uint64(40)) & np.uint64(0xFFFF)) | np.uint64(1))
                if tag[slot] == fp and count[slot] > 0:
                    c = count[slot]
                    w = c / (c + 1.0) / (err[slot] + err_floor)
                    total += w
                    for j in range(vocab):
                        p[j] += w * rows[slot, j]
        for j in range(vocab):
            out_logp[t, j] = math.log(max(p[j] / total, 1e-12))
    return history


def valid_utf8_continuations(prefix: bytes, remaining: int) -> list[int]:
    """Strict UTF-8 continuation bytes within remaining payload budget (`END_BYTE=10` stops)."""
    try:
        prefix.decode("utf-8")
    except UnicodeDecodeError as err:
        tail = prefix[err.start :]
        first = tail[0]
        if len(tail) == 1 and first in (0xE0, 0xED, 0xF0, 0xF4):
            lo, hi = {
                0xE0: (0xA0, 0xC0),
                0xED: (0x80, 0xA0),
                0xF0: (0x90, 0xC0),
                0xF4: (0x80, 0x90),
            }[first]
            return list(range(lo, hi))
        return list(range(0x80, 0xC0))
    legal: list[int] = []
    if remaining >= 1:
        legal.extend(range(32 if prefix else 33, 127))
    if remaining >= 2:
        legal.extend(range(0xC2, 0xE0))
    if remaining >= 3:
        legal.extend(range(0xE0, 0xF0))
    if remaining >= 4:
        legal.extend(range(0xF0, 0xF5))
    if prefix:
        legal.append(END_BYTE)
    return legal


def serialize_membrane_frame(kind: str, port: str, payload: bytes) -> bytes:
    """Emit clean natural UTF-8 line across the Membrane (envelope carries `kind` and `port`)."""
    del kind, port
    clean = payload.strip(b"\r\n")
    return clean + b"\n"


def solve_preconditioned_constrained_revision(
    loss_fn,
    s_base: torch.Tensor,
    q_prot: torch.Tensor,
    precond_diag: torch.Tensor,
    *,
    b_max: float,
    rho_diag: float = 2.5,
    k_rev: int = 4,
    step_lr: float = 0.35,
    loss_floor: float = 0.0,
    conflict_eps: float = 1e-3,
) -> dict:
    """Solve Eq. (5) constrained evidence minimization in `ker J_prot cap B(B_max)` + 3-source split.

    `q_prot` has orthonormal rows `[r_prot, N]` (`Q @ Q^T = I`).
    Uses `k_rev >= 2` preconditioned steps inside `ker J_prot` so anisotropic curvature
    rotates updates into feasible orthogonal features rather than falling back to
    naive 1-step Euclidean projection `P_perp Delta S_raw`.
    """
    flat_base = s_base.detach().reshape(-1)
    n_dim = flat_base.numel()
    inv_metric = (1.0 / precond_diag.reshape(-1).clamp_min(1e-4)).detach()
    inv_metric = inv_metric / inv_metric.mean().clamp_min(1e-8)

    def project_null(vec: torch.Tensor) -> torch.Tensor:
        if q_prot.numel() == 0:
            return vec
        # Perform projection in float64 for machine-precision nullspace invariance
        v64 = vec.double()
        q64 = q_prot.double()
        v64 = v64 - q64.T @ (q64 @ v64)
        # Re-orthogonalize once (modified Gram-Schmidt pass) against numerical roundoff
        v64 = v64 - q64.T @ (q64 @ v64)
        return v64.to(vec.dtype)

    def project_ball(vec: torch.Tensor, radius: float) -> torch.Tensor:
        norm = vec.norm()
        if float(norm.item()) > radius:
            return vec * (radius / norm.clamp_min(1e-12))
        return vec

    def optimize_delta(radius: float, constrained: bool) -> tuple[torch.Tensor, float, torch.Tensor]:
        delta = torch.zeros_like(flat_base)
        with torch.no_grad():
            best_loss = float(loss_fn(s_base.detach()).item())
        best_delta = delta.clone()
        for _ in range(max(2, int(k_rev))):
            cand = (flat_base + delta).detach().requires_grad_(True)
            val = loss_fn(cand.reshape_as(s_base))
            grad = torch.autograd.grad(val, cand, retain_graph=False, create_graph=False)[0].detach()
            step_dir = inv_metric * grad
            if constrained:
                step_dir = project_null(step_dir)
            d_norm = step_dir.norm()
            if float(d_norm.item()) < 1e-10:
                break
            unit_dir = step_dir / d_norm
            # Backtracking line search inside feasible ball guarantees strict descent without overshoot
            alpha_try = min(float(radius), float(grad.dot(unit_dir).abs().item()) * float(step_lr) * 2.0 + 0.25 * radius)
            accepted = False
            with torch.no_grad():
                for shrink in (1.0, 0.5, 0.25, 0.1):
                    prop = delta - (alpha_try * shrink) * unit_dir
                    if constrained:
                        prop = project_null(prop)
                    prop = project_ball(prop, radius)
                    l_try = float(loss_fn((flat_base + prop).reshape_as(s_base)).item())
                    if l_try <= best_loss:
                        delta = prop
                        best_loss = l_try
                        best_delta = prop.clone()
                        accepted = True
                        break
            if not accepted:
                break
        cand_end = (flat_base + best_delta).detach().requires_grad_(True)
        with torch.enable_grad():
            val_end = loss_fn(cand_end.reshape_as(s_base))
            grad_end = torch.autograd.grad(val_end, cand_end)[0].detach()
        return best_delta.detach(), best_loss, grad_end

    with torch.no_grad():
        loss_before = float(loss_fn(s_base.detach()).item())

    # 1. Actual feasible revision inside `ker J_prot cap B(b_max)`
    delta_star_flat, loss_feasible, grad_feasible = optimize_delta(b_max, constrained=True)

    # 2. Enlarged-radius (`rho * b_max`) diagnostic solves (never written to state!)
    rho_radius = float(rho_diag) * float(b_max)
    _, loss_rho_ker, _ = optimize_delta(rho_radius, constrained=True)
    _, loss_rho_unc, _ = optimize_delta(rho_radius, constrained=False)

    # Compare against naive post-hoc projection `P_perp(Delta S_raw)` where `Delta S_raw` is the unconstrained step
    cand0 = flat_base.detach().requires_grad_(True)
    val0 = loss_fn(cand0.reshape_as(s_base))
    grad0 = torch.autograd.grad(val0, cand0)[0].detach()
    raw_unconstrained = project_ball(
        -grad0 / grad0.norm().clamp_min(1e-8) * min(b_max, float(grad0.norm().item()) * step_lr),
        b_max,
    )
    naive_delta = project_ball(project_null(raw_unconstrained), b_max)
    with torch.no_grad():
        loss_naive_proj = float(loss_fn((flat_base + naive_delta).reshape_as(s_base)).item())

    # 3. Three-source discrepancy decomposition (Eq. 5)
    baseline_ref = max(loss_rho_unc, float(loss_floor))
    delta_conflict = max(0.0, loss_rho_ker - baseline_ref)
    delta_step_clip = max(0.0, loss_feasible - loss_rho_ker)
    delta_cap_floor = max(0.0, loss_rho_unc - float(loss_floor))
    is_true_conflict = delta_conflict > float(conflict_eps)

    max_ortho_err = 0.0
    if q_prot.numel() > 0:
        max_ortho_err = float((q_prot.double() @ delta_star_flat.double()).abs().max().item())

    return dict(
        delta_star=delta_star_flat.reshape_as(s_base),
        grad_post=grad_feasible.reshape_as(s_base),
        next_precond=0.9 * precond_diag.reshape(-1) + 0.1 * grad0.square(),
        loss_before=loss_before,
        loss_feasible=loss_feasible,
        loss_naive_proj=loss_naive_proj,
        loss_rho_ker=loss_rho_ker,
        loss_rho_unc=loss_rho_unc,
        delta_conflict=delta_conflict,
        delta_step_clip=delta_step_clip,
        delta_cap_floor=delta_cap_floor,
        is_true_conflict=is_true_conflict,
        protected_rank=int(q_prot.shape[0]) if q_prot.ndim == 2 else 0,
        max_nullspace_violation=max_ortho_err,
    )


def affine_pow_fold(alpha: float, n: int) -> tuple[float, float]:
    """V0 Block B exact O(log n) binary-exponentiation fold of `u_{t+1} = alpha * u_t + b`.

    Returns `(a_n, s_n)` such that `u_n = a_n * u_0 + s_n * b` in `<= 2*floor(log2(n)) + 2` steps.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    a_acc = 1.0
    s_acc = 0.0
    a_base = float(alpha)
    s_base = 1.0
    k = int(n)
    while k > 0:
        if k & 1:
            s_acc = a_base * s_acc + s_base
            a_acc = a_base * a_acc
        s_base = (a_base + 1.0) * s_base
        a_base = a_base * a_base
        k >>= 1
    return a_acc, s_acc


class EndogenousCausalHead(nn.Module):
    """Latent multi-hop associative re-entry (with Gap-E early folding), symmetry-broken `K_H` modes,
    `V2/V8` explicit unresolved sink mass `m_perp`, and calibrated potential `psi`.

    Contains zero external symbol tables or discrete rule slots.
    """

    def __init__(
        self,
        d_model: int = 256,
        latent_dim: int = 128,
        heads: int = 8,
        coev_rank: int = 32,
        d_tension: int = 64,
        k_modes: int = 6,
        v_receipt_codebook: int = 32,
        m_hops: int = 3,
        fold_tol: float = 0.08,
        ports: tuple[str, ...] = ("mother", "book", "tool"),
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.latent_dim = int(latent_dim)
        self.heads = int(heads)
        self.dk = d_model // heads
        self.coev_rank = int(coev_rank)
        self.d_tension = int(d_tension)
        self.k_modes = int(k_modes)
        self.v_codebook = int(v_receipt_codebook)
        self.v_total = self.v_codebook + 1  # +1 explicit V2/V8 unresolved/unknown sink mass channel!
        self.m_hops = int(m_hops)
        self.fold_tol = float(fold_tol)
        self.ports = tuple(ports)
        self.port_to_idx = {p: i for i, p in enumerate(self.ports)}
        self._dynamic_port_buckets = 8

        self.port_emb = nn.Embedding(len(self.ports) + self._dynamic_port_buckets, d_tension)
        self.q0_proj = nn.Linear(d_model + d_tension, d_model, bias=False)
        self.hop_norm = nn.RMSNorm(d_model)
        self.coev_q = nn.Linear(d_model, coev_rank, bias=False)
        self.coev_out = nn.Linear(coev_rank, d_model, bias=False)
        self.hop_mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model, bias=False),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=False),
        )

        # Symmetry-broken K_H latent receipt-prediction modes over `V_E` known prototypes + 1 V2/V8 sink mass
        joint_dim = d_model + d_tension + d_tension
        self.mode_prior_head = nn.Linear(d_model + d_tension, k_modes)
        self.mode_predictors = nn.Linear(joint_dim, k_modes * self.v_total)
        # Learnable V_E receipt prototypes in 128D encoder latent space (SIGReg regularized)
        self.receipt_prototypes = nn.Parameter(torch.randn(v_receipt_codebook, latent_dim) * 0.25)

        # Calibration residual v_psi for soft-Bellman potential psi(S_t, r)
        self.psi_calib = nn.Sequential(
            nn.Linear(joint_dim, d_tension),
            nn.SiLU(),
            nn.Linear(d_tension, 1),
        )
        nn.init.zeros_(self.psi_calib[-1].weight)
        nn.init.zeros_(self.psi_calib[-1].bias)

        # Orthogonal symmetry-breaking initialization across the K_H mode predictors
        with torch.no_grad():
            ortho = torch.empty(k_modes * self.v_total, joint_dim)
            nn.init.orthogonal_(ortho, gain=0.8)
            self.mode_predictors.weight.copy_(ortho)
            nn.init.normal_(self.mode_predictors.bias, std=0.15)
            # Mild initial positive prior on explicit V2/V8 sink channel so unfamiliar domains start honestly uncertain
            bias_view = self.mode_predictors.bias.view(k_modes, self.v_total)
            bias_view[:, -1].add_(0.45)
            nn.init.zeros_(self.mode_prior_head.weight)
            nn.init.zeros_(self.mode_prior_head.bias)

        # Low-rank projections W_c, W_c^empty into d_tension latent tension space (Eq. 5)
        self.w_conflict = nn.Linear(d_model, d_tension, bias=False)
        self.w_idle = nn.Linear(d_model, d_tension, bias=False)
        nn.init.orthogonal_(self.w_conflict.weight, gain=0.5)
        nn.init.orthogonal_(self.w_idle.weight, gain=0.5)

        # Eq. (1) Cross-fiber bilinear/FiLM coupling R_CL:
        # Causal re-entry + modal expectation + recalled PastPresentField anchor -> Language decoder residual.
        self.cl_ctx_proj = nn.Linear(2 * d_model + latent_dim, d_model, bias=False)
        self.cl_h_proj = nn.Linear(d_model, d_model, bias=False)
        self.cl_out = nn.Linear(d_model, d_model, bias=False)
        nn.init.orthogonal_(self.cl_ctx_proj.weight, gain=1.5)
        nn.init.orthogonal_(self.cl_h_proj.weight, gain=1.0)
        nn.init.zeros_(self.cl_out.weight)

        # Gap E multi-hop -> single-hop adaptive folding telemetry
        self._reentry_calls: int = 0
        self._reentry_hops_executed: int = 0
        self._reentry_hops_max: int = 0

    def multi_hop_folding_summary(self) -> dict:
        calls = max(1, self._reentry_calls)
        max_h = max(1, self._reentry_hops_max)
        return dict(
            reentry_calls=self._reentry_calls,
            mean_effective_hops=self._reentry_hops_executed / float(calls),
            hops_saved_ratio=max(0.0, 1.0 - (self._reentry_hops_executed / float(max_h))),
        )

    def port_vector(self, port: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if port in self.port_to_idx:
            idx = self.port_to_idx[port]
        else:
            h_val = int(hashlib.blake2b(port.encode("utf-8"), digest_size=4).hexdigest(), 16)
            idx = len(self.ports) + (h_val % self._dynamic_port_buckets)
        return self.port_emb(torch.tensor([idx], device=device, dtype=torch.long)).to(dtype)

    def multi_hop_reentry(
        self,
        h_feat: torch.Tensor,
        s_mat: torch.Tensor,
        m_work: torch.Tensor,
        u_tension: torch.Tensor,
    ) -> torch.Tensor:
        """Eq. (1) & Gap E: Bounded multi-hop associative re-entry with early single-hop folding."""
        bsz = h_feat.shape[0]
        z = self.hop_norm(self.q0_proj(torch.cat((h_feat, u_tension.expand(bsz, -1)), dim=-1)))
        hops_used = 0
        for hop_i in range(self.m_hops):
            q_heads = F.normalize(z.reshape(bsz, self.heads, self.dk), dim=-1)
            assoc_read = torch.einsum("bhkv,bhk->bhv", s_mat, q_heads).reshape(bsz, self.d_model)
            qm = self.coev_q(z).unsqueeze(1)  # [B, 1, r]
            attn = torch.softmax((qm * m_work).sum(dim=-1) / math.sqrt(self.coev_rank), dim=-1)
            coev_read = self.coev_out((attn.unsqueeze(-1) * m_work).sum(dim=1))
            z_next = self.hop_norm(z + 0.5 * self.hop_mlp(torch.cat((assoc_read, coev_read), dim=-1)))
            hops_used = hop_i + 1
            rel_delta = float(((z_next - z).detach().norm() / z.detach().norm().clamp_min(1e-6)).item())
            z = z_next
            if not torch.is_grad_enabled() and rel_delta < self.fold_tol:
                break
        self._reentry_calls += 1
        self._reentry_hops_executed += hops_used
        self._reentry_hops_max += self.m_hops
        return z

    def evaluate_modes_and_potential(
        self,
        h_feat: torch.Tensor,
        s_mat: torch.Tensor,
        m_work: torch.Tensor,
        u_tension: torch.Tensor,
        port: str,
        full_cost: float,
        *,
        unexplored_mass: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Compute `pi_k`, `V2/V8` sub-probability `p_modes` + unresolved sink mass `m_perp`,
        exact JS mutual information `I(H; Z_E)`, and calibrated potential `psi(S_t, r)`.
        """
        bsz = h_feat.shape[0]
        u_exp = u_tension.expand(bsz, -1)
        z_causal = self.multi_hop_reentry(h_feat, s_mat, m_work, u_exp)
        p_vec = self.port_vector(port, h_feat.device, h_feat.dtype).expand(bsz, -1)
        joint = torch.cat((z_causal, u_exp, p_vec), dim=-1)

        pi_logits = self.mode_prior_head(torch.cat((z_causal, u_exp), dim=-1))
        pi = torch.softmax(pi_logits, dim=-1)  # [B, K_H]

        raw_modes = self.mode_predictors(joint).reshape(bsz, self.k_modes, self.v_total)
        p_full_modes = torch.softmax(raw_modes, dim=-1)  # [B, K_H, V_E + 1]
        p_modes = p_full_modes[..., : self.v_codebook]  # [B, K_H, V_E] sub-probability
        m_perp_modes = p_full_modes[..., -1]  # [B, K_H] unresolved sink mass

        # Exact closed-form Jensen-Shannon conditional mutual information over full `V_E + 1` support
        p_full_mix = torch.einsum("bk,bkv->bv", pi, p_full_modes).clamp_min(1e-12)
        p_mix = p_full_mix[..., : self.v_codebook]
        m_perp = p_full_mix[..., -1]  # [B] exact conservation: p_mix.sum(-1) + m_perp == 1
        h_mix = -(p_full_mix * p_full_mix.log()).sum(dim=-1)
        h_cond = -(p_full_modes.clamp_min(1e-12) * p_full_modes.clamp_min(1e-12).log()).sum(dim=-1)
        mi_disagreement = (h_mix - (pi * h_cond).sum(dim=-1)).clamp_min(0.0)  # [B]

        # Tension + V2/V8 explicit unresolved partiality + V11 port exploration bonus
        tension_drive = torch.tanh(u_exp.norm(dim=-1))
        v_cal = self.psi_calib(joint).squeeze(-1)
        explore_bonus = 0.08 * float(max(0.0, min(1.0, unexplored_mass)))
        psi = mi_disagreement * (1.0 + 1.5 * tension_drive) + 0.30 * m_perp + explore_bonus + v_cal - float(full_cost)
        return dict(
            z_causal=z_causal,
            pi=pi,
            p_full_modes=p_full_modes,
            p_modes=p_modes,
            p_full_mix=p_full_mix,
            p_mix=p_mix,
            m_perp=m_perp,
            m_perp_modes=m_perp_modes,
            mi=mi_disagreement,
            v_cal=v_cal,
            psi=psi,
        )

    def quantize_receipt_target(self, receipt_latent: torch.Tensor, temperature: float = 0.2) -> tuple[torch.Tensor, int, float]:
        """Soft & hard assignment of observed receipt latent `Z_E` onto the `V_E` codebook + max cosine fit."""
        q = F.normalize(receipt_latent.reshape(1, -1), dim=-1)
        protos = F.normalize(self.receipt_prototypes, dim=-1)
        cos_vals = (q @ protos.T).squeeze(0)
        max_cos = float(cos_vals.detach().max().item())
        logits = cos_vals / max(1e-3, float(temperature))
        soft_target = torch.softmax(logits, dim=-1)
        hard_idx = int(logits.argmax(dim=-1).item())
        return soft_target, hard_idx, max_cos

    def project_causal_to_language(
        self,
        h_seq: torch.Tensor,
        z_causal: torch.Tensor,
        expected_lat: torch.Tensor,
        recalled_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Eq. (1) Cross-fiber bilinear operator `R_CL`: map `(z_causal, expected_lat, recalled_feat)` into language decoder space."""
        # h_seq: [B, T, d], z_causal: [B, d], expected_lat: [B, latent_dim], recalled_feat: [B, d]
        if recalled_feat is None:
            recalled_feat = torch.zeros_like(z_causal)
        c_ctx = torch.tanh(self.cl_ctx_proj(torch.cat((z_causal, expected_lat, recalled_feat), dim=-1)))  # [B, d]
        h_mod = F.silu(self.cl_h_proj(h_seq)) * c_ctx.unsqueeze(1)
        return self.cl_out(h_mod)


class UnifiedCausalBody(nn.Module):
    """Holistic Continuous Language-Causal Life-Form Body (`~30.2M` parameters, `< 3 GB` VRAM)."""

    def __init__(
        self,
        table_gdn: TableGDN,
        encoder: nn.Linear,
        fast_table: RetrievedCreditTable,
        archive: UnifiedExperienceArchive,
        causal_head: EndogenousCausalHead,
        *,
        recurrent_state: torch.Tensor | None = None,
        lr: float = 2e-4,
        chunk_bytes: int = 256,
        boltzmann_tau: float = 0.25,
        port_costs: dict[str, float] | None = None,
        protect_layers: int = 4,
        protect_max_rank: int = 8,
        revision_b_max: float = 0.6,
        source_meta: dict | None = None,
    ):
        super().__init__()
        self.body = table_gdn
        self.encoder = encoder
        # PastPresentField accesses `owner.encoder` and `owner.memory` via `_coev_owner()`
        self.memory = archive
        self.archive = archive
        self.fast_table = fast_table
        self.causal_head = causal_head
        self.body._coev_owner = weakref.ref(self)

        self.chunk_bytes = int(chunk_bytes)
        self.boltzmann_tau = float(boltzmann_tau)
        self.port_costs = dict(port_costs or {"mother": 0.12, "tool": 0.08, "book": 0.05})
        self.protect_layers = min(int(protect_layers), len(self.body.base.layers))
        self.protect_max_rank = int(protect_max_rank)
        self.revision_b_max = float(revision_b_max)
        self.source_meta = dict(source_meta or {})

        device = next(self.body.parameters()).device
        dtype = next(self.body.parameters()).dtype
        if recurrent_state is None:
            recurrent_state = self.body.initial_state(1, device=device)
        self.register_buffer("recurrent", recurrent_state.detach().to(device=device, dtype=dtype))
        self.register_buffer(
            "u_tension",
            torch.zeros((1, self.causal_head.d_tension), device=device, dtype=dtype),
        )
        self.register_buffer(
            "sigreg_directions",
            F.normalize(torch.randn(self.encoder.out_features, 32, device=device, dtype=dtype), dim=0),
        )

        # Diagonal curvature preconditioner for fast-state constrained revision (Eq. 5)
        fast_numel = self._extract_fast_slice(self.recurrent).numel()
        self.register_buffer("fast_precond", torch.ones(fast_numel, device=device, dtype=dtype))
        # Causal online running mean of span-pooled hidden representations (O(1) isotropic de-anisotropy)
        self.register_buffer("span_mean_ema", torch.zeros(self.body.base.d, device=device, dtype=dtype))
        self.register_buffer("span_mean_count", torch.zeros((), dtype=torch.long, device=device))

        # Capture post-norm hidden representation on both grad and no_grad paths
        self._last_final_hidden: torch.Tensor | None = None
        self.body.base.final_norm.register_forward_hook(self._capture_final_hidden)

        # Multi-timescale optimizer matching §1.1 & §1.5:
        # 1) slow anchored language backbone + encoder (`lr * 0.05`) preserves 16025 fluency & coordinate frame;
        # 2) medium PastPresentField co-evolution (`lr * 1.0`) bridges archive to language;
        # 3) fast EndogenousCausalHead (`lr * 3.0`) specializes K_H modes, prototypes, psi, and bilinear R_CL.
        coev_ids = (
            {id(p) for p in self.body.coevolution.parameters()}
            if hasattr(self.body, "coevolution") and self.body.coevolution is not None
            else set()
        )
        backbone_slow = [p for p in self.body.parameters() if id(p) not in coev_ids] + list(self.encoder.parameters())
        coev_medium = [p for p in self.body.parameters() if id(p) in coev_ids]
        self.optimizer = torch.optim.AdamW(
            [
                {"params": backbone_slow, "lr": lr * 0.05},
                {"params": coev_medium, "lr": lr * 1.0},
                {"params": list(self.causal_head.parameters()), "lr": lr * 3.0},
            ],
            weight_decay=1e-4,
        )

        # Telemetry & full-cost metabolic ledger
        self.tick: int = 0
        self.updates: int = 0
        self.bytes_digested: int = 0
        self.full_cost_spent: float = 0.0
        self._table_pending_byte: int = (
            int(source_meta["pending_byte"])
            if source_meta and "pending_byte" in source_meta
            else END_BYTE
        )
        self.recent_context_bytes: bytes = b""
        self.last_episode_obs_bytes: bytes = b""
        self.last_boundary_feat: torch.Tensor = torch.zeros(self.body.base.d, device=device, dtype=dtype)
        self.clean_probe_carry: torch.Tensor = self.recurrent.detach().clone()

    def _capture_final_hidden(self, _module, _inputs, output):
        self._last_final_hidden = output

    @property
    def device(self) -> torch.device:
        return self.recurrent.device

    @property
    def physical_layer_state_size(self) -> int:
        return self.body.base.layers[0].state_size

    @classmethod
    def inherit_from_16025(
        cls,
        checkpoint_path: Path,
        *,
        expected_sha256: str | None = "9ef88f533da2132c2168015644e402fcd5e38e4ac4f4cbdf0f96c6e4575b6d83",
        device: str = "cuda",
        archive_db_path: Path | None = None,
        table_storage_dir: Path | None = None,
        spool_dir: Path | None = None,
        lr: float = 2e-4,
        chunk_bytes: int = 256,
        port_costs: dict[str, float] | None = None,
    ) -> "UnifiedCausalBody":
        """Cleanly inherit 16025 continuous hybrid substrate, stripping exoskeleton & BFSS/P/thermostat."""
        checkpoint_path = Path(checkpoint_path)
        actual_sha = sha256_path(checkpoint_path)
        if expected_sha256 is not None and actual_sha != expected_sha256:
            raise ValueError(f"16025 SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}")

        with checkpoint_stream(checkpoint_path, spool_directory=spool_dir) as stream:
            saved = torch.load(stream, map_location="cpu", weights_only=False)

        cfg = saved["config"]
        nb = cfg["native_body"]
        backbone_cfg = nb["backbone"]
        base_gdn = GatedDeltaNetLM(**backbone_cfg)
        table_gdn = TableGDN(base_gdn, use_table=True, inject_layer=nb["byte_table_layer"])

        if cfg.get("hnet_chunking") is not None:
            hc = {k: v for k, v in cfg["hnet_chunking"].items() if k != "schema" and k != "lr"}
            table_gdn.hnet_chunker = HNetDynamicChunker(backbone_cfg["d"], **hc)

        coev_cfg = cfg["past_present_coevolution"]
        field = PastPresentField(
            width=backbone_cfg["d"],
            latent=nb["latent_dim"],
            slots=coev_cfg["slots"],
            rank=coev_cfg["rank"],
        )
        field.candidate_limit = coev_cfg.get("candidate_limit", field.slots)
        field.baseline_slots = coev_cfg.get("baseline_slots", 8)
        field.admission = coev_cfg.get("admission", "positive_read_credit")
        if coev_cfg.get("realization") == "native":
            field.use_native_state()
        table_gdn.coevolution = field

        model_sd = saved["model"]
        body_sd = {k[len("body.") :]: v for k, v in model_sd.items() if k.startswith("body.")}
        table_gdn.load_state_dict(body_sd, strict=True)

        encoder = nn.Linear(backbone_cfg["d"], nb["latent_dim"], bias=False)
        encoder.weight.data.copy_(model_sd["encoder.weight"])

        # Restore 0-VRAM CPU/memmap Byte Fast Table (`22.17M` events)
        tbl_saved = saved["table"]
        tbl_cfg = tbl_saved["config"]
        fast_table = RetrievedCreditTable(
            orders=tuple(tbl_cfg["orders"]),
            heads=int(tbl_cfg["heads"]),
            slots_log2=int(tbl_cfg["slots_log2"]),
            gain_floor=float(tbl_cfg["gain_floor"]),
            err_floor=float(tbl_cfg["err_floor"]),
            prior_weight=float(tbl_cfg["prior_weight"]),
            storage=table_storage_dir,
        )
        for arr_name, arr_val in tbl_saved["arrays"].items():
            np_arr = arr_val.cpu().numpy() if torch.is_tensor(arr_val) else np.asarray(arr_val)
            getattr(fast_table, arr_name)[:] = np_arr
        fast_table.history = np.uint64(tbl_saved["history"])
        fast_table.events = int(tbl_saved["events"])

        archive = UnifiedExperienceArchive(
            width=backbone_cfg["d"],
            capacity=nb["memory_capacity"],
            topk=nb["memory_topk"],
            db_path=archive_db_path,
        )

        causal_head = EndogenousCausalHead(
            d_model=backbone_cfg["d"],
            latent_dim=nb["latent_dim"],
            heads=backbone_cfg["heads"],
            coev_rank=coev_cfg["rank"],
        )

        dev = torch.device(device)
        table_gdn = table_gdn.to(dev)
        encoder = encoder.to(dev)
        archive = archive.to(dev)
        causal_head = causal_head.to(dev)

        seeded_count = archive.seed_from_legacy_memory(model_sd)
        recurrent = saved["engine"]["recurrent"].to(dev).contiguous().clone()
        pending_byte = int(saved["engine"]["pending"])
        cycle = int(saved["cycle"])

        # Explicitly count stripped legacy tensors for transparent audit
        kept_prefixes = ("body.", "encoder.weight", "memory.")
        stripped_keys = [k for k in model_sd.keys() if not k.startswith(kept_prefixes)]

        del saved, model_sd, body_sd

        if dev.type == "cuda":
            from scripts.ib_local.gdn_fused import enable as enable_fused_gdn
            enable_fused_gdn()

        meta = dict(
            checkpoint=str(checkpoint_path.resolve()),
            sha256=actual_sha,
            inherited_cycle=cycle,
            seeded_hot_anchors=seeded_count,
            stripped_exoskeleton_and_bfss_tensor_keys=len(stripped_keys),
            fast_table_events=fast_table.events,
            pending_byte=pending_byte,
        )
        instance = cls(
            table_gdn,
            encoder,
            fast_table,
            archive,
            causal_head,
            recurrent_state=recurrent,
            lr=lr,
            chunk_bytes=chunk_bytes,
            port_costs=port_costs,
            source_meta=meta,
        )
        # Advance TableGDN on the single pending boundary byte using exact pre-pending table history
        with torch.no_grad():
            lp_pend = np.empty((1, 256), dtype=np.float32)
            _query_table_readonly(
                np.array([pending_byte], dtype=np.uint8),
                instance.fast_table.rows,
                instance.fast_table.count,
                instance.fast_table.tag,
                instance.fast_table.err,
                np.asarray(instance.fast_table.orders, dtype=np.int64),
                instance.fast_table.heads,
                1 << instance.fast_table.slots_log2,
                instance.fast_table.err_floor,
                instance.fast_table.prior_weight,
                np.uint64(instance.fast_table.history),
                lp_pend,
            )
            ids_p = torch.tensor([[pending_byte]], dtype=torch.long, device=instance.device)
            tlp_p = torch.from_numpy(lp_pend).to(instance.device).unsqueeze(0)
            _, st_p, _ = instance.body.predict(ids_p, instance.recurrent, tlp_p, decode=True)
            instance.recurrent.copy_(st_p.detach())
            if instance._last_final_hidden is not None:
                instance.last_boundary_feat.copy_(instance._last_final_hidden[0, -1].detach())
                instance._last_final_hidden = None
            instance.clean_probe_carry = instance.recurrent.detach().clone()
        return instance

    def _query_fast_table_readonly(self, payload: bytes, history_override: int | None = None) -> tuple[torch.Tensor, int]:
        arr = np.frombuffer(payload, dtype=np.uint8)
        out_logp = np.empty((len(arr), 256), dtype=np.float32)
        if history_override is None:
            # Shift live `_table_pending_byte` into a temporary copy so history ends right at the live boundary
            hist = (
                (np.uint64(self.fast_table.history) << np.uint64(8))
                | np.uint64(self._table_pending_byte & 0xFF)
            ) & MASK64
        else:
            hist = np.uint64(history_override)
        next_hist = _query_table_readonly(
            arr,
            self.fast_table.rows,
            self.fast_table.count,
            self.fast_table.tag,
            self.fast_table.err,
            np.asarray(self.fast_table.orders, dtype=np.int64),
            self.fast_table.heads,
            1 << self.fast_table.slots_log2,
            self.fast_table.err_floor,
            self.fast_table.prior_weight,
            hist,
            out_logp,
        )
        return torch.from_numpy(out_logp).to(self.device).unsqueeze(0), int(next_hist)

    def _assimilate_fast_table(self, payload: bytes) -> torch.Tensor:
        """Bit-exact prequential read + Kalman write into CPU/memmap Byte Fast Table."""
        arr = np.frombuffer(payload, dtype=np.uint8)
        prev_b = np.uint8(self._table_pending_byte & 0xFF)
        extended = np.concatenate((np.array([prev_b], dtype=np.uint8), arr))
        probs_all = []
        pos = 0
        while pos < len(arr):
            end = min(len(arr), pos + 512)
            seg = extended[pos : end + 1]
            _, probs, _ = self.fast_table.run_credit(seg, max_window=512)
            probs_all.append(probs)
            pos = end
        merged_probs = np.concatenate(probs_all, axis=0)  # [len(arr), 256], merged_probs[t] = p(arr[t] | ... arr[t-1])
        self._table_pending_byte = int(arr[-1])

        chunks_logp = []
        if len(arr) > 1:
            # For TableGDN token ids[t] = arr[t] (t = 0..T-2), next-byte table log-prior is log(merged_probs[t+1])
            chunks_logp.append(np.log(np.maximum(merged_probs[1:], 1e-12)).astype(np.float32))
        # Final position t = T-1 (after arr[-1], which is now `_table_pending_byte` and NOT yet in `fast_table.history`):
        tail_lp = np.empty((1, 256), dtype=np.float32)
        _query_table_readonly(
            arr[-1:],
            self.fast_table.rows,
            self.fast_table.count,
            self.fast_table.tag,
            self.fast_table.err,
            np.asarray(self.fast_table.orders, dtype=np.int64),
            self.fast_table.heads,
            1 << self.fast_table.slots_log2,
            self.fast_table.err_floor,
            self.fast_table.prior_weight,
            np.uint64(self.fast_table.history),
            tail_lp,
        )
        chunks_logp.append(tail_lp)
        full_logp = np.concatenate(chunks_logp, axis=0)
        assert full_logp.shape == (len(arr), 256)
        return torch.from_numpy(full_logp).to(self.device).unsqueeze(0)

    def _top_state_views(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract top-layer associative matrix `S_t^{(-1)}` `[B, H, dk, dv]` and workspace `M_t^{(-1)}` `[B, K, r]`."""
        layer = self.body.base.layers[-1]
        top = state[-1]  # [B, 11520]
        bsz = top.shape[0]
        s_mat = top[:, : layer.matrix_size].reshape(bsz, layer.heads, layer.dk, layer.dv)
        m_work = top[:, layer.state_size :].reshape(
            bsz, self.body.coevolution.slots, self.body.coevolution.rank
        )
        return s_mat, m_work

    def _extract_fast_slice(self, state: torch.Tensor) -> torch.Tensor:
        """Extract writable fast associative + co-evolution slices of top `protect_layers` layers."""
        layer = self.body.base.layers[-1]
        top_pack = state[-self.protect_layers :]  # [L_p, 1, 11520]
        s_part = top_pack[..., : layer.matrix_size]
        m_part = top_pack[..., layer.state_size :]
        return torch.cat((s_part, m_part), dim=-1).contiguous()

    def _inject_fast_slice(self, state: torch.Tensor, fast_slice: torch.Tensor) -> torch.Tensor:
        layer = self.body.base.layers[-1]
        m_sz = layer.matrix_size
        top_pack = state[-self.protect_layers :]
        conv_part = top_pack[..., m_sz : layer.state_size]
        new_s = fast_slice[..., :m_sz]
        new_m = fast_slice[..., m_sz:]
        rebuilt_top = torch.cat((new_s, conv_part, new_m), dim=-1)
        return torch.cat((state[: -self.protect_layers], rebuilt_top), dim=0)

    @torch.no_grad()
    def _update_span_mean(self, raw_span_feat: torch.Tensor) -> None:
        """Strictly causal O(1) running EMA of natural language span mean (removes RMSNorm anisotropy)."""
        v = raw_span_feat.detach().reshape(-1)
        cnt = int(self.span_mean_count.item())
        if cnt == 0:
            self.span_mean_ema.copy_(v)
        else:
            alpha = 1.0 / min(cnt + 1, 32)
            self.span_mean_ema.mul_(1.0 - alpha).add_(v, alpha=alpha)
        self.span_mean_count.add_(1)

    def _center_span_feat(self, raw_span_feat: torch.Tensor) -> torch.Tensor:
        """Remove running language anisotropy direction and restore unit-RMS scale (`sqrt(d)`)."""
        v = raw_span_feat.reshape(-1)
        if int(self.span_mean_count.item()) == 0:
            return v
        centered = v - self.span_mean_ema.detach()
        norm = centered.norm()
        if float(norm.detach().item()) < 1e-6:
            return v
        return centered * (math.sqrt(self.body.base.d) / norm)

    def _advance_table_history_readonly(self, payload: bytes) -> None:
        """Advance the 8-byte sliding fast-table context & `_table_pending_byte` WITHOUT writing counts/rows.

        Used for MengLi's own self-uttered `ACT` frames so self-generated bytes enter live context
        without polluting `RetrievedCreditTable` statistics (zero echo-chamber fast-table writes).
        """
        if not payload:
            return
        hist = np.uint64(self.fast_table.history)
        prev_b = int(self._table_pending_byte) & 0xFF
        # Shift previous pending byte + all payload bytes except the last (which becomes the new pending byte)
        seq = bytes([prev_b]) + payload
        for b in seq[:-1]:
            hist = ((hist << np.uint64(8)) | np.uint64(b)) & MASK64
        self.fast_table.history = hist
        self._table_pending_byte = int(seq[-1])

    def _recalled_field_anchor(self) -> torch.Tensor:
        """Read condition-weighted realized anchor (`long_successor`) directly from mounted `PastPresentField`.

        Prioritizes genuinely settled causal commitments (`is_causal_settled`) over calm background book slots
        so recalled anchors align both latent consequence prediction and conditional language decoding.
        """
        field = self.body.coevolution
        if not bool(field.valid.any().item()):
            return torch.zeros((1, self.body.base.d), device=self.device, dtype=self.recurrent.dtype)
        mounted_slots = field.slots_id.clamp(0, self.archive.capacity - 1)
        settled_mask = field.valid & self.archive.is_causal_settled[mounted_slots]
        logits = field.preference.masked_fill(~field.valid, -1e4) * 3.0
        if bool(settled_mask.any().item()):
            logits = logits + settled_mask.to(logits.dtype) * 2.5
        weights = torch.softmax(logits, dim=0)
        weights = weights * field.valid.to(weights.dtype)
        weights = weights / weights.sum().clamp_min(1e-8)
        return (weights[:, None] * field.anchors[3]).sum(dim=0, keepdim=True)

    @torch.no_grad()
    def _advance_bytes_no_grad(
        self,
        data: bytes,
        *,
        assimilate_table: bool,
        update_span_mean: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance recurrent state `(S_t, M_t)` over UTF-8 bytes in bounded chunks and pool span representation."""
        if not data:
            return self.last_boundary_feat.unsqueeze(0), self.recurrent
        if assimilate_table:
            table_lp = self._assimilate_fast_table(data)
        else:
            table_lp = self._query_fast_table_readonly(data)[0]
            self._advance_table_history_readonly(data)
        ids = torch.tensor(list(data), dtype=torch.long, device=self.device).unsqueeze(0)
        state = self.recurrent
        last_logits = None
        h_sum = torch.zeros(self.body.base.d, device=self.device, dtype=self.recurrent.dtype)
        h_count = 0
        total_len = ids.shape[1]
        has_trailing_nl = total_len > 1 and data[-1] == END_BYTE
        for start in range(0, total_len, self.chunk_bytes):
            end = min(total_len, start + self.chunk_bytes)
            last_logits, state, _ = self.body.predict(
                ids[:, start:end], state, table_lp[:, start:end], decode=True
            )
            if self._last_final_hidden is not None:
                h_blk = self._last_final_hidden[0].detach()
                if has_trailing_nl and end == total_len and h_blk.shape[0] > 1:
                    h_blk = h_blk[:-1]
                h_sum.add_(h_blk.sum(dim=0))
                h_count += int(h_blk.shape[0])
                self._last_final_hidden = None
        self.recurrent.copy_(state.detach())
        if h_count > 0:
            raw_span = h_sum / float(h_count)
            if update_span_mean and h_count >= 16:
                self._update_span_mean(raw_span)
            self.last_boundary_feat.copy_(self._center_span_feat(raw_span).detach())
        self.recent_context_bytes = (self.recent_context_bytes + data)[-768:]
        return last_logits[:, -1], self.recurrent

    def sequence_nll_loss(
        self,
        prefix_bytes: bytes,
        target_bytes: bytes,
        *,
        state: torch.Tensor | None = None,
        use_checkpoint: bool = True,
        causal_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute cross-entropy NLL on `target_bytes` given `prefix_bytes` without mutating live state."""
        full = prefix_bytes + target_bytes
        seq_in = full[:-1]
        table_lp, _ = self._query_fast_table_readonly(seq_in)
        ids = torch.tensor(list(seq_in), dtype=torch.long, device=self.device).unsqueeze(0)
        labels = torch.full_like(ids, -100)
        tgt_ids = torch.tensor(list(target_bytes), dtype=torch.long, device=self.device).unsqueeze(0)
        labels[:, len(prefix_bytes) - 1 :] = tgt_ids

        carry = self.recurrent.detach() if state is None else state
        total_loss = carry.new_zeros(())
        last_hidden = self.last_boundary_feat.detach()

        def run_block(b_ids, b_lbls, b_tlp, b_state, z_c, e_l):
            logits, nxt_state, _ = self.body.predict(b_ids, b_state, b_tlp, decode=True)
            h_seq = self._last_final_hidden
            self._last_final_hidden = None
            if causal_pair is not None and h_seq is not None:
                delta_h = self.causal_head.project_causal_to_language(h_seq, z_c, e_l)
                logits = logits + F.linear(delta_h, self.body.base.decoder.weight)
            ce = F.cross_entropy(logits.flatten(0, 1), b_lbls.flatten(), ignore_index=-100, reduction="sum")
            h_end = h_seq[0, -1] if h_seq is not None else logits[0, -1, : self.body.base.d]
            return ce, nxt_state, h_end

        if causal_pair is not None:
            z_causal, expected_lat = causal_pair
        else:
            z_causal = self.last_boundary_feat.new_zeros((1, self.causal_head.d_model))
            expected_lat = self.last_boundary_feat.new_zeros((1, self.causal_head.latent_dim))

        for start in range(0, ids.shape[1], self.chunk_bytes):
            end = min(ids.shape[1], start + self.chunk_bytes)
            b_ids = ids[:, start:end]
            b_lbls = labels[:, start:end]
            b_tlp = table_lp[:, start:end]
            if use_checkpoint and torch.is_grad_enabled():
                ce, carry, last_hidden = grad_checkpoint(
                    run_block, b_ids, b_lbls, b_tlp, carry, z_causal, expected_lat, use_reentrant=False
                )
            else:
                ce, carry, last_hidden = run_block(b_ids, b_lbls, b_tlp, carry, z_causal, expected_lat)
            total_loss = total_loss + ce
        return total_loss / max(1, len(target_bytes)), carry, last_hidden

    def conditional_nll_loss(
        self,
        condition_bytes: bytes,
        target_bytes: bytes,
        *,
        port: str = "mother",
        base_state: torch.Tensor | None = None,
        use_checkpoint: bool = True,
        exclude_slot: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Unified Eq. (1) cross-fiber forward operator (`R_LL + R_LC + R_CC + R_CL` + `M_{l,t}` reactivation).

        1. Comprehends `condition_bytes` cleanly into `(state_cond, h_cond)`;
        2. Mounts condition-resonant settled 4-tuple anchors into `PastPresentField` `M_{l,t}`;
        3. Runs `M_hop` associative+co-evolution re-entry (`R_CC`) & `K_H` modal expectation `expected_lat`;
        4. Scores `target_bytes` via `TableGDN` + `R_CL(z_causal, expected_lat)` over shared `decoder.weight`.
        """
        cond_clean = condition_bytes.strip(b"\r\n") or b"."
        tgt_wire = (target_bytes.strip(b"\r\n") or b".") + b"\n"
        state0 = self.clean_probe_carry.detach().clone() if base_state is None else base_state.detach().clone()

        # 1. Comprehend condition bytes (read-only table, centered span-pooled representation)
        with torch.no_grad():
            tlp_c, hist_after_cond = self._query_fast_table_readonly(cond_clean)
            ids_c = torch.tensor(list(cond_clean), dtype=torch.long, device=self.device).unsqueeze(0)
            st_c = state0
            h_sum = torch.zeros(self.body.base.d, device=self.device, dtype=state0.dtype)
            h_cnt = 0
            for start in range(0, ids_c.shape[1], self.chunk_bytes):
                end = min(ids_c.shape[1], start + self.chunk_bytes)
                _, st_c, _ = self.body.predict(
                    ids_c[:, start:end], st_c, tlp_c[:, start:end], decode=True
                )
                if self._last_final_hidden is not None:
                    h_blk = self._last_final_hidden[0].detach()
                    h_sum.add_(h_blk.sum(dim=0))
                    h_cnt += int(h_blk.shape[0])
                    self._last_final_hidden = None
            h_cond = (
                self._center_span_feat(h_sum / float(h_cnt)).detach().clone()
                if h_cnt > 0
                else self.last_boundary_feat.detach().clone()
            )

            # 2. Reactivate top-K condition-resonant settled anchors into PastPresentField M_{l,t}
            st_mounted, mount_diag = self.archive.mount_workset(
                self.body.coevolution,
                st_c,
                self.physical_layer_state_size,
                self.encoder,
                h_cond,
                exclude_pending=True,
                exclude_slot=exclude_slot,
                owner=self,
            )

        # 3. Multi-hop associative + co-evolution re-entry (R_CC) & modal consequence expectation + recalled anchor
        s_m, m_w = self._top_state_views(st_mounted)
        port_cost = self.port_costs.get(port, 0.1)
        ev_modes = self.causal_head.evaluate_modes_and_potential(
            h_cond.unsqueeze(0), s_m, m_w, self.u_tension.detach(), port, port_cost
        )
        z_causal = ev_modes["z_causal"]  # [1, d]
        p_known_norm = ev_modes["p_mix"] / ev_modes["p_mix"].sum(dim=-1, keepdim=True).clamp_min(1e-6)
        expected_lat = p_known_norm @ self.causal_head.receipt_prototypes  # [1, 128]
        recalled_feat = self._recalled_field_anchor().detach()  # [1, d]

        # 4. Score target bytes starting from the single boundary newline `\n` with bilinear R_CL modulation
        seq_in = b"\n" + tgt_wire[:-1]
        tlp_t, _ = self._query_fast_table_readonly(seq_in, history_override=hist_after_cond)
        ids_t = torch.tensor(list(seq_in), dtype=torch.long, device=self.device).unsqueeze(0)
        lbls_t = torch.tensor(list(tgt_wire), dtype=torch.long, device=self.device).unsqueeze(0)

        carry = st_mounted
        total_loss = carry.new_zeros(())
        h_tgt_sum = h_cond.new_zeros((self.body.base.d,))
        h_tgt_cnt = 0

        def run_tgt_block(b_ids, b_lbls, b_tlp, b_state, z_c, e_l, r_f):
            logits, nxt_state, _ = self.body.predict(b_ids, b_state, b_tlp, decode=True)
            h_seq = self._last_final_hidden
            self._last_final_hidden = None
            if h_seq is not None:
                delta_h = self.causal_head.project_causal_to_language(h_seq, z_c, e_l, r_f)
                logits = logits + F.linear(delta_h, self.body.base.decoder.weight)
                h_pool = h_seq[0].mean(dim=0)
            else:
                h_pool = logits[0, -1, : self.body.base.d]
            ce = F.cross_entropy(logits.flatten(0, 1), b_lbls.flatten(), reduction="sum")
            return ce, nxt_state, h_pool

        for start in range(0, ids_t.shape[1], self.chunk_bytes):
            end = min(ids_t.shape[1], start + self.chunk_bytes)
            b_ids = ids_t[:, start:end]
            b_lbls = lbls_t[:, start:end]
            b_tlp = tlp_t[:, start:end]
            if use_checkpoint and torch.is_grad_enabled():
                ce, carry, h_blk_mean = grad_checkpoint(
                    run_tgt_block,
                    b_ids,
                    b_lbls,
                    b_tlp,
                    carry,
                    z_causal,
                    expected_lat,
                    recalled_feat,
                    use_reentrant=False,
                )
            else:
                ce, carry, h_blk_mean = run_tgt_block(
                    b_ids, b_lbls, b_tlp, carry, z_causal, expected_lat, recalled_feat
                )
            total_loss = total_loss + ce
            blk_len = end - start
            h_tgt_sum = h_tgt_sum + h_blk_mean * float(blk_len)
            h_tgt_cnt += blk_len

        h_tgt_end = self._center_span_feat(h_tgt_sum / max(1.0, float(h_tgt_cnt)))
        return (
            total_loss / max(1, len(tgt_wire)),
            h_tgt_end,
            dict(
                ev_modes=ev_modes,
                h_cond=h_cond,
                mount_diag=mount_diag,
                expected_lat=expected_lat,
                recalled_feat=recalled_feat,
            ),
        )

    @torch.no_grad()
    def step_idle(self, idle_event: MembraneIdle) -> dict:
        """Eq. (1) & Prop. 5: Endogenous blank-tick evolution (`x_t = empty`).

        Runs bounded multi-hop re-entry on `(S_t, M_t)` without feeding fake tokens,
        expires overdue commitments, and accumulates unfulfilled expectation tension.
        """
        self.tick = max(self.tick + 1, int(idle_event.tick))
        expired = self.archive.expire_overdue(self.tick)
        idle_res = self.archive.pending_unfulfilled_residual(self.tick)
        for exp_item in expired:
            idle_res = idle_res + exp_item["unfulfilled_residual"]

        s_mat, m_work = self._top_state_views(self.recurrent)
        z_reentered = self.causal_head.multi_hop_reentry(
            self.last_boundary_feat.unsqueeze(0), s_mat, m_work, self.u_tension
        )
        # Update latent tension trace u_{t+1}^{open} with unfulfilled commitment residual
        idle_inj = self.causal_head.w_idle(idle_res.unsqueeze(0))
        self.u_tension.copy_(0.94 * self.u_tension + idle_inj)
        self.last_boundary_feat.copy_(0.85 * self.last_boundary_feat + 0.15 * z_reentered.squeeze(0))
        self.full_cost_spent += 0.005  # tiny internal metabolic maintenance cost
        return dict(
            tick=self.tick,
            kind="idle",
            expired_commitments=len(expired),
            tension_norm=float(self.u_tension.norm().item()),
        )

    @torch.no_grad()
    def step_idle_folded(self, n_ticks: int, *, alpha_tension: float = 0.94, fixed_idle_res: torch.Tensor | None = None) -> dict:
        """V0 Block B exact O(log n) binary-exponentiation time fold across `n_ticks` consecutive blank ticks."""
        n_ticks = int(n_ticks)
        if n_ticks <= 0:
            return dict(tick=self.tick, kind="idle_folded", n_ticks=0, expired_commitments=0, tension_norm=float(self.u_tension.norm().item()))
        self.tick += n_ticks
        expired = self.archive.expire_overdue(self.tick)
        if fixed_idle_res is None:
            idle_res = self.archive.pending_unfulfilled_residual(self.tick)
            for exp_item in expired:
                idle_res = idle_res + exp_item["unfulfilled_residual"]
        else:
            idle_res = fixed_idle_res.to(device=self.device, dtype=self.u_tension.dtype)

        idle_inj = self.causal_head.w_idle(idle_res.unsqueeze(0))
        a_n, s_n = affine_pow_fold(alpha_tension, n_ticks)
        self.u_tension.copy_(a_n * self.u_tension + s_n * idle_inj)

        s_mat, m_work = self._top_state_views(self.recurrent)
        z_reentered = self.causal_head.multi_hop_reentry(
            self.last_boundary_feat.unsqueeze(0), s_mat, m_work, self.u_tension
        )
        a_f, s_f = affine_pow_fold(0.85, n_ticks)
        self.last_boundary_feat.copy_(a_f * self.last_boundary_feat + (0.15 * s_f) * z_reentered.squeeze(0))
        self.full_cost_spent += 0.005 * float(n_ticks)
        return dict(
            tick=self.tick,
            kind="idle_folded",
            n_ticks=n_ticks,
            fold_ops=max(1, n_ticks.bit_length() * 2),
            expired_commitments=len(expired),
            tension_norm=float(self.u_tension.norm().item()),
        )

    def observe_passive(self, obs: MembraneObs, *, learn: bool = True) -> dict:
        """Digest passive `OBS(r)` stream across the Membrane, updating fast table, `(S_t, M_t)`, and archive."""
        self.tick = max(self.tick + 1, int(obs.tick))
        self.archive.expire_overdue(self.tick)
        raw = serialize_membrane_frame("OBS", obs.port, obs.payload)
        source_before = self.last_boundary_feat.detach().clone()
        prev_obs = self.last_episode_obs_bytes

        # Mount top-K relevant memories into PastPresentField M_{l,t}
        next_rec, mount_diag = self.archive.mount_workset(
            self.body.coevolution,
            self.recurrent,
            self.physical_layer_state_size,
            self.encoder,
            source_before,
            owner=self,
        )
        self.recurrent.copy_(next_rec)

        nll_val = None
        read_credit_diag = dict(applied_slots=0, mean_read_credit_signal=0.0)
        if learn and len(raw) >= 4:
            self.optimizer.zero_grad(set_to_none=True)
            self.archive.begin_read_credit()
            ctx = (
                torch.autograd.graph.save_on_cpu(pin_memory=True)
                if self.device.type == "cuda"
                else nullcontext()
            )
            with ctx:
                if len(prev_obs) >= 4:
                    # Identical unified conditional operator on adjacent passive observations (fair passive counterfactual!)
                    ce_loss, h_end, _ = self.conditional_nll_loss(
                        prev_obs, obs.payload, port=obs.port, use_checkpoint=True
                    )
                else:
                    ce_loss, _, h_end = self.sequence_nll_loss(raw[:2], raw[2:], use_checkpoint=True)
                # Regularize encoder + receipt prototypes via SIGReg to prevent representation collapse
                z_cur = self.encoder(h_end.unsqueeze(0))
                z_protos = self.causal_head.receipt_prototypes
                sig_loss = live_sigreg(
                    torch.cat((z_cur, z_protos), dim=0),
                    self.encoder(self.archive.history),
                    self.archive.history_valid,
                    self.sigreg_directions,
                )
                total = ce_loss + 0.002 * sig_loss
                total.backward()
            read_credit_diag = self.archive.settle_read_credit()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.updates += 1
            nll_val = float(ce_loss.detach().item())
        else:
            with torch.no_grad():
                if len(raw) >= 4:
                    ce_loss, _, _ = self.sequence_nll_loss(raw[:2], raw[2:], use_checkpoint=False)
                    nll_val = float(ce_loss.item())

        with torch.no_grad():
            self._advance_bytes_no_grad(raw, assimilate_table=True)
            after_feat = self.last_boundary_feat.detach().clone()
            self.archive.commit_calm_episode(source_before, after_feat, after_feat, tick=self.tick)

        self.last_episode_obs_bytes = obs.payload.strip(b"\r\n")[: self.archive.max_context_bytes]
        self.bytes_digested += len(obs.payload)
        self.full_cost_spent += 0.01 * (len(obs.payload) / 128.0)
        return dict(
            tick=self.tick,
            kind="obs",
            port=obs.port,
            bytes=len(obs.payload),
            nll=nll_val,
            workset=mount_diag,
            read_credit=read_credit_diag,
        )

    def _single_vjp_byte_tilt(
        self,
        state_step: torch.Tensor,
        port: str,
        prior_probs: torch.Tensor,
        full_cost: float,
    ) -> torch.Tensor:
        """Eq. (4) & §1.2.2: Single-VJP first-order Doob h-transform pullback across all 256 bytes.

        Takes ONE backward VJP through the top decoder GDN + co-evolution step with respect
        to expected byte embedding `e_bar`, then multiplies `(E_vocab - e_bar) @ g_e / tau`.
        """
        vocab_emb = self.body.base.source.embedding.weight.detach()  # [256, d]
        e_bar = (prior_probs.detach().unsqueeze(0) @ vocab_emb).detach().requires_grad_(True)  # [1, d]

        with torch.enable_grad():
            top_layer = self.body.base.layers[-1]
            packed = state_step[-1].detach()
            phys = packed[:, : top_layer.state_size]
            work_prev = packed[:, top_layer.state_size :].reshape(
                1, self.body.coevolution.slots, self.body.coevolution.rank
            )
            # Differentiable local step through top co-evolution + GDN association update
            normed = top_layer.norm(e_bar.unsqueeze(1))  # [1, 1, d]
            q = top_layer.q_proj(normed).reshape(1, 1, top_layer.heads, top_layer.dk)
            k = F.normalize(top_layer.k_proj(normed).reshape(1, 1, top_layer.heads, top_layer.dk), dim=-1)
            v = top_layer.v_proj(normed).reshape(1, 1, top_layer.heads, top_layer.dv)
            alpha = top_layer.retention(normed).unsqueeze(-1)  # [1, 1, H, 1]
            beta = top_layer.beta_proj(normed).sigmoid().unsqueeze(-1)
            s_prev = phys[:, : top_layer.matrix_size].reshape(1, top_layer.heads, top_layer.dk, top_layer.dv)
            a_s = alpha[:, 0].unsqueeze(-1) * s_prev
            read_k = torch.einsum("bhkv,bhk->bhv", a_s, k[:, 0])
            s_next = a_s + beta[:, 0].unsqueeze(-1) * torch.einsum("bhk,bhv->bhkv", k[:, 0], v[:, 0] - read_k)
            out_h = torch.einsum("bhkv,bhk->bhv", s_next, q[:, 0]).reshape(1, self.body.base.d)
            h_next = self.body.base.final_norm(e_bar + top_layer.o_proj(out_h * F.silu(top_layer.g_proj(normed[:, 0]))))

            eval_out = self.causal_head.evaluate_modes_and_potential(
                h_next, s_next, work_prev, self.u_tension.detach(), port, full_cost
            )
            psi_val = eval_out["psi"].sum()
            g_e = torch.autograd.grad(psi_val, e_bar, retain_graph=False, create_graph=False)[0].detach()  # [1, d]

        delta_logits = ((vocab_emb - e_bar.detach()) @ g_e.T).squeeze(-1) / max(1e-3, self.boltzmann_tau)
        return delta_logits.clamp(-6.0, 6.0)

    @torch.no_grad()
    def decide_and_act(
        self,
        host: UmweltMembraneHost,
        *,
        allowed_ports: tuple[str, ...] | None = None,
        max_bytes: int = 64,
        fork_k: int = 4,
        fork_horizon: int = 6,
        expiry_horizon: int = 24,
        seed: int | None = None,
        force_cost_override: dict[str, float] | None = None,
    ) -> dict:
        """Eq. (3) & Eq. (4): Pre-locked port silence gate + Doob h-transform byte generation."""
        self.tick += 1
        self.archive.expire_overdue(self.tick)
        # V13 Hard Membrane Authorization: strictly filter by live OpenPortRegistry BEFORE utility ranking!
        requested_ports = tuple(allowed_ports or host.allowed_ports)
        ports = host.port_registry.active_ports(requested_ports)
        if not ports:
            return dict(
                tick=self.tick,
                spoke=False,
                act=None,
                selected_port=None,
                best_candidate_port=None,
                best_psi=-float("inf"),
                membrane_vetoed=True,
                port_potentials={},
                port_disagreements={},
            )
        costs = {
            p: (force_cost_override or self.port_costs).get(
                p, host.port_registry.ports[p].base_cost if p in host.port_registry.ports else 0.1
            )
            for p in ports
        }

        # Mount relevant memories into M_{l,t} before evaluating port potentials
        next_rec, _ = self.archive.mount_workset(
            self.body.coevolution,
            self.recurrent,
            self.physical_layer_state_size,
            self.encoder,
            self.last_boundary_feat,
            owner=self,
        )
        self.recurrent.copy_(next_rec)

        # Evaluate empty-prefix port partition potential Psi(S_t, r) = psi(S_{t,0}, r)
        s_mat0, m_work0 = self._top_state_views(self.recurrent)
        port_evals = {}
        for p in ports:
            spec = host.port_registry.ports.get(p)
            unexp = spec.unexplored_mass if spec is not None else 0.0
            ev = self.causal_head.evaluate_modes_and_potential(
                self.last_boundary_feat.unsqueeze(0),
                s_mat0,
                m_work0,
                self.u_tension,
                p,
                costs[p],
                unexplored_mass=unexp,
            )
            port_evals[p] = dict(
                psi=float(ev["psi"].item()),
                mi=float(ev["mi"].item()),
                m_perp=float(ev["m_perp"].item()),
                v_cal=float(ev["v_cal"].item()),
                p_mix=ev["p_mix"].squeeze(0).detach().clone(),
                z_causal=ev["z_causal"].squeeze(0).detach().clone(),
            )

        best_port = max(ports, key=lambda p: port_evals[p]["psi"])
        best_psi = port_evals[best_port]["psi"]

        # Silence Gate (Eq. 3): if max_r Psi(S_t, r) <= 0, remain in legal silence!
        if best_psi <= 0.0:
            return dict(
                tick=self.tick,
                spoke=False,
                act=None,
                selected_port=None,
                best_candidate_port=best_port,
                best_psi=best_psi,
                port_potentials={p: port_evals[p]["psi"] for p in ports},
                port_disagreements={p: port_evals[p]["mi"] for p in ports},
            )

        # Lock port r* FIRST on the immutable MembraneAct envelope; generate natural UTF-8 continuation
        locked_port = best_port
        action_id = f"act:{self.tick}:{uuid.uuid4().hex[:10]}"
        prompt_header = b"\n"

        rng = None if seed is None else torch.Generator(device=self.device).manual_seed(int(seed))
        gen_state = self.recurrent.clone()
        tbl_lp, sim_hist = self._query_fast_table_readonly(prompt_header)
        ids_hdr = torch.tensor(list(prompt_header), dtype=torch.long, device=self.device).unsqueeze(0)
        logits, gen_state, _ = self.body.predict(ids_hdr, gen_state, tbl_lp, decode=True)
        cur_logits = logits[0, -1].float()
        self._last_final_hidden = None

        prefix = b""
        byte_traces = []
        port_cost = costs[locked_port]

        with hnet_step_scope(self.body):
            for step_idx in range(max_bytes):
                legal = valid_utf8_continuations(prefix, max_bytes - len(prefix))
                masked_l0 = torch.full((256,), -float("inf"), device=self.device, dtype=torch.float32)
                masked_l0[legal] = cur_logits[legal]
                log_p0 = torch.log_softmax(masked_l0, dim=-1)
                p0 = log_p0.exp()

                # 1. Single-VJP first-order Doob h-transform adjoint pullback across all 256 bytes
                adj_tilt = self._single_vjp_byte_tilt(gen_state, locked_port, p0, port_cost)

                # 2. Constant-K_fork low-rank slice lookahead at high-entropy semantic forks
                prior_entropy = float(-(p0.clamp_min(1e-12) * log_p0.clamp_min(-30.0)).sum().item())
                if fork_k > 1 and prior_entropy > 1.25 and step_idx < 12 and len(legal) > 1:
                    k_cand = min(int(fork_k), len(legal))
                    top_bytes = torch.topk(log_p0 + 0.5 * adj_tilt, k_cand).indices.tolist()
                    fork_scores = []
                    for cand_b in top_bytes:
                        b_arr = bytes([cand_b])
                        if cand_b == END_BYTE:
                            s_m, m_w = self._top_state_views(gen_state)
                            ev_f = self.causal_head.evaluate_modes_and_potential(
                                self.last_boundary_feat.unsqueeze(0), s_m, m_w, self.u_tension, locked_port, port_cost
                            )
                            fork_scores.append(float(ev_f["psi"].item()))
                            continue
                        lp_c, h_c = self._query_fast_table_readonly(b_arr, history_override=sim_hist)
                        st_c = gen_state.clone()
                        lg_c, st_c, _ = self.body.predict(
                            torch.tensor([[cand_b]], dtype=torch.long, device=self.device), st_c, lp_c, decode=True
                        )
                        # Short greedy low-rank preview of fork_horizon bytes
                        sub_pref = prefix + b_arr
                        for _ in range(min(fork_horizon - 1, max_bytes - len(sub_pref))):
                            leg_s = valid_utf8_continuations(sub_pref, max_bytes - len(sub_pref))
                            ml = torch.full((256,), -float("inf"), device=self.device)
                            ml[leg_s] = lg_c[0, -1, leg_s].float()
                            nb = int(ml.argmax().item())
                            if nb == END_BYTE:
                                break
                            sub_pref += bytes([nb])
                            lp_c, h_c = self._query_fast_table_readonly(bytes([nb]), history_override=h_c)
                            lg_c, st_c, _ = self.body.predict(
                                torch.tensor([[nb]], dtype=torch.long, device=self.device), st_c, lp_c, decode=True
                            )
                        h_f = self._last_final_hidden[0, -1:] if self._last_final_hidden is not None else self.last_boundary_feat.unsqueeze(0)
                        s_m, m_w = self._top_state_views(st_c)
                        ev_f = self.causal_head.evaluate_modes_and_potential(
                            h_f, s_m, m_w, self.u_tension, locked_port, port_cost
                        )
                        fork_scores.append(float(ev_f["psi"].item()) / max(1e-3, self.boltzmann_tau))
                    mean_fs = sum(fork_scores) / len(fork_scores)
                    for cb, fs in zip(top_bytes, fork_scores):
                        adj_tilt[cb] = 0.5 * adj_tilt[cb] + 0.5 * max(-4.0, min(4.0, fs - mean_fs))

                tilted_logits = torch.full((256,), -float("inf"), device=self.device, dtype=torch.float32)
                tilted_logits[legal] = log_p0[legal] + adj_tilt[legal]
                log_p_star = torch.log_softmax(tilted_logits, dim=-1)
                p_star = log_p_star.exp()

                if rng is None:
                    chosen_byte = int(p_star.argmax().item())
                else:
                    # Mild top-p nucleus filter keeps generated English/Chinese crisp while respecting tilt
                    sorted_p, sorted_idx = torch.sort(p_star, descending=True)
                    cum = torch.cumsum(sorted_p, dim=-1)
                    keep = cum <= 0.90
                    keep[0] = True
                    filt = torch.zeros_like(p_star)
                    filt[sorted_idx[keep]] = p_star[sorted_idx[keep]]
                    filt = filt / filt.sum().clamp_min(1e-12)
                    chosen_byte = int(torch.multinomial(filt, 1, generator=rng).item())

                tv_shift = float(0.5 * (p_star - p0).abs().sum().item())
                byte_traces.append(dict(offset=step_idx, byte=chosen_byte, tv_shift=tv_shift))

                if chosen_byte == END_BYTE:
                    break
                prefix += bytes([chosen_byte])
                if len(prefix) < max_bytes:
                    lp_step, sim_hist = self._query_fast_table_readonly(
                        bytes([chosen_byte]), history_override=sim_hist
                    )
                    lg_next, gen_state, _ = self.body.predict(
                        torch.tensor([[chosen_byte]], dtype=torch.long, device=self.device),
                        gen_state,
                        lp_step,
                        decode=True,
                    )
                    cur_logits = lg_next[0, -1].float()

        if not prefix.strip():
            prefix = b"?"
        # Guarantee valid UTF-8 boundary
        utterance_str = prefix.decode("utf-8", errors="ignore").strip() or "?"
        utterance_bytes = utterance_str.encode("utf-8")

        act = MembraneAct(
            action_id=action_id,
            port=locked_port,
            utterance=utterance_bytes,
            context=self.last_episode_obs_bytes or self.recent_context_bytes,
            tick=self.tick,
            expiry_tick=self.tick + int(expiry_horizon),
        )
        host.register_dispatch(act)

        # Hear self-uttered ACT frame into live recurrent state WITHOUT teaching Byte Fast Table (zero self-echo!)
        source_feat = self.last_boundary_feat.detach().clone()
        wire_act = serialize_membrane_frame("ACT", locked_port, utterance_bytes)
        self._advance_bytes_no_grad(wire_act, assimilate_table=False, update_span_mean=False)
        action_feat = self.last_boundary_feat.detach().clone()

        # Seal "now's projected future" expectation into UnifiedExperienceArchive!
        s_m_act, m_w_act = self._top_state_views(self.recurrent)
        ev_post_act = self.causal_head.evaluate_modes_and_potential(
            action_feat.unsqueeze(0), s_m_act, m_w_act, self.u_tension, locked_port, port_cost
        )
        # Expected receipt prototype feature lifted back to body width as projected future anchor
        p_known_post = ev_post_act["p_mix"] / ev_post_act["p_mix"].sum(dim=-1, keepdim=True).clamp_min(1e-6)
        expected_lat = p_known_post @ self.causal_head.receipt_prototypes  # [1, 128]
        # Pseudo-inverse lift via encoder^T so encoder(projected_future_feat) aligns with expected_lat
        ew = self.encoder.weight.detach()
        gram = ew @ ew.T + 1e-4 * torch.eye(ew.shape[0], device=self.device, dtype=ew.dtype)
        projected_future_feat = (expected_lat @ torch.linalg.solve(gram, ew)).squeeze(0)

        archived_slot = self.archive.archive_commitment(
            act,
            source_feat=source_feat,
            action_feat=action_feat,
            projected_future_feat=projected_future_feat,
            modal_pred_probs=ev_post_act["p_mix"].squeeze(0),
        )
        self.full_cost_spent += port_cost

        return dict(
            tick=self.tick,
            spoke=True,
            act=act,
            selected_port=locked_port,
            archived_slot=archived_slot,
            best_psi=best_psi,
            disagreement_mi=float(ev_post_act["mi"].item()),
            port_potentials={p: port_evals[p]["psi"] for p in ports},
            port_disagreements={p: port_evals[p]["mi"] for p in ports},
            mean_byte_tv_tilt=sum(x["tv_shift"] for x in byte_traces) / max(1, len(byte_traces)),
            utterance=utterance_str,
        )

    @torch.no_grad()
    def _prepare_decoder_slice_cache(
        self,
        condition_bytes: bytes,
        target_bytes: bytes,
        *,
        port: str = "mother",
        exclude_slot: int | None = None,
        max_target_bytes: int = 160,
    ) -> dict:
        """Run frozen layers `0..split-1` ONCE so fast-state revision uses the EXACT REAL nonlinear TableGDN+R_CL forward.

        Guarantees zero hand-rolled approximation mismatch between fast revision, protection `Q_prot`,
        preview (`decide_and_act`), and conditional language prediction (`conditional_nll_loss`).
        """
        cond_clean = condition_bytes.strip(b"\r\n") or b"."
        tgt_clean = (target_bytes.strip(b"\r\n") or b".")[: max(2, int(max_target_bytes))]
        tgt_wire = tgt_clean + b"\n"
        state0 = self.clean_probe_carry.detach().clone()

        tlp_c, hist_after_cond = self._query_fast_table_readonly(cond_clean)
        ids_c = torch.tensor(list(cond_clean), dtype=torch.long, device=self.device).unsqueeze(0)
        st_c = state0
        h_sum = torch.zeros(self.body.base.d, device=self.device, dtype=state0.dtype)
        h_cnt = 0
        for start in range(0, ids_c.shape[1], self.chunk_bytes):
            end = min(ids_c.shape[1], start + self.chunk_bytes)
            _, st_c, _ = self.body.predict(ids_c[:, start:end], st_c, tlp_c[:, start:end], decode=True)
            if self._last_final_hidden is not None:
                h_blk = self._last_final_hidden[0].detach()
                h_sum.add_(h_blk.sum(dim=0))
                h_cnt += int(h_blk.shape[0])
                self._last_final_hidden = None
        h_cond = (
            self._center_span_feat(h_sum / float(h_cnt)).detach().clone()
            if h_cnt > 0
            else self.last_boundary_feat.detach().clone()
        )

        st_mounted, _ = self.archive.mount_workset(
            self.body.coevolution,
            st_c,
            self.physical_layer_state_size,
            self.encoder,
            h_cond,
            exclude_pending=True,
            exclude_slot=exclude_slot,
            owner=self,
        )
        recalled_feat = self._recalled_field_anchor().detach().clone()

        # Run layers `0 .. split_layer - 1` ONCE on `seq_in = b'\n' + tgt_wire[:-1]`
        seq_in = b"\n" + tgt_wire[:-1]
        tlp_t, _ = self._query_fast_table_readonly(seq_in, history_override=hist_after_cond)
        ids_t = torch.tensor(list(seq_in), dtype=torch.long, device=self.device).unsqueeze(0)
        lbls_t = torch.tensor(list(tgt_wire), dtype=torch.long, device=self.device).unsqueeze(0)

        base = self.body.base
        num_layers = base.num_layers
        split_layer = num_layers - self.protect_layers
        hnet = getattr(self.body, "hnet_chunker", None)
        hnet_active = hnet is not None and hnet.active_for(ids_t.shape[1])

        h, field, (incoming, field_keys, field_bias) = self.body._input_field(ids_t)
        diag: dict = {}
        if hnet_active and split_layer >= num_layers - hnet.dec_layers:
            core_start = hnet.enc_layers
            core_end = num_layers - hnet.dec_layers
            h_enc, _, inc_enc = self.body._run_layer_slice(
                0, core_start, h, st_mounted, tlp_t, field, incoming, field_keys, field_bias, diag, True
            )
            p_b, b_mask, _ = hnet.route(h_enc, stream=None)
            pack = hnet.chunk(h_enc, p_b, b_mask, incoming=(inc_enc if field is not None else None))
            h_core = pack["x_chunk"]
            inc_core = pack["incoming_chunk"] if field is not None else None
            if pack["M_max"]:
                h_core, _, inc_core = self.body._run_layer_slice(
                    core_start, core_end, h_core, st_mounted, None, field, inc_core, field_keys, field_bias, diag, True
                )
            h_up, inc_up = hnet.dechunk(
                h_core, pack, incoming_chunk=(inc_core if field is not None else None), stream=None
            )
            h_mid = h_up
            inc_mid = inc_up if field is not None else None
            if split_layer > core_end:
                h_mid, _, inc_mid = self.body._run_layer_slice(
                    core_end, split_layer, h_mid, st_mounted, tlp_t, field, inc_mid, field_keys, field_bias, diag, True
                )
        else:
            if split_layer > 0:
                h_mid, _, inc_mid = self.body._run_layer_slice(
                    0, split_layer, h, st_mounted, tlp_t, field, incoming, field_keys, field_bias, diag, True
                )
            else:
                h_mid, inc_mid = h, incoming

        # Snapshot field anchors/valid/preference used during this exact continuation
        f_snap = (
            field.slots_id.clone(),
            field.versions.clone(),
            field.valid.clone(),
            field.anchors.clone(),
            field.preference.clone(),
        )
        return dict(
            split_layer=split_layer,
            num_layers=num_layers,
            h_mid=h_mid.detach(),
            inc_mid=inc_mid.detach() if inc_mid is not None else None,
            field_keys=field_keys.detach() if field_keys is not None else None,
            field_bias=field_bias.detach() if field_bias is not None else None,
            tlp_t=tlp_t.detach(),
            lbls_t=lbls_t.detach(),
            full_state=st_mounted.detach(),
            h_cond=h_cond.detach(),
            recalled_feat=recalled_feat.detach(),
            port=port,
            field_snap=f_snap,
        )

    def _eval_decoder_slice_nll(self, cache: dict, cand_fast: torch.Tensor) -> torch.Tensor:
        """Exact real nonlinear `TableGDN + PastPresentField + R_CL` NLL as a function of `cand_fast`."""
        field = self.body.coevolution
        f_snap = cache["field_snap"]
        with torch.no_grad():
            field.slots_id.copy_(f_snap[0])
            field.versions.copy_(f_snap[1])
            field.valid.copy_(f_snap[2])
            field.anchors.copy_(f_snap[3])
            field.preference.copy_(f_snap[4])
            field._decode_projection_cache = None

        st_cand = self._inject_fast_slice(cache["full_state"], cand_fast)
        h_out, _, _ = self.body._run_layer_slice(
            cache["split_layer"],
            cache["num_layers"],
            cache["h_mid"],
            st_cand,
            cache["tlp_t"],
            field,
            cache["inc_mid"],
            cache["field_keys"],
            cache["field_bias"],
            {},
            skip_diagnostics=True,
        )
        h_norm = self.body.base.final_norm(h_out)
        self._last_final_hidden = None
        logits = self.body.base.decoder(h_norm)
        if self.body.use_table:
            weight = F.softplus(self.body.mix(h_norm))
            logits = logits + weight * cache["tlp_t"]

        s_m, m_w = self._top_state_views(st_cand)
        port_cost = self.port_costs.get(cache["port"], 0.1)
        ev_modes = self.causal_head.evaluate_modes_and_potential(
            cache["h_cond"].unsqueeze(0), s_m, m_w, self.u_tension.detach(), cache["port"], port_cost
        )
        p_known_sl = ev_modes["p_mix"] / ev_modes["p_mix"].sum(dim=-1, keepdim=True).clamp_min(1e-6)
        expected_lat = p_known_sl @ self.causal_head.receipt_prototypes
        delta_h = self.causal_head.project_causal_to_language(
            h_norm, ev_modes["z_causal"], expected_lat, cache["recalled_feat"]
        )
        logits = logits + F.linear(delta_h, self.body.base.decoder.weight)
        return F.cross_entropy(logits.flatten(0, 1), cache["lbls_t"].flatten())

    def _compute_protected_jacobian(
        self,
        fast_slice: torch.Tensor,
        prot_caches: list[dict],
    ) -> tuple[torch.Tensor, list[float]]:
        """Pull back exact real nonlinear continuation NLL gradients into orthonormal `Q_prot` + baseline scores."""
        if not prot_caches:
            return torch.zeros((0, fast_slice.numel()), device=self.device, dtype=fast_slice.dtype), []
        rows = []
        base_losses: list[float] = []
        for p_cache in prot_caches:
            fs_var = fast_slice.detach().requires_grad_(True)
            with torch.enable_grad():
                loss_p = self._eval_decoder_slice_nll(p_cache, fs_var)
                g_j = torch.autograd.grad(loss_p, fs_var, retain_graph=False, create_graph=False)[0].detach().reshape(-1)
            base_losses.append(float(loss_p.detach().item()))
            if float(g_j.norm().item()) > 1e-10:
                rows.append(g_j.double())
        if not rows:
            return torch.zeros((0, fast_slice.numel()), device=self.device, dtype=fast_slice.dtype), base_losses
        mat = torch.stack(rows, dim=0)  # [R, N]
        q_orth, r_mat = torch.linalg.qr(mat.T, mode="reduced")  # [N, R]
        diag_r = torch.diagonal(r_mat).abs()
        keep = diag_r > 1e-8
        q_valid = q_orth[:, keep].T.contiguous()  # [r_prot, N]
        return q_valid.to(fast_slice.dtype), base_losses

    def ingest_receipt_chunk(
        self,
        host: UmweltMembraneHost,
        action_id: str,
        chunk: bytes | str,
        *,
        tick: int,
        complete: bool = False,
        learn_chunk: bool = False,
    ) -> dict:
        """Consume a streamed receipt fragment independently from its completion marker.

        Interrupted or incomplete chunks enter the live body as real observations without
        granting action credit; once `complete=True` arrives, the verified `DO` settles at most once.
        """
        obs, receipt = host.stream_receipt_chunk(action_id, chunk, tick=tick, complete=complete)
        obs_res = None
        if obs is not None:
            obs_res = self.observe_passive(obs, learn=learn_chunk)
        settle_res = None
        if receipt is not None:
            settle_res = self.settle_receipt(host, receipt, advance_live_receipt=(obs is None))
        return dict(
            action_id=action_id,
            chunk_observed=(obs is not None),
            complete=bool(complete),
            obs=obs_res,
            settlement=settle_res,
        )

    def settle_receipt(
        self,
        host: UmweltMembraneHost,
        receipt: MembraneDo,
        *,
        advance_live_receipt: bool = True,
        nonlinear_drift_budget: float = 0.005,
    ) -> dict:
        """Eq. (5): Verify unforgeable `DO(re=id, r*)`, enforce once-only idempotency,
        reactivate commitment into `M_{l,t}`, execute preconditioned constrained revision on the
        EXACT shared nonlinear forward with nonlinear drift acceptance verification, and consolidate.
        """
        # 1. Hardware/host-level anti-forgery verification + SQLite once-only idempotency guard
        host.verify_receipt(receipt)
        self.tick = max(self.tick + 1, int(receipt.tick))
        if self.archive.is_action_settled(receipt.action_id):
            return dict(
                tick=self.tick,
                kind="do_already_settled",
                action_id=receipt.action_id,
                already_settled=True,
                spans_count=len(receipt.spans),
            )

        # 2. Recover archived commitment (even across arbitrary window / multi-span reply!)
        comm = self.archive.recover_commitment(receipt.action_id, tick=self.tick)
        forced_slot = comm["slot"]

        # Mount the reactivated commitment ("yesterday's projected future") into slot 0 of M_{l,t}!
        next_rec, mount_diag = self.archive.mount_workset(
            self.body.coevolution,
            self.recurrent,
            self.physical_layer_state_size,
            self.encoder,
            comm["source_feat"],
            forced_slot=forced_slot,
            owner=self,
        )
        self.recurrent.copy_(next_rec)

        # Multi-span receipt bytes joined cleanly without any `len(spans)==1` gate
        receipt_bytes = receipt.joined_bytes
        cond_bytes = comm["context_bytes"] or comm["utterance_bytes"] or b"."

        # Evaluate pre-update conditional receipt NLL via unified R_LL+R_LC+R_CC+R_CL operator
        with torch.no_grad():
            nll_before, h_receipt_pre, _ = self.conditional_nll_loss(
                cond_bytes,
                receipt_bytes,
                port=receipt.port,
                use_checkpoint=False,
                exclude_slot=forced_slot,
            )
            z_receipt = self.encoder(h_receipt_pre.unsqueeze(0)).detach()  # [1, 128]
            soft_code, hard_code, max_proto_cos = self.causal_head.quantize_receipt_target(z_receipt)
            sink_target_mass = 0.02 if max_proto_cos > 0.30 else 0.25
            full_target_code = torch.cat(
                (
                    soft_code * (1.0 - sink_target_mass),
                    soft_code.new_tensor([sink_target_mass]),
                ),
                dim=0,
            )

        # 3. Shared REAL nonlinear forward for fast-state revision + protected continuations (ZERO approximation!)
        ev_cache = self._prepare_decoder_slice_cache(
            cond_bytes, receipt_bytes, port=receipt.port, exclude_slot=forced_slot
        )
        fast_base = self._extract_fast_slice(ev_cache["full_state"]).detach()

        prot_pairs = self.archive.sample_protected_continuations(
            min(4, self.protect_max_rank), exclude_action_id=receipt.action_id
        )
        prot_caches = [
            self._prepare_decoder_slice_cache(p_ctx, p_rec, port=p_port, exclude_slot=forced_slot, max_target_bytes=96)
            for (p_ctx, p_rec, p_port) in prot_pairs
        ]
        q_prot, prot_base_losses = self._compute_protected_jacobian(fast_base, prot_caches)

        def fast_evidence_loss(cand_fast: torch.Tensor) -> torch.Tensor:
            return self._eval_decoder_slice_nll(ev_cache, cand_fast)

        rev_res = solve_preconditioned_constrained_revision(
            fast_evidence_loss,
            fast_base,
            q_prot,
            self.fast_precond,
            b_max=self.revision_b_max,
            rho_diag=2.5,
            k_rev=3,
            loss_floor=0.05,
            conflict_eps=5e-4,
        )

        # Nonlinear acceptance & protected-drift verification gate (guards against O(||Delta S||^2) curvature!)
        accepted_scale = 0.0
        nonlinear_prot_drift = 0.0
        ev_loss_after_nl = rev_res["loss_before"]
        with torch.no_grad():
            for scale in (1.0, 0.5, 0.25, 0.1):
                cand_f = fast_base + scale * rev_res["delta_star"]
                ev_try = float(self._eval_decoder_slice_nll(ev_cache, cand_f).item())
                if ev_try >= rev_res["loss_before"]:
                    continue
                max_d = 0.0
                for p_cache, p_base in zip(prot_caches, prot_base_losses):
                    p_try = float(self._eval_decoder_slice_nll(p_cache, cand_f).item())
                    max_d = max(max_d, abs(p_try - p_base))
                if max_d <= float(nonlinear_drift_budget):
                    accepted_scale = scale
                    nonlinear_prot_drift = max_d
                    ev_loss_after_nl = ev_try
                    break

            self.fast_precond.copy_(rev_res["next_precond"])
            if accepted_scale > 0.0:
                live_fast = self._extract_fast_slice(self.recurrent)
                updated_recurrent = self._inject_fast_slice(
                    self.recurrent, live_fast + accepted_scale * rev_res["delta_star"]
                )
                self.recurrent.copy_(updated_recurrent)

            # Update directional latent tension trace u_{t+1}^{open} ONLY on true protection conflict!
            conflict_inj = torch.zeros_like(self.u_tension)
            if rev_res["is_true_conflict"]:
                layer_top = self.body.base.layers[-1]
                m_sz = layer_top.matrix_size
                g_top = rev_res["grad_post"][-1, :, :m_sz].reshape(
                    1, layer_top.heads, layer_top.dk, layer_top.dv
                )
                g_dir = g_top.mean(dim=-2).reshape(1, self.body.base.d)
                conflict_inj = self.causal_head.w_conflict(F.normalize(g_dir, dim=-1)) * min(
                    2.0, rev_res["delta_conflict"] * 5.0
                )
            self.u_tension.copy_(0.75 * self.u_tension + conflict_inj)

        # 4. Bounded K_consolidate=3 consolidation: modal specialization + collective-surprisal escape + bilinear R_CL + anchor distillation
        prot_anchors = self.archive.sample_protected_anchors(
            8, exclude_slot=forced_slot, query_feat=comm["source_feat"], encoder=self.encoder
        )
        with torch.no_grad():
            prot_targets = (
                F.normalize(self.encoder(prot_anchors[:, 1]), dim=-1).detach()
                if prot_anchors.shape[0] > 0
                else None
            )

        ctx = (
            torch.autograd.graph.save_on_cpu(pin_memory=True)
            if self.device.type == "cuda"
            else nullcontext()
        )
        port_cost = self.port_costs.get(receipt.port, 0.1)
        read_credit_diag = dict(applied_slots=0, mean_read_credit_signal=0.0)
        for _step in range(3):
            self.optimizer.zero_grad(set_to_none=True)
            self.archive.begin_read_credit()
            with ctx:
                ce_loss, h_rec, cond_diag = self.conditional_nll_loss(
                    cond_bytes,
                    receipt_bytes,
                    port=receipt.port,
                    use_checkpoint=True,
                    exclude_slot=forced_slot,
                )
                z_rec_live = self.encoder(h_rec.unsqueeze(0))
                ev_modes = cond_diag["ev_modes"]
                pi = ev_modes["pi"].squeeze(0)  # [K_H]
                p_full_modes = ev_modes["p_full_modes"].squeeze(0)  # [K_H, V_E + 1]

                # Per-mode cross-entropy against V2/V8 full target distribution (known prototypes + sink mass)
                mode_nlls = -(full_target_code.detach().unsqueeze(0) * p_full_modes.clamp_min(1e-12).log()).sum(dim=-1)  # [K_H]
                min_mode_nll = float(mode_nlls.detach().min().item())
                blind_spot_escaped = False

                with torch.no_grad():
                    log_lik = -mode_nlls.detach() * 2.5
                    log_post = pi.detach().clamp_min(1e-8).log() + log_lik
                    responsibilities = torch.softmax(log_post, dim=-1)
                    if min_mode_nll > math.log(self.causal_head.v_total) * 0.85:
                        idle_k = int(torch.argmin(pi.detach()).item())
                        responsibilities = 0.5 * responsibilities
                        responsibilities[idle_k] += 0.5
                        blind_spot_escaped = True

                # Responsibility-weighted specialization + prior entropy floor (anti-collapse!)
                modal_loss = (responsibilities * mode_nlls).sum() + F.kl_div(
                    pi.clamp_min(1e-12).log(), responsibilities, reduction="sum"
                )
                prior_entropy = -(pi.clamp_min(1e-12) * pi.clamp_min(1e-12).log()).sum()
                entropy_floor_loss = F.relu(math.log(self.causal_head.k_modes) * 0.55 - prior_entropy)

                # Align prototype `hard_code` & modal expectation directly toward observed receipt latent
                exp_lat_norm = F.normalize(cond_diag["expected_lat"], dim=-1)
                z_rec_norm = F.normalize(z_rec_live, dim=-1)
                proto_align = (
                    1.0
                    - (
                        z_rec_norm
                        * F.normalize(self.causal_head.receipt_prototypes[hard_code : hard_code + 1], dim=-1)
                    ).sum()
                ) + 0.5 * (1.0 - (exp_lat_norm * z_rec_norm.detach()).sum())
                sig_loss = live_sigreg(
                    torch.cat((z_rec_live, self.causal_head.receipt_prototypes), dim=0),
                    self.encoder(self.archive.history),
                    self.archive.history_valid,
                    self.sigreg_directions,
                )

                # Soft-Bellman / TD calibration of psi(S_t, r*): realized predictive gain - cost
                proj_lat = F.normalize(self.encoder(comm["projected_future_feat"].unsqueeze(0)).detach(), dim=-1)
                realized_surprise_gain = float(
                    (1.0 - (proj_lat * z_rec_norm.detach()).sum()).clamp(0.0, 1.5).item()
                )
                realized_net_utility = realized_surprise_gain - port_cost
                psi_td_loss = F.smooth_l1_loss(
                    ev_modes["psi"].squeeze(0),
                    torch.tensor(realized_net_utility, device=self.device, dtype=ce_loss.dtype),
                )

                # Strong functional anchor distillation preserves encoder & historical coordinate frame
                distill_loss = ce_loss.new_zeros(())
                if prot_targets is not None:
                    pred_prot = F.normalize(self.encoder(prot_anchors[:, 1]), dim=-1)
                    distill_loss = (1.0 - (pred_prot * prot_targets).sum(dim=-1)).mean()

                total_loss = (
                    ce_loss
                    + 0.40 * modal_loss
                    + 0.25 * entropy_floor_loss
                    + 0.35 * proto_align
                    + 0.25 * psi_td_loss
                    + 1.50 * distill_loss
                    + 0.002 * sig_loss
                )
                total_loss.backward()

            read_credit_diag = self.archive.settle_read_credit()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.updates += 1

        # Advance live recurrent state across the arrived DO receipt frame (if not already streamed) and mark settled
        with torch.no_grad():
            if advance_live_receipt:
                wire_do = serialize_membrane_frame("DO", receipt.port, receipt_bytes)
                self._advance_bytes_no_grad(wire_do, assimilate_table=True)
                realized_feat = self.last_boundary_feat.detach().clone()
            else:
                realized_feat = h_receipt_pre.detach().clone()
            # V1C Level-3 exogenous residual anchor: eps_t = z_realized - z_expected
            z_real_u = F.normalize(self.encoder(realized_feat.unsqueeze(0)), dim=-1)
            z_exp_u = F.normalize(cond_diag["expected_lat"].detach(), dim=-1)
            exog_residual = (z_real_u - z_exp_u).squeeze(0)
            self.archive.complete_commitment_settlement(
                receipt.action_id,
                realized_feat=realized_feat,
                spans=receipt.spans,
                tick=self.tick,
                credit_bonus=realized_net_utility,
                exog_residual=exog_residual,
            )

        # Eq. (5) / Gap D pre-eviction slow-weight consolidation if cold archive approaches capacity
        self.consolidate_before_evict(max_items=1)

        self.bytes_digested += len(receipt_bytes) if advance_live_receipt else 0
        self.full_cost_spent += 0.015 * (len(receipt_bytes) / 128.0)

        return dict(
            tick=self.tick,
            kind="do_settled",
            already_settled=False,
            action_id=receipt.action_id,
            port=receipt.port,
            spans_count=len(receipt.spans),
            receipt_bytes=len(receipt_bytes),
            nll_before=float(nll_before.item()),
            loss_ce=float(ce_loss.detach().item()),
            realized_net_utility=realized_net_utility,
            modal_prior_entropy=float(prior_entropy.detach().item()),
            unresolved_sink_mass=float(ev_modes["m_perp"].detach().item()),
            exog_residual_norm=float(exog_residual.norm().item()),
            responsibilities=responsibilities.detach().cpu().tolist(),
            blind_spot_escaped=blind_spot_escaped,
            revision=dict(
                loss_before=rev_res["loss_before"],
                loss_feasible=rev_res["loss_feasible"],
                loss_after_nonlinear=ev_loss_after_nl,
                loss_naive_proj=rev_res["loss_naive_proj"],
                loss_rho_ker=rev_res["loss_rho_ker"],
                loss_rho_unc=rev_res["loss_rho_unc"],
                delta_conflict=rev_res["delta_conflict"],
                delta_step_clip=rev_res["delta_step_clip"],
                delta_cap_floor=rev_res["delta_cap_floor"],
                is_true_conflict=rev_res["is_true_conflict"],
                protected_rank=rev_res["protected_rank"],
                max_nullspace_violation=rev_res["max_nullspace_violation"],
                nonlinear_accepted=(accepted_scale > 0.0),
                nonlinear_accepted_scale=accepted_scale,
                nonlinear_protected_drift=nonlinear_prot_drift,
            ),
            tension_norm=float(self.u_tension.norm().item()),
            workset=mount_diag,
            read_credit=read_credit_diag,
        )

    def consolidate_before_evict(self, *, max_items: int = 2) -> int:
        """Eq. (5) / Gap D: Distill oldest high-value cold commitments into slow weights prior to eviction."""
        cands = self.archive.oldest_cold_consolidation_candidates(max_count=max_items)
        if not cands:
            return 0
        ctx = (
            torch.autograd.graph.save_on_cpu(pin_memory=True)
            if self.device.type == "cuda"
            else nullcontext()
        )
        done = 0
        for item in cands:
            self.optimizer.zero_grad(set_to_none=True)
            with ctx:
                loss, _, _ = self.conditional_nll_loss(
                    item["context_bytes"], item["receipt_bytes"], port=item["port"], use_checkpoint=True
                )
                (0.35 * loss).backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.updates += 1
            done += 1
        return done

    @torch.no_grad()
    def abductive_counterfactual_predict(self, action_id: str, alt_port: str) -> dict:
        """V1C Level-3 Abductive Counterfactual: hold that turn's exogenous residual `eps_t` fixed
        while intervening on an alternative port `alt_port` (`do(port = alt_port)`).
        """
        comm = self.archive.recover_commitment(action_id, tick=self.tick)
        eps_t = self.archive.load_exogenous_residual(action_id)
        if eps_t is None:
            raise ValueError(f"commitment {action_id!r} has no settled V1C exogenous residual")
        s_m, m_w = self._top_state_views(self.recurrent)
        orig_cost = self.port_costs.get(comm["port"], 0.08)
        alt_cost = self.port_costs.get(alt_port, 0.08)
        ev_orig = self.causal_head.evaluate_modes_and_potential(
            comm["source_feat"].unsqueeze(0), s_m, m_w, self.u_tension, comm["port"], orig_cost
        )
        ev_alt = self.causal_head.evaluate_modes_and_potential(
            comm["source_feat"].unsqueeze(0), s_m, m_w, self.u_tension, alt_port, alt_cost
        )
        p_o = ev_orig["p_mix"] / ev_orig["p_mix"].sum(dim=-1, keepdim=True).clamp_min(1e-6)
        p_a = ev_alt["p_mix"] / ev_alt["p_mix"].sum(dim=-1, keepdim=True).clamp_min(1e-6)
        z_o = F.normalize(p_o @ self.causal_head.receipt_prototypes, dim=-1).squeeze(0)
        z_a = F.normalize(p_a @ self.causal_head.receipt_prototypes, dim=-1).squeeze(0)
        z_factual_reconstructed = F.normalize(z_o + eps_t, dim=-1)
        z_cf_abduced = F.normalize(z_a + eps_t, dim=-1)
        return dict(
            action_id=action_id,
            original_port=comm["port"],
            alt_port=alt_port,
            exog_residual_norm=float(eps_t.norm().item()),
            factual_vs_counterfactual_cosine=float((z_factual_reconstructed * z_cf_abduced).sum().item()),
            z_cf_abduced=z_cf_abduced,
        )

    @torch.no_grad()
    def associative_spectral_modularity(self) -> float:
        """Measure spectral concentration / modular clustering of deep associative matrices `S_t` (§1.5)."""
        scores = []
        for lyr_idx in (-4, -3, -2, -1):
            lyr = self.body.base.layers[lyr_idx]
            s_m = self.recurrent[lyr_idx, 0, : lyr.matrix_size].reshape(lyr.heads, lyr.dk, lyr.dv).float()
            sv = torch.linalg.svdvals(s_m)  # [H, 32]
            energy = sv.square()
            total = energy.sum(dim=-1).clamp_min(1e-12)
            # Normalized participation modularity: 1 - (effective_rank / dk) in [0, 1]
            p = (energy / total.unsqueeze(-1)).clamp_min(1e-12)
            eff_rank = (-(p * p.log()).sum(dim=-1)).exp()
            scores.append(float((1.0 - eff_rank / lyr.dk).mean().item()))
        return sum(scores) / len(scores)

    def resident_gpu_state_bytes(self) -> int:
        """Verify strict O(1) resident GPU state byte footprint independent of lifetime T (§1.6)."""
        total = 0
        for name, buf in self.named_buffers():
            if buf.is_cuda:
                total += buf.numel() * buf.element_size()
        return total

    def save_snapshot(self, path: Path) -> str:
        """Atomically persist complete unified body state (weights, recurrent `(S_t, M_t)`, `u_tension`, table, metadata)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tbl_arrays = {
            name: np.asarray(getattr(self.fast_table, name)).copy()
            for name in ("rows", "count", "tag", "err", "epoch", "last_write")
        }
        payload = dict(
            schema="unified_causal_body_v1",
            tick=self.tick,
            updates=self.updates,
            bytes_digested=self.bytes_digested,
            full_cost_spent=self.full_cost_spent,
            table_pending_byte=self._table_pending_byte,
            recent_context_bytes=self.recent_context_bytes,
            last_boundary_feat=self.last_boundary_feat.detach().cpu(),
            state_dict=self.state_dict(),
            optimizer=self.optimizer.state_dict(),
            fast_table=dict(
                config=dict(
                    orders=self.fast_table.orders,
                    heads=self.fast_table.heads,
                    slots_log2=self.fast_table.slots_log2,
                    gain_floor=self.fast_table.gain_floor,
                    err_floor=self.fast_table.err_floor,
                    prior_weight=self.fast_table.prior_weight,
                ),
                history=int(self.fast_table.history),
                events=int(self.fast_table.events),
                arrays=tbl_arrays,
            ),
            source_meta=self.source_meta,
        )
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            try:
                torch.save(payload, tmp)
                tmp.flush()
                os.fsync(tmp.fileno())
            except BaseException:
                tmp.close()
                tmp_path.unlink(missing_ok=True)
                raise
        tmp_path.replace(path)
        return sha256_path(path)
