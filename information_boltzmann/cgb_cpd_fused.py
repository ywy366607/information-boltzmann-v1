"""One Triton program per real parameter tile for CGB-CPD v1; matches Torch reference."""
from __future__ import annotations

from torch.autograd.graph import increment_version
import triton
import triton.language as tl


@triton.jit
def _cpd_step(
    P, G, M, H_SHAPE, N_SELF, E_FAST, PHI, GATE, DENOM_RATIO,
    INV_BM_NEW, INV_BE_NEW, INV_BE_PREV, LR, WD, EPS,
    B1: tl.constexpr, MU0: tl.constexpr, TAU: tl.constexpr,
    R_BAND: tl.constexpr, A_MIN: tl.constexpr,
    ROWS: tl.constexpr, COLS: tl.constexpr, N_ELEM: tl.constexpr, TILE: tl.constexpr,
    MATRIX: tl.constexpr, ALLOCATE: tl.constexpr, COOL: tl.constexpr, BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    x = tl.arange(0, BLOCK)
    if MATRIX:
        cols = COLS // TILE
        rr = (tile // cols) * TILE + x // TILE
        cc = (tile % cols) * TILE + x % TILE
        index = rr * COLS + cc
        valid = x < TILE * TILE
        n = TILE * TILE
    else:
        index = x
        valid = x < N_ELEM
        n = N_ELEM

    tiny = 1.1754943508222875e-38
    g = tl.load(G + index, valid, 0.0)
    g2_mean = tl.sum(tl.where(valid, g * g, 0.0), 0) / n

    # 1. Common-weight directional coherence observer (m, N, E).
    m = B1 * tl.load(M + index, valid, 0.0) + (1.0 - B1) * g
    n_prev = tl.load(N_SELF + tile)
    n_new = (B1 * B1) * n_prev + ((1.0 - B1) * (1.0 - B1)) * g2_mean

    e_prev = tl.load(E_FAST + tile)
    e_new = B1 * e_prev + (1.0 - B1) * g2_mean
    e_prev_hat = e_prev * INV_BE_PREV

    s_coh = tl.sum(tl.where(valid, m * m, 0.0), 0) / n
    gate = 1.0
    if COOL:
        gate = tl.where(
            s_coh > 0.0,
            tl.minimum(1.0, tl.maximum(0.0, (s_coh - n_new) / tl.maximum(s_coh, tiny))),
            0.0,
        )

    # 2. Fast scale s = sqrt(max(E_hat, mean(m_hat^2))).
    m_hat = m * INV_BM_NEW
    m_hat_sq_mean = tl.sum(tl.where(valid, m_hat * m_hat, 0.0), 0) / n
    e_hat = e_new * INV_BE_NEW
    fast_f = tl.maximum(e_hat, m_hat_sq_mean)
    fast_s = tl.sqrt(tl.maximum(fast_f, 0.0))

    # 3. Scale-invariant relative shape h (explicit zero-energy branch leaves h unchanged).
    h = tl.load(H_SHAPE + index, valid, 1.0)
    if g2_mean > 0.0:
        inv_r = 1.0 / tl.sqrt(tl.maximum(g2_mean, tiny))
        g_norm = g * inv_r
        z = g_norm * g_norm
        c_shape = g2_mean / tl.maximum(g2_mean + TAU * e_prev_hat, tiny)
        alpha = tl.minimum(1.0, tl.maximum(0.0, MU0 * c_shape))
        h = (1.0 - alpha) * h + alpha * z
        h_mean = tl.sum(tl.where(valid, h, 0.0), 0) / n
        h = h / tl.maximum(h_mean, tiny)

    # 4. Bounded executed scale r_tilde in [s / R_band, R_band * s].
    r_lo = fast_s / R_BAND
    r_hi = fast_s * R_BAND
    r_tilde = tl.minimum(r_hi, tl.maximum(r_lo, fast_s * tl.sqrt(tl.maximum(h, 0.0))))
    r_tilde_mean = tl.sum(tl.where(valid, r_tilde, 0.0), 0) / n
    denom_ratio = tl.where(r_tilde_mean > 0.0, fast_s / tl.maximum(r_tilde_mean, tiny), 1.0)
    d = m_hat / (r_tilde + EPS)

    # 5. Positive-floor 2x2 balanced allocation phase.
    phi = tl.load(PHI + tile)
    factor = 1.0
    max_phi = 1.0 - A_MIN
    if MATRIX:
        diagonal = ((x // TILE) < (TILE // 2)) == ((x % TILE) < (TILE // 2))
        power = tl.where(valid, d * d, 0.0)
        contrast = tl.sum(tl.where(diagonal, power, -power), 0)
        cue = tl.minimum(1.0, tl.maximum(-1.0, contrast / tl.maximum(tl.sum(power, 0), tiny)))
        phi = tl.minimum(max_phi, tl.maximum(-max_phi, B1 * phi + (1.0 - B1) * cue))
        if ALLOCATE:
            factor = tl.where(diagonal, 1.0 + phi, 1.0 - phi)

    # 6. Execute gated + budgeted parameter write.
    p = tl.load(P + index, valid, 0.0)
    tl.store(P + index, p - LR * gate * (factor * d + WD * p), valid)
    tl.store(M + index, m, valid)
    if g2_mean > 0.0:
        tl.store(H_SHAPE + index, h, valid)
    tl.store(N_SELF + tile, n_new)
    tl.store(E_FAST + tile, e_new)
    tl.store(PHI + tile, phi)
    tl.store(GATE + tile, gate)
    tl.store(DENOM_RATIO + tile, denom_ratio)


def fused_step(
    p,
    g,
    state: dict,
    *,
    beta1: float,
    inv_bm_new: float,
    inv_be_new: float,
    inv_be_prev: float,
    lr: float,
    decay: float,
    eps: float,
    tile_size: int,
    matrix: bool,
    allocation: bool,
    cooling: bool,
    mu0: float,
    tau: float,
    r_band: float,
    a_min: float,
) -> None:
    n = p.numel()
    count_tiles = (p.shape[0] // tile_size * p.shape[1] // tile_size) if matrix else 1
    _cpd_step[(count_tiles,)](
        p,
        g,
        state['exp_avg'],
        state['exp_avg_sq'],
        state['cpd_self_energy'],
        state['cpd_fast_energy'],
        state['cpd_phase'],
        state['cpd_gate'],
        state['cpd_denom_ratio'],
        float(inv_bm_new),
        float(inv_be_new),
        float(inv_be_prev),
        float(lr),
        float(decay),
        float(eps),
        float(beta1),
        float(mu0),
        float(tau),
        float(r_band),
        float(a_min),
        p.shape[0] if matrix else 1,
        p.shape[1] if matrix else n,
        n,
        int(tile_size),
        bool(matrix),
        bool(allocation),
        bool(cooling),
        triton.next_power_of_2(tile_size * tile_size) if matrix else triton.next_power_of_2(n),
        num_warps=4,
        enable_fp_fusion=False,
    )
    increment_version((
        p,
        state['exp_avg'],
        state['exp_avg_sq'],
        state['cpd_self_energy'],
        state['cpd_fast_energy'],
        state['cpd_phase'],
        state['cpd_gate'],
        state['cpd_denom_ratio'],
    ))
