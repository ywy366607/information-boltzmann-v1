"""Deflated nonlinear and composable relation discovery over existing body coordinates.

Proposes candidate low-rank input/output directions from cross-covariance on
residuals left unexplained by the shared neural base AND already-admitted
discovered relations, tests each proposal prequentially on held-out distinct
contexts, splits locally via half-space cuts upon true consequence reversals,
and feeds admitted input/output directions back to unknown binding generation.

Zero neural parameters are added to the body.
"""
from __future__ import annotations

import json
import math
import time
import torch
from torch.nn import functional as F

from scripts.ib_local.causal_relation_program import Port, is_response_port, log_score, relation_features
from scripts.ib_local.revision_rules import Revision, inherited_model_revision, revision_of

MAX_DISCOVERED_RELATIONS = 32
MAX_PARENT_SLOTS = 8
COMP_RANK = 2
COMP_WIDTH = MAX_PARENT_SLOTS * COMP_RANK
_ROLE_NAMES = ('condition', 'action', 'even_tangent', 'composed_parents', 'composed_even', 'parent_modulation')


def enabled(body) -> bool:
    return not getattr(body, '_isolate_discovered_relations', False) and (
        revision_of(body) >= Revision.GENERATIVE_DISCOVERY or inherited_model_revision(body) >= Revision.GENERATIVE_DISCOVERY)


def ensure_tables(archive) -> None:
    if archive is None:
        return
    archive.db.executescript('''
        CREATE TABLE IF NOT EXISTS discovered_relations (
            id TEXT PRIMARY KEY,
            created_clock INTEGER NOT NULL,
            touched_clock INTEGER NOT NULL,
            status TEXT NOT NULL,
            payload TEXT NOT NULL
        );
    ''')


def _load_records(archive, *, active_only: bool = True) -> list[dict]:
    if archive is None:
        return []
    ensure_tables(archive)
    changes = int(archive.db.total_changes)
    cache = getattr(archive, '_discovered_relations_cache', None)
    if cache is not None and cache[0] == changes:
        all_rows = cache[1]
    else:
        rows = archive.db.execute(
            'SELECT id, created_clock, touched_clock, status, payload '
            'FROM discovered_relations ORDER BY created_clock ASC, id ASC'
        ).fetchall()
        all_rows = []
        for rid, created, touched, status, raw in rows:
            p = json.loads(raw)
            p.setdefault('id', rid)
            p.setdefault('created_clock', int(created))
            p.setdefault('touched_clock', int(touched))
            p['status'] = str(status)
            all_rows.append(p)
        archive._discovered_relations_cache = (changes, all_rows)
    if active_only:
        return [r for r in all_rows if r.get('status') == 'active']
    return list(all_rows)


def _save_record(archive, record: dict) -> None:
    ensure_tables(archive)
    rid = str(record['id'])
    created = int(record.get('created_clock', 0))
    touched = int(record.get('touched_clock', created))
    status = str(record.get('status', 'active'))
    blob = json.dumps(record, allow_nan=False)
    with archive.db:
        if archive.db.execute('SELECT 1 FROM discovered_relations WHERE id=?', (rid,)).fetchone() is None:
            cnt = int(archive.db.execute('SELECT COUNT(*) FROM discovered_relations').fetchone()[0])
            if cnt >= MAX_DISCOVERED_RELATIONS:
                victim = archive.db.execute(
                    'SELECT id FROM discovered_relations ORDER BY (status != "active") DESC, touched_clock ASC LIMIT 1'
                ).fetchone()
                if victim is not None:
                    archive.db.execute('DELETE FROM discovered_relations WHERE id=?', (victim[0],))
        archive.db.execute(
            'INSERT OR REPLACE INTO discovered_relations (id, created_clock, touched_clock, status, payload) '
            'VALUES (?, ?, ?, ?, ?)',
            (rid, created, touched, status, blob),
        )
    archive._discovered_relations_cache = None


def even_tangent_features(model, source_enc: torch.Tensor) -> torch.Tensor:
    """Zero-parameter even quadratic-leading feature from long_predictor's input chart."""
    d_lat = source_enc.shape[-1]
    lp = getattr(model, 'long_predictor', None)
    if lp is not None and len(lp) > 0 and hasattr(lp[0], 'weight') and lp[0].weight.shape[1] >= d_lat:
        first = lp[0]
        w_ctx = first.weight[:, :d_lat].to(source_enc)
        bias = None if first.bias is None else first.bias.to(source_enc)
        h = F.linear(source_enc, w_ctx, bias)
    else:
        h = source_enc
    zeta = h * (torch.sigmoid(h) - 0.5)
    return F.normalize(zeta, dim=-1, eps=1e-6)


def _role_slices(d_lat: int, mod_w: int, even_w: int) -> dict[str, slice]:
    c_start = mod_w + even_w
    ce_start = c_start + COMP_WIDTH
    pm_start = ce_start + COMP_WIDTH
    return {
        'condition': slice(0, d_lat),
        'action': slice(d_lat, mod_w),
        'even_tangent': slice(mod_w, c_start),
        'composed_parents': slice(c_start, ce_start),
        'composed_even': slice(ce_start, pm_start),
        'parent_modulation': slice(pm_start, pm_start + 4 * d_lat),
    }


def _compose_features(
    base_feat: torch.Tensor,
    comp_buf: torch.Tensor,
    delta_total: torch.Tensor,
    source_enc: torch.Tensor,
    action_enc: torch.Tensor,
) -> torch.Tensor:
    """Append nonlinear parent coordinates plus aligned & cross-subspace parent modulations."""
    comp_even = comp_buf * (torch.sigmoid(comp_buf) - 0.5)
    g_vec = torch.tanh(delta_total)
    g_scalar = torch.tanh(comp_buf.sum(dim=-1, keepdim=True))
    act_delta = action_enc - source_enc
    p_cond_vec = F.normalize(g_vec * source_enc, dim=-1, eps=1e-6)
    p_act_vec = F.normalize(g_vec * act_delta, dim=-1, eps=1e-6)
    p_cond_cross = F.normalize(g_scalar * source_enc, dim=-1, eps=1e-6)
    p_act_cross = F.normalize(g_scalar * act_delta, dim=-1, eps=1e-6)
    return torch.cat(
        (base_feat, comp_buf, comp_even, p_cond_vec, p_act_vec, p_cond_cross, p_act_cross),
        dim=-1,
    )


def _scope_mask(psi: torch.Tensor, rec: dict) -> torch.Tensor:
    mu_in = psi.new_tensor(rec['mu_in']).reshape(1, -1)
    dim = mu_in.shape[-1]
    psi_sub = psi[:, :dim]
    diff = psi_sub - mu_in
    max_r2 = float(rec.get('max_radius_sq', 4.0))
    # Allow novel paraphrases/contexts near the active role cone while blocking distant regimes.
    in_scope = diff.square().sum(-1) <= max(1.0, max_r2 * 4.0)
    cos_min = float(rec.get('min_cos', -1.0))
    if cos_min > -0.99 and float(mu_in.norm()) > 1e-6:
        cos_sim = F.cosine_similarity(psi_sub, mu_in.expand_as(psi_sub), dim=-1)
        in_scope = in_scope & (cos_sim >= cos_min)
    for cut in rec.get('scope_cuts', ()):
        c = psi.new_tensor(cut['center']).reshape(1, -1)
        n = psi.new_tensor(cut['normal']).reshape(-1)
        signed = ((psi_sub[:, :len(n)] - c[:, :len(n)]) * n).sum(-1)
        in_scope = in_scope & (signed > 0.0)
    return in_scope


def evaluate_relations(
    model,
    records: list[dict],
    source_enc: torch.Tensor,
    action_enc: torch.Tensor,
    *,
    exclude_id: str | None = None,
    return_all: bool = False,
):
    """Sequentially execute active discovered relations with residual deflation and composition."""
    f_mod = relation_features(model, source_enc, action_enc)
    f_even = even_tangent_features(model, source_enc)
    base_feat = torch.cat((f_mod, f_even), dim=-1)
    n, d_lat = source_enc.shape
    comp_buf = source_enc.new_zeros((n, COMP_WIDTH))
    delta_total = torch.zeros_like(source_enc)
    traces = []
    active_ids = {r['id'] for r in records if exclude_id is None or r['id'] != exclude_id}

    for rec in records:
        if exclude_id is not None and rec['id'] == exclude_id:
            continue
        psi = _compose_features(base_feat, comp_buf, delta_total, source_enc, action_enc)
        req_parents = rec.get('parent_ids') or ()
        if req_parents and any(pid not in active_ids for pid in req_parents):
            in_scope = torch.zeros(n, device=psi.device, dtype=torch.bool)
        else:
            in_scope = _scope_mask(psi, rec)
        mu_in = psi.new_tensor(rec['mu_in']).reshape(1, -1)
        u_in = psi.new_tensor(rec['u_in'])  # [D_in, r]
        theta = psi.new_tensor(rec['theta'])  # [r, r]
        b_out = psi.new_tensor(rec['b_out']).reshape(1, -1)  # [1, r]
        v_out = psi.new_tensor(rec['v_out'])  # [d_lat, r]
        z = (psi[:, :mu_in.shape[-1]] - mu_in) @ u_in
        coords = z @ theta + b_out
        shift = (coords @ v_out.T) * in_scope[:, None].to(source_enc.dtype)
        coords_masked = coords * in_scope[:, None].to(source_enc.dtype)
        if return_all:
            traces.append(dict(
                record=rec, psi=psi, in_scope=in_scope,
                shift=shift, prior_delta=delta_total.clone(),
            ))
        delta_total = delta_total + shift
        comp_slot = int(rec.get('comp_slot', -1))
        r_dim = min(COMP_RANK, coords_masked.shape[-1])
        if 0 <= comp_slot < COMP_WIDTH and comp_slot + r_dim <= COMP_WIDTH:
            comp_buf[:, comp_slot:comp_slot + r_dim] = coords_masked[:, :r_dim]

    if return_all:
        psi_next = _compose_features(base_feat, comp_buf, delta_total, source_enc, action_enc)
        return delta_total, psi_next, f_mod.shape[-1], f_even.shape[-1], traces
    return delta_total


@torch.no_grad()
def predict_discovered(model, archive, source_enc: torch.Tensor, action_enc: torch.Tensor, *,
                       exclude_id: str | None = None) -> torch.Tensor:
    if getattr(model, '_isolate_discovered_relations', False) or archive is None or source_enc.numel() == 0:
        return torch.zeros_like(source_enc)
    records = _load_records(archive, active_only=True)
    if not records:
        return torch.zeros_like(source_enc)
    return evaluate_relations(model, records, source_enc, action_enc, exclude_id=exclude_id)


def _body_mother_prior(model, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    prior = model.long_predictor(torch.cat((s, a), -1))
    return prior + model.mother_from_boundary(prior)


def _recent_valid_episodes(archive, limit: int = 24) -> list[dict]:
    """Read recent valid unmerged (s, a, mother) episodes from SQLite without scanning full table."""
    rows = archive.db.execute(
        'SELECT id, payload FROM episodes ORDER BY id DESC LIMIT ?',
        (int(limit * 3),),
    ).fetchall()
    valid = []
    for eid, blob in rows:
        data = archive._unpack(blob)
        if int(data['count']) == 1 and bool(data['mother_valid']) and int(data['mother_stamp']) == int(data['last_write']):
            valid.append(dict(
                episode_id=int(eid),
                source=data['source'],
                action=data['action'],
                mother_next=data['mother_next'],
            ))
            if len(valid) >= limit:
                break
    valid.reverse()
    return valid


def _fit_candidate_svd(
    psi_tr: torch.Tensor,
    r_tr: torch.Tensor,
    psi_val: torch.Tensor,
    r_val: torch.Tensor,
    role_slices: dict[str, slice],
    active_parent_ids: list[str],
    *,
    ridge: float = 0.25,
    noise_prior: torch.Tensor | None = None,
) -> dict | None:
    """Fit block-structured shrinkage cross-covariance SVD and compete hypotheses prequentially."""
    n_tr, d_lat = r_tr.shape
    n_val = len(r_val)
    if n_tr < 4 or n_val < 2:
        return None
    psi_tr64 = psi_tr.double()
    r_tr64 = r_tr.double()
    psi_val64 = psi_val.double()
    r_val64 = r_val.double()
    prior64 = (torch.ones(d_lat, device=r_tr.device, dtype=torch.float64)
               if noise_prior is None else noise_prior.detach().double().reshape(d_lat))

    mu_in = psi_tr64.mean(dim=0)
    x_full_tr = psi_tr64 - mu_in
    x_full_va = psi_val64 - mu_in
    r_bar = r_tr64.mean(dim=0)
    y_tr = r_tr64 - r_bar
    d_in = x_full_tr.shape[1]

    sigma2_without = (prior64 + 0.5 * r_tr64.square().sum(0)) / (1.0 + n_tr / 2.0)
    df_tr = 2.0 * (1.0 + n_tr / 2.0)
    base_dist = dict(
        mean=torch.zeros_like(r_val64),
        scale2=((1.0 + 1.0 / n_tr) * sigma2_without)[None, :].expand_as(r_val64),
        df=df_tr,
    )
    ll_without = log_score(base_dist, r_val64)
    mse_without = float(r_val64.square().mean().item())

    hypotheses: list[tuple[str, ...]] = [
        ('condition', 'action', 'even_tangent'),
        ('condition', 'action'),
        ('action',),
        ('even_tangent',),
    ]
    if active_parent_ids:
        hypotheses.extend([
            ('composed_parents', 'composed_even'),
            ('composed_parents', 'composed_even', 'parent_modulation'),
            ('condition', 'action', 'composed_parents', 'composed_even', 'parent_modulation'),
        ])
    hyp_penalty = math.log(max(1, len(hypotheses)))

    best = None
    for h_roles in hypotheses:
        col_indices = []
        for rn in h_roles:
            sl = role_slices[rn]
            col_indices.extend(range(sl.start, sl.stop))
        if not col_indices:
            continue
        idx_t = torch.tensor(col_indices, device=psi_tr64.device, dtype=torch.long)
        x_tr = x_full_tr[:, idx_t]
        if float(x_tr.abs().max().item()) < 1e-8:
            continue
        x_val = x_full_va[:, idx_t]
        tr_var = float(x_tr.square().sum().item()) / max(1, n_tr)
        ux, sx, vhx = torch.linalg.svd(x_tr, full_matrices=False)
        for mult in (0.05, 0.25, 1.0, 4.0, 16.0):
            lam = max(ridge, mult * tr_var)
            inv_std = (sx.square() + lam).sqrt()
            filt = sx / inv_std
            proj_y = (ux.T @ y_tr) * filt[:, None]
            u_c, _, vh_c = torch.linalg.svd(proj_y, full_matrices=False)
            for rank in (1, 2):
                if rank > min(u_c.shape[1], vh_c.shape[0]):
                    continue
                u_sub = vhx.T @ ((filt[:, None] / inv_std[:, None]) * u_c[:, :rank])
                if float(u_sub.norm().item()) < 1e-10:
                    continue
                u_orth_sub, _ = torch.linalg.qr(u_sub, mode='reduced')
                v_orth = vh_c[:rank].T  # [d_lat, rank]

                z_tr = x_tr @ u_orth_sub  # [n_tr, rank]
                y_proj = r_tr64 @ v_orth  # [n_tr, rank]
                b_out = r_bar @ v_orth  # [rank]
                y_centered = y_proj - b_out[None, :]
                z_lam = (max(ridge, float(z_tr.square().sum().item()) / max(1, n_tr * rank))
                         if n_tr >= 16 else ridge)
                z_gram = z_tr.T @ z_tr + z_lam * torch.eye(rank, device=z_tr.device, dtype=torch.float64)
                theta = torch.linalg.solve(z_gram, z_tr.T @ y_centered)

                pred_tr = (z_tr @ theta + b_out[None, :]) @ v_orth.T
                res_tr = r_tr64 - pred_tr
                sigma2_with = (prior64 + 0.5 * res_tr.square().sum(0)) / (1.0 + n_tr / 2.0)

                z_val = x_val @ u_orth_sub
                pred_val = (z_val @ theta + b_out[None, :]) @ v_orth.T
                z_inv = torch.linalg.inv(z_gram)
                lev_val = ((z_val @ z_inv) * z_val).sum(-1).clamp_min(0.0)
                dist_with = dict(
                    mean=pred_val,
                    scale2=(1.0 + lev_val[:, None]) * sigma2_with[None, :],
                    df=df_tr,
                )
                ll_with = log_score(dist_with, r_val64)
                mse_with = float((r_val64 - pred_val).square().mean().item())
                gain = float((ll_with - ll_without).mean().item())
                mdl_threshold = (rank * math.log(1.0 + n_tr)) / max(1.0, float(d_lat * n_val))
                improved_count = int(torch.count_nonzero(ll_with > ll_without).item())
                if gain <= mdl_threshold or improved_count < min(2, n_val) or mse_with >= mse_without:
                    continue
                score = gain - mdl_threshold
                if best is None or score > best['selection_score']:
                    u_orth = psi_tr64.new_zeros((d_in, rank))
                    u_orth[idx_t, :] = u_orth_sub
                    dist_sq = x_full_tr.square().sum(-1)
                    cos_vals = F.cosine_similarity(psi_tr64, mu_in[None, :].expand_as(psi_tr64), dim=-1)
                    supported_roles = list(h_roles)
                    uses_parent = any(
                        r in supported_roles for r in ('composed_parents', 'composed_even', 'parent_modulation')
                    )
                    if uses_parent and 'composed_parents' not in supported_roles:
                        supported_roles.append('composed_parents')
                    best = dict(
                        selection_score=score,
                        rank=rank,
                        supported_roles=supported_roles,
                        parent_ids=(list(active_parent_ids) if uses_parent else []),
                        mu_in=mu_in.float().cpu().tolist(),
                        u_in=u_orth.float().cpu().tolist(),
                        theta=theta.float().cpu().tolist(),
                        b_out=b_out.float().cpu().tolist(),
                        v_out=v_orth.float().cpu().tolist(),
                        max_radius_sq=float(dist_sq.max().item()),
                        min_cos=float(min(0.05, float(cos_vals.min().item()) - 0.15)),
                        val_log_score_gain=gain,
                        mdl_threshold=mdl_threshold,
                        val_mse_before=mse_without,
                        val_mse_after=mse_with,
                        improved_val_count=improved_count,
                        val_count=n_val,
                        train_count=n_tr,
                        action_center=None,
                        action_probe_delta=None,
                    )
    return best


def _next_comp_slot(records: list[dict]) -> int:
    used = {int(r.get('comp_slot', -1)) for r in records if int(r.get('comp_slot', -1)) >= 0}
    for slot in range(0, COMP_WIDTH, COMP_RANK):
        if slot not in used:
            return slot
    if not records:
        return 0
    return int(records[0].get('comp_slot', 0))


@torch.no_grad()
def propose_and_validate(
    engine,
    episodes: list[dict] | None = None,
    *,
    participant_id: str = 'mother',
    ridge: float = 0.25,
) -> dict | None:
    """Propose and prequentially validate a new relation on deflated cross-context residuals."""
    t0 = time.perf_counter()
    model = engine.model
    archive = getattr(model, '_causal_archive', None)
    if archive is None:
        return None
    ensure_tables(archive)
    if episodes is None:
        episodes = _recent_valid_episodes(archive, limit=64)
    if len(episodes) < 6:
        return None

    dev = model.encoder.weight.device
    dt = model.encoder.weight.dtype
    s_raw = torch.stack([torch.as_tensor(e['source'], device=dev, dtype=dt).reshape(-1) for e in episodes])
    a_raw = torch.stack([torch.as_tensor(e['action'], device=dev, dtype=dt).reshape(-1) for e in episodes])
    y_raw = torch.stack([torch.as_tensor(e['mother_next'], device=dev, dtype=dt).reshape(-1) for e in episodes])

    s = model.encoder(s_raw)
    a = model.encoder(a_raw)
    y = model.encoder(y_raw)
    prior_body = _body_mother_prior(model, s, a)

    records = _load_records(archive, active_only=True)
    delta_prev, psi_all, mod_w, even_w, traces = evaluate_relations(model, records, s, a, return_all=True)
    r_net = y - prior_body - delta_prev

    # Split oldest ~2/3 vs newest ~1/3, ensuring validation has >= 2 distinct contexts if available.
    split = max(4, (len(episodes) * 2) // 3)
    if split > len(episodes) - 2:
        split = len(episodes) - 2
    s_tr_n = F.normalize(s[:split], dim=-1, eps=1e-6)
    val_indices = []
    for j in range(split, len(episodes)):
        max_cos = float((s_tr_n @ F.normalize(s[j:j + 1], dim=-1, eps=1e-6).T).max().item())
        if max_cos < 0.995:
            val_indices.append(j)
    if len(val_indices) < 2:
        val_indices = list(range(split, len(episodes)))
    train_indices = [i for i in range(len(episodes)) if i not in set(val_indices)]
    if len(train_indices) < 4 or len(val_indices) < 2:
        return None

    tr_idx = torch.tensor(train_indices, device=dev, dtype=torch.long)
    va_idx = torch.tensor(val_indices, device=dev, dtype=torch.long)
    d_lat = s.shape[-1]
    role_slices = _role_slices(d_lat, mod_w, even_w)
    parent_ids = [
        tr['record']['id'] for tr in traces
        if int(tr['record'].get('comp_slot', -1)) >= 0 and bool(tr['in_scope'][tr_idx].any())
    ]
    noise_prior = (model.relation_basis.noise(mother=True)
                   if hasattr(model, 'relation_basis') else None)

    cand = _fit_candidate_svd(
        psi_all[tr_idx], r_net[tr_idx],
        psi_all[va_idx], r_net[va_idx],
        role_slices, parent_ids, ridge=ridge, noise_prior=noise_prior,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if cand is None:
        return None

    counter = int(archive._meta('next_discovered_relation_id', 1))
    rid = f'disc_rel:{counter}'
    clock = int(model.memory.clock)
    comp_slot = _next_comp_slot(records)
    # Construct a canonical action perturbation aligned with the discovered input subspace.
    deltas = (a_raw[tr_idx] - s_raw[tr_idx]).detach()
    best_delta = deltas[int(deltas.norm(dim=-1).argmax())] if len(deltas) else torch.zeros_like(s_raw[0])
    record = dict(
        id=rid,
        created_clock=clock,
        touched_clock=clock,
        status='active',
        participant_id=str(participant_id),
        comp_slot=comp_slot,
        scope_cuts=[],
        reversal_count=0,
        cumulative_post_gain=0.0,
        discovery_ms=float(elapsed_ms),
        anchor_episode=episodes[-1]['episode_id'],
        action_probe_delta=best_delta.float().cpu().tolist(),
        **{k: v for k, v in cand.items() if k not in ('action_center', 'action_probe_delta', 'selection_score')},
    )
    archive._set_meta('next_discovered_relation_id', counter + 1)
    _save_record(archive, record)
    return record


@torch.no_grad()
def observe_consequence(engine, source_raw: torch.Tensor, action_raw: torch.Tensor,
                      outcome_raw: torch.Tensor) -> list[dict]:
    """Verify active discovered relations against an actual observation; cut counterexamples locally."""
    model = engine.model
    archive = getattr(model, '_causal_archive', None)
    if archive is None:
        return []
    records = _load_records(archive, active_only=True)
    if not records:
        return []
    s = model.encoder(source_raw.reshape(1, -1))
    a = model.encoder(action_raw.reshape(1, -1))
    y = model.encoder(outcome_raw.reshape(1, -1))
    prior_body = _body_mother_prior(model, s, a)
    _, _, _, _, traces = evaluate_relations(model, records, s, a, return_all=True)

    events = []
    clock = int(model.memory.clock)
    for item in traces:
        if not bool(item['in_scope'][0].item()):
            continue
        rec = item['record']
        shift = item['shift'][0]
        shift_norm2 = float(shift.square().sum().item())
        if shift_norm2 <= 1e-6:
            continue
        r0 = (y - prior_body - item['prior_delta'])[0]
        proj = float((r0 * shift).sum().item())
        err_before = float(r0.square().mean().item())
        err_after = float((r0 - shift).square().mean().item())
        gain = err_before - err_after
        rec['post_uses'] = int(rec.get('post_uses', 0)) + 1
        rec['cumulative_post_gain'] = float(rec.get('cumulative_post_gain', 0.0)) + gain
        rec['touched_clock'] = clock
        # Real consequence reversed against the relation's prediction: add half-space cut.
        if proj < -0.25 * shift_norm2:
            psi_star = item['psi'][0].detach().cpu()
            dim = len(rec['mu_in'])
            psi_sub = psi_star[:dim]
            mu_sup = torch.tensor(rec['mu_in'], dtype=psi_sub.dtype)
            diff = mu_sup - psi_sub
            norm_d = float(diff.norm().item())
            if norm_d > 1e-6:
                center = (0.5 * (psi_sub + mu_sup)).tolist()
                normal = (diff / norm_d).tolist()
                rec.setdefault('scope_cuts', []).append(dict(center=center, normal=normal, clock=clock))
                rec['reversal_count'] = int(rec.get('reversal_count', 0)) + 1
                if rec['reversal_count'] >= 3 and rec['cumulative_post_gain'] < 0.0:
                    rec['status'] = 'revoked'
                events.append(dict(
                    id=rec['id'], event='counterexample_split',
                    reversal_count=rec['reversal_count'], status=rec['status'],
                ))
        else:
            mse_gain_val = max(1e-4, float(rec.get('val_mse_before', 0.0)) - float(rec.get('val_mse_after', 0.0)))
            if rec.get('status') == 'active' and (
                (rec['post_uses'] >= 4 and rec['cumulative_post_gain'] < 0.0)
                or rec['cumulative_post_gain'] < -mse_gain_val
            ):
                rec['status'] = 'revoked'
                events.append(dict(
                    id=rec['id'],
                    event='revoked_negative_post_gain',
                    post_uses=rec['post_uses'],
                    cumulative_post_gain=rec['cumulative_post_gain'],
                    status='revoked',
                ))
        _save_record(archive, rec)
    return events


@torch.no_grad()
def propose_unknown_binding(engine, source_raw: torch.Tensor, anchor: str, *,
                            participant_id: str = 'mother') -> dict | None:
    """Turn highest-leverage active discovered relation at current `source` into an unknown binding."""
    model = engine.model
    archive = getattr(model, '_causal_archive', None)
    if archive is None:
        return None
    records = _load_records(archive, active_only=True)
    if not records:
        return None
    s_raw = source_raw.reshape(1, -1)
    s_enc = model.encoder(s_raw)
    f_mod = relation_features(model, s_enc, s_enc)
    f_even = even_tangent_features(model, s_enc)
    base_feat = torch.cat((f_mod, f_even), dim=-1)
    comp_buf = s_enc.new_zeros((1, COMP_WIDTH))
    delta_total = torch.zeros_like(s_enc)
    active_ids = {r['id'] for r in records}

    best_rec = None
    best_score = 0.0
    for rec in records:
        psi = _compose_features(base_feat, comp_buf, delta_total, s_enc, s_enc)
        req_parents = rec.get('parent_ids') or ()
        parents_ok = not (req_parents and any(pid not in active_ids for pid in req_parents))
        if parents_ok and bool(_scope_mask(psi, rec)[0].item()):
            mu_in = psi.new_tensor(rec['mu_in']).reshape(1, -1)
            u_in = psi.new_tensor(rec['u_in'])
            theta = psi.new_tensor(rec['theta'])
            b_out = psi.new_tensor(rec['b_out']).reshape(1, -1)
            v_out = psi.new_tensor(rec['v_out'])
            z = (psi[:, :mu_in.shape[-1]] - mu_in) @ u_in
            coords = z @ theta + b_out
            shift = coords @ v_out.T
            delta_total = delta_total + shift
            mag = float(shift.norm().item())
            if mag > best_score:
                best_score = mag
                best_rec = rec
            comp_slot = int(rec.get('comp_slot', -1))
            r_dim = min(COMP_RANK, coords.shape[-1])
            if 0 <= comp_slot < COMP_WIDTH and comp_slot + r_dim <= COMP_WIDTH:
                comp_buf[:, comp_slot:comp_slot + r_dim] = coords[:, :r_dim]

    if best_rec is None:
        return None
    if 'action' in best_rec.get('supported_roles', ()) and best_rec.get('action_probe_delta') is not None:
        delta_a = s_raw.new_tensor(best_rec['action_probe_delta']).reshape_as(s_raw)
        action_probe = s_raw + delta_a
    else:
        action_probe = s_raw
    return dict(
        role=Port.MOTHER,
        source=s_raw,
        action=action_probe,
        target=None,
        anchor=str(anchor),
        participant_id=str(best_rec.get('participant_id', participant_id) or participant_id),
        discovered_relation_id=best_rec['id'],
        parent_discovered_ids=list(best_rec.get('parent_ids', ())),
    )
