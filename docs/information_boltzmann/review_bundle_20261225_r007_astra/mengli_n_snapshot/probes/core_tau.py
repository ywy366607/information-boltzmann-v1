"""Core group 12-25: state persistence on the MengLi-N small body (measurement only, CPU).

How long does information written into the recurrent state actually stay there?  Parameters are
frozen; only the state is forked.  From one starting point (newborn seed 7, or the r004 base_s7
parent checkpoint at tick 150) the state is copied K+1 times; fork i hears probe i ("name=value;"
pairs, random words), fork K hears a control string drawn from the same generator (same length,
same byte distribution).  All forks then hear the same continuation.  Recorded at lag points
(bytes after the probe ended):

* state residue per layer and head: ||S_probe - S_ctrl|| / ||S_probe - S_ctrl at lag 0|| and
  / ||S_ctrl||, for the delta-rule matrix, the convolution history, the field workspace, and
  the H-Net stream (prev_z_bar, prev_inc);
* functional residue: per-byte KL(p_probe || p_ctrl) on the continuation; recall
  log p(value | "name=") in the probe fork minus the same in the control fork;
* the gate envelope: prod alpha_t from the hooks on every layer's alpha_proj on the control fork
  (alpha = exp(-exp(A_log) softplus(a(x) + dt_bias))), and the static tau at a(x) = 0;
* H-Net boundaries of every fork on the continuation (first byte where chunking differs from the
  control), so lags can be read in bytes and in core events.

Nothing in the body is edited: the body source is the snapshot that produced r004/base_* runs
(runs/r004/base_src); hooks are instance-level and live only in this process.

    CUDA_VISIBLE_DEVICES=-1 D:/conda_envs/vox/python.exe probes/core_tau.py --body t150 \
        --sources world --K 8 --cont 3200 --out E:/mengli-runs/mengli_n/runs/core_tau/pilot
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
SRC = Path('E:/mengli-runs/mengli_n/runs/r004/base_src')  # the source that produced r004/base_*
RUN = Path('E:/mengli-runs/mengli_n/runs/r004/base_s7')
CKPT = RUN / 'parent/checkpoints/t150/body.pt.gz'
STRAIGHT = RUN / 'straight/ledger'
BOOK = Path('E:/mengli-runs/mengli_n/book/a2_book_v1.txt')
sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

BODY_KW = dict(small=True, device='cpu', ways=True, credit=True, k=1, max_output=48, notes=True)
LAGS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1600, 2400, 3200, 4800, 8000, 12000, 16000,
        24000, 32000, 48000, 64000, 96000, 130000]
RECALL_LAGS = [0, 16, 64, 256, 1600, 3200, 16000, 130000]
CONS, VOWS = 'bdfgklmnprstvz', 'aeiou'


# -- material ---------------------------------------------------------------------------
def word(rng, syll):
    return ''.join(rng.choice(CONS) + rng.choice(VOWS) for _ in range(syll))


def probe_text(rng, length):
    """'name=value; ' pairs of random CV words, cut to exactly ``length`` bytes. Returns the text
    and the pairs that lie wholly inside it (for recall)."""
    out, pairs = '', []
    while len(out) < length:
        n, v = word(rng, 2), word(rng, 3)
        piece = f'{n}={v}; '
        if len(out) + len(piece) <= length:
            pairs.append((n, v))
        out += piece
    return out[:length].encode(), pairs


def blob(h):
    return (STRAIGHT / 'blobs' / h[:2] / h[2:]).read_bytes()


def ledger_rows():
    return [json.loads(line) for line in (STRAIGHT / 'ledger.jsonl').open(encoding='utf-8')]


def continuation(source, n):
    rows = ledger_rows()
    if source == 'world':  # recorded A2 world bytes the straight life heard from tick 150 on
        data = b''.join(blob(r['det']['blob']) for r in rows if r['kind'] == 'obs' and r['tick'] >= 150)
    elif source == 'own':  # her own recorded output bytes (whole straight life, 5296 bytes), cycled
        data = b''.join(blob(r['det']['blob']) for r in rows if r['kind'] == 'action' and r['det']['length'])
    elif source == 'book':  # the A2 book from a fixed offset far past what tick 150 has read
        raw = BOOK.read_bytes()
        start = raw.index(b'\n', 900_000) + 1
        data = raw[start:]
    else:
        raise ValueError(source)
    while len(data) < n:
        data = data + data
    return data[:n]


def warmup_bytes():
    rows = ledger_rows()
    return blob([r for r in rows if r['kind'] == 'obs' and r['tick'] == 149][0]['det']['blob'])


# -- body ---------------------------------------------------------------------------------
def make_body(which, mask_notes):
    from mengli_n.body import MengLiN
    assert Path(sys.modules['mengli_n.body'].__file__).resolve().is_relative_to(SRC.resolve())
    b = MengLiN(seed=7, **BODY_KW)
    if which == 't150':
        b.restore(str(CKPT))  # gzip read only; nothing written back
    f = b.body.coevolution
    info = {'valid_notes': int(f.valid.sum())}
    if mask_notes:
        f.valid.zero_()
        f._decode_projection_cache = None
    b.body.eval()
    for p in b.body.parameters():
        p.requires_grad_(False)
    return b, info


class Rec:
    def __init__(self, body):
        self.on_alpha = False
        self.on_bound = False
        self.alpha = {i: [] for i in range(len(body.body.base.layers))}
        self.bound = []
        for i, layer in enumerate(body.body.base.layers):
            layer.alpha_proj.register_forward_hook(self._alpha_hook(i, layer))
        hnet = body.body.hnet_chunker
        orig = hnet.route

        def route(x, *, stream=None):
            p, b, r = orig(x, stream=stream)
            if self.on_bound:
                self.bound.append(b[0].detach().cpu().numpy().astype(bool))
            return p, b, r
        hnet.route = route  # instance attribute, this process only

    def _alpha_hook(self, i, layer):
        def hook(mod, args, out):
            if self.on_alpha:
                rate = layer.A_log.exp() * F.softplus(out + layer.dt_bias)
                self.alpha[i].append((-rate)[0].detach().double().cpu().numpy())  # log alpha [T, H]
        return hook


def feed(body, data):
    """Hear ``data`` without gradient (the body's own _run/_append convention)."""
    if not data:
        return None
    logits, body.state = body._run(data)
    body._append(data)
    return logits


def snapshot(body):
    layer0 = body.body.base.layers[0]
    ms, phys = layer0.matrix_size, layer0.state_size
    st = body.state[:, 0].clone()  # [L, N]
    s = body.stream
    return {'S': st[:, :ms].view(st.shape[0], layer0.heads, layer0.dk, layer0.dv).clone(),
            'hist': st[:, ms:phys].clone(), 'work': st[:, phys:].clone(),
            'zbar': s.prev_z_bar.clone().reshape(-1) if torch.is_tensor(s.prev_z_bar) else None,
            'inc': s.prev_inc.clone().reshape(-1) if torch.is_tensor(s.prev_inc) else None,
            'boundaries': int(s.boundaries)}


def recall(body, pairs):
    """Sum log p(value bytes | '\\nname=') over the pairs, each from a copy of the current state."""
    out = []
    for n, v in pairs:
        saved = body._branch()
        try:
            feed(body, ('\n' + n + '=').encode())
            logits, _ = body._run(v.encode())
            lp = torch.log_softmax(logits.float(), -1)
            tgt = torch.tensor(list(v.encode()))
            out.append(float(lp[torch.arange(len(tgt)), tgt].sum()))
        finally:
            body._return(saved)
    return out


def run_fork(body, base, rec, prefix, cont, lags, *, ctrl_logp=None, pairs=(), is_ctrl=False):
    body._return(body._copy(base))
    feed(body, prefix)
    snaps = {0: snapshot(body)}
    rcl = {}
    if 0 in RECALL_LAGS and pairs:
        rcl[0] = recall(body, pairs)
    kl = np.zeros(len(cont), dtype=np.float32)
    logp_all = np.zeros((len(cont), 256), dtype=np.float32) if is_ctrl else None
    rec.bound, rec.on_bound = [], True
    rec.on_alpha = is_ctrl
    if is_ctrl:
        for k in rec.alpha:
            rec.alpha[k] = []
    pos = 0
    for L in lags:
        logits = feed(body, cont[pos:L])
        if logits is not None:
            lp = torch.log_softmax(logits.float(), -1)
            if is_ctrl:
                logp_all[pos:L] = lp.numpy()
            if ctrl_logp is not None:
                c = torch.from_numpy(ctrl_logp[pos:L])
                kl[pos:L] = (lp.exp() * (lp - c)).sum(-1).numpy()
        pos = L
        snaps[L] = snapshot(body)
        if L in RECALL_LAGS and pairs:
            rec.on_alpha, rec.on_bound = False, False
            rcl[L] = recall(body, pairs)
            rec.on_alpha, rec.on_bound = is_ctrl, True
    rec.on_alpha = rec.on_bound = False
    bound = np.concatenate(rec.bound) if rec.bound else np.zeros(0, bool)
    return snaps, kl, logp_all, rcl, bound


# -- analysis -----------------------------------------------------------------------------
def half_life(lags, r, level=0.5):
    """First crossing of r(lag) <= level, log-linear interpolation between recorded lags (bytes).
    None if never crossed within the recorded lags."""
    prev_l, prev_r = 0, 1.0
    for L, v in zip(lags, r):
        if v <= level:
            if prev_r <= 0 or v <= 0:
                return float(L)
            a, b = math.log(prev_r), math.log(max(v, 1e-300))
            return float(prev_l + (L - prev_l) * (a - math.log(level)) / (a - b)) if a != b else float(L)
        prev_l, prev_r = L, v
    return None


def ridge_loo(X, Y, lam=1.0):
    """Leave-one-out ridge (kernel form), returns mean R^2 over target columns with variance."""
    n = X.shape[0]
    X = X - X.mean(0, keepdims=True)
    K = X @ X.T
    K = K / (np.trace(K) / n + 1e-30)
    pred = np.zeros_like(Y)
    for i in range(n):
        m = np.arange(n) != i
        Ym = Y[m] - Y[m].mean(0)
        a = np.linalg.solve(K[np.ix_(m, m)] + lam * np.eye(n - 1), Ym)
        pred[i] = K[i, m] @ a + Y[m].mean(0)
    var = Y.var(0)
    cols = var > 1e-12
    r2 = 1 - ((pred - Y) ** 2).mean(0)[cols] / var[cols]
    return float(r2.mean())


def letters(text):
    v = np.zeros(26)
    for ch in text.decode():
        if 'a' <= ch <= 'z':
            v[ord(ch) - 97] += 1
    return v


def analyse(body, lags, forks, ctrl, ctrl_bound, kls, rec):
    L0 = [0] + lags
    layers = body.body.base.layers
    nL, H = len(layers), layers[0].heads
    enc, dec = body.body.hnet_chunker.enc_layers, body.body.hnet_chunker.dec_layers
    core = list(range(enc, nL - dec))
    res = {'lags': lags, 'core_layers': core}
    # state residue
    K = len(forks)
    for comp in ('S', 'hist', 'work', 'zbar', 'inc'):
        rel0, relc = [], []  # [K, lag, layer(, head)]
        for snaps, _ in forks:
            a, b = [], []
            for L in L0:
                x, c = snaps[L][comp], ctrl[L][comp]
                if x is None or c is None:
                    a.append(np.nan); b.append(np.nan); continue
                if comp == 'S':
                    d = (x - c).flatten(2).norm(dim=-1).numpy()          # [layer, head]
                    n = c.flatten(2).norm(dim=-1).numpy()
                elif comp in ('hist', 'work'):
                    d = (x - c).norm(dim=-1).numpy()                      # [layer]
                    n = c.norm(dim=-1).numpy()
                else:
                    d = np.array(float((x - c).norm())); n = np.array(float(c.norm()))
                a.append(d); b.append(d / np.maximum(n, 1e-30))
            a = np.array(a, dtype=np.float64)
            rel0.append(a / np.maximum(a[0:1], 1e-30))
            relc.append(np.array(b, dtype=np.float64))
        rel0, relc = np.array(rel0), np.array(relc)  # [K, lag, ...]
        res[f'{comp}_rel_lag0_median'] = np.nanmedian(rel0, 0).tolist()
        res[f'{comp}_rel_ctrl_median'] = np.nanmedian(relc, 0).tolist()
        res[f'{comp}_rel_ctrl_max'] = np.nanmax(relc, 0).tolist()
        if comp == 'S':
            med = np.nanmedian(rel0, 0)  # [lag, layer, head]
            hl = [[half_life(lags, med[1:, l, h]) for h in range(H)] for l in range(nL)]
            hle = [[half_life(lags, med[1:, l, h], math.exp(-1)) for h in range(H)] for l in range(nL)]
            res['S_half_life_bytes'] = hl
            res['S_efold_bytes'] = hle
            # whole-trunk matrix residue (sum over layers and heads)
            tot = []
            for snaps, _ in forks:
                t = [float((snaps[L]['S'] - ctrl[L]['S']).norm()) for L in L0]
                tot.append(np.array(t) / max(t[0], 1e-30))
            res['S_total_rel_lag0_median'] = np.median(np.array(tot), 0).tolist()
            res['S_total_rel_lag0_max'] = np.max(np.array(tot), 0).tolist()
    # functional residue: KL per lag window (mean nats per byte), median and max over probes
    edges = [0] + lags
    klw = np.array([[float(k[edges[j]:edges[j + 1]].mean()) for j in range(len(lags))] for k in kls])
    res['kl_window_median'] = np.median(klw, 0).tolist()
    res['kl_window_max'] = klw.max(0).tolist()
    kl_hl = []
    for k in kls:  # bytes until the per-byte KL first stays below 1% of its first-16-byte mean
        ref = float(k[:16].mean())
        above = np.nonzero(k > max(0.01 * ref, 1e-6))[0]
        kl_hl.append(int(above[-1]) + 1 if len(above) else 0)
    res['kl_last_byte_above_1pct'] = kl_hl  # threshold max(1% of first-16-byte mean, 1e-6 nats)
    # gate envelope from the control fork
    cb = ctrl_bound
    core_pos = np.nonzero(cb)[0]  # byte index of every core event on the continuation
    res['ctrl_boundary_rate'] = float(cb.mean()) if len(cb) else None
    env_hl, env_ef, static_tau, env_at = [], [], [], []
    for i, layer in enumerate(layers):
        la = np.concatenate(rec.alpha[i], 0) if rec.alpha[i] else np.zeros((0, H))  # [events, H]
        cum = np.cumsum(la, 0)
        to_bytes = (lambda e: int(core_pos[e]) + 1) if i in core else (lambda e: e + 1)
        hl_l, ef_l, at_l = [], [], []
        for h in range(H):
            j = np.nonzero(cum[:, h] <= math.log(0.5))[0]
            hl_l.append(to_bytes(j[0]) if len(j) and (i not in core or j[0] < len(core_pos)) else None)
            j = np.nonzero(cum[:, h] <= -1.0)[0]
            ef_l.append(to_bytes(j[0]) if len(j) and (i not in core or j[0] < len(core_pos)) else None)
            # envelope value at every lag (log10 of prod alpha up to that byte)
            vals = []
            for L in lags:
                n_ev = int(np.searchsorted(core_pos, L)) if i in core else L
                n_ev = min(n_ev, cum.shape[0])
                vals.append(float(cum[n_ev - 1, h] / math.log(10)) if n_ev > 0 else 0.0)
            at_l.append(vals)
        env_hl.append(hl_l); env_ef.append(ef_l); env_at.append(at_l)
        rate = (layer.A_log.exp() * F.softplus(layer.dt_bias)).detach().double().numpy()
        static_tau.append((1.0 / rate).tolist())
        res.setdefault('mean_log_alpha_per_event', []).append(la.mean(0).tolist() if len(la) else None)
    res['gate_half_life_bytes'] = env_hl
    res['gate_efold_bytes'] = env_ef
    res['gate_log10_envelope'] = env_at
    res['static_tau_events'] = static_tau
    return res


def linear_probe(lags, forks, ctrl, texts, sel_lags):
    """LOO ridge from each layer's matrix state (minus control) to the probe's letter histogram;
    R^2 against a 20-permutation null.  Low power with K probes; reported as such."""
    Y = np.array([letters(t) for t in texts])
    rng = np.random.default_rng(0)
    out = {}
    for L in sel_lags:
        row = []
        for l in range(ctrl[0]['S'].shape[0]):
            X = np.array([(s[L]['S'][l] - ctrl[L]['S'][l]).flatten().numpy() for s, _ in forks], dtype=np.float64)
            if not np.isfinite(X).all() or np.abs(X).max() == 0:
                row.append([None, None]); continue
            X = X / (np.abs(X).max() + 1e-300)
            r2 = ridge_loo(X, Y)
            null = [ridge_loo(X, Y[rng.permutation(len(Y))]) for _ in range(20)]
            row.append([r2, float(np.quantile(null, 0.95))])
        out[L] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--body', choices=['born', 't150'], required=True)
    ap.add_argument('--sources', default='world')
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--probe-len', type=int, default=64)
    ap.add_argument('--cont', type=int, default=3200)
    ap.add_argument('--mask-notes', action='store_true')
    ap.add_argument('--threads', type=int, default=1)  # 1 is fastest here (overhead-bound)
    ap.add_argument('--linear', action='store_true')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    assert str(out.resolve()).replace('\\', '/').startswith('E:/mengli-runs/mengli_n/runs/core_tau')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    t0 = time.time()
    body, info = make_body(a.body, a.mask_notes)
    rec = Rec(body)
    with torch.no_grad():
        if a.body == 'born':
            feed(body, warmup_bytes())  # one tick of A2 world (tick 149) so the state is not zero
        base = body._branch()
        rng = random.Random(20261225 + a.probe_len)
        probes = [probe_text(rng, a.probe_len) for _ in range(a.K)]
        ctrl_text, ctrl_pairs = probe_text(rng, a.probe_len)
        lags = [L for L in LAGS if L <= a.cont]
        if lags[-1] != a.cont:
            lags.append(a.cont)
        summary = {'args': vars(a), 'info': info, 'src': str(SRC), 'ckpt': str(CKPT) if a.body == 't150' else None,
                   'probe_texts': [p[0].decode() for p in probes], 'ctrl_text': ctrl_text.decode(),
                   'tick': int(body.tick), 'load_s': time.time() - t0, 'sources': {}}
        for source in a.sources.split(','):
            cont = continuation(source, a.cont)
            t1 = time.time()
            # control first: it gives the reference distribution, the gate envelope and the boundaries
            all_pairs = [p for _, ps in probes for p in ps[:1]]  # first pair of every probe
            c_snaps, _, c_logp, c_rcl, c_bound = run_fork(body, base, rec, ctrl_text, cont, lags,
                                                          pairs=all_pairs, is_ctrl=True)
            t_ctrl = time.time() - t1
            forks, kls, bfd = [], [], []
            for text, ps in probes:
                snaps, kl, _, rcl, bound = run_fork(body, base, rec, text, cont, lags, ctrl_logp=c_logp,
                                                    pairs=ps[:1])
                forks.append((snaps, rcl)); kls.append(kl)
                n = min(len(bound), len(c_bound))
                diff = np.nonzero(bound[:n] != c_bound[:n])[0]
                bfd.append(int(diff[0]) if len(diff) else None)
            # recall: probe fork's own pair vs the control fork scoring the same pair
            ctrl_by = {}
            rcl_res = {}
            for L in c_rcl:
                d = []
                for j, ((snaps, r), (text, ps)) in enumerate(zip(forks, probes)):
                    if L in r:
                        d.append(r[L][0] - c_rcl[L][j])
                rcl_res[L] = {'mean_dlogp_nats': float(np.mean(d)), 'median': float(np.median(d)),
                              'min': float(np.min(d)), 'max': float(np.max(d)), 'n': len(d),
                              'ctrl_mean_logp': float(np.mean(c_rcl[L]))}
            res = analyse(body, lags, forks, c_snaps, c_bound, kls, rec)
            res['recall'] = rcl_res
            res['bound_first_diff'] = bfd
            res['ctrl_events_at_lag'] = [c_snaps[L]['boundaries'] - c_snaps[0]['boundaries'] for L in lags]
            if a.linear:
                res['linear_probe_r2_vs_null95'] = linear_probe(lags, forks, c_snaps, [p[0] for p in probes],
                                                                [L for L in [0, 16, 64, 256, 1600] if L in c_snaps])
            np.savez_compressed(out / f'kl_{source}.npz', kl=np.array(kls), lags=np.array(lags))
            res['wall_s'] = time.time() - t1
            res['wall_ctrl_fork_s'] = t_ctrl
            summary['sources'][source] = res
            print(f'{source}: {res["wall_s"]:.0f}s (control fork {t_ctrl:.0f}s)', flush=True)
            (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=float), encoding='utf-8')
    summary['total_s'] = time.time() - t0
    try:
        import psutil
        mi = psutil.Process().memory_info()
        summary['peak_rss_mb'] = getattr(mi, 'peak_wset', mi.rss) / 2**20
    except Exception:  # noqa: BLE001
        summary['peak_rss_mb'] = None
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=float), encoding='utf-8')
    print('done', f'{summary["total_s"]:.0f}s', out)


if __name__ == '__main__':
    main()
