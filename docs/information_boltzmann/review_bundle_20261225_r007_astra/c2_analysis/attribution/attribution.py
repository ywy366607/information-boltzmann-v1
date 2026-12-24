"""C2 attribution check (exploratory, CPU only, same recordings, same main column as C2).

Hypothesis under test (coordinator, 12-24): every recorded key is causal (read at the word's last
byte, left context only), so no key can carry "who holds what"; the surface control may win only
because its hash sees both sides. Key variants, applied to BOTH sides (candidate entries, slot
keys, situation, prefix):
  K0 word key; K1 key of the last segment of the same tagged line (has read the whole line);
  K2 rms(word) + rms(line-end); K3 concat(rms(word), rms(line-end)).
Main column only: no book, teacher-forced prefix, per-cell reciprocal rank. Ranks are tie-aware
(expected value under random tie-breaking): K1 gives every segment of a line the same key, and the
surface control gives identical contexts identical keys, so the C2 rule "1 + #(score > best
correct)" would be optimistic under ties. C2's K0 and surface numbers are recomputed this way and
the difference is reported.

Also: a public-text world-law reference arm for the no-marker owner slots, and a breakdown of the
unreachable owner cells. Attribution only; nothing here is a verdict.

    D:/conda_envs/docling/python.exe E:/mengli-runs/addressing/c2_analysis/attribution/attribution.py
"""
from __future__ import annotations

import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OMP_NUM_THREADS'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, 'E:/mengli-runs/addressing/c2_analysis')

import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from math import exp, lgamma  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import c2_analyze as C  # noqa: E402

torch.set_num_threads(1)
OUT = Path('E:/mengli-runs/addressing/c2_analysis/attribution')
SEEDS = (7, 11, 1, 2, 3)
LAYERS = C.LAYERS
VARIANTS = ('K0', 'K1', 'K2', 'K3')
SETS = ('interf', 'aligned_marked', 'nomark_reachable', 'task_id')
TIE = 1e-6


def rms(x):
    return x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()


def lcomb(a, b):
    return lgamma(a + 1) - lgamma(b + 1) - lgamma(a - b + 1) if 0 <= b <= a else float('-inf')


def tie_aware(g, tc, ti, K=64):
    """Expected RR, hit@1, hit@K when g candidates score strictly above the best correct score and
    tc correct / ti incorrect candidates tie at it (random tie-breaking)."""
    n = tc + ti
    surv = lambda m: exp(lcomb(n - m + 1, tc) - lcomb(n, tc)) if n - m + 1 >= tc else 0.0
    rr = hit1 = hitk = 0.0
    for m in range(1, ti + 2):
        p = surv(m) - surv(m + 1)
        rr += p / (g + m)
        hit1 += p if g + m == 1 else 0.0
        hitk += p if g + m <= K else 0.0
    return rr, hit1, hitk


def subset(S, rows):
    """Keep only non-book entries (the main column); remap rows into the compact index."""
    nb = np.nonzero(~S['book'])[0]
    new = {int(o): i for i, o in enumerate(nb)}
    sub = {'nb': nb, 'tick': S['tick'][nb], 'text': [S['text'][o] for o in nb]}
    line_end = np.empty(len(nb), dtype=np.int64)
    for k, idxs in S['by_line'].items():
        last = new[idxs[-1]]
        for o in idxs:
            line_end[new[o]] = last
    sub['line_end'] = line_end
    tidx = defaultdict(list)
    for i, t in enumerate(sub['text']):
        tidx[t].append(i)
    sub['text_idx'] = {k: np.array(v) for k, v in tidx.items()}
    rr = []
    for r in rows:
        r2 = dict(r)
        r2['slot_entry'] = new[r['slot_entry']]
        r2['prefix'] = [new[p] for p in r['prefix']]
        rr.append(r2)
    return sub, rr


def variant(w, sub, v):
    e = w[torch.from_numpy(sub['line_end'])]
    if v == 'K0':
        return w
    if v == 'K1':
        return e
    if v == 'K2':
        return rms(w) + rms(e)
    return torch.cat([rms(w), rms(e)], dim=-1)


def evaluate(rows, keys, sub):
    kn = keys / (keys.norm(dim=-1, keepdim=True) + 1e-12)
    out = []
    sit = {}
    for r in rows:
        t = r['t_T']
        if t not in sit:
            sit[t] = keys[torch.from_numpy(np.nonzero(sub['tick'] == t)[0])].mean(0)
        q = keys[r['slot_entry']] + sit[t]
        if r['prefix']:
            q = q + keys[torch.tensor(r['prefix'])].sum(0)
        qn = q / (q.norm() + 1e-12)
        cand = np.nonzero(sub['tick'] <= t)[0]
        s = (kn[torch.from_numpy(cand)] @ qn).numpy()
        corr = np.isin(cand, sub['text_idx'].get(r['truth'], np.empty(0, np.int64)))
        if not corr.any():
            out.append({'rr': 0.0, 'hit1': 0.0, 'hit64': 0.0, 'strict_rr': 0.0})
            continue
        b = s[corr].max()
        g = int((s > b + TIE).sum())
        tie = np.abs(s - b) <= TIE
        tc, ti = int((tie & corr).sum()), int((tie & ~corr).sum())
        rr, h1, h64 = tie_aware(g, tc, ti)
        out.append({'rr': rr, 'hit1': h1, 'hit64': h64, 'strict_rr': 1.0 / (1 + int((s > b).sum()))})
    return out


# ------------------------------------------------------------------ world-law reference arm

def holding_patterns(item):
    it = re.escape(item)
    strict = [re.compile(rf'\b([A-Z][a-z]+) (?:holds|has|carries|lent) (?:the |a )?{it}\b'),
              re.compile(rf'^Then ([A-Z][a-z]+) says: Here is the {it}\b')]
    loose = strict + [re.compile(rf'\b([A-Z][a-z]+) (?:give|gives|lend|lends|bring|brings) (?:the |a )?{it}\b'),
                      re.compile(rf'([A-Z][a-z]+)：(?:lend|give) {it}\b')]
    return strict, loose


def reference(S, T):
    """Latest person stated in public tagged text (tick <= t_T) as holding/having the task's item."""
    item = T['rec'].get('item')
    strict, loose = holding_patterns(item)
    last = {'strict': None, 'loose': None}
    for t in sorted(k for k in S['obs'] if k <= T['t']):
        lines, _ = C.tagged_lines(S['obs'][t])
        for L in lines:
            for name, pats in (('strict', strict), ('loose', loose)):
                for p in pats:
                    for m in p.finditer(L['body']):
                        last[name] = (m.group(1), t, L['tag'], L['body'][:100])
    return last


def owner_breakdown(S, T, truth):
    """Where (if anywhere) the owner's name appears in public text."""
    word = re.compile(rf'(?<![A-Za-z]){re.escape(truth)}(?![A-Za-z])')
    tagged_before = tagged_after = book_before = 0
    holding_any = None
    strict, _ = holding_patterns(T['rec'].get('item'))
    for t, text in S['obs'].items():
        lines, _ = C.tagged_lines(text)
        tagged_end = max((L['line_end'] for L in lines), default=0)
        for L in lines:
            if word.search(L['tag'] + ' ' + L['body']):
                if t <= T['t']:
                    tagged_before += 1
                else:
                    tagged_after += 1
            for p in strict:
                for m in p.finditer(L['body']):
                    if m.group(1) == truth and holding_any is None:
                        holding_any = (t, L['body'][:100])
        if t <= T['t'] and word.search(text.encode('utf-8')[tagged_end:].decode('utf-8', 'replace')):
            book_before += 1
    return {'tagged_lines_before_tT': tagged_before, 'tagged_lines_after_tT': tagged_after,
            'book_ticks_before_tT': book_before, 'first_holding_statement_any_time': holding_any}


def summarize(res):
    return {'n': len(res), 'mrr': float(np.mean([x['rr'] for x in res])) if res else None,
            'hit1': float(np.mean([x['hit1'] for x in res])) if res else None,
            'hit64': float(np.mean([x['hit64'] for x in res])) if res else None,
            'strict_mrr': float(np.mean([x['strict_rr'] for x in res])) if res else None}


def main():
    t0 = time.time()
    all_rows, res = [], defaultdict(list)
    ref_rows, breakdown = [], []
    for seed in SEEDS:
        S = C.build(seed)
        rows, _ = C.make_rows(S)
        tasks = {T['task_id']: T for T in S['tasks']}
        # reference arm and owner breakdown (nomark cells)
        for r in rows:
            if r['cls'] != 'nomark':
                continue
            T = tasks[r['task_id']]
            last = reference(S, T)
            ref_rows.append({'seed': seed, 'task_id': r['task_id'], 'way': r['way'], 'truth': r['truth'],
                             'reachable': r['target'] is not None, 'item': T['rec'].get('item'),
                             'strict': last['strict'], 'loose': last['loose'],
                             'strict_correct': bool(last['strict'] and last['strict'][0] == r['truth']),
                             'loose_correct': bool(last['loose'] and last['loose'][0] == r['truth'])})
            if r['target'] is None:
                breakdown.append({'seed': seed, 'task_id': r['task_id'], 'way': r['way'], 'truth': r['truth'],
                                  'item': T['rec'].get('item'), **owner_breakdown(S, T, r['truth'])})
        sub, rows2 = subset(S, rows)
        all_rows.extend(rows)
        surf = C.surface_keys(S['ctx'])[torch.from_numpy(sub['nb'])].clone()
        res[('surface', 'K0')].extend(evaluate(rows2, surf, sub))
        res[('surface', 'K2')].extend(evaluate(rows2, variant(surf, sub, 'K2'), sub))
        del surf
        for L in LAYERS:
            full = C.load_keys(seed, L, S)
            w = full[torch.from_numpy(sub['nb'])].clone()
            del full
            for v in VARIANTS:
                res[(L, v)].extend(evaluate(rows2, variant(w, sub, v), sub))
        del S
        print(f'seed {seed}: {len(rows)} rows, {time.time() - t0:.0f}s', flush=True)

    def idx(setname):
        if setname == 'task_id':
            return [i for i, r in enumerate(all_rows) if r['role'] == 'task_id']
        if setname == 'nomark_reachable':
            return [i for i, r in enumerate(all_rows) if r['cls'] == 'nomark' and r['target'] is not None]
        return [i for i, r in enumerate(all_rows) if r['cls'] == setname]

    tables, tests = {}, {}
    for (arm, v), rr in res.items():
        for st in SETS:
            ii = idx(st)
            tables[f'{arm}|{v}|{st}'] = summarize([rr[i] for i in ii])
            if arm != 'surface':
                sub = [all_rows[i] for i in ii]
                tests[f'{arm}|{v}|{st}'] = C.paired(sub, [{'rr': rr[i]['rr']} for i in ii],
                                                    [{'rr': res[('surface', 'K0')][i]['rr']} for i in ii], 'rr')

    # reference arm against the surface control on the 33 no-marker cells (same gate as C2)
    nm = idx('nomark')
    assert len(nm) == len(ref_rows)
    ref = {}
    for kind in ('strict', 'loose'):
        a = [{'rr': 1.0 if x[f'{kind}_correct'] else 0.0} for x in ref_rows]
        b = [{'rr': res[('surface', 'K0')][i]['rr']} for i in nm]
        ref[kind] = {'first_correct': int(sum(x['rr'] for x in a)), 'n': len(a),
                     'answerable': int(sum(x[kind] is not None for x in ref_rows)),
                     'first_correct_reachable': int(sum(x[f'{kind}_correct'] for x in ref_rows if x['reachable'])),
                     'n_reachable': int(sum(x['reachable'] for x in ref_rows)),
                     'vs_surface': C.paired([all_rows[i] for i in nm], a, b, 'rr')}
    out = {'tables': tables, 'tests_vs_surface_K0': tests, 'reference_arm': ref, 'reference_rows': ref_rows,
           'unreachable_breakdown': breakdown, 'sets': {s: len(idx(s)) for s in SETS}, 'wall_s': time.time() - t0}
    try:
        import psutil
        mi = psutil.Process().memory_info()
        out['peak_private_MB'] = mi.peak_pagefile // 2 ** 20
        out['peak_wset_MB'] = mi.peak_wset // 2 ** 20
    except Exception:
        pass
    (OUT / 'results.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print('done', f'{time.time() - t0:.0f}s', out.get('peak_private_MB'), out.get('peak_wset_MB'))


if __name__ == '__main__':
    main()
