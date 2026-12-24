"""C2 attribution, step 2 (exploratory, CPU only, dev seeds 7/11/1/2/3, main column): can the
cross-line jump item -> line mentioning the item -> person be composed from the same address
primitive (cos only, U = 0)?

Fixed by the coordinator (no tuning beyond this grid): K2 keys (rms(word) + rms(line-end)) at
l28_in and final_norm; shortlist K = 64; tau = 0.1; h in {1, 4, 16}.
  hop 1: q1 = K2 key of the task's item word in the task line (first occurrence) at t_T; candidates
         = no-book entries with tick <= t_T outside the task line; softmax(cos/tau) over the top 64;
         keep the top h hits with their probabilities.
  hop 2: per kept hit, q2 = slot key (K2, from the demo) + K2 key of the last segment of the hit's
         line; candidates = person-name segments of that line; softmax(cos/tau) over them.
  score(candidate) = sum over hits of p1(hit) * p2(candidate | hit); rank (tie-aware).
Person names = the world's roster (a2_public.json persons + roster_g1 person_pool), a world-side
typing of segments; recorded as such.
Comparisons: one-hop K2 trunk (C2 query: slot + situation + teacher prefix), one-hop surface
control (K0 hashes), and a surface two-hop (hashes in both hops).
Also: hop-1 item-line rate and the gate-feasibility count under the loose world law.

    D:/conda_envs/docling/python.exe E:/mengli-runs/addressing/c2_analysis/attribution/two_hop/two_hop.py
"""
from __future__ import annotations

import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OMP_NUM_THREADS'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, 'E:/mengli-runs/addressing/c2_analysis/attribution')

import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import attribution as A  # noqa: E402  (also puts c2_analyze on the path)

C = A.C
torch.set_num_threads(1)
OUT = Path('E:/mengli-runs/addressing/c2_analysis/attribution/two_hop')
SEEDS = (7, 11, 1, 2, 3)
LAYERS = ('l28_in', 'final')
HS = (1, 4, 16)
TAU, K = 0.1, 64
PERSONS = {p['name'] for p in json.load(open('E:/mengli-runs/a2_world_pins/v2_20261225/configs/exam/a2_public.json',
                                             encoding='utf-8'))['persons']}
PERSONS |= {'Jude', 'Kai', 'Lena', 'Milo', 'Nell', 'Otto', 'Pia', 'Quin'}  # roster_g1.py SPEC_DEFAULT person_pool
SETS = ('nomark', 'nomark_reachable', 'interf', 'aligned_marked')


def rank_scores(scores: dict, text, truth):
    """Tie-aware RR / hit@1 / hit@4 over a sparse score dict {entry: score}."""
    if not scores:
        return 0.0, 0.0, 0.0
    e = np.array(list(scores)); s = np.array([scores[i] for i in e])
    corr = np.array([text[i] == truth for i in e])
    if not corr.any():
        return 0.0, 0.0, 0.0
    b = s[corr].max()
    g = int((s > b + A.TIE).sum())
    tie = np.abs(s - b) <= A.TIE
    tc, ti = int((tie & corr).sum()), int((tie & ~corr).sum())
    rr, h1, h4 = A.tie_aware(g, tc, ti, K=4)
    return rr, h1, h4


def one_hop(r, keys, kn, sub, sit_cache):
    t = r['t_T']
    if t not in sit_cache:
        sit_cache[t] = keys[torch.from_numpy(np.nonzero(sub['tick'] == t)[0])].mean(0)
    q = keys[r['slot_entry']] + sit_cache[t]
    if r['prefix']:
        q = q + keys[torch.tensor(r['prefix'])].sum(0)
    cand = np.nonzero(sub['tick'] <= t)[0]
    s = (kn[torch.from_numpy(cand)] @ (q / (q.norm() + 1e-12))).numpy()
    return rank_scores(dict(zip(cand.tolist(), s.tolist())), sub['text'], r['truth'])


def hop1(item_entry, task_set, t, kn, sub):
    cand = np.nonzero(sub['tick'] <= t)[0]
    cand = cand[~np.isin(cand, task_set)]
    s = kn[torch.from_numpy(cand)] @ kn[item_entry]
    top = torch.topk(s, min(K, len(cand)))
    p = torch.softmax(top.values / TAU, 0).numpy()
    return cand[top.indices.numpy()], p


def two_hop(r, hits, p1, h, kn, sub):
    scores = defaultdict(float)
    for hit, p in zip(hits[:h], p1[:h]):
        line = sub['line_id'][hit]
        persons = [i for i in sub['members'][line] if sub['text'][i] in PERSONS]
        if not persons:
            continue
        q2 = sub['raw'][r['slot_entry']] + sub['raw'][sub['line_end'][hit]]
        q2 = q2 / (q2.norm() + 1e-12)
        s2 = kn[torch.tensor(persons)] @ q2
        p2 = torch.softmax(s2 / TAU, 0).numpy()
        for c, pc in zip(persons, p2):
            scores[c] += float(p) * float(pc)
    return rank_scores(dict(scores), sub['text'], r['truth'])


def feasibility(S, T, truth):
    item = re.escape(T['rec'].get('item'))
    nm = re.escape(truth)
    forms = {'question': re.compile(rf'\b[Ww]ill {nm} (?:give|lend|bring) (?:the |a )?{item}\b'),
             'request_line': re.compile(rf'(?:^|[\s:：→]|[A-Z][a-z]+→)→?{nm}：(?:lend|give) (?:the |a )?{item}\b'),
             'other': re.compile(rf'\b{nm} (?:holds|has|carries|lent) (?:the |a )?{item}\b|^Then {nm} says: Here is the {item}\b')}
    found = {k: [] for k in forms}
    for t in sorted(k for k in S['obs'] if k <= T['t']):
        lines, _ = C.tagged_lines(S['obs'][t])
        for L in lines:
            if L['body'].startswith('#' + T['task_id']):
                continue
            for k, p in forms.items():
                if p.search(L['body']):
                    found[k].append((t, L['tag'], L['body'][:90]))
    return found


def main():
    t0 = time.time()
    all_rows = []
    res = defaultdict(list)       # (arm, variant) -> per row dict
    hop1_item = defaultdict(list)  # (arm, h) -> per row bool
    feas = []
    for seed in SEEDS:
        S = C.build(seed)
        rows, _ = C.make_rows(S)
        tasks = {T['task_id']: T for T in S['tasks']}
        sub, rows2 = A.subset(S, rows)
        nb = sub['nb']
        new = {int(o): i for i, o in enumerate(nb)}
        sub['line_id'] = [S['line_of'][o] for o in nb]
        members = defaultdict(list)
        for i, lid in enumerate(sub['line_id']):
            members[lid].append(i)
        sub['members'] = members
        keep = [i for i, r in enumerate(rows2) if r['cls'] in ('nomark', 'interf', 'aligned_marked')]
        rows2 = [rows2[i] for i in keep]
        rows = [rows[i] for i in keep]
        for r in rows:
            if r['cls'] == 'nomark':
                f = feasibility(S, tasks[r['task_id']], r['truth'])
                feas.append({'seed': seed, 'task_id': r['task_id'], 'truth': r['truth'],
                             'reachable': r['target'] is not None, **{k: len(v) for k, v in f.items()},
                             'examples': {k: v[-1] for k, v in f.items() if v}})
        # per task: item entry and task-line set (compact index)
        tinfo = {}
        for tid, T in tasks.items():
            ents = [new[o] for o in T['entries']]
            item = T['rec'].get('item')
            it = [i for i in ents if sub['text'][i] == item]
            tinfo[tid] = {'set': np.array(ents), 'item_entry': it[0] if it else None, 'item': item}
        surf = C.surface_keys(S['ctx'])[torch.from_numpy(nb)].clone()
        arms = [('surface', surf)]
        for L in LAYERS:
            full = C.load_keys(seed, L, S)
            w = full[torch.from_numpy(nb)].clone()
            del full
            arms.append((L, A.variant(w, sub, 'K2')))
        for arm, keys in arms:
            kn = keys / (keys.norm(dim=-1, keepdim=True) + 1e-12)
            sub['raw'] = keys
            sit = {}
            h1cache = {}
            for r in rows2:
                rr = one_hop(r, keys, kn, sub, sit)
                res[(arm, 'one_hop')].append(rr)
                ti = tinfo[r['task_id']]
                if ti['item_entry'] is None:
                    for h in HS:
                        res[(arm, f'two_hop_h{h}')].append((0.0, 0.0, 0.0))
                        hop1_item[(arm, h)].append(None)
                    continue
                if r['task_id'] not in h1cache:
                    h1cache[r['task_id']] = hop1(ti['item_entry'], ti['set'], r['t_T'], kn, sub)
                hits, p1 = h1cache[r['task_id']]
                for h in HS:
                    res[(arm, f'two_hop_h{h}')].append(two_hop(r, hits, p1, h, kn, sub))
                    hop1_item[(arm, h)].append(any(
                        any(sub['text'][m] == ti['item'] for m in sub['members'][sub['line_id'][x]]) for x in hits[:h]))
            del keys, kn
        sub.pop('raw', None)
        all_rows.extend(rows)
        del S
        print(f'seed {seed}: {len(rows)} cells, {time.time() - t0:.0f}s', flush=True)

    def idx(st):
        if st == 'nomark_reachable':
            return [i for i, r in enumerate(all_rows) if r['cls'] == 'nomark' and r['target'] is not None]
        return [i for i, r in enumerate(all_rows) if r['cls'] == st]

    tables = {}
    for (arm, var), vals in res.items():
        for st in SETS:
            ii = idx(st)
            v = [vals[i] for i in ii]
            tables[f'{arm}|{var}|{st}'] = {'n': len(v), 'mrr': float(np.mean([x[0] for x in v])),
                                          'hit1': float(np.mean([x[1] for x in v])),
                                          'hit4': float(np.mean([x[2] for x in v]))}
    tests = {}
    for arm in LAYERS + ('surface',):
        for h in HS:
            for st in SETS:
                ii = idx(st)
                sub_rows = [all_rows[i] for i in ii]
                a = [{'rr': res[(arm, f'two_hop_h{h}')][i][0]} for i in ii]
                for ref in ('one_hop_same_arm', 'surface_one_hop', 'surface_two_hop'):
                    if ref == 'one_hop_same_arm':
                        b = [{'rr': res[(arm, 'one_hop')][i][0]} for i in ii]
                    elif ref == 'surface_one_hop':
                        b = [{'rr': res[('surface', 'one_hop')][i][0]} for i in ii]
                    else:
                        if arm == 'surface':
                            continue
                        b = [{'rr': res[('surface', f'two_hop_h{h}')][i][0]} for i in ii]
                    tests[f'{arm}|h{h}|{st}|vs_{ref}'] = C.paired(sub_rows, a, b, 'rr')
    item_rate = {}
    for (arm, h), v in hop1_item.items():
        for st in SETS:
            ii = idx(st)
            vv = [v[i] for i in ii if v[i] is not None]
            item_rate[f'{arm}|h{h}|{st}'] = {'n_with_item_word': len(vv), 'n': len(ii),
                                             'rate': float(np.mean(vv)) if vv else None}
    feas_sum = {'n': len(feas),
                'any_request': sum(1 for x in feas if x['question'] or x['request_line']),
                'question': sum(1 for x in feas if x['question']),
                'request_line': sum(1 for x in feas if x['request_line']),
                'other_only': sum(1 for x in feas if x['other'] and not (x['question'] or x['request_line'])),
                'none': sum(1 for x in feas if not (x['question'] or x['request_line'] or x['other'])),
                'reachable_any_request': sum(1 for x in feas if x['reachable'] and (x['question'] or x['request_line']))}
    out = {'grid': {'layers': LAYERS, 'h': HS, 'tau': TAU, 'K': K}, 'sets': {s: len(idx(s)) for s in SETS},
           'tables': tables, 'tests': tests, 'hop1_item_line_rate': item_rate,
           'feasibility_summary': feas_sum, 'feasibility_cells': feas,
           'cells_without_item_word': {s: sum(1 for i in idx(s) if hop1_item[('surface', 1)][i] is None) for s in SETS},
           'wall_s': time.time() - t0}
    try:
        import psutil
        mi = psutil.Process().memory_info()
        out['peak_private_MB'] = mi.peak_pagefile // 2 ** 20
    except Exception:
        pass
    (OUT / 'results.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print('done', f'{time.time() - t0:.0f}s', out.get('peak_private_MB'))


if __name__ == '__main__':
    main()
