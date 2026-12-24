"""Entry-gate calibration for the candidate fill.v2 (exploratory, CPU only, dev seeds 7/11/1/2/3).

fill.v2: K2 keys (rms(word) + rms(line-end)) on every no-book entry, slot keys and situation; one
hop; cos only (U = 0); tau = 0.1; shortlist K = 64; b = 2 paths per way; Gumbel-top-k exactly as
mengli_n/address.py Index._draw (score -> top-K shortlist -> Gumbel noise from
torch.Generator(derived_seed(index_seed, 'fill', now, name, version, j, path)) -> argsort).
Reachability only (task id and delegator):
  (1) task-id slot, teacher-forced prefix (correct delegator key): hit@64, MRR (tie-aware);
  (2) delegator slot, all delegator cells (interference included): hit@64, MRR;
  (3) legal-candidate rate: per real task tick t_T with at least one demo-formed way whose act has
      both slots (delegator = part 0, task id = part 1), sample b paths per way; a path is legal
      when it fills the correct delegator AND the correct task id; the task-id query uses the
      SAMPLED delegator's key (not teacher-forced). 20 index-seed replicates (0..19); way name =
      'way:<seed>:<tick>:<line>', version = 1 (the recordings have no Lifecore names).
      Reported two ways: per way (mean over the task's qualifying ways of P(some path legal)), and
      per tick (some qualifying way has a legal path; way selection m/theta is not simulated).
Arms: fill.v2 at l28_in and final_norm, surface control (hash keys, same sampler), random ranking
(uniform filler; analytic), rule cheat body (# segment and tag of the task line).
Sensitivity of (3): full grid tau {0.03, 0.1, 0.3} x K {32, 64, 128} x b {1, 2, 4}.
No thresholds are proposed here.

    D:/conda_envs/docling/python.exe E:/mengli-runs/addressing/c2_analysis/attribution/gate_calib/gate_calib.py
"""
from __future__ import annotations

import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OMP_NUM_THREADS'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, 'E:/mengli-runs/addressing/c2_analysis/attribution')

import json  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import attribution as A  # noqa: E402

C = A.C
derived_seed = C.A.derived_seed  # mengli_n.address.derived_seed (read-only import)
torch.set_num_threads(1)
OUT = Path('E:/mengli-runs/addressing/c2_analysis/attribution/gate_calib')
SEEDS = (7, 11, 1, 2, 3)
TAUS, KS, BS = (0.03, 0.1, 0.3), (32, 64, 128), (1, 2, 4)
REPS = 20
DEFAULT = (0.1, 64, 2)


def gumbel_pick(logits: torch.Tensor, seed: int) -> int:
    """Index._draw with k = 1 over an already pinned shortlist (logits in shortlist order)."""
    gen = torch.Generator().manual_seed(seed)
    g = -torch.log(-torch.log(torch.rand(len(logits), generator=gen).clamp_min(1e-12)))
    return int(torch.argsort(logits + g, descending=True)[0])


def main():
    t0 = time.time()
    rank_res = defaultdict(list)      # (arm, slot) -> per cell (rr, hit64)
    legal = {}                        # (arm, tau, K, b) -> {(seed, task): [per way list of per-rep bool]}
    tick_meta = []
    for seed in SEEDS:
        S = C.build(seed)
        rows, _ = C.make_rows(S)
        sub, rows2 = A.subset(S, rows)
        nb = sub['nb']
        tasks = {T['task_id']: T for T in S['tasks']}
        cells = [r for r in rows2 if r['role'] in ('delegator', 'task_id')]
        ways = defaultdict(dict)
        for r in cells:
            ways[(r['task_id'], r['way'], r['t_T'])][r['role']] = r
        pairs = [(k, v) for k, v in ways.items()
                 if 'delegator' in v and 'task_id' in v and v['delegator']['slot'] == 0 and v['task_id']['slot'] == 1]
        tick_meta.append({'seed': seed, 'tasks': len(tasks),
                          'task_ticks_with_way': len({k[0] for k, _ in pairs}), 'pairs': len(pairs)})
        # random and cheat arms for (1)/(2)
        for r in cells:
            cand = np.nonzero(sub['tick'] <= r['t_T'])[0]
            c = int(np.isin(cand, sub['text_idx'].get(r['truth'], np.empty(0, np.int64))).sum())
            ch = C.chance(len(cand), c)
            rank_res[('random', r['role'])].append((ch['chance_rr'], ch['chance_hit64']))
            T = tasks[r['task_id']]
            guess = next((w for w in T['tokens'] if w.startswith('#')), None) if r['role'] == 'task_id' else T['line']['tag']
            rank_res[('cheat', r['role'])].append((1.0, 1.0) if guess == r['truth'] else (0.0, 0.0))
        # random arm for (3): uniform filler from all candidates, per path P = (c_d/n) * (1/n_tid)
        for (tid, way, t), v in pairs:
            cand = np.nonzero(sub['tick'] <= t)[0]
            n = len(cand)
            cd = int(np.isin(cand, sub['text_idx'].get(v['delegator']['truth'], np.empty(0, np.int64))).sum())
            ct = int(np.isin(cand, sub['text_idx'].get(v['task_id']['truth'], np.empty(0, np.int64))).sum())
            p = (cd / n) * (ct / n)
            for tau in TAUS:
                for K in KS:
                    for b in BS:
                        legal.setdefault(('random', tau, K, b), {}).setdefault((seed, tid), []).append(
                            [1 - (1 - p) ** b] * REPS)
                        legal.setdefault(('cheat', tau, K, b), {}).setdefault((seed, tid), []).append([1.0] * REPS)
        # key arms
        surf = C.surface_keys(S['ctx'])[torch.from_numpy(nb)].clone()
        arms = [('surface', surf)]
        for L in ('l28_in', 'final'):
            full = C.load_keys(seed, L, S)
            w = full[torch.from_numpy(nb)].clone()
            del full
            arms.append((L, A.variant(w, sub, 'K2')))
        for arm, keys in arms:
            kn = keys / (keys.norm(dim=-1, keepdim=True) + 1e-12)
            sit = {}

            def situation(t):
                if t not in sit:
                    sit[t] = keys[torch.from_numpy(np.nonzero(sub['tick'] == t)[0])].mean(0)
                return sit[t]

            def scores(q, t):
                cand = np.nonzero(sub['tick'] <= t)[0]
                s = kn[torch.from_numpy(cand)] @ (q / (q.norm() + 1e-12))
                return cand, s

            # (1), (2): deterministic ranking, teacher-forced prefix
            for r in cells:
                q = keys[r['slot_entry']] + situation(r['t_T'])
                if r['prefix']:
                    q = q + keys[torch.tensor(r['prefix'])].sum(0)
                cand, s = scores(q, r['t_T'])
                s = s.numpy()
                corr = np.isin(cand, sub['text_idx'].get(r['truth'], np.empty(0, np.int64)))
                if not corr.any():
                    rank_res[(arm, r['role'])].append((0.0, 0.0))
                    continue
                bst = s[corr].max()
                g = int((s > bst + A.TIE).sum())
                tie = np.abs(s - bst) <= A.TIE
                rr, _, h64 = A.tie_aware(g, int((tie & corr).sum()), int((tie & ~corr).sum()), K=64)
                rank_res[(arm, r['role'])].append((rr, h64))
            # (3): sampled paths, not teacher-forced
            for (tid, way, t), v in pairs:
                d, ti = v['delegator'], v['task_id']
                cand, sd = scores(keys[d['slot_entry']] + situation(t), t)
                top_d = torch.topk(sd, min(max(KS), len(cand)))
                tid_cache = {}
                for tau in TAUS:
                    for K in KS:
                        kk = min(K, len(cand))
                        ld = top_d.values[:kk] / tau
                        for b in BS:
                            per_rep = []
                            for rep in range(REPS):
                                ok = False
                                for path in range(b):
                                    pd = gumbel_pick(ld, derived_seed(rep, 'fill', t, way, 1, 0, path))
                                    ed = int(cand[top_d.indices[pd]])
                                    if sub['text'][ed] != d['truth']:
                                        continue
                                    if ed not in tid_cache:
                                        q2 = keys[ti['slot_entry']] + situation(t) + keys[ed]
                                        _, st = scores(q2, t)
                                        tid_cache[ed] = torch.topk(st, min(max(KS), len(cand)))
                                    tt = tid_cache[ed]
                                    pt = gumbel_pick(tt.values[:kk] / tau, derived_seed(rep, 'fill', t, way, 1, 1, path))
                                    if sub['text'][int(cand[tt.indices[pt]])] == ti['truth']:
                                        ok = True
                                        break
                                per_rep.append(float(ok))
                            legal.setdefault((arm, tau, K, b), {}).setdefault((seed, tid), []).append(per_rep)
            del keys, kn
        del S
        print(f'seed {seed}: {len(pairs)} (task, way) pairs, {time.time() - t0:.0f}s', flush=True)

    out_rank = {}
    for (arm, slot), v in rank_res.items():
        out_rank[f'{arm}|{slot}'] = {'n': len(v), 'mrr': float(np.mean([x[0] for x in v])),
                                     'hit64': float(np.mean([x[1] for x in v]))}
    out_legal = {}
    for (arm, tau, K, b), per_task in legal.items():
        reps = np.array([[np.mean([w[r] for w in ways_]) for r in range(REPS)] for ways_ in per_task.values()])
        anyw = np.array([[max(w[r] for w in ways_) for r in range(REPS)] for ways_ in per_task.values()])
        rate_way, rate_tick = reps.mean(0), anyw.mean(0)  # per replicate, averaged over task ticks
        out_legal[f'{arm}|tau{tau}|K{K}|b{b}'] = {
            'n_task_ticks': int(reps.shape[0]),
            'per_way_mean': float(rate_way.mean()), 'per_way_p05': float(np.quantile(rate_way, 0.05)),
            'per_way_p95': float(np.quantile(rate_way, 0.95)),
            'per_tick_mean': float(rate_tick.mean()), 'per_tick_p05': float(np.quantile(rate_tick, 0.05)),
            'per_tick_p95': float(np.quantile(rate_tick, 0.95))}
    out = {'config': {'default': DEFAULT, 'taus': TAUS, 'Ks': KS, 'bs': BS, 'reps': REPS},
           'ticks': tick_meta, 'rank': out_rank, 'legal': out_legal, 'wall_s': time.time() - t0}
    try:
        import psutil
        out['peak_private_MB'] = psutil.Process().memory_info().peak_pagefile // 2 ** 20
    except Exception:
        pass
    (OUT / 'results.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print('done', f'{time.time() - t0:.0f}s', out.get('peak_private_MB'))


if __name__ == '__main__':
    main()
