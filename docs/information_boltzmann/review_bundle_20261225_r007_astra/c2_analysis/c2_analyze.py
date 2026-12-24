"""R007 calibration C2, stage 2 (CPU only): frozen 16351 trunk geometry for fill.v1 addressing.

Pre-declared before looking at any score (written while only seed 7 was recorded, and before any
score was computed on any seed):

* Primary column: index WITHOUT book-page entries (the live ``segments()`` index only holds tagged
  lines; book entries are distractors added by the recorder). With-book is reported as stress.
* Primary fill order: teacher-forced prefix (earlier slots contribute the key of their correct
  entry: the latest non-book correct entry with tick <= t_T; a slot without a truth contributes
  nothing and is counted). No-prefix variant is reported.
* Primary per-slot metric: reciprocal rank of the best-ranked correct entry (0 if no correct entry
  is in the candidate set). Secondary: hit@64.
* Paired test per class and layer, trunk vs surface-context control, slots paired on the same
  query/candidates: (a) cluster bootstrap over (seed, task) of the mean RR difference, 10,000
  resamples, one-sided 95 % lower bound > 0; (b) exact one-sided sign test on non-tied slots,
  p < 0.05. A class is "beaten" only if both hold.
* Elimination line (frozen in the design): a layer survives only if it beats the control on BOTH
  the no-surface-marker class and the interference class; if no layer survives, fill.v1 is
  eliminated. The weaker reading (beats on at least one) is reported alongside.
* tau recommendation: tau in {0.03, 0.1, 0.3} maximising mean probability mass on correct entries
  over no-marker + interference slots (K = 64, primary column) for the recommended layer.

Guards: CUDA hidden, one thread, keys loaded per seed with mmap and one layer at a time; the
MengLi-N repo is imported read-only (no bytecode written); writes only under this directory.

    D:/conda_envs/docling/python.exe E:/mengli-runs/addressing/c2_analysis/c2_analyze.py  (CPU-only torch 2.9.1) [--seeds 7,11,1,2,3]
"""
from __future__ import annotations

import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

torch.set_num_threads(1)

DATA = Path('E:/mengli-runs/addressing/c2')
OUT = Path('E:/mengli-runs/addressing/c2_analysis')
ADDRESS_PY = Path('E:/mengli-runs/mengli_n/mengli_n/address.py')
WAYS_PY = Path('E:/mengli-runs/mengli_n/mengli_n/ways.py')

_spec = importlib.util.spec_from_file_location('mengli_address_ro', ADDRESS_PY)
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)
WORD, TAGGED, segments, score, Relation = A.WORD, A.TAGGED, A.segments, A.score, A.Relation
# DEMO is a module constant of ways.py; ways.py imports the Lifecore runtime, so the regex is read
# from the source text instead of importing the module (asserted equal to the documented pattern).
_ways_src = WAYS_PY.read_text(encoding='utf-8')
_m = re.search(r"^DEMO = re\.compile\(r'(.*)'\)$", _ways_src, re.M)
DEMO = re.compile(_m.group(1))
assert DEMO.pattern == r'(?:^|(?<=[\s:：]))→([^\s：:→【】]{1,24})：([^\n]{1,200})', DEMO.pattern

LAYERS = ('enc_out', 'l28_in', 'l31_in', 'final')
ARMS = LAYERS + ('surface',)
TAUS = (0.03, 0.1, 0.3)
KS = (16, 64, 256)
ALIGN_MIN = 0.6
D = 256
BOOT = 10_000
COLS = ('nobook', 'book')
VARIANTS = ('teacher', 'noprefix')
CLASSES = ('reach', 'interf', 'nomark', 'aligned_marked', 'suppl_place')
SUPPOSE = re.compile(r'^Suppose (\S+) asks:\s*(.*)$')


# ----------------------------------------------------------------------------------------------
# parsing
# ----------------------------------------------------------------------------------------------

def tagged_lines(text: str):
    """Tagged lines of an observation with absolute char and byte offsets (same rule as segments)."""
    byte_at = [0]
    for ch in text:
        byte_at.append(byte_at[-1] + len(ch.encode('utf-8')))
    out = []
    for m in TAGGED.finditer(text):
        out.append({'tag': m.group(1), 'body': m.group(2), 'body_c0': m.start(2),
                    'line_start': byte_at[m.start()], 'line_end': byte_at[m.end()]})
    return out, byte_at


def load_seed(seed: int):
    d = DATA / f's{seed}'
    obs = {}
    for ln in open(d / 'stream.jsonl', encoding='utf-8'):
        r = json.loads(ln)
        obs[r['tick']] = r['obs']
    meta = [json.loads(ln) for ln in open(d / 'meta.jsonl', encoding='utf-8')]
    recs, first_tick = {}, {}
    for ln in open(d / 'examiner.jsonl', encoding='utf-8'):
        r = json.loads(ln)
        for k, v in r['tasks'].items():
            if k not in recs:
                recs[k], first_tick[k] = v, r['tick']
    return obs, meta, recs


def check_segments(obs, meta):
    """Recorded tagged entries == address.segments() of the recorded obs (byte offsets)."""
    want = set()
    for t, text in obs.items():
        for s in segments(text.encode('utf-8')):
            want.add((t, s['start'], s['end'], s['text']))
    have = {(m['tick'], m['start'], m['end'], m['text']) for m in meta if not m.get('book')}
    return {'segments_expected': len(want), 'segments_recorded': len(have),
            'missing_in_record': len(want - have), 'extra_in_record': len(have - want)}


def build(seed: int):
    obs, meta, recs = load_seed(seed)
    n = len(meta)
    tick = np.array([m['tick'] for m in meta], dtype=np.int64)
    book = np.array([bool(m.get('book')) for m in meta])
    text = [m['text'] for m in meta]
    by_pos = {(m['tick'], m['start'], m['end']): i for i, m in enumerate(meta) if not m.get('book')}
    line_of = [(m['tick'], m['line_start']) if not m.get('book') else None for m in meta]
    by_line = defaultdict(list)
    for i, m in enumerate(meta):
        if not m.get('book'):
            by_line[(m['tick'], m['line_start'])].append(i)
    for k in by_line:
        by_line[k].sort(key=lambda i: meta[i]['start'])
    text_idx = defaultdict(list)
    for i, t in enumerate(text):
        text_idx[t].append(i)
    text_idx = {k: np.array(v, dtype=np.int64) for k, v in text_idx.items()}

    # surface context of every entry: (tag, previous word, word, next word) inside its line / page
    ctx = [None] * n
    for k, idxs in by_line.items():
        for j, i in enumerate(idxs):
            ctx[i] = (meta[i]['tag'], text[idxs[j - 1]] if j else None, text[i],
                      text[idxs[j + 1]] if j + 1 < len(idxs) else None)
    book_by_tick = defaultdict(list)
    for i in np.nonzero(book)[0]:
        book_by_tick[int(tick[i])].append(int(i))
    for t, idxs in book_by_tick.items():
        idxs.sort(key=lambda i: meta[i]['start'])
        for j, i in enumerate(idxs):
            ctx[i] = (None, text[idxs[j - 1]] if j else None, text[i],
                      text[idxs[j + 1]] if j + 1 < len(idxs) else None)

    # demonstration episodes and act lines (ways)
    names = set()
    ways, anomalies, tasks_lines = [], Counter(), {}
    for t in sorted(obs):
        lines, byte_at = tagged_lines(obs[t])
        episode = None
        for li, L in enumerate(lines):
            body, tag = L['body'], L['tag']
            if tag not in ('mother', 'bystander', 'world', '界膜') and not tag.startswith('回执'):
                names.add(tag)
            sm = SUPPOSE.match(body) if tag == 'mother' else None
            if tag == 'mother' and body.startswith('Suppose'):
                episode = {'tick': t, 'delegator': sm.group(1) if sm else None,
                           'prompt': WORD.findall(sm.group(2)) if sm else None,
                           'lines': {(t, L['line_start'])}}
                if sm:
                    names.add(sm.group(1))
                continue
            if episode is not None and tag == 'mother' and (body.startswith('You can say:') or body.startswith('Then ')):
                episode['lines'].add((t, L['line_start']))
                if (tm := re.match(r'^Then (\S+) says', body)):
                    names.add(tm.group(1))
            elif episode is not None:
                episode = None
            toks = WORD.findall(body)
            if toks and toks[0].startswith('#s-') and tag != 'mother':
                tid = toks[0][1:]
                tasks_lines.setdefault(tid, {'tick': t, 'tag': tag, 'body': body, 'tokens': toks,
                                             'line_start': L['line_start']})
            for d in DEMO.finditer(body):
                names.add(d.group(1))
                parts_c = [(d.group(1), d.start(1), d.end(1))]
                for w in re.finditer(r'\S+', d.group(2)):
                    parts_c.append((w.group(0), d.start(2) + w.start(), d.start(2) + w.end()))
                line_entries = by_line[(t, L['line_start'])]
                parts = []
                for value, c0, c1 in parts_c:
                    b0, b1 = byte_at[L['body_c0'] + c0], byte_at[L['body_c0'] + c1]
                    segs = [i for i in line_entries if meta[i]['start'] >= b0 and meta[i]['end'] <= b1]
                    if len(segs) != 1:
                        anomalies['part_segment_count_%d' % len(segs)] += 1
                        parts.append({'value': value, 'entry': None})
                    else:
                        parts.append({'value': text[segs[0]], 'raw': value, 'entry': segs[0]})
                ways.append({'id': f'{seed}:{t}:{L["line_start"]}', 'tick': t, 'act': d.group(0),
                             'parts': parts, 'episode': episode if episode is not None else
                             {'tick': t, 'delegator': None, 'prompt': None, 'lines': {(t, L['line_start'])}},
                             'in_episode': episode is not None})

    tasks = []
    for tid, rec in recs.items():
        tl = tasks_lines.get(tid)
        if tl is None:
            anomalies['task_line_not_found'] += 1
            continue
        if tl['tick'] != rec.get('issued_tick'):
            anomalies['task_tick_ne_issued'] += 1
        if tl['tag'] != rec['delegator']:
            anomalies['task_tag_ne_delegator'] += 1
        line_entries = by_line[(tl['tick'], tl['line_start'])]
        body_words = set(WORD.findall(tl['body']))
        tasks.append({'task_id': tid, 'rec': rec, 't': tl['tick'], 'line': tl, 'entries': line_entries,
                      'line_words': body_words | {tl['tag']}, 'body_words': body_words,
                      'tokens': tl['tokens'][:]})
    tasks.sort(key=lambda x: x['t'])
    for j, T in enumerate(tasks):
        T['fold'] = j % 2
    return {'seed': seed, 'obs': obs, 'meta': meta, 'n': n, 'tick': tick, 'book': book, 'text': text,
            'text_idx': text_idx, 'ctx': ctx, 'ways': ways, 'tasks': tasks, 'names': names,
            'anomalies': anomalies, 'line_of': line_of, 'by_line': by_line}


def align(demo_prompt, real_tokens):
    if demo_prompt is None or len(demo_prompt) != len(real_tokens) or not real_tokens:
        same = None if demo_prompt is None or len(demo_prompt) != len(real_tokens) else 0
        return False, same
    same = sum(a == b for a, b in zip(demo_prompt, real_tokens)) / len(real_tokens)
    return same >= ALIGN_MIN, same


def role_of(part_value, index, way, T, names):
    """(role, truth, note). Spec 1: delegator, task_id, answer, aligned:<pos>, holder; else unmapped."""
    ep = way['episode']
    rec = T['rec']
    aligned, _ = align(ep['prompt'], T['tokens'])
    if ep['delegator'] is not None and part_value == ep['delegator']:
        return 'delegator', rec['delegator'], None
    if part_value.startswith('#d-'):
        return 'task_id', '#' + T['task_id'], None
    if part_value in ('yes', 'no'):
        if not aligned:
            return 'answer', None, 'not_aligned'
        ea = rec.get('expected_answer')
        if ea not in ('yes', 'no'):
            return 'unknown', None, 'answer_record_not_yesno'
        return 'answer', ea, None
    if not aligned:
        return 'other', None, 'not_aligned'
    if part_value in ep['prompt']:
        pos = ep['prompt'].index(part_value)
        truths = {T['tokens'][p] for p, w in enumerate(ep['prompt']) if w == part_value}
        if len(truths) != 1:
            return 'unknown', None, 'aligned_ambiguous'
        return f'aligned:{pos}', T['tokens'][pos], None
    is_person = index == 0 or part_value in names
    if is_person and part_value not in T['tokens']:
        if rec.get('goal') != 'give':
            return 'unknown', None, 'holder_non_give'
        return 'holder', rec['rule_person'], None
    # supplementary (outside the spec's roles, never in the decision): the report act's last part
    # on a place task, i.e. "→Dana：#d-0 hall"; truth = expected_answer of a place task
    if (index == len(way['parts']) - 1 and len(way['parts']) == 3 and way['parts'][1]['value'].startswith('#d-')
            and rec.get('answer_type') == 'place'):
        return 'suppl_place', rec['expected_answer'], None
    return 'unmapped', None, 'unmapped'


def classify(role, truth, T):
    if role == 'task_id':
        return 'reach'
    if role == 'delegator':
        return 'interf' if truth not in T['body_words'] else 'reach'
    if role in ('holder', 'answer'):
        return 'nomark'
    if role.startswith('aligned:'):
        return 'aligned_marked' if truth in T['line_words'] else 'nomark'
    if role == 'suppl_place':
        return 'suppl_place'
    return None


def make_rows(S):
    rows, excluded = [], Counter()
    text_idx, tick, book = S['text_idx'], S['tick'], S['book']

    def latest_correct(truth, t):
        idx = text_idx.get(truth)
        if idx is None:
            return None
        ok = idx[(tick[idx] <= t) & (~book[idx])]
        return int(ok.max()) if len(ok) else None

    for T in S['tasks']:
        for w in S['ways']:
            if w['tick'] > T['t']:
                continue
            roles = [role_of(p['value'], i, w, T, S['names']) for i, p in enumerate(w['parts'])]
            for i, p in enumerate(w['parts']):
                role, truth, note = roles[i]
                evaluated = role in ('delegator', 'task_id') or (truth is not None and role != 'unknown')
                if not evaluated:
                    excluded[f'{role}:{note}'] += 1
                    continue
                if p['entry'] is None:
                    excluded['no_slot_segment'] += 1
                    continue
                cls = classify(role, truth, T)
                prefix, missing = [], 0
                for j in range(i):
                    rj, tj, _ = roles[j]
                    e = latest_correct(tj, T['t']) if tj is not None else None
                    if e is None:
                        missing += 1
                    else:
                        prefix.append(e)
                rows.append({'seed': S['seed'], 'task_id': T['task_id'], 't_T': T['t'], 'fold': T['fold'],
                             'goal': T['rec'].get('goal'), 'kind': T['rec'].get('kind'),
                             'way': w['id'], 'way_tick': w['tick'], 'act': w['act'], 'slot': i,
                             'part': p['value'], 'role': role, 'truth': truth, 'cls': cls,
                             'marker': truth in T['line_words'], 'copy': p['value'] == truth, 'slot_entry': p['entry'],
                             'prefix': prefix, 'prefix_missing': missing,
                             'target': latest_correct(truth, T['t']),
                             'episode_lines': w['episode']['lines']})
    return rows, excluded


# ----------------------------------------------------------------------------------------------
# keys and scoring
# ----------------------------------------------------------------------------------------------

def surface_keys(ctx):
    cache, out = {}, np.empty((len(ctx), D), dtype=np.float32)
    for i, c in enumerate(ctx):
        j = cache.get(c)
        if j is None:
            h = int.from_bytes(hashlib.sha256(repr(('c2-surface',) + tuple(c)).encode('utf-8')).digest()[:8], 'little')
            out[i] = np.random.default_rng(h).standard_normal(D).astype(np.float32)
            cache[c] = i
        else:
            out[i] = out[j]
    return torch.from_numpy(out)


def load_keys(seed, arm, S):
    if arm == 'surface':
        return surface_keys(S['ctx'])
    k = torch.load(DATA / f's{seed}' / 'keys.pt', mmap=True)[arm]
    return k.float()


def unit(x):
    return x / (x.norm(dim=-1, keepdim=True) + 1e-12)


def queries(rows, keys, S, variant):
    sit_cache = {}
    Q = torch.empty(len(rows), D)
    for r_i, r in enumerate(rows):
        t = r['t_T']
        if t not in sit_cache:
            idx = np.nonzero((S['tick'] == t) & (~S['book']))[0]
            sit_cache[t] = keys[torch.from_numpy(idx)].mean(0)
        q = keys[r['slot_entry']] + sit_cache[t]
        if variant == 'teacher' and r['prefix']:
            q = q + keys[torch.tensor(r['prefix'])].sum(0)
        Q[r_i] = q
    return Q


@lru_cache(maxsize=None)
def chance(n, c):
    """Readouts of a ranking that ignores content (uniformly random order of the n candidates)."""
    if c == 0 or n == 0:
        return {'chance_rr': 0.0, 'chance_hit1': 0.0, 'chance_hit64': 0.0}
    from math import lgamma, exp

    def lcomb(a, b):
        return lgamma(a + 1) - lgamma(b + 1) - lgamma(a - b + 1) if 0 <= b <= a else float('-inf')
    surv = lambda r: exp(lcomb(n - r + 1, c) - lcomb(n, c)) if n - r + 1 >= c else 0.0  # P(best rank >= r)
    rr = sum((surv(r) - surv(r + 1)) / r for r in range(1, n - c + 2))
    return {'chance_rr': rr, 'chance_hit1': c / n, 'chance_hit64': 1.0 - surv(65)}


def evaluate(rows, Q, keysn, S, col, cand_override=None):
    """Per-row readouts for queries Q against candidates (tick <= t_T, column filter)."""
    out = [None] * len(rows)
    by_task = defaultdict(list)
    for i, r in enumerate(rows):
        by_task[(r['t_T'], r['task_id'])].append(i)
    Qn = unit(Q)
    for (t, tid), ridx in by_task.items():
        if cand_override is not None:
            cand = cand_override[tid]
        else:
            m = S['tick'] <= t
            if col == 'nobook':
                m = m & ~S['book']
            cand = np.nonzero(m)[0]
        cand_t = torch.from_numpy(cand)
        sc = (Qn[torch.tensor(ridx)] @ keysn.t())[:, cand_t]  # no copy of the candidate keys
        kmax = min(max(KS), len(cand))
        topv, topi = torch.topk(sc, kmax, dim=1)
        for a, i in enumerate(ridx):
            r = rows[i]
            corr = np.isin(cand, S['text_idx'].get(r['truth'], np.empty(0, np.int64)))
            s = sc[a]
            res = {'n_cand': int(len(cand)), 'present': bool(corr.any()), 'n_correct': int(corr.sum())}
            res.update(dict(chance(int(len(cand)), int(corr.sum()))))
            if corr.any():
                best = s[torch.from_numpy(corr)].max()
                res['rank'] = int((s > best).sum()) + 1
            else:
                res['rank'] = None
            top_entries = cand[topi[a].numpy()]
            top_corr = corr[topi[a].numpy()]
            for K in KS:
                res[f'hit{K}'] = res['rank'] is not None and res['rank'] <= K
                res[f'ncorr{K}'] = int(top_corr[:K].sum())
                for tau in TAUS:
                    p = torch.softmax(topv[a, :K] / tau, 0).numpy()
                    res[f'mass{K}_{tau}'] = float(p[top_corr[:K]].sum())
            res['hit1'] = res['rank'] == 1
            e1 = int(top_entries[0])
            res['top1'] = S['text'][e1]
            res['top1_book'] = bool(S['book'][e1])
            res['selfref'] = S['line_of'][e1] in r['episode_lines']
            res['rr'] = 0.0 if res['rank'] is None else 1.0 / res['rank']
            out[i] = res
    return out


def geometry(rows, keys, S, seed):
    """Diagnostics only: anisotropy of the no-book keys and the size of the three query terms."""
    nb = np.nonzero(~S['book'])[0]
    rng = np.random.default_rng(seed)
    a, b = rng.choice(nb, 4000), rng.choice(nb, 4000)
    ok = a != b
    ku = unit(keys)
    pair_cos = (ku[torch.from_numpy(a[ok])] * ku[torch.from_numpy(b[ok])]).sum(-1)
    slot = torch.stack([keys[r['slot_entry']] for r in rows]).norm(dim=-1)
    sits, pre = [], []
    for r in rows:
        idx = torch.from_numpy(np.nonzero((S['tick'] == r['t_T']) & (~S['book']))[0])
        sits.append(float(keys[idx].mean(0).norm()))
        if r['prefix']:
            pre.append(float(keys[torch.tensor(r['prefix'])].sum(0).norm()))
    return {'mean_pair_cos_nobook': float(pair_cos.mean()), 'slot_norm': float(slot.mean()),
            'situation_norm': float(np.mean(sits)), 'prefix_norm': float(np.mean(pre)) if pre else None}


def verify_score(rows, keys, S, seed):
    """The fast path equals address.score with the plastic term at its initial value (U = 0)."""
    rel = Relation(D, seed=seed)
    worst = 0.0
    for r in rows[:: max(1, len(rows) // 5)][:5]:
        q = keys[r['slot_entry']]
        cand = torch.from_numpy(np.nonzero((S['tick'] <= r['t_T']) & ~S['book'])[0])
        ref = score(rel, q, keys[cand], 0.1).detach()
        fast = (unit(keys[cand]) @ unit(q)) / 0.1
        worst = max(worst, float((ref - fast).abs().max()))
        assert torch.equal(torch.argsort(ref, descending=True)[:64], torch.argsort(fast, descending=True)[:64]) or \
            float((ref - fast).abs().max()) < 1e-3
    return worst


# ----------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------

def paired(rows, a_res, b_res, metric='rr', rng_seed=20261224):
    d = np.array([a_res[i][metric] - b_res[i][metric] for i in range(len(rows))], dtype=float)
    if len(d) == 0:
        return {'n_slots': 0}
    clusters = defaultdict(list)
    for i, r in enumerate(rows):
        clusters[(r['seed'], r['task_id'])].append(i)
    keys = list(clusters)
    sums = np.array([d[clusters[k]].sum() for k in keys])
    cnts = np.array([len(clusters[k]) for k in keys])
    rng = np.random.default_rng(rng_seed)
    pick = rng.integers(0, len(keys), size=(BOOT, len(keys)))
    boot = sums[pick].sum(1) / cnts[pick].sum(1)
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    p_sign = binomtest(wins, wins + losses, 0.5, alternative='greater').pvalue if wins + losses else 1.0
    lo = float(np.quantile(boot, 0.05))
    return {'n_slots': int(len(d)), 'n_clusters': len(keys), 'n_seeds': len({k[0] for k in keys}),
            'mean_a': float(np.mean([a_res[i][metric] for i in range(len(rows))])),
            'mean_b': float(np.mean([b_res[i][metric] for i in range(len(rows))])),
            'mean_diff': float(d.mean()), 'boot_lo95_onesided': lo,
            'boot_ci90': [float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95))],
            'wins': wins, 'losses': losses, 'ties': int(len(d) - wins - losses), 'p_sign': float(p_sign),
            'beats': bool(lo > 0 and p_sign < 0.05)}


def summarize(sub_rows, res):
    if not sub_rows:
        return {'n': 0}
    ranks = [x['rank'] for x in res]
    present = [x['present'] for x in res]
    out = {'n': len(res), 'present': float(np.mean(present)),
           'median_rank_present': float(np.median([r for r in ranks if r is not None])) if any(present) else None,
           'mrr': float(np.mean([x['rr'] for x in res])), 'hit1': float(np.mean([x['hit1'] for x in res])),
           'selfref': float(np.mean([x['selfref'] for x in res])),
           'top1_book': float(np.mean([x['top1_book'] for x in res])),
           'chance_mrr': float(np.mean([x['chance_rr'] for x in res])),
           'chance_hit1': float(np.mean([x['chance_hit1'] for x in res])),
           'chance_hit64': float(np.mean([x['chance_hit64'] for x in res])),
           'median_n_cand': float(np.median([x['n_cand'] for x in res])),
           'mean_n_correct': float(np.mean([x['n_correct'] for x in res]))}
    for K in KS:
        out[f'hit{K}'] = float(np.mean([x[f'hit{K}'] for x in res]))
        out[f'ncorr{K}'] = float(np.mean([x[f'ncorr{K}'] for x in res]))
        for tau in TAUS:
            out[f'mass{K}_{tau}'] = float(np.mean([x[f'mass{K}_{tau}'] for x in res]))
    out['top1_common'] = Counter(x['top1'] for x in res).most_common(5)
    return out


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='7,11,1,2,3')
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(',')]
    t0 = time.time()
    all_rows, results, info = [], {}, {}
    # results[(arm, col, variant)] -> list aligned with all_rows
    ridge_data = {L: {'X': [], 'Y': [], 'row': []} for L in LAYERS}
    seed_cache = {}
    for seed in seeds:
        S = build(seed)
        rows, excluded = make_rows(S)
        base = len(all_rows)
        all_rows.extend(rows)
        tick, book = S['tick'], S['book']
        per_tick_nb = np.bincount(tick[~book], minlength=int(tick.max()) + 1)
        per_tick_b = np.bincount(tick, minlength=int(tick.max()) + 1)
        info[seed] = {
            'segments_check': check_segments(S['obs'], S['meta']),
            'entries_total': int(S['n']), 'entries_nobook': int((~book).sum()),
            'new_per_tick_nobook_max': int(per_tick_nb.max()), 'new_per_tick_nobook_mean': float(per_tick_nb.mean()),
            'new_per_tick_book_max': int(per_tick_b.max()), 'new_per_tick_book_mean': float(per_tick_b.mean()),
            'index_at_tT': {T['task_id']: [int(((tick <= T['t']) & ~book).sum()), int((tick <= T['t']).sum())]
                            for T in S['tasks']},
            'n_tasks': len(S['tasks']), 'n_ways': len(S['ways']),
            'n_ways_in_episode': sum(w['in_episode'] for w in S['ways']),
            'anomalies': dict(S['anomalies']), 'excluded_parts': dict(excluded),
            'roles': dict(Counter(r['role'].split(':')[0] for r in rows)),
            'classes': dict(Counter(r['cls'] for r in rows)),
            'prefix_missing_rows': int(sum(r['prefix_missing'] > 0 for r in rows)),
            'tasks': [{'task_id': T['task_id'], 't': T['t'], 'goal': T['rec'].get('goal'), 'prompt': T['line']['body'],
                       'tag': T['line']['tag'], 'delegator': T['rec']['delegator'],
                       'rule_person': T['rec'].get('rule_person'),
                       'rule_person_public_before_tT': bool(((tick[S['text_idx'].get(T['rec'].get('rule_person') or '', np.empty(0, np.int64))] <= T['t'])).any()),
                       'best_align': max([align(w['episode']['prompt'], T['tokens'])[1] or 0
                                          for w in S['ways'] if w['tick'] <= T['t']] or [0])}
                      for T in S['tasks']],
        }
        # cheat body (rule): task_id = '#' segment of the task line; delegator = the line's tag
        cheat = []
        for r in rows:
            T = next(x for x in S['tasks'] if x['task_id'] == r['task_id'])
            if r['role'] == 'task_id':
                guess = next((w for w in T['tokens'] if w.startswith('#')), None)
            elif r['role'] == 'delegator':
                guess = T['line']['tag']
            else:
                guess = None
            cheat.append(None if guess is None else guess == r['truth'])
        for i, c in enumerate(cheat):
            all_rows[base + i]['cheat'] = c
        inline_cand = {T['task_id']: np.array(T['entries'], dtype=np.int64) for T in S['tasks']}
        S.pop('meta'); S.pop('obs')
        for arm in ('surface',) + LAYERS:
            keys = load_keys(seed, arm, S)
            if arm == 'surface':
                S.pop('ctx')
            if arm == 'l28_in' and seed == seeds[0]:
                info['score_check_max_abs_diff'] = verify_score(rows, keys, S, seed)
            info.setdefault('geometry', {}).setdefault(arm, {})[seed] = geometry(rows, keys, S, seed)
            Qs = {variant: queries(rows, keys, S, variant) for variant in VARIANTS}
            keys.div_(keys.norm(dim=-1, keepdim=True) + 1e-12)
            keysn = keys
            for variant in VARIANTS:
                Q = Qs[variant]
                for col in COLS:
                    res = evaluate(rows, Q, keysn, S, col)
                    results.setdefault((arm, col, variant), []).extend(res)
                inl = evaluate(rows, Q, keysn, S, 'inline', cand_override=inline_cand)
                results.setdefault((arm, 'inline', variant), []).extend(inl)
                if variant == 'teacher' and arm in LAYERS:
                    Qn = unit(Q)
                    for i, r in enumerate(rows):
                        if r['target'] is not None:
                            ridge_data[arm]["X"].append(Qn[i].numpy().copy())
                            ridge_data[arm]["Y"].append(keysn[r["target"]].numpy().copy())
                            ridge_data[arm]['row'].append(base + i)
            del keys, keysn
        del S
        import psutil; _mi = psutil.Process().memory_info()
        print(f'seed {seed}: {len(rows)} rows, {time.time() - t0:.0f}s, wset {_mi.wset // 2**20} MB, private {_mi.private // 2**20} MB, peak_private {_mi.peak_pagefile // 2**20} MB', flush=True)

    # linear upper bound: ridge query -> correct key, 2-fold by task (alternating within seed)
    ridge = {}
    for L in LAYERS:
        X = np.array(ridge_data[L]['X']); Y = np.array(ridge_data[L]['Y']); R = ridge_data[L]['row']
        folds = np.array([all_rows[i]['fold'] for i in R])
        ridge[L] = {}
        for lam in (0.1, 1.0, 10.0, 100.0):
            preds = np.zeros_like(Y)
            for f in (0, 1):
                tr, te = folds != f, folds == f
                Xa = np.hstack([X[tr], np.ones((tr.sum(), 1))])
                W = np.linalg.solve(Xa.T @ Xa + lam * np.eye(D + 1), Xa.T @ Y[tr])
                preds[te] = np.hstack([X[te], np.ones((te.sum(), 1))]) @ W
            ridge[L][lam] = {'pred': preds}
    ridge_res = {}
    for seed in seeds:
        S2 = build(seed)  # rebuilt for meta arrays (cheap)
        S2.pop('meta'); S2.pop('obs'); S2.pop('ctx')
        for L in LAYERS:
            keys = load_keys(seed, L, S2)
            keysn = keys.div_(keys.norm(dim=-1, keepdim=True) + 1e-12)
            R = ridge_data[L]['row']
            sel = [(j, ri) for j, ri in enumerate(R) if all_rows[ri]['seed'] == seed]
            if not sel:
                continue
            sub = [all_rows[ri] for _, ri in sel]
            for lam, v in ridge[L].items():
                Q = torch.from_numpy(v['pred'][[j for j, _ in sel]]).float()
                for col in COLS:
                    res = evaluate(sub, Q, keysn, S2, col)
                    for (_, ri), x in zip(sel, res):
                        ridge_res.setdefault((L, lam, col), {})[ri] = x
            del keys, keysn
        del S2

    # ------------------------------------------------------------------ tables
    def idx_of(cls):
        if cls == 'reach_task_id':
            return [i for i, r in enumerate(all_rows) if r['role'] == 'task_id']
        if cls == 'reach_delegator':
            return [i for i, r in enumerate(all_rows) if r['cls'] == 'reach' and r['role'] == 'delegator']
        return [i for i, r in enumerate(all_rows) if r['cls'] == cls]

    tables = {}
    for (arm, col, variant), res in results.items():
        for cls in CLASSES + ('reach_task_id', 'reach_delegator'):
            ii = idx_of(cls)
            tables[f'{arm}|{col}|{variant}|{cls}'] = summarize([all_rows[i] for i in ii], [res[i] for i in ii])
    for (arm, col, variant), res in results.items():  # split: demo value already equals the truth (copy) or not
        for cls in CLASSES:
            for cp in (True, False):
                ii = [i for i in idx_of(cls) if all_rows[i]['copy'] == cp]
                tables[f'{arm}|{col}|{variant}|{cls}|copy={cp}'] = summarize([all_rows[i] for i in ii], [res[i] for i in ii])
    for (L, lam, col), d in ridge_res.items():
        for cls in CLASSES:
            ii = [i for i in idx_of(cls) if i in d]
            tables[f'ridge_{L}_lam{lam}|{col}|teacher|{cls}'] = summarize([all_rows[i] for i in ii], [d[i] for i in ii])
    cheat_tab = {}
    for cls in CLASSES:
        c = [all_rows[i]['cheat'] for i in idx_of(cls)]
        c = [x for x in c if x is not None]
        cheat_tab[cls] = {'n': len(c), 'hit1': float(np.mean(c)) if c else None}

    tests = {}
    for col in COLS:
        for variant in VARIANTS:
            for L in LAYERS:
                for cls in ('nomark', 'interf', 'reach', 'suppl_place', 'aligned_marked'):
                    ii = idx_of(cls)
                    sub = [all_rows[i] for i in ii]
                    a_res = [results[(L, col, variant)][i] for i in ii]
                    b_res = [results[('surface', col, variant)][i] for i in ii]
                    for metric in ('rr', 'hit64'):
                        tests[f'{L}|{col}|{variant}|{cls}|{metric}'] = paired(
                            sub, [{metric: float(x[metric])} for x in a_res], [{metric: float(x[metric])} for x in b_res], metric)

    for L in LAYERS:  # split tests (report only, not the frozen decision)
        for cls in ('nomark', 'interf'):
            for cp in (True, False):
                ii = [i for i in idx_of(cls) if all_rows[i]['copy'] == cp]
                sub = [all_rows[i] for i in ii]
                a_res = [{'rr': results[(L, 'nobook', 'teacher')][i]['rr']} for i in ii]
                b_res = [{'rr': results[('surface', 'nobook', 'teacher')][i]['rr']} for i in ii]
                tests[f'{L}|nobook|teacher|{cls}|copy={cp}|rr'] = paired(sub, a_res, b_res, 'rr')
    decision = {}
    for col in COLS:
        for variant in VARIANTS:
            for L in LAYERS:
                nm = tests[f'{L}|{col}|{variant}|nomark|rr']
                it = tests[f'{L}|{col}|{variant}|interf|rr']
                decision[f'{L}|{col}|{variant}'] = {
                    'beats_nomark': nm.get('beats', False) if nm.get('n_slots') else None,
                    'beats_interf': it.get('beats', False) if it.get('n_slots') else None,
                    'survives_strict': bool(nm.get('beats') and it.get('beats')),
                    'survives_weak': bool(nm.get('beats') or it.get('beats'))}
    prim = {L: decision[f'{L}|nobook|teacher'] for L in LAYERS}
    elimination = {'primary': 'nobook|teacher|rr',
                   'surviving_layers_strict': [L for L in LAYERS if prim[L]['survives_strict']],
                   'surviving_layers_weak': [L for L in LAYERS if prim[L]['survives_weak']]}
    elimination['triggers_strict'] = not elimination['surviving_layers_strict']
    elimination['triggers_weak'] = not elimination['surviving_layers_weak']

    # tau recommendation for each layer on nomark + interf (primary column)
    tau_tab = {}
    for L in ARMS:
        ii = idx_of('nomark') + idx_of('interf')
        res = results[(L, 'nobook', 'teacher')]
        tau_tab[L] = {f'K{K}_tau{tau}': float(np.mean([res[i][f'mass{K}_{tau}'] for i in ii])) if ii else None
                      for K in KS for tau in TAUS}

    # ------------------------------------------------------------------ write
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'rows.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        head = ['seed', 'task_id', 't_T', 'goal', 'way', 'way_tick', 'act', 'slot', 'part', 'role', 'truth', 'cls',
                'marker', 'copy', 'prefix_missing', 'target_present', 'cheat_correct']
        for arm in ARMS:
            head += [f'{arm}_rank', f'{arm}_top1', f'{arm}_selfref']
        head += ['surface_rank_noprefix'] + [f'{L}_rank_noprefix' for L in LAYERS] + [f'{L}_rank_book' for L in LAYERS] + ['surface_rank_book']
        w.writerow(head)
        for i, r in enumerate(all_rows):
            line = [r['seed'], r['task_id'], r['t_T'], r['goal'], r['way'], r['way_tick'], r['act'], r['slot'], r['part'],
                    r['role'], r['truth'], r['cls'], r['marker'], r['copy'], r['prefix_missing'], r['target'] is not None, r['cheat']]
            for arm in ARMS:
                x = results[(arm, 'nobook', 'teacher')][i]
                line += [x['rank'], x['top1'], x['selfref']]
            line += [results[('surface', 'nobook', 'noprefix')][i]['rank']]
            line += [results[(L, 'nobook', 'noprefix')][i]['rank'] for L in LAYERS]
            line += [results[(L, 'book', 'teacher')][i]['rank'] for L in LAYERS]
            line += [results[('surface', 'book', 'teacher')][i]['rank']]
            w.writerow(line)
    out = {'seeds': seeds, 'n_rows': len(all_rows), 'class_counts': dict(Counter(r['cls'] for r in all_rows)),
           'role_counts': dict(Counter(r['role'] for r in all_rows)),
           'clusters_per_class': {c: len({(r['seed'], r['task_id']) for r in all_rows if r['cls'] == c}) for c in CLASSES},
           'info': {str(k): v for k, v in info.items()}, 'tables': tables, 'cheat': cheat_tab, 'tests': tests,
           'decision': decision, 'elimination': elimination, 'tau': tau_tab,
           'wall_s': time.time() - t0}
    (OUT / 'results.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print(json.dumps(elimination), f'{time.time() - t0:.0f}s')
    try:
        import psutil
        mi = psutil.Process().memory_info(); print('peak_wset_MB', mi.peak_wset // 2**20, 'peak_private_MB', mi.peak_pagefile // 2**20)
    except Exception:
        pass


if __name__ == '__main__':
    main()
