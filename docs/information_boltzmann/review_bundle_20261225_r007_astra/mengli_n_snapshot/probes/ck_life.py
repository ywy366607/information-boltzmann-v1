"""Run one life of the C_k experiment from a frozen plan (GPU; within the 12-20 budget).

    python probes/ck_life.py PLAN.json LIFE_NAME

``PLAN.json`` (written once G25 lands, before the main run, from the world's own
``family_order`` and design notes; see the ledger entry of 12-22):

    {"world_src": pinned export of the Gemini tree, "book": 1400, "tick_bytes": 1600,
     "probe_every": 25, "threshold": 0.9, "cap": 200, "body": {MengLiN kwargs},
     "sources": {"shared": {"module": ..., "seed": ..., "kw": {...}}, "private": {...}},
     "lives": {"s1_shared": {"seed": 1, "world": "shared", "families": [...], "moduli": [...],
                              "novel": [...], "fork_at": 1},
               "s1_private": {...},
               "s1_cut": {"seed": 1, "world": "cut", "parent": "s1_shared",
                          "families": [...], "moduli": [...], "novel": [...]}}}

A cut life forks its parent at the start of segment ``CUT_SEG`` and lives the cut family's own
private version (same id: same labels, dial and material form, only the rule differs; world review
W10) for exactly the ticks the parent lived on the cut family, then the
parent's remaining families in mastery mode. Every life ends with a retention readout (all
mastery segments probed again on copies). Output: ``<out>/life.json`` for ``ck_analyze``.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PLAN = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')) if __name__ == '__main__' else None
if PLAN is not None:
    os.environ['MENGLI_WORLD_SRC'] = PLAN['world_src']

from mengli_n import family_life as fl  # noqa: E402
from probes.ck_analyze import CUT_SEG  # noqa: E402

RUNS = ROOT / 'runs' / 'ck'


def source(plan: dict, name: str):
    s = plan['sources'][name]
    if s.get('kind') == 'g25':  # {"kind": "g25", "seed", "mode", "num_families", "derivation_ratio", "derivation_style"}
        return fl.G25Source(**{k: v for k, v in s.items() if k != 'kind'})
    return fl.WorldSpecSource(s['module'], s['seed'], **s.get('kw', {}))


def schedule(plan: dict, families: list[str]) -> list[dict]:
    return fl.segments(families, 'measured', plan['cap'])  # fixed length: measurement never steers her life


def run(plan: dict, name: str, body=None) -> dict:
    spec = plan['lives'][name]
    out = RUNS / name
    if out.exists():  # a rerun under the same name would continue the old ledger
        raise FileExistsError(out)
    if body is None:
        from mengli_n.body import MengLiN
        body = MengLiN(seed=spec['seed'], **plan['body'])
    kw = dict(book=plan['book'], tick_bytes=plan['tick_bytes'], probe_every=plan['probe_every'],
              threshold=plan['threshold'], ticks=10 ** 9, log_every=25)
    if spec['world'] == 'cut':
        parent = RUNS / spec['parent']
        point = parent / 'checkpoints' / f'seg{CUT_SEG}'
        plife = json.loads((parent / 'life.json').read_text(encoding='utf-8'))
        meta = json.loads((point / 'meta.json').read_text(encoding='utf-8'))
        cut_row = plife['costs'][CUT_SEG]
        if plife['costs'][:CUT_SEG] != meta['costs'] or cut_row['start'] != meta['next_tick']:
            raise RuntimeError('parent life.json does not belong to this fork point')
        lived = cut_row['lived']  # matched exposure: every tick the parent lived on the cut family
        sched = schedule(plan, spec['families'])
        sub = spec.get('substitute', sched[CUT_SEG]['family'])  # default and frozen choice: the same id
        sched[CUT_SEG] = {'family': sub, 'mode': 'fixed', 'ticks': lived, 'source': 'private'}
        fl.fork(parent, point, out)
        sources = {'main': source(plan, 'shared'), 'private': source(plan, 'private')}
        r = fl.live(body, out, sources, sched, resume_from=point, **kw)
    else:
        sources = {'main': source(plan, spec['world'])}
        sched = schedule(plan, spec['families'])
        r = fl.live(body, out, sources, sched, checkpoint_at_segments=(spec.get('fork_at', CUT_SEG),), **kw)
    world = fl.FamilyWorld(sources, sched, book=plan['book'])
    world.seg, world.asked = len(sched), r['asked_keys']
    ret = fl.retention(body, world)
    life = {}
    if spec.get('diagnose'):  # calibration only: recall on items she read (does reading reach answering at all?)
        life['recall'] = [recall(body, world.src(seg), world.schedule[seg]['family']) for seg in range(len(sched))
                          if world.schedule[seg]['mode'] != 'fixed']
    life = {**life, 'name': name, 'seed': spec['seed'], 'world': spec['world'], 'cap': plan['cap'],
            'moduli': spec['moduli'], 'novel': spec['novel'], 'costs': r['costs'], 'retention': ret,
            'wall_mean_s': r['wall_mean_s'], 'next_tick': r['next_tick']}
    (out / 'life.json').write_text(json.dumps(life, indent=1), encoding='utf-8')
    return life


def recall(body, src, family, n: int = 24) -> dict:
    """Her answers on copies to the first ``n`` training questions (items the material shows),
    compared with the world's own answer. A diagnostic, never part of a verdict."""
    core = __import__('importlib').import_module('worlds.core')
    qs = src.practice(family)[:n]
    mine = [core.extract_graded_answer(fl.greedy_answer(body, fl.probe_bytes(body, b'Q: ' + q + b'\nA:'))) for q in qs]
    right = sum(m == core.extract_graded_answer(src.answer(family, q)) for m, q in zip(mine, qs))
    return {'family': family, 'n': len(qs), 'right': right, 'acc': right / max(1, len(qs)), 'distinct': len(set(mine))}


if __name__ == '__main__':
    print(json.dumps(run(PLAN, sys.argv[2]), indent=1, ensure_ascii=False)[:4000])
