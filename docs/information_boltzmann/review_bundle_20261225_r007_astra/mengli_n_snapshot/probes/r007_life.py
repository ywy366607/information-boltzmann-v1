"""R007 long life and its forks (design 7.3 / 8). One A2 life from the 16351 snapshot on pin v2.1
with D1 demonstrations and the g1 roster, common content addressing (fill.v1), chain credit,
notes, exploration and the compute exchange rate in her `choose` definition. Arms:
  main   - everything learns;
  b0     - inheritance arm: no parameter learning (trunk, value readout, relation all at lr 0) and
           no new definitions (form and note.hold revoked), the same world: what she can do with
           what she was born with;
  fork   - continue a checkpoint of a parent life (--parent, --point) with one recorded world
           intervention (--intervene JSON) and/or a body change (--freeze-relation).
Per tick: choices.jsonl and timing.jsonl (runner), ticks.jsonl (pool, chosen, settled costs).
Run from a git-archive export, never the working tree."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mengli_n.a2_life import fork, live  # noqa: E402
from mengli_n.body import MengLiN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--ticks', type=int, default=2000)
ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--arm', choices=['main', 'b0', 'fork'], default='main')
ap.add_argument('--key-layer', default='l28_in')
ap.add_argument('--tau', type=float, default=0.1)
ap.add_argument('--explore', type=float, default=0.1)
ap.add_argument('--cost-share', type=float, default=0.1)
ap.add_argument('--checkpoint-every', type=int, default=250)
ap.add_argument('--parent'), ap.add_argument('--point')
ap.add_argument('--intervene', help='JSON world intervention recorded at the fork tick')
ap.add_argument('--freeze-relation', action='store_true', help='fork: the addressing relation stops learning')
ap.add_argument('--no-abort', action='store_true')
a = ap.parse_args()

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
switches = {'d1_demo': True, 'roster_g1': True}
body = MengLiN(seed=a.seed, ways=True, credit=True, k=1, max_output=48, notes=True, silence=True,
               explore=a.explore, cost_share=a.cost_share, key_layer=a.key_layer, tau=a.tau)


def freeze(groups):
    for opt in groups:
        for g in opt.param_groups:
            g['lr'] = 0.0


resume = None
if a.arm == 'b0':
    freeze([body.opt, body.vopt, body.index.opt])
    for name in ('form', 'note.hold'):
        body.ways.revoke(name, body.ways.head(name))
if a.arm == 'fork':
    fork(Path(a.parent) / 'world', Path(a.point), out / 'world')
    resume = Path(a.point)
log = (out / 'ticks.jsonl').open('a', encoding='utf-8')


def on_tick(t, obs, raw, act, wall):
    c = body.chosen_from[-1] if body.chosen_from else {}
    row = {'tick': t, 'wall_s': round(wall, 3), 'source': c.get('source'), 'explored': c.get('explored'),
           'cost_s': c.get('cost_s'), 'pool': getattr(body, 'last_pool', None),
           'internal': body.internal_act.decode('utf-8', 'replace'),
           'out': (raw or b'').decode('utf-8', 'replace'), 'settled': body.settled_costs,
           'verdicts': getattr(body, 'last_verdicts', 0), 'index_cost': dict(body.index.cost),
           'ring': min(body.index.count, body.index.capacity), 'store': len(body.index.store)}
    log.write(json.dumps(row, ensure_ascii=False, default=str) + '\n'); log.flush()


if a.arm == 'fork' and a.freeze_relation:
    _restore = body.restore

    def restore_then_freeze(path):  # the checkpoint's optimizer state is loaded first, then frozen
        _restore(path)
        freeze([body.index.opt])
    body.restore = restore_then_freeze
torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
summary = live(body, out / 'world', ticks=a.ticks, seed=a.seed, log_every=25, on_tick=on_tick,
               switches=switches, resume_from=resume,
               intervene=json.loads(a.intervene) if a.intervene else None,
               checkpoint_every=a.checkpoint_every, checkpoint_dir=out / 'checkpoints',
               abort=None if a.no_abort else {})
summary.update({'args': vars(a), 'wall_s': time.perf_counter() - t0,
                'peak_gpu_mb': torch.cuda.max_memory_allocated() / 2**20, 'notes_cost': body.notes.cost,
                'index_cost': body.index.cost, 'ways_cost': dict(body.ways.cost),
                'ways_defs': sorted(n for n in body.ways.defs if n.startswith('way.'))})
(out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
print(json.dumps({k: summary[k] for k in ('ticks', 'aborted', 'statuses', 'wall_s', 'peak_gpu_mb')}, default=str))
