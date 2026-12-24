"""P6: a short real A2 life with notes (spec 22.19 construction record 1). Mechanism smoke, not a
capability verdict: does a life with notes run, are hold/merge chosen at all, do settlements
happen and what do they measure, what does a tick cost now (chunk 512).

Inherited trunk, ways, chain credit, notes; seed 7; <= 60 ticks, <= 20 min GPU; writes only
under the given out directory. Every tick appended to ticks.jsonl as it happens. Run from a
git-archive export, never the working tree.
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mengli_n.a2_life import live  # noqa: E402
from mengli_n.body import MengLiN  # noqa: E402

out = Path(sys.argv[1])
ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 40
out.mkdir(parents=True, exist_ok=True)
body = MengLiN(seed=7, ways=True, credit=True, k=1, max_output=48, notes=True)
log = (out / 'ticks.jsonl').open('w', encoding='utf-8')
seen = {'history': 0}


def on_tick(t, obs, raw, act, wall):
    c = body.chosen_from[-1] if body.chosen_from else {}
    new = body.notes.history[seen['history']:]
    seen['history'] = len(body.notes.history)
    row = {'tick': t, 'wall_s': round(wall, 3), 'source': c.get('source'), 'pool': c.get('pool'),
           'sources': c.get('sources'), 'note': c.get('note'), 'internal': body.internal_act.decode('utf-8', 'replace'),
           'out': (raw or b'').decode('utf-8', 'replace')[:60], 'note_events': new,
           'live_slots': int(body.body.coevolution.valid.sum())}
    log.write(json.dumps(row, ensure_ascii=False, default=str) + '\n'); log.flush()


torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
summary = live(body, out / 'world', ticks=ticks, seed=7, log_every=10, on_tick=on_tick)
summary.update({'wall_s': time.perf_counter() - t0, 'peak_gpu_mb': torch.cuda.max_memory_allocated() / 2**20,
                'notes_cost': body.notes.cost, 'settled': [{'id': r['id'], 'gain': r['gain'], 'origin': r['origin']}
                                                          for r in body.notes.records.values() if r['gain'] is not None]})
(out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
