"""R006: the loop smoke with D1 demonstrations on (period 30), after the 12-25 fix branch (ledger 25-30). Not a capability
verdict. For each tick: what was offered (every candidate's bytes, source, value), what was chosen,
what she emitted; the world ledger records what the world accepted and what came back. Analysis
(r005_links.py) reports each link: in pool -> valued -> chosen -> issued -> accepted -> verdict
delivered -> later choices changed. Inherited trunk, ways, chain credit, notes;
argv: out ticks seed d1(on|off). Consequences off. Run from a git-archive export, never the working tree."""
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
ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 300
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
d1_on = (sys.argv[4] if len(sys.argv) > 4 else 'on') == 'on'
switches = {'d1_demo': d1_on}
d1_params = {'base_period_ticks': 30}
out.mkdir(parents=True, exist_ok=True)
body = MengLiN(seed=seed, ways=True, credit=True, k=1, max_output=48, notes=True)
log = (out / 'ticks.jsonl').open('w', encoding='utf-8')


def on_tick(t, obs, raw, act, wall):
    c = body.chosen_from[-1] if body.chosen_from else {}
    row = {'tick': t, 'wall_s': round(wall, 3), 'source': c.get('source'), 'strict': c.get('strict'),
           'explored': c.get('explored'), 'pool': getattr(body, 'last_pool', None),
           'internal': body.internal_act.decode('utf-8', 'replace'),
           'out': (raw or b'').decode('utf-8', 'replace'), 'obs_tail': obs[-400:].decode('utf-8', 'replace') if obs else '',
           'unattributed': dict(body.unattributed), 'settled_n': len(body.settled)}
    log.write(json.dumps(row, ensure_ascii=False, default=str) + '\n'); log.flush()


torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
summary = live(body, out / 'world', ticks=ticks, seed=seed, log_every=25, on_tick=on_tick,
               switches=switches, d1_params=d1_params)
summary.update({'wall_s': time.perf_counter() - t0, 'peak_gpu_mb': torch.cuda.max_memory_allocated() / 2**20,
                'notes_cost': body.notes.cost, 'ways_uses': len(body.ways.uses),
                'ways_defs': sorted(n for n in body.ways.defs if n.startswith('way.')), 'switches': switches, 'd1_params': d1_params})
(out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
