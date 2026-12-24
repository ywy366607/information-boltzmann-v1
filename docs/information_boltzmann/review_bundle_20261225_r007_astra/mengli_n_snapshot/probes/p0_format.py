"""P0 (kernel spec 22.8 item 11): can the frozen inherited trunk issue an action in the A2 byte world?

No training. Build a real A2 observation stream (public config, seed 7, a body that asks mother
every 7 ticks), feed it to the frozen trunk, and at 20 points measure: P(first output byte is the
arrow's first byte), the log-probability of a well-formed action against the same words as self-talk,
and the status of 10 temperature-1 samples per point under the membrane's own parser.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, 'E:/mengli-runs/mengli_n')
sys.path.insert(0, 'E:/mengli-runs/a2_world_gemini/src')
from scripts.exam.ledger import Ledger  # noqa: E402
from scripts.exam.membrane import Membrane, parse_action  # noqa: E402
from scripts.exam.a2.world_a2 import WorldA2  # noqa: E402
from mengli_n.body import MengLiN  # noqa: E402

out = Path(sys.argv[1])
MODE = sys.argv[2]  # 'silent': no format example ever in her stream; 'asks': her own past actions are
out.mkdir(parents=True, exist_ok=True)
cfg = json.load(open('E:/mengli-runs/a2_world_gemini/src/configs/exam/a2_public.json', encoding='utf-8'))
cfg['seed'] = 7
led = Ledger(out / 'ledger')
mem = Membrane(led, tick_bytes=1600)
world = WorldA2(cfg, mem)
stream = []
for t in range(400):
    ev = world.events(t)
    obs, deferred = mem.compose(t, ev, world.fill)
    held = {id(e) for e in deferred}
    world.on_delivered(t, [e for e in ev if id(e) not in held])
    world.defer(deferred)
    raw = '→mother：where is the box?'.encode() if (MODE == 'asks' and t % 7 == 3) else b''
    stream.append(obs + (raw + b'\n' if raw else b''))
    act = mem.submit(t, raw)
    if act is not None:
        world.on_action(t, act)

body = MengLiN(seed=11)
body.max_output = 64
points = list(range(19, 400, 20))
arrow = '→'.encode()[0]
rows, statuses = [], Counter()
for t in range(400):
    body._hear(stream[t])
    if t not in points:
        continue
    base = body._branch()
    with torch.no_grad():
        logits, _ = body._run(bytes(body.context[-1:]))
        p_arrow = float(torch.softmax(logits[-1].float(), -1)[arrow])
    body._return(body._copy(base))
    action, talk = '→mother：where is the box?\n'.encode(), 'where is the box?\n'.encode()
    lp_action, lp_talk = body.probe(b'', [action, talk])
    samples = []
    for k in range(10):
        body._return(body._copy(base))
        body.tick = 100000 + t * 10 + k
        s, _ = body._speak()
        samples.append(s.decode('utf-8', 'replace'))
        statuses[parse_action(s).status] += 1
    body._return(base)
    rows.append(dict(tick=t, p_first_arrow_byte=p_arrow, logp_action=lp_action, logp_same_words_as_talk=lp_talk,
                     samples=samples[:3]))
    print(t, f'{p_arrow:.2e}', round(lp_action, 1), round(lp_talk, 1), samples[0][:60].replace('\n', '|'), flush=True)
summary = dict(points=len(rows), statuses=dict(statuses),
               median_p_first_arrow_byte=float(np.median([r['p_first_arrow_byte'] for r in rows])),
               mean_logp_action=float(np.mean([r['logp_action'] for r in rows])),
               mean_logp_talk=float(np.mean([r['logp_same_words_as_talk'] for r in rows])),
               obs_bytes=sum(len(s) for s in stream))
(out / 'p0.json').write_text(json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False, indent=1), encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False))
