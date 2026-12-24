"""P1 (kernel spec 22.8 item 11): does reading demonstrations teach the trunk to speak in the format?

Cross-entropy only, no credit, no choice. A synthetic stream (hypothesis test only, never an exam
score) mixes LAMBADA prose with action demonstrations in the two forms G16-2 asks the A2 world to
show: bystanders ``Dana→Finn：bring jar`` and the caregiver's ``You can say: →Dana：bring jar``.
Every 20 ticks, at the end of an observation (her turn), measure:
  * P(her first byte starts the arrow), and the log-probability of an unseen well-formed action;
  * the status of 10 temperature-1 samples under the membrane parser.
Held-out NLL (first 16 KiB of LAMBADA validation, disjoint from the prose used here) before/after.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, 'E:/mengli-runs/mengli_n')
sys.path.insert(0, 'E:/mengli-runs/mengli_n/probes')
sys.path.insert(0, 'E:/mengli-runs/a2_world_gemini/src')
from scripts.exam.membrane import parse_action  # noqa: E402
from val import validation_bytes  # noqa: E402
from mengli_n.body import MengLiN  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
TICKS = int(sys.argv[2]) if len(sys.argv) > 2 else 200
NAMES = ['Eli', 'Dana', 'Mira', 'Ada', 'Ben', 'Finn', 'Gus', 'Cora', 'Hugo', 'Iris']
ITEMS = ['book', 'lantern', 'jar', 'key', 'permit', 'cup', 'coin', 'box', 'map', 'bell', 'note']
VERBS = ['give', 'bring', 'lend', 'tell', 'where', 'open']
HELD = ('Iris', 'Hugo', 'bell')  # never in demonstrations: the unseen probe action uses them

rng = random.Random(5)
table = pq.read_table('D:/information-boltzmann-v1/data/cgb_eval_lambada/validation.parquet')
col = [c for c in table.column_names if table.schema.field(c).type == 'string'][0]
prose = [s.strip() for s in table.column(col).to_pylist()]
skip = len(validation_bytes())
offset, acc = 0, 0
while acc < skip:  # start after the held-out 16 KiB
    acc += len(prose[offset].encode()) + 1
    offset += 1
prose = prose[offset:]


def demo() -> str:
    a, b = rng.sample([n for n in NAMES if n not in HELD], 2)
    v, i = rng.choice(VERBS), rng.choice([x for x in ITEMS if x not in HELD])
    if rng.random() < 0.5:
        return f'【旁观】{a}→{b}：{v} {i}\n【{b}】Yes.\n'
    return f'【mother】You can say: →{b}：{v} {i}\n'


def tick_obs(t: int) -> bytes:
    parts = [demo() for _ in range(rng.randint(1, 3))]
    parts.insert(rng.randint(0, len(parts)), prose[t % len(prose)][:400] + '\n')
    return ''.join(parts).encode('utf-8')


body = MengLiN(seed=3)
body.max_output = 48
val = validation_bytes()
lm = sys.modules['min_lm_loader']


def held_nll() -> float:
    m = lm.MinimalLM.__new__(lm.MinimalLM)
    m.body, m.table, m.recurrent, m.device, m.max_chunk = body.body, body.table, body.state, body.device, 512
    saved = body._branch()
    try:
        body.stream.reset(); body.stream.observation_length = 1 << 20
        return m.score_bytes(val, chunk_size=128)['mean_nll']
    finally:
        body._return(saved)


arrow = '→'.encode()[0]
unseen = '→Iris：give bell\n'.encode()
rows, nll0 = [], held_nll()
print('held-out nll before', round(nll0, 4), flush=True)
for t in range(TICKS):
    obs = tick_obs(t)
    if t % 20 == 0 or t == TICKS - 1:
        base = body._branch()
        body._hear(obs)  # measure at her turn, after this tick's observation, before learning it
        turn = body._branch()
        with torch.no_grad():
            logits, _ = body._run(bytes(body.context[-1:]))
            p_arrow = float(torch.softmax(logits[-1].float(), -1)[arrow])
        lp = body.probe(b'', [unseen])[0]
        statuses = Counter()
        for k in range(10):
            body._return(body._copy(turn))
            body.tick = 500000 + t * 10 + k
            statuses[parse_action(body._speak()[0]).status] += 1
        body._return(base)
        rows.append(dict(tick=t, p_first_arrow_byte=p_arrow, logp_unseen_action=lp, statuses=dict(statuses)))
        print(t, f'{p_arrow:.3e}', round(lp, 2), dict(statuses), flush=True)
    body.tick = t
    body._learn(obs)
nll1 = held_nll()
print('held-out nll after', round(nll1, 4), flush=True)
(out / 'p1.json').write_text(json.dumps(dict(ticks=TICKS, held_nll_before=nll0, held_nll_after=nll1, rows=rows),
                                        ensure_ascii=False, indent=1), encoding='utf-8')
