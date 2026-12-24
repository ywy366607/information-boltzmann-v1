"""P1b: in the real (G15/G16-fixed) A2 world with the background book, cross-entropy only, does she
learn to open her turn with an action, and does a self-name cue help?

The body stays silent (outputs nothing) so the stream is the world's alone. Every 30 ticks, at her
turn, for each cue (heard without gradient before speaking): P(first byte starts the arrow) and the
membrane-parser status of 8 temperature-1 samples, with two sample texts kept.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, 'E:/mengli-runs/mengli_n')
sys.path.insert(0, 'E:/mengli-runs/mengli_n/probes')
from mengli_n.a2_life import make_world, parse_action  # noqa: E402
from mengli_n.body import MengLiN  # noqa: E402
from val import validation_bytes  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
TICKS = int(sys.argv[2]) if len(sys.argv) > 2 else 300
CUES = ['', '【body】', 'body', '\n']
ledger, membrane, world = make_world(out / 'world', seed=7)
body = MengLiN(seed=13)
body.max_output = 48
arrow = '→'.encode()[0]
lm = sys.modules['min_lm_loader']
val = validation_bytes()


def held_nll():
    m = lm.MinimalLM.__new__(lm.MinimalLM)
    m.body, m.table, m.recurrent, m.device, m.max_chunk = body.body, body.table, body.state, body.device, 512
    saved = body._branch()
    try:
        body.stream.reset(); body.stream.observation_length = 1 << 20
        return m.score_bytes(val, chunk_size=128)['mean_nll']
    finally:
        body._return(saved)


rows, nll0, read = [], held_nll(), 0
print('held-out nll before', round(nll0, 4), flush=True)
for t in range(TICKS):
    events = world.events(t)
    obs, deferred = membrane.compose(t, events, world.fill)
    held = {id(e) for e in deferred}
    world.on_delivered(t, [e for e in events if id(e) not in held])
    world.defer(deferred)
    body.tick = t
    body._learn(obs)
    read += len(obs)
    if t % 30 == 29 or t == TICKS - 1:
        base = body._branch()
        row = {'tick': t}
        for cue in CUES:
            body._return(body._copy(base))
            body._hear(cue.encode())
            turn = body._branch()
            with torch.no_grad():
                logits, _ = body._run(b'\x00')
                p = float(torch.softmax(logits[-1].float(), -1)[arrow])
            stats, texts = Counter(), []
            for k in range(8):
                body._return(body._copy(turn))
                body.tick = 700000 + t * 10 + k
                s, _ = body._speak(draw=k)
                stats[parse_action(s).status] += 1
                if k < 2:
                    texts.append(s.decode('utf-8', 'replace'))
            row[repr(cue)] = {'p_arrow': p, 'statuses': dict(stats), 'samples': texts}
        body._return(base)
        rows.append(row)
        print(t, read, {c: (f"{row[repr(c)]['p_arrow']:.2e}", row[repr(c)]['statuses']) for c in CUES}, flush=True)
    membrane.submit(t, b'')
nll1 = held_nll()
print('held-out nll after', round(nll1, 4), flush=True)
(out / 'p1b.json').write_text(json.dumps(dict(ticks=TICKS, bytes_read=read, held_nll_before=nll0,
                                               held_nll_after=nll1, rows=rows), ensure_ascii=False, indent=1),
                              encoding='utf-8')
