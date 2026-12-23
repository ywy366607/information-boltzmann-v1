"""Calibration gate: can a fixed pretrained body learn single families cold (each from the base model)?
Not a verdict run. Usage: python calibrate.py MODEL OUT_DIR"""
import json
import sys
from pathlib import Path

from learner import Body, Rules, live
from world import Rule, make_family

name, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=False)
fams = [
    ('weekday', 7, Rule('add', 1)),
    ('weekday', 7, Rule('add', 3)),
    ('nonce', 7, Rule('add', 3)),
    ('nonce', 10, Rule('mul', 3)),
    ('nonce', 10, Rule('muladd', 3, 1)),
]
rows = []
for derive in (False, True):
    for i, (dk, n, r) in enumerate(fams):
        fam = make_family(99, f'cal{i}-{dk}-{r.kind}{r.c}', dk, n, r)
        body = Body(name, seed=0)
        log = open(out / 'log.txt', 'a', encoding='utf-8')
        row = live(body, [fam], Rules(cap=300, derive=derive), seed=0, log=lambda m: (print(m, flush=True), log.write(m + '\n')))[0]
        row['derive'] = derive
        rows.append(row)
        del body
        import torch; torch.cuda.empty_cache()
(out / 'calibration.json').write_text(json.dumps(rows, indent=1))
for r in rows:
    print(r['fid'], 'derive' if r['derive'] else 'direct', 'steps', r['steps'], 'censored', r['censored'])
