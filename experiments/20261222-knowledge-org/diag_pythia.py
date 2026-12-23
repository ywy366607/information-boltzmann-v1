"""Why did pythia-160m stay at 0 on weekday +1?  Separates three causes:
bug (train-item accuracy stays low, or batched decoding differs from one-by-one),
memorizing (train items high, held-out low), and presentation (held-out depends on how the question is
worded relative to what the model already knows).  Usage: python diag_pythia.py OUT_JSON"""
import json
import random
import sys

import torch

from learner import Body
from world import NAMED

D = NAMED['weekday']
WORDS = {1: 'one', 2: 'two', 3: 'three', 4: 'four'}


def opaque(x, s):
    return f"Dial dabeke: {', '.join(D)}.\nQ: dabeke {D[x]} {s}?\nA:"


def natural(x, s):
    return f"Q: What day is {WORDS[s]} day{'s' if s > 1 else ''} after {D[x]}?\nA:"


def truth(x, s, c):
    return D[(x + c * s) % 7]


def acc(body, fmt, qs, c, one_by_one=False):
    prompts = [fmt(x, s) for x, s in qs]
    said = [body.answer([p])[0] for p in prompts] if one_by_one else body.answer(prompts)
    ok = [a.strip().split('\n')[0].strip().rstrip('.') == truth(x, s, c) for (x, s), a in zip(qs, said)]
    return round(sum(ok) / len(qs), 3), said[:3]


out = {}
qs = [(x, s) for s in range(1, 5) for x in range(7)]
r = random.Random(0)
multi = [q for q in qs if q[1] > 1]
r.shuffle(multi)
held = sorted(multi[:7])
train = [q for q in qs if q not in held]
for c in (1, 3):
    for name, fmt in (('opaque', opaque), ('natural', natural)):
        torch.manual_seed(0)
        body = Body('pythia-160m', seed=0)
        rec = {'zero_shot_all': acc(body, fmt, qs, c)}
        rec['batched_vs_single_train'] = (acc(body, fmt, train[:8], c)[0], acc(body, fmt, train[:8], c, True)[0])
        curve = []
        for step in range(1, 201):
            units = [fmt(*q) + ' ' + truth(*q, c) + '\n' for q in (r.choice(train) for _ in range(16))]
            body.train_step(units, 1e-4)
            if step in (10, 25, 50, 100, 200):
                curve.append({'step': step, 'train': acc(body, fmt, train, c)[0], 'held': acc(body, fmt, held, c)})
                print(c, name, curve[-1], flush=True)
        rec['curve'] = curve
        rec['batched_vs_single_held'] = (acc(body, fmt, held, c)[0], acc(body, fmt, held, c, True)[0])
        out[f'add{c}-{name}'] = rec
        print(c, name, rec['zero_shot_all'], rec['batched_vs_single_train'], rec['batched_vs_single_held'], flush=True)
        del body
        torch.cuda.empty_cache()
json.dump(out, open(sys.argv[1], 'w'), indent=1, ensure_ascii=False)
