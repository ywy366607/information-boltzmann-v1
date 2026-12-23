"""Cross-family re-entry on a pretrained body (pythia-160m), world side only (experiment, expires 2027-01-31).

Families on the weekday dial, each a fixed shift: A = +2 (tag dabeke), B = +3 (tag lomira),
C = A then B = +5 (tag sifute). Answers are written as derivation chains, one hop per step:
  A, B:          Monday -dabeke-> Wednesday -dabeke-> Friday
  C own steps:   Monday -sifute-> Saturday -sifute-> Thursday
  C routed:      Monday -dabeke-> Wednesday -lomira-> Saturday -dabeke-> Monday -lomira-> Thursday
Arms (body, learning rule, loss, lr, batch identical; only what the world shows differs):
  cold    base model learns C (own steps)
  order   base -> A (150 steps) -> B (150) -> C (own steps)       [curriculum order only]
  routed  base -> A (150) -> B (150) -> C (routed through A and B) [presentation routes old products in]
No review of A or B during C in any arm.

Written before running (12-22 night):
  H1 (re-entry): median steps for C to reach held-out >= 6/7 at two consecutive probes:
      routed <= 0.6 x cold. Order-only is the control for "having learned A and B at all".
  H2 (#95 mutual maintenance): after C, mean held-out accuracy on A and B is higher in routed than
      in order (difference >= 2/7 on average over seeds).
  Pass: both hold in median over 3 seeds. Fail: routed >= 0.9 x cold, or maintenance difference <= 0.
  Anything between: no conclusion, report the numbers.
  Budget: <= 1 GPU hour, writes only E:/mengli-runs/knowledge_org/routed_*.json.
v1 graded routed answers with max_new=48 although 4-step routed chains need 49 tokens, so the routed
arm could never exceed 5/7 (two held-out items are 4-step); v1 is void for that arm. v2 decodes 64.
Usage: python routed.py OUT_JSON
"""
import copy
import json
import random
import sys
import time

import torch

from learner import Body
from world import NAMED

D = NAMED['weekday']
TAGS = {'A': ('dabeke', 2), 'B': ('lomira', 3), 'C': ('sifute', 5)}
DIAL = f"Dial: {', '.join(D)}."
CAP, PROBE = 200, 10


def prompt(fam, x, s):
    return f"{DIAL}\nQ: {TAGS[fam][0]} {D[x]} {s}?\nA:"


def answer(fam, x, s, routed=False):
    out, cur = [D[x]], x
    for _ in range(s):
        hops = [('A', 2), ('B', 3)] if routed else [(fam, TAGS[fam][1])]
        for f, c in hops:
            cur = (cur + c) % 7
            out.append(f'-{TAGS[f][0]}-> {D[cur]}')
    return ' ' + ' '.join(out)


def truth(fam, x, s):
    return D[(x + TAGS[fam][1] * s) % 7]


def split(fam):
    qs = [(x, s) for s in range(1, 5) for x in range(7)]
    r = random.Random('split' + fam)
    multi = [q for q in qs if q[1] > 1]
    r.shuffle(multi)
    held = sorted(multi[:7])
    return [q for q in qs if q not in held], held


def grade(said):
    return said.strip().split('\n')[0].split('->')[-1].strip().rstrip('.')


def acc(body, fam, qs):
    said = body.answer([prompt(fam, *q) for q in qs], max_new=64)   # routed 4-step answers need 49 tokens
    return sum(grade(a) == truth(fam, *q) for a, q in zip(said, qs)) / len(qs)


def step(body, opt, pairs):
    body.model.train()
    body.tok.padding_side = 'right'
    enc = body.tok([p + a + '\n' for p, a in pairs], return_tensors='pt', padding=True).to(body.device)
    labels = enc.input_ids.clone()
    for i, (p, _) in enumerate(pairs):
        labels[i, :len(body.tok(p).input_ids)] = -100
    labels[enc.attention_mask == 0] = -100
    loss = body.model(**enc, labels=labels).loss
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(body.model.parameters(), 1.0)
    opt.step()


def learn(body, fam, rng, routed=False, fixed=None):
    """Train on one family; returns steps to criterion (None if censored) and the probe curve."""
    opt = torch.optim.AdamW(body.model.parameters(), lr=1e-4, weight_decay=0.0)
    train, held = split(fam)
    t_start = time.time()
    passes, curve, hit = 0, [], None
    for t in range(1, (fixed or CAP) + 1):
        step(body, opt, [(prompt(fam, *q), answer(fam, *q, routed)) for q in (rng.choice(train) for _ in range(16))])
        if fixed is None and t % PROBE == 0:
            a = acc(body, fam, held)
            curve.append((t, round(a, 3)))
            passes = passes + 1 if a >= 6 / 7 - 1e-9 else 0
            if passes == 2:
                hit = t - PROBE
                break
    del opt
    torch.cuda.empty_cache()
    print(f'  {fam} routed={routed} hit={hit} {round(time.time() - t_start)}s', flush=True)
    return hit, curve


def main(out_path):
    res = {}
    t0 = time.time()
    body = Body('pythia-160m', seed=0)
    base = {k: v.detach().cpu().clone() for k, v in body.model.state_dict().items()}
    for seed in (0, 1, 2):
        rng = random.Random(seed)
        row = {}
        body.model.load_state_dict(base)
        row['cold'] = learn(body, 'C', rng)
        body.model.load_state_dict(base)
        learn(body, 'A', rng, fixed=150)
        row['A_after_A'] = acc(body, 'A', split('A')[1])
        learn(body, 'B', rng, fixed=150)
        row['A_B_before_C'] = (acc(body, 'A', split('A')[1]), acc(body, 'B', split('B')[1]))
        after_ab = {k: v.detach().cpu().clone() for k, v in body.model.state_dict().items()}
        for arm, routed in (('order', False), ('routed', True)):
            body.model.load_state_dict(after_ab)
            row[arm] = learn(body, 'C', rng, routed=routed)
            row[arm + '_A_B_after_C'] = (acc(body, 'A', split('A')[1]), acc(body, 'B', split('B')[1]))
        res[seed] = row
        print(seed, json.dumps(row), round(time.time() - t0), flush=True)
    json.dump(res, open(out_path, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1])
