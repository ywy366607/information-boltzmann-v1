"""Two questions about a pretrained body, before any world is built on it.
1. What does it already know about cycles?  (zero- and few-shot, greedy, no learning)
2. With answer-only loss, how fast does it learn a family, and does held-out follow, per presentation?
Usage: python diag_prior.py MODEL OUT_JSON"""
import json
import random
import sys
import time

import torch

from learner import Body
from world import NAMED

D = NAMED['weekday']
WORDS = {1: 'one', 2: 'two', 3: 'three', 4: 'four'}
name, out_path = sys.argv[1], sys.argv[2]


def first(said):
    return said.strip().split('\n')[0].strip().rstrip('.').split(',')[0].strip().split(' ')[0]


def last_on_line(said):
    return said.strip().split('\n')[0].split('->')[-1].strip().rstrip('.')


def run_probe(body, prompts, answers, pick=first):
    said = body.answer(prompts, max_new=12)
    return round(sum(pick(a) == t for a, t in zip(said, answers)) / len(answers), 3), said[0]


body = Body(name, seed=0)
if name.startswith('gemma'):
    for p in body.model.get_input_embeddings().parameters():
        p.requires_grad_(False)      # 170M of 270M are the embedding table; keeps Adam inside 4 GB
res = {'model': name, 'zero': {}}
nxt = lambda i, k=1: D[(i + k) % 7]
fs1 = 'The day after Monday is Tuesday. The day after Friday is Saturday. '
fs2 = 'Two days after Monday is Wednesday. Two days after Friday is Sunday. '
probes = {
    'list continue': ([', '.join(D[(i + j) % 7] for j in range(3)) + ',' for i in range(7)], [nxt(i, 3) for i in range(7)]),
    'day after (sentence)': ([f'The day after {D[i]} is' for i in range(7)], [nxt(i) for i in range(7)]),
    'day after (QA)': ([f'Q: What day comes after {D[i]}?\nA:' for i in range(7)], [nxt(i) for i in range(7)]),
    'two days after (sentence)': ([f'Two days after {D[i]} is' for i in range(7)], [nxt(i, 2) for i in range(7)]),
    'day after (2-shot)': ([fs1 + f'The day after {D[i]} is' for i in range(7)], [nxt(i) for i in range(7)]),
    'two days after (2-shot)': ([fs2 + f'Two days after {D[i]} is' for i in range(7)], [nxt(i, 2) for i in range(7)]),
}
for k, (ps, ts) in probes.items():
    res['zero'][k] = run_probe(body, ps, ts)
    print(k, res['zero'][k], flush=True)

# --- learning with answer-only loss -----------------------------------------------------------
base = {k: v.detach().clone() for k, v in body.model.state_dict().items()}
qs = [(x, s) for s in range(1, 5) for x in range(7)]
r0 = random.Random(0)
multi = [q for q in qs if q[1] > 1]
r0.shuffle(multi)
held = sorted(multi[:7])
train = [q for q in qs if q not in held]
C = 3
truth = lambda x, s: D[(x + C * s) % 7]
fmts = {
    'opaque': (lambda x, s: f"Dial dabeke: {', '.join(D)}.\nQ: dabeke {D[x]} {s}?\nA:", lambda x, s: ' ' + truth(x, s), last_on_line),
    'natural': (lambda x, s: f"Q: What day is {3 * s} days after {D[x]}?\nA:", lambda x, s: ' ' + truth(x, s), last_on_line),
    'derive': (lambda x, s: f"Dial dabeke: {', '.join(D)}.\nQ: dabeke {D[x]} {s}?\nA:",
               lambda x, s: ' ' + ' -> '.join(D[(x + C * j) % 7] for j in range(s + 1)), last_on_line),
}


def train_step(body, opt, pairs):
    body.model.train()
    body.tok.padding_side = 'right'
    texts = [p + a + '\n' for p, a in pairs]
    enc = body.tok(texts, return_tensors='pt', padding=True).to(body.device)
    labels = enc.input_ids.clone()
    for i, (p, _) in enumerate(pairs):
        labels[i, :len(body.tok(p).input_ids)] = -100      # loss only on the answer (and its newline)
    labels[enc.attention_mask == 0] = -100
    loss = body.model(**enc, labels=labels).loss
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(body.model.parameters(), 1.0)
    opt.step()
    return float(loss)


res['learn'] = {}
for lr in (1e-4, 3e-4):
    for fname, (P, A, pick) in fmts.items():
        body.model.load_state_dict(base)
        opt = torch.optim.AdamW([p for p in body.model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
        r = random.Random(1)
        curve, t0 = [], time.time()
        for step in range(1, 151):
            train_step(body, opt, [(P(*q), A(*q)) for q in (r.choice(train) for _ in range(16))])
            if step in (10, 25, 50, 100, 150):
                tr = run_probe(body, [P(*q) for q in train], [truth(*q) for q in train], pick)[0]
                he, ex = run_probe(body, [P(*q) for q in held], [truth(*q) for q in held], pick)
                curve.append((step, tr, he))
                print(lr, fname, step, 'train', tr, 'held', he, repr(ex[:60]), flush=True)
        res['learn'][f'{fname}@{lr}'] = {'curve': curve, 'sec': round(time.time() - t0, 1)}
        del opt
        torch.cuda.empty_cache()
json.dump(res, open(out_path, 'w'), indent=1, ensure_ascii=False)
