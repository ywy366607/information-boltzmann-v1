"""A fixed pretrained body learning dial families one after another (experiment, expires 2027-01-31).

The body is a causal LM from the local cache, trained by plain continued pretraining on the material
(next-token loss on every token of each unit). Nothing about the body changes between arms; only the
world's organization does: which family comes when, how much review of earlier families each step
carries, and whether answers are written as paths.

Cost of a family = optimizer steps (and tokens, GPU seconds) until the first of two consecutive
held-out probes at >= threshold; never mastered = censored at the cap. Probes are batched greedy
decodes on held-out queries, never trained on.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from world import Family

MODELS = {
    'pythia-70m': 'D:/ml_cache/huggingface/hub/models--EleutherAI--pythia-70m/snapshots/manual',
    'pythia-160m': 'D:/ml_cache/huggingface/models/EleutherAI--pythia-160m',
    'gemma-270m': 'D:/ml_cache/huggingface/hub/models--google--gemma-3-270m/snapshots/9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1',
}


def load(name: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODELS[name], torch_dtype=torch.float32).to(device)
    return model, tok


@dataclass
class Rules:
    """The world's frozen rules for one arm (written before any run)."""
    lr: float = 1e-4
    batch: int = 16
    probe_every: int = 10
    threshold: float = 0.9
    cap: int = 400                   # steps per family
    review: float = 0.0              # share of each batch drawn from earlier families
    adaptive_review: bool = False    # weight earlier families by how badly she answers their practice items
    derive: bool = False             # answers written as paths
    check_every: int = 20            # how often the world looks at her answers on earlier families


class Body:
    def __init__(self, name: str, seed: int, device: str = 'cuda'):
        torch.manual_seed(seed)
        self.name, self.device = name, device
        self.model, self.tok = load(name, device)
        self.opt = None
        self.steps = self.tokens = 0
        self.gpu_s = 0.0

    def train_step(self, texts: list[str], lr: float) -> float:
        if self.opt is None:
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.0)
        self.model.train()
        self.tok.padding_side = 'right'
        enc = self.tok(texts, return_tensors='pt', padding=True).to(self.device)
        labels = enc.input_ids.masked_fill(enc.attention_mask == 0, -100)
        t = time.time()
        loss = self.model(**enc, labels=labels).loss
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        if self.device == 'cuda':
            torch.cuda.synchronize()
        self.gpu_s += time.time() - t
        self.steps += 1
        self.tokens += int(enc.attention_mask.sum())
        return float(loss)

    @torch.no_grad()
    def answer(self, prompts: list[str], max_new: int = 32) -> list[str]:
        self.model.eval()
        self.tok.padding_side = 'left'
        out = []
        for i in range(0, len(prompts), 32):
            enc = self.tok(prompts[i:i + 32], return_tensors='pt', padding=True).to(self.device)
            gen = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
            out += self.tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        return out


def accuracy(body: Body, fam: Family, queries, derive: bool) -> float:
    if not queries:
        return float('nan')
    said = body.answer([fam.prompt(x, s) for x, s in queries], max_new=8 * (fam.max_steps + 1) if derive else 8)
    return sum(fam.grade(x, s, a) for (x, s), a in zip(queries, said)) / len(queries)


def live(body: Body, families: list[Family], rules: Rules, seed: int, log=print) -> list[dict]:
    """Learn the families in the given order under one organization; returns a cost row per family."""
    rng = random.Random(seed)
    rows, done = [], []
    weights: dict[str, float] = {}
    for k, fam in enumerate(families):
        train, held = fam.split()
        start = (body.steps, body.tokens, body.gpu_s)
        passes, first_pass, mastered = 0, None, None
        for i in range(rules.cap):
            n_rev = round(rules.review * rules.batch) if done else 0
            units = [fam.example(*rng.choice(train), rules.derive) for _ in range(rules.batch - n_rev)]
            if n_rev:
                pool = [f for f in done]
                w = [weights.get(f.fid, 1.0) for f in pool] if rules.adaptive_review else None
                for f in rng.choices(pool, weights=w, k=n_rev):
                    units.append(f.example(*rng.choice(f.split()[0]), rules.derive))
            rng.shuffle(units)
            body.train_step(units, rules.lr)
            t = i + 1
            if rules.adaptive_review and done and t % rules.check_every == 0:
                for f in done:  # the world looks only at her answers on taught items
                    practice = rng.sample(f.split()[0], min(8, len(f.split()[0])))
                    weights[f.fid] = 1.0 - accuracy(body, f, practice, rules.derive) + 0.05
            if t % rules.probe_every == 0:
                acc = accuracy(body, fam, held, rules.derive)
                passes = passes + 1 if acc >= rules.threshold else 0
                if passes == 1:
                    first_pass = (body.steps - start[0], body.tokens - start[1], body.gpu_s - start[2])
                log(f'  fam {k} {fam.fid} step {t} heldout {acc:.2f}')
                if passes == 2:
                    mastered = first_pass
                    break
        cost = mastered or (rules.cap, body.tokens - start[1], body.gpu_s - start[2])
        rows.append({'k': k, 'fid': fam.fid, 'dial': fam.dial_kind, 'n': fam.n, 'rule': fam.rule.components(),
                     'steps': cost[0], 'tokens': cost[1], 'gpu_s': round(cost[2], 2), 'censored': mastered is None,
                     'lived_steps': body.steps - start[0]})
        done.append(fam)
        rows[-1]['retention'] = {f.fid: round(accuracy(body, f, f.split()[1], rules.derive), 3) for f in done}
        log(json.dumps(rows[-1]))
    return rows
