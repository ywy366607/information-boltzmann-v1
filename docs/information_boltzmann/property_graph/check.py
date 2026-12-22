"""Check the property-relation library and compute closures on verified edges only.

Rules (README.md): a verified relation needs a witness; Lean witnesses must name a declaration
that occurs in the named file; ids are unique and references resolve; closures, strongly
connected components and progress counts use verified `implies`/`equivalent` edges only.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TYPES = {'implies', 'equivalent', 'not_implies', 'catalysis', 'inhibition', 'substitute', 'feedback'}
STATUS = {'candidate', 'verified', 'refuted'}
KINDS = {'lean', 'experiment', 'counterexample', 'derivation', 'literature'}


def load(name):
    path = HERE / name
    data = yaml.safe_load(path.read_text(encoding='utf-8')) if path.exists() else None
    return data or []


def resolve(ref: str) -> Path:
    """'path', 'path#L12' or 'path:12'; relative paths are from the repository root."""
    path = re.sub(r':\d+$', '', ref.split('#')[0])
    p = Path(path)
    return p if p.is_absolute() else REPO / p


def check():
    props, rels, wits = load('properties.yaml'), load('relations.yaml'), load('witnesses.yaml')
    errors, warnings = [], []
    pid = {}
    for p in props:
        if p.get('id') in pid:
            errors.append(f"duplicate property {p.get('id')}")
        pid[p.get('id')] = p
        for f in ('id', 'name', 'definition', 'test'):
            if not p.get(f):
                (errors if f in ('id', 'name') else warnings).append(f"property {p.get('id')}: missing {f}")
    wid = {}
    for w in wits:
        if w.get('id') in wid:
            errors.append(f"duplicate witness {w.get('id')}")
        wid[w.get('id')] = w
        if w.get('kind') not in KINDS:
            errors.append(f"witness {w.get('id')}: kind {w.get('kind')!r}")
        ref = w.get('ref') or ''
        if w.get('kind') == 'lean':
            path = resolve(ref)
            name = w.get('decl')
            if not path.exists():
                errors.append(f"witness {w['id']}: no file {path}")
            elif not name or name.split('.')[-1] not in path.read_text(encoding='utf-8', errors='replace'):
                errors.append(f"witness {w['id']}: declaration {name!r} not found in {path}")
        elif w.get('kind') in ('experiment', 'counterexample') and ref and not resolve(ref).exists():
            warnings.append(f"witness {w['id']}: path not found {ref} (commit hashes are not checked)")
    rid = set()
    for r in rels:
        i = r.get('id')
        if i in rid:
            errors.append(f'duplicate relation {i}')
        rid.add(i)
        if r.get('type') not in TYPES:
            errors.append(f"relation {i}: type {r.get('type')!r}")
        if r.get('status') not in STATUS:
            errors.append(f"relation {i}: status {r.get('status')!r}")
        for x in list(r.get('if') or []) + [r.get('then')] + list(r.get('world') or []):
            if x not in pid:
                errors.append(f'relation {i}: unknown property {x}')
        if r.get('status') == 'verified':
            if not r.get('witnesses'):
                errors.append(f'relation {i}: verified without a witness')
            for w in r.get('witnesses') or []:
                if w not in wid:
                    errors.append(f'relation {i}: unknown witness {w}')
        if r.get('type') == 'catalysis' and r.get('status') == 'verified' and 'kappa' not in r:
            errors.append(f'relation {i}: verified catalysis without kappa')
        if r.get('type') == 'equivalent' and len(r.get('if') or []) != 1:
            errors.append(f'relation {i}: equivalent takes one premise')
    # a verified implication contradicted by a verified non-implication (same premises, conclusion, world)
    key = lambda r: (tuple(sorted(r.get('if') or [])), r.get('then'), tuple(sorted(r.get('world') or [])))
    yes = {key(r) for r in rels if r.get('type') == 'implies' and r.get('status') == 'verified'}
    for r in rels:
        if r.get('type') == 'not_implies' and r.get('status') == 'verified' and key(r) in yes:
            errors.append(f"relation {r['id']}: contradicts a verified implication")
    return props, rels, wits, errors, warnings


def rules(rels):
    out = []
    for r in rels:
        if r.get('status') != 'verified':
            continue
        prem = list(r.get('if') or []) + list(r.get('world') or [])
        if r.get('type') == 'implies':
            out.append((frozenset(prem), r['then']))
        elif r.get('type') == 'equivalent':
            out.append((frozenset(prem), r['then']))
            out.append((frozenset([r['then']] + list(r.get('world') or [])), r['if'][0]))
    return out


def closure(base, rs):
    have, changed = set(base), True
    while changed:
        changed = False
        for prem, c in rs:
            if c not in have and prem <= have:
                have.add(c); changed = True
    return have


def sccs(nodes, rs):
    g = defaultdict(set)
    for prem, c in rs:
        for p in prem:
            g[p].add(c)
    index, low, stack, on, out, n = {}, {}, [], set(), [], [0]

    def visit(v):
        index[v] = low[v] = n[0]; n[0] += 1; stack.append(v); on.add(v)
        for w in g[v]:
            if w not in index:
                visit(w); low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = []
            while True:
                w = stack.pop(); on.discard(w); comp.append(w)
                if w == v:
                    break
            out.append(comp)
    sys.setrecursionlimit(10000)
    for v in nodes:
        if v not in index:
            visit(v)
    return [c for c in out if len(c) > 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--closure', default='')
    a = ap.parse_args()
    props, rels, wits, errors, warnings = check()
    rs = rules(rels)
    count = defaultdict(int)
    for r in rels:
        count[(r.get('type'), r.get('status'))] += 1
    print(f'properties: {len(props)} ({sum(1 for p in props if p.get("status") == "defined")} defined)')
    print(f'witnesses: {len(wits)}')
    print('relations:', dict(sorted(count.items())))
    comps = sccs([p['id'] for p in props], rs)
    print('strongly connected families (verified edges):', comps or 'none')
    if a.closure:
        base = [x.strip() for x in a.closure.split(',') if x.strip()]
        print('closure:', sorted(closure(base, rs)))
    for w in warnings:
        print('warning:', w)
    for e in errors:
        print('ERROR:', e)
    sys.exit(1 if errors else 0)


if __name__ == '__main__':
    main()
