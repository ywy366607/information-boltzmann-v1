"""Check the property-relation library and report it as four graphs over the same properties.

Rules (README.md): a verified relation needs a witness; Lean witnesses must name a declaration
that occurs in the named file; ids are unique and references resolve. Edges are split by meaning
into four graphs (logic, construction, dynamics, economy) and never mixed. Closures use verified
logic edges plus edges derived from parameterized families; cycles are reported per graph.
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
GRAPH = {
    'implies': 'logic', 'equivalent': 'logic', 'not_implies': 'logic',
    'constructs': 'construction', 'preserves': 'construction', 'coexists': 'construction',
    'generates': 'construction',
    'feedback': 'dynamics',
    'catalysis': 'economy', 'inhibition': 'economy', 'substitute': 'economy', 'tension': 'economy',
}
SET_TYPES = {'coexists', 'tension'}          # a set of properties, no conclusion
STATUS = {'candidate', 'verified', 'refuted'}
KINDS = {'lean', 'derivation', 'construction', 'experiment', 'intervention', 'counterexample', 'literature'}
SCALES = {'S0', 'S1', 'S2', 'S3', 'S4', 'S5'}
NEEDS = {  # witness kinds that can verify each relation type
    'constructs': {'construction', 'lean'}, 'preserves': {'construction', 'lean', 'experiment', 'intervention'},
    'coexists': {'construction', 'experiment'}, 'generates': {'construction', 'lean', 'intervention'},
    'catalysis': {'experiment', 'intervention'}, 'inhibition': {'experiment', 'intervention', 'lean'},
    'substitute': {'intervention', 'lean'}, 'feedback': {'experiment', 'intervention', 'lean'},
}


def load(name):
    path = HERE / name
    data = yaml.safe_load(path.read_text(encoding='utf-8')) if path.exists() else None
    return data or []


def resolve(ref: str) -> Path:
    """'path', 'path#L12' or 'path:12'; relative paths are from the repository root."""
    path = re.sub(r':\d+$', '', ref.split('#')[0])
    p = Path(path)
    return p if p.is_absolute() else REPO / p


def family_edges(props, fams):
    """Within a family, a member at least as strong in every parameter implies the weaker one.

    Parameter values are numbers, or a symbol for "any admissible value"; a member at a parameter's
    declared strongest bound (`bound`) is at least as strong as any symbolic value of that parameter.
    """
    out = []
    by = defaultdict(list)
    for p in props:
        if p.get('family'):
            by[p['family']].append(p)

    def stronger_eq(spec, x, y):
        num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
        if num(x) and num(y):
            return x <= y if spec['stronger'] == 'smaller' else x >= y
        if x == y:
            return True
        return 'bound' in spec and x == spec['bound']

    for fid, members in by.items():
        spec = fams.get(fid, {}).get('params') or {}
        for a in members:
            for b in members:
                pa, pb = a.get('params') or {}, b.get('params') or {}
                if a is b or pa == pb or set(pa) != set(spec) or set(pb) != set(spec):
                    continue
                if all(stronger_eq(spec[k], pa[k], pb[k]) for k in spec):
                    out.append((a['id'], b['id']))
    return out


def check():
    props, rels, wits = load('properties.yaml'), load('relations.yaml'), load('witnesses.yaml')
    fams = {f['id']: f for f in load('families.yaml')}
    errors, warnings = [], []
    pid = {}
    for p in props:
        if p.get('id') in pid:
            errors.append(f"duplicate property {p.get('id')}")
        pid[p.get('id')] = p
        for f in ('id', 'name', 'definition', 'test'):
            if not p.get(f):
                (errors if f in ('id', 'name') else warnings).append(f"property {p.get('id')}: missing {f}")
        if p.get('scale') and p['scale'] not in SCALES:
            errors.append(f"property {p['id']}: scale {p['scale']!r}")
        if p.get('family'):
            f = fams.get(p['family'])
            if not f:
                errors.append(f"property {p['id']}: unknown family {p['family']}")
            elif set((p.get('params') or {})) != set(f.get('params') or {}):
                errors.append(f"property {p['id']}: params do not match family {p['family']}")
    for f in fams.values():
        for k, v in (f.get('params') or {}).items():
            if v.get('stronger') not in ('smaller', 'larger'):
                errors.append(f"family {f['id']}: param {k} needs stronger: smaller|larger")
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
        elif w.get('kind') in ('experiment', 'intervention', 'counterexample', 'construction') and ref \
                and not resolve(ref).exists():
            warnings.append(f"witness {w['id']}: path not found {ref} (commit hashes are not checked)")
    rid = set()
    for r in rels:
        i, t = r.get('id'), r.get('type')
        if i in rid:
            errors.append(f'duplicate relation {i}')
        rid.add(i)
        if t not in GRAPH:
            errors.append(f'relation {i}: type {t!r}')
        if r.get('status') not in STATUS:
            errors.append(f"relation {i}: status {r.get('status')!r}")
        ends = list(r.get('if') or []) + list(r.get('world') or [])
        if t in SET_TYPES:
            if r.get('then') is not None:
                errors.append(f'relation {i}: {t} takes a set in `if`, no `then`')
            if len(r.get('if') or []) < 2:
                errors.append(f'relation {i}: {t} needs at least two properties')
        else:
            ends.append(r.get('then'))
        for x in ends:
            if x not in pid:
                errors.append(f'relation {i}: unknown property {x}')
        if r.get('status') == 'verified':
            if not r.get('witnesses'):
                errors.append(f'relation {i}: verified without a witness')
            for w in r.get('witnesses') or []:
                if w not in wid:
                    errors.append(f'relation {i}: unknown witness {w}')
            kinds = {wid[w].get('kind') for w in r.get('witnesses') or [] if w in wid}
            if t in NEEDS and not kinds & NEEDS[t]:
                errors.append(f'relation {i}: verified {t} needs a witness of kind {sorted(NEEDS[t])}')
        if t == 'catalysis' and r.get('status') == 'verified' and 'kappa' not in r:
            errors.append(f'relation {i}: verified catalysis without kappa')
        if t == 'substitute' and r.get('status') == 'verified' and 'interaction' not in r:
            errors.append(f'relation {i}: verified substitute without the joint-cut interaction term')
        if t == 'equivalent' and len(r.get('if') or []) != 1:
            errors.append(f'relation {i}: equivalent takes one premise')
    fam = family_edges(props, fams)
    # a verified non-implication whose premises and world already yield the conclusion by verified logic is a
    # contradiction (an implication proved under fewer assumptions still holds under more)
    rs = logic_rules(rels, fam)
    for r in rels:
        if r.get('type') == 'not_implies' and r.get('status') == 'verified':
            base = list(r.get('if') or []) + list(r.get('world') or [])
            if r.get('then') in closure(base, rs):
                errors.append(f"relation {r['id']}: contradicted, its premises and world already yield {r.get('then')}")
    stale = staleness(wits, rels, errors)
    return props, rels, wits, fam, errors, warnings, stale


def staleness(wits, rels, errors):
    """Witnesses pinned to a component version that is no longer current (versions.yaml), and verified
    relations whose every witness is stale. Evaporation is by version, not by time."""
    path = HERE / 'versions.yaml'
    current = (yaml.safe_load(path.read_text(encoding='utf-8')) if path.exists() else None) or {}
    stale_w = {}
    for w in wits:
        pins = w.get('pinned') or {}
        if not isinstance(pins, dict):
            errors.append(f"witness {w.get('id')}: pinned must map component to version")
            continue
        for comp, ver in pins.items():
            if comp not in current:
                errors.append(f"witness {w.get('id')}: pinned to unknown component {comp!r} (versions.yaml)")
            elif str(current[comp]) != str(ver):
                stale_w.setdefault(w['id'], []).append(f'{comp} {ver} -> {current[comp]}')
    # A counterexample stays a counterexample after the body changes (it showed that some body exists);
    # what goes stale is its use as a description of the current body. Such relations are listed apart.
    kind = {w.get('id'): w.get('kind') for w in wits}
    stale_r = [(r.get('id'), r.get('type') == 'not_implies' and all(kind.get(x) == 'counterexample' for x in r['witnesses']))
               for r in rels if r.get('status') == 'verified' and r.get('witnesses')
               and all(x in stale_w for x in r['witnesses'])]
    return stale_w, stale_r


def logic_rules(rels, fam):
    out = [(frozenset([a]), b) for a, b in fam]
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


def graph_rules(rels, graph, verified_only):
    """Hyperedges of one graph: (premises, conclusion), every premise required (joint generation).

    `substitute` is an OR, so each premise alone yields the conclusion; `equivalent` and `feedback`
    run both ways. Set relations (coexists, tension) have no direction and are skipped.
    """
    out = []
    for r in rels:
        t = r.get('type')
        if GRAPH.get(t) != graph or t in SET_TYPES:
            continue
        if verified_only and r.get('status') != 'verified':
            continue
        prem = list(r.get('if') or [])
        if t == 'substitute':
            out += [(frozenset([p]), r['then']) for p in prem]
        else:
            out.append((frozenset(prem + list(r.get('world') or [])), r['then']))
        if t in ('equivalent', 'feedback'):
            out += [(frozenset([r['then']]), p) for p in prem]
    return out


def hyper_cycles(nodes, rs):
    """Groups of properties that reach one another, where a hyperedge fires only when all its premises
    are reached from the single starting property (B-reachability). With single-premise edges this is the
    ordinary strongly connected component; joint premises no longer create cycles on their own."""
    reach = {v: closure([v], rs) for v in nodes}
    seen, out = set(), []
    for v in nodes:
        if v in seen:
            continue
        comp = sorted(w for w in reach[v] if v in reach[w])
        seen.update(comp)
        if len(comp) > 1:
            out.append(comp)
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
    return [sorted(c) for c in out if len(c) > 1]


def coupling(nodes, wit_ids):
    """Property pairs coupled through the primitives carrying them (primitives.yaml): both write the same
    state, or one writes state the other reads.
    Sharing state means joint acceptance and joint construction; not sharing is necessary, not
    sufficient, for separate construction: an `independent` entry needs a composition-acceptance witness."""
    path = HERE / 'primitives.yaml'
    data = (yaml.safe_load(path.read_text(encoding='utf-8')) if path.exists() else None) or {}
    errors, prims = [], {}
    for p in data.get('primitives') or []:
        if p.get('id') in prims:
            errors.append(f"duplicate primitive {p.get('id')}")
        prims[p.get('id')] = (set(p.get('mutable') or []), set(p.get('reads') or []))
    carried = {}
    for u in data.get('uses') or []:
        prop = u.get('property')
        if prop not in nodes:
            errors.append(f'primitives.yaml: unknown property {prop}')
        if u.get('status') not in ('code_read', 'intervention'):
            errors.append(f"primitives.yaml: {prop} status {u.get('status')!r}")
        for q in u.get('primitives') or []:
            if q not in prims:
                errors.append(f'primitives.yaml: {prop} uses unknown primitive {q}')
        qs = [prims.get(q, (set(), set())) for q in u.get('primitives') or []]
        carried[prop] = (set().union(*[w for w, _ in qs]), set().union(*[r for _, r in qs])) if qs else (set(), set())
    pairs = {}
    names = sorted(carried)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            (wx, rx), (wy, ry) = carried[x], carried[y]
            shared = (wx & wy) | (wx & ry) | (wy & rx)  # both write, or one writes what the other reads
            if shared:
                pairs[(x, y)] = shared
    indep = []
    for e in data.get('independent') or []:
        x, y = e.get('pair') or [None, None]
        if e.get('witness') not in wit_ids:
            errors.append(f'primitives.yaml: independence {x}|{y} needs a witness in witnesses.yaml')
        if tuple(sorted((x, y))) in pairs:
            errors.append(f'primitives.yaml: {x}|{y} declared independent but share {sorted(pairs[tuple(sorted((x, y)))])}')
        indep.append((x, y))
    return errors, pairs, indep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--closure', default='')
    ap.add_argument('--cycles', action='store_true', help='list cycles per graph, candidates included')
    ap.add_argument('--coupling', action='store_true', help='properties sharing mutable state through primitives.yaml')
    a = ap.parse_args()
    props, rels, wits, fam, errors, warnings, (stale_w, stale_r) = check()
    nodes = [p['id'] for p in props]
    count = defaultdict(int)
    for r in rels:
        count[(GRAPH.get(r.get('type'), '?'), r.get('type'), r.get('status'))] += 1
    print(f'properties: {len(props)} ({sum(1 for p in props if p.get("status") == "defined")} defined, '
          f'{sum(1 for p in props if p.get("family"))} in families)')
    print(f'witnesses: {len(wits)}')
    for g in ('logic', 'construction', 'dynamics', 'economy'):
        row = {f'{t}/{s}': n for (gg, t, s), n in sorted(count.items()) if gg == g}
        print(f'{g}: {row or "none"}')
    print(f'family-derived implications: {len(fam)}')
    print('logic families (verified + family edges):', sccs(nodes, logic_rules(rels, fam)) or 'none')
    gens = defaultdict(set)
    for r in rels:
        if r.get('type') == 'generates':
            for p in r.get('if') or []:
                gens[(p, r.get('status'))].add(r['then'])
    common = {k: sorted(v) for k, v in gens.items() if len(v) > 1}
    print('common generators (generates >= 2):', common or 'none')
    if a.cycles:
        for g in ('logic', 'construction', 'dynamics', 'economy'):
            print(f'{g} cycles incl. candidates:', hyper_cycles(nodes, graph_rules(rels, g, False)) or 'none')
    if a.closure:
        base = [x.strip() for x in a.closure.split(',') if x.strip()]
        print('closure:', sorted(closure(base, logic_rules(rels, fam))))
    print(f'stale (pinned to a superseded version, re-check before use): {len(stale_w)} witnesses, {len(stale_r)} verified relations')
    for wid, why in sorted(stale_w.items()):
        print(f'  stale witness {wid}: {"; ".join(why)}')
    for rid, historic in stale_r:
        print(f'  stale relation {rid}: ' + ('still a valid counterexample; re-check before reading it as the current body'
                                             if historic else 'every witness superseded; re-check before use'))
    perr, pairs, indep = coupling(set(nodes), {w.get('id') for w in wits})
    errors += perr
    print(f'primitive coupling: {len(pairs)} property pairs coupled (shared or read-written state); {len(indep)} pairs proven independent')
    if a.coupling:
        for (x, y), state in sorted(pairs.items()):
            print(f'  joint: {x} ~ {y} via {sorted(state)}')
        for x, y in indep:
            print(f'  independent: {x} | {y}')
    for w in warnings:
        print('warning:', w)
    for e in errors:
        print('ERROR:', e)
    sys.exit(1 if errors else 0)


if __name__ == '__main__':
    main()
