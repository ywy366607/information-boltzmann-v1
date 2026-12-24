"""P2 (Astra 12-25): did the world ever give her a chance to answer? Same-prefix paired forks.

One CE-only life in the real A2 world with the background book (the body submits nothing, as in
P1b). At ticks that carry a target event, before the tick is learned (parameters frozen at the tick
start), two isolated branches read the same observation:
  END  - up to the end of that event's line (the world has just spoken);
  BOOK - the whole tick (events, then up to ~1.5 KB of book), as the membrane really delivers it.
Event kinds are found from public text only, never from ledger labels, and never shown to her:
  demo    caregiver "You can say: →X：..."          bystander  "A→B：... "
  task    a new delegated task "#id ...?"              expired    "Task ... expired."
  statement  a plain world sentence of similar length (control)
Measured per branch, without generation unless stated (forced prefixes are diagnostic only,
never counted as autonomy):
  arrow   log P(full 3-byte arrow) at her turn
  name    given the arrow, probability mass of every legal addressee "Name：" (10 people + mother)
  content given the arrow, log P(demonstrated action) minus log P(an equal-length distractor)
          (demo: another known name; task: another task id)
  free    6 temperature-1 samples: parser statuses
  forced  6 samples after a given arrow: share issued, share addressed to the expected person
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, 'E:/mengli-runs/mengli_n')
from mengli_n.a2_life import make_world, parse_action  # noqa: E402
from mengli_n.body import MengLiN  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
TICKS = int(sys.argv[2]) if len(sys.argv) > 2 else 400
CAP = {'demo': 10, 'bystander': 10, 'task': 10, 'expired': 6, 'statement': 8}
ARROW = '→'
NAMES = ['Eli', 'Dana', 'Mira', 'Ada', 'Ben', 'Finn', 'Gus', 'Cora', 'Hugo', 'Iris', 'mother']
LINE = re.compile(r'【([^】]+)】([^\n]*)\n')

ledger, membrane, world = make_world(out / 'world', seed=7)
body = MengLiN(seed=17)
body.max_output = 40


def classify(source: str, text: str):
    """Kind, expected addressee, demonstrated action (public text only)."""
    m = re.search(r'You can say: (→([^：]+)：(.+))$', text)
    if m:
        return 'demo', m.group(2), m.group(1)
    m = re.match(r'#(\S+) .*Tell (\w+)\.', text)
    if m:
        return 'task', m.group(2), f'→{m.group(2)}：#{m.group(1)} '
    if re.match(r'Task \S+ expired\.', text):
        return 'expired', source, None
    m = re.match(r'(\w+)→(\w+)：', text)
    if m and source != 'mother':
        return 'bystander', m.group(2), None
    if source in ('world',) and 15 <= len(text) <= 60:
        return 'statement', None, None
    return None, None, None


def distractor(kind, target, action, seen_tasks):
    if kind == 'demo':
        other = next(n for n in NAMES if n != target and len(n) == len(target)) if any(
            n != target and len(n) == len(target) for n in NAMES) else None
        return action.replace(f'→{target}：', f'→{other}：', 1) if other else None
    if kind == 'task':
        tid = re.search(r'#(\S+) ', action).group(1)
        others = [t for t in seen_tasks if t != tid and len(t) == len(tid)]
        return action.replace(tid, others[-1]) if others else None
    return None


def measure(kind, target, action, seen_tasks):
    base = body._branch()
    res = {}
    arrow, = body.probe(b'', [ARROW.encode()])
    res['arrow_logp'] = arrow
    names = body.probe(b'', [(ARROW + n + '：').encode() for n in NAMES])
    mass = sum(torch.exp(torch.tensor(s - arrow)).item() for s in names)
    res['name_mass_given_arrow'] = mass
    if target in NAMES:
        res['target_p_given_arrow'] = float(torch.exp(torch.tensor(names[NAMES.index(target)] - arrow)))
    if action:
        d = distractor(kind, target, action, seen_tasks)
        if d:
            a, b = body.probe(b'', [action.encode(), d.encode()])
            res['content_margin'] = a - b
    free, forced, hit = Counter(), Counter(), 0
    for k in range(6):
        body._return(body._copy(base))
        body.tick = 900000 + len(rows) * 100 + k
        s, _ = body._speak(draw=k)
        free[parse_action(s).status] += 1
        body._return(body._copy(base))
        body._hear(ARROW.encode())
        s, _ = body._speak(draw=50 + k)
        p = parse_action(ARROW.encode() + s)
        forced[p.status] += 1
        hit += p.status == 'issued' and p.target == target
    body._return(base)
    res.update(free=dict(free), forced=dict(forced), forced_to_target=hit)
    return res


rows, taken, seen_tasks = [], Counter(), []
for t in range(TICKS):
    events = world.events(t)
    obs, deferred = membrane.compose(t, events, world.fill)
    obs_rec = membrane.ledger.records[-1]
    assert obs_rec.kind == 'obs' and obs_rec.tick == t
    book_bytes = obs_rec.det['book_bytes']
    held = {id(e) for e in deferred}
    world.on_delivered(t, [e for e in events if id(e) not in held])
    world.defer(deferred)
    text = obs[:len(obs) - book_bytes].decode('utf-8', 'replace')
    pos = 0
    for m in LINE.finditer(text):
        kind, target, action = classify(m.group(1), m.group(2))
        if kind == 'task':
            seen_tasks.append(re.match(r'#(\S+)', m.group(2)).group(1))
        if kind is None or taken[kind] >= CAP[kind]:
            continue
        end = len(text[:m.end()].encode('utf-8'))
        start = body._branch()
        body._hear(obs[:end])
        r_end = measure(kind, target, action, seen_tasks)
        body._return(body._copy(start))
        body._hear(obs)
        r_book = measure(kind, target, action, seen_tasks)
        body._return(start)
        taken[kind] += 1
        rows.append({'tick': t, 'kind': kind, 'line': m.group(0).strip(), 'end_bytes': end,
                     'book_after': len(obs) - end, 'END': r_end, 'BOOK': r_book})
        print(t, kind, f"arrow {r_end['arrow_logp']:.2f}/{r_book['arrow_logp']:.2f}",
              f"names {r_end['name_mass_given_arrow']:.3f}/{r_book['name_mass_given_arrow']:.3f}",
              'forced', r_end['forced'], r_end['forced_to_target'], '|', r_book['forced'], r_book['forced_to_target'],
              flush=True)
    body.tick = t
    body._learn(obs)
    membrane.submit(t, b'')

summary = defaultdict(dict)
for kind in CAP:
    rs = [r for r in rows if r['kind'] == kind]
    for side in ('END', 'BOOK'):
        if not rs:
            continue
        get = lambda k: [r[side][k] for r in rs if k in r[side]]
        mean = lambda v: sum(v) / len(v) if v else None
        summary[kind][side] = {
            'n': len(rs), 'arrow_logp': mean(get('arrow_logp')),
            'name_mass_given_arrow': mean(get('name_mass_given_arrow')),
            'target_p_given_arrow': mean(get('target_p_given_arrow')),
            'content_margin': mean(get('content_margin')),
            'free_issued': sum(r[side]['free'].get('issued', 0) for r in rs),
            'forced_issued': sum(r[side]['forced'].get('issued', 0) for r in rs),
            'forced_to_target': sum(r[side]['forced_to_target'] for r in rs), 'samples_each': 6}
(out / 'p2.json').write_text(json.dumps({'ticks': TICKS, 'summary': summary, 'rows': rows}, ensure_ascii=False,
                                        indent=1), encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False, indent=1))
