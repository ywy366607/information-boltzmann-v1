"""P5 (spec 22.14.11 D, first block, one public locating run): the P4 body plus reopening (a
finished way can be reopened after a paid recall over her own archive, by the versioned `reopen`
definition) and chain credit, in the pinned A2 world 94c48ef (G19, under review).

Round record (written before running): hypothesis - with reopening offered at the same choice
point, a zero-parameter way formed from a real demonstration gets reopened at least once, and a
use of the reopened way with an argument different from the demonstration, traced to a read or a
recall, is chosen, confirmed by the membrane and continued by its receipt; expected readings -
reopen chosen >= 1, opened >= 1, rebound use of a reopened way issued and receipted >= 1, no
(task, tick) settled twice; refuting result - reopen never offered or never opens on real
demonstrations, or a reopened way never yields a legal rebound candidate; budget - one GPU,
<= 300 ticks, <= 90 minutes (P4 measured about 13 s/tick), <= 2 GB under runs/p5. This is a
locating run: autonomy is not judged (no unprompted-opportunity schedule until G18).
Every tick is appended to runs/p5/ticks.jsonl as it happens.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, 'E:/mengli-runs/mengli_n')


def classify(use, origin):
    """From the way's own definition version (Astra 12-25): per parameter, whether a helper's hole
    was filled, a demonstrated value changed, or kept; and which parts of the act (address 0,
    content 1..) that touched (one shared parameter can touch both)."""
    params = origin.get('params') or []
    if params == ['go'] or not params:
        return 'no_parameters'
    labels, defaults = origin.get('labels') or [], origin.get('defaults') or []
    order = list(dict.fromkeys(lab for lab in labels if lab is not None))
    kinds = []
    for j, (arg, default) in enumerate(zip(use['args'], defaults)):
        parts = [i for i, lab in enumerate(labels) if j < len(order) and lab == order[j]]
        where = '+'.join(sorted({'address' if i == 0 else 'content' for i in parts}))
        kind = 'filled_hole' if default is None else ('changed' if arg != default else 'kept')
        kinds.append(f'{kind}[{where}]')
    return ','.join(kinds)


def analyze(out: Path) -> dict:
    rows = [json.loads(l) for l in (out / 'ticks.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    chosen = [r['chosen'] for r in rows if r.get('chosen')]
    way_rows = [r for r in rows if r.get('way_use')]
    trans = Counter(f"{t['from']}->{t['to']}" for r in rows for t in r.get('transitions', []))
    res = {
        'ticks': len(rows), 'wall_h': sum(r['wall_s'] for r in rows) / 3600,
        'parse': Counter(r['parse'] for r in rows),
        'formed': sum(len(r.get('formed', [])) for r in rows),
        'ticks_with_way_offers': sum('way' in (c.get('sources') or []) for c in chosen),
        'chosen_from': Counter(c['source'] for c in chosen),
        'chosen_way_strict_vs_draw': Counter('strict' if c['strict'] else 'draw' for c in chosen if c['source'] == 'way'),
        'chosen_any_strict_vs_draw': Counter('strict' if c['strict'] else 'draw' for c in chosen),
        'way_use_kind': Counter(r['way_use']['kind'] for r in way_rows),
        'way_issued_by_membrane': sum(r['parse'] == 'issued' for r in way_rows),
        'status_transitions': dict(trans),
        'receipt_texts': Counter(x for r in rows for x in r.get('receipts', [])),
        'reopen_chosen': sum(c['source'] == 'reopen' for c in chosen),
        'reopen_opened': sum(bool(c.get('opened')) for c in chosen if c['source'] == 'reopen'),
        'uses_of_reopened_ways': Counter(r['way_use']['kind'] for r in way_rows if r['way_use'].get('reopened')),
    }
    final = out / 'final_ways.json'
    if final.exists():
        res['final_use_status'] = Counter(u['status'] for u in json.loads(final.read_text(encoding='utf-8'))['uses'])
    res['not_covered'] = ['later use of an experience (needs a second matching opportunity)',
                          'withdrawn help (needs the G18 unprompted-opportunity schedule)']
    return res


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == '--analyze':
    print(json.dumps(analyze(Path(sys.argv[2])), indent=1, ensure_ascii=False, default=str))
    sys.exit(0)

from mengli_n.a2_life import A2_SRC as A2_PIN, live  # noqa: E402
from mengli_n.body import MengLiN  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else 'E:/mengli-runs/mengli_n/runs/p5')
ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 300
out.mkdir(parents=True, exist_ok=True)
log = (out / 'ticks.jsonl').open('w', encoding='utf-8')
body = MengLiN(seed=7, ways=True, credit=True, k=1, max_output=48)
w = body.ways
seen = {'defs': set(), 'status': {}}


def on_tick(t, obs, raw, act, wall):
    from scripts.exam.membrane import parse_action
    row = {'tick': t, 'wall_s': wall, 'parse': parse_action(raw).status,
           'action_id': getattr(act, 'action_id', None), 'out': raw.decode('utf-8', 'replace')[:120],
           'chosen': body.chosen_from[-1] if body.chosen_from else None}
    new = [n for n in w.defs if n.startswith('way.') and n not in seen['defs']]
    if new:
        row['formed'] = [{'name': n, **{k: w.defs[n][-1]['origin'].get(k) for k in ('act', 'labels', 'params', 'form')}} for n in new]
        seen['defs'].update(new)
    row['transitions'], row['receipts'] = [], []
    for u in w.uses:
        old = seen['status'].get(u['use_id'])
        if old != u['status']:
            row['transitions'].append({'use_id': u['use_id'], 'action_id': u.get('action_id'),
                                       'from': old, 'to': u['status']})
            if u['status'] in ('done', 'continues') and u.get('receipt'):
                row['receipts'].append(u['receipt']['text'][:60])
            seen['status'][u['use_id']] = u['status']
    if row['chosen'] and row['chosen']['source'] == 'way':
        u = w.uses[-1]
        origin = w.defs[u['way'][0]][u['way'][1] - 1]['origin']
        row['way_use'] = {'use_id': u['use_id'], 'way': u['way'], 'args': u['args'],
                          'defaults': origin.get('defaults'), 'help_holes': origin.get('help_holes'),
                          'arg_sources': u['arg_sources'], 'kind': classify(u, origin),
                          'reopened': origin.get('parent_way') is not None}
    row['world'] = A2_PIN
    log.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
    log.flush()


t0 = time.time()
try:
    summary = live(body, out / 'world', ticks=ticks, seed=7, log_every=25, on_tick=on_tick)
finally:
    log.close()
    (out / 'final_ways.json').write_text(json.dumps(w.state(), ensure_ascii=False, default=str), encoding='utf-8')
res = analyze(out)
res['live_summary'] = summary
(out / 'p4.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
print(json.dumps(res, ensure_ascii=False, default=str))
