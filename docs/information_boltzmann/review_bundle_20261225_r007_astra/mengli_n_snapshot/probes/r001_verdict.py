"""Compare r001_fork branches: first divergence tick, first verdict-delivery tick, value direction."""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
for arm in sys.argv[2:]:
    b = {m: json.loads((d / f'{arm}_{m}.json').read_text(encoding='utf-8')) for m in ('none', 'delay3', 'flipdelay3')}
    rows = {m: v['rows'] for m, v in b.items()}

    def first_diff(x, y, key):
        return next((p['t'] for p, q in zip(rows[x], rows[y]) if p[key] != q[key]), None)

    def first_verdict(m):
        return next((r['t'] for r in rows[m] if r['verdict']), None)

    print(f'== {arm}')
    print('  verdict delivered: none', first_verdict('none'), 'delay3', first_verdict('delay3'),
          'flipdelay3', first_verdict('flipdelay3'))
    for x, y in (('none', 'delay3'), ('delay3', 'flipdelay3')):
        print(f'  {x} vs {y}: first diff out', first_diff(x, y, 'out'), 'full', first_diff(x, y, 'full'))
    dv = [(r['t'], round(q['v'] - r['v'], 5)) for r, q in zip(rows['delay3'], rows['flipdelay3'])]
    print('  value flip - delay (t, dv) around delivery:', [p for p in dv if 70 <= p[0] <= 80])
    print('  unattributed:', {m: v['unattributed'] for m, v in b.items()})
