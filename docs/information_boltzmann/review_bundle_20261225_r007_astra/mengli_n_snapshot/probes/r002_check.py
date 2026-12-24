"""R-002 completeness on a finished life (platform spec 12-25): exactly one issue record per tick;
its bytes are what she chose (the world act's blob for world acts, the internal act's blob for
internal ones, empty for silence); author, rule and digest present; no score fields.

    python probes/r002_check.py LIFE_DIR [LIFE_DIR ...]
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mengli_n.a2_life  # noqa: E402,F401  (puts the pinned world on the path)
from scripts.exam.ledger import Ledger  # noqa: E402

FORBIDDEN = {'v', 'value', 'score', 'advantage', 'logp', 'v_after'}


def check(life: Path) -> list[str]:
    led = Ledger(life / 'ledger', read_only=True)
    by = defaultdict(lambda: defaultdict(list))
    for r in led.effective():
        by[r.tick][r.kind].append(r)
    bad = []
    for t in sorted(t for t in by if by[t].get('obs')):
        iss = by[t].get('issue', [])
        if len(iss) != 1:
            bad.append(f'{t}: {len(iss)} issue records'); continue
        d = iss[0].det
        if FORBIDDEN & set(d) or FORBIDDEN & set(d.get('generator') or {}):
            bad.append(f'{t}: score field in the issue record')
        if not d.get('author') or not d.get('rule') or not d.get('digest'):
            bad.append(f'{t}: author/rule/digest missing')
        data = led.blobs.get(d['blob'])
        internal = by[t].get('internal', [])
        if d['channel'] == 'internal' and internal:
            if data != led.blobs.get(internal[0].det['blob']):
                bad.append(f'{t}: internal bytes differ')
        elif d['channel'] == 'internal':
            if not data.startswith('→我：'.encode('utf-8')):
                bad.append(f'{t}: internal channel without an internal act or →我')
        elif d['channel'] == 'world':
            acts = by[t].get('action', [])
            if not acts or not data:
                bad.append(f'{t}: world issue without an action record')
        elif d['channel'] == 'silence' and data:
            bad.append(f'{t}: silence with bytes')
    return bad


if __name__ == '__main__':
    ok = True
    for p in sys.argv[1:]:
        bad = check(Path(p))
        led = Ledger(Path(p) / 'ledger', read_only=True)
        ch = Counter(r.det['channel'] for r in led.records if r.kind == 'issue')
        print(p, dict(ch), 'problems:', len(bad), bad[:5])
        ok &= not bad
    sys.exit(0 if ok else 1)
