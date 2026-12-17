"""Same native factory, real V21 file receipts. Controlled public change demands."""
import json
from hashlib import sha256
from pathlib import Path
import tempfile

import sympy as sp

from .assembly_audit import unpack
from .phase6_cumulative_study import reconcile_v6
from .unified_body import unified_body_type
from .change_program import encode


def check(op, size, word, block=0):
    # Independent direct differentiation of the product, on a nonconstant
    # client. Compare exact polynomials, not just fitted gate samples.
    a, b = sp.symbols('a b')
    base = a**size if block == 0 else b
    client = 1 + a*b + a**2 + b**3
    def diff(x, d):
        g = (a, b)[d]
        return sp.expand(g*(1-g)*sp.diff(x, g))
    expected = base*client
    for d in word:
        expected = diff(expected, d)
    got = 0
    for (i, j, k, u, v), c in op.items():
        assert k == 0
        x = client
        for d in [0]*u + [1]*v:
            x = diff(x, d)
        got += c*a**i*b**j*x
    assert sp.expand(expected - base*got) == 0


def run(runtime, path, mode):
    import witness_use as W
    Body, Port, U, A = runtime
    path.mkdir()
    b, port = Body(path/'body'), Port(path/'port')
    b.init('unified_full', 'factored', wallet=U.P.CAP, policy='retain')
    port.register('contract', W.HERE.parent/'v219_closure/FINAL_CONTRACT.zh.md')
    events = []
    native = mode.startswith("ordinary")
    try:
        for step, (count, order) in enumerate([(8,1),(8,2),(16,2),(24,3),(8,4),(16,5),(24,5)]):
            b.grant(512)
            t = b.issue('contract', count)
            b.dispatch(port, t)
            assert b.commit(port, t)
            if native:
                order = 1
            out = b.change_use(t, None if native else [0]*order,
                               mode=mode.removeprefix('ordinary_'))
            row = b.c.execute("SELECT fee,detail FROM lease WHERE kind='change-use' ORDER BY seq DESC LIMIT 1").fetchone()
            detail = json.loads(row['detail']) if row else {}
            assert out is not None, (step,detail,b.state()[0]['version'])
            assert detail['ticket'] == t and detail['span'] == count
            check(out['op'], count, [0]*order)
            detail.pop('step_id', None)
            events.append(dict(fee=row['fee'], detail=detail, value=encode(out['value'])))
            if step in (1,2,4):
                b.close()
                b = Body(path/'body')
        lowers = [r[0].split(':')[1] for r in b.c.execute(
            "SELECT stage FROM native_compute_log WHERE stage LIKE 'method:%' ORDER BY seq")]
        assert set(lowers) <= {e['detail'].get('publish') for e in events}
        state = sha256()
        for r in b.c.execute("SELECT source,byte_offset,byte_val,loss FROM byte_losses ORDER BY rowid"):
            state.update(str(tuple(r)).encode())
        for data in b.c.execute('SELECT S,J FROM chain WHERE id=1').fetchone():
            state.update(data)
        return dict(events=events, economy=reconcile_v6(b,U.P), native_uses=lowers,
                    state_loss=state.hexdigest())
    finally:
        b.close()
        port.c.close()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root, _ = unpack(Path(tmp))
        runtime = unified_body_type(root)
        reports = {mode:run(runtime,Path(tmp)/mode,mode)
                   for mode in ('learn','fixed','cold','cut','cut_builder','ordinary_learn','ordinary_cold')}
        for group in (list(reports)[:5], list(reports)[5:]):
            for rows in zip(*(reports[k]['events'] for k in group), strict=True):
                assert len({r['detail']['output'] for r in rows}) == 1
        for m, report in reports.items():
            charges = sum(e['fee'] for e in report['events'])
            assert charges == report['economy']['costs']['change-use']
            assert report['economy']['burn']['unreconciled_fee'] == 0
        assert reports['learn']['events'][2]['detail']['transported'] == 2
        assert reports['learn']['events'][3]['detail']['prefix'] == 2
        assert reports['learn']['native_uses']
        for i in (1,3,4,5):
            assert reports['learn']['events'][i]['detail']['builder_from'] == reports['learn']['events'][i-1]['detail']['publish']
            assert 'builder_from' not in reports['cut_builder']['events'][i]['detail']
        assert not reports['cold']['native_uses']
        assert len({r['state_loss'] for r in reports.values()}) == 1
        print(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
