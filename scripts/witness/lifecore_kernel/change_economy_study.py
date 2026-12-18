"""Matched output, cash, reopens and endogenous edit-response requests."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256

from .change_program_study import unpack, unified_body_type, reconcile_v6, check
from .change_program import factored_rows, expand_rows, encode
from .strict_budget_partition import ComputeMeter

SCHEDULE = (8,8,16,24,8,16,24)
ORDERS = (1,2,2,3,4,5,5)


def run(runtime, path, mode, spans, public, source='v219_closure/FINAL_CONTRACT.zh.md', *, grant=None, reopen_after=(1,2,4)):
    if grant is None:
        grant = 1024 if source.startswith('v206_postuse/') else 512
    import witness_use as W
    Body, Port, U, _ = runtime
    path.mkdir()
    b, port = Body(path/'body'), Port(path/'port')
    b.init('unified_full','factored',wallet=U.P.CAP,policy='retain')
    events = []
    try:
        port.register('contract', W.HERE.parent/source)
        for i,n in enumerate(spans):
            b.change_policy = None if public else mode
            b.grant(grant)
            t = b.issue('contract', n)
            b.dispatch(port,t)
            assert b.commit(port,t)
            if mode is None:
                assert not public
                assert not b.c.execute("SELECT 1 FROM lease WHERE kind='change-use'").fetchone()
                assert not b.continuations('change_method')
                credit = b.c.execute("SELECT theta_before,theta_after,grad FROM credit WHERE ticket=?",
                                     (t,)).fetchone()
                events.append(dict(ticket=t,span=n,credit=list(credit) if credit else None))
                if i in reopen_after:
                    b.close()
                    b = Body(path/'body')
                continue
            if public:
                out = b.change_use(t,[0]*ORDERS[i],mode=mode,budget=128)
            row = b.c.execute("SELECT fee,detail FROM lease WHERE kind='change-use' ORDER BY seq DESC LIMIT 1").fetchone()
            e = json.loads(row['detail'])
            assert e['ticket']==t and not e['aborted'] and e.get('output'), e
            if not public:
                from math import exp
                exact = (1/(1+exp(-e['logit']-e['edit'])))**n
                assert abs(e['response']-exact) < 1e-12
            order = len(e['directions'])
            meter = ComputeMeter(100000)
            op = expand_rows(factored_rows(order,[],meter),n,meter)
            from .unified_material import digest,pack
            assert digest(pack(encode(op))) == e['output']
            if public:
                assert op == out['op']
            if mode == 'joint':
                check(op,n,[0]*order)
            e.pop('step_id', None)
            e['fee'] = row['fee']
            events.append(e)
            if i in (1,2,4):
                b.close()
                b = Body(path/'body')
        econ = reconcile_v6(b,U.P)
        assert sum(e.get('fee',0) for e in events) == econ['costs'].get('change-use',0)
        assert econ['burn']['unreconciled_fee']==0
        h = sha256()
        for row in b.c.execute("SELECT source,byte_offset,byte_val,loss FROM byte_losses ORDER BY rowid"):
            h.update(str(tuple(row)).encode())
        for data in b.c.execute('SELECT S,J FROM chain WHERE id=1').fetchone():
            h.update(data)
        return dict(events=events,economy=econ,state_loss=h.hexdigest(),source=source,
                    grant=grant)
    finally:
        b.close()
        port.c.close()


def file_streams(runtime, tmp):
    """Process physical lines, bounded by the existing 24-byte file interface."""
    import witness_use as W
    reports = {}
    for name in ('v209_metageneration','v2128_live_economy','v2133_use_continuation'):
        source = name+'/README.zh.md'
        arms = reports[name] = {}
        def spans():
            with (W.HERE.parent/source).open('rb') as f:
                for _ in range(24):
                    packet = f.readline(24)
                    if not packet:
                        return
                    yield len(packet)
        for mode in ('successor','cut_successor','joint'):
            arms[mode] = run(runtime,Path(tmp)/(name+mode),mode,spans(),False,source,grant=1024)
        assert len({r['state_loss'] for r in arms.values()})==1
        for rows in zip(*(r['events'] for r in arms.values()),strict=True):
            assert len({(r['span'],r['output']) for r in rows})==1
    return reports


def main():
    import sys
    successor = '--successor' in sys.argv
    reports = {}
    with TemporaryDirectory() as tmp:
        root,_ = unpack(Path(tmp))
        runtime = unified_body_type(root)
        if '--files' in sys.argv:
            print(json.dumps(file_streams(runtime,tmp),indent=2))
            return
        for name,spans in [('historical',SCHEDULE),('native',SCHEDULE),('repeat',(16,)*10+SCHEDULE),('independent',(8,16,24)*6),('transfer',(8,16,24)*4+(24,)*12)]:
            if '--no-demand' in sys.argv:
                if name != 'historical':
                    reports[name] = run(runtime,Path(tmp)/name,None,spans,False,
                        {'independent':'v201_credit/COMMON_INVARIANTS.zh.md',
                         'transfer':'v206_postuse/README.zh.md'}.get(name,'v219_closure/FINAL_CONTRACT.zh.md'))
                continue
            arms = reports[name] = {}
            modes = (('successor','cut_successor') if successor else
                     ('joint','discard','always','frozen','open_only','lock_support'))
            for mode in modes:
                report = run(runtime,Path(tmp)/(name+mode),mode,spans,name=='historical',
                             {'independent':'v201_credit/COMMON_INVARIANTS.zh.md',
                              'transfer':'v206_postuse/README.zh.md'}.get(name,'v219_closure/FINAL_CONTRACT.zh.md'))
                arms[mode] = report
            assert len({r['state_loss'] for r in arms.values()})==1
            for rows in zip(*(r['events'] for r in arms.values()), strict=True):
                assert len({r['output'] for r in rows})==1
    print(json.dumps(reports,indent=2))


if __name__=='__main__':
    main()
