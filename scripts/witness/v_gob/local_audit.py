"""Audit the unfinished LocalRelations against Trails on the published 720 schedules.

Two fresh executions per condition. No intervention in the controller, no
remote traffic. Node counts exclude the optional memo roots unless indicated.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter
import argparse
import json

from .trail_study import Common, environment, Sites, Uses, archive, module


def reachable(diagram, roots):
    seen = set()
    todo = list(roots)
    while todo:
        u = todo.pop()
        if u not in seen:
            seen.add(u)
            todo.extend(v for _, v in diagram.nodes[u])
    return len(seen)


def size(x):
    roots = [x.root, *x.buckets.values()]
    memo = [v for row in x.memo.values() for v in row.values()]
    return dict(width=x.width, allocated=len(x.diagram.nodes),
                base=reachable(x.diagram, roots),
                with_memo=reachable(x.diagram, roots+memo))


def execution_view(q):
    out = {k:v for k,v in q.items() if k not in ('forecasts','weights')}
    count = Counter()
    for pred, weight in zip(q['forecasts'],q['weights'], strict=True):
        count[pred] += weight
    assert sum(count.values()) == q['before']
    return out, count


def compare(uses,rows,reference):
    seed,start,law = (reference[k] for k in ('seed','start','law'))
    initial = [i for i in range(3) if i!=start]
    loss = {t:(start+t//6)%3 for t in range(6,48,6)}
    logs = {}
    report = {k:reference[k] for k in ('world','seed','start','law')}
    for mode in (('local','trails') if seed%2 else ('trails','local')):
        a = Common(uses,initial,loss,environment(seed,law,initial),mode)
        t = perf_counter()
        flow = uses.p.play(rows,makers=a)
        report[mode] = perf_counter()-t
        logs[mode] = flow, a.log
        if mode=='local':
            report['final'] = size(a.trails)
    old, ref = logs['trails']
    new, obs = logs['local']
    assert old==new and len(ref)==len(obs)==48, report
    for x,y,record in zip(ref,obs,reference['steps'],strict=True):
        assert execution_view(x)==execution_view(y), (report,x['t'])
        assert [x['before'],len(x['weights']),x['after'],x['retention']]==record, report
    for k in ('cert','cost'):
        assert new['stats'][k]==reference[k]
        report[k]=reference[k]
    return report


def peak_trace(uses,rows):
    a = Common(uses,[0,1],{t:(2+t//6)%3 for t in range(6,48,6)},
               environment(27210,'dihedral',[0,1]),'local')
    history = []
    select = a.select
    def measured(t,*args):
        result = select(t,*args)
        history.append(dict(t=t,**size(a.trails)))
        return result
    a.select = measured
    uses.p.play(rows,makers=a)
    return history


def study():
    root = Path(__file__).resolve().parents[3]
    ref = root/'results/published/v_gob_trails_20261213.json'
    paths = [ref,*sorted(Path(__file__).parent.glob('*.py'))]
    def signatures():
        return {p.name:sha256(p.read_bytes()).hexdigest() for p in paths}
    sources = signatures()
    data = json.loads(ref.read_bytes())
    baseline = {(x['world'],x['seed'],x['law'],x['start']):x for x in data}
    assert len(baseline)==len(data)==720
    results = []
    with archive(module) as m:
        C = m.C
        for world in ('rich','scarce','switch','uniform','expensive'):
            uses = Uses(Sites(C,world,(0,1,2),grow=True))
            for seed in range(27200,27216):
                rows = C.run(C.Planner(world,'cold'),world,'cold',seed)['rows']
                for law,start in product(('cyclic','dihedral','unstructured'),range(3)):
                    results.append(compare(uses,rows,baseline.pop((world,seed,law,start))))
                if world=='uniform' and seed==27210:
                    peak = peak_trace(uses,rows)
            C.Planner.solve.cache_clear()
            print(world,len(results),flush=True)
    assert not baseline and sources==signatures()
    return dict(sources=sources,peak=peak,rows=results,
                totals={k:sum(x[k] for x in results) for k in ('cert','cost','trails','local')})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    data=study()
    print(data['totals'],data['peak'][39],data['peak'][-1])
    with parser.parse_args().out.open('x',encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False,separators=(',',':'))
        f.write('\n')

