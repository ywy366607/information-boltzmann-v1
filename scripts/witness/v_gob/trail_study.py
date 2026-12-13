"""Matched execution of explicit explanations and shared trails."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

from .common_objects import Common, environment, Sites, Uses, archive, module


def compare(uses,rows,seed,law,start):
    initial = [i for i in range(3) if i!=start]
    loss = {t:(start+t//6)%3 for t in range(6,48,6)}
    result = dict(seed=seed,law=law,start=start)
    logs = {}
    for mode in (('probe','trails') if seed%2 else ('trails','probe')):
        a = Common(uses,initial,loss,environment(seed,law,initial),mode)
        begin = perf_counter()
        flow = uses.p.play(rows,makers=a)
        result[mode] = perf_counter()-begin
        logs[mode] = flow,a.log
        if a.trails:
            result.update(reopens=a.trails.reopens,reused=a.trails.reused)
    old,reference = logs['probe']
    new,compressed = logs['trails']
    assert old==new
    for x,y in zip(reference,compressed):
        assert all(x[k]==y[k] for k in x if k!='forecasts')
        counts = Counter()
        for mark,mass in zip(y['forecasts'],y['weights']):
            counts[mark] += mass
        assert counts==Counter(x['forecasts'])
    result.update(cert=new['stats']['cert'],cost=new['stats']['cost'],
                  steps=[(x['before'],len(x['weights']),x['after'],x['retention']) for x in compressed])
    return result


def study():
    with archive(module) as m:
        C = m.C
        for world in ('rich','scarce','switch','uniform','expensive'):
            uses = Uses(Sites(C,world,(0,1,2),grow=True))
            for seed in range(27200,27216):
                rows = C.run(C.Planner(world,'cold'),world,'cold',seed)['rows']
                for law,start in product(('cyclic','dihedral','unstructured'),range(3)):
                    yield dict(world=world,**compare(uses,rows,seed,law,start))
            C.Planner.solve.cache_clear()


if __name__=='__main__':
    results = list(study())
    with Path(sys.argv[1]).open('x',encoding='utf-8') as out:
        json.dump(results,out,separators=(',',':'))
    print(len(results),{k:sum(x[k] for x in results) for k in ('cert','cost','probe','trails','reopens','reused')})
    print('calls',list(map(sum,zip(*(step for x in results for step in x['steps'])))))
    print('peak',[(x['probe'],x['trails'],x['steps'][39:42]) for x in results if max(t[0] for t in x['steps'])==479])
