"""World-only intervention. Same public target, marginals and action costs."""
import json
import numpy as np
from .confluence import Route, carrier, compile_cycle, simulate


def world(seed, interval, persistence, steps):
    rng = np.random.default_rng(seed)
    other = int(rng.integers(1,3))
    for t in range(steps):
        x = tuple(map(int,rng.permutation([1,2,3])))
        k = int(rng.integers(1,3))
        y = x[k:]+x[:k]
        tie = tuple(map(int,rng.permutation([1,2,4])))
        flip, goal = rng.random(), int(rng.choice([2,4]))
        rare = t%interval == interval-1
        base = [1,2,4]
        if rare:
            if flip >= persistence:
                other = 3-other
            base[0],base[other] = base[other],base[0]
            goal = 1
        yield dict(t=t,x=x,y=y,tie=tie,g=goal,actual=tuple(base[i-1] for i in x),
                   phase='return' if rare else 'background')


def run(live,b,plans,seed,interval,persistence,steps=240,recall=True,omit=()):
    b.A.schedule = lambda *_: world(seed,interval,persistence,steps)
    route = Route(recall=recall,produce=recall)
    return list(simulate(live,b,dict(seed=seed,variant='pair',cap=22,grant=21),route,plans,omit_call=omit))


def trace(rows):
    levels = {}
    for r in rows:
        if r['used'] is not None and r['native_depth']==3 and r['method']:
            levels[r['t']] = levels.get(r['used'],0)+1
    return levels


def study():
    live,b = carrier()
    plans = compile_cycle()
    best = []
    results = []
    for interval in [2,4,8]:
        for p in (0,.5,.75,1):
            for seed in range(391,397):
                args = (live,b,plans,seed,interval,p)
                rows = run(*args)
                direct = run(*args,recall=False)
                levels = trace(rows)
                longest = max(levels.values(),default=0)
                if longest>len(best):
                    i = max(levels,key=levels.get)
                    best = []
                    while i in levels:
                        best.insert(0,i)
                        i = rows[i]['used']
                    selected = (args,rows)
                results.append(dict(interval=interval,p=p,seed=seed,levels=levels,
                    max_depth=longest,binds=sum(bool(x['method']) for x in rows),
                    saved=sum(y['depth']-x['depth'] for x,y in zip(rows,direct)),
                    net=sum(y['cost']-x['cost'] for x,y in zip(rows,direct)),
                    loss_gain=sum(y['loss']-x['loss'] for x,y in zip(rows,direct))))
    args,rows = selected
    cuts = []
    for t in best:
        cut = run(*args,omit=(t,))
        assert cut[t]['depth']==3 and not cut[t]['method']
        cuts.append(dict(t=t,from_ticket=rows[t]['used'],depth=rows[t]['depth'],
                         cost=rows[t]['cost'],cut_cost=cut[t]['cost'],cut_depth=cut[t]['depth'],
                         phase=rows[t]['phase']))
    return dict(cases=results,chain=dict(seed=args[3],interval=args[4],p=args[5],links=cuts))


if __name__=='__main__':
    print(json.dumps(study(),indent=2))
