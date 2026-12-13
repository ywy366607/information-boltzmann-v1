"""First intervention on new targets, from paid evidence on older relatives."""
from collections import Counter
import json
import numpy as np
from .duration import Duration
from .confluence import carrier, compile_cycle, Route, simulate, PROBE, UNIT


class Transfer(Duration):
    def __init__(self, arm, seed):
        super().__init__('learn',seed)
        self.policy = arm
        self.tries = Counter()
        self.capacity = {}
        self.donor = {}

    def first_request(self,g,price,fallback):
        if g in (1,3):
            return True  # same paid initial exposure for all arms
        if g not in (5,7):
            return price>fallback
        self.tries[g] += 1
        if self.policy in ('transfer','proposal'):
            # Same public family. Replace only the prior at an eligible cold choice.
            p = self.donor[g-4]
            high = PROBE*np.mean(self.ranks[g])-3*UNIT
            low = np.mean(self.history[g,2])-UNIT
            return p*high+(1-p)*low>fallback or (self.policy=='proposal' and price>fallback)
        if self.policy=='forced':
            return True
        if self.policy=='random':
            return price>fallback or self.rng.random()<.032
        if self.policy=='refractory':
            return price>fallback or self.tries[g]==2
        if self.policy=='fatigue':
            h = self.capacity.get(g,1.)
            self.capacity[g] = h+.19*(1-h)-.31*h
            return price+.7*PROBE*(1-h)>fallback
        return price>fallback


def family(seed,paid,reverse,span=240):
    rng = np.random.default_rng(seed)
    slot = {g:int(rng.integers(1,3)) for g in (1,3,5,7)}
    for t in range(2*span):
        x = tuple(map(int,rng.permutation([1,2,3])))
        k = int(rng.integers(1,3))
        tie = tuple(map(int,rng.permutation([1,2,4])))
        flip, g = rng.random(), int(rng.choice([2,4]))
        base = [1,2,4]
        if t%4==3:
            g = 1+2*((t//4)%2)+4*(t>=span)
            works = (g%4==1) ^ bool(seed%2) ^ (reverse and t>=span)
            if flip>=.5 and not (works and g in paid):
                slot[g] = 3-slot[g]
            base[0] = g
            base[0],base[slot[g]] = base[slot[g]],base[0]
        paid.discard(g)
        yield dict(t=t,x=x,y=x[k:]+x[:k],tie=tie,g=g,phase=t//span,
                   actual=tuple(base[i-1] for i in x))


def study(arms=('local','transfer','random','refractory','fatigue','forced')):
    live,b = carrier()
    plans = compile_cycle()
    for seed in range(431,437):
        for reverse in (False,True):
            for arm in arms:
                agent = Transfer(arm,seed)
                b.A.schedule = lambda *_: family(seed,agent.paid,reverse)
                meta = dict(seed=seed,variant='family',cap=22,grant=21)
                rows = []
                for r in simulate(live,b,meta,Route(produce=False),plans,niche=agent):
                    rows.append(r)
                    if r['t']==239:
                        agent.donor = {g:agent.belief[g] for g in (1,3)}
                first = {}
                for g in (5,7):
                    visits = [r for r in rows if r['goal']==g]
                    holds = [i+1 for i,r in enumerate(visits) if r['paid']==3]
                    works = (g%4==1)^bool(seed%2)^reverse
                    first['active' if works else 'inert'] = dict(goal=g,prior=agent.donor[g-4],
                        first=min(holds,default=None),requests=len(holds),eligible=agent.tries[g])
                part = rows[240:]
                yield dict(seed=seed,reverse=reverse,arm=arm,prefix=sum(r['cost'] for r in rows[:240]),
                           cost=sum(r['cost'] for r in part),probes=sum(r['depth'] for r in part),
                           nll=sum(r['loss'] for r in part),**first)


if __name__=='__main__':
    print(json.dumps(list(study()),indent=2))
