"""Local availability at eligible choices, retaining the original paid learner."""
from collections import defaultdict
import json
import numpy as np
from .duration import Duration
from .recheck import schedule, carrier, simulate, compile_cycle, Route, PROBE


def spend(d, choice):
    new = .81*d
    new[choice] += .31*(1-d[choice])
    return new


class Pool(Duration):
    def __init__(self, arm, seed):
        super().__init__(arm,seed)
        self.deficit = defaultdict(lambda:np.zeros(2))
        self.changes = 0

    def prefer_request(self,g,price,fallback):
        d = self.deficit[g]
        margin = price-fallback
        if self.arm in ('local','finite','opening'):
            if self.arm!='opening' or (g,3) not in self.history:
                margin += .7*PROBE*(d[0]-d[1])
        request = margin>0
        self.changes += int(request != (price>fallback))
        i = int(request)
        if self.arm=='content':
            # Intervene on the stored response hypotheses rather than their priority.
            self.states[g] = .5+(1-d[i])*(self.states[g]-.5)
        if self.arm=='finite':
            spent = np.rint(16*d).astype(int)
            new = spent-self.rng.binomial(spent,.19)
            new[i] += self.rng.binomial(16-spent[i],.31)
            self.deficit[g] = new/16
        else:
            self.deficit[g] = spend(d,i)
        return request


def study():
    live,b = carrier()
    plans = compile_cycle()
    for seed in range(421,427):
        for name,world in [('switch','switch'),('rapid',lambda t:t//28%2==0),
                           ('abrupt',lambda t:not (120<=t<240 or 312<=t<420))]:
            for arm in ('learn','local','finite','content','opening'):
                agent = Pool(arm,seed)
                b.A.schedule=lambda *_: schedule(seed,world,agent.paid,196)
                rows=list(simulate(live,b,dict(seed=seed,variant='live',cap=22,grant=21),
                                   Route(produce=False),plans,niche=agent))
                issued=[r['t'] for r in rows if r['goal']==1 and r['paid']==3]
                yield dict(seed=seed,world=name,arm=arm,changes=agent.changes,
                           first=issued[:1],requests=len(issued),cost=sum(r['cost'] for r in rows),
                           probes=sum(r['depth'] for r in rows),loss=sum(r['loss'] for r in rows))


if __name__=='__main__':
    print(json.dumps(list(study()),indent=2))
