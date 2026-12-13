"""Estimate the reliability lifetime from paid observations, per public goal."""
from collections import defaultdict
import json
import numpy as np
from .recheck import Recheck, schedule, simulate, carrier, compile_cycle, Route


def advance(q, w, hazards, observation):
    if observation is not None:
        w *= (1+q)/2 if observation else (1-q)/2
        w /= w.sum()
        q = 2*q/(1+q) if observation else np.zeros_like(q)
    return hazards+(1-2*hazards)*q


class Duration(Recheck):
    hazards = np.array([.005,.01,.02,.04,.08,.16,.32])

    def __init__(self, arm, seed):
        super().__init__('first' if arm=='first' else 'myopic',seed)
        self.arm = arm
        self.states = defaultdict(lambda: np.full(len(self.hazards),.5))
        self.weights = defaultdict(lambda: np.ones(len(self.hazards))/len(self.hazards))
        self.history_weight = {}

    def predict(self,g,p,observation):
        q = self.states[g]
        w = self.weights[g]
        q = advance(q,w,self.hazards,observation)
        self.states[g] = q
        if self.arm=='equal':
            return float(q.mean())
        if g in self.history_weight:
            # Exclude only earlier evidence from the mixing weights. Preserve
            # all current component beliefs, tickets, physical history and wallet.
            w = w/self.history_weight[g]
            w /= w.sum()
        return float(w@q)


def study(arms=('fixed','equal','learn','cut')):
    live,b=carrier()
    plans=compile_cycle()
    for seed in range(421,427):
        for name,world in [('switch','switch'),('rapid',lambda t:t//28%2==0),
                           ('abrupt',lambda t:not (120<=t<240 or 312<=t<420))]:
            for arm in arms:
                agent = Recheck('myopic',seed) if arm=='fixed' else Duration(arm,seed)
                b.A.schedule=lambda *_:schedule(seed,world,agent.paid,196)
                meta=dict(seed=seed,variant='live',cap=22,grant=21)
                rows=[]
                for row in simulate(live,b,meta,Route(produce=False),plans,niche=agent):
                    rows.append(row)
                    if row['t']==293 and arm=='cut':
                        agent.history_weight={g:w.copy() for g,w in agent.weights.items()}
                visits=[r for r in rows if r['goal']==1]
                yield dict(seed=seed,world=name,arm=arm,
                           cost=sum(r['cost'] for r in rows),later=sum(r['cost'] for r in rows[294:]),
                           probes=sum(r['depth'] for r in rows),nll=sum(r['loss'] for r in rows),
                           decisions=[r['paid'] for r in visits],
                           hazard=float(agent.weights[1]@agent.hazards) if arm=='learn' else None)


if __name__=='__main__':
    print(json.dumps(list(study()),indent=2))
