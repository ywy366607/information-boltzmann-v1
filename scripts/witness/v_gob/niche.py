"""A paid request can hold the world's arrangement until the next visit."""
from collections import deque
import json
import numpy as np
from .confluence import Route, simulate, carrier, compile_cycle, PROBE, UNIT


class Choice:
    def __init__(self, mode, seed):
        self.mode = mode
        self.rng = np.random.default_rng(seed+91000)
        self.pending = {}
        self.history = {}
        self.paid = set()

    def preview(self, g, x, order):
        if g not in self.pending:
            return order
        _,feature,_ = self.pending[g]
        first = 1 << x.index(feature)
        return (first,) + tuple(w for w in order if w != first)

    def settle(self, wallet, t, g, x, winner, order, depth):
        origin,feature,previous = self.pending.pop(g,(None,None,0))
        rank = order.index(winner)+1
        choices = (2,3) if self.mode=='adapt' else (2,)
        if previous:
            # The target's actual position determines its rank in both orders.
            gain = PROBE*(rank-depth)-previous*UNIT
            self.history.setdefault((g,previous),deque(maxlen=8)).append(gain)
        options = [fee for fee in choices if wallet.can(fee*UNIT)]
        fee = 0
        if self.mode in ('bind','hold'):
            ask = 2 if self.mode=='bind' else 3
            fee = ask if wallet.can(ask*UNIT) else 0
        elif self.mode in ('adapt','passive') and options:
            missing = [a for a in options if (g,a) not in self.history]
            if missing:
                fee = missing[0]
            elif self.rng.random()<.15:
                fee = int(self.rng.choice(options))
            else:
                fee = max([0,*options],key=lambda a: np.mean(self.history[g,a]) if a else 0.)
        if fee:
            wallet.pay('bind',2*UNIT)
            self.pending[g] = (t,x[winner.bit_length()-1],fee)
            if fee==3:
                wallet.pay('hold',UNIT)
                self.paid.add(g)
        return dict(goal=g,origin_use=origin,paid=fee,used_fee=previous,
                    native_rank=rank,match=feature==x[winner.bit_length()-1] if previous else None)


def schedule(seed, mode, paid, span=240):
    rng = np.random.default_rng(seed)
    other = int(rng.integers(1,3))
    for t in range(span*3):
        x = tuple(map(int,rng.permutation([1,2,3])))
        k = int(rng.integers(1,3))
        tie = tuple(map(int,rng.permutation([1,2,4])))
        flip, g = rng.random(), int(rng.choice([2,4]))
        base = [1,2,4]
        if t%4==3:
            g = 1
            enabled = mode(t) if callable(mode) else mode=='causal' or (mode=='switch' and t//span!=1)
            if flip>=.5 and not (enabled and g in paid):
                other = 3-other
            base[0],base[other] = base[other],base[0]
        paid.discard(g)
        yield dict(t=t,x=x,y=x[k:]+x[:k],tie=tie,g=g,actual=tuple(base[i-1] for i in x),phase=t//span)


def study():
    live,b = carrier()
    plans = compile_cycle()
    for seed in range(401,407):
        for mode in ('direct','bind','hold','passive','adapt'):
            for world in (('sham','causal','switch') if mode in ('hold','adapt') else ('all',)):
                agent = Choice(mode,seed)
                b.A.schedule = lambda *_: schedule(seed,world,agent.paid)
                rows = list(simulate(live,b,dict(seed=seed,variant='live',cap=22,grant=21),
                                     Route(produce=False),plans,niche=agent))
                for phase in range(3):
                    stream = [r for r in rows if r['phase']==phase]
                    returns = [r for r in stream if r['goal']==1]
                    yield dict(seed=seed,mode=mode,world=world,phase=phase,
                               bill=sum(r['cost'] for r in stream),nll=sum(r['loss'] for r in stream),
                               probes=sum(r['depth'] for r in stream),mincash=min(r['cash'] for r in stream),
                               binds=sum(r['paid']>0 for r in stream),holds=sum(r['paid']==3 for r in stream),
                               target_holds=sum(r['paid']==3 for r in returns),
                               blocks=[sum(r['paid']==3 for r in returns[j:j+15]) for j in range(0,60,15)],
                               honored=sum(r['used_fee']==3 and r['match'] for r in returns),
                               delivered=sum(r['used_fee']==3 for r in returns),
                               pending=len(agent.pending) if phase==2 else None)


if __name__=='__main__':
    print(json.dumps(list(study()),indent=2))
