"""Price one more intervention by the choice its outcome can change."""
from collections import defaultdict, deque
import json
import numpy as np
from .niche import Choice, schedule, PROBE, UNIT
from .confluence import Route, simulate, carrier, compile_cycle


class Recheck(Choice):
    def __init__(self, mode, seed):
        super().__init__(mode,seed)
        self.belief = defaultdict(lambda: .5)
        self.ranks = defaultdict(lambda: deque(maxlen=16))

    def predict(self, g, p, observation):
        if observation is not None:
            p = 2*p/(1+p) if observation else 0.
        return .04+.92*p

    def first_request(self, g, price, fallback):
        return self.mode=='first' or price>fallback

    def prefer_request(self, g, price, fallback):
        if (g,3) not in self.history:
            return self.first_request(g,price,fallback)
        return price>fallback

    def choose_request(self, g, price, fallback, high, low):
        return self.prefer_request(g,price,fallback)

    def choose_fee(self, wallet, g, price, fallback, high, low):
        if wallet.can(2*UNIT) and (g,2) not in self.history:
            return 2
        if wallet.can(3*UNIT) and self.choose_request(g,price,fallback,high,low):
            return 3
        return 2 if wallet.can(2*UNIT) and fallback>0 else 0

    def binding_gains(self, g):
        return self.history.get((g,2),[0])

    def settle(self, wallet, t, g, x, winner, order, depth):
        origin, feature, previous = self.pending.pop(g,(None,None,0))
        rank = order.index(winner)+1
        self.ranks[g].append(rank-1)
        p = self.belief[g]
        match = feature == x[winner.bit_length()-1] if previous else None
        if previous:
            gain = PROBE*(rank-depth)-previous*UNIT
            self.history.setdefault((g,previous),deque(maxlen=8)).append(gain)
        p = self.predict(g,p,match if previous==3 else None)
        self.belief[g] = p
        high = PROBE*np.mean(self.ranks[g])-3*UNIT
        low = np.mean(self.binding_gains(g))-UNIT
        fallback = max(0.,low+UNIT)
        value = p*high+(1-p)*low
        # Conditional on success, the next choice can improve. Failures go to fallback.
        good = .04+.92*(2*p/(1+p))
        future = lambda q: max(fallback,q*high+(1-q)*low)
        info = (1+p)/2*future(good)+(1-p)/2*future(.04)-future(.04+.92*p)
        price = value + (0 if self.mode=='myopic' else max(0.,info))
        fee = self.choose_fee(wallet,g,price,fallback,high,low)
        if fee:
            wallet.pay('bind',2*UNIT)
            self.pending[g] = (t,x[winner.bit_length()-1],fee)
            if fee==3:
                wallet.pay('hold',UNIT)
                self.paid.add(g)
        return dict(goal=g,paid=fee,used_fee=previous,match=match,origin_use=origin,
                    check=bool(fee==3 and value<=fallback))


def study():
    live,b = carrier()
    plans = compile_cycle()
    for seed in range(411,417):
        for mode in ('direct','adapt','myopic','recheck'):
            for world in (('all',) if mode=='direct' else ('causal','sham','switch')):
                cls = Choice if mode in ('direct','adapt') else Recheck
                agent = cls(mode,seed)
                b.A.schedule = lambda *_: schedule(seed,world,agent.paid,span=196)
                rows = list(simulate(live,b,dict(seed=seed,variant='live',cap=22,grant=21),
                                     Route(produce=False),plans,niche=agent))
                for phase in range(3):
                    part = [r for r in rows if r['phase']==phase]
                    visits = [r for r in part if r['goal']==1]
                    holds = [i for i,r in enumerate(visits) if r['paid']==3]
                    yield dict(seed=seed,world=world,mode=mode,phase=phase,holds=holds,
                               checks=sum(r.get('check',False) for r in part),
                               bill=sum(r['cost'] for r in part),probes=sum(r['depth'] for r in part),
                               loss=sum(r['loss'] for r in part),mincash=min(r['cash'] for r in part))


if __name__=='__main__':
    print(json.dumps(list(study()),indent=2))
