"""A finite, executable example of constructors as products of other constructors."""
from dataclasses import dataclass
from itertools import combinations, product
import json
from pathlib import Path
import sys

from .placement import RETURN, Sites, archive, module, subsets


@dataclass(frozen=True)
class Selector:
    table: tuple
    born: int

    def install(self,a,b):
        # Routing a write to both ends installs a return connection.
        ends = tuple(i for i in (0,1) if self.table[1<<i])
        return RETURN if len(ends)==2 else (ends[0],a,b)

    def combine(self,other,t):
        return Selector(tuple(a^b for a,b in zip(self.table,other.table)),t)


def seeds():
    return tuple(Selector(tuple((x&m).bit_count()%2 for x in range(4)),-1) for m in (1,2,3))


def site(sel):
    return sel.install(1,2)[0]


class Workshop:
    def __init__(self,p,initial,losses,mode='renew',cut=None):
        self.p,self.losses,self.mode,self.cut = p,losses,mode,cut
        self.live = {site(s):s for s in initial}
        self.log = []

    def select(self,t,g,cue,cash,held):
        p,C = self.p,self.p.C
        lost = self.live.pop(self.losses.get(t),None)
        candidates = [(None,None)]
        if self.mode!='blocked':
            for x,y in combinations(self.live.values(),2):
                if self.cut is not None and self.cut in (x.born,y.born):
                    continue
                z = x.combine(y,t)
                if site(z) not in self.live:
                    candidates.append((z,(x.born,y.born)))
        choices = []
        for z,parents in candidates:
            available = self.live.copy()
            if z:
                available[site(z)] = z
            retained = self.live if self.mode=='temporary' else available
            for ops,assets,transfer in (((),frozenset(),0),*p.paths(g,cue)):
                missing = assets-held
                if len(ops)+bool(z)>C.LIMIT or any(a[0] not in available for a in missing):
                    continue
                pay = transfer+p.gate*(len(missing)+bool(z))
                if cash-pay<C.RES:
                    continue
                # Preserve the existing workshop whenever rent can be paid.
                for keep in subsets(retained,p.capacity):
                    if cash-pay+C.BONUS*bool(ops)-C.RENT*len(keep)<C.RES:
                        continue
                    score = (bool(ops),len(keep),-pay,not bool(z))
                    choices.append((score,ops,keep,available,z,parents))
        _,ops,keep,self.active,z,parents = max(choices,key=lambda x:x[0])
        self.live = {i:self.active[i] for i in keep}
        self.build_fee = p.gate if z else 0
        self.log.append(dict(t=t,lost=None if lost is None else lost.born,
                             made=None if not z else site(z),parents=parents,
                             kept={i:s.born for i,s in self.live.items()},writes=[]))
        return ops,()  # Gates are temporary in every arm; only constructors pay rent.

    def install(self,gate):
        maker = self.active[gate[0]]
        built = maker.install(*gate[1:])
        assert built==gate
        self.log[-1]['writes'].append((maker.born,built))
        return built


def run(p,source,initial,losses,mode='renew',cut=None):
    w = Workshop(p,initial,losses,mode,cut)
    flow = p.play(source,makers=w)
    return dict(**flow,births=w.log)


def study():
    rows,example = [],{}
    with archive(module) as m:
        C = m.C
        for world in ('rich','scarce','switch','uniform','expensive'):
            p = Sites(C,world,(0,1,2),grow=True)
            for seed in range(27200,27208):
                source = C.run(C.Planner(world,'cold'),world,'cold',seed)['rows']
                for start in range(3):
                    initial = tuple(s for s in seeds() if site(s)!=start)
                    losses = {t:(start+t//6)%3 for t in range(6,48,6)}
                    for mode in ('renew','temporary','blocked','cut'):
                        flow = run(p,source,initial,losses,'renew' if mode=='cut' else mode,
                                   cut=0 if mode=='cut' else None)
                        births = [e for e in flow['births'] if e['made'] is not None]
                        rows.append(dict(world=world,seed=seed,start=start,mode=mode,
                            cost=flow['stats']['cost'],cert=flow['stats']['cert'],built=len(births),
                            descendants=sum(max(e['parents'])>=0 for e in births),
                            complete=len(flow['births'][-1]['kept'])==3))
                        if world=='rich' and seed==27200 and start==2:
                            example[mode]=flow
            C.Planner.solve.cache_clear()
        p = Sites(C,'rich',(0,1,2),grow=True)
        costs = [min(fee+p.gate*len(gates) for ops,gates,fee in p.paths(g,c)
                     if len(ops)<C.LIMIT) for g,c in product(C.S.TARGETS,C.S.CUES)]
        floor = C.PLAN+p.gate+max(costs)+3*C.RENT-C.BONUS
    return dict(rows=rows,example=example,full_loss_refill=floor)


if __name__=='__main__':
    data = study()
    with Path(sys.argv[1]).open('x',encoding='utf-8') as out:
        json.dump(data,out,separators=(',',':'))
