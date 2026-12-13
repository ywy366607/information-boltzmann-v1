"""A single expression grammar on a link. Only the position of inputs is given."""
from collections import Counter, deque
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import sys

from .living_domains import archive, module, frontier, winner


@lru_cache(None)
def expressions(goal, local, end):
    # Instructions (site, a, b) produce a XOR b; b=0 routes a across the link.
    if goal.bit_count()==1:
        return ((),) if bool(local & goal)==end else (((end,goal,0),),)
    plans = []
    for a in range(1,goal):
        b = goal ^ a
        if a>=b or a&b:
            continue
        for site in (0,1):
            for x in expressions(a,local,site):
                for y in expressions(b,local,site):
                    cross = () if site==end else ((end,goal,0),)
                    plans.append(x+y+((site,a,b),)+cross)
    return tuple(plans)


def subsets(items,capacity):
    for n in range(min(capacity,len(items))+1):
        yield from combinations(sorted(items),n)


RETURN = (2,0,0)  # One reusable outbound port; its payload is never stored.


class Sites:
    def __init__(self,C,world,allowed=(0,1),shared=False,one_way=False,reverse=False,
                 grow=False):
        self.C = C
        self.gate,self.link,self.grant,_ = C.WORLDS[world]
        self.allowed,self.shared,self.grow = allowed,shared,grow
        self.one_way,self.reverse = one_way,reverse
        self.capacity = 3
        self.paths = lru_cache(None)(self.paths)
        self.tail = lru_cache(None)(self.tail)
        self.offers = lru_cache(None)(self.offers)

    def asset(self,op):
        site,_,b = op
        if b:
            return op
        if self.grow and site==0:
            return RETURN

    def paths(self,g,cue):
        # Shared access: the source still has a copy of the delivered cue.
        variants = (cue,0) if self.shared else (cue,)
        paths = dict.fromkeys(ops for mask in variants for ops in expressions(g,mask,1)
                              if len(ops)<=self.C.LIMIT and not (self.one_way and
                                  any(site==0 and b==0 for site,_,b in ops)))
        return tuple((ops,frozenset(filter(None,map(self.asset,ops))),sum(i[2]==0 for i in ops)*self.link)
                     for ops in (reversed(paths) if self.reverse else paths))

    def tail(self,balance,kept):
        C = self.C
        available = min(C.CAP,balance+self.grant)-C.PLAN-C.RES
        def value(g,cue):
            cost = min(transfer+self.gate*len(gates-kept) for _,gates,transfer in self.paths(g,cue))
            return (C.REWARD-cost if cost<=available else 0)-C.PLAN
        return tuple(9*sum(value(g,cue) for cue in C.S.CUES) for g in C.S.TARGETS)

    def offers(self,g,cue,cash,held):
        C = self.C
        def candidates():
            for ops,gates,transfer in (((),frozenset(),0),*self.paths(g,cue)):
                cost = transfer+self.gate*len(gates-held)
                if cash-cost<C.RES:
                    continue
                keepable = {i for i in held|gates if i[0] in self.allowed}
                for keep in subsets(keepable,self.capacity):
                    rent = len(keep)*C.RENT
                    left = cash-cost+C.BONUS*bool(ops)-rent
                    if left<C.RES:
                        continue
                    kept = frozenset(keep)
                    reward = C.REWARD*bool(ops)-cost-rent
                    v = tuple(10*len(C.S.CUES)*reward+x for x in self.tail(min(C.CAP,left),kept))
                    yield v,(ops,keep)
        return frontier(candidates())

    def play(self,source,remove=None,change=None,policy=None,makers=None):
        C,S = self.C,self.C.S
        wallet,held,history = 4,frozenset(),deque(maxlen=8)
        trace,stats = [],Counter()
        for row in source:
            t,g,cue = row['t'],row['g'],row['cue']
            if remove and t==remove[0]:
                held = held-{remove[1]}
            cash = min(C.CAP,wallet+self.grant)-C.PLAN
            w = tuple(1+history.count(m)+int(g==m) for m in S.TARGETS)
            planner = change[1] if change and t>=change[0] else self
            if makers is not None:
                ops,keep = makers.select(t,g,cue,cash,held)
            elif policy is None:
                _,(ops,keep) = winner(planner.offers(g,cue,cash,held),w)
            else:
                ops,keep = policy(t,g,cue,cash,held)
            history.append(g)
            # Reveal the sampled law only to the two local execution ports.
            f = row['f']
            local = [{m:S.parity(m&f) for m in S.P if m!=cue or planner.shared},{}]
            mu = S.prior()
            if cue:
                local[1][cue] = S.parity(cue&f)
                mu = S.receipt(mu,cue,local[1][cue])
            receipts,used = [],[]
            ready = set(held)
            debit = C.PLAN + (makers.build_fee if makers is not None else 0)
            for site,a,b in ops:
                gate = planner.asset((site,a,b))
                if gate is not None:
                    if makers is not None and gate not in ready:
                        gate = makers.install(gate)
                    debit += 0 if gate in ready else planner.gate
                    stats['reuse' if gate in ready else 'make'] += 1
                    ready.add(gate)
                if b:
                    used.append(gate)
                    local[site][a^b] = local[site][a]^local[site][b]
                else:
                    y = local[1-site][a]
                    local[site][a] = y
                    debit += self.link
                    receipts.append((site,a,y))
                    if site:
                        mu = S.receipt(mu,a,y)
            cert = S.certificate(mu,lambda x:S.parity(x&g))
            assert (cert is not None)==bool(ops)
            if ops:
                assert local[1][g]==cert==S.parity(f&g)
            assert cash-debit+C.PLAN>=C.RES
            debit += C.RENT*(len(keep)+(len(makers.live) if makers is not None else 0))
            wallet = min(C.CAP,cash+C.PLAN-debit+C.BONUS*bool(ops))
            assert wallet>=C.RES
            stats.update(tasks=1,cert=int(bool(ops)),cost=debit,transfers=len(receipts),
                         internal=sum(i[0]==1 for i in keep),external=sum(i[0]==0 for i in keep),
                         mixed=int(len({i[0] for i in used})==2))
            trace.append(dict(t=t,g=g,cue=cue,weights=w,opening=cash+C.PLAN,held=sorted(held),
                              ops=ops,keep=keep,receipts=receipts,answer=cert,wallet=wallet,cost=debit))
            held = frozenset(keep)
        return dict(stats=stats,trace=trace)


def study():
    result = []
    with archive(module) as m:
        C = m.C
        for world in ('rich','scarce','switch','uniform','expensive'):
            arms = dict(joint=Sites(C,world),inside=Sites(C,world,(1,)),outside=Sites(C,world,(0,)),
                        cold=Sites(C,world,()),shared=Sites(C,world,shared=True),
                        one_way=Sites(C,world,one_way=True),reversed=Sites(C,world,reverse=True))
            for seed in range(27200,27208):
                # No policy receives the original actions, hidden mode, or later rows.
                source = C.run(C.Planner(world,'cold'),world,'cold',seed)['rows']
                flows = {k:p.play(source) for k,p in arms.items()}
                if world=='expensive' and seed==27203:
                    local = arms['one_way']
                    flows['open15'] = local.play(source,change=(15,arms['joint']))
                    flows['cut16'] = local.play(source,remove=(16,(1,2,5)))
                    flows['open15_cut16'] = local.play(source,change=(15,arms['joint']),remove=(16,(0,2,5)))
                result.append(dict(world=world,seed=seed,flows=flows))
            C.Planner.solve.cache_clear()
    return result


if __name__=='__main__':
    data = study()
    with Path(sys.argv[1]).open('x',encoding='utf-8') as f:
        json.dump(data,f,separators=(',',':'))
    for name in data[0]['flows']:
        print(name,sum((x['flows'][name]['stats'] for x in data),Counter()))
