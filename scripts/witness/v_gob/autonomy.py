"""Where a gate lives, when it acts, and who can replace it are separate cuts."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from .placement import Sites, RETURN, archive, module, subsets
from .requirements import Stock, need


# Rights enable construction only. Existing hardware, rent and transmission are unchanged.
def rights(gates):
    return sum(1<<site for site in {x[0] for x in gates})


def supplements(masks,own):
    return [s.tools for s in need(Stock(int(m)&~own) for m in masks).minima]


class Boundary:
    def __init__(self,p):
        self.p = p
        self.tasks = list(product(p.C.S.TARGETS,p.C.S.CUES))
        assets = {x for g,c in self.tasks for _,gates,_ in p.paths(g,c) for x in gates}
        self.index = {frozenset(v):i for i,v in enumerate(subsets(assets,p.capacity))}
        rows,starts,loss = [],[],[]
        for held in self.index:
            loss.append([self.index[held-{x}] for x in sorted(held)]+[self.index[held]]*(4-len(held)))
            for g,c in self.tasks:
                starts.append(len(rows))
                for _,gates,fee in p.paths(g,c):
                    missing = gates-held
                    cost = p.C.PLAN+fee+p.gate*len(missing)
                    for keep in subsets(held|gates,p.capacity):
                        rows.append((rights(missing),cost,len(keep)*p.C.RENT,self.index[frozenset(keep)]))
        self.mask,self.cost,self.rent,self.dest = np.asarray(rows,dtype=np.int32).T
        self.starts,self.loss = np.array(starts),np.array(loss)

    def solve(self,grant,shock,targets=None):
        # Least required carry at the start of every future round. CAP+1 is impossible.
        C = self.p.C
        allowed = [i for i,(g,_) in enumerate(self.tasks) if targets is None or g in targets]
        columns = []
        for mask in range(8):
            cost = np.where(self.mask & ~mask,C.CAP+1,self.cost)
            carry = np.full(len(self.index),C.RES,dtype=np.int32)
            while True:
                opening = cost+np.maximum(C.RES,carry[self.dest]+self.rent-C.BONUS)
                best = np.minimum.reduceat(opening,self.starts).reshape(len(self.index),-1)
                worst = best[:,allowed].max(axis=1)
                if shock:
                    worst = worst[self.loss].max(axis=1)
                nxt = np.where(worst>C.CAP,C.CAP+1,np.maximum(C.RES,worst-grant))
                if np.array_equal(nxt,carry):
                    break
                carry = nxt
            columns.append(carry)
        return np.stack(columns,axis=1)

    def act(self,g,cue,cash,held,mask,table,after=None):
        # Select an actual witness from the solved viability domain.
        p,C = self.p,self.p.C
        choices = []
        for ops,gates,fee in p.paths(g,cue):
            if rights(gates-held) & ~mask:
                continue
            cost = fee+p.gate*len(gates-held)
            if cash-cost<C.RES:
                continue
            for keep in subsets(held|gates,p.capacity):
                rent = C.RENT*len(keep)
                left = min(C.CAP,cash-cost+C.BONUS-rent)
                if left>=C.RES:
                    viable = left>=table[self.index[frozenset(keep)],mask if after is None else after]
                    choices.append((not viable,cost+rent,ops,keep))
        return min(choices)[2:] if choices else ((),())


def experiment(graph,table):
    p,C = graph.p,graph.p.C
    rows = C.run(C.Planner('rich','cold'),'rich','cold',27200)['rows']
    def play(repair,loss):
        def policy(t,g,cue,cash,held):
            # The first grant permits construction. Thereafter a missing port
            # can be rebuilt only by the arm retaining that right.
            mask = 5 if t==0 or (repair and RETURN not in held) else 1
            return graph.act(g,cue,cash,held,mask,table,after=1)
        return p.play(rows,remove=(2,RETURN) if loss else None,policy=policy)
    intact = play(False,False)
    assert intact==play(True,False)
    cut,repaired = play(False,True),play(True,True)
    assert intact['trace'][:2]==cut['trace'][:2]==repaired['trace'][:2]
    return dict(intact=intact,without_right=cut,with_right=repaired)


def study():
    records = []
    with archive(module) as m:
        C = m.C
        for world in ('rich','scarce','expensive'):
            p = Sites(C,world,(0,1,2),grow=True)
            graph = Boundary(p)
            for targets in (None,(7,)):
                for shock in (False,True):
                    table = graph.solve(p.grant,shock,targets)
                    if world=='rich' and targets is None and not shock:
                        flows = experiment(graph,table)
                    empty = table[0]
                    records.append(dict(world=world,targets=targets,shock=shock,empty=empty.tolist(),
                        port=table[graph.index[frozenset([RETURN])]].tolist(),
                        viable=(table<=C.CAP).sum(axis=0).tolist(),
                        minimum=supplements(np.flatnonzero(empty<=4),0)))
    return dict(records=records,flows=flows)


if __name__=='__main__':
    data = study()
    with Path(sys.argv[1]).open('x',encoding='utf-8') as f:
        json.dump(data,f,indent=2)
    for name,flow in data['flows'].items():
        print(name,flow['stats'],flow['trace'][2])
