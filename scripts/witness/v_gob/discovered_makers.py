"""Infer untried constructor pairs from paid outputs; never install a prediction."""
from collections import Counter, deque
from itertools import permutations
import json
from pathlib import Path
import random
import sys

from .makers import Workshop, Selector, seeds
from .placement import Sites, archive, module, subsets


def mul(law,a,b):
    if law=='cyclic':
        return (a+b)%6
    # Permutations of a triangle: (rotation, reflection).
    return (a%3+(-1 if a>=3 else 1)*(b%3))%3+3*((a//3)^(b//3))


INVERSE = {law:tuple(next(y for y in range(6) if mul(law,x,y)==0) for x in range(6))
           for law in ('cyclic','dihedral')}


def port(seed,law):
    rng = random.Random(701000+seed)
    left,right = (rng.sample(range(6),6) for _ in range(2))
    table = {(i,j):rng.randrange(6) if law=='unstructured' else mul(law,left[i],right[j])
             for i,j in permutations(range(6),2)}
    return table.__getitem__


def close(receipts,law):
    # Observed edge i -> j has label L_i R_j. Alternating paths cancel
    # shared factors; inconsistent cycles reject this candidate algebra.
    edges = [[] for _ in range(12)]
    for (i,j),(z,t) in receipts.items():
        edges[i].append((6+j,z,t))
        edges[6+j].append((i,INVERSE[law][z],t))
    known = {}
    for root in range(6):
        queue = deque([root])
        paths = {root:(0,())}
        while queue:
            i = queue.popleft()
            a,proof = paths[i]
            for j,b,t in edges[i]:
                v = mul(law,a,b)
                if j in paths:
                    if paths[j][0]!=v:
                        return None
                    continue
                paths[j] = v,proof+(t,)
                queue.append(j)
                if j>=6:
                    known[root,j-6] = paths[j]
    return known


class Discovery(Workshop):
    def __init__(self,p,initial,losses,issue,mode,cut=None):
        self.p,self.losses,self.issue,self.mode,self.cut = p,losses,issue,mode,cut
        self.items = {code%3:(code,-i-1) for i,code in enumerate(initial)}
        self.book,self.log = {},[]
        self.omit = None
        self.models = {}

    def forecast(self,pair):
        if self.mode=='blind':
            return None
        if pair in self.book:
            code,t = self.book[pair]
            return code,(t,)
        if self.mode!='infer' or not self.models:
            return None
        readings = [model.get(pair) for model in self.models.values()]
        if None not in readings and len({x[0] for x in readings})==1:
            return readings[0]

    def select(self,t,g,cue,cash,held):
        p,C = self.p,self.p.C
        self.items.pop(self.losses.get(t),None)
        made = None
        self.build_fee = 0
        choices = []
        for x,y in permutations(self.items.values(),2):
            if self.cut in (x[1],y[1]):
                continue
            pair = x[0],y[0]
            pred = None if self.omit==(t,pair) else self.forecast(pair)
            new = pair not in self.book
            if pred and pred[0]%3 in self.items and not new:
                continue
            if not new and len(self.items)==p.capacity:
                continue
            priority = 0 if pred and pred[0]%3 not in self.items else 1 if not pred else 2
            choices.append((priority,not new,pair,(x[1],y[1]),pred))
        if choices and cash>=C.RES+p.gate+C.RENT*len(self.items):
            _,_,pair,parents,pred = min(choices)
            self.build_fee = p.gate
            # No access to the port before committing the payment.
            code = self.issue(pair)
            new = pair not in self.book
            self.book.setdefault(pair,(code,t))
            if new and self.mode=='infer':
                self.models = {law:z for law in INVERSE if (z:=close(self.book,law)) is not None}
            made = dict(pair=pair,parents=parents,code=code,new=new,pred=pred,laws=list(self.models))
            self.items[code%3] = (code,t)
        self.active = {s:Selector(seeds()[s].table,born) for s,(_,born) in self.items.items()}
        options = []
        for ops,assets,transfer in (((),frozenset(),0),*p.paths(g,cue)):
            if len(ops)+int(made is not None)>C.LIMIT or any(a[0] not in self.items for a in assets):
                continue
            left = cash-self.build_fee-transfer-p.gate*len(assets)
            if left<C.RES:
                continue
            for keep in subsets(self.items,p.capacity):
                if left+C.BONUS*bool(ops)-C.RENT*len(keep)>=C.RES:
                    options.append(((bool(ops),len(keep),left),ops,keep))
        _,ops,keep = max(options,key=lambda x:x[0])
        self.items = {s:self.items[s] for s in keep}
        self.live = self.items
        self.log.append(dict(t=t,made=made,kept=list(self.items.values()),writes=[]))
        return ops,()


def play(p,rows,seed,law,start,mode,cut=None,omit=None):
    initial = [i for i in range(3) if i!=start]
    losses = {t:(start+t//6)%3 for t in range(6,48,6)}
    agent = Discovery(p,initial,losses,port(seed,law),mode,cut)
    agent.omit = omit
    flow = p.play(rows,makers=agent)
    return dict(**flow,log=agent.log)


def study():
    reports,examples = [],{}
    with archive(module) as m:
        C = m.C
        for world in ('rich','scarce','switch','uniform','expensive'):
            p = Sites(C,world,(0,1,2),grow=True)
            for seed in range(27200,27216):
                rows = C.run(C.Planner(world,'cold'),world,'cold',seed)['rows']
                for law in ('cyclic','dihedral','unstructured'):
                    for start in range(3):
                        for mode in ('blind','lookup','infer'):
                            f = play(p,rows,seed,law,start,mode)
                            births = {r['t']:r['made'] for r in f['log'] if r['made']}
                            trials = [t for t,z in births.items() if z['new'] and z['pred']]
                            correct = [t for t in trials if births[t]['pred'][0]==births[t]['code']]
                            parents = {i for z in births.values() for i in z['parents']}
                            used = [t for t in correct if t in parents]
                            reports.append(dict(world=world,seed=seed,law=law,start=start,mode=mode,
                                cert=f['stats']['cert'],cost=f['stats']['cost'],issued=len(births),
                                trials=len(trials),correct=len(correct),used=len(used),
                                laws=list(f['log'][max(births)]['made']['laws']) if births else []))
                            for t in used:
                                other = play(p,rows,seed,law,start,mode,cut=t)
                                omit = play(p,rows,seed,law,start,mode,omit=(t,births[t]['pair']))
                                assert f['trace'][:t+1]==other['trace'][:t+1]
                                assert f['trace'][:t]==omit['trace'][:t]
                                delta = [f['stats']['cert']-x['stats']['cert'] for x in (other,omit)]
                                reports[-1].setdefault('cuts',[]).append((t,*delta))
                                if law not in examples or min(delta)>examples[law]['score']:
                                    examples[law] = dict(world=world,seed=seed,start=start,t=t,live=f,
                                                         cut=other,omit=omit,score=min(delta))
            C.Planner.solve.cache_clear()
    return dict(rows=reports,examples=examples)


if __name__=='__main__':
    data = study()
    with Path(sys.argv[1]).open('x',encoding='utf-8') as out:
        json.dump(data,out,separators=(',',':'))
    for law in ('cyclic','dihedral','unstructured'):
        for mode in ('blind','lookup','infer'):
            print(law,mode,Counter({k:sum(r[k] for r in data['rows'] if r['law']==law and r['mode']==mode)
                                   for k in ('cert','cost','issued','trials','correct','used')}))
