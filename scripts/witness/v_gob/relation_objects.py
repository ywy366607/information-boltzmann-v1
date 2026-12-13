"""Induce substitutable classes from paid, ordered application events."""
from itertools import product
from pathlib import Path
import json
import sys

from .purpose import Purpose, Sites, Uses, archive, module, port, seeds, Selector


def partitions(events,mode='learn'):
    # Events: fresh handle, public mount, ordered parent handles (empty for seeds).
    # Restricted growth strings enumerate partitions up to renaming within a mount.
    def visit(j,labels,rules,counts,limit):
        if j==len(events):
            yield labels,rules
            return
        handle,slot,inputs = events[j]
        pair = tuple(labels[x] for x in inputs)
        if mode=='mount':
            choices = [slot]
        elif pair and pair in rules:
            z = rules[pair]
            choices = [z] if z%3==slot else []
        elif mode=='term':
            choices = [slot+3*counts[slot]]
        else:
            choices = range(slot,slot+3*(counts[slot]+int(sum(counts)<limit)),3)
        for z in choices:
            nxt = counts.copy()
            nxt[slot] = max(nxt[slot],z//3+1)
            yield from visit(j+1,{**labels,handle:z}, {**rules,pair:z} if pair else rules,nxt,limit)
    for limit in range(len({s for _,s,_ in events}),len(events)+1):
        result = visit(0,{},{},[0]*3,limit)
        first = next(result,None)
        if first is not None:
            yield first
            yield from result
            return
    raise ValueError('identical histories produced incompatible observations')


def partition(events,mode='learn'):
    return next(partitions(events,mode))


def environment(seed,law,initial):
    issue = port(seed,law)
    # Only the environment can dereference an instance to its hidden code.
    hidden = {-i-1:code for i,code in enumerate(initial)}
    def apply(t,parents):
        hidden[t] = issue(tuple(hidden[x] for x in parents))
        return hidden[t]%3
    return apply


class Objects(Purpose):
    def __init__(self,uses,initial,losses,apply,mode):
        super().__init__(uses,initial,losses,apply,'lookup')
        self.variant = mode
        self.events = [(-i-1,slot,()) for i,slot in enumerate(initial)]
        self.labels,self.rules = partition(self.events,mode)
        self.live = {slot:h for h,slot,_ in self.events}
        self.splits = []

    def choose(self,t,g,cue,cash,labels,rules):
        self.book = {pair:(z,None) for pair,z in rules.items()}
        items = {i:labels[h] for i,h in self.live.items()}
        # Unknown outputs supply only a mount; a new handle cannot be presumed equivalent.
        fresh = 3*(len(labels)+1)
        return self.decide(t,g,cue,cash,items,rules,range(fresh,fresh+3))[0]

    def select(self,t,g,cue,cash,held):
        self.live.pop(self.losses.get(t),None)
        pair = self.choose(t,g,cue,cash,self.labels,self.rules)
        self.build_fee = 0
        made = None
        if pair is not None:
            parents = tuple(self.live[z%3] for z in pair)
            pred = self.rules.get(pair)
            self.build_fee = self.p.gate
            slot = self.issue(t,parents)
            old = self.labels
            self.events.append((t,slot,parents))
            self.labels,self.rules = partition(self.events,self.variant)
            self.live[slot] = t
            split = [(a,b) for a in old for b in old if a<b and old[a]==old[b]
                     and self.labels[a]!=self.labels[b]]
            if split:
                self.splits.append((t,split[0]))
            made = dict(parents=parents,mount=slot,pred=None if pred is None else pred%3,
                        shared=pred is not None and not any(x==parents for _,_,x in self.events[:-1]),
                        classes=len(set(self.labels.values())),split=split[:1])
        self.active = {s:Selector(seeds()[s].table,h) for s,h in self.live.items()}
        items = {s:self.labels[h] for s,h in self.live.items()}
        _,ops,keep = self.value(items,cash-self.build_fee,int(made is not None),g,cue,self.rules)
        self.live = {s:self.live[s] for s in keep}
        self.log.append(dict(t=t,made=made,kept=dict(self.live),writes=[]))
        return ops,()


def play(uses,rows,seed,law,start,mode):
    initial = [i for i in range(3) if i!=start]
    losses = {t:(start+t//6)%3 for t in range(6,48,6)}
    agent = Objects(uses,initial,losses,environment(seed,law,initial),mode)
    result = uses.p.play(rows,makers=agent)
    return dict(**result,log=agent.log,classes=len(set(agent.labels.values())),splits=agent.splits)


def study():
    reports,examples = [],{}
    with archive(module) as m:
        C = m.C
        for world in ('rich','scarce','switch','uniform','expensive'):
            uses = Uses(Sites(C,world,(0,1,2),grow=True))
            for seed in range(27200,27216):
                rows = C.run(C.Planner(world,'cold'),world,'cold',seed)['rows']
                for law,start in product(('cyclic','dihedral','unstructured'),range(3)):
                    flows = {}
                    for mode in ('mount','term','learn'):
                        f = flows[mode] = play(uses,rows,seed,law,start,mode)
                        made = [r['made'] for r in f['log'] if r['made']]
                        shared = [x for x in made if x['shared']]
                        reports.append(dict(world=world,seed=seed,law=law,start=start,mode=mode,
                            cert=f['stats']['cert'],cost=f['stats']['cost'],issued=len(made),
                            classes=f['classes'],shared=len(shared),correct=sum(x['mount']==x['pred'] for x in shared),
                            splits=len(f['splits'])))
                    if flows['learn']['splits']:
                        delta = flows['learn']['stats']['cert']-flows['mount']['stats']['cert']
                        if law not in examples or delta>examples[law]['delta']:
                            examples[law] = dict(world=world,seed=seed,start=start,delta=delta,flows=flows)
            C.Planner.solve.cache_clear()
    return dict(rows=reports,examples=examples)


if __name__=='__main__':
    text = json.dumps(study(),separators=(',',':'))
    with Path(sys.argv[1]).open('x',encoding='utf-8') as f:
        f.write(text+'\n')
