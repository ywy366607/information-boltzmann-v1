"""Keep all minimum explanations, but execute one public action and one retention."""
from itertools import product
import json
from pathlib import Path
import sys

from .relation_objects import Objects, partitions, environment, Sites, Uses, archive, module, seeds, Selector
from .trails import Trails
from .local_relations import LocalRelations


def common(offers, predictions=None, weights=None):
    # Keep present action and two-parent eligibility ahead of information gain.
    best = [{a for a,v in row.items() if v==max(row.values())} for row in offers]
    shared = set.intersection(*best)
    def rank(a):
        score = min(row[a] for row in offers)
        splits = 0
        if predictions and not shared and a is not None:
            counts = [0,0,0]
            for i,p in enumerate(predictions):
                if a in p:
                    counts[p[a]] += weights[i] if weights else 1
            splits = sum(counts)-max(counts)
        return score[:2],splits,score[2:]
    action = max((a for a in offers[0] if not shared or a in shared),key=rank)
    return action,bool(shared),rank(action)[1]


class Common(Objects):
    def __init__(self,uses,initial,losses,apply,mode):
        super().__init__(uses,initial,losses,apply,'learn')
        self.policy = mode
        carrier = {'trails':Trails,'local':LocalRelations}.get(mode)
        self.trails = carrier(initial) if carrier else None
        self.models = [(self.labels,self.rules)]

    def views(self,planning):
        if self.trails:
            return self.trails.groups(tuple(self.live.values()),planning)
        models = self.models[:1] if self.policy=='first' else self.models
        return ((labels,rules,1) for labels,rules in models)

    def select(self,t,g,cue,cash,held):
        self.live.pop(self.losses.get(t),None)
        offers,forecasts,weights = [],[],[]
        for labels,rules,mass in self.views(True):
            weights.append(mass)
            self.book = {pair:(z,None) for pair,z in rules.items()}
            items = {s:labels[h] for s,h in self.live.items()}
            fresh = 3*(len(self.events)+1)
            _,scores,_ = self.decide(t,g,cue,cash,items,rules,range(fresh,fresh+3))
            # Compare actual ordered instances, never arbitrary class numbers.
            handles = {pair:tuple(self.live[z%3] for z in pair) if pair else None for pair in scores}
            offers.append({handles[a]:v for a,v in scores.items()})
            forecasts.append({handles[a]:rules[a]%3 for a in scores if a in rules})
        parents,shared,split = common(offers,forecasts if self.policy=='probe' or self.trails else None,weights)
        self.build_fee = 0
        receipt = None
        if parents:
            self.build_fee = self.p.gate
            receipt = self.issue(t,parents)
            self.events.append((t,receipt,parents))
            if self.trails:
                self.trails.observe(t,receipt,parents)
            else:
                self.models = list(partitions(self.events))
            self.live[receipt] = t
        retention = []
        for labels,rules,_ in self.views(False):
            items = {s:labels[h] for s,h in self.live.items()}
            choices = {}
            _,ops,_ = self.value(items,cash-self.build_fee,int(bool(parents)),g,cue,rules,choices)
            retention.append(choices)
        keep,shared_keep,_ = common(retention)
        self.active = {s:Selector(seeds()[s].table,h) for s,h in self.live.items()}
        self.live = {s:self.live[s] for s in keep}
        self.log.append(dict(t=t,before=sum(weights),after=self.trails.width if self.trails else len(self.models),
                             shared=shared,shared_keep=shared_keep,split=split,parents=parents,receipt=receipt,
                             forecasts=[x.get(parents) for x in forecasts],keep=keep,writes=[]))
        if self.trails:
            self.log[-1].update(weights=weights,retention=len(retention))
        return ops,()


def study():
    results,examples = [],{}
    old = Path(__file__).resolve().parents[3]/'results/published/v_gob_relation_objects_20261213.json'
    baseline = {(x['world'],x['seed'],x['law'],x['start']):x for x in json.loads(old.read_text())['rows']
                if x['mode']=='learn'}
    with archive(module) as m:
        C = m.C
        for world in ('rich','scarce','switch','uniform','expensive'):
            uses = Uses(Sites(C,world,(0,1,2),grow=True))
            for seed in range(27200,27216):
                rows = C.run(C.Planner(world,'cold'),world,'cold',seed)['rows']
                for law,start in product(('cyclic','dihedral','unstructured'),range(3)):
                    initial = [i for i in range(3) if i!=start]
                    loss = {t:(start+t//6)%3 for t in range(6,48,6)}
                    flows = {}
                    for mode in ('first','common','probe'):
                        a = Common(uses,initial,loss,environment(seed,law,initial),mode)
                        flow = uses.p.play(rows,makers=a)
                        flows[mode] = dict(**flow,log=a.log)
                        multi = [x for x in a.log if x['before']>1]
                        report = dict(world=world,seed=seed,law=law,start=start,mode=mode,
                            cost=flow['stats']['cost'],cert=flow['stats']['cert'],multi=len(multi),
                            joint=sum(x['shared'] for x in multi),probes=sum(x['split']>0 for x in multi),
                            resolved=sum(x['after']==1 for x in multi),peak=max(x['after'] for x in a.log))
                        if mode=='first':
                            ref = baseline[world,seed,law,start]
                            assert (report['cert'],report['cost'])==(ref['cert'],ref['cost'])
                        results.append(report)
                    if world=='rich' and seed==27201 and law=='dihedral' and start==0:
                        examples['old_split'] = flows
                    if flows['common']['trace']!=flows['first']['trace'] and 'changed' not in examples:
                        examples['changed'] = dict(world=world,seed=seed,law=law,start=start,flows=flows)
    return dict(rows=results,examples=examples)


if __name__=='__main__':
    text = json.dumps(study(),separators=(',',':'))
    with Path(sys.argv[1]).open('x',encoding='utf-8') as out:
        out.write(text+'\n')
