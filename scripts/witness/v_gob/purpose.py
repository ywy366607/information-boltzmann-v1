"""Price a paid combination by the public tasks its receipt lets us carry out."""
from functools import lru_cache
from itertools import permutations, product
import json
from pathlib import Path
import sys

from .discovered_makers import Discovery, INVERSE, close, port, seeds, Selector
from .placement import Sites, archive, module, subsets
from .production import Step
from .requirements import Stock, Phase


class Uses:
    def __init__(self,p):
        self.p = p
        self.routes = {}
        C = p.C
        self.tasks = list(product(C.S.TARGETS,C.S.CUES))
        for g,cue in self.tasks:
            paths = []
            for ops,assets,transfer in p.paths(g,cue):
                fee = transfer+p.gate*len(assets)
                uses = sum(1<<i for i in {a[0] for a in assets})
                step = Step('answer',uses,Phase(fee,fee),8,lambda *_,ops=ops:ops)
                paths.append((step.pull(Stock(8,C.RES)),fee,ops))
            self.routes[g,cue] = sorted(paths,key=lambda x:x[1])
        self.answer = lru_cache(None)(self.answer)
        self.future = lru_cache(None)(self.future)

    def answer(self,mask,cash,g,cue,make):
        if cash>=self.p.C.RES:
            stock = Stock(mask,cash)
            for demand,fee,ops in self.routes[g,cue]:
                if len(ops)+make<=self.p.C.LIMIT and stock.covers(demand):
                    return fee,ops
        return 0,()

    def future(self,mask,cash,repairs):
        # One more public task. A build is useful only if the result could be used.
        p,C = self.p,self.p.C
        total = 0
        for g,cue in self.tasks:
            # Count the second losses leaving two parents after this task.
            best = 0
            for i in (None,0,1,2):
                if i is not None and not repairs>>i&1:
                    continue
                live = mask if i is None else mask|1<<i
                budget = cash-(i is not None)*p.gate
                fee,ops = self.answer(live,budget,g,cue,int(i is not None))
                if ops:
                    n = min(live.bit_count(),(budget-fee+self.p.C.BONUS-self.p.C.RES)//p.C.RENT)
                    best = max(best,(0,0,1,3)[n])
            total += best
        return total


def known(book,mode):
    table = {pair:z for pair,(z,_) in book.items()}
    if mode=='lookup':
        return table
    models = [m for law in INVERSE if (m:=close(book,law)) is not None]
    if models:
        for pair,(z,_) in models[0].items():
            if all(m.get(pair,(None,))[0]==z for m in models[1:]):
                table[pair] = z
    return table


class Purpose(Discovery):
    def __init__(self,uses,initial,losses,issue,mode,omit=None):
        super().__init__(uses.p,initial,losses,issue,mode)
        self.uses,self.omit = uses,omit
        self.tables = {}

    def read(self,book):
        key = tuple((pair,z) for pair,(z,_) in book.items())
        if key not in self.tables:
            self.tables[key] = known(book,self.mode)
        return self.tables[key]

    def value(self,items,cash,make,g,cue,table,offers=None):
        p,C = self.p,self.p.C
        mask = sum(1<<i for i in items)
        fee,ops = self.uses.answer(mask,cash,g,cue,make)
        left = cash-fee+C.BONUS*bool(ops)
        best = None
        for keep in subsets(items,p.capacity):
            rent = C.RENT*len(keep)
            if left-rent<C.RES:
                continue
            next_cash = min(C.CAP,left-rent+p.grant)-C.PLAN
            later = 0
            # Price the next recovery obligation, not the most frequent quiet round.
            for lost in (0,1,2):
                present = [i for i in keep if i!=lost]
                repair = {table[x,y]%3 for x,y in permutations([items[i] for i in present],2)
                          if (x,y) in table}
                later += self.uses.future(
                    sum(1<<i for i in present),next_cash,sum(1<<i for i in repair))
            score = (int(bool(ops)),int(len(keep)>=2),later,-fee-rent-make*p.gate)
            if offers is not None:
                offers[keep] = score
            if best is None or score>best[0]:
                best = score,ops,keep
        return best

    def select(self,t,g,cue,cash,held):
        self.items.pop(self.losses.get(t),None)
        items = {i:x for i,(x,_) in self.items.items()}
        table = self.read(self.book)
        pair,scores,direct = self.decide(t,g,cue,cash,items,table)
        return self.execute(t,g,cue,cash,pair,scores,direct,table)

    def decide(self,t,g,cue,cash,items,table,unknown=range(6)):
        p,C = self.p,self.p.C
        direct = self.value(items,cash,0,g,cue,table)
        scores = {None:tuple(len(unknown)*x for x in direct[0])}
        if cash>=C.RES+p.gate:
            for pair in permutations(items.values(),2):
                possible = [table[pair]] if pair in table else unknown
                scores_by_reply = []
                for z in possible:
                    after = {**items,z%3:z}
                    future = table
                    if self.mode!='product' and pair not in self.book:
                        future = self.read({**self.book,pair:(z,t)})
                    scores_by_reply.append(self.value(after,cash-p.gate,1,g,cue,future)[0])
                scores[pair] = tuple(sum(xs)*(len(unknown)//len(possible)) for xs in zip(*scores_by_reply))
        return max(scores,key=scores.get),scores,direct

    def execute(self,t,g,cue,cash,pair,scores,direct,table):
        p = self.p
        made = None
        self.build_fee = 0
        if pair is not None:
            self.build_fee = p.gate
            parents = tuple(self.items[i%3][1] for i in pair)
            code = self.issue(pair)
            made = dict(pair=pair,code=code,parents=parents,forecast=table.get(pair),
                        new=pair not in self.book,extra=[x-y for x,y in zip(scores[pair],scores[None])])
            if self.omit!=t:
                self.book.setdefault(pair,(code,t))
            self.items[code%3] = code,t
            _,ops,keep = self.value({i:x for i,(x,_) in self.items.items()},cash-p.gate,1,
                                    g,cue,self.read(self.book))
        else:
            _,ops,keep = direct
        self.active = {i:Selector(seeds()[i].table,born) for i,(_,born) in self.items.items()}
        self.items = {i:self.items[i] for i in keep}
        self.live = self.items
        self.log.append(dict(t=t,made=made,kept=list(self.items.values()),writes=[]))
        return ops,()


def play(uses,rows,seed,law,start,mode,omit=None):
    a = Purpose(uses,[i for i in range(3) if i!=start],
                {t:(start+t//6)%3 for t in range(6,48,6)},port(seed,law),mode,omit)
    return dict(**uses.p.play(rows,makers=a),log=a.log)


def action(flow,j):
    entry = flow['log'][j]
    return (entry['made'] or {}).get('pair'),entry['kept'],flow['trace'][j]['ops']


def study():
    reports,examples = [],{}
    with archive(module) as m:
        C = m.C
        for world in ('rich','scarce','switch','uniform','expensive'):
            uses = Uses(Sites(C,world,(0,1,2),grow=True))
            for seed in range(27200,27216):
                rows = C.run(C.Planner(world,'cold'),world,'cold',seed)['rows']
                for law,start in product(('cyclic','dihedral','unstructured'),range(3)):
                    for mode in ('product','lookup','infer'):
                        args = uses,rows,seed,law,start,mode
                        flow = play(*args)
                        made = [r for r in flow['log'] if r['made']]
                        active = [r for r in made if r['made']['new'] and r['made']['extra'][:2]==[0,0]
                                  and r['made']['extra'][2]>0]
                        trial = dict(world=world,seed=seed,law=law,start=start,mode=mode,
                            cert=flow['stats']['cert'],cost=flow['stats']['cost'],issued=len(made),
                            active=len(active),unseen=sum(r['made']['forecast'] is not None and
                            r['made']['new'] for r in made))
                        reports.append(trial)
                        if mode=='product':
                            product_only = flow
                        if mode!='infer':
                            continue
                        first = next((j for j in range(len(rows)) if action(flow,j)!=action(product_only,j)),None)
                        if first is not None:
                            trial['first'] = first
                            trial['query_changed'] = action(flow,first)[0]!=action(product_only,first)[0]
                        for r in active:
                            t=r['t']
                            alt = play(*args,omit=t)
                            if alt['trace'][:t+1]!=flow['trace'][:t+1] or alt['log'][t]!=r:
                                continue
                            diff = next((j for j in range(t+1,len(rows))
                                         if action(alt,j)!=action(flow,j)),None)
                            if diff is None:
                                continue
                            delta=trial['cert']-alt['stats']['cert']
                            trial['cut'] = dict(t=t,first=diff,delta=delta)
                            if law not in examples or delta>examples[law]['trial']['cut']['delta']:
                                examples[law] = dict(trial=trial,live=flow,omit=alt)
                            break
            C.Planner.solve.cache_clear()
    return dict(rows=reports,examples=examples)


if __name__=='__main__':
    text = json.dumps(study(),separators=(',',':'))
    with Path(sys.argv[1]).open('x',encoding='utf-8') as out:
        out.write(text+'\n')
