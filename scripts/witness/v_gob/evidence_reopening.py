"""Read paid evidence into the competition between request and fallback."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from .reopening import Pool, spend, PROBE, carrier, compile_cycle, schedule, simulate, Route
from .duration import Duration


ARMS = ('learn','local','finite','content','opening','evidence')
OLD = ('switch','rapid','abrupt')
NEW = ('return','stable','silent')


def weight(p, high, low):
    return 0. if (high>0)==(low>0) else 4*p*(1-p)


class Evidence(Pool):
    def __init__(self, seed, cut=None):
        super().__init__('evidence',seed)
        self.cut = cut
        self.shadow = Duration('learn',seed) if cut is not None else None
        self.shadow_p = None

    def predict(self, g, p, observation):
        if g==1 and self.shadow is not None:
            if self.t==self.cut:
                assert observation is not None
                self.shadow.states[g] = self.states[g].copy()
                self.shadow.weights[g] = self.weights[g].copy()
            if self.t>=self.cut:
                self.shadow_p = self.shadow.predict(g,p,None if self.t==self.cut else observation)
        return super().predict(g,p,observation)

    def settle(self, wallet, t, g, x, winner, order, depth):
        self.t, self.quote = t, None
        result = super().settle(wallet,t,g,x,winner,order,depth)
        result['belief'] = self.belief[g]
        result['quote'] = self.quote
        return result

    def correction(self, g, high, low, raw):
        return raw

    def choose_request(self, g, price, fallback, high, low):
        p = self.belief[g]
        read = self.shadow_p if g==1 and self.shadow_p is not None else p
        high, low = high-fallback, low-fallback
        d = self.deficit[g]
        delta, margin = .7*PROBE*(d[0]-d[1]), price-fallback
        w = weight(read,high,low)
        choice = bool(margin+self.correction(g,high,low,w*delta)>0)
        self.changes += int(choice != (margin>0))
        self.deficit[g] = spend(d,int(choice))
        self.quote = dict(read=read, high=high, low=low, weight=w,
                          delta=delta, margin=margin, choice=choice)
        return choice


def world(name):
    return {
        'switch': 'switch',
        'rapid': lambda t: t//28%2==0,
        'abrupt': lambda t: not (120<=t<240 or 312<=t<420),
        'return': lambda t: not 264<=t<416,
        'stable': 'causal',
        'silent': 'sham',
    }[name]


def run(live,b,plans,seed,name,arm,cut=None,factory=Evidence):
    agent = factory(seed,cut) if arm=='evidence' else Pool(arm,seed)
    b.A.schedule = lambda *_: schedule(seed,world(name),agent.paid,196)
    start = perf_counter()
    rows = list(simulate(live,b,dict(seed=seed,variant='live',cap=22,grant=21),
                         Route(produce=False),plans,niche=agent))
    visits = [r for r in rows if r['goal']==1]
    issued = [r['t'] for r in visits if r['paid']==3]
    receipts = [r for r in visits if r['used_fee']==3]
    assert [r['origin_use'] for r in receipts]==issued[:len(receipts)]
    pending = issued[len(receipts):]
    assert len(pending)<=1
    def stats(part):
        return dict(cost=sum(r['cost'] for r in part),probes=sum(r['depth'] for r in part),
                    loss=sum(r['loss'] for r in part))
    audit = [dict(t=r['t'],paid=r['paid'],used=r['used_fee'],origin=r['origin_use'],
                  match=r['match'],order=r['order'],belief=r.get('belief'),quote=r.get('quote'))
             for r in visits]
    return dict(seed=seed,world=name,arm=arm,first=issued[:1],requests=len(issued),
                changes=agent.changes,received=len(receipts),pending=pending,
                seconds=perf_counter()-start,**stats(rows),visits=audit,
                phases=[dict(start=a,stop=z,requests=sum(a<=t<z for t in issued),
                             **stats(rows[a:z])) for a,z in ((0,196),(196,264),(264,416),(416,588))])


def first_changed_payment(visits,cut):
    fields = ('order','belief','origin','match','used')
    for j,(a,c) in enumerate(zip(visits,cut)):
        assert all(a[k]==c[k] for k in fields)
        if a['paid']!=c['paid']:
            return j
    return None


def event_cuts(live,b,plans,streams,factory=Evidence):
    for stream in streams:
        if stream['arm']!='evidence':
            continue
        key = (stream['seed'],stream['world'],'evidence')
        visits = stream['visits']
        settled = 0
        for idx,event in enumerate(visits):
            q = event['quote']
            settled += int(event['used']==3 and event['match'] and q is not None and q['margin']>0)
            if settled<2 or event['used']!=3 or event['match']:
                continue
            t = event['t']
            # A loss of stable use followed by a fatigue-enabled, settled request.
            next_issue = next((j for j in range(idx,len(visits)-1)
                               if visits[j]['paid']==3),None)
            if next_issue is None:
                continue
            issue, receipt = visits[next_issue:next_issue+2]
            q = issue['quote']
            if q is None or q['margin']>0 or receipt['origin']!=issue['t']:
                continue
            shadow = run(live,b,plans,*key,cut=t,factory=factory)
            cut = shadow['visits']
            first = first_changed_payment(visits,cut)
            if first!=next_issue or cut[first]['paid']==3:
                continue
            after = run(live,b,plans,*key,cut=receipt['t'],factory=factory)['visits']
            later = first_changed_payment(visits,after)
            yield dict(seed=key[0],world=key[1],first=next(r for r in visits if r['paid']==3),
                       stable=next(r for r in visits[:idx] if r['used']==3 and r['match'] and
                                   r['quote'] is not None and r['quote']['margin']>0),
                       miss=event,issue=issue,cut_issue=cut[first],receipt=receipt,
                       later=None if later is None or later<=next_issue+1 else visits[later],
                       cut_later=None if later is None or later<=next_issue+1 else after[later],
                       with_miss_cost=stream['cost'],cut_miss_cost=shadow['cost'])
            break


def study(include_cuts=True):
    live,b = carrier()
    plans = compile_cycle()
    streams = [run(live,b,plans,seed,name,arm)
               for seeds,names in ((range(421,427),OLD),(range(441,447),NEW))
               for seed in seeds for name in names for arm in ARMS]
    keys = ('seed','world','arm','first','requests','changes','cost','probes','loss')
    source = Path(__file__).resolve().parents[3]/'results/published/v_gob_reopening_20261213.json'
    assert [{k:s[k] for k in keys} for s in streams if s['world'] in OLD and s['arm']!='evidence']==json.loads(source.read_text())
    cuts = list(event_cuts(live,b,plans,streams)) if include_cuts else []
    return dict(streams=streams,cuts=cuts)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    text = json.dumps(study(),indent=2,allow_nan=False)
    if args.output:
        with args.output.open('x',encoding='utf-8') as f:
            f.write(text+'\n')
    else:
        print(text)
