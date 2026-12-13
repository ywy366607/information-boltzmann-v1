"""Replay a cheap receipt and the next credit purchase at its joint funding cut."""
import json

from .binding_return import Route, carrier, compile_cycle, event, run
from .confluence import UNIT


def study():
    live,b = carrier()
    plans = compile_cycle()
    key = (421,'switch',20)
    origin, target = 235, 236
    funding = {}

    def observe(t,opening,stock,plan,depth):
        if t==target:
            funding.update(opening=opening,stock=stock.cash,depth=depth,
                           entry=plan.entry.cash if plan is not None else None)

    base = run(live,b,plans,*key,route=Route(),funding=observe)
    entry = funding['entry']
    refill = funding['opening']-funding['stock']+entry-base[origin]['cash']
    cases = {}
    for label,cut in [('actual',None),('cut_read',origin)]:
        rows = run(live,b,plans,*key,cut=cut,route=Route(),funding=observe,
                   refill=lambda t: refill if t==target else 20*UNIT)
        cases[label] = dict(receipt=event(rows[origin]),next=event(rows[target]),
                            method=rows[target]['method'],effect=rows[target]['effect'],
                            funding=funding.copy(),cost=sum(r['cost'] for r in rows))
    a,c = cases['actual'],cases['cut_read']
    assert a['next']['goal']==c['next']['goal']!=a['receipt']['goal']
    assert a['next']['order']==c['next']['order'] and a['funding']['depth']==c['funding']['depth']
    assert a['funding']['stock']==entry and c['funding']['stock']<entry
    assert a['method'] is not None and c['method'] is None
    return dict(refill=refill,entry=entry,events=len(base),**cases)


if __name__=='__main__':
    print(json.dumps(study(),indent=2,allow_nan=False))
