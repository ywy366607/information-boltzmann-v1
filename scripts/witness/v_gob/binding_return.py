"""Cut one cheap receipt only at its quotation read, on the continuous carrier."""
import json
import sys
from pathlib import Path

from .evidence_reopening import carrier, compile_cycle, Route, schedule, simulate, world
from .receipt_menu import PresentMenu, UNIT


class BindingReturn(PresentMenu):
    def __init__(self, seed, cut=None):
        super().__init__(seed)
        self.cut = cut
        self.view = None

    def binding_gains(self, g):
        return self.view if self.view is not None else super().binding_gains(g)

    def settle(self,wallet,t,g,x,winner,order,depth):
        ticket = self.pending.get(g)
        binding = ticket is not None and ticket[2]==2
        before = list(super().binding_gains(g)) if binding else None
        self.view = before if binding and t==self.cut else None
        cash = wallet.r
        row = super().settle(wallet,t,g,x,winner,order,depth)
        self.view = None
        after = list(super().binding_gains(g)) if binding else None
        return dict(row,cash_before_fee=cash,binding_before=before,binding_after=after)


def run(live,b,plans,seed,name,grant,cut=None,route=Route(produce=False),**options):
    agent = BindingReturn(seed,cut)
    b.A.schedule = lambda *_: schedule(seed,world(name),agent.paid,196)
    meta = dict(seed=seed,variant='live',cap=22,grant=grant,**options)
    return list(simulate(live,b,meta,route,plans,niche=agent))


def event(row):
    return {k:row[k] for k in ('t','goal','paid','used_fee','origin_use','match','belief','cost',
                              'cash_before_fee','cash','binding_before','binding_after','order')}


def study():
    source = Path(__file__).resolve().parents[3]/'results/published/v_gob_receipt_menu_20261213.json'
    old = [r for r in json.loads(source.read_text(encoding='utf-8'))['streams'] if r['arm']=='present']
    live,b = carrier()
    plans = compile_cycle()
    summaries, witnesses = [], []
    for case in old:
        key = (case['seed'],case['world'])
        rows = run(live,b,plans,*key,21)
        assert sum(r['cost'] for r in rows)==case['cost']
        assert all(r['cost']+r['cash']==22*UNIT for r in rows)
        summaries.append(dict(seed=key[0],world=key[1],events=len(rows),
                              bindings=sum(r['used_fee']==2 for r in rows)))
        for r in rows:
            a,z = r['binding_before'],r['binding_after']
            if not a or not z or (sum(a)>0)==(sum(z)>0):
                continue
            t = r['t']
            cut = run(live,b,plans,*key,21,cut=t)
            other = cut[t]
            if r['paid']==other['paid']:
                continue
            assert all(event(x)==event(y) for x,y in zip(rows[:t],cut[:t]))
            assert all(r[k]==other[k] for k in ('origin_use','match','belief','order','binding_after','cash_before_fee'))
            witnesses.append(dict(seed=key[0],world=key[1],at=t,actual=event(r),cut=event(other),
                next_actual=event(rows[t+1]) if t+1<len(rows) else None,
                next_cut=event(cut[t+1]) if t+1<len(rows) else None,
                cost=sum(x['cost'] for x in rows),cut_cost=sum(x['cost'] for x in cut)))
            break
    return dict(streams=summaries,witnesses=witnesses)


if __name__=='__main__':
    text = json.dumps(study(),indent=2,allow_nan=False)
    with Path(sys.argv[1]).open('x',encoding='utf-8') as out:
        out.write(text+'\n')
