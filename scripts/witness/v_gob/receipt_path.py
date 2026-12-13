"""Use the existing production algebra for a two-receipt check."""
import json
import sys
from pathlib import Path

from .duration import advance
from .evidence_reopening import Evidence, NEW, OLD, PROBE, carrier, compile_cycle, run
from .production import Plan, Step, choose, derive, replies
from .requirements import Phase, Stock, free, one
from .recheck import UNIT
from .reopening import spend

ISSUED, MATCH, MISS = 1, 2, 4
FEE = 3*UNIT
PAY = Phase(UNIT+FEE,FEE)
FIRST = Step('issue',0,PAY,ISSUED,lambda: True)


def requirement():
    branches = [(Step('match',0,PAY,MATCH,lambda: None),one(MATCH,UNIT)),
                (Step('miss',0,PAY,MISS,lambda: None),free)]
    return replies(branches)


ENTRY = requirement()
START = derive(Stock(ISSUED,UNIT),[FIRST])
CONTINUE = derive(Stock(ISSUED,UNIT),[Step('continue',MATCH,PAY,ISSUED,lambda _: True)])


def observe(origin, match):
    output = MATCH if match else MISS
    step = Step('actual receipt',ISSUED,Phase(0,0),output,lambda ticket: ticket)
    return Plan(Stock(ISSUED),(step,)).run(Stock(ISSUED),{ISSUED:origin})[0][output]


def shortest_path(q,w,hazards,d,high,low,limit):
    # Pull a positive native quote back through viable paid continuations.
    w = w.copy()
    for length in range(1,limit+1):
        q = advance(q,w,hazards,True)
        p = float(w@q)
        d = spend(d,1)
        margin = low+(high-low)*p
        if margin>0:
            return length
        if margin+.7*PROBE*(d[0]-d[1])*4*p*(1-p)<=0:
            break
    return 0


class ReceiptPath(Evidence):
    horizon = 2

    def plan_length(self, g, d, hi, lo):
        w = self.weights[g].copy()
        q = advance(self.states[g],w,self.hazards,True)
        p1 = float(w@q)
        q = advance(q,w,self.hazards,True)
        p2 = float(w@q)
        n = spend(d,1)
        correction = .7*PROBE*(n[0]-n[1])*4*p1*(1-p1)
        return 2 if lo+(hi-lo)*p1+correction>0 and lo+(hi-lo)*p2>0 else 0
    def __init__(self, seed, cut=None):
        super().__init__(seed)
        self.omit = cut
        self.intent = {}

    def settle(self, wallet,t,g,x,winner,order,depth):
        self.cash = Stock(0,int(wallet.r))
        self.origin = None
        self.stop = False
        self.path = None
        pending = self.pending.get(g)
        self.length = 0
        ticket, self.remaining = self.intent.pop(g,(None,0))
        if ticket is not None and pending is not None and pending[0]==ticket:
            match = pending[1]==x[winner.bit_length()-1]
            if ticket!=self.omit and match:
                self.origin = observe(ticket,True)
            else:
                self.stop = True
            if not match:
                observe(ticket,False)
        row = super().settle(wallet,t,g,x,winner,order,depth)
        if self.length>1 and row['paid']==3:
            self.intent[g] = (t,self.length-1)
        if row['quote'] is not None:
            row['quote'].update(path=self.path, continuation_of=self.origin)
            if self.horizon>2:
                row['quote']['length'] = self.length
        return row

    def choose_request(self,g,price,fallback,high,low):
        # Keep the old direct-use route, including its negative fatigue correction.
        d = self.deficit[g].copy()
        would_buy = super().choose_request(g,price,fallback,high,low)
        if not would_buy or price>fallback:
            return would_buy
        hi, lo = high-fallback, low-fallback
        if self.origin is not None:
            held = Stock(MATCH,self.cash.cash)
            plan = choose(CONTINUE,held)
            if plan and plan.run(held,{MATCH:self.origin})[0][ISSUED]:
                self.path, self.length = 'continue', self.remaining
                return True
        elif not self.stop and ENTRY.holds(self.cash):
            length = self.plan_length(g,d,hi,lo)
            if length:
                plan = choose(START,self.cash)
                if plan and plan.run(self.cash,{})[0][ISSUED]:
                    self.path, self.length = 'start', length
                    return True
        self.changes -= 1
        self.deficit[g] = spend(d,0)
        self.quote['choice'] = False
        return False


class VariablePath(ReceiptPath):
    horizon = 4

    def plan_length(self,g,d,hi,lo):
        return shortest_path(self.states[g],self.weights[g],self.hazards,d,hi,lo,self.horizon)


def study():
    live,b = carrier()
    plans = compile_cycle()
    prev = json.loads((Path(__file__).resolve().parents[3]/
        'results/published/v_gob_priced_reopening_20261213.json').read_text(encoding='utf-8'))
    out = []
    for seed_range,names in ((range(421,427),OLD),(range(441,447),NEW),(range(461,467),NEW)):
        for seed in seed_range:
            for name in names:
                row = run(live,b,plans,seed,name,'evidence',factory=ReceiptPath)
                visits = row.pop('visits')
                row['continued'] = sum(1 for r in visits if r['quote'] and r['quote']['path']=='continue')
                out.append(row)
    key = (463,'stable','evidence')
    base = run(live,b,plans,*key)
    path = run(live,b,plans,*key,factory=ReceiptPath)
    cut = run(live,b,plans,*key,cut=51,factory=ReceiptPath)
    a,c = ({v['t']:v for v in r['visits']} for r in (path,cut))
    assert a[55]['origin']==c[55]['origin']==51 and a[55]['match']==c[55]['match']==True
    assert a[55]['belief']==c[55]['belief'] and a[55]['paid']==3 and c[55]['paid']!=3
    assert a[59]['origin']==55 and a[59]['match'] and a[59]['quote']['margin']>0
    trace = {kind:{'cost':r['cost'],'visits':[v for v in r['visits'] if 47<=v['t']<=67]}
             for kind,r in [('old',base),('path',path),('cut_read',cut)]}
    return dict(streams=out,trace=trace,comparison=[r for r in prev['streams'] if r['arm']=='evidence'])


if __name__=='__main__':
    text = json.dumps(study(),indent=2,allow_nan=False)
    with Path(sys.argv[1]).open('x',encoding='utf-8') as out:
        out.write(text+'\n')
