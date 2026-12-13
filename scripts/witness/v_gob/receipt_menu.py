"""Compare stop, binding, and holding at the same paid decision cut."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .duration import advance
from .production import Organization, Step, derive, replies
from .receipt_path import VariablePath, UNIT, carrier, compile_cycle, run
from .requirements import Phase, Stock, free
from .reopening import spend


def compile_fee(fee):
    phase = Phase((1+fee)*UNIT,fee*UNIT)
    # Every reply can stop. No future purchase is preauthorized by this plan.
    branches = [(Step(f'{fee}/{tag}',0,phase,1<<tag,lambda: None),free)
                for tag in range(2 if fee else 1)]
    issue = Step(str(fee),0,phase,1,lambda: fee)
    return Organization(tuple(derive(Stock(1,UNIT),[issue])),
                        lambda offered: offered==fee, replies(branches))


MENU = {fee:compile_fee(fee) for fee in (0,2,3)}


def future_value(p, high, binding):
    low = binding-UNIT
    return max(0.,binding,p*high+(1-p)*low)


def increments(q,w,hazards,high,gains):
    p0 = float(w@advance(q,w.copy(),hazards,None))
    binding = float(np.mean(gains)) if len(gains) else 0.
    base = future_value(p0,high,binding)
    cheap = 0.
    if len(gains):
        tail = gains[-7:]
        cheap = float(np.mean([future_value(p0,high,(sum(tail)+x)/(len(tail)+1))
                               for x in gains]))-base
    hold = 0.
    for tag in (True,False):
        mass = float(w@((1+q)/2 if tag else (1-q)/2))
        if mass>0:
            weights = w.copy()
            model = advance(q,weights,hazards,tag)
            hold += mass*future_value(float(weights@model),high,binding)
    return cheap, hold-base


class ReceiptMenu(VariablePath):
    anticipate = True

    def choose_fee(self,wallet,g,price,fallback,high,low):
        plans = {fee:org.admit(fee,self.cash)[1] for fee,org in MENU.items()}
        if plans[2] is not None and (g,2) not in self.history:
            # Common cold calibration, unchanged from the reference.
            return plans[2].run(self.cash,{})[0][1]
        scores = {0:0.}
        gains = list(self.binding_gains(g))
        cheap, hold = increments(self.states[g],self.weights[g],self.hazards,high,gains) if self.anticipate else (0.,0.)
        if plans[2] is not None and gains:
            scores[2] = float(np.mean(gains))+cheap
        d = self.deficit[g].copy()
        changes = self.changes
        if plans[3] is not None and self.choose_request(g,price,fallback,high,low):
            scores[3] = price+self.quote['weight']*self.quote['delta']+hold
        best = max(scores,key=lambda fee:(scores[fee],-fee))
        fee = plans[best].run(self.cash,{})[0][1]
        if self.quote is not None:
            if fee!=3:
                self.path, self.length = None, 0
                self.deficit[g] = spend(d,0)
            self.changes = changes+int((fee==3)!=(price>fallback))
            self.quote.update(choice=fee==3, menu=scores, future=[cheap,hold])
        return fee


class PresentMenu(ReceiptMenu):
    anticipate = False


def study():
    baseline = Path(__file__).resolve().parents[3]/'results/published/v_gob_variable_receipt_path_20261213.json'
    live,b = carrier()
    plans = compile_cycle()
    old = json.loads(baseline.read_text(encoding='utf-8'))['streams']
    streams, witnesses = [], []
    for row in old:
        key = (row['seed'],row['world'],'evidence')
        control = run(live,b,plans,*key,factory=PresentMenu)
        forward = run(live,b,plans,*key,factory=ReceiptMenu)
        pair = (control['visits'],forward['visits'])
        for i,(a,c) in enumerate(zip(*pair)):
            if a['paid']!=c['paid']:
                witnesses.append(dict(seed=key[0],world=key[1],present=pair[0][i:i+2],anticipate=pair[1][i:i+2]))
                break
        for result,arm in ((control,'present'),(forward,'menu')):
            visits = result.pop('visits')
            result['arm'] = arm
            result['issued'] = dict(Counter(str(v['paid']) for v in visits))
            result['continued'] = sum(1 for v in visits if v['quote'] and v['quote']['path']=='continue')
            streams.append(result)
    return dict(streams=streams,baseline=old,witnesses=witnesses)


if __name__=='__main__':
    text = json.dumps(study(),indent=2,allow_nan=False)
    with Path(sys.argv[1]).open('x',encoding='utf-8') as out:
        out.write(text+'\n')
