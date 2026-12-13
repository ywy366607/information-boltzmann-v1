"""Give a paid receipt credit only for the later choices it can change."""
import json
import sys
from pathlib import Path

import numpy as np

from .evidence_reopening import Evidence, NEW, OLD, carrier, compile_cycle, event_cuts, run


def receipt_value(q, w, hazards, high, low, horizon=8):
    # Joint masses avoid inventing a posterior for an impossible receipt.
    match = w*(1+q)/2
    miss = w-match
    decay = (1-2*hazards)**np.arange(1,horizon+1)[:,None]
    r_match = match.sum()/2 + decay @ (w*q-match/2)
    r_miss = miss.sum()/2 - decay @ (miss/2)
    a = low*match.sum()+(high-low)*r_match
    b = low*miss.sum()+(high-low)*r_miss
    return float(np.maximum(0., np.minimum(a, -b)).sum()
                 + np.maximum(0., np.minimum(b, -a)).sum())


class Priced(Evidence):
    def correction(self, g, high, low, raw):
        if raw <= 0:
            return raw
        read = self.shadow if g==1 and self.shadow_p is not None else self
        value = receipt_value(read.states[g],read.weights[g],self.hazards,high,low)
        return min(raw,value)


class Useful(Priced):
    def correction(self, g, high, low, raw):
        return raw if raw<=0 or super().correction(g,high,low,raw)>0 else 0.


def study():
    live,b = carrier()
    plans = compile_cycle()
    historic = json.loads((Path(__file__).resolve().parents[3]/
        'results/published/v_gob_evidence_reopening_20261213.json').read_text(encoding='utf-8'))
    reference = {(r['seed'],r['world']):r for r in historic['streams'] if r['arm']=='evidence'}
    streams, cuts = [], {}
    cases = [(seed,name) for seeds,names in ((range(421,427),OLD),(range(441,447),NEW),
             (range(461,467),NEW)) for seed in seeds for name in names]
    for kind, factory in [('evidence',Evidence),('priced',Priced),('useful',Useful)]:
        group = [run(live,b,plans,seed,name,'evidence',factory=factory) for seed,name in cases]
        if kind=='evidence':
            assert all({k:v for k,v in s.items() if k!='seconds'}==
                       {k:v for k,v in reference[s['seed'],s['world']].items() if k!='seconds'}
                       for s in group if (s['seed'],s['world']) in reference)
            cuts[kind] = historic['cuts'] + list(event_cuts(live,b,plans,group[-18:]))
        else:
            cuts[kind] = list(event_cuts(live,b,plans,group,factory))
        for row in group:
            visits = row.pop('visits')
            row['arm'] = kind
            row['subsidized'] = sum(1 for r in visits if r['paid']==3 and r['quote'] is not None
                                    and r['quote']['margin']<=0)
            streams.append(row)
    return dict(streams=streams,cuts=cuts)


if __name__=='__main__':
    with Path(sys.argv[1]).open('x',encoding='utf-8') as out:
        json.dump(study(),out,indent=2,allow_nan=False)
        out.write('\n')
