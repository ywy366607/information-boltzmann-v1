"""Paired continuous simulations over the archived V21.28 task streams."""
import json
import numpy as np
from .credit_reader import carrier, run, synthesize, PREFIX, COMMITS, UNIT
from ..use_time_report import module, read_trace


def compare(left, right):
    def changed(a,b,k):
        if k in ('scores','after','credit'):
            return np.max(np.abs(np.array(a[k])-b[k]))>1e-11
        if k=='events':
            return [e[0] for e in a[k]] != [e[0] for e in b[k]]
        return a[k]!=b[k]
    out = {}
    for k in ['credit','basis','after','scores','c','events']:
        indices = [a['t'] for a,b in zip(left,right) if changed(a,b,k)]
        out[k] = [len(indices),indices[:1]]
    return out


def study():
    live, b = carrier()
    raw, refresh, known = synthesize(PREFIX+COMMITS,20000,0)
    inherited, more, expanded = synthesize(PREFIX*2+COMMITS,0,UNIT,known,True)
    report = dict(reserve=[raw,refresh,inherited,more],intervals=[sorted(known),sorted(expanded)],
                  calibration=[],flows=[])
    for cap, filename in [(28,'credit_21'),(22,'credit_21_cap22')]:
        for meta, rows in read_trace(module('V21.28')/(filename+'.json.gz')):
            old = list(run(live,b,meta))
            assert len(old)==len(rows)
            for s,r in zip(old,rows):
                assert all(s[k]==r[k] for k in ('events','ledger','c','update','refresh','wallet','opening'))
            error = max(float(np.max(abs(np.array(s[k])-r[k]))) for k in ('after','scores','credit')
                        for s,r in zip(old,rows))
            assert error < 1e-11
            report['calibration'].append(dict(cap=cap,seed=meta['seed'],tasks=len(old),max_error=error))
            if cap==28:
                continue
            arms = {'old':old}
            for name,args in [('unread',(None,True,more)), ('norm',(refresh,False)),
                              ('reader',(refresh,True)), ('reuse',(refresh,True,inherited)),
                              ('cut',(refresh,True,more,True)), ('both',(refresh,True,more)),
                              ('late',(None,True,False,False,True)),
                              ('late_cut',(None,True,more,True,True)),
                              ('late_both',(None,True,more,False,True))]:
                arms[name] = list(run(live,b,meta,*args))
            totals = {}
            for name,seq in arms.items():
                totals[name] = dict(loss=sum(x['loss'] for x in seq),probes=sum(len(x['events']) for x in seq),
                                    bill=sum(x['opening']-x['wallet'] for x in seq),
                                    min_wallet=min(x['wallet'] for x in seq),
                                    **{k:sum(int(x[k]) for x in seq) for k in ('refresh','shadow','added','update')})
            pairs = {f'{x}/{y}':compare(arms[x],arms[y]) for x,y in
                     [('unread','old'),('reader','norm'),('both','cut'),('both','old'),('both','reuse'),
                      ('late_both','late_cut'),('late_both','old'),('late','old')]}
            report['flows'].append(dict(seed=meta['seed'],totals=totals,changes=pairs))
    return report


if __name__=='__main__':
    print(json.dumps(study(),indent=2,allow_nan=False))
