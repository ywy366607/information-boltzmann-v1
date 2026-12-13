"""Follow actual extra purchases, withdrawing each once at its own cut."""
import json
import numpy as np
from .confluence import Route, simulate, carrier, compile_cycle


def contrast(ref, other, t):
    gained, lost, changed = [], [], []
    peak, flips, closest = 0., 0, 0.
    for a,b in zip(ref[t+1:],other[t+1:]):
        p,q = np.array(a['scores']),np.array(b['scores'])
        peak = max(peak,float(abs(p-q).max()))
        for i,j in ((0,1),(1,2),(0,2)):
            u,v = p[i]-p[j],q[i]-q[j]
            flips += int(u*v<0 and abs(u-v)>1e-12)
            if abs(u)>1e-12:
                closest = max(closest,float((u-v)/u))
        if a['order'] != b['order']:
            changed.append(a['t'])
        if a['method'] and not b['method']:
            gained.append(a['t'])
        if b['method'] and not a['method']:
            lost.append(a['t'])
    return dict(peak=peak,margin_fraction=closest,pair_flips=flips,actions=changed,
                gained=gained,lost=lost,probes=sum(a['depth']-b['depth'] for a,b in zip(ref[t:],other[t:])),
                bill=sum(a['cost']-b['cost'] for a,b in zip(ref[t:],other[t:])),
                loss=sum(a['loss']-b['loss'] for a,b in zip(ref[t:],other[t:])))


def study():
    live,b = carrier()
    plans = compile_cycle()
    for seed in (0,1,2,100,101,102,*range(21260,21266)):
        meta = dict(seed=seed,variant='main' if seed<100 else 'holdout',cap=22,grant=21)
        def run(route=Route(),**kw):
            return list(simulate(live,b,meta,route,plans,**kw))
        ref = run()
        norm = run(Route(use=False))
        todo = [(r['t'],1,None) for r,n in zip(ref,norm) if r['method'] and not n['method']]
        seen = set()
        while todo:
            t,level,parent = todo.pop(0)
            if t in seen:
                continue
            seen.add(t)
            signal = contrast(ref,run(omit_signal=(t,)),t)
            purchase = contrast(ref,run(omit_purchase=(t,)),t)
            yield dict(seed=seed,t=t,parent=parent,level=level,effect=ref[t]['effect'],
                       signal=signal,purchase=purchase)
            todo.extend((k,level+1,t) for k in purchase['gained'])


if __name__=='__main__':
    print(json.dumps(list(study()),indent=2))
