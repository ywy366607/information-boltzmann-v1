"""Same-process sequential CPU benchmark, no independent audit in timed section."""
from run13 import *
import random,statistics

def run():
    rng=random.Random(20261212);out=[]
    cases=[(w,m,11+11*(i%3)) for i,w in enumerate(('valid','mismatch','outside_word','outside')) for m in ('shadow_both','linked')]
    methods=['baseline','none','lru64','second64']
    # warm all paths once; order randomized per case, no parallel processes.
    def f(t,s,w,m,p):return run12(t,s,w,m,'cert') if p=='baseline' else run13(t,s,w,m,p)
    for p in methods:f(11,102011,'valid','shadow_word',p)
    for w,m,t in cases:
        order=methods.copy();rng.shuffle(order);r={};h=None
        for p in order:
            x=f(t,102000+t,w,m,p);r[p]=x
        for p in methods:compare(r[p],r['baseline'])
        out.append(dict(world=w,mode=m,train=t,order=order,cpu={p:r[p]['cpu'] for p in methods}))
    z=dict(cases=out,mean={p:statistics.mean(x['cpu'][p] for x in out) for p in methods},median_ratio={p:statistics.median(x['cpu'][p]/x['cpu']['baseline'] for x in out) for p in methods});(HERE/'benchmark.json').write_text(json.dumps(z,indent=2));print(z['mean'],z['median_ratio'])
if __name__=='__main__':run()
