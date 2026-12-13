"""Independent finite joint-support regression on Astra's archived real rules.
Unsupported points stay disabled; no external factual claim is made.
"""
from itertools import product,combinations
from pathlib import Path
import json
from material import Kernel,guards
from astra_guard import discover
H=Path(__file__).resolve().parent

def check():
    d=json.loads((H/'gob_guard_extract.json').read_text());X=tuple(product((None,0,1,2),repeat=6));rules=d['rules'];paths={};hits={}
    for x in X:
        hit=[i for i,(g,j) in enumerate(rules) if all(x[k] in v for k,v in g)];ys={rules[i][1] for i in hit};assert len(ys)<=1
        if hit:paths[x]=next(iter(ys));hits[x]=hit
    K=Kernel(X,set(paths.values()),{x:{paths[x]:1} if x in paths else {} for x in X})
    a=(2,None,None,None,None,None);b=(None,None,None,None,2,None);c=(None,)*6;j=paths[a];assert paths[b]==j!=paths[c];assert set(hits[a]).isdisjoint(hits[b]);assert {a,b}<=K.wp({j}) and c not in K.wp({j})
    # Find actual covered single changes preserving output but a covered joint
    # change refuting it. This is a finite archived rule, not new world evidence.
    witness=None
    for x,j in paths.items():
        for i,k in combinations(range(6),2):
            for v,w in product((None,0,1,2),repeat=2):
                if v==x[i] or w==x[k]:continue
                p=list(x);p[i]=v;q=list(x);q[k]=w;r=p.copy();r[k]=w;p,q,r=map(tuple,(p,q,r))
                if paths.get(p)==paths.get(q)==j and r in paths and paths[r]!=j:
                    witness=(x,i,k,p,q,r);break
            if witness:break
        if witness:break
    assert witness is not None
    x,i,k,p,q,r=witness;good=K.wp({paths[x]});ok={t:t in good for t in X};bad=[{i:{v} for i,v in enumerate(t)} for t in X if not ok[t]];g,ref=discover(dict(enumerate(x)),bad,lambda z:tuple(z[i] for i in range(6)) not in good);mins=guards({t:t for t in X},ok,x);assert tuple(i for i,v in g) in mins
    return dict(assignments=len(X),covered=len(paths),distinct_outputs=len(K.dst),common_support=[a,b],mixed_not_covered_by_same_output=c,common_output=paths[a],mixed_output=paths[c],joint_witness=dict(origin=x,positions=[i,k],single=[p,q],joint=r,origin_output=paths[x],joint_output=paths[r]),minimal_guard=g,refutations=ref,zero_conflicts=True)
if __name__=='__main__':
    r=check();(H/'guard_results.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
