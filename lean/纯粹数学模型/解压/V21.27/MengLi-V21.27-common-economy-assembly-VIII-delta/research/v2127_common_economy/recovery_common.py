"""Restricted two-target public graph, exact positive-support recovery.
Same action/fee functions as common.py; task macro allowed only if certified.
Synthetic disturbance clears both tools and compiled predicates. Not full life guarantee."""
import common as C
from functools import lru_cache
from itertools import product
import sys,json
from pathlib import Path
sys.path.insert(0,str(C.HERE.parent/'v215_value'))
from value import recurrent
from relation import safety_kernel

def trial(grant,mode,dwell):
 p=C.Planner('rich',mode,grant);pools=((),(3,),(7,),(3,7));orgs=(0,3,7);targets=(3,7)
 @lru_cache(None)
 def ends(s,g,r,pool,org,k):
    out={(rr,a[1],a[2]) for a,rr,v,fee,ok in p.finishes(s,g,r,pool,org) if ok}
    for a,ss,rr,pp,oo,fee in p.options(s,g,r,pool,org,k):
        if pp in pools and oo in orgs:out.update(ends(ss,g,rr,pp,oo,k-1))
    return frozenset(out)
 X=list(product(range(1,C.CAP+1),pools,orgs,range(dwell+1),(-1,*targets)));ix={x:i for i,x in enumerate(X)};acts={};T=set()
 for i,(r,po,o,c,g) in enumerate(X):
    if g==-1:
        if po and o:T.add(i)
        acts[i]={'reveal':{ix[r,po,o,c,z] for z in targets}};continue
    rr=p.opening(r)-C.PLAN;row={}
    if rr>=C.RES:
        for a in ends(1,g,rr,po,o,C.LIMIT):
            r1,po1,o1=a;succ={ix[r1,po1,o1,max(0,c-1),-1]}
            if not c:succ.add(ix[r1,(),0,dwell,-1])
            row[a]=succ
    acts[i]=row
 safe=set(range(len(X)));K,_,_=safety_kernel(safe,acts,safe);R,ranks,sizes=recurrent(acts,safe,T);assert R<=K
 for i in R:
    assert any(s and s<=R and (i in T or all(ranks[j]<ranks[i] for j in s)) for s in acts[i].values())
 start=ix[4,(),0,0,-1];return dict(grant=grant,mode=mode,dwell=dwell,states=len(X),boundary_safe=sum(X[i][-1]==-1 for i in K),boundary_recurrent=sum(X[i][-1]==-1 for i in R),initial_safe=start in K,initial_recurrent=start in R,max_rank=max(ranks.values(),default=0),iterations=sizes)
if __name__=='__main__':
 rows=[]
 for d,g in [(3,5),(3,6),(3,8),(0,8)]:
    for m in ('joint','joint_uncoupled'):
        r=trial(g,m,d);rows.append(r);print(r,flush=True)
 (C.HERE/'recovery.json').write_text(json.dumps(rows,indent=2))
