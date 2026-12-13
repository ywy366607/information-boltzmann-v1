"""V21.21: exact semantic factor backend of V21.20 JointCarrier.
V18.24 canonical diagonal semantics + V19.8 scoped factor reuse, specialized
 to V21.18 mixture likelihood. No independent posterior or retained history.
"""
import sys,json,gzip,time,hashlib,itertools
from pathlib import Path
from dataclasses import dataclass
from collections import Counter
from functools import lru_cache
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent
sys.path.insert(0,str(ROOT/'research/v2120_assembly'))
import assembly as U
A=U.A
N=A.N; MIX=np.asarray(A.MIX[1:])[:,None]; BYTES=(N+7)//8

def bits(a):return int.from_bytes(np.packbits(a,bitorder='little').tobytes(),'little')
# public immutable dictionary, no learned information; one factor per primitive predicate
TARGET={g:bits(np.any(A.B==g,axis=1)) for g in range(1,8)}
EQ={(i,g):bits(A.B[:,i]==g) for i in range(3) for g in range(1,8)}

@dataclass(frozen=True)
class Factor:
    # iid support cardinality and exact persistent-hypothesis membership masks
    n:int
    masks:tuple
    def vector(self):
        # Transient numerical view, never kept as a second posterior.
        z=self.n/N
        m=np.unpackbits(np.frombuffer(b''.join(x.to_bytes(BYTES,'little') for x in self.masks),dtype=np.uint8).reshape(4,BYTES),axis=1,bitorder='little')[:,:N]
        return np.r_[z,(MIX*m+(1-MIX)*z).ravel()]
    def key(self):return (self.n,self.masks)
    def logical_bytes(self):return 2+4*BYTES

class Semantics:
    def __init__(self,cache_limit=7):
        if not isinstance(cache_limit,int) or not 0<=cache_limit<=7:raise ValueError("cache_limit")
        self.cache_limit=cache_limit;self.work=Counter();self.cache={};self.peak=0
    def begin(self,x,y,g):
        if g not in TARGET:raise ValueError('target')
        self.g=g;self.maps=tuple(tuple(i-1 for i in A.ftrs(x,y,c)) for c in A.CS)
        self.iid=TARGET[g];self.masks=(self.iid,)*4
        return self.factor(self.iid,self.masks)
    def factor(self,iid,masks):
        n=iid.bit_count()
        if n==0:raise ValueError('zero mass')
        return Factor(n,tuple(masks))
    def extend(self,i,v):
        if (i,v) not in EQ:raise ValueError('mark')
        iid=self.iid&EQ[i,v];masks=tuple(m&EQ[f[i],v] for m,f in zip(self.masks,self.maps));self.work['predicate_intersections']+=5
        return iid,masks,self.factor(iid,masks)
    def view(self,f):
        # No cross-epoch evidence cache. Only derived numerical semantic views.
        key=f.key();self.work['factor_reads']+=1
        if key in self.cache:self.work['factor_hits']+=1;return self.cache[key]
        p=f.vector();self.work['factor_builds']+=1
        # Task-local bounded memo (target + three predictive + up to three actual factors).
        if self.cache_limit:
            if len(self.cache)>=self.cache_limit:self.cache.pop(next(iter(self.cache)))
            self.cache[key]=p;self.peak=max(self.peak,len(self.cache))
        return p
    def clear(self):self.cache.clear()

class Carrier(U.JointCarrier):
    def __init__(self,cache_limit=7):super().__init__();self.sem=Semantics(cache_limit)
    def start(self,t,x,y,g):
        if self.pending is not None or not self.finished or t!=self.epoch+1:raise ValueError('scope')
        self.sem.clear();f=self.sem.begin(x,y,g);p,z=U.condition(U.advance(self.p),self.sem.view(f))
        self.x=x;self.y=y;self.g=g;self.obs=[];self.epoch=t;self.finished=False;self.p=p;self.factor=f;self.logmass=float(np.log(z));self.version+=1
    def view(self):
        if self.finished or self.obs:raise ValueError('entry view only')
        mass=np.bincount(A.GROUP,weights=self.p,minlength=5);den=self.sem.view(self.factor)
        scores=np.array([self.p@(self.sem.view(self.sem.extend(i,self.g)[2])/den) for i in range(3)])
        return mass,scores
    def commit(self,req,reply):
        if self.pending is None or self.pending[0]!=self.version or self.pending[2]!=req:raise ValueError('ticket')
        _,ok,v=A.O.decode(reply,req)
        if not ok:raise ValueError('failed probe outside declared world')
        i=A.W.index(self.pending[1]);iid,masks,f=self.sem.extend(i,v)
        p,z=U.condition(self.p,self.sem.view(f)/self.sem.view(self.factor))
        # Commit only after all validation; no second evidence assimilation.
        self.p=p;self.sem.iid=iid;self.sem.masks=masks;self.factor=f;self.obs.append((i,v));self.logmass+=float(np.log(z));self.pending=None;self.seq+=1;self.version+=1;self.finished=(v==self.g)
        if self.finished:self.factor=None;self.sem.clear()
        return v

def task_operator(x,y,g,obs):
    """One ordered task macro H D_full. D factors commute only within task
    where the common hidden output is fixed. Never commute across H."""
    s=Semantics();f=s.begin(x,y,g)
    for i,v in obs:s.iid,s.masks,f=s.extend(i,v)
    return f

def apply_macro(p,f):return U.condition(U.advance(p),f.vector())

def run(seed,variant,cache_limit=7):
    b=Carrier(cache_limit);port=A.O.Port();wallet=A.CAP;prev=0;rows=[]
    for row in A.schedule(seed,variant):
        t,x,y,g,tie=[row[k] for k in ('t','x','y','g','tie')];entry=U.digest(b.p);opening=min(A.CAP,wallet+A.GRANT);wallet=opening
        b.start(t,x,y,g);mass,scores=b.view();c=A.select(mass,scores);fee=A.PLAN+A.SEARCH+A.SWITCH*(prev!=c);prev=c;wallet-=fee
        order=A.V.order(scores if c else np.ones(3)/3,tie);ids={w:100+3*t+i for i,w in enumerate(A.W)};port.ids={v:k for k,v in ids.items()};port.open(row['actual'],0,t);events=[]
        for w in order:
            wallet-=A.PROBE;assert wallet>=A.RES;req=b.issue(w,ids);rep=port.execute(req,1.,0.);v=b.commit(req,rep);events.append([w,req.hex(),rep.hex(),v])
            if b.finished:break
        assert b.finished
        rows.append(dict(t=t,x=x,y=y,g=g,tie=tie,phase=row['phase'],c=c,mass=mass.tolist(),scores=scores.tolist(),order=order,opening=opening,fee=fee,wallet=wallet,events=events,entry=entry,exit=U.digest(b.p),logmass=b.logmass))
    return dict(seed=seed,variant=variant,T=len(rows)),rows,dict(b.sem.work,peak_cached_vectors=b.sem.peak)

def main():
    A.torch.set_num_threads(1);out=[];work=Counter();peak=0;t=time.perf_counter()
    for v,seeds in [('main',range(12)),('holdout',range(100,108))]:
        for seed in seeds:
            m,r,w=run(seed,v);peak=max(peak,w.pop('peak_cached_vectors'));work.update(w);out.append((m,r))
    elapsed=time.perf_counter()-t
    with gzip.GzipFile(filename=str(HERE/'flows.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(out,separators=(',',':')).encode())
    s=dict(results=U.summarize(out),work=dict(work),peak_cached_vectors=peak,elapsed_seconds=elapsed,logical_factor_bytes=Factor(1,(0,)*4).logical_bytes(),dense_factor_bytes=A.PRIOR.nbytes,posterior_bytes=A.PRIOR.nbytes,static_predicate_payload_bytes=(len(TARGET)+len(EQ))*BYTES)
    (HERE/'summary.json').write_text(json.dumps(s,indent=2));print({k:v for k,v in s.items() if k!='results'})
if __name__=='__main__':main()
