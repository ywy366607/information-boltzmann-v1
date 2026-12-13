"""V21.20: single exact recognition carrier for the V21.18 finite model.
Reuses public factor grammar, port, ordering, selection. No GDN in this execution path.
Current-task conditional likelihood is derived from joint likelihood; no duplicate evidence.
"""
import sys, hashlib, json, gzip, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent.parent
sys.path.insert(0,str(ROOT/'research/v2118_adaptation'))
import adapt as A
O=A.O

def normalized(x):
    z=float(np.sum(x));
    if not np.isfinite(z) or z<=0 or np.any(x<0): raise ValueError('impossible or invalid measure')
    return x/z,z

def advance(p, h=A.HAZARD, prior=A.PRIOR):
    # row p @ ((1-h)I+h 1 prior^T); valid for unnormalised measure too.
    return (1-h)*p+h*p.sum()*prior

def condition(p, likelihood): return normalized(p*likelihood)
def digest(p):return hashlib.sha256(p.tobytes()).hexdigest()

class JointCarrier:
    """One persistent measure, bounded within-task public prefix, single live ticket."""
    def __init__(self):
        self.p=A.PRIOR.copy();self.epoch=-1;self.seq=0;self.pending=None;self.finished=True;self.version=0
    def start(self,t,x,y,g):
        if self.pending is not None or not self.finished or t!=self.epoch+1:raise ValueError('scope')
        pred=advance(self.p);self.x=x;self.y=y;self.g=g;self.obs=[];self.epoch=t;self.finished=False
        self.lik=A.factors(x,y,g);self.p,z=condition(pred,self.lik);self.logmass=float(np.log(z));self.version+=1
    def view(self):
        # Both views of exactly the same conditional measure. Does not mutate it.
        if self.finished or self.obs:raise ValueError("entry view only")
        mass=np.bincount(A.GROUP,weights=self.p,minlength=5)
        scores=np.array([self.p@(A.factors(self.x,self.y,self.g,tuple(self.obs)+((i,self.g),))/self.lik) for i in range(3)])
        return mass,scores
    def issue(self,w,ids):
        if self.pending is not None or self.finished or A.W.index(w) in dict(self.obs):raise ValueError('issue')
        req=O.packet(self.seq+1,self.epoch,('plate',w),ids);self.pending=(self.version,w,req);return req
    def commit(self,req,reply):
        if self.pending is None or self.pending[0]!=self.version or self.pending[2]!=req:raise ValueError('ticket')
        _,ok,v=O.decode(reply,req)
        if not ok:raise ValueError('failed probe outside declared world')
        obs=self.obs+[(A.W.index(self.pending[1]),v)]
        lik=A.factors(self.x,self.y,self.g,tuple(obs));p,z=condition(self.p,lik/self.lik)
        self.p=p;self.lik=lik;self.obs=obs;self.logmass+=float(np.log(z));self.pending=None;self.seq+=1;self.version+=1;self.finished=(v==self.g)
        if self.finished:self.lik=None
        return v

def run(seed,variant):
    b=JointCarrier();port=O.Port();wallet=A.CAP;prev=0;rows=[]
    for row in A.schedule(seed,variant):
        t,x,y,g,tie=[row[k] for k in ('t','x','y','g','tie')];entry=digest(b.p);opening=min(A.CAP,wallet+A.GRANT);wallet=opening
        b.start(t,x,y,g);mass,scores=b.view();c=A.select(mass,scores);fee=A.PLAN+A.SEARCH+A.SWITCH*(prev!=c);prev=c;wallet-=fee
        order=A.V.order(scores if c else np.ones(3)/3,tie);ids={w:100+3*t+i for i,w in enumerate(A.W)};port.ids={v:k for k,v in ids.items()};port.open(row['actual'],0,t);events=[]
        for w in order:
            wallet-=A.PROBE;assert wallet>=A.RES;req=b.issue(w,ids);rep=port.execute(req,1.,0.);v=b.commit(req,rep);events.append([w,req.hex(),rep.hex(),v]);
            if b.finished:break
        assert b.finished
        rows.append(dict(t=t,x=x,y=y,g=g,tie=tie,phase=row['phase'],c=c,mass=mass.tolist(),scores=scores.tolist(),order=order,opening=opening,fee=fee,wallet=wallet,events=events,entry=entry,exit=digest(b.p),logmass=b.logmass))
    return dict(seed=seed,variant=variant,T=len(rows)),rows

def summarize(out):
    ans={}
    for variant in ('main','holdout'):
        rs=[r for m,rr in out if m['variant']==variant for r in rr];ans[variant]={}
        for phase in ('all',)+A.PHASES:
            rr=[r for r in rs if phase=='all' or r['phase']==phase];ans[variant][phase]=dict(n=len(rr),cost=float(np.mean([r['opening']-r['wallet'] for r in rr])),probes=float(np.mean([len(r['events']) for r in rr])))
    return ans
if __name__=='__main__':
    A.torch.set_num_threads(1);out=[run(seed,v) for v,seeds in [('main',range(12)),('holdout',range(100,108))] for seed in seeds]
    with gzip.GzipFile(filename=str(HERE/'flows.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(out,separators=(',',':')).encode())
    s=summarize(out);(HERE/'summary.json').write_text(json.dumps(s,indent=2));print({v:x['all'] for v,x in s.items()})
