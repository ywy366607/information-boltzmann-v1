"""Joint law/state positive operator model, with immutable causal slots for delayed receipts."""
import numpy as np, json, math, time, itertools
from pathlib import Path
from dataclasses import dataclass
from gob1_reference import kernel, fit, Positive
HERE=Path(__file__).resolve().parent

def joint(K,h):
    # r,z -> r',z'; regime changes after the mark and physical transition.
    H=np.array([[1-h,h],[h,1-h]])
    return np.einsum('raezj,rs->aer z s j'.replace(' ',''),K,H).reshape(2,2,2*K.shape[-1],2*K.shape[-1])

def stream(seed,n,h=.012,mode='random'):
    rng=np.random.default_rng(seed); a=rng.integers(2,size=n); e=np.empty(n,int); regimes=np.empty(n,int)
    r=0; z=int(rng.integers(4)); K=np.stack([kernel(),kernel(True)]); cdf=np.cumsum(K.transpose(0,1,3,2,4).reshape(2,2,4,8),axis=-1); u=rng.random(n); flip=rng.random(n)
    for t,v in enumerate(a):
        regimes[t]=r;k=np.searchsorted(cdf[r,v,z],u[t]);e[t],z=divmod(k,4)
        if mode=='random':r^=int(flip[t]<h)
        elif mode=='abrupt':r=int(t+1>=n//2)
    return a,e,regimes

def joint_fit(a,e,d,seed,iters=65,chunk=128):
    rng=np.random.default_rng(seed);K=rng.gamma(.8,1,size=(2,2,2,d,d))+.05;K/=K.sum(axis=(2,4),keepdims=True);h=.025;N=len(a)//chunk;X=(a[:N*chunk]*2+e[:N*chunk]).reshape(N,chunk).T;r=2*d;F=np.empty((chunk+1,N,r));ll=[]
    for _ in range(iters):
        Q=joint(K,h).reshape(4,r,r);F[0]=1/r;sc=np.empty((chunk,N));cnt=np.full((4,r,r),.002)
        for t in range(chunk):
            v=np.einsum('bi,bij->bj',F[t],Q[X[t]]);sc[t]=v.sum(axis=1);F[t+1]=v/sc[t,:,None]
        back=np.ones((N,r))
        for t in range(chunk-1,-1,-1):
            b=back/sc[t,:,None];f=F[t]
            for k in range(4):
                mask=X[t]==k;cnt[k]+=Q[k]*(f[mask].T@b[mask])
            back=np.einsum('bij,bj->bi',Q[X[t]],b)
        c=cnt.reshape(2,2,2,d,2,d);K=c.sum(axis=4).transpose(2,0,1,3,4);K/=K.sum(axis=(2,4),keepdims=True)
        switches=c[:,:,0,:,1,:].sum()+c[:,:,1,:,0,:].sum();h=float(np.clip(switches/c.sum(),.0005,.20));ll.append(float(-np.log(sc).mean()))
    return K,h,ll

def project_independent(b):
    x=b.reshape(2,-1);return np.outer(x.sum(axis=1),x.sum(axis=0)).reshape(-1)

def propagate(b,M,independent=False):
    x=b@M;mass=x.sum()
    if not np.isfinite(mass) or mass<=0:raise ValueError('zero or invalid mass: contradiction, not reset')
    x=x/mass
    return project_independent(x) if independent else x

def predict(b,K,a):return np.einsum('i,eij->e',b,K[a])

def word(b,K,aa):
    s=b[None,:]
    for a in aa:s=np.einsum('bi,eij->bej',s,K[a]).reshape(-1,len(b))
    return s.sum(axis=1)

@dataclass(frozen=True)
class Ticket:
    slot:int; action:int; version:int; session:str

class Body:
    """Bounded pending frontier. Kernel version is frozen in this witness.
    Each slot initially marginalizes its mark. Actual evidence substitutes the
    slot's factor, never appends an extra transition. All closed slots compact.
    """
    def __init__(self,K,mode='joint',bound=16,session='body'):
        self.K=np.array(K,copy=True);self.K.flags.writeable=False;self.base=np.ones(K.shape[-1])/K.shape[-1];self.b=self.base.copy();self.pending=[];self.next=0;self.front=0;self.version=0;self.session=session;self.mode=mode;self.bound=bound;self.mults=0;self.peak=0;self.commits=0;self.rejected=0;self.logmass=0.
    def _step(self,b,M):
        self.mults+=1;return propagate(b,M,self.mode=='independent')
    def _factor(self,row):
        t,e=row;return self.K[t.action].sum(axis=0) if e is None else self.K[t.action,e]
    def _rebuild(self):
        b=self.base.copy()
        for row in self.pending:b=self._step(b,self._factor(row))
        self.b=b
    def issue(self,a):
        if len(self.pending)>=self.bound:raise ValueError('frontier full')
        if a not in (0,1):raise ValueError('invalid action')
        t=Ticket(self.next,int(a),self.version,self.session);self.next+=1;self.pending.append([t,None]);self.b=self._step(self.b,self.K[a].sum(axis=0));self.peak=max(self.peak,len(self.pending));return t
    def commit(self,t,e):
        j=t.slot-self.front
        if not (0<=j<len(self.pending)) or self.pending[j][0]!=t or self.pending[j][1] is not None or e not in (0,1):
            self.rejected+=1;return False
        self.pending[j][1]=int(e);self.commits+=1
        if self.mode=='arrival':
            # Deliberately bad control: observe old evidence on current state.
            # Uses same true receipt once, but at wrong time and adds transition.
            self.b=self._step(self.b,self.K[t.action,e])
        while self.pending and self.pending[0][1] is not None:
            row=self.pending.pop(0);self.base=self._step(self.base,self._factor(row));self.front+=1
        if self.mode!='arrival':self._rebuild()
        return True

def eval_sync(K,a,e,truth=None,independent=False):
    b=np.ones(K.shape[-1])/K.shape[-1];loss=[];tv=[];q=np.ones(truth.shape[-1])/truth.shape[-1] if truth is not None else None;rng=np.random.default_rng(444)
    for t,(u,v) in enumerate(zip(a,e)):
        loss.append(float(-np.log(predict(b,K,u)[v])))
        if truth is not None and t%32==0:
            aa=rng.integers(2,size=4);p=word(b,K,aa);assert p.min()>=0 and abs(p.sum()-1)<1e-10;tv.append(float(abs(p-word(q,truth,aa)).sum()/2))
        b=propagate(b,K[u,v],independent)
        if truth is not None:q=propagate(q,truth[u,v])
    return dict(nll=float(np.mean(loss)),tv4=float(np.mean(tv)) if tv else None)

def eval_delayed(K,a,e,delays,mode='joint',truth=None):
    b=Body(K,mode);oracle=Body(truth,'joint') if truth is not None else None;due={};loss=[];tv=[];rng=np.random.default_rng(444);known={};maxerr=0.;audit_checks=0;dupes=0
    def settle(tickets):
        nonlocal dupes
        for t,u,v in tickets:
            assert b.commit(t,v)
            if oracle:assert oracle.commit(u,v)
            known[t.slot]=v
            if t.slot%17==0:
                old=b.b.copy();assert not b.commit(t,v);np.testing.assert_array_equal(old,b.b);dupes+=1
    for i,(u,v,d) in enumerate(zip(a,e,delays)):
        settle(due.pop(i,[]));loss.append(float(-np.log(predict(b.b,K,u)[v])))
        if oracle and i%32==0:
            aa=rng.integers(2,size=4);p=word(b.b,K,aa);assert p.min()>=0 and abs(p.sum()-1)<1e-10;tv.append(float(abs(p-word(oracle.b,truth,aa)).sum()/2))
        # Independent reference multiplies the full history from the beginning.
        if mode=='joint' and i%257==0:
            x=np.ones(K.shape[-1])/K.shape[-1]
            for j in range(i):x=propagate(x,K[a[j],known[j]] if j in known else K[a[j]].sum(axis=0))
            maxerr=max(maxerr,float(abs(x-b.b).max()));audit_checks+=1
        t=b.issue(u);ot=oracle.issue(u) if oracle else None;due.setdefault(i+int(d)+1,[]).append((t,ot,v))
    for k in sorted(due):settle(due[k])
    assert not b.pending and b.commits==len(a);return dict(nll=float(np.mean(loss)),tv4=float(np.mean(tv)) if tv else None,peak=b.peak,mults=b.mults,duplicate_rejections=dupes,audit_checks=audit_checks,max_audit_error=maxerr)
