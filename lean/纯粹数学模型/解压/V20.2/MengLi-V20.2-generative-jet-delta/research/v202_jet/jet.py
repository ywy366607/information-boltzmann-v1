"""Native affine first jets, analytic local derivatives; no historical event replay.
Full and projected directions refer to the same shared perturbation of actual raw versions.
"""
import torch
from native_v200 import H,D,P,transition,predict
from algebra import affine

# raw head coordinates: k (D), v (D), alpha, beta.
R=2*D+2

def local_jet(raw, basis):
    # basis [R,K], same basis in every event/head, independently parameterized.
    q=raw.reshape(-1,H,R); k0=q[...,:D]; norm=k0.norm(dim=-1,keepdim=True)
    k=k0/norm.clamp_min(1e-12);v=q[...,D:2*D]
    a=torch.sigmoid(q[...,-2]+4);b=torch.sigmoid(q[...,-1])
    dk=(basis[:D].T-k[...,None,:]*(k[...,None,:]*basis[:D].T).sum(-1,keepdim=True))/norm.clamp_min(1e-12)[...,None]
    dk=torch.where((norm>1e-12)[...,None],dk,basis[:D].T/1e-12)
    dv=basis[D:2*D].T;da=(a*(1-a))[...,None]*basis[-2];db=(b*(1-b))[...,None]*basis[-1]
    outer=lambda x,y:x[..., :,None]*y[...,None,:]
    I=torch.eye(D,dtype=raw.dtype,device=raw.device);kk=outer(k,k);Q=I-b[...,None,None]*kk
    A=a[...,None,None]*Q;B=b[...,None,None]*outer(v,k)
    dA=da[...,None,None]*Q[...,None,:,:]-a[...,None,None,None]*(db[...,None,None]*kk[...,None,:,:]+b[...,None,None,None]*(outer(dk,k[...,None,:])+outer(k[...,None,:],dk)))
    dB=db[...,None,None]*outer(v,k)[...,None,:,:]+b[...,None,None,None]*(outer(dv,k[...,None,:])+outer(v[...,None,:],dk))
    return A,B,dA,dB

def compose_jet(first,second):
    A,B,dA,dB=first;C,E,dC,dE=second
    return A@C,B@C+E,dA@C.unsqueeze(-3)+A.unsqueeze(-3)@dC,dB@C.unsqueeze(-3)+B.unsqueeze(-3)@dC+dE

def apply_jet(S,J,jet):
    A,B,dA,dB=jet
    return S@A+B,J@A.unsqueeze(-3)+S.unsqueeze(-3)@dA+dB

class Trace:
    """Exact online tangent on fixed directions. No historical raw/S retained.
    decay=1: shared historical perturbation; decay<1: age-weighted perturbation.
    reset() erases credit only, never S.
    """
    def __init__(self,n,basis,decay=1.):
        self.basis=basis;self.K=basis.shape[1];self.decay=decay;self.J=torch.zeros(n,H,6,self.K,D,D,dtype=basis.dtype);self.n=n;self.idx=torch.arange(n);self.work=0;self.steps=0
    @torch.no_grad()
    def advance(self,S,tok,raw,valid):
        A,B,dA,dB=local_jet(raw,self.basis)
        old=self.J;new=(old@A[:,:,None,None])*self.decay
        src=S[:,:,None]@dA+dB
        # index per body & head
        new[self.idx[:,None],torch.arange(H)[None,:],tok[:,None]]+=src
        self.J=torch.where(valid[:,None,None,None,None,None],new,old)
        self.work+=int(valid.sum());self.steps+=1
    def reset(self,mask):self.J[mask]=0
    @torch.no_grad()
    def gradient(self,S,W,b,a,e,learn):
        p=predict(S,W,b);pa=p[self.idx,a];dl=(pa-e.to(pa.dtype))*learn
        gS=W[self.idx,:,a].reshape(self.n,H,D,D)*dl[:,None,None,None]
        g=torch.einsum('nhtrij,nhij->nhtr',self.J,gS)
        raw=torch.einsum('nhtr,pr->nthp',g,self.basis).reshape(self.n,6,P)
        gw=S.flatten(1)[:,:,None]*torch.nn.functional.one_hot(a,3)[:,None,:]*dl[:,None,None]
        gb=torch.nn.functional.one_hot(a,3)*dl[:,None]
        return raw,gw,gb

class FactorTrace(Trace):
    """Rank-one tangent transport. Derivative of normalization and gates is
    compiled once per actual raw version. Cached factors, never cached evidence.
    """
    def __init__(self,n,basis,decay=1.,cache=True):
        super().__init__(n,basis,decay);self.cache=cache;self.valid=torch.zeros(n,6,dtype=torch.bool);self.raws=torch.zeros(n,6,P,dtype=basis.dtype);self.cache_hits=0;self.builds=0
        self.factors=[torch.zeros(n,6,H,*s,dtype=basis.dtype) for s in [(D,),(D,),(),(),(self.K,D),(self.K,),(self.K,)]] if cache else []
        if not cache:self.valid=None;self.raws=None
    def make(self,raw):
        q=raw.reshape(-1,H,R);k0=q[...,:D];norm=k0.norm(dim=-1,keepdim=True);k=k0/norm.clamp_min(1e-12);v=q[...,D:2*D];a=torch.sigmoid(q[...,-2]+4);b=torch.sigmoid(q[...,-1]);dk=(self.basis[:D].T-k[...,None,:]*(k[...,None,:]*self.basis[:D].T).sum(-1,keepdim=True))/norm.clamp_min(1e-12)[...,None];dk=torch.where((norm>1e-12)[...,None],dk,self.basis[:D].T/1e-12);da=(a*(1-a))[...,None]*self.basis[-2];db=(b*(1-b))[...,None]*self.basis[-1];return k,v,a,b,dk,da,db
    def get(self,tok,raw):
        if not self.cache:self.builds+=self.n;return self.make(raw)
        good=self.valid[self.idx,tok] & (self.raws[self.idx,tok]==raw).all(-1);self.cache_hits+=int(good.sum());bad=~good;ix=self.idx[bad];t=tok[bad];self.builds+=len(ix)
        if bad.any():
            for dst,src in zip(self.factors,self.make(raw[bad])):dst[ix,t]=src
            self.raws[ix,t]=raw[bad];self.valid[ix,t]=True
        return [x[self.idx,tok] for x in self.factors]
    @torch.no_grad()
    def advance(self,S,tok,raw,valid):
        k,v,a,b,dk,da,db=self.get(tok,raw);outer=lambda x,y:x[..., :,None]*y[...,None,:]
        J=self.J;Jk=(J@k[:,:,None,None,:,None]).squeeze(-1)
        new=a[:,:,None,None,None,None]*(J-b[:,:,None,None,None,None]*outer(Jk,k[:,:,None,None,:]))*self.decay
        Sk=(S@k[...,None]).squeeze(-1);Sdk=(S[:,:,None]@dk[...,None]).squeeze(-1);err=v-a[...,None]*Sk
        de=self.basis[D:2*D].T-da[...,None]*Sk[:,:,None,:]-a[...,None,None]*Sdk
        src=da[...,None,None]*S[:,:,None]+db[...,None,None]*outer(err,k)[:,:,None]+b[...,None,None,None]*(outer(de,k[:,:,None,:])+outer(err[:,:,None,:],dk))
        new[self.idx[:,None],torch.arange(H)[None,:],tok[:,None]]+=src
        self.J=torch.where(valid[:,None,None,None,None,None],new,J);self.work+=int(valid.sum());self.steps+=1
    def cache_floats(self):return (sum(x[0].numel() for x in self.factors)+self.raws[0].numel()) if self.cache else 0
