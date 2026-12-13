"""V21.22: tangent views of the V21.21 exact carrier, not a second posterior.
Fixed shared logit directions: hazard and four mixture probabilities. Real
marks only; predictions do not update either the primal or the tangent.
"""
import sys, json, gzip, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent.parent
sys.path.insert(0,str(ROOT/'research/v2121_semantic_assembly'))
import semantic_assembly as S
U,A=S.U,S.A
N=A.N; K=5; H=A.HAZARD; M=np.array(A.MIX[1:])
NAMES=['hazard_logit','x_mix_logit','y_mix_logit','xor_mix_logit','bias_mix_logit']

def factor_jet(f):
    l=f.vector();dl=np.zeros((K,len(l)))
    z=f.n/N
    for c,m in enumerate(M):
        bits=np.unpackbits(np.frombuffer(f.masks[c].to_bytes(S.BYTES,'little'),np.uint8),bitorder='little')[:N]
        dl[c+1,1+c*N:1+(c+1)*N]=m*(1-m)*(bits-z)
    return l,dl

def hazard_jet(p,J):
    q=U.advance(p);d=(1-H)*J+H*J.sum(axis=1,keepdims=True)*A.PRIOR
    d[0]+=H*(1-H)*(p.sum()*A.PRIOR-p)
    return q,d

def diag_jet(p,J,l,dl):return p*l,J*l+p*dl

def normalize_jet(u,du,p=None):
    z=float(u.sum())
    if z<=0 or not np.isfinite(z):raise ValueError('zero mass')
    p=u/z if p is None else p
    dz=du.sum(axis=1)
    return p,(du-p*dz[:,None])/z,dz/z

def ratio_jet(f,g):
    l,dl=factor_jet(f);m,dm=factor_jet(g)
    if np.any(l<=0):raise ValueError('nonpositive prefix; outside this model')
    ratio=m/l
    return ratio,(dm-ratio*dl)/l

def finite_normalize(u,du):
    """Exact finite difference in normalized state (not a JVP)."""
    p,z=U.normalized(u);_,zz=U.normalized(u+du)
    return (du-p*du.sum())/zz

class Carrier(S.Carrier):
    def __init__(self,cache_limit=7):
        super().__init__(cache_limit);self.J=np.zeros((K,len(self.p)));self.glog=np.zeros(K);self.total_glog=np.zeros(K)
    def start(self,t,x,y,g):
        p,J=self.p,self.J
        super().start(t,x,y,g)
        q,d=hazard_jet(p,J);u,du=diag_jet(q,d,*factor_jet(self.factor))
        _,self.J,self.glog=normalize_jet(u,du,self.p);self.total_glog+=self.glog
    def read_jet(self):
        mass,scores=self.view();dm=np.stack([np.bincount(A.GROUP,weights=j,minlength=5) for j in self.J]);ds=[]
        for i in range(3):
            r,dr=ratio_jet(self.factor,self.sem.extend(i,self.g)[2]);ds.append(self.J@r+dr@self.p)
        return mass,scores,dm,np.stack(ds,axis=1)
    def commit(self,req,reply):
        p,J,f=self.p,self.J,self.factor
        v=super().commit(req,reply)
        fnew=self.sem.factor(self.sem.iid,self.sem.masks)
        u,du=diag_jet(p,J,*ratio_jet(f,fnew))
        _,self.J,dlog=normalize_jet(u,du,self.p);self.glog+=dlog;self.total_glog+=dlog
        return v

def run(seed,variant):
    b=Carrier();port=A.O.Port();wallet=A.CAP;prev=0;rows=[];jets=[];peak=0.;peakscore=0.
    for row in A.schedule(seed,variant):
        t,x,y,g,tie=[row[k] for k in ('t','x','y','g','tie')];entry=U.digest(b.p);opening=min(A.CAP,wallet+A.GRANT);wallet=opening
        b.start(t,x,y,g);mass,scores,dm,ds=b.read_jet();c=A.select(mass,scores);fee=A.PLAN+A.SEARCH+A.SWITCH*(prev!=c);prev=c;wallet-=fee
        order=A.V.order(scores if c else np.ones(3)/3,tie);ids={w:100+3*t+i for i,w in enumerate(A.W)};port.ids={v:k for k,v in ids.items()};port.open(row['actual'],0,t);events=[]
        peakscore=max(peakscore,float(abs(ds.sum(1)).max()))
        for w in order:
            wallet-=A.PROBE;assert wallet>=A.RES;req=b.issue(w,ids);rep=port.execute(req,1.,0.);v=b.commit(req,rep);events.append([w,req.hex(),rep.hex(),v]);peak=max(peak,float(abs(b.J.sum(1)).max()))
            if b.finished:break
        assert b.finished
        rows.append(dict(t=t,x=x,y=y,g=g,tie=tie,phase=row['phase'],c=c,mass=mass.tolist(),scores=scores.tolist(),order=order,opening=opening,fee=fee,wallet=wallet,events=events,entry=entry,exit=U.digest(b.p),logmass=b.logmass))
        jets.append(dict(dlog=b.glog.tolist(),ds=ds.tolist(),dm=dm.tolist(),jhash=U.digest(b.J)))
    return (dict(seed=seed,variant=variant,T=len(rows)),rows),jets,dict(tangent_mass=peak,score_mass=peakscore,total_gradient=b.total_glog.tolist())

def main():
    A.torch.set_num_threads(1);out=[];jets=[];stats=[];t=time.perf_counter()
    for v,seeds in [('main',range(12)),('holdout',range(100,108))]:
        for seed in seeds:
            r,j,s=run(seed,v);out.append(r);jets.append(j);stats.append(s)
    old=json.load(gzip.open(S.HERE/'flows.json.gz'));assert json.loads(json.dumps(out))==old
    with gzip.GzipFile(filename=str(HERE/'jets.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(jets,separators=(',',':')).encode())
    result=dict(flows=len(out),tasks=sum(len(r[1]) for r in out),receipts=sum(len(x['events']) for r in out for x in r[1]),exact_primal_match=True,tangent_bytes=K*A.PRIOR.nbytes,posterior_bytes=A.PRIOR.nbytes,max_tangent_mass=max(s['tangent_mass'] for s in stats),max_score_mass=max(s['score_mass'] for s in stats),directions=NAMES,seconds=time.perf_counter()-t,per_flow=stats)
    (HERE/'summary.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='per_flow'})
if __name__=='__main__':main()
