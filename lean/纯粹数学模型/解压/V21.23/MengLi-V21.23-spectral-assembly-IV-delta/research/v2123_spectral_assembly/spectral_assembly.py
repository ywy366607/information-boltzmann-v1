"""V21.23: V20.3/4 packed parameter subspace lease on V21.22 normalized Jet.
Primal carrier remains exact; discarded tangent history is not recreated.
V20.5-style pulled-back public-cue readout metric, no future labels.
"""
import sys,json,gzip,time,math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent
sys.path.insert(0,str(ROOT/'research/v2122_change_assembly'))
import change as C
S,U,A=C.S,C.U,C.A
K=C.K
MODES=('full','fixed2','fixed3','norm2','goal2','goal3','adaptive2')

def fnorm(M,p):return float(np.linalg.norm(M/np.sqrt(p)))
def htransport(J):return (1-C.H)*J+C.H*J.sum(axis=1,keepdims=True)*A.PRIOR

def cond_transport(J,l,p,z):
    v=J*l
    return (v-p*v.sum(axis=1,keepdims=True))/z

def readout(p,x,y,g):
    # Frozen one-step public cue (repeat current description), not actual future cue.
    s=S.Semantics(0);f=s.begin(x,y,g);l=f.vector();q=U.advance(p);z=q@l
    H=lambda v:(1-C.H)*v+C.H*(A.PRIOR@v)
    cols=[(A.GROUP==c).astype(float) for c in range(5)]
    for i in range(3):
        v=s.extend(i,g)[2].vector();score=(q@v)/z
        cols.append(H(v-score*l)/z)
    R=np.array(cols).T
    return R/np.maximum(np.linalg.norm(R,axis=0),1e-15)

class Packed(S.Carrier):
    def __init__(self,mode):
        super().__init__();self.mode=mode;self.rank=K if mode=='full' else int(mode[-1]);self.Q=np.eye(K)[:,:self.rank].copy();self.L=np.zeros((self.rank,len(self.p)));self.bound=0.;self.refreshes=0;self.denied=0;self.tail=0.;self.fee=0;self.total_glog=np.zeros(K);self.glog=np.zeros(K)
    def dense(self):return self.Q@self.L # diagnostics only
    def project(self,T,I,p,refresh=False,R=None):
        # T already transported packed coordinates, I is local innovation only.
        low=T+self.Q.T@I
        if refresh:
            M=self.Q@T+I;gram=M@M.T
            if R is not None:
                obs=M@R;gram+=8*(obs@obs.T)
            _,V=np.linalg.eigh(gram);Q=V[:,-self.rank:];L=Q.T@M
            residual=M-Q@L
            self.Q,self.L=Q,L;self.refreshes+=1;self.fee+=1
        else:
            residual=I-self.Q@(self.Q.T@I);self.L=low
        tail=.5*float(np.linalg.norm(np.ptp(residual/p,axis=1)));self.tail+=tail;self.bound+=tail
    def stage(self,old,p,l,dl,allow=False,public=None,hazard=False):
        if hazard:
            q=U.advance(old);T=htransport(self.L);I=np.zeros((K,len(old)));I[0]=C.H*(1-C.H)*(old.sum()*A.PRIOR-old)
            self.bound*=float(np.max((1-C.H)*old/q))
        else:q=old;T=self.L;I=np.zeros((K,len(old)))
        z=float(q@l);Traw=T*l;Iraw=I*l+q*dl
        self.glog+=self.Q@(Traw.sum(1)/z)+Iraw.sum(1)/z
        T=(Traw-p*Traw.sum(1,keepdims=True))/z;I=(Iraw-p*Iraw.sum(1,keepdims=True))/z
         # Normalization subtracts a common score; coordinate oscillations are unchanged.
        want=False
        if public is not None and self.mode.startswith(('norm','goal','adaptive')):
            ratio=fnorm(I-self.Q@(self.Q.T@I),p)/max(fnorm(I,p),1e-15)
            want=self.mode.startswith(('norm','goal')) or ratio>.35
        if want and not allow:self.denied+=1
        R=readout(p,*public) if want and allow and self.mode.startswith(('goal','adaptive')) else None
        self.project(T,I,p,want and allow,R)
    def start(self,t,x,y,g,allow=False):
        old=self.p;super().start(t,x,y,g);self.glog=np.zeros(K);self.stage(old,self.p,*C.factor_jet(self.factor),allow=allow,public=(x,y,g),hazard=True);self.total_glog+=self.glog
    def commit(self,req,reply):
        old,f=self.p,self.factor;before=self.glog.copy();v=super().commit(req,reply);fnew=self.sem.factor(self.sem.iid,self.sem.masks);self.stage(old,self.p,*C.ratio_jet(f,fnew));self.total_glog+=self.glog-before;return v
    def read_jet(self):
        mass,scores=self.view();dm=self.Q@np.stack([np.bincount(A.GROUP,weights=j,minlength=5) for j in self.L]);ds=[]
        for i in range(3):
            r,dr=C.ratio_jet(self.factor,self.sem.extend(i,self.g)[2]);ds.append(self.Q@(self.L@r)+dr@self.p)
        return mass,scores,dm,np.stack(ds,axis=1)
    def bytes(self):return self.Q.nbytes+self.L.nbytes

def run(mode,seed,variant,audit=True):
    b=Packed(mode);ref=C.Carrier() if audit else None;port=A.O.Port();wallet=A.CAP;prev=0;rows=[];stats=[];maxratio=0.;maxerr=0.;maxbound=0.;checks=0;dup=0
    def check():
        nonlocal maxratio,maxerr,maxbound,checks
        if ref is None:return
        np.testing.assert_array_equal(b.p,ref.p);err=fnorm(b.dense()-ref.J,b.p);assert err<=b.bound+2e-10,(err,b.bound);maxerr=max(maxerr,err);maxbound=max(maxbound,b.bound);maxratio=max(maxratio,err/max(b.bound,1e-12));checks+=1
    for row in A.schedule(seed,variant):
        t,x,y,g,tie=[row[k] for k in ('t','x','y','g','tie')];entry=U.digest(b.p);opening=min(A.CAP,wallet+A.GRANT);wallet=opening
        oldfee=b.fee;b.start(t,x,y,g,wallet>=A.RES+3*A.PROBE+A.PLAN+A.SEARCH+A.SWITCH+1);extra=b.fee-oldfee
        if ref:ref.start(t,x,y,g)
        check();mass,scores,dm,ds=b.read_jet();c=A.select(mass,scores);fee=A.PLAN+A.SEARCH+A.SWITCH*(prev!=c);prev=c;wallet-=fee+extra
        if ref:
            _,_,rdm,rds=ref.read_jet();de=float(np.linalg.norm(ds-rds));ge=float(np.linalg.norm(dm-rdm));den=b.factor
            for i in range(3):
                rr,_=C.ratio_jet(den,b.sem.extend(i,g)[2]);sigma=math.sqrt(float(b.p@((rr-b.p@rr)**2)));assert np.linalg.norm(ds[:,i]-rds[:,i])<=b.bound*sigma+2e-10
            stats.append([t,row['phase'],de,ge,fnorm(b.dense()-ref.J,b.p),b.bound,extra])
        order=A.V.order(scores if c else np.ones(3)/3,tie);ids={w:100+3*t+i for i,w in enumerate(A.W)};port.ids={v:k for k,v in ids.items()};port.open(row['actual'],0,t);events=[]
        for w in order:
            wallet-=A.PROBE;assert wallet>=A.RES;req=b.issue(w,ids);rep=port.execute(req,1.,0.);v=b.commit(req,rep);events.append([w,req.hex(),rep.hex(),v])
            if ref:
                assert ref.issue(w,ids)==req;assert ref.commit(req,rep)==v;check()
                old=(b.p.copy(),b.L.copy(),b.Q.copy(),b.bound,b.glog.copy(),b.fee)
                try:b.commit(req,rep)
                except ValueError:pass
                else:raise AssertionError('duplicate accepted')
                for a,d in zip(old,(b.p,b.L,b.Q,b.bound,b.glog,b.fee)):np.testing.assert_array_equal(a,d)
                dup+=1
            if b.finished:break
        assert b.finished
        rows.append(dict(t=t,x=x,y=y,g=g,tie=tie,phase=row['phase'],c=c,mass=mass.tolist(),scores=scores.tolist(),order=order,opening=opening,fee=fee,wallet=wallet,events=events,entry=entry,exit=U.digest(b.p),logmass=b.logmass,extra=extra))
    return rows,stats,dict(mode=mode,seed=seed,variant=variant,rank=b.rank,bytes=b.bytes(),refresh=b.refreshes,denied=b.denied,tasks=len(rows),receipts=sum(len(x['events']) for x in rows),cost=float(np.mean([r['opening']-r['wallet'] for r in rows])),minwallet=min(r['wallet'] for r in rows),maxerr=maxerr,maxbound=maxbound,maxratio=maxratio,checks=checks,duplicates=dup)

def main():
    A.torch.set_num_threads(1);old=json.load(gzip.open(S.HERE/'flows.json.gz'));out=[];details=[];t0=time.perf_counter()
    for mode in MODES:
        for meta,base in old:
            rows,stats,r=run(mode,meta['seed'],meta['variant']);assert len(rows)==len(base)
            for a,b in zip(rows,base):
                for key in b:
                    if key not in ('wallet','opening'):assert json.loads(json.dumps(a[key]))==b[key],key
            out.append(r);details.append(dict(mode=mode,seed=meta['seed'],variant=meta['variant'],stats=stats));print(mode,meta['seed'],r['cost'],flush=True)
    agg={}
    for mode in MODES:
        rs=[r for r in out if r['mode']==mode];ss=np.array([x[2:5] for d in details if d['mode']==mode for x in d['stats']]);agg[mode]=dict(tasks=sum(r['tasks'] for r in rs),receipts=sum(r['receipts'] for r in rs),checks=sum(r['checks'] for r in rs),duplicates=sum(r['duplicates'] for r in rs),refresh=sum(r['refresh'] for r in rs),denied=sum(r['denied'] for r in rs),bytes=rs[0]['bytes'],cost=sum(r['cost']*r['tasks'] for r in rs)/sum(r['tasks'] for r in rs),main_cost=sum(r['cost']*r['tasks'] for r in rs if r['variant']=='main')/sum(r['tasks'] for r in rs if r['variant']=='main'),holdout_cost=sum(r['cost']*r['tasks'] for r in rs if r['variant']=='holdout')/sum(r['tasks'] for r in rs if r['variant']=='holdout'),mean_ds=float(ss[:,0].mean()),mean_dm=float(ss[:,1].mean()),mean_fisher=float(ss[:,2].mean()),maxerr=max(r['maxerr'] for r in rs),maxbound=max(r['maxbound'] for r in rs),maxratio=max(r['maxratio'] for r in rs),minwallet=min(r['minwallet'] for r in rs))
    (HERE/'summary.json').write_text(json.dumps(dict(aggregate=agg,per_flow=out,seconds=time.perf_counter()-t0),indent=2));
    with gzip.GzipFile(filename=str(HERE/'diagnostics.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(details,separators=(',',':')).encode())
    print(json.dumps(agg,indent=2))
if __name__=='__main__':main()
