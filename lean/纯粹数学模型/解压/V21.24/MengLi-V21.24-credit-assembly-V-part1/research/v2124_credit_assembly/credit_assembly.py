"""V21.24: online scheduled-logit Jet, paid update and one-task post-use witness.
Semantic factor grammar / tickets / ordering inherited. No change to old files.
The tangent differentiates a shared offset to the *recorded* parameter schedule,
not the closed optimizer trajectory. Shadow uses same real entry and target receipt.
"""
import sys,json,gzip,math,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent
sys.path.insert(0,str(ROOT/'research/v2123_spectral_assembly'))
import spectral_assembly as P
C,S,U,A=P.C,P.S,P.U,P.A
K=C.K; N=A.N
BASE=np.log(np.r_[C.H,C.M]/(1-np.r_[C.H,C.M]))
MODES=('prior','full','fixed2','norm2','credit2','sham2')
LR=.18; TEMP=.20; UPDATE=1; SHADOW=1; REFRESH=1

def sigmoid(x):return 1/(1+np.exp(-x))
def factor_jet(f,theta):
    m=sigmoid(theta)[1:];z=f.n/N
    masks=np.unpackbits(np.frombuffer(b''.join(x.to_bytes(S.BYTES,'little') for x in f.masks),np.uint8).reshape(4,S.BYTES),axis=1,bitorder='little')[:,:N]
    l=np.r_[z,(m[:,None]*masks+(1-m[:,None])*z).ravel()];dl=np.zeros((K,len(l)))
    for c in range(4):dl[c+1,1+c*N:1+(c+1)*N]=m[c]*(1-m[c])*(masks[c]-z)
    return l,dl

def ratio(f,g,theta):
    l,dl=factor_jet(f,theta);v,dv=factor_jet(g,theta);r=v/l
    return r,(dv-r*dl)/l

def entry(p,x,y,g,theta):
    sem=S.Semantics(0);f=sem.begin(x,y,g);q=U.advance(p,float(sigmoid(theta)[0]));p,z=U.condition(q,factor_jet(f,theta)[0]);scores=np.array([p@ratio(f,sem.extend(i,g)[2],theta)[0] for i in range(3)])
    return p,scores

def objective(scores,ds,i):
    # V21.16 soft rank surrogate. Actual rank is settled separately.
    j=np.arange(3)!=i;s=sigmoid((scores[j]-scores[i])/TEMP)
    return 1+float(s.sum()),(ds[:,j]-ds[:,i,None])@(s*(1-s)/TEMP)

class Body(P.Packed):
    def __init__(self,mode):
        super().__init__('full' if mode in ('prior','full') else 'fixed2');self.kind=mode;self.theta=BASE.copy();self.credit=np.zeros((K,K));self.last=None;self.settled=0
    def stage2(self,old,p,l,dl,hazard=False,refresh=False):
        h=float(sigmoid(self.theta)[0]);I=np.zeros((K,len(old)))
        if hazard:
            q=U.advance(old,h);T=(1-h)*self.L+h*self.L.sum(1,keepdims=True)*A.PRIOR;I[0]=h*(1-h)*(old.sum()*A.PRIOR-old);self.bound*=float(np.max((1-h)*old/q))
        else:q=old;T=self.L
        z=float(q@l);Traw=T*l;Iraw=I*l+q*dl
        T=(Traw-p*Traw.sum(1,keepdims=True))/z;I=(Iraw-p*Iraw.sum(1,keepdims=True))/z
        if refresh:
            M=self.Q@T+I;gram=M@M.T
            if self.kind in ('credit2','sham2'):
                # Previous *settled* real post-use effect, directional PSD weighting.
                # Negative credit reduces weight through the positive part only.
                e,V=np.linalg.eigh(self.credit);W=(V*np.maximum(e,0))@V.T
                scale=max(float(np.trace(gram)),1e-15);gram+=4*scale*W
            _,V=np.linalg.eigh(gram);Q=V[:,-self.rank:];L=Q.T@M;residual=M-Q@L;self.Q,self.L=Q,L;self.refreshes+=1
            self.bound+=.5*float(np.linalg.norm(np.ptp(residual/p,axis=1)))
        else:self.project(T,I,p)
    def start(self,t,x,y,g,refresh=False):
        if self.pending is not None or not self.finished or t!=self.epoch+1:raise ValueError('scope')
        old=self.p;self.sem.clear();self.factor=self.sem.begin(x,y,g);l,dl=factor_jet(self.factor,self.theta);self.p,z=U.condition(U.advance(old,float(sigmoid(self.theta)[0])),l)
        self.x=x;self.y=y;self.g=g;self.obs=[];self.epoch=t;self.finished=False;self.logmass=float(np.log(z));self.version+=1
        self.stage2(old,self.p,l,dl,True,refresh)
    def read(self):
        mass=np.bincount(A.GROUP,weights=self.p,minlength=5);scores=[];ds=[]
        for i in range(3):
            r,dr=ratio(self.factor,self.sem.extend(i,self.g)[2],self.theta);scores.append(self.p@r);ds.append(self.Q@(self.L@r)+dr@self.p)
        return mass,np.array(scores),np.stack(ds,axis=1)
    def commit(self,req,reply):
        if self.pending is None or self.pending[0]!=self.version or self.pending[2]!=req:raise ValueError('ticket')
        _,ok,v=A.O.decode(reply,req)
        if not ok:raise ValueError('failed probe')
        i=A.W.index(self.pending[1]);iid,masks,f=self.sem.extend(i,v);old=self.p;l,dl=ratio(self.factor,f,self.theta);p,z=U.condition(old,l)
        self.stage2(old,p,l,dl);self.p=p;self.sem.iid=iid;self.sem.masks=masks;self.factor=f;self.obs.append((i,v));self.logmass+=float(np.log(z));self.pending=None;self.seq+=1;self.version+=1;self.finished=(v==self.g)
        if self.finished:self.factor=None;self.sem.clear()
        return v

def run(mode,seed,variant):
    b=Body(mode);port=A.O.Port();wallet=A.CAP;prev=0;rows=[];rng=np.random.default_rng(seed+212400)
    for row in A.schedule(seed,variant):
        t,x,y,g,tie=[row[k] for k in ('t','x','y','g','tie')];opening=min(A.CAP,wallet+A.GRANT);wallet=opening;old=b.p.copy();theta=b.theta.copy();extra=0
        # Periodic paid refresh in comparable modes; credit only changes geometry.
        refresh=mode in ('norm2','credit2','sham2') and t%4==0 and wallet>=A.RES+3*A.PROBE+A.PLAN+A.SEARCH+A.SWITCH+REFRESH
        if refresh:wallet-=REFRESH;extra+=REFRESH
        b.start(t,x,y,g,refresh);mass,scores,ds=b.read();c=A.select(mass,scores);fee=A.PLAN+A.SEARCH+A.SWITCH*(prev!=c);prev=c;wallet-=fee
        alt=None;origin=None
        if mode in ('credit2','sham2') and b.last is not None and wallet>=A.RES+3*A.PROBE+SHADOW:
            origin,previous,delta=b.last;_,alt=entry(old,x,y,g,previous);wallet-=SHADOW;extra+=SHADOW
        b.last=None
        order=A.V.order(scores if c else np.ones(3)/3,tie);ids={w:100+3*t+i for i,w in enumerate(A.W)};port.ids={v:k for k,v in ids.items()};port.open(row['actual'],0,t);events=[]
        for w in order:
            wallet-=A.PROBE;assert wallet>=A.RES;req=b.issue(w,ids);rep=port.execute(req,1.,0.);v=b.commit(req,rep);events.append([w,req.hex(),rep.hex(),v])
            snap=(U.digest(b.p),U.digest(b.L),b.version)
            try:b.commit(req,rep)
            except ValueError:pass
            else:raise AssertionError('duplicate')
            assert snap==(U.digest(b.p),U.digest(b.L),b.version)
            if b.finished:break
        assert b.finished;i=A.W.index(events[-1][0]);assert events[-1][-1]==g
        loss,grad=objective(scores,ds,i);effect=None;rank_delta=None
        if alt is not None:
            effect=float(np.log(scores[i])-np.log(alt[i]));altmass=np.bincount(A.GROUP,weights=entry(old,x,y,g,previous)[0],minlength=5);altc=A.select(altmass,alt);altorder=A.V.order(alt if altc else np.ones(3)/3,tie);rank_delta=altorder.index(events[-1][0])-order.index(events[-1][0]);d=delta/max(np.linalg.norm(delta),1e-12)
            signal=effect if mode=='credit2' else effect*rng.choice([-1,1]);b.credit=.95*b.credit+.05*np.clip(signal,-1,1)*np.outer(d,d);b.settled+=1
        if mode!='prior' and wallet>=A.RES+UPDATE:
            b.theta=np.clip(theta-LR*np.clip(grad,-1,1),BASE-2,BASE+2);wallet-=UPDATE;extra+=UPDATE
            if mode in ('credit2','sham2') and np.linalg.norm(b.theta-theta)>1e-12:b.last=(t,theta.copy(),b.theta-theta)
        rows.append(dict(t=t,phase=row['phase'],x=x,y=y,g=g,tie=tie,theta=theta.tolist(),after=b.theta.tolist(),scores=scores.tolist(),mass=mass.tolist(),ds=ds.tolist(),c=c,order=order,events=events,opening=opening,wallet=wallet,fee=fee,extra=extra,refresh=refresh,loss=loss,gradient=grad.tolist(),nll=-float(np.log(scores[i])),effect=effect,rank_delta=rank_delta,origin=origin,alt=None if alt is None else alt.tolist(),credit=b.credit.tolist(),state=U.digest(b.p),bound=b.bound))
    return dict(mode=mode,seed=seed,variant=variant,tasks=len(rows),receipts=sum(len(r['events']) for r in rows),refresh=b.refreshes,settled=b.settled,bytes=b.bytes(),cost=float(np.mean([r['opening']-r['wallet'] for r in rows])),nll=float(np.mean([r['nll'] for r in rows])),minwallet=min(r['wallet'] for r in rows)),rows

def main():
    A.torch.set_num_threads(1);mode=sys.argv[1];out=[]
    for variant,seeds in [('main',range(6)),('holdout',range(100,104))]:
        for seed in seeds:
            m,r=run(mode,seed,variant);out.append((m,r));print(m,flush=True)
    with gzip.GzipFile(filename=str(HERE/(mode+'.json.gz')),mode='wb',mtime=0) as f:f.write(json.dumps(out,separators=(',',':')).encode())
if __name__=='__main__':main()
