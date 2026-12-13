import numpy as np, json, time
from pathlib import Path
A=2; E=2; Z=4; B=4
HERE=Path(__file__).resolve().parent

def kernel(sw=False,noise=.08,mix=.045):
 K=np.empty((A,E,Z,Z))
 for a in range(A):
  for i in range(Z):
   x=i//2;y=i%2;v=x if a==0 else y
   j=i^2 if a==0 else (i^1 if sw else 2*y+x)
   for e in range(E):
    K[a,e,i,:]=(1-noise if e==v else noise)*mix/Z;K[a,e,i,j]+=(1-noise if e==v else noise)*(1-mix)
 return K

def stream(seed,n,switch=None):
 rng=np.random.default_rng(seed);a=rng.integers(A,size=n);e=np.empty(n,dtype=int);i=int(rng.integers(Z));K0,K1=kernel(),kernel(True);cdf=np.cumsum(np.stack([K0,K1]).transpose(0,1,3,2,4).reshape(2,A,Z,E*Z),axis=-1);u=rng.random(n)
 for t,v in enumerate(a):
  k=np.searchsorted(cdf[int(switch is not None and t>=switch),v,i],u[t]);e[t],i=divmod(k,Z)
 return a,e

def words(x,L):return sum(x[j:len(x)-L+j+1]*B**(L-1-j) for j in range(L))
def moments(a,e,L=2):
 x=a*E+e;w=words(x,L);n=len(x)-2*L;d=B**L
 H=np.bincount(w[:n]*d+w[L:L+n],minlength=d*d).reshape(d,d)/n
 Hx=np.bincount((x[L:L+n]*d+w[:n])*d+w[L+1:L+1+n],minlength=B*d*d).reshape(B,d,d)/n
 return H,Hx
def population(L,K=None):
 if K is None:K=kernel()
 M=K.reshape(B,Z,Z)/A;W=np.eye(Z)[None,:,:]
 for _ in range(L):W=np.einsum('uij,vjk->uvik',W,M).reshape(-1,Z,Z)
 P=np.ones(Z)/Z@W;F=W@np.ones(Z);return P@F.T,np.stack([P@m@F.T for m in M]),F.T
class Spectral:
 def __init__(self,H,Hx,r):
  U,s,V=np.linalg.svd(H,full_matrices=False);C=U[:,:r].T@H;self.ops=np.stack([U[:,:r].T@h@np.linalg.pinv(C) for h in Hx]).reshape(A,E,r,r)*A;self.l=C@np.ones(H.shape[1]);self.initial=H.sum(axis=0)@np.linalg.pinv(C);self.initial/=self.initial@self.l;self.s=self.initial.copy();self.invalid=0;self.normerr=0.;self.bad_mass=0
 def predict(self,a):
  q=np.einsum('i,eij,j->e',self.s,self.ops[a],self.l);self.normerr+=abs(q.sum()-1);self.invalid+=int(np.any(q<0) or np.any(q>1));p=np.maximum(q,1e-8);return p/p.sum()
 def observe(self,a,e):
  z=self.s@self.ops[a,e];m=z@self.l
  if m<=1e-10 or not np.isfinite(z).all() or np.linalg.norm(z)>1e12:self.bad_mass+=1;self.s=self.initial.copy()
  else:self.s=z/m
 def word(self,aa):
  s=self.s[None,:]
  for a in aa:s=np.einsum('bi,eij->bej',s,self.ops[a]).reshape(-1,len(self.s))
  return s@self.l
class Positive:
 def __init__(self,K):self.K=K.copy();self.r=K.shape[-1];self.s=np.ones(self.r)/self.r
 def predict(self,a):return np.einsum('i,eij->e',self.s,self.K[a])
 def observe(self,a,e):
  z=self.s@self.K[a,e];self.s=z/z.sum()
 def word(self,aa):
  s=self.s[None,:]
  for a in aa:s=np.einsum('bi,eij->bej',s,self.K[a]).reshape(-1,self.r)
  return s.sum(axis=1)
def fit(a,e,r,seed,iters=60,chunk=64):
 rng=np.random.default_rng(seed);K=rng.gamma(.8,1,size=(A,E,r,r))+.05;K/=K.sum(axis=(1,3),keepdims=True);n=len(a)//chunk;X=(a[:n*chunk]*E+e[:n*chunk]).reshape(n,chunk).T;F=np.empty((chunk+1,n,r));ll=[]
 for _ in range(iters):
  Q=K.reshape(B,r,r);F[0]=1/r;sc=np.empty((chunk,n));cnt=np.full((B,r,r),.02)
  for t in range(chunk):
   v=np.einsum('bi,bij->bj',F[t],Q[X[t]]);sc[t]=v.sum(axis=1);F[t+1]=v/sc[t,:,None]
  back=np.ones((n,r))
  for t in range(chunk-1,-1,-1):
   b=back/sc[t,:,None];f=F[t]
   for z in range(B):
    mask=X[t]==z;cnt[z]+=Q[z]*(f[mask].T@b[mask])
   back=np.einsum('bij,bj->bi',Q[X[t]],b)
  K=cnt.reshape(A,E,r,r);K/=K.sum(axis=(1,3),keepdims=True);ll.append(float(-np.log(sc).mean()))
 return K,ll
class Context:
 def __init__(self,a,e,L):
  self.L=L;self.count=np.ones((B**L,A,E))*.5;self.h=0
  for u,v in zip(a,e):self.count[self.h,u,v]+=1;self.observe(u,v)
  self.h=0
 def predict(self,a):p=self.count[self.h,a];return p/p.sum()
 def observe(self,a,e):self.h=(self.h*B+a*E+e)%B**self.L
 def word(self,aa):
  h=np.array([self.h]);p=np.ones(1)
  for a in aa:
   q=self.count[h,a];p=(p[:,None]*q/q.sum(axis=1,keepdims=True)).reshape(-1);h=((h[:,None]*B+a*E+np.arange(E))%B**self.L).reshape(-1)
  return p

def evaluate(model,a,e,truth_switch=None,words=True):
 oracle=Positive(kernel());nll=[];werr=[];worst=0.;bad=0;rng=np.random.default_rng(942)
 for t,(u,v) in enumerate(zip(a,e)):
  if truth_switch is not None and t==truth_switch:oracle.K=kernel(True)
  p=model.predict(u);nll.append(-np.log(max(p[v],1e-12)))
  if words and t%32==0 and (truth_switch is None or abs(t-truth_switch)>8):
   aa=rng.integers(A,size=4);pp=model.word(aa);qq=oracle.word(aa);bad+=int(np.min(pp)<-1e-9 or abs(pp.sum()-1)>1e-5);worst=max(worst,float(abs(pp.sum()-1)));werr.append(float(np.abs(pp-qq).sum()/2))
  model.observe(u,v);oracle.observe(u,v)
 return dict(nll=float(np.mean(nll)),word4_l1_half=float(np.mean(werr)) if werr else None,invalid_words=bad,word_tests=len(werr),max_word_mass_error=worst,invalid_one=getattr(model,'invalid',0),zero_mass_fallback=getattr(model,'bad_mass',0),one_mass_error_mean=getattr(model,'normerr',0)/len(a),early_switch=float(np.mean(nll[truth_switch:truth_switch+256])) if truth_switch is not None else None,late=float(np.mean(nll[-1024:])))

def main():
 st=time.process_time();out={'population':{str(L):np.linalg.svd(population(L)[0],compute_uv=False).tolist() for L in (1,2,3)},'runs':[]}
 for seed in (11,22,33):
  a,e=stream(seed,16000);av,ev=stream(seed+1000,2048);at,et=stream(seed+2000,4096);asw,esw=stream(seed+3000,4096,2048);H,Hx=moments(a,e);run={'seed':seed,'empirical_singular':np.linalg.svd(H,compute_uv=False).tolist(),'models':{}}
  def put(name,factory,meta):
   val=evaluate(factory(),av,ev);test=evaluate(factory(),at,et);sw=evaluate(factory(),asw,esw,2048);run['models'][name]=dict(meta,validation=val,test=test,switch=sw);print(seed,name,round(val['nll'],5),round(test['nll'],5),round(test['word4_l1_half'],5),flush=True)
  for L in (0,1,2,3,4):put('context'+str(L),lambda L=L:Context(a,e,L),{'scalars':B**L*A*E+1})
  for r in (2,3,4,6):put('spectral'+str(r),lambda r=r:Spectral(H,Hx,r),{'scalars':B*r*r+3*r})
  for r in (2,3,4,6):
   trials=[]
   for restart in (0,1):
    K,ll=fit(a,e,r,seed*100+restart,45);v=evaluate(Positive(K),av,ev,words=False)['nll'];trials.append((v,K,ll));print('fit',seed,r,restart,round(v,5),flush=True)
   v,K,ll=min(trials,key=lambda x:x[0]);put('positive'+str(r),lambda K=K:Positive(K),{'scalars':B*r*r+r,'K':K.tolist(),'fit_loss':ll,'restart_validation':[x[0] for x in trials]})
  def mdl(k):
   r=int(k.removeprefix('positive'));return run['models'][k]['validation']['nll']+A*r*(E*r-1)*np.log(len(av))/(2*len(av))
  run['selected']=min([k for k in run['models'] if k.startswith('positive')],key=mdl);out['runs'].append(run);(HERE/'results.json').write_text(json.dumps(out,indent=2))
 out['cpu']=time.process_time()-st;(HERE/'results.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
