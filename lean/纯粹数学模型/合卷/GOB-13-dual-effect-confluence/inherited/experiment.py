"""Public macro actions and final receipts only; expected micro counts via EM."""
import numpy as np,json,time,math
from pathlib import Path
from birth import compose,world_new
from joint import joint,word,propagate
from gob1_reference import kernel
from algebra import WORDS,valid,delta_word,Graph,Body
HERE=Path(__file__).resolve().parent
MODES=('frozen','tied','flat','escape','archive');WORLDS=('stable','shift','outside','return');N=1024;BLOCK=128;TRAIN=96;ITERS=4

def expand(K,mode,free=None):
 if mode=='flat':return K
 Q=np.stack([compose(K,w) for w in WORDS]);
 if free is not None:Q[2]=free
 return Q

def filter_seq(Q,b,a,e):
 loss=0.
 for u,v in zip(a,e):
  x=b@Q[u,v];p=x.sum();loss-=math.log(p);b=x/p
 return loss,b

def fit(K,free,b,a,e,mode):
 K=K.copy();free=None if free is None else free.copy();r=len(b);work=0
 for _ in range(ITERS):
  Q=expand(K,mode,free);factors=[];tags=[]
  for u,v in zip(a,e):
   if mode=='flat' or (free is not None and u==2):factors.append(Q[u,v]);tags.append((int(u),int(v),'flat' if mode=='flat' else 'free'))
   else:
    w=WORDS[u]
    for j,k in enumerate(w):
     mark=int(v) if j==len(w)-1 else -1;factors.append(K[k,mark] if mark>=0 else K[k].sum(0));tags.append((k,mark,'tied'))
  F=np.empty((len(factors)+1,r));F[0]=b;sc=np.empty(len(factors))
  for t,M in enumerate(factors):
   x=F[t]@M;sc[t]=x.sum();F[t+1]=x/sc[t]
  cnt=K*.7;fc=None if free is None else free*.7;back=np.ones(r)
  for t in range(len(factors)-1,-1,-1):
   M=factors[t];k,v,kind=tags[t];back1=back/sc[t];outer=np.outer(F[t],back1)
   if kind=='free':fc[v]+=free[v]*outer
   elif v<0:cnt[k]+=K[k]*outer[None]
   else:cnt[k,v]+=K[k,v]*outer
   back=M@back1
  for k in range(len(K)):
   if k==1:continue
   if mode=='flat' and k not in a:continue
   K[k]=cnt[k]/cnt[k].sum(axis=(0,2),keepdims=True)
  if fc is not None:free=fc/fc.sum(axis=(0,2),keepdims=True)
  work+=2*len(factors)
 return K,free,work

def scenario(seed,world):
 base=joint(np.stack([kernel(),kernel(True)]),.012);drift=base.copy();drift[0]=.20*base[0]+.80*world_new(base,seed);Q0=expand(base,'tied');Q1=expand(drift,'tied');out=Q0.copy();out[2]=world_new(base,seed+411);rng=np.random.default_rng(seed);a=rng.choice(4,size=N,p=[.12,.24,.38,.26]);e=[];z=int(rng.integers(8));u=rng.random(N);truth=[]
 for t,k in enumerate(a):
  Q=Q0 if world=='stable' or t<N//2 or (world=='return' and t>=3*N//4) else out if world=='outside' else Q1
  truth.append(Q);c=np.cumsum(Q[k,:,z,:].reshape(-1));v,z=divmod(min(15,np.searchsorted(c,u[t])),8);e.append(v)
 return a,np.array(e),truth

def run(K0,seed,world,mode):
 a,e,truth=scenario(seed,world);K=expand(K0,'tied') if mode=='flat' else K0.copy();free=None;Q=expand(K,mode);b=q=np.ones(8)/8;anchor=b.copy();loss=[];tv=[];held=[];edits=[];work=0;start=time.process_time();rng=np.random.default_rng(seed+22);err=0.;peak=K.nbytes+b.nbytes;archive=[K0.copy()] if mode=='archive' else [];archive_reused=0
 for t,(u,v) in enumerate(zip(a,e)):
  p=b@Q[u,v]@np.ones(8);loss.append(-math.log(p));
  if t%8==0:
   aa=rng.integers(4,size=3);tv.append([t,float(abs(word(b,Q,aa)-word(q,truth[t],aa)).sum()/2)]);held.append([t,float(abs(word(b,Q,(4,))-word(q,truth[t],(4,))).sum()/2)])
  b=propagate(b,Q[u,v]);q=propagate(q,truth[t][u,v]);
  if (t+1)%BLOCK==0 and mode!='frozen':
   st=t+1-BLOCK;at=a[st:st+TRAIN];et=e[st:st+TRAIN];av=a[st+TRAIN:t+1];ev=e[st+TRAIN:t+1];candidates=[('incumbent',K,free)]
   for typ in (['tied','escape'] if mode=='escape' else ['tied'] if mode=='archive' else [mode]):
    init=free if typ=='escape' and free is not None else Q[2] if typ=='escape' else None
    k,f,w=fit(K,init,anchor,at,et,'flat' if typ=='flat' else 'tied');work+=w;candidates.append((typ,k,f))
   if mode=='archive':
    candidates.extend((f'archive{i}',x,None) for i,x in enumerate(archive) if not np.array_equal(x,K))
   scores=[]
   for name,k,f in candidates:
    qq=expand(k,mode,f);_,mid=filter_seq(qq,anchor,at,et);val,_=filter_seq(qq,mid,av,ev);work+=len(at)+len(av);scores.append(val/len(av)+(0.01 if name=='escape' else 0.002 if name!='incumbent' else 0))
   win=int(np.argmin(scores));name,k,f=candidates[win];prev=Q;
   if mode=='archive' and name!='incumbent':
    archive_reused+=name.startswith('archive');
    if not any(np.array_equal(K,x) for x in archive):archive=(archive[:1]+archive[1:][-1:]+[K.copy()])
   K,free=k,f;Q=expand(K,mode,free);err=max(err,float(abs(Q[1]-prev[1]).max()));assert all(valid(x) for x in Q);assert err==0
   edits.append(dict(t=t+1,choice=name,scores=scores));anchor=b.copy();peak=max(peak,K.nbytes+b.nbytes+(0 if free is None else free.nbytes)+sum(x.nbytes for x in archive))
 return dict(seed=seed,world=world,mode=mode,nll=float(np.mean(loss)),late_nll=float(np.mean(loss[-256:])),tv=float(np.mean([v for _,v in tv])),late_tv=float(np.mean([v for t,v in tv if t>=N-256])),held=float(np.mean([v for _,v in held])),late_held=float(np.mean([v for t,v in held if t>=N-256])),work=work,parameter_bytes=peak,archive_reused=archive_reused,protected_error=err,edits=edits,cpu=time.process_time()-start,loss=loss,tv_trace=tv,held_trace=held)

def async_trial(K,seed):
 rng=np.random.default_rng(seed);g=Graph(K,protected=(1,));b=Body(g,session=str(seed));due={};known={};issued=[];maxerr=0.;dupes=0;versions=0;z=int(rng.integers(8));checks=0
 for t in range(512):
  for ticket,e in due.pop(t,[]):
   assert b.commit(ticket,e);known[ticket.slot]=e;assert not b.commit(ticket,e);dupes+=1
  if t%17==0:
   k=np.stack(g.atoms);k[0]=.8*k[0]+.2*world_new(k,seed+t);assert g.edit(k);versions+=1
  a=int(rng.integers(5));L=g.roots[a].matrix();ticket=b.issue(a);issued.append(L);v,z=divmod(min(15,np.searchsorted(np.cumsum(L[:,z,:].reshape(-1)),rng.random())),8);due.setdefault(t+int(rng.integers(1,9)),[]).append((ticket,v))
  if t%13==0:
   oracle=np.ones(8)/8
   for j,L in enumerate(issued):oracle=propagate(oracle,L[known[j]] if j in known else L.sum(0))
   maxerr=max(maxerr,float(abs(oracle-b.b).max()));checks+=1
 for t in sorted(due):
  for ticket,e in due[t]:assert b.commit(ticket,e);known[ticket.slot]=e
 oracle=np.ones(8)/8
 for j,L in enumerate(issued):oracle=propagate(oracle,L[known[j]])
 maxerr=max(maxerr,float(abs(oracle-b.b).max()));assert maxerr<1e-12 and b.commits==512 and not b.pending
 return dict(seed=seed,versions=versions,commits=b.commits,duplicate_rejections=dupes,max_pending=b.peak,error=maxerr,checks=checks+1)
if __name__=='__main__':
 out=[];asyn=[]
 for train in (11,22,33):
  K=np.array(json.load(open(HERE/f'result_{train}.json'))['models']['joint8']['K']);asyn.append(async_trial(K,train))
  for w in WORLDS:
   for seed in (8000+train,9000+train):
    for m in MODES:
     s=run(K,seed,w,m);s['train_seed']=train;out.append(s);print(train,w,seed,m,round(s['late_tv'],5),round(s['late_held'],5),flush=True)
 (HERE/'results.json').write_text(json.dumps(dict(flows=out,async_trials=asyn),separators=(',',':')))
