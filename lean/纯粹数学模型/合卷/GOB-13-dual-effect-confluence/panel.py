"""Finite shared-operator panel; a clean prior intervention on GOB-5.
No hidden world labels are consumed by Body or policy. Audit is separate.
"""
import sys, json, math, hashlib, gzip, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'inherited'))
from algebra import WORDS, valid, Expr
from ecology import LazyModel, norm
from birth import world_new, compose
from joint import word
from historical.probability_witness import witness
GRID=np.array([0.,.25,.5,.75,1.]); N=len(GRID); R=8
PROBES=(1,2,3); GOALS=tuple(range(5)); TARGETS=((0,),(4,),(0,1,0),(0,0,0)); COST=np.array([1+len(w) for w in WORDS]); BUDGET=96; TASKS=64; REWARD=12.
MODES=('hard_random','hard_target','soft_random','soft_target','cut_random','cut_target','soft_joint','soft_none','soft_paid','cut_paid','hard_paid','soft_blindpaid')
WORLDS=('valid','stale','return')

def entropy(p,axis=-1):
 p=np.asarray(p);return -np.sum(p*np.log(np.maximum(p,1e-300)),axis=axis)
class Family:
 def __init__(self,K,seed):
  self.A=np.stack([(1-x)*K[0]+x*world_new(K,seed) for x in GRID]);self.B=np.stack([(1-x)*K[1]+x*world_new(K,seed+999) for x in GRID]);self.U=(self.A.sum(1),self.B.sum(1));assert all(valid(x) for x in (*self.A,*self.B));self.calls=0
  self.ref=[self.ref_word(w) for w in TARGETS];self.calls=0
 def apply(self,b,a,e):
  w=WORDS[a]
  for k in w[:-1]:b=self.atom(b,k,None)
  return self.atom(b,w[-1],e)
 def atom(self,b,k,e):
  self.calls+=1;L=self.U[k] if e is None else (self.A,self.B)[k][:,e]
  return np.einsum('...ijx,ixy->...ijy',b,L) if k==0 else np.einsum('...ijx,jxy->...ijy',b,L)
 def ref_word(self,w):
  b=np.full((1,N,N,R),1/R)
  for a in w:b=np.stack([self.apply(b,a,0),self.apply(b,a,1)],axis=1).reshape(-1,N,N,R)
  return b.sum(-1).transpose(1,2,0)
 def bytes(self):return sum(x.nbytes for x in (self.A,self.B,*self.U,*self.ref))
 def truth(self,i,j):return np.stack([compose(np.stack([self.A[i],self.B[j]]),w) for w in WORDS])
class Body:
 def __init__(self,f,mode,h=0.):
  self.f=f;self.mode=mode;self.h=h;prior=np.ones(N)/N
  if mode.startswith('hard'):prior=np.eye(N)[0]
  elif mode.startswith('soft'):prior=np.array([.8]+[.05]*(N-1))
  self.b=np.broadcast_to(prior[None,:,None]/(N*R),(N,N,R)).copy();self.commits=0
 def forecast(self,a):return np.array([self.f.apply(self.b,a,e).sum() for e in (0,1)])
 def posterior(self,a,e):return norm(self.f.apply(self.b,a,e))
 def transport(self,b):return (1-self.h)*b+self.h*b.sum(axis=1,keepdims=True)/N
 def values(self,b,target):return np.array([REWARD*self.f.apply(b,a,target).sum()-COST[a] for a in GOALS])
 def paid_choice(self,target,available):
  direct=float(self.values(self.b,target).max());scores=[];blind=[];fixed=[]
  for a in available:
   branches=[];p=[]
   for e in (0,1):
    m=self.f.apply(self.b,a,e);p.append(float(m.sum()));branches.append(self.values(self.transport(m/p[-1]),target))
   v=np.array(branches);p=np.array(p);scores.append(float(p@v.max(axis=1)-COST[a]));m=p@v;blind.append(float(m.max()-COST[a]));fixed.append(int(m.argmax()))
  v=blind if self.mode.endswith('blindpaid') else scores;k=int(np.argmax(v)) if v else -1
  selected=k>=0 and v[k]>direct+1e-12
  return (available[k] if selected else None),dict(direct=direct,adaptive=scores,blind=blind,fixed=fixed,menu=available), (fixed[k] if selected and self.mode.endswith('blindpaid') else None)
 def commit(self,a,e):
  b=self.posterior(a,e)
  # optional B-regime hazard AFTER actual action; A persists, no independent state projection
  self.b=self.transport(b);self.commits+=1
 def structure(self):return self.b.sum(-1)
 def info(self,a):
  # Counterfactual reference target is independently prepared given same law.
  # Not a second observation, and not the actual future world state.
  v=np.stack([self.f.apply(self.b,a,e).sum(-1) for e in (0,1)]);p=v.sum(axis=(1,2));q=self.structure();assert np.max(abs(v.sum(0)-q))<1e-10
  j=entropy(q.reshape(-1))-sum(p[e]*entropy((v[e]/p[e]).reshape(-1)) for e in (0,1))
  t=0.
  for ref in self.f.ref:
   pre=np.einsum('ij,ijw->w',q,ref);post=np.einsum('eij,ijw->ew',v,ref)/p[:,None];t+=float(entropy(pre)-p@entropy(post))
  return max(0.,t/len(self.f.ref)),max(0.,float(j))
 def choose(self,menu,rng):
  if self.mode.endswith('random'):return int(rng.choice(menu)),None
  scores=[self.info(a) for a in menu];k=int(self.mode.endswith('joint'));z=[s[k]/COST[a] for a,s in zip(menu,scores)];return menu[int(np.argmax(z))],z
 def ref_error(self,i,j):
  p=self.structure();return float(np.mean([abs(np.einsum('ij,ijw->w',p,ref)-ref[i,j]).sum()/2 for ref in self.f.ref]))

def sample(Q,z,a,u):
 m=min(2*R-1,int(np.searchsorted(np.cumsum(Q[a,:,z,:].reshape(-1)),u)));return divmod(m,R)

def run(K,train,seed,world,mode,trace=True):
 f=Family(K,seed);b=Body(f,mode,h=.015 if world=='return' and not mode.startswith('hard') else 0.);rng=np.random.default_rng(seed+900003);policy=np.random.default_rng(seed+990003);i=int(rng.integers(1,N));j=0 if world=='valid' else 3;Q0=f.truth(i,0);Q1=f.truth(i,3);q=np.ones(R)/R;z=int(rng.integers(R));up=rng.random(BUDGET);ug=rng.random(TASKS);g=rng.integers(2,size=TASKS);spend=0;rows=[];curve=[];hits=0;goal_cost=0;regret=[];nll=[];initial=b.ref_error(i,j);curve.append([0,initial,float(b.structure()[i].sum()),float(b.structure()[i,j])]);start=time.process_time()
 def act(a,u,Q,j,stage,score=None,target=None):
  nonlocal z,q,hits,goal_cost
  p=b.forecast(a);truth=np.array([(q@Q[a,e]).sum() for e in (0,1)]);e,z=sample(Q,z,a,u);loss=-math.log(p[e]);b.commit(a,e);q=norm(q@Q[a,e]);nll.append(loss)
  rows.append(dict(stage=stage,a=a,e=e,mark_prob=p.tolist(),true_prob=truth.tolist(),score=score,target=target,spent=spend,law_B=j));assert b.commits==len(rows) and abs(b.b.sum()-1)<1e-12
  return e
 while mode!='soft_none' and not mode.endswith('paid'):
  menu=tuple(a for a in PROBES if COST[a]<=BUDGET-spend)
  if not menu:break
  a,score=b.choose(menu,policy);j=0 if world=='valid' or (world=='return' and spend>=BUDGET//2) else 3;Q=Q0 if j==0 else Q1;u=up[spend];spend+=int(COST[a]);act(a,u,Q,j,'probe',score);curve.append([spend,b.ref_error(i,j),float(b.structure()[i].sum()),float(b.structure()[i,j])])
 probe_error=b.ref_error(i,0 if world in ('valid','return') else 3);probe_work=f.calls;probe_marks=len(rows);pre_spend=spend;paid_choices=[]
 for t,target in enumerate(g):
  target=int(target);j=0 if world in ('valid','return') else 3;Q=Q0 if j==0 else Q1
  fixed=None
  if mode.endswith('paid'):
   menu=tuple(a for a in PROBES if COST[a]<=BUDGET-spend);a,scores,fixed=b.paid_choice(target,menu);paid_choices.append([t,a,scores,fixed])
   if a is not None:
    u=up[spend];spend+=int(COST[a]);act(a,u,Q,j,'paid',scores,target)
  V=b.values(b.b,target);true=np.array([REWARD*(q@Q[a,target]).sum()-COST[a] for a in GOALS]);a=int(np.argmax(V)) if fixed is None else fixed;regret.append(float(true.max()-true[a]));e=act(a,ug[t],Q,j,'goal',V.tolist(),target);hits+=e==target;goal_cost+=int(COST[a]);assert regret[-1]>=-1e-12
 return dict(train=train,seed=seed,world=world,mode=mode,i=i,j=j,initial=initial,probe_error=probe_error,probe_cost=spend,pre_probe_cost=pre_spend,probe_marks=probe_marks,paid_marks=sum(e['stage']=='paid' for e in rows),paid_choices=paid_choices,probe_work=probe_work,work=f.calls,net=REWARD*hits-spend-goal_cost,hits=hits,goal_cost=goal_cost,regret=float(np.mean(regret)),nll=float(np.mean(nll)),final_error=b.ref_error(i,j),bytes=f.bytes()+b.b.nbytes,cpu=time.process_time()-start,curve=curve,rows=rows if trace else [])
def panel_diagnostic(K,seed):
 f=Family(K,seed);p=np.stack([f.ref_word((a,b)) for a in PROBES for b in PROBES],axis=2).reshape(N*N,9,4);aidx=np.repeat(np.arange(N),N);bidx=np.tile(np.arange(N),N);same_b=(bidx[:,None]==bidx[None,:])&(aidx[:,None]!=aidx[None,:]);other_b=(bidx[:,None]!=bidx[None,:])&(aidx[:,None]!=aidx[None,:]);d=np.abs(p[:,None]-p[None,:]).sum(-1).max(-1)/2
 return dict(seed=seed,min_same_B=float(d[same_b].min()),min_other_B=float(d[other_b].min()),rank=int(np.linalg.matrix_rank(p.reshape(N*N,-1),tol=1e-9)))
def load(t):return np.array(json.load(open(HERE/'inherited'/f'result_{t}.json'))['models']['joint8']['K'])
if __name__=='__main__':
 assert witness()['true_new_receipts']==0
 world=sys.argv[1];n=int(sys.argv[2]) if len(sys.argv)>2 else 8;rows=[];diagnostic=[]
 for train in (11,22,33):
  K=load(train)
  for k in range(n):
   seed=71000+100*k+train;diagnostic.append(panel_diagnostic(K,seed))
   for mode in MODES:rows.append(run(K,train,seed,world,mode))
   print(world,train,seed,[(x['mode'],round(x['probe_error'],3),x['net']) for x in rows[-len(MODES):]],flush=True)
 with gzip.GzipFile(filename=str(HERE/(world+'.json.gz')),mode='wb',mtime=0) as o:o.write(json.dumps(dict(rows=rows,diagnostic=diagnostic),separators=(',',':')).encode())
