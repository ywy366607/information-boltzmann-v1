"""GOB-9. Finite higher-order expression birth with exact joint evidence.
Closure grammar declared, not arbitrary program discovery. Uses GOB-5 Issue/Edit/settle.
"""
from pathlib import Path
import sys,itertools,math,json,gzip,time
from dataclasses import dataclass
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'inherited'))
from ecology import Body,Issue,Edit,norm
from algebra import Expr,frozen
from birth import compose,world_new
from panel import load
from historical.probability_witness import witness
CWORDS=tuple(itertools.product(range(2),repeat=3))
# 2 is a typed hole accepting a marked operator expression, not an actual action.
TEMPLATES=((2,0,2),(2,1,2),(0,2,1),(1,2,0),(2,2,0),(1,2,2))
@dataclass(frozen=True)
class Closure:
 syntax:tuple
 def apply(self,arg):
  if any(k not in (0,1,2) for k in self.syntax) or not arg or any(k not in (0,1) for k in arg):raise ValueError('type')
  return tuple(x for k in self.syntax for x in (arg if k==2 else (k,)))
CLOSURES=tuple(Closure(t) for t in TEMPLATES)
POOL=tuple(sorted({f.apply(c) for f in CLOSURES for c in CWORDS}))
COST=np.array([2.,2.,3.,3.]);REWARD=10.
@dataclass(eq=False,frozen=True)
class Node:
 word:tuple
 L:np.ndarray
 U:np.ndarray
class Arena:
 def __init__(self,K,lazy=False):
  self.K=tuple(frozen(k) for k in K);self.nodes={};self.work=0;self.lazy=lazy;self.marg=tuple(k.sum(0) for k in self.K) if lazy else ()
 def get(self,w):
  w=tuple(w)
  if w not in self.nodes:
   if self.lazy:
    self.nodes[w]=LazyNode(w,self.K,self.marg);return self.nodes[w]
   if len(w)==1:L=self.K[w[0]]
   else:
    p=self.get(w[:-1]);L=frozen(np.stack([p.U@m for m in self.K[w[-1]]]));self.work+=2*L.shape[-1] # dense multiplication in matvec equivalents
   U=L.sum(0);U.flags.writeable=False;self.nodes[w]=Node(w,L,U)
  return self.nodes[w]
@dataclass(eq=False,frozen=True)
class LazyNode:
 word:tuple
 atoms:tuple
 marg:tuple
 @property
 def L(self):return compose(np.stack(self.atoms),self.word)
 @property
 def U(self):return self.L.sum(0)
 def arrays(self):return self.atoms+self.marg
@dataclass(eq=False,frozen=True)
class Generated:
 name:int
 C:Node
 D:object
 A:np.ndarray
 B:np.ndarray
 atoms:tuple
 @property
 def nodes(self):return self.atoms+(self.C,)+(() if self.D is None else (self.D,))
 @property
 def Q(self):return tuple(x.L for x in self.nodes)
 @property
 def U(self):return tuple(x.U for x in self.nodes)
 def arrays(self):return tuple(x for n in self.nodes for x in (n.arrays() if isinstance(n,LazyNode) else (n.L,n.U)))
 def apply(self,b,a,e):n=self.nodes[a];return b@(n.U if e is None else n.L[e])
class JointBody(Body):
 def __init__(self,K,mode):
  super().__init__(K,hazard=0,cap=1000,session='gob9',lazy=True);self.mode=mode;self.arena=Arena(K,mode=="linked_lazy");self.atoms=tuple(self.arena.get((a,)) for a in (0,1));self.models=tuple(self.make_model(i,c,None) for i,c in enumerate(CWORDS));self.base=np.ones((8,self.r))/(8*self.r);self.b=self.base.copy();self.nD=0;self.work=0;self.plan_work=0;self.max_migration=0.;self.actual=0;self.observe_peak()
 def make_model(self,i,c,d):return Generated(i,self.arena.get(c),None if d is None else self.arena.get(d),self.arena.K[0],self.arena.K[1],self.atoms)
 def advance(self,b,row):
  if isinstance(row,Issue):
   a=row.ticket.action;y,w=self.batch(b,row.models,a,row.e);self.work+=w;return norm(y)
  return super().advance(b,row)
 def issue(self,a):
  if a>=3 and not self.nD:raise ValueError('unborn port')
  return super().issue(a)
 def birth_closure(self):
  if self.nD:raise ValueError('already born')
  # In the independent control, D has the same marginal prior as the linked
  # body at birth, weighted by the current C posterior. Its dependence on C,z is cut.
  old=self.models;pc=self.b.sum(1);ds=[tuple(f.apply(c) for f in CLOSURES) for c in CWORDS]
  if self.mode in ('linked','linked_lazy'):
   keys=tuple(range(len(CLOSURES)));weights=[np.ones(len(keys))/len(keys) for c in CWORDS];dwords=ds
  elif self.mode=='cut':
   keys=POOL;p=np.array([sum(pc[i]*ds[i].count(w)/len(CLOSURES) for i in range(8)) for w in POOL]);p/=p.sum();weights=[p]*8;dwords=[POOL]*8
  else: # same-size marginal truncation, top 6 from the same pooled proposal law
   p=np.array([sum(pc[i]*ds[i].count(w)/len(CLOSURES) for i in range(8)) for w in POOL]);ix=np.argsort(-p,kind="stable")[:len(CLOSURES)];keys=tuple(POOL[j] for j in ix);w=p[ix]/p[ix].sum();dwords=[keys]*8;weights=[w]*8
  self.nD=len(keys);after=tuple(self.make_model(i*self.nD+j,c,d) for i,c in enumerate(CWORDS) for j,d in enumerate(dwords[i]));T=np.zeros((8,len(after)))
  for i in range(8):T[i,i*self.nD:(i+1)*self.nD]=weights[i]
  T.flags.writeable=False;row=Edit(old,after,T);new=row.apply(self.b);err=float(abs(new.reshape(8,self.nD,self.r).sum(1)-self.b).max());self.max_migration=max(self.max_migration,err);assert err<1e-12
  self.models=after;self.b=new;self.version+=1
  if self.rows:self.rows.append(row)
  else:self.base=new.copy()
  self.observe_peak();return T
 def batch(self,b,models,a,e):
  nodes=[g.nodes[a] for g in models]
  if not self.arena.lazy:
   L=np.stack([n.U if e is None else n.L[e] for n in nodes]);return np.einsum('ix,ixy->iy',b,L),len(b)
  groups={}
  for i,n in enumerate(nodes):groups.setdefault(n.word,[]).append(i)
  y=np.empty_like(b);work=0
  for w,ix in groups.items():
   x=b[ix]
   for k in w[:-1]:x=x@self.arena.marg[k]
   x=x@(self.arena.marg[w[-1]] if e is None else self.arena.K[w[-1]][e]);y[ix]=x;work+=len(ix)*len(w)
  return y,work
 def dist(self,a,e,b=None):
  b=self.b if b is None else b;y,w=self.batch(b,self.models,a,e);self.plan_work+=w;return y
 def plan(self,target,probe_budget,allow_probe):
  # Same conditional program objective as GOB-8; menu derives from registered ports.
  n=4 if self.nD else 3;menu=range(n);direct=np.array([REWARD*self.dist(a,target).sum()-COST[a] for a in menu]);best=(float(direct.max()),None,int(direct.argmax()),int(direct.argmax()));scores=[]
  if allow_probe:
   for p in menu:
    if COST[p]>probe_budget:continue
    vs=[]
    for e in (0,1):
     m=self.dist(p,e);s=m.sum();vs.append(np.array([REWARD*self.dist(a,target,m).sum()-COST[a]*s for a in menu]))
    val=float(sum(v.max() for v in vs)-COST[p]);a0,a1=(int(v.argmax()) for v in vs);scores.append((p,val,a0,a1))
    if val>best[0]+1e-12:best=(val,p,a0,a1)
  return best,direct.tolist(),scores
 def forecast(self,a,b=None):return np.array([self.dist(a,e,b).sum() for e in (0,1)])
 def cprob(self):return self.b.reshape(8,-1,self.r).sum((1,2))
 def dprob(self,w):return sum(float(x.sum()) for x,g in zip(self.b,self.models) if g.D is not None and g.D.word==w)
 def resident(self):
  # Arena holds prefixes too, unlike OldBody.observe_peak. Both counts reported.
  arr={id(x):x for n in self.arena.nodes.values() for x in (n.arrays() if isinstance(n,LazyNode) else (n.L,n.U))};return sum(x.nbytes for x in arr.values())+self.b.nbytes+self.base.nbytes

def run(train,seed,world,mode,T=160):
 K=load(train);rng=np.random.default_rng(seed);i=int(rng.integers(8));f=int(rng.integers(len(CLOSURES)));c=CWORDS[i];d=CLOSURES[f].apply(c)
 if world=='mismatch':d=next(w for w in rng.permutation(len(POOL)) if POOL[w] not in [x.apply(c) for x in CLOSURES]);d=POOL[d]
 Q=np.stack([*K,compose(K,c),compose(K,d) if world!='outside' else world_new(K,seed)]);z=int(rng.integers(8));q=np.ones(8)/8;body=JointBody(K,mode);u=rng.random((T,2));acts=rng.integers(3,size=T);targets=rng.integers(2,size=T);delay=rng.integers(1,4,size=T);pending=[];rows=[];hits=0;fee=0;ll=[];errors=[];reg=[];budget=40.;start=time.process_time();birth=None;peak=body.resident()
 def settle(t):
  due=sorted([x for x in pending if x[0]<=t],key=lambda x:(x[0],-x[1].slot));out=[]
  for x in due:
   _,tk,e=x;assert body.settle(tk,e);assert not body.settle(tk,e);pending.remove(x);out.append((tk.slot,e))
  return out
 def act(a,t,k,immediate):
  nonlocal z,q,fee
  p=body.forecast(a);truth=np.array([(q@Q[a,e]).sum() for e in (0,1)]);e,z=divmod(min(15,int(np.searchsorted(np.cumsum(Q[a,:,z,:].reshape(-1)),u[t,k]))),8);q=norm(q@Q[a,e]);tk=body.issue(a);ll.append(-math.log(p[e]));fee+=COST[a]
  if immediate:assert body.settle(tk,e)
  else:pending.append((t+int(delay[t]),tk,e))
  if a==3:errors.append(float(abs(p-truth).sum()/2))
  return dict(a=int(a),e=e,slot=tk.slot,version=tk.version,p=p.tolist(),truth=truth.tolist(),immediate=immediate)
 for t in range(T):
  done=settle(t)
  if t==T//3:
   prior=body.cprob().copy();npend=len(pending);M=body.birth_closure();birth=dict(t=t,C=prior.tolist(),pending=npend,shape=list(M.shape),mass_err=body.max_migration)
  ev=[];plan=None
  if t<2*T//3:
   a=int(acts[t]) if t<T//3 else int((acts[t]+1)%4);ev.append(act(a,t,0,False))
  else:
   target=int(targets[t]);best,direct,scores=body.plan(target,budget,True);val,p,a0,a1=best;plan=dict(best=best,direct=direct,scores=scores,budget=budget)
   if p is not None:
    budget-=COST[p];ev.append(act(p,t,0,True));a=a0 if ev[-1]['e']==0 else a1
   else:a=a0
   tv=np.array([REWARD*(q@Q[x,target]).sum()-COST[x] for x in range(4)]);reg.append(float(tv.max()-tv[a]));ev.append(act(a,t,1,False));hits+=ev[-1]['e']==target
  rows.append(dict(t=t,settled=done,events=ev,plan=plan,target=int(targets[t]),delay=int(delay[t])));peak=max(peak,body.resident())
 tail=settle(T+5);assert not pending and not body.rows and body.commits==len(ll);return dict(train=train,seed=seed,world=world,mode=mode,T=T,c=list(c),d=list(d),birth=birth,rows=rows,tail=tail,final=body.b.tolist(),Cmass=float(body.cprob()[i]),Dmass=body.dprob(d) if world!='outside' else None,Dtv=float(np.mean(errors)) if errors else None,late_nll=float(np.mean(ll[-T//3:])),nll=float(np.mean(ll)),hits=hits,net=REWARD*hits-sum(COST[e['a']] for row in rows[2*T//3:] for e in row['events']),regret=float(np.mean(reg)),models=len(body.models),nodes=len(body.arena.nodes),arena_peak=peak,peak_bytes=body.peak_bytes,filter_work=body.work,plan_work=body.plan_work,compile_work=body.arena.work,commits=body.commits,rejects=body.rejects,cpu=time.process_time()-start)
if __name__=='__main__':
 world=sys.argv[1];out=[];n=int(sys.argv[2]);T=int(sys.argv[3]);assert witness()['true_new_receipts']==0
 for train in (11,22,33):
  for k in range(n):
   seed=91000+100*k+train
   for mode in (sys.argv[4].split(',') if len(sys.argv)>4 else ('linked','cut','flat')):
    x=run(train,seed,world,mode,T);out.append(x);print(train,seed,world,mode,x['Dtv'],x['net'],x['models'],flush=True)
 with gzip.GzipFile(filename=str(HERE/(world+('_lazy' if len(sys.argv)>4 else '')+'.json.gz')),mode='wb',mtime=0) as f:f.write(json.dumps(out,separators=(',',':')).encode())
