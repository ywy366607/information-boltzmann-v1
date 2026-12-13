"""Independent marked-kernel replay, not using live Body, Arena, Edit, or plan."""
from reopen import HERE,setup,CWORDS,CLOSURES,POOL,COST,REWARD,RHO,WORLDS,WORDS_OPEN
import numpy as np, gzip,json,math,copy,collections

def compose(K,w):
 r=K.shape[-1];out=np.zeros((2,r,r))
 for e in (0,1):
  M=K[w[-1],e].copy()
  for a in reversed(w[:-1]):M=K[a].sum(0)@M
  out[e]=M
 return out

def norm(x):return x/x.sum()
class Reference:
 def __init__(self,K):
  self.K=K;self.Q=np.array([[K[0],K[1],compose(K,c)] for c in CWORDS]);self.b=np.ones((8,8))/64;self.base=self.b.copy();self.rows=[];self.n=1
 def fork(self):
  x=copy.copy(self);x.rows=[r.copy() for r in self.rows];x.b=self.b.copy();x.base=self.base.copy();return x
 def advance(self,b,row):
  if row[0]=='edit':return norm(row[1].T@b)
  _,slot,a,e,Q=row;return norm(np.einsum('ix,ixy->iy',b,Q[:,a].sum(1) if e is None else Q[:,a,e]))
 def edit(self,Q,T,n):
  self.b=self.advance(self.b,['edit',T]);self.Q=Q;self.n=n
  if self.rows:self.rows.append(['edit',T])
  else:self.base=self.b.copy()
 def birth(self,cut):
  ds=[[f.apply(c) for f in CLOSURES] for c in CWORDS];n=len(POOL) if cut else len(CLOSURES);T=np.zeros((8,8*n));Q=[]
  pc=self.b.sum(1);p=np.array([sum(pc[i]*ds[i].count(w)/6 for i in range(8)) for w in POOL]);p/=p.sum()
  for i,c in enumerate(CWORDS):
   T[i,i*n:(i+1)*n]=p if cut else 1/n
   for w in (POOL if cut else ds[i]):Q.append([*self.Q[i],compose(self.K,w)])
  old=self.b.copy();self.edit(np.array(Q),T,n);assert np.max(abs(self.b.reshape(8,n,8).sum(1)-old))<1e-12
 def expand(self,prop):
  L=[compose(self.K,prop['word'])];L+=[] if prop['scratch'] is None else [np.array(prop['scratch'])];k=len(L);n=self.n;m=6+k;T=np.zeros((8*n,8*m));Q=[]
  for x in L:assert x.min()>=0 and np.max(abs(x.sum((0,2))-1))<1e-12
  for i in range(8):
   old=self.Q[i*n:(i+1)*n];Q.extend(old[:6]);Q.extend([np.array([*old[0,:3],x]) for x in L])
   for j in range(n):
    if j<6:T[i*n+j,i*m+j]=1-RHO
    T[i*n+j,i*m+6:(i+1)*m]=(RHO if j<6 else 1)/k
  old=self.b.reshape(8,n,8).sum(1);self.edit(np.array(Q),T,m);assert np.max(abs(self.b.reshape(8,m,8).sum(1)-old))<1e-12
 def forecast(self,a):return np.einsum('ix,iexy->e',self.b,self.Q[:,a])
 def issue(self,slot,a):
  row=['issue',slot,a,None,self.Q];self.rows.append(row);self.b=self.advance(self.b,row)
 def settle(self,slot,e):
  row=next(x for x in self.rows if x[0]=='issue' and x[1]==slot);assert row[3] is None;row[3]=e
  while self.rows and (self.rows[0][0]=='edit' or self.rows[0][3] is not None):self.base=self.advance(self.base,self.rows.pop(0))
  self.b=self.base.copy()
  for row in self.rows:self.b=self.advance(self.b,row)
 def plan(self,y,budget):
  Q=self.Q;ds=REWARD*np.einsum('ix,iaxy->a',self.b,Q[:,:,y])-COST;best=(float(ds.max()),None,int(ds.argmax()),int(ds.argmax()))
  for p in range(4):
   if COST[p]>budget:continue
   m=np.einsum('ix,iexy->eiy',self.b,Q[:,p]);v=REWARD*np.einsum('eix,iaxy->ea',m,Q[:,:,y])-m.sum((1,2))[:,None]*COST
   val=float(v.max(1).sum()-COST[p]);a0,a1=v.argmax(1)
   if val>best[0]+1e-12:best=(val,p,int(a0),int(a1))
  return best

def audit(x):
 T=x['T'];K,Q,c,d,rng=setup(x['train'],x['seed'],x['world']);z=int(rng.integers(8));q=np.ones(8)/8;u=rng.random((T,2));acts=rng.integers(4,size=T);targets=rng.integers(2,size=T);delay=rng.integers(1,4,size=T);b=Reference(K);s=None;history=collections.deque(maxlen=64);arrived={};front=0;wait={};trial=None;maxerr=0.;N=0;gain=0.;D=0;hits=0;fee=0;budget=60.;proposals=0;preds=0;plans=0;checks=0;max_regret=0.;nonoptimal=0
 def error(a,b):
  nonlocal maxerr
  err=float(np.max(abs(np.array(a)-np.array(b))));maxerr=max(maxerr,err);assert err<1e-10,(x['world'],x['mode'],err)
 def settle(slot,e):
  nonlocal front,N,gain,D
  a,mark,p,sp=wait.pop(slot);assert mark==e;b.settle(slot,e)
  if s is not None:
   s.settle(slot,e)
   if sp is not None:N+=1;gain+=math.log(sp[e])-math.log(p[e]);D+=int(a==3)
  arrived[slot]=(a,e)
  while front in arrived:history.append(arrived.pop(front));front+=1
 for row in x['rows']:
  t=row['t'];assert row['target']==targets[t]
  for slot,e in row['settled']:settle(slot,e)
  if t==T//6:b.birth(x['mode']=='cut')
  if trial is not None and t==trial['end']:
   assert N==trial['n'] and D==trial['D'];error(gain,trial['gain']);assert trial['accept']==(gain>2. and D>=4)
   if trial['accept']:b=s
   s=None;trial=None
  if row['proposal'] is not None:
   p=row['proposal'];assert p['train_n']==len(history)==64 and p['train_D']==sum(a==3 for a,e in history);assert tuple(p['C'])==CWORDS[b.b.reshape(8,-1,8).sum((1,2)).argmax()];proposals+=1
   # independently recompute word likelihoods on the same public window
   A=np.array([*K,compose(K,p['C'])]);a,e=np.array(history).T;ex={f.apply(tuple(p['C'])) for f in CLOSURES};scores=[]
   for w in WORDS_OPEN:
    if w in ex:continue
    L=np.concatenate((A,compose(K,w)[None]));bb=np.ones(8)/8;loss=0.
    for aa,ee in zip(a,e):bb=bb@L[aa,ee];loss-=math.log(bb.sum());bb=norm(bb)
    scores.append((loss,w))
   chosen=next(v for v,w in scores if w==tuple(p['word']));assert chosen<=min(v for v,w in scores)+1e-10
   if x['mode']=='always':b.expand(p)
   else:s=b.fork();s.expand(p);trial=next(r for r in x['trials'] if r['start']==t);N=0;gain=0.;D=0
  if t>=2*T//3:
   best=b.plan(targets[t],budget);rec=row['plan_certificate'];programs=[tuple(p) for p in rec['programs']];QQ=b.Q;mass=b.b.sum();target=targets[t]
   ds=REWARD*np.einsum('ix,iaxy->a',b.b,QQ[:,:,target])-COST*mass
   scores=list(ds);menu=[p for p in range(4) if COST[p]<=budget]
   for p in menu:
    m=np.einsum('ix,iexy->eiy',b.b,QQ[:,p]);v=REWARD*np.einsum('eix,iaxy->ea',m,QQ[:,:,target])-m.sum((1,2))[:,None]*COST
    scores.extend((v[0,:,None]+v[1,None,:]-COST[p]*mass).ravel())
   scores=np.array(scores);low=np.array([-COST[a] if p is None else -COST[p]-max(COST[a],COST[c]) for p,a,c in programs]);high=np.array([REWARD-COST[a] if p is None else REWARD-COST[p]-min(COST[a],COST[c]) for p,a,c in programs]);partial=np.array(rec['scores']);rem=rec['remaining'];l=partial+rem*low;upper=partial+rem*high
   assert np.all(scores>=l-1e-10) and np.all(scores<=upper+1e-10)
   chosen=programs.index(tuple(row['program'][1:]));error(row['program'][0],l[chosen]);assert scores.max()-scores[chosen]<=rec['gap']+1e-10;rg=float(scores.max()-scores[chosen]);max_regret=max(max_regret,rg);nonoptimal+=int(rg>1e-10);checks+=len(scores)
   if x['compact_mode'] in ('full','cert'):assert scores.max()-scores[chosen]<1e-10
   plans+=1;best=row['program']
   if best[1] is not None:budget-=COST[best[1]];assert len(row['events'])==2 and row['events'][0]['a']==best[1];assert row['events'][-1]['a']==best[2+row['events'][0]['e']]
   else:assert len(row['events'])==1 and row['events'][0]['a']==best[2]
  else:assert len(row['events'])==1 and row['events'][0]['a']==acts[t]%(3 if t<T//6 else 4)
  for j,ev in enumerate(row['events']):
   a,e,slot=ev['a'],ev['e'],ev['slot'];p=b.forecast(a);error(p,ev['p']);sp=s.forecast(a) if s is not None else None
   if sp is not None:error(sp,ev['s'])
   else:assert ev['s'] is None
   truth=np.array([(q@Q[a,k]).sum() for k in (0,1)]);error(truth,ev['truth']);ix=0 if t<2*T//3 or ev['immediate'] else 1;e0,z=divmod(min(15,int(np.searchsorted(np.cumsum(Q[a,:,z,:].reshape(-1)),u[t,ix]))),8);assert e0==e;q=norm(q@Q[a,e]);b.issue(slot,a)
   if s is not None:s.issue(slot,a)
   wait[slot]=(a,e,p,sp);preds+=1
   if ev['immediate']:settle(slot,e)
   if t>=2*T//3:fee+=COST[a]
  if t>=2*T//3:hits+=int(row['events'][-1]['e']==targets[t])
 for slot,e in x['tail']:settle(slot,e)
 assert not wait and not b.rows and front==x['commits']==preds;error(b.b,x['final']);assert REWARD*hits-fee==x['net'];return dict(world=x['world'],mode=x['mode'],train=x['train'],seed=x['seed'],error=maxerr,predictions=preds,plans=plans,proposals=proposals,checks=checks,max_regret=max_regret,nonoptimal=nonoptimal)

if __name__=='__main__':
 import sys
 w,m=sys.argv[1:3];out=[audit(x) for x in json.load(gzip.open(HERE/(w+'_'+m+'.json.gz')))];(HERE/('audit_'+w+'_'+m+'.json')).write_text(json.dumps(out));print(w,m,len(out),max(x['error'] for x in out),flush=True)
