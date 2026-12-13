"""Exact shared fork of two alternative evaluation bodies.
A union measure represents both old and proposed body, with common linked support
transported once. Branch weights are reconstruction coefficients, not evidence.
No branch projection/adoption in this witness; GOB-10 runs use separate forks.
"""
from reopen import *

class SharedFork:
 def __init__(self,old,shadow,rho=RHO):
  assert old.nD>=6 and shadow.nD in (7,8)
  n=old.nD;k=shadow.nD-6;m=n+k;g=old.fork();g.arena=copy.copy(shadow.arena);g.arena.nodes=shadow.arena.nodes.copy();before=g.models;after=[];T=np.zeros((8,n,m))
  for i in range(8):
   after.extend(before[i*n:(i+1)*n]);after.extend(shadow.models[i*shadow.nD+6:(i+1)*shadow.nD])
   for j in range(n):
    T[i,j,j]=1-rho/2 if j<6 else .5
    T[i,j,n:]=(rho/2 if j<6 else .5)/k
  T.flags.writeable=False;row=BlockEdit(before,tuple(after),T);g.b=g.advance(g.b,row);g.models=tuple(after);g.nD=m;g.version+=1
  if g.rows:g.rows.append(row)
  else:g.base=g.b.copy()
  g.observe_peak();self.g=g;self.n=n;self.k=k
  self.w0=np.array([1/(1-rho/2)]*6+[2.]*(n-6)+[0.]*k)
  self.w1=np.array([(1-rho)/(1-rho/2)]*6+[0.]*(n-6)+[2.]*k)
 def views(self):
  b=self.g.group();a=b[:,:self.n]*self.w0[:self.n,None];s=np.concatenate([b[:,:6]*self.w1[:6,None],b[:,self.n:]*2],axis=1)
  return norm(a).reshape(-1,b.shape[-1]),norm(s).reshape(-1,b.shape[-1])
 def forecast(self,a):
  b=self.g.group();w=np.stack([self.w0,self.w1]);z=np.einsum('ciz,vi->v',b,w);p=[]
  for e in (0,1):
   y=self.g.dist(a,e).reshape(b.shape);p.append(np.einsum('ciz,vi->v',y,w)/z)
  return np.array(p).T

def node_pair(body,k,seed):
 w=(0,1);a=body.arena.get(w)
 if k==1:return [a]
 L=frozen(world_new(np.stack(body.arena.K),seed));u=L.sum(0);u.flags.writeable=False;return [a,Node(('scratch',seed),L,u)]

def witness_fused(train,seed,previous,k,T=96):
 rng=np.random.default_rng(seed);K=load(train);b=ReopenBody(K,'linked');b.birth_closure()
 if previous:b.expand(node_pair(b,2,seed+1))
 # old event remains pending across fork. Both candidate bodies receive only actual marks.
 old=b.issue(2);s=b.fork();s.expand(node_pair(s,k,seed));u=SharedFork(b,s);b0=b.work+b.plan_work;s0=s.work+s.plan_work;u0=u.g.work+u.g.plan_work
 # existing ticket belongs to all forks at its original version
 tickets=[(old,old,old,int(rng.integers(2)),2)];err=0.;peak=0;settled=0;pred=0
 def check():
  nonlocal err,peak
  v0,v1=u.views();err=max(err,float(np.max(abs(v0-b.b))),float(np.max(abs(v1-s.b))));assert err<1e-12;peak=max(peak,len(b.models)+len(s.models))
 def settle(i):
  nonlocal settled
  x,y,z,e,_=tickets.pop(i);assert b.settle(x,e) and s.settle(y,e) and u.g.settle(z,e);settled+=1;check()
 check()
 for t in range(T):
  a=int(rng.integers(4));p=np.stack([b.forecast(a),s.forecast(a)]);pp=u.forecast(a);err=max(err,float(abs(p-pp).max()));assert err<1e-12;pred+=1
  tickets.append((b.issue(a),s.issue(a),u.g.issue(a),int(rng.integers(2)),t+int(rng.integers(1,4))));check()
  for j in reversed(range(len(tickets))):
   if tickets[j][-1]<=t:settle(j)
 while tickets:settle(int(rng.integers(len(tickets))))
 assert not b.rows and not s.rows and not u.g.rows
 separate=(b.work+b.plan_work-b0)+(s.work+s.plan_work-s0);shared=u.g.work+u.g.plan_work-u0
 return dict(train=train,seed=seed,previous=previous,k=k,predictions=pred,settled=settled,error=err,separate_models=peak,shared_models=len(u.g.models),separate_work=separate,shared_work=shared,separate_state_bytes=b.b.nbytes+s.b.nbytes,shared_state_bytes=u.g.b.nbytes)

if __name__=='__main__':
 out=[witness_fused(train,seed,prev,k) for train in (11,22,33) for seed in (108001,108002) for prev in (False,True) for k in (1,2)];(HERE/'fused.json').write_text(json.dumps(out,indent=2));print(len(out),sum(x['settled'] for x in out),max(x['error'] for x in out),sum(x['separate_work'] for x in out),sum(x['shared_work'] for x in out))
