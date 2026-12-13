"""GOB-8: paid evaluation/compilation on the joint measure. No hypothesis is lost.
Reuse GOB-5 immutable Issue/Edit/settle and GOB-7 family and physical world.
Compilation is an exact representational edit, not a new epistemic hypothesis.
"""
import json,gzip,math,time,sys,itertools
from pathlib import Path
import numpy as np
from panel import Family,load,sample,GRID,N,R,COST,REWARD,PROBES,GOALS,WORDS,norm
from ecology import Body as OldBody, Model, LazyModel, Issue, Edit
from algebra import frozen
HERE=Path(__file__).resolve().parent
H=.025; TASKS=80; PROBE_BUDGET=120; RATE=.001; MAINT=.03; CAP=2
COMPILE=R*N*sum(len(w)+1 for w in WORDS[2:]) # matrix multiplies * r matvec equivalents
WORLDS=('valid','stale','return'); MODES=('full','one','cert','full_cache','cert_cache','cert_static','economic','economic_cache','economic_static')
# 5+75 executable programs, each probe followed by an action conditioned on its actual mark.
PROGRAMS=tuple((None,a,a) for a in GOALS)+tuple((p,a,b) for p in PROBES for a in GOALS for b in GOALS)
LOW=np.array([-COST[a] if p is None else -COST[p]-max(COST[a],COST[b]) for p,a,b in PROGRAMS],float)
HIGH=np.array([REWARD-COST[a] if p is None else REWARD-COST[p]-min(COST[a],COST[b]) for p,a,b in PROGRAMS],float)

def hazard():
 t=np.zeros((N*N,N*N));
 for i in range(N):
  for j in range(N):
   for k in range(N):t[i*N+j,i*N+k]=H/N+(1-H)*(j==k)
 t.flags.writeable=False;return t
HAZARD=hazard();IDENTITY=np.eye(N*N);IDENTITY.flags.writeable=False
class SharedEdit(Edit):
 def apply(self,b):
  if self.T is IDENTITY:return b.copy()
  if self.T is HAZARD:
   x=b.reshape(N,N,R);return ((1-H)*x+H*x.sum(axis=1,keepdims=True)/N).reshape(N*N,R)
  return super().apply(b)

class Body(OldBody):
 def __init__(self,f,mode):
  super().__init__(np.stack((f.A[0],f.B[0])),hazard=0,cap=N*N,lazy=True,session='gob8');self.mode=mode
  self.A=tuple(frozen(x) for x in f.A);self.Bs=tuple(frozen(x) for x in f.B);self.models=tuple(LazyModel(i*N+j,self.A[i],self.Bs[j]) for i in range(N) for j in range(N));prior=np.array([.8]+[.05]*(N-1));self.base=np.broadcast_to(prior[None,:,None]/(N*R),(N,N,R)).reshape(N*N,R).copy();self.b=self.base.copy();self.serial=N*N;self.cache=set();self.rent=np.zeros(N);self.filter_work=0;self.forecast_work=0;self.edit_work=0;self.compile_work=0;self.compiles=0;self.evictions=0;self.protect_error=0.;self.plan_work=0;self.max_cache_live=0;self.observe_peak()
 def observe_peak(self):
  super().observe_peak()
  if hasattr(self,'cache'):
   gs=list(self.models)
   for row in self.rows:gs.extend(row.models if isinstance(row,Issue) else row.before+row.after)
   self.max_cache_live=max(self.max_cache_live,len({id(g) for g in gs if isinstance(g,Model)}))
 def advance(self,b,row):
  if isinstance(row,Issue):self.filter_work+=sum(1 if isinstance(g,Model) else len(WORDS[row.ticket.action]) for g in row.models)
  else:self.edit_work+=0 if row.T is IDENTITY else 4*N*N*R # scalar-operation proxy for factored hazard
  return super().advance(b,row)
 def edit(self,after,T):
  old=self.b.copy();row=SharedEdit(self.models,tuple(after),T);new=self.advance(old,row);self.models=tuple(after);self.b=new;self.version+=1
  assert np.max(abs(old.sum(0)-new.sum(0)))<1e-12
  if T is IDENTITY:self.protect_error=max(self.protect_error,float(np.max(abs(old-new))))
  if self.rows:self.rows.append(row)
  else:self.base=new.copy()
  self.observe_peak()
 def tick(self):self.edit(self.models,HAZARD)
 def compile(self,j):
  assert j not in self.cache;old=self.models;after=list(old);drop=None
  if len(self.cache)>=CAP:
   drop=min(self.cache,key=lambda k:(self.rent[k],k));self.cache.remove(drop);self.rent[drop]=0;self.evictions+=1
   for i in range(N):
    g=old[i*N+drop];after[i*N+drop]=LazyModel(g.name,g.A,g.B)
  for i in range(N):
   g=old[i*N+j];after[i*N+j]=Model(g.name,g.A,g.B)
  self.cache.add(j);self.compiles+=1;self.compile_work+=COMPILE;self.edit(after,IDENTITY);
  if self.mode=='economic_bounded':assert self.max_cache_live<=CAP*N
  return drop
 def group_cost(self,j,menu):
  ls=np.ones(len(WORDS),int) if j in self.cache else np.array([len(w) for w in WORDS]);return int(N*(ls.sum()+sum(2*(ls[p]+ls.sum()) for p in menu)))
 def group(self,j,target,menu):
  # Compute only this group. Returned scores are unnormalized contributions.
  ds=np.zeros(5);br=np.zeros((len(menu),2,5));m=float(self.b[j::N].sum());work=self.group_cost(j,menu)
  for i in range(N):
   k=i*N+j;g=self.models[k];b=self.b[k];mass=b.sum();ds+=np.array([REWARD*g.apply(b,a,target).sum()-COST[a]*mass for a in GOALS])
   for l,p in enumerate(menu):
    for e in (0,1):
     z=g.apply(b,p,e);s=z.sum();br[l,e]+=np.array([REWARD*g.apply(z,a,target).sum()-COST[a]*s for a in GOALS])
  v=np.concatenate((ds,*[(br[l,0,:,None]+br[l,1,None,:]-COST[p]*m).reshape(-1) for l,p in enumerate(menu)]));self.plan_work+=work
  return v,work
 def plan(self,target,probe_left,limit):
  menu=tuple(p for p in PROBES if COST[p]<=probe_left);ix=np.array([i for i,(p,a,b) in enumerate(PROGRAMS) if p is None or p in menu]);program=[PROGRAMS[i] for i in ix];lo0=LOW[ix];hi0=HIGH[ix];mass=self.b.reshape(N,N,R).sum((0,2));remaining=list(range(N));s=np.zeros(len(ix));used=0;trace=[];comp=[];choice=None;gap=math.inf
  while remaining:
   # Highest unresolved mass per actual evaluation cost, no hidden truth.
   j=max(remaining,key=lambda k:(mass[k]/self.group_cost(k,menu),-k));gc=self.group_cost(j,menu)
   if (self.mode.endswith('_cache') or self.mode=='economic_bounded') and j not in self.cache and self.rent[j]>=COMPILE and used+COMPILE+N*(5+sum(2*6 for p in menu))<=limit and (self.mode!='economic_bounded' or len(self.cache)<CAP or not self.rows):
    drop=self.compile(j);used+=COMPILE;comp.append([j,drop]);gc=self.group_cost(j,menu)
   if used+gc>limit:break
   remaining.remove(j);v,w=self.group(j,target,menu);used+=w;s+=v;rem=float(mass[remaining].sum());l=s+rem*lo0;u=s+rem*hi0;choice=int(l.argmax());gap=max(0.,float(np.delete(u,choice).max()-l[choice])) if len(u)>1 else 0.
   if j not in self.cache:self.rent[j]+=max(0,w-N*(5+sum(2*6 for p in menu)))
   trace.append(dict(j=j,work=w,remaining=rem,lower=float(l[choice]),upper_other=float(np.delete(u,choice).max()),choice=choice,gap=gap))
   if self.mode=='one' or (self.mode.startswith('cert') and gap<=.035):break
   if self.mode.startswith('economic') and remaining and gap<=RATE*min(self.group_cost(k,menu) for k in remaining):break
  if choice is None:raise ValueError('no affordable group')
  return program[choice],dict(ix=ix.tolist(),groups=trace,comp=comp,work=used,gap=gap,choice=choice,cache=sorted(self.cache))
 def forecast(self,a,b=None):
  self.forecast_work+=2*sum(1 if isinstance(g,Model) else len(WORDS[a]) for g in self.models);return super().forecast(a,b)

def run(train,seed,world,mode,limit=2400,T=TASKS):
 f=Family(load(train),seed);b=Body(f,mode);rng=np.random.default_rng(seed+873000);i=int(rng.integers(1,N));z=int(rng.integers(R));targets=rng.integers(2,size=T);u=rng.random((T,2));delay=rng.integers(0,4,size=T);Q0=f.truth(i,0);Q1=f.truth(i,3);q=np.ones(R)/R;left=PROBE_BUDGET;goal_fee=0;probe_fee=0;hits=0;pending=[];rows=[];regrets=[];ll=[];start=time.process_time();maint=0.;peak_pending=0
 # static compiled groups: same initial state, compilation charged; no dynamic rent.
 if mode.endswith('_static'):
  b.compile(0);b.compile(1)
 def settle_due(t):
  due=sorted([x for x in pending if x[0]<=t],key=lambda x:(x[0],-x[1].slot));result=[]
  for x in due:
   d,ticket,e=x;assert b.settle(ticket,e);pending.remove(x);result.append([ticket.slot,e]);assert not b.settle(ticket,e)
  return result
 def act(a,draw,Q,now):
  nonlocal z,q
  p=b.forecast(a);ticket=b.issue(a);e,z=sample(Q,z,a,draw);true=float((q@Q[a,e]).sum());q=norm(q@Q[a,e]);ll.append(-math.log(p[e]));row=dict(a=a,e=e,slot=ticket.slot,version=ticket.version,p=p.tolist(),true=true,now=now)
  if now:assert b.settle(ticket,e)
  return row,ticket,e
 for t,target in enumerate(targets):
  target=int(target);j=0 if world=='valid' or (world=='return' and (t<T//3 or t>=2*T//3)) else 3;Q=Q0 if j==0 else Q1
  settled=settle_due(t);b.tick();oldmass=b.b.reshape(N,N,R).sum((0,2));program,plan=b.plan(target,left,limit);p,a0,a1=program;ev=[]
  if p is not None:
   probe_fee+=int(COST[p]);left-=int(COST[p]);r,tk,e=act(p,u[t,0],Q,True);ev.append(r);a=a0 if e==0 else a1
  else:a=a0
  tv=np.array([REWARD*(q@Q[x,target]).sum()-COST[x] for x in GOALS]);regrets.append(float(tv.max()-tv[a]));r,tk,e=act(a,u[t,1],Q,False);ev.append(r);goal_fee+=int(COST[a]);hits+=e==target;pending.append((t+int(delay[t])+1,tk,e));peak_pending=max(peak_pending,len(pending));maint+=MAINT*len(b.cache);rows.append(dict(t=t,target=target,j=j,settled=settled,mass=oldmass.tolist(),plan=plan,program=program,events=ev,delay=int(delay[t]),left=left));assert left>=0
 tail=settle_due(T+5);assert not pending and not b.rows and b.commits==sum(len(x['events']) for x in rows)
 # All external and measured evaluation+compilation+filter matvec costs share same monetary proxy.
 work=b.plan_work+b.compile_work+b.filter_work+b.forecast_work+b.edit_work/(R*R);net=REWARD*hits-goal_fee-probe_fee;return dict(train=train,seed=seed,world=world,mode=mode,limit=limit,T=T,rows=rows,tail=tail,hits=hits,net=net,net_paid=net-RATE*work-maint,goal_fee=goal_fee,probe_fee=probe_fee,plan_work=b.plan_work,compile_work=b.compile_work,filter_work=b.filter_work,forecast_work=b.forecast_work,edit_scalar_work=b.edit_work,maintenance=maint,compiles=b.compiles,evictions=b.evictions,peak_bytes=b.peak_bytes,peak_versions=b.peak_versions,peak_rows=b.peak,peak_cache_models=b.max_cache_live,peak_pending=peak_pending,commits=b.commits,rejects=b.rejects,protect_error=b.protect_error,nll=float(np.mean(ll)),regret=float(np.mean(regrets)),final=b.b.tolist(),cpu=time.process_time()-start)
if __name__=='__main__':
 world=sys.argv[1];n=int(sys.argv[2]);T=int(sys.argv[3]);limit=int(sys.argv[4]) if len(sys.argv)>4 else 2400;out=[]
 for train in (11,22,33):
  for k in range(n):
   seed=81000+100*k+train
   for mode in MODES:
    x=run(train,seed,world,mode,limit,T);out.append(x);print(world,train,seed,mode,round(x['net_paid'],2),x['plan_work'],x['compiles'],flush=True)
 with gzip.GzipFile(filename=str(HERE/(world+'.json.gz')),mode='wb',mtime=0) as f:f.write(json.dumps(out,separators=(',',':')).encode())
