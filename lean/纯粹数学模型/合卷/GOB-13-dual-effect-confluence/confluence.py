"""GOB-11: close the shared-fork lifecycle, using GOB-10 unchanged proposal/filter/planner.
Branch selection is a conditional readout, not an observed mark or new likelihood.
"""
from fused import *

class Lifecycle(SharedFork):
 def select(self,branch):
  g=self.g;n,k=self.n,self.k;m=n+k
  ix=list(range(n)) if branch==0 else list(range(6))+list(range(n,m))
  w=(self.w0 if branch==0 else self.w1);w=w/w.max() # substochastic; scalar cancels
  T=np.zeros((8,m,len(ix)));T[:,ix,np.arange(len(ix))]=w[ix];T.flags.writeable=False
  after=tuple(g.models[i*m+j] for i in range(8) for j in ix)
  expect=self.views()[branch];row=BlockEdit(g.models,after,T);g.b=g.advance(g.b,row);g.models=after;g.nD=len(ix);g.version+=1
  if g.rows:g.rows.append(row)
  else:g.base=g.b.copy()
  g.observe_peak();assert np.max(abs(g.b-expect))<1e-12
  return g
 def plan_primary(self,target,budget):
  g=self.g;m=self.n+self.k;view=copy.copy(g);view.b=self.views()[0];view.models=tuple(g.models[i*m+j] for i in range(8) for j in range(self.n));view.nD=self.n
  v=view.plan(target,budget,True);g.plan_work+=view.plan_work-g.plan_work;return v

def run11(train,seed,world,mode,T=384):
 K,Q,c,d,rng=setup(train,seed,world);z=int(rng.integers(8));q=np.ones(8)/8;u=rng.random((T,2));acts=rng.integers(4,size=T);targets=rng.integers(2,size=T);delay=rng.integers(1,4,size=T)
 body=ReopenBody(K,'linked');fork=None;trial=None;pending=[];history=collections.deque(maxlen=64);arrived={};front=0;hits=0;errors=[];ll=[];trials=[];rows=[];budget=60.;proposal_work=0;work=0;compile_work=0;peak=0;max_models=0;reg=[];start=time.process_time();rejects=0;commits=0;selection_pending=0;selects=0
 def counts(b):return b.work+b.plan_work,b.arena.work
 def charge(fn,b):
  nonlocal work,compile_work
  x,y=counts(b);v=fn();xx,yy=counts(b);work+=xx-x;compile_work+=yy-y;return v
 def commit(tk,e):
  nonlocal front,commits,rejects
  assert charge(lambda:body.settle(tk,e),body);commits+=1;assert not body.settle(tk,e);rejects+=1
  if fork is not None and tk.slot in trial['forecasts']:
   a,p,s=trial['forecasts'].pop(tk.slot);trial['n']+=1;trial['gain']+=math.log(s[e])-math.log(p[e]);trial['D']+=int(a==3)
  arrived[tk.slot]=(tk.action,e)
  while front in arrived:history.append(arrived.pop(front));front+=1
 def finish(t):
  nonlocal body,fork,trial,selection_pending,selects
  accept=trial['gain']>2.0 and trial['D']>=4
  rec={k:v for k,v in trial.items() if k!='forecasts'};rec.update(end=t,accept=bool(accept),outstanding=len(trial['forecasts']));trials.append(rec)
  selection_pending+=sum(isinstance(r,Issue) and r.e is None for r in body.rows);selects+=1
  body=charge(lambda:fork.select(int(accept)),body);fork=None;trial=None
 def act(a,t,k,immediate):
  nonlocal z,q
  if fork is None:p=charge(lambda:body.forecast(a),body);s=None
  else:p,s=charge(lambda:fork.forecast(a),body)
  truth=np.array([(q@Q[a,e]).sum() for e in (0,1)]);e,z=divmod(min(15,int(np.searchsorted(np.cumsum(Q[a,:,z,:].reshape(-1)),u[t,k]))),8);q=norm(q@Q[a,e]);tk=charge(lambda:body.issue(a),body)
  if fork is not None:trial['forecasts'][tk.slot]=(a,p,s)
  ll.append(-math.log(p[e]))
  if a==3 and t<2*T//3:errors.append(float(abs(p-truth).sum()/2))
  if immediate:commit(tk,e)
  else:pending.append((t+int(delay[t]),tk,e))
  return dict(a=int(a),e=e,slot=tk.slot,p=p.tolist(),s=None if s is None else s.tolist(),truth=truth.tolist(),immediate=immediate)
 def due(t):
  out=[]
  for x in sorted([x for x in pending if x[0]<=t],key=lambda x:(x[0],-x[1].slot)):
   _,tk,e=x;tk=next(r.ticket for r in body.rows if isinstance(r,Issue) and r.ticket.slot==tk.slot);commit(tk,e);pending.remove(x);out.append((tk.slot,e))
  return out
 for t in range(T):
  settled=due(t);ed=None
  if t==T//6:charge(body.birth_closure,body)
  if fork is not None and t==trial['start']+48:finish(t)
  if t in range(T//3,T-48,64):
   assert fork is None and len(history)==64
   candidate=body.fork();prop=charge(lambda:candidate.propose(list(history),mode!='shadow_word'),candidate);proposal_work+=prop['work'];ed=dict(t=t,**prop)
   # proposal's temporary separate expansion is charged, then shared split is charged too.
   old_work=body.work;fork=Lifecycle(body,candidate);body=fork.g;work+=body.work-old_work
   del candidate
   trial=dict(start=t,n=0,gain=0.,D=0,proposal=prop,forecasts={})
  ev=[];prog=None
  if t<2*T//3:ev.append(act(int(acts[t]%(3 if t<T//6 else 4)),t,0,False))
  else:
   target=int(targets[t]);best,_,_=charge(lambda:body.plan(target,budget,True) if fork is None else fork.plan_primary(target,budget),body);_,p,a0,a1=best;prog=best
   if p is not None:budget-=COST[p];ev.append(act(p,t,0,True));a=a0 if ev[-1]['e']==0 else a1
   else:a=a0
   tv=np.array([REWARD*(q@Q[x,target]).sum()-COST[x] for x in range(4)]);reg.append(float(tv.max()-tv[a]));ev.append(act(a,t,1,False));hits+=ev[-1]['e']==target
  rows.append(dict(t=t,settled=settled,events=ev,target=int(targets[t]),program=prog,proposal=ed));max_models=max(max_models,len(body.models));peak=max(peak,body.peak_bytes)
 tail=due(T+5);assert fork is None and not pending and not body.rows and front==commits==len(ll)
 net=REWARD*hits-sum(COST[e['a']] for row in rows[2*T//3:] for e in row['events'])
 return dict(train=train,seed=seed,world=world,mode=mode,T=T,c=list(c),d=list(d),rows=rows,tail=tail,trials=trials,final=body.b.tolist(),Dtv=float(np.mean(errors)),nll=float(np.mean(ll)),late_nll=float(np.mean(ll[-T//3:])),net=net,net_paid=net-RATE*(work+compile_work+proposal_work),regret=float(np.mean(reg)),hits=hits,work=work,compile_work=compile_work,proposal_work=proposal_work,max_models=max_models,peak_bytes_proxy=peak,commits=commits,rejects=rejects,cpu=time.process_time()-start,selection_pending=selection_pending,selects=selects)

if __name__=='__main__':
 world=sys.argv[1];out=[]
 for train in (11,22,33):
  for k in range(2):
   for mode in ('shadow_word','shadow_both'):
    x=run11(train,102000+100*k+train,world,mode);out.append(x);print(world,train,k,mode,x['net'],round(x['net_paid'],2),[r['accept'] for r in x['trials']],flush=True)
 with gzip.GzipFile(filename=str(HERE/(world+'.json.gz')),mode='wb',mtime=0) as f:f.write(json.dumps(out,separators=(',',':')).encode())
