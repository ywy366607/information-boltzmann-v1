"""Paid higher-order re-opening. Reuses higher.JointBody and immutable Issue/Edit.
Training history is public and bounded; score only forecasts issued after proposal.
The shadow is a real alternate computation on the same receipts, not new evidence.
"""
from higher import *
import copy,collections
from birth import filter_block,unknown
RATE=.001 # explicitly a proxy, from GOB-8; per vector transport or equivalent
RHO=.15
WORDS_OPEN=tuple(sorted(set(POOL)|{w for n in (1,2,3,4) for w in itertools.product(range(2),repeat=n)}))
MODES=('linked','cut','always','shadow_word','shadow_both')
WORLDS=('valid','mismatch','outside_word','outside')

# Generalize GOB-3 fit_new to last action, without changing its EM rule.
def fit_last(K,initial,b,a,e,iters=3):
 L=initial.copy();r=len(b);n=len(a);F=np.empty((n+1,r));sc=np.empty(n)
 for _ in range(iters):
  Q=np.concatenate([K,L[None]],axis=0);F[0]=b
  for t,(u,v) in enumerate(zip(a,e)):
   x=F[t]@Q[u,v];sc[t]=x.sum();F[t+1]=x/sc[t]
  back=np.ones(r);cnt=np.ones_like(L)*.05
  for t in range(n-1,-1,-1):
   u,v=a[t],e[t];M=Q[u,v];bwd=back/sc[t]
   if u==len(K):cnt[v]+=M*np.outer(F[t],bwd)
   back=M@bwd
  L=cnt/cnt.sum(axis=(0,2),keepdims=True)
 return L,2*n*iters

class BlockEdit(Edit):
 """C is unchanged; store only the conditional block, not all zero cross-C entries."""
 def apply(self,b):return np.einsum('cij,ciz->cjz',self.T,b.reshape(8,self.T.shape[1],-1)).reshape(-1,b.shape[-1])
 def dense(self):
  n,m=self.T.shape[1:];out=np.zeros((8*n,8*m))
  for i,T in enumerate(self.T):out[i*n:(i+1)*n,i*m:(i+1)*m]=T
  return np.kron(out,np.eye(self.before[0].A.shape[-1]))

class ReopenBody(JointBody):
 def advance(self,b,row):
  if isinstance(row,Edit):self.work+=row.T.size/self.r
  return super().advance(b,row)
 def birth_closure(self):
  T=super().birth_closure();self.work+=T.size/self.r;return T
 def fork(self):
  s=copy.copy(self);s.rows=self.rows.copy();s.b=self.b.copy();s.base=self.base.copy();s.arena=copy.copy(self.arena);s.arena.nodes=self.arena.nodes.copy();return s
 def group(self):return self.b.reshape(8,-1,self.r)
 def expand(self,nodes,rho=RHO):
  # Keep all six original linked templates per C; replace at most two escape slots.
  # Any retired escape mass moves to the new escape pool, preserving C,z exactly.
  n=self.nD;k=len(nodes);m=6+k;old=self.models;after=[];T=np.zeros((8,n,m))
  for i,c in enumerate(CWORDS):
   for j in range(6):after.append(old[i*n+j])
   for j,d in enumerate(nodes):after.append(Generated(10000+100*self.version+i*m+6+j,self.arena.get(c),d,self.arena.K[0],self.arena.K[1],self.atoms))
   for j in range(n):
    if j<6:T[i,j,j]=1-rho
    T[i,j,6:m]=(rho if j<6 else 1)/k
  T.flags.writeable=False;row=BlockEdit(old,tuple(after),T);b=self.b;new=self.advance(b,row)
  assert abs(new.reshape(8,m,self.r).sum(1)-b.reshape(8,n,self.r).sum(1)).max()<1e-13
  self.nD=m;self.models=tuple(after);self.b=new;self.version+=1
  if self.rows:self.rows.append(row)
  else:self.base=new.copy()
  self.observe_peak();return T
 def propose(self,records,both):
  # No hidden world labels, no use of unsettled marks. Fixed bounded public window.
  c=CWORDS[int(self.cprob().argmax())];K=np.stack([*self.arena.K,compose(np.stack(self.arena.K),c)]);a,e=np.array(records,dtype=int).T;b=np.ones(self.r)/self.r
  # Fit at a fixed approximate window entry (uniform), not an exact historical posterior.
  scores=[];work=0
  for w in WORDS_OPEN:
   # do not cache trial-only expressions; compile work counted in dense matvec equivalents
   L=compose(np.stack(self.arena.K),w);work+=2*self.r*len(w)+len(a)
   s,_=filter_block(np.concatenate([K,L[None]],axis=0),b,a,e);scores.append(s)
  # Avoid re-proposing a word already represented by the most probable C's linked closures.
  excluded={f.apply(c) for f in CLOSURES};w=min((w for w in WORDS_OPEN if w not in excluded),key=lambda w:(scores[WORDS_OPEN.index(w)],w));nodes=[self.arena.get(w)]
  if both:
   L,steps=fit_last(K,unknown(K[:2]),b,a,e);work+=steps;L=frozen(L);U=L.sum(0);U.flags.writeable=False;nodes.append(Node(('scratch',self.version),L,U))
  self.expand(nodes);return dict(word=list(w),C=list(c),work=work,train_n=len(a),train_D=int(sum(a==3)),scratch=nodes[-1].L.tolist() if both else None)

# Matched environment, not available to body. Same base worlds as GOB-9, plus short-word escape.
def setup(train,seed,world):
 K=load(train);rng=np.random.default_rng(seed);i=int(rng.integers(8));f=int(rng.integers(len(CLOSURES)));c=CWORDS[i];d=CLOSURES[f].apply(c)
 if world=='mismatch':d=POOL[next(w for w in rng.permutation(len(POOL)) if POOL[w] not in [x.apply(c) for x in CLOSURES])]
 if world=='outside_word':d=(0,1)
 Q=np.stack([*K,compose(K,c),world_new(K,seed) if world=='outside' else compose(K,d)]);return K,Q,c,d,rng

def run(train,seed,world,mode,T=384):
 K,Q,c,d,rng=setup(train,seed,world);z=int(rng.integers(8));q=np.ones(8)/8;u=rng.random((T,2));acts=rng.integers(4,size=T);targets=rng.integers(2,size=T);delay=rng.integers(1,4,size=T)
 body=ReopenBody(K,'cut' if mode=='cut' else 'linked');shadow=None;trial=None;pending=[];history=collections.deque(maxlen=64);arrived={};front=0;hits=0;fee=0;errors=[];ll=[];trials=[];rows=[];budget=60.;proposal_work=0;work=0;compile_work=0;peak=0;max_models=0;reg=[];start=time.process_time();rejects=0;commits=0
 def counts(b):return b.work+b.plan_work,b.arena.work
 def charge(fn,b):
  nonlocal work,compile_work
  x,y=counts(b);v=fn();xx,yy=counts(b);work+=xx-x;compile_work+=yy-y;return v
 def commit(tk,e):
  nonlocal front,commits,rejects
  assert charge(lambda:body.settle(tk,e),body);commits+=1;assert not body.settle(tk,e);rejects+=1
  if shadow is not None:
   # same slot/action, shadow version differs after structural edit
   stk=next(x.ticket for x in shadow.rows if isinstance(x,Issue) and x.ticket.slot==tk.slot)
   assert charge(lambda:shadow.settle(stk,e),shadow)
   if tk.slot in trial['forecasts']:
    a,p,s=trial['forecasts'].pop(tk.slot);trial['n']+=1
    trial['gain']+=math.log(s[e])-math.log(p[e]);trial['D']+=int(a==3)
  # public history uses only fully settled chronological prefix
  arrived[tk.slot]=(tk.action,e)
  while front in arrived:history.append(arrived.pop(front));front+=1
 def finish(t):
  nonlocal body,shadow,trial
  # Per-receipt prospective log-score comparison. Not a Bellman utility certificate.
  accept=trial['gain']>2.0 and trial['D']>=4
  rec={k:v for k,v in trial.items() if k!='forecasts'};rec.update(end=t,accept=bool(accept),outstanding=len(trial['forecasts']));trials.append(rec)
  if accept:body=shadow
  shadow=None;trial=None
 def act(a,t,k,immediate):
  nonlocal z,q,fee
  p=charge(lambda:body.forecast(a),body);s=charge(lambda:shadow.forecast(a),shadow) if shadow is not None else None
  truth=np.array([(q@Q[a,e]).sum() for e in (0,1)]);e,z=divmod(min(15,int(np.searchsorted(np.cumsum(Q[a,:,z,:].reshape(-1)),u[t,k]))),8);q=norm(q@Q[a,e]);tk=charge(lambda:body.issue(a),body)
  if shadow is not None:
   stk=charge(lambda:shadow.issue(a),shadow);assert stk.slot==tk.slot;trial['forecasts'][tk.slot]=(a,p,s)
  ll.append(-math.log(p[e]));fee+=COST[a]
  if a==3 and t<2*T//3:errors.append(float(abs(p-truth).sum()/2))
  if immediate:commit(tk,e)
  else:pending.append((t+int(delay[t]),tk,e))
  return dict(a=int(a),e=e,slot=tk.slot,p=p.tolist(),s=None if s is None else s.tolist(),truth=truth.tolist(),immediate=immediate)
 def due(t):
  out=[]
  for x in sorted([x for x in pending if x[0]<=t],key=lambda x:(x[0],-x[1].slot)):
   _,tk,e=x
   # acceptance may change version; identity of actual event is the common slot+action.
   tk=next(r.ticket for r in body.rows if isinstance(r,Issue) and r.ticket.slot==tk.slot)
   commit(tk,e);pending.remove(x);out.append((tk.slot,e))
  return out
 for t in range(T):
  settled=due(t);ed=None
  if t==T//6:charge(body.birth_closure,body)
  if shadow is not None and t==trial['start']+48:finish(t)
  if mode in ('always','shadow_word','shadow_both') and t in range(T//3,T-48,64):
   assert shadow is None;assert len(history)==64
   candidate=body.fork();prop=charge(lambda:candidate.propose(list(history),mode!='shadow_word'),candidate);proposal_work+=prop['work'];ed=dict(t=t,**prop)
   if mode=='always':body=candidate;trials.append(dict(start=t,end=t,accept=True,n=0,gain=None,D=0,proposal=prop))
   else:shadow=candidate;trial=dict(start=t,n=0,gain=0.,D=0,proposal=prop,forecasts={})
  ev=[];prog=None
  if t<2*T//3:ev.append(act(int(acts[t]%(3 if t<T//6 else 4)),t,0,False))
  else:
   target=int(targets[t]);best,_,_=charge(lambda:body.plan(target,budget,True),body);_,p,a0,a1=best;prog=best
   if p is not None:
    budget-=COST[p];ev.append(act(p,t,0,True));a=a0 if ev[-1]['e']==0 else a1
   else:a=a0
   tv=np.array([REWARD*(q@Q[x,target]).sum()-COST[x] for x in range(4)]);reg.append(float(tv.max()-tv[a]));ev.append(act(a,t,1,False));hits+=ev[-1]['e']==target
  rows.append(dict(t=t,settled=settled,events=ev,target=int(targets[t]),program=prog,proposal=ed));max_models=max(max_models,len(body.models)+(len(shadow.models) if shadow else 0));peak=max(peak,body.peak_bytes+(shadow.peak_bytes if shadow else 0))
 tail=due(T+5);assert shadow is None and not pending and not body.rows and front==commits==len(ll)
 net=REWARD*hits-sum(COST[e['a']] for row in rows[2*T//3:] for e in row['events'])
 return dict(train=train,seed=seed,world=world,mode=mode,T=T,c=list(c),d=list(d),rows=rows,tail=tail,trials=trials,final=body.b.tolist(),Dtv=float(np.mean(errors)),nll=float(np.mean(ll)),late_nll=float(np.mean(ll[-T//3:])),net=net,net_paid=net-RATE*(work+compile_work+proposal_work),regret=float(np.mean(reg)),hits=hits,work=work,compile_work=compile_work,proposal_work=proposal_work,max_models=max_models,peak_bytes_proxy=peak,commits=commits,rejects=rejects,cpu=time.process_time()-start)

if __name__=='__main__':
 world=sys.argv[1];n=int(sys.argv[2]);out=[]
 for train in (11,22,33):
  for k in range(n):
   for mode in MODES:
    x=run(train,102000+100*k+train,world,mode);out.append(x);print(world,train,k,mode,round(x['Dtv'],5),x['net'],round(x['net_paid'],1),[r['accept'] for r in x['trials']],flush=True)
 with gzip.GzipFile(filename=str(HERE/(world+'.json.gz')),mode='wb',mtime=0) as f:f.write(json.dumps(out,separators=(',',':')).encode())
