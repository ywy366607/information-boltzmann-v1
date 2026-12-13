"""V21.16 narrow generation-credit witness. Real historical Port and native GDN.
Public descriptors are a candidate transfer interface, never certification.
Fresh context, unique target, deterministic paid calibrations, bounded three probes.
"""
import sys, json, gzip, math, hashlib, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent.parent
sys.path.insert(0,str(ROOT/'research/v2115_postuse'))
import postuse as M
O,R,P,G,H,D,torch=M.O,M.R,M.P,M.G,M.H,M.D,M.torch
MODES=('prior','local','shared','shuffle','nll','rank','gate','economy')
WALLET=20; RES=1; PROBE=5; WRITE=1; POLICY=1; TEMP=.12; META=2.; GATE_RATE=.9
PRIMITIVES=tuple(O.P)

def sigmoid(x):return 1/(1+math.exp(-float(x)))
def schedule(seed,T):
 rng=np.random.default_rng(seed+211600); basis=O.BASES[int(rng.integers(len(O.BASES)))]; groups=np.tile([0,1],(T+1)//2)[:T];rng.shuffle(groups)
 for t,group in enumerate(groups):
  descriptors=tuple(int(x) for x in rng.permutation(PRIMITIVES)); shuffled=tuple(int(x) for x in rng.permutation(PRIMITIVES)); fresh=O.BASES[int(rng.integers(len(O.BASES)))]; canonical=basis if group==0 else fresh
  actual=tuple(canonical[PRIMITIVES.index(x)] for x in descriptors);target=int(rng.choice(actual));tie=tuple(int(x) for x in rng.permutation(PRIMITIVES));u=float(rng.random());yield int(group),descriptors,shuffled,actual,target,tie,u

class Body(M.Medium):
 def __init__(self,mode,seed):
  super().__init__('prior' if mode=='prior' else 'learn' if mode=='nll' else 'fixed',seed);self.mode2=mode;self.meta_gate=np.zeros(2);self.origin_task={};self.rank_updates=0;self.group=0;self.desc=PRIMITIVES
 def enter(self,t,group,desc):
  self.scope(t,t);self.group=group;self.desc=desc
 def rel(self,a):
  w=a[1];key=w if self.mode2=='local' else self.desc[PRIMITIVES.index(w)];ep=self.ep+100 if self.mode2=='local' else self.group
  return P.relation((a[0],key),ep,-1,(0,0))
 def metric_for_probes(self):
  qs=[P.keys(self.rel(('plate',w))) for w in PRIMITIVES];W=G.ETA*sum(np.einsum('hi,hj->hij',q,q) for q in qs)/len(qs);self.set_metric(W)
 def accept(self,port,a,ids,write=True):
  self.metric_for_probes();p=self.forecast(a);ticket=self.issue(a,ids,p);req=ticket[4];reply=port.execute(req,1.,0.);self.origin_task[ticket[0]]=self.t
  if write:
   _,ok,y,err=self.commit(ticket,req,reply)
  else:
   assert self.pending==ticket and ticket[2]==self.version and ticket[4]==req
   _,ok,y=O.decode(reply,req);err=0.;self.pending=None;self.step+=1;self.queue=[x for x in self.queue if ticket[0]-x['id']<M.LAG]
  self.version+=1;self.origin_task={x['id']:self.origin_task[x['id']] for x in self.queue};return req,reply,ok,y,err

def scores(b,S,g):
 return np.array([b.forecast(('plate',w),(S,()))[g] for w in PRIMITIVES])
def order(scores_,tie):
 return tuple(sorted(PRIMITIVES,key=lambda w:(-round(float(scores_[PRIMITIVES.index(w)]),12),tie.index(w))))
def rank_loss_grad(b,S,g,correct):
 ps=[];grads=[]
 for w in PRIMITIVES:
  q=P.keys(b.rel(('plate',w)));z=R.base(('plate',w))+np.mean(np.einsum('hij,hj->hi',S,q),axis=0);p=np.maximum(z,1e-4);den=p.sum();ps.append(p[g]/den);grad=(np.eye(D)[g]/den-p[g]/den**2)*(z>1e-4);grads.append(np.einsum('i,hj->hij',grad,q)/H)
 i=PRIMITIVES.index(correct);loss=1.;grad=np.zeros_like(S)
 for j in range(len(ps)):
  if j==i:continue
  s=sigmoid((ps[j]-ps[i])/TEMP);loss+=s;grad+=s*(1-s)/TEMP*(grads[j]-grads[i])
 return loss,grad

def run(mode,seed,T=80):
 b=Body(mode,seed);port=O.Port();rows=[];maxerr=0.
 for t,(group,desc,shuf,actual,target,tie,u) in enumerate(schedule(seed,T)):
  # Epoch and fresh identities are public. Physical semantics only enter port.
  ids={w:100+3*t+i for i,w in enumerate(PRIMITIVES)};port.ids={v:k for k,v in ids.items()};port.open(actual,0,t);b.enter(t,group,shuf if mode=='shuffle' else desc);b.metric_for_probes();S=b.S.numpy()[0].copy();entry=[(x['id'],b.origin_task[x['id']],x['E'].copy(),x['J'].copy()) for x in b.queue];p=scores(b,S,target);ranked=order(p,tie)
  sig=sigmoid(b.meta_gate[group]);prob=.1+.8*sig if mode in ('gate','economy') else 0. if mode=='prior' else 1.;use=u<prob;chosen=ranked if use else tie
  wallet=WALLET-POLICY;events=[];correct=None;write=mode!='prior' and (mode!='economy' or use)
  for w in chosen:
   fee=PROBE+WRITE*write;assert wallet-fee>=RES;wallet-=fee;req,reply,ok,y,err=b.accept(port,('plate',w),ids,write);maxerr=max(maxerr,err);events.append(dict(w=w,request=req.hex(),reply=reply.hex(),y=y,fee=fee,wallet=wallet));assert ok
   if y==target:correct=w;break
  assert correct is not None and O.mask(actual,correct)==target
  n=len(events);old=b.theta.copy();oldgate=b.meta_gate.copy();credits=[];loss,grad=rank_loss_grad(b,S,target,correct);g=np.zeros(2)
  for rid,origin,E,J in entry:
   assert origin<t
   alt=order(scores(b,S-E,target),tie);cr=alt.index(correct)-ranked.index(correct);dj=np.einsum('hij,phij->p',grad,J);g+=dj
   credits.append(dict(origin=rid,task=origin,rank_delta=cr,gradient=dj.tolist()))
  if mode=='rank' and entry:
   b.theta=np.clip(old-META*np.clip(g/len(entry),-.25,.25),-M.CLIP,M.CLIP);b.rank_updates+=1
  if mode in ('gate','economy'):
   # Actual paid probe count, randomized policy; score-function derivative.
   # Conditional uniform expected count is 2 for three uniquely matching objects.
   dp=.8*sig*(1-sig);residual=n-2 if mode=='gate' else (WALLET-wallet-POLICY)/PROBE-2;gg=residual*(int(use)-prob)*dp/(prob*(1-prob));b.meta_gate[group]=np.clip(b.meta_gate[group]-GATE_RATE*gg,-4,4)
  # Prior has no edits; no historical certificate is accepted in a new context.
  rows.append(dict(t=t,group=group,descriptors=desc,shuffled=shuf,actual=actual,target=target,tie=tie,u=u,ids=ids,scores=p.tolist(),ranked=ranked,chosen=chosen,prob=prob,use=use,write=write,correct=correct,events=events,n=n,wallet=wallet,rank_loss=loss,credits=credits,theta_before=old.tolist(),theta_after=b.theta.tolist(),gate_before=oldgate.tolist(),gate_after=b.meta_gate.tolist(),state_hash=hashlib.sha256(b.S.numpy().tobytes()).hexdigest()))
 return dict(mode=mode,seed=seed,T=T,maxerr=maxerr,rank_updates=b.rank_updates,meta_steps=b.meta_steps,theta=b.theta.tolist(),gate=b.meta_gate.tolist(),max_pending=b.max_pending),rows

def summary(out):
 ans={}
 for mode in MODES:
  ans[mode]={}
  for group in (0,1):
   flows=[(s,[r for r in rs if r['group']==group]) for s,rs in out if s['mode']==mode];rs=[r for _,xs in flows for r in xs];late=[r for r in rs if r['t']>=flows[0][0]['T']//2]
   mean=lambda xs,key:float(np.mean([key(r) for r in xs])); per_seed=[mean(xs,lambda r:r['n']) for _,xs in flows]
   ans[mode][str(group)]=dict(tasks=len(rs),probes=mean(rs,lambda r:r['n']),late_probes=mean(late,lambda r:r['n']),first_hit=mean(rs,lambda r:r['n']==1),cost=mean(rs,lambda r:WALLET-r['wallet']),gate_late=mean(late,lambda r:r['prob']),per_seed=per_seed,rank_credit=sum(c['rank_delta'] for r in rs for c in r['credits']),credit_count=sum(len(r['credits']) for r in rs))
   if mode in ('gate','economy'):
    # Horvitz-Thompson conditional policy-arm difference in actual paid probes.
    vals=[(1-r['use'])*r['n']/(1-r['prob'])-r['use']*r['n']/r['prob'] for r in rs];ans[mode][str(group)]['ipw_saved']=float(np.mean(vals));ans[mode][str(group)]['ipw_cost_saved']=float(np.mean([(1-r['use'])*(WALLET-r['wallet']-POLICY)/(1-r['prob'])-r['use']*(WALLET-r['wallet']-POLICY)/r['prob'] for r in rs]));ans[mode][str(group)]['late_cost']=mean(late,lambda r:WALLET-r['wallet'])
 return ans
if __name__=='__main__':
 torch.set_num_threads(1);n=int(sys.argv[1]) if len(sys.argv)>1 else 16;T=int(sys.argv[2]) if len(sys.argv)>2 else 80;out=[];start=time.process_time()
 for mode in MODES:
  for seed in range(n):out.append(run(mode,seed,T))
  print(mode,'finished',round(time.process_time()-start,2),flush=True)
 with gzip.GzipFile(filename=str(HERE/'flows.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(out,separators=(',',':')).encode())
 (HERE/'summary.json').write_text(json.dumps(summary(out),indent=2));print(json.dumps(summary(out),indent=2))
