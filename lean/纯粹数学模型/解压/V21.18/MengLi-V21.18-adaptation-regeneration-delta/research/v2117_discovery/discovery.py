"""Bounded generated public relation grammar, historical byte Port and GDN."""
import sys,json,gzip,hashlib,itertools
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent
sys.path.insert(0,str(ROOT/'research/v2116_generation'))
import generation as V
O,P,G,M,torch=V.O,V.P,V.G,V.M,V.torch
W=tuple(O.P); B=np.array(O.BASES); WINDOW=10; NOISE=.08; WALLET=24; PROBE=5; WRITE=1; PLAN=1; SEARCH=1; SWITCH=1
MODES=('prior','x','xor','atomic','native','table','oracle'); WORLDS=('x','xor','switch','iid')
CANDIDATES=tuple(sorted({a^b for a,b in itertools.product((0,1,2),repeat=2)}-{0}))
assert CANDIDATES==(1,2,3)
def features(x,y,c):
 return tuple((a if c&1 else 0)^(b if c&2 else 0) for a,b in zip(x,y))
def schedule(seed,T,world):
 rng=np.random.default_rng(seed+211700);base=O.BASES[int(rng.integers(len(B)))];
 for t in range(T):
  x=tuple(map(int,rng.permutation([1,2,3])));shift=int(rng.choice([1,2]));y=x[shift:]+x[:shift];fresh=O.BASES[int(rng.integers(len(B)))];c=1 if world=='x' or world=='switch' and t<T//2 else 3 if world in ('xor','switch') else 0
  actual=tuple((base if c else fresh)[z-1] for z in features(x,y,c or 1));target=int(rng.choice(actual));tie=tuple(map(int,rng.permutation(W)));yield x,y,actual,target,tie,c

def likelihood(history,candidates):
 # Joint likelihood of public target and actual receipts under a persistent
 # mapping with per-task iid contamination; actions conditioned on history.
 weights={};logev=[0.]
 for c in candidates:
  logw=np.zeros(len(B))
  for x,y,g,obs in history:
   f=features(x,y,c);matches=np.any(B==g,axis=1)
   for i,value in obs:matches &= B[:,f[i]-1]==value
   iid=matches.mean();assert iid>0
   logw+=np.log(NOISE+(1-NOISE)*matches/iid)
  top=logw.max();scaled=np.exp(logw-top);weights[c]=scaled/scaled.sum();logev.append(float(top+np.log(scaled.mean())))
 logev=np.array(logev);p=np.exp(logev-logev.max());p/=p.sum();return p,weights

class Body(V.Body):
 def __init__(self,seed):super().__init__('shared',seed);self.c=1;self.f=(1,2,3)
 def rel(self,a):return P.relation((a[0],W[self.f[W.index(a[1])]-1]),self.c,-1,(0,0))
def run(world,mode,seed,T):
 b=Body(seed);port=O.Port();history=[];prev=0;rows=[]
 for t,(x,y,actual,g,tie,truth) in enumerate(schedule(seed,T,world)):
  adaptive=mode in ('atomic','native','table');cs=(1,2) if mode=='atomic' else CANDIDATES
  posterior,weights=likelihood(history,cs) if adaptive else (np.array([]),{})
  if adaptive:
   idx=int(np.argmax(posterior));c=cs[idx-1] if idx and posterior[idx]>=.60 else 0
  else:c={'prior':0,'x':1,'xor':3,'oracle':truth}.get(mode,0)
  fee=PLAN+SEARCH*adaptive+SWITCH*(adaptive and c!=prev);prev=c
  b.scope(t,t);b.c=c or 1;b.f=features(x,y,b.c);b.metric_for_probes();S=b.S.numpy()[0].copy();native_scores=V.scores(b,S,g)
  if not c:scores=np.zeros(3)
  elif mode=='table':scores=np.array([weights[c][B[:,j-1]==g].sum() for j in b.f])
  else:scores=native_scores
  order=V.order(scores,tie);ids={w:100+3*t+i for i,w in enumerate(W)};port.ids={v:k for k,v in ids.items()};port.open(actual,0,t);events=[];wallet=WALLET-fee;obs=[]
  write=bool(c and mode!='table');store=adaptive or write
  for w in order:
   cost=PROBE+WRITE*store;wallet-=cost;assert wallet>=1
   req,reply,ok,ans,err=b.accept(port,('plate',w),ids,write);assert ok
   obs.append((W.index(w),ans));events.append(dict(w=w,req=req.hex(),reply=reply.hex(),y=ans,cost=cost,err=err))
   if ans==g:break
  assert obs[-1][1]==g
  if adaptive:history=(history+[(x,y,g,obs)])[-WINDOW:]
  rows.append(dict(t=t,x=x,y=y,target=g,actual=actual,truth=truth,c=c,posterior=posterior.tolist(),order=order,scores=scores.tolist(),fee=fee,wallet=wallet,events=events,state=hashlib.sha256(b.S.numpy().tobytes()).hexdigest(),write=write))
 return dict(world=world,mode=mode,seed=seed,T=T),rows

def summary(out):
 result={}
 for world in WORLDS:
  result[world]={}
  for mode in MODES:
   runs=[rs for s,rs in out if s['world']==world and s['mode']==mode];rs=sum(runs,[]);late=[r for r in rs if r['t']>=runs[0][-1]['t']*.75];mean=lambda xs,f:float(np.mean([f(r) for r in xs]));cost=lambda r:WALLET-r['wallet'];result[world][mode]=dict(probes=mean(rs,lambda r:len(r['events'])),cost=mean(rs,cost),late_probes=mean(late,lambda r:len(r['events'])),late_correct_interface=mean(late,lambda r:r['c']==r['truth']),interface=mean(rs,lambda r:r['c']==r['truth']),switches=sum(sum(a['c']!=b['c'] for a,b in zip(run,run[1:])) for run in runs),per_seed_cost=[mean(run,cost) for run in runs])
 return result
if __name__=='__main__':
 torch.set_num_threads(1);n=int(sys.argv[1]) if len(sys.argv)>1 else 8;T=int(sys.argv[2]) if len(sys.argv)>2 else 48;out=[]
 for world in WORLDS:
  for mode in MODES:
   for seed in range(n):out.append(run(world,mode,seed,T))
   print(world,mode,flush=True)
 with gzip.GzipFile(filename=str(HERE/'flows.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(out,separators=(',',':')).encode())
 (HERE/'summary.json').write_text(json.dumps(summary(out),indent=2))
