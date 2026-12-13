"""Unlabelled switching-world witness, historical V21.17 Body and byte port."""
import sys,json,gzip,hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent
sys.path.insert(0,str(ROOT/'research/v2117_discovery'))
import discovery as D
V,O,torch=D.V,D.O,D.torch
B=D.B;W=D.W;N=len(B);CS=(1,2,3,4);HAZARD=.065;MIX=(0.,.965,.965,.965,.65)
CAP=28;GRANT=20;RES=1;PROBE=5;WRITE=1;PLAN=1;SEARCH=1;SWITCH=1
MODES=('prior','fixed_x','native','reset','posterior','oracle');PHASES=('x','iid','xor','biased','return_x','iid2')
PRIOR=np.r_[.25,np.repeat(.75/(4*N),4*N)];GROUP=np.r_[0,np.repeat(CS,N)]
def ftrs(x,y,c):return (1,2,3) if c==4 else D.features(x,y,c or 1)
@lru_cache(maxsize=64)
def maps(x,y):return tuple(B[:,np.asarray(ftrs(x,y,c))-1] for c in CS)
def schedule(seed,variant="main"):
 rng=np.random.default_rng(seed+211800);base=O.BASES[int(rng.integers(N))];base2=O.BASES[int(rng.integers(N))];bias=O.BASES[int(rng.integers(N))];t=0
 phases=PHASES if variant=='main' else tuple(rng.permutation(PHASES))
 # Preserve the meaning of return_x as a repeated, not first, encounter.
 if variant!='main' and phases.index('return_x')<phases.index('x'):
  phases=tuple('x' if z=='return_x' else 'return_x' if z=='x' else z for z in phases)
 actual_mix=MIX if variant=='main' else (0.,.85,.85,.85,.35)
 for phase in phases:
  length=int(rng.integers(32,49));c={'x':1,'return_x':1,'xor':3,'biased':4}.get(phase,0);b=base if c==1 else base2 if c==3 else bias
  for k in range(length):
   x=tuple(map(int,rng.permutation([1,2,3])));shift=int(rng.choice([1,2]));y=x[shift:]+x[:shift];fresh=O.BASES[int(rng.integers(N))];use=bool(rng.random()<actual_mix[c]);actual=tuple((b if use else fresh)[i-1] for i in ftrs(x,y,c));g=int(rng.choice(actual));tie=tuple(map(int,rng.permutation(W)));yield dict(t=t,phase=phase,k=k,length=length,c=c,base=b,x=x,y=y,actual=actual,g=g,tie=tie);t+=1

def factors(x,y,g,obs=()):
 # Joint likelihood; common 1/3 target sampling factor cancels.
 z=np.any(B==g,axis=1)
 for i,v in obs:z &= B[:,i]==v
 iid=z.mean();assert iid>0
 parts=[np.array([iid])]
 for c,A in zip(CS,maps(x,y)):
  z=np.any(A==g,axis=1)
  for i,v in obs:z &= A[:,i]==v
  parts.append(MIX[c]*z+(1-MIX[c])*iid)
 return np.concatenate(parts)
def normalize(a):
 s=a.sum();assert s>0;return a/s
def predictive(pred,x,y,g):
 den=pred@factors(x,y,g);p=np.array([pred@factors(x,y,g,((i,g),))/den for i in range(3)]);assert abs(p.sum()-1)<1e-12;return p
def belief_step(p,x,y,g):
 pred=(1-HAZARD)*p+HAZARD*PRIOR;post=normalize(pred*factors(x,y,g));mass=np.bincount(GROUP,weights=post,minlength=5);return pred,mass,predictive(pred,x,y,g)
def select(mass,scores):
 c=int(np.argmax(mass));expected=float(np.sort(scores)[::-1]@np.arange(1,4));return c if c and mass[c]>=.5 and 2-expected>=.15 else 0

def run(mode,seed,variant="main"):
 b=D.Body(seed);port=O.Port();belief=PRIOR.copy();wallet=CAP;prev=0;rows=[];resets=0
 for row in schedule(seed,variant):
  t,x,y,g,tie=[row[k] for k in ('t','x','y','g','tie')];opening=min(CAP,wallet+GRANT);wallet=opening;adaptive=mode in ('native','reset','posterior');pred,mass,model_scores=belief_step(belief,x,y,g) if adaptive else (None,None,None)
  c=select(mass,model_scores) if adaptive else 1 if mode=='fixed_x' else row['c'] if mode=='oracle' else 0
  fee=PLAN+SEARCH*adaptive+SWITCH*(adaptive and c!=prev);wallet-=fee
  if mode=='reset' and c!=prev:
   b.S.zero_();b.queue=[];b.origin_task={};resets+=1
  prev=c;b.scope(t,t);b.c=c or 1;b.f=ftrs(x,y,b.c);b.metric_for_probes();oldhash=hashlib.sha256(b.S.numpy().tobytes()).hexdigest()
  if mode=='posterior':scores=model_scores if c else np.ones(3)/3
  elif mode=='oracle':
   p=PRIOR*0;p[0 if c==0 else 1+(c-1)*N+O.BASES.index(row['base'])]=1;scores=predictive(p,x,y,g)
  elif c:scores=V.scores(b,b.S.numpy()[0],g)
  else:scores=np.ones(3)/3
  order=V.order(scores,tie);write=bool(c and mode in ('native','reset','fixed_x') and wallet>=RES+3*(PROBE+WRITE));assert wallet>=RES+3*PROBE
  ids={w:100+3*t+i for i,w in enumerate(W)};port.ids={v:k for k,v in ids.items()};port.open(row['actual'],0,t);events=[];obs=[]
  for w in order:
   cost=PROBE+WRITE*write;wallet-=cost;assert wallet>=RES
   req,reply,ok,y0,err=b.accept(port,('plate',w),ids,write);assert ok
   obs.append((W.index(w),y0));events.append(dict(w=w,req=req.hex(),reply=reply.hex(),y=y0,cost=cost,err=err))
   if y0==g:break
  assert obs[-1][1]==g
  if adaptive:belief=normalize(pred*factors(x,y,g,obs))
  rows.append(dict(**row,selected=c,mass=None if mass is None else mass.tolist(),model_scores=None if model_scores is None else model_scores.tolist(),scores=scores.tolist(),order=order,opening=opening,fee=fee,wallet=wallet,write=write,events=events,entry=oldhash,state=hashlib.sha256(b.S.numpy().tobytes()).hexdigest()))
 return dict(mode=mode,seed=seed,T=len(rows),resets=resets),rows

def summarize(out):
 ans={}
 for mode in MODES:
  runs=[rs for s,rs in out if s['mode']==mode];ans[mode]={}
  for phase in ('all',)+PHASES:
   rs=[r for run in runs for r in run if phase=='all' or r['phase']==phase];late=[r for r in rs if r['k']>=r['length']//2];early=[r for r in rs if r['k']<8]
   avg=lambda xs,f:float(np.mean([f(r) for r in xs]));cost=lambda r:r['opening']-r['wallet'];npb=lambda r:len(r['events'])
   ans[mode][phase]=dict(tasks=len(rs),cost=avg(rs,cost),probes=avg(rs,npb),late_cost=avg(late,cost),late_probes=avg(late,npb),early_probes=avg(early,npb),write=avg(rs,lambda r:r['write']),late_select=avg(late,lambda r:r['selected']==r['c']),min_wallet=min(r['wallet'] for r in rs),per_seed_cost=[avg([r for r in run if phase=='all' or r['phase']==phase],cost) for run in runs])
 return ans
if __name__=='__main__':
 torch.set_num_threads(1);n=int(sys.argv[1]) if len(sys.argv)>1 else 12;out=[]
 for mode in MODES:
  for seed in range(n):out.append(run(mode,seed))
  print(mode,flush=True)
 with gzip.GzipFile(filename=str(HERE/'flows.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(out,separators=(',',':')).encode())
 (HERE/'summary.json').write_text(json.dumps(summarize(out),indent=2))
