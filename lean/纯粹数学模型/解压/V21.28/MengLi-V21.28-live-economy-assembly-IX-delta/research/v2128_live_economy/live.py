"""V21.28: one metered wallet on historical live probability/Jet/credit carrier.
All prices are declared integer proxy ticks, not hardware energy. No hidden phase in policy.
"""
from pathlib import Path
import sys,json,gzip,math,hashlib
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent.parent
sys.path.insert(0,str(HERE.parent/'v2125_catalytic_assembly'))
from catalytic import instance,Compiler
C=instance(); A=C.A; U=C.U
UNIT=1000; CAP=A.CAP*UNIT; RES=A.RES*UNIT; PROBE=A.PROBE*UNIT
# Same work categories as V21.25/26, scaled/rounded to integer currency.
PRICE={'decodes':25,'lookups':3,'birth_blocks':6,'evictions':3,'resident_block_calls':1,'stacks':13}
BOUND=200 # 4 decodes/looks/births/evictions, cap32, stack: <=193
LEASE=8; DECIDE=100; RELEASE=3
# joint menu: compiler, model-driven order, meta-level (0/1/2)
ARMS=(('cold',True,0),('whole',True,0),('shared',True,0),('shared',True,1),('shared',True,2),('shared',False,0))
MODES=('cold','whole','shared','update','credit','blind','joint')
class Wallet:
 def __init__(self,grant,cap=28):self.cap=cap*UNIT;self.r=self.cap;self.grant=grant*UNIT;self.log=[]
 def open(self):self.r=min(self.cap,self.r+self.grant);self.log=[];return self.r
 def can(self,fee,reserve=0):return self.r-fee>=RES+reserve
 def pay(self,kind,fee,**data):
    if fee<0 or not self.can(fee):raise ValueError('unaffordable '+kind)
    self.r-=fee;self.log.append([kind,int(fee),data])
class Meter:
 def __init__(self,w):self.w=w;self.compiler=Compiler('cold',diagnostic=False);self.tot=Counter()
 def set_mode(self,mode):
    if mode!=self.compiler.mode:
        self.w.pay('release',RELEASE*self.compiler.size(),old=self.compiler.mode,new=mode,blocks=self.compiler.size());self.compiler=Compiler(mode,diagnostic=False)
 def jet(self,f,theta):
    if not self.w.can(BOUND):raise ValueError('unfunded factor')
    old=self.compiler.work.copy();out=self.compiler.jet(f,theta);d={k:int(self.compiler.work[k]-old[k]) for k in PRICE if k!='stacks'}
    d['stacks']=int(self.compiler.mode=='shared') # cold/whole unpack contiguous, shared np.stack
    fee=sum(PRICE[k]*v for k,v in d.items());assert 0<=fee<=BOUND,(fee,d)
    self.w.pay('factor',fee,work=d,mode=self.compiler.mode);self.tot.update(d);return out
class Lease:
 def __init__(self,seed):self.rng=np.random.default_rng(seed+212800);self.n=np.zeros((5,len(ARMS)),int);self.mean=np.zeros_like(self.n,dtype=float);self.arm=0;self.group=0;self.costs=[]
 def close(self):
    if not self.costs:return
    g,a=self.group,self.arm;self.n[g,a]+=1;eta=1 if self.n[g,a]==1 else .25;self.mean[g,a]+=eta*(np.mean(self.costs)-self.mean[g,a]);self.costs=[]
 def choose(self,group):
    self.close();self.group=group;unseen=np.flatnonzero(self.n[group]==0)
    self.arm=int(unseen[0] if len(unseen) else self.rng.integers(len(ARMS)) if self.rng.random()<.15 else np.argmin(self.mean[group]));return self.arm

def run(mode,seed,variant,grant=21,limit=None,cap=28):
    mod=instance(); b=mod.Body('credit2');w=Wallet(grant,cap);meter=Meter(w);mod.factor_jet=meter.jet;port=A.O.Port();ctl=Lease(seed);prev=0;rows=[];arm=MODES.index(mode) if mode!='joint' else 0
    for row in A.schedule(seed,variant):
        t,x,y,g,tie=[row[k] for k in ('t','x','y','g','tie')]
        if limit is not None and t>=limit:break
        opening=w.open();old=b.p.copy();theta=b.theta.copy();group=int(np.argmax(np.bincount(A.GROUP,weights=old,minlength=5)))
        # mandatory worst case: start(1), read(6), commit(6), 3 probes, plan/search/switch.
        mandatory=13*BOUND+3*PROBE+3*UNIT
        assert w.can(mandatory),('grant too low for declared world',opening)
        if mode=='joint' and t%LEASE==0:
            if w.can(DECIDE,mandatory+32*RELEASE):w.pay('choose',DECIDE);arm=ctl.choose(group)
            else:ctl.close();ctl.arm=arm
        cache,use,meta=ARMS[arm]
        assert w.can(RELEASE*meter.compiler.size() if cache!=meter.compiler.mode else 0,mandatory)
        meter.set_mode(cache)
        refresh=meta==2 and t%4==0 and w.can(UNIT,mandatory)
        if refresh:w.pay('refresh',UNIT)
        b.start(t,x,y,g,refresh)
        if use:mass,scores,ds=b.read();c=A.select(mass,scores)
        else:mass=np.bincount(A.GROUP,weights=b.p,minlength=5);scores=np.ones(3)/3;ds=None;c=0
        fee=(A.PLAN+A.SEARCH*use+A.SWITCH*(prev!=c))*UNIT;prev=c;w.pay('plan',fee,selected=c)
        old_pending=b.last;b.last=None;alt=None;effect=None;rank_delta=None;origin=None
        # Previously created evaluation obligation explicitly expires if it cannot be admitted.
        if old_pending is not None:
            origin,previous,delta=old_pending
            if use and w.can(UNIT+7*BOUND,3*PROBE+6*BOUND):
                w.pay('shadow',UNIT,origin=origin);ap,alt=mod.entry(old,x,y,g,previous)
            else:w.pay('expire',0,origin=origin)
        order=A.V.order(scores if c else np.ones(3)/3,tie);ids={v:100+3*t+i for i,v in enumerate(A.W)};port.ids={v:k for k,v in ids.items()};port.open(row['actual'],0,t);events=[]
        for v in order:
            # No unadmitted external action. A two-factor commit is reserved.
            assert w.can(PROBE,2*BOUND);w.pay('probe',PROBE,object=v);req=b.issue(v,ids);rep=port.execute(req,1.,0.);value=b.commit(req,rep);events.append([v,req.hex(),rep.hex(),value])
            snapshot=(U.digest(b.p),U.digest(b.L),b.version,w.r,len(w.log))
            try:b.commit(req,rep)
            except ValueError:pass
            else:raise AssertionError('duplicate')
            assert snapshot==(U.digest(b.p),U.digest(b.L),b.version,w.r,len(w.log))
            if b.finished:break
        assert b.finished;i=A.W.index(events[-1][0]);assert events[-1][-1]==g
        if alt is not None:
            effect=float(np.log(scores[i])-np.log(alt[i])) if use else None
            # blind arm still has an actual outcome, but no model read; do not forge a comparison.
            if effect is not None:
                d=delta/max(np.linalg.norm(delta),1e-12);b.credit=.95*b.credit+.05*np.clip(effect,-1,1)*np.outer(d,d);b.settled+=1
        update=meta>0 and w.can(UNIT)
        grad=None
        if update:
            _,grad=mod.objective(scores,ds,i);w.pay('update',UNIT);b.theta=np.clip(theta-mod.LR*np.clip(grad,-1,1),mod.BASE-2,mod.BASE+2)
            if meta==2 and np.linalg.norm(b.theta-theta)>1e-12:b.last=(t,theta.copy(),b.theta-theta)
        cost=opening-w.r
        if mode=='joint':ctl.costs.append(cost)
        rows.append(dict(t=t,x=x,y=y,g=g,tie=tie,phase=row['phase'],arm=arm,group=group,opening=opening,wallet=w.r,ledger=w.log,theta=theta.tolist(),after=b.theta.tolist(),scores=scores.tolist(),c=c,order=order,events=events,refresh=refresh,update=update,shadow=alt is not None,origin=origin,effect=effect,gradient=None if grad is None else grad.tolist(),state=U.digest(b.p),trace=U.digest(b.L),basis=U.digest(b.Q),credit=b.credit.tolist()))
    ctl.close();return dict(mode=mode,seed=seed,variant=variant,grant=grant,cap=cap,tasks=len(rows),receipts=sum(len(r['events']) for r in rows),cost=float(np.mean([r['opening']-r['wallet'] for r in rows])/UNIT),minwallet=min(r['wallet'] for r in rows),refresh=b.refreshes,settled=b.settled,work=dict(meter.tot),pending=b.last is not None,lease_counts=ctl.n.tolist()),rows

def main():
    A.torch.set_num_threads(1);mode=sys.argv[1];grant=int(sys.argv[2]);cap=int(sys.argv[3]) if len(sys.argv)>3 else 28;out=[]
    for variant,seeds in [('main',(0,1,2)),('holdout',(100,101,102))]:
        for seed in seeds:
            m,r=run(mode,seed,variant,grant,cap=cap);out.append((m,r));print(mode,grant,seed,m['cost'],flush=True)
    with gzip.GzipFile(filename=str(HERE/(f'{mode}_{grant}.json.gz' if cap==28 else f'{mode}_{grant}_cap{cap}.json.gz')),mode='wb',mtime=0) as f:f.write(json.dumps(out,separators=(',',':')).encode())
if __name__=='__main__':main()
