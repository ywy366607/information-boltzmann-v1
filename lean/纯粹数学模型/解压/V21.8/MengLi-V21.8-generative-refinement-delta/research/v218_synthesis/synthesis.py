"""V21.8 finite external tool synthesis. Three-bit hidden law per public epoch.
Actual manufacture extends external legal menu; no observation until a read.
Persistent physical mask handles, evidence scoped to epoch; no truth in policy.
All money abstract, solver compute not charged. Exact integer Bellman, 1 or 2 rounds.
"""
from pathlib import Path
from functools import lru_cache
from itertools import combinations
from fractions import Fraction as F
import sys,os,random,json,gzip
ROOT=Path(os.getenv('MENGLI_ROOT','/mnt/data'))
HERE=Path(__file__).resolve().parent
for v,d in [('214','v214_joint'),('213','v213_unification'),('215','v215_value'),('210','v210_relation')]:
 for p in (HERE.parent/d,ROOT/'research'/d,ROOT/f'v{v}_delta'/'research'/d):
  if p.is_dir():sys.path.insert(0,str(p));break
from measure import branches,certificate
from relation_growth import add,value,residual
from value import dp
P=(1,2,4); M=(3,5,6,7); TARGETS=M; CUES=(0,1,2,4); CAP=10; RES=1; LIMIT=5; REWARD=20; BONUS=1
WORLDS={'rich':(2,1,1,5,True),'expensive':(4,3,1,5,True),'scarce':(2,1,1,2,True),'opaque':(2,1,1,5,False),'switch':(2,1,1,5,True),'uniform':(2,1,1,5,True)}
MODES=('primitive','ephemeral','myopic','persistent')

def parity(x):return x.bit_count()&1

def extend(span,m):return span|sum(1<<(i^m) for i in range(8) if span>>i&1)

def known(span,m):return bool(span>>m&1)

def startspan(c):return extend(1,c)

@lru_cache(None)
def subsets(pool):return tuple(tuple(a for i,a in enumerate(pool) if j>>i&1) for j in range(1<<len(pool)))

@lru_cache(None)
def recipes(pool):
    have=P+pool;out={}
    for a,b in combinations(have,2):
        m=a^b
        if m not in have and m not in out:out[m]=(a,b)
    return tuple((m,*ab) for m,ab in sorted(out.items()))

class Planner:
 def __init__(self,world,mode):
    self.world=world;self.mode=mode;self.build,self.read,self.upkeep,self.grant,self.composable=WORLDS[world]
    self.allow=self.composable and mode!='primitive';self.keep=mode in ('myopic','persistent');self.depth=1 if mode=='myopic' else 2
    self.counts=(1,1,1,1);self.cache0={};self.cache1={}
 def opening(self,r):return min(CAP,r+self.grant)
 def options(self,s,r,pool,k):
    if not k:return
    for m in P+pool:
        c=3 if m in P else self.read
        if r-c>=RES and not known(s,m):yield ('read',m),extend(s,m),r-c,pool,c
    if self.allow and r-self.build>=RES and len(pool)<2:
        for m,a,b in recipes(pool):yield ('build',m,a,b),s,r-self.build,tuple(sorted(pool+(m,))),self.build
    if pool:
        for m in pool:yield ('drop',m),s,r,tuple(x for x in pool if x!=m),0
 def finishes(self,s,g,r,pool):
    ok=int(known(s,g))
    for keep in subsets(pool) if self.keep else ((),):
        fee=self.upkeep*len(keep)
        if r+BONUS*ok-fee>=RES:yield ('finish',keep),min(CAP,r+BONUS*ok-fee),REWARD*ok-fee,fee,ok
 def setcounts(self,counts):
    if counts!=self.counts:self.counts=counts;self.cache1.clear()
 def solve(self,s,g,r,pool,k,d):
    key=(s,g,r,pool,k);cache=self.cache0 if d==1 else self.cache1
    if key in cache:return cache[key]
    # one round is integer; two rounds scale by 10*4*sum(counts),
    # future expectation discounted .9, uniform next public cue.
    den=1 if d==1 else 40*sum(self.counts)
    best=None
    for a,rr,reward,fee,ok in self.finishes(s,g,r,pool):
        v=den*reward
        if d==2:
            v+=9*sum(w*self.solve(startspan(c),m,self.opening(rr),a[1],LIMIT,1)[0] for w,m in zip(self.counts,TARGETS) for c in CUES)
        # deterministic ties: finish, then cheaper current operations, lexical tuple
        if best is None or v>best[0]:best=(v,a)
    for a,ss,rr,pp,cost in self.options(s,r,pool,k):
        v=self.solve(ss,g,rr,pp,k-1,d)[0]-den*cost
        if v>best[0]:best=(v,a)
    cache[key]=best;return best

def prior():return tuple((x,F(1,8)) for x in range(8))
def readrow(m):return lambda x:((parity(x&m),F(1),x),)
def buildrow():return lambda x:((0,F(1),x),)

def receipt(mu,m,y):return next(bb for e,p,bb in branches(mu,readrow(m)) if e==y)

def run(world,mode,seed,T=72):
    rng=random.Random(seed);p=Planner(world,mode);r=4;pool=();ids={};counter=0;goals=[];rows=[];ticket=0
    for t in range(T):
        # exogenous task instances, public version increments. Tools, wallet persist.
        f=rng.randrange(8);cue=rng.choice(CUES);u=rng.random()
        if world=='uniform':g=TARGETS[min(3,int(u*4))]
        else:
            hot=7 if world!='switch' or (t//24)%2==0 else 3
            g=hot if u<.78 else TARGETS[min(3,int((u-.78)/.22*4))]
        counts=tuple(1+goals[-12:].count(m) for m in TARGETS);p.setcounts(counts);goals.append(g)
        r=p.opening(r);opening=r;entry=pool;mu=prior();eq=();s=1;k=LIMIT;events=[]
        if cue:
            y=parity(f&cue);mu=receipt(mu,cue,y);eq=add(eq,cue,y);s=extend(s,cue);ticket+=1;events.append(('cue',ticket,t,cue,y))
        while True:
            val,a=p.solve(s,g,r,pool,k,p.depth)
            typ=a[0]
            if typ=='finish':
                keep=a[1];cert=value(eq,g);assert cert==certificate(mu,lambda x:parity(x&g));ok=int(cert is not None);assert ok==known(s,g);assert not ok or cert==parity(f&g)
                fee=p.upkeep*len(keep);r=min(CAP,r+BONUS*ok-fee);pool=keep;ids={m:ids[m] for m in keep};events.append(('finish',keep,cert,fee,r,val));break
            assert k>0;k-=1
            if typ=='read':
                m=a[1];assert m in P+pool;fee=3 if m in P else p.read;r-=fee;y=parity(f&m);ticket+=1;mu=receipt(mu,m,y);eq=add(eq,m,y);s=extend(s,m);events.append(('read',ticket,t,m,y,fee,r,ids.get(m,0),val))
            elif typ=='build':
                m,a1,a2=a[1:];assert p.allow and a1 in P+pool and a2 in P+pool and a1^a2==m and m not in P+pool and len(pool)<2
                r-=p.build;counter+=1;parents=(ids.get(a1,0),ids.get(a2,0));ids[m]=counter;pool=tuple(sorted(pool+(m,)))
                # Build returns only an acknowledgement, not the hidden bit.
                assert branches(mu,buildrow())==((0,F(1),mu),)
                events.append(('build',m,a1,a2,counter,parents,p.build,r,val))
            else:
                m=a[1];pool=tuple(x for x in pool if x!=m);events.append(('drop',m,ids.pop(m),r,val))
            assert r>=RES
        rows.append(dict(t=t,f=f,cue=cue,g=g,counts=counts,opening=opening,entry=entry,events=events,wallet=r,pool=pool))
    return dict(world=world,mode=mode,seed=seed,T=T,rows=rows)

def stats(flow):
    rows=flow['rows'];ev=[e for r in rows for e in r['events']];finish=[e for e in ev if e[0]=='finish'];birth=[e for e in ev if e[0]=='build'];reads=[e for e in ev if e[0]=='read'];cost=sum(e[6] for e in birth)+sum(e[5] for e in reads)+sum(e[3] for e in finish)
    return dict(world=flow['world'],mode=flow['mode'],seed=flow['seed'],T=len(rows),success=sum(e[2] is not None for e in finish),fee=cost,net=20*sum(e[2] is not None for e in finish)-cost,read=len(reads),birth=len(birth),recursive=sum(any(e[5]) for e in birth),macro_reads=sum(e[7]>0 for e in reads),carry=sum(len(r['entry']) for r in rows),events=len(ev),min_wallet=min(r['wallet'] for r in rows))

if __name__=='__main__':
 world=sys.argv[1];n=int(sys.argv[2]) if len(sys.argv)>2 else 8;T=int(sys.argv[3]) if len(sys.argv)>3 else 72
 flows=[run(world,m,21800+i,T) for m in MODES for i in range(n)]
 with gzip.GzipFile(filename=str(HERE/(world+'.json.gz')),mode='wb',mtime=0) as f:f.write(json.dumps(flows,separators=(',',':')).encode())
 print(json.dumps([stats(f) for f in flows]),flush=True)
