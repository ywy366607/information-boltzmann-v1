"""Common wallet bridge to the historical V21.8 tool and evidence protocol.
Public-state DP, actual receipt settlement; all fees are proxy units."""
from pathlib import Path
import sys,random,json,gzip
from functools import lru_cache
from itertools import product
from fractions import Fraction as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v218_synthesis'))
import synthesis as S
CAP=16; RES=1; LIMIT=5; PLAN=1; RENT=1; REWARD=S.REWARD; BONUS=S.BONUS
MODES=('cold','tool','internal','joint','myopic','joint_uncoupled')
WORLDS={'rich':(2,1,8,True),'scarce':(2,1,5,True),'expensive':(4,3,8,True),'opaque':(2,1,8,False),'switch':(2,1,8,True),'uniform':(2,1,8,True)}
def compile_fee(old,m):return 1 if old and (old^m) in S.P else 2
def vector(m):return tuple(S.parity(x&m) for x in range(8))
def compile_vector(old,arr,m):
    if compile_fee(old,m)==1:return tuple(a^b for a,b in zip(arr,vector(old^m)))
    return vector(m)
class Planner:
 def __init__(self,world,mode,grant=None):
    self.build,self.read,self.grant,self.permit=WORLDS[world]
    if grant is not None:self.grant=grant
    self.tools=self.permit and mode in ('tool','joint','myopic','joint_uncoupled');self.internal=mode in ('internal','joint','myopic','joint_uncoupled');self.shared=mode!='joint_uncoupled';self.depth=1 if mode=='myopic' else 2
 def compile_fee(self,old,m):return compile_fee(old,m) if self.shared else 2
 def opening(self,r):return min(CAP,r+self.grant)
 def options(self,s,g,r,pool,org,k):
    if k<=0:return
    for m in S.P+pool:
        fee=(3 if m in S.P else self.read)+(0 if org==m else 2)
        if not S.known(s,m) and r-fee>=RES:yield ('read',m),S.extend(s,m),r-fee,pool,org,fee
    if self.tools and len(pool)<2 and r-self.build>=RES:
        for m,a,b in S.recipes(pool):yield ('build',m,a,b),s,r-self.build,tuple(sorted(pool+(m,))),org,self.build
    if self.internal:
        # Candidate compile targets: current goal and legally readable predicates.
        for m in sorted(set(S.P+pool+(g,))):
            fee=self.compile_fee(org,m)
            if m!=org and r-fee>=RES:yield ('compile',m),s,r-fee,pool,m,fee
    for m in pool:yield ('drop',m),s,r,tuple(i for i in pool if i!=m),org,0
 def finishes(self,s,g,r,pool,org):
    ok=int(S.known(s,g))
    for keep in S.subsets(pool):
        for o in (0,org) if org else (0,):
            fee=RENT*(len(keep)+bool(o))
            if r+BONUS*ok-fee>=RES:yield ('finish',keep,o),min(CAP,r+BONUS*ok-fee),REWARD*ok-fee,fee,ok
 @lru_cache(None)
 def solve(self,s,g,r,pool,org,k,d):
    den=1 if d==1 else 160
    best=None
    for a,rr,reward,fee,ok in self.finishes(s,g,r,pool,org):
        v=den*reward
        if d==2:v+=9*sum(self.entry(rr,a[1],a[2],m,c,1)[0] for m,c in product(S.TARGETS,S.CUES))
        if best is None or v>best[0]:best=(v,a)
    for a,ss,rr,pp,oo,cost in self.options(s,g,r,pool,org,k):
        v=self.solve(ss,g,rr,pp,oo,k-1,d)[0]-den*cost
        if best is None or v>best[0]:best=(v,a)
    return best
 def entry(self,r,pool,org,g,c,d):
    r=self.opening(r)
    if r-PLAN<RES:return (0,('finish',(),0))
    v,a=self.solve(S.startspan(c),g,r-PLAN,pool,org,LIMIT,d);return v-(1 if d==1 else 160)*PLAN,a

def run(p,world,mode,seed,T=48):
    rng=random.Random(seed);r=4;pool=();ids={};org=0;arr=None;counter=0;ticket=0;rows=[]
    for t in range(T):
        f=rng.randrange(8);cue=rng.choice(S.CUES);u=rng.random()
        if world=='uniform':g=S.TARGETS[min(3,int(u*4))]
        else:
            hot=7 if world!='switch' or (t//12)%2==0 else 3
            g=hot if u<.78 else S.TARGETS[min(3,int((u-.78)/.22*4))]
        opening=p.opening(r);r=opening-PLAN;assert r>=RES;mu=S.prior();s=1;k=LIMIT;events=[];entry=(pool,org)
        if cue:
            ticket+=1;y=S.parity(f&cue);mu=S.receipt(mu,cue,y);s=S.extend(s,cue);events.append(['cue',ticket,t,cue,y])
        while True:
            val,a=p.solve(s,g,r,pool,org,k,p.depth);typ=a[0]
            if typ=='finish':
                keep,o=a[1:];cert=S.certificate(mu,lambda x:S.parity(x&g));ok=int(cert is not None);assert ok==S.known(s,g);assert not ok or cert==S.parity(f&g)
                fee=RENT*(len(keep)+bool(o));r=min(CAP,r+BONUS*ok-fee);pool=keep;ids={m:ids[m] for m in keep};org=o;arr=arr if o else None
                events.append(['finish',list(keep),o,cert,fee,r]);break
            k-=1;assert k>=0
            if typ=='compile':
                m=a[1];fee=p.compile_fee(org,m);parent=org if fee==1 else 0;r-=fee;old=mu;arr=compile_vector(org,arr,m) if p.shared else vector(m);assert arr==vector(m);org=m;assert old==mu;events.append(['compile',m,parent,fee,r])
            elif typ=='build':
                m,a1,a2=a[1:];assert (m,a1,a2) in S.recipes(pool);r-=p.build;counter+=1;parents=[ids.get(a1,0),ids.get(a2,0)];ids[m]=counter;pool=tuple(sorted(pool+(m,)));assert S.branches(mu,S.buildrow())==((0,F(1),mu),);events.append(['build',m,a1,a2,counter,parents,p.build,r])
            elif typ=='drop':
                m=a[1];pool=tuple(i for i in pool if i!=m);events.append(['drop',m,ids.pop(m),r])
            else:
                m=a[1];assert m in S.P+pool;ext=3 if m in S.P else p.read;comp=0 if org==m else 2;r-=ext+comp
                y=S.parity(f&m);v=arr if org==m else vector(m);old=mu
                mu=next(bb for e,prob,bb in S.branches(mu,lambda x:((v[x],F(1),x),)) if e==y)
                assert mu==S.receipt(old,m,y);s=S.extend(s,m);ticket+=1;events.append(['read',ticket,t,m,y,ext,comp,r,ids.get(m,0)])
            assert r>=RES
        rows.append(dict(t=t,f=f,cue=cue,g=g,entry=entry,opening=opening,events=events,wallet=r))
    return dict(world=world,mode=mode,seed=seed,rows=rows)
def stats(f):
    es=[e for r in f['rows'] for e in r['events']];n=len(f['rows']);ok=sum(e[3] is not None for e in es if e[0]=='finish');fee=n*PLAN+sum(e[4] for e in es if e[0]=='finish')+sum(e[5]+e[6] for e in es if e[0]=='read')+sum(e[6] for e in es if e[0]=='build')+sum(e[3] for e in es if e[0]=='compile')
    return dict(tasks=n,cert=ok,cost=fee,net=REWARD*ok-fee,build=sum(e[0]=='build' for e in es),compile=sum(e[0]=='compile' for e in es),catalytic=sum(e[0]=='compile' and e[2]!=0 for e in es),hits=sum(e[0]=='read' and e[6]==0 for e in es),reads=sum(e[0]=='read' for e in es))
if __name__=='__main__':
    world=sys.argv[1];out=[]
    for mode in MODES:
        p=Planner(world,mode);flows=[run(p,world,mode,27200+i) for i in range(4)];out.extend(flows);print(world,mode,[stats(f) for f in flows],flush=True);p.solve.cache_clear()
    with gzip.GzipFile(filename=str(HERE/(world+'.json.gz')),mode='wb',mtime=0) as f:f.write(json.dumps(out,separators=(',',':')).encode())
