"""V21.5: exact joint-measure resource/recurrence/value contract.
No hidden world state in policy; all fees are abstract units. Positive support
is adversarial for safety; exact probabilities for reward. Separate contracts.
"""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
from pathlib import Path
import os,sys
ROOT=Path(os.environ.get('MENGLI_ROOT','/mnt/data'))
def historical(version, name):
    for p in (Path(__file__).resolve().parents[2]/'research'/name, ROOT/'research'/name, ROOT/f'v{version}_delta'/'research'/name):
        if p.is_dir():return p
    raise FileNotFoundError(name)
sys.path[:0]=[str(historical('214','v214_joint')),str(historical('210','v210_relation'))]
from measure import branches,canon
from relation import safety_kernel,recover_kernel,solve
A=('wait','harvest','cashout','probe','edit0','edit1','generalize','release','sync')
GAMMA=F(9,10)
CAP=5
RESERVE=1
# x=(hidden mode, body (-1 none,0/1 specialist,2 generalist), wallet,cooldown)
class World:
    def __init__(self,dwell=2,general=True,sync=True,grant=1):
        self.dwell=dwell;self.general=general;self.sync=sync;self.grant=grant
    def row(self,a,x):
        w,b,r,d=x
        if a=='generalize' and (not self.general or b==2):return ()
        if a=='sync' and not self.sync:return ()
        if a=='release' and b==-1:return ()
        if a=='harvest' and b==-1:return ()
        if a in ('edit0','edit1') and b==int(a[-1]):return ()
        upkeep=int(b==2 and a not in ('release','edit0','edit1'))
        fee=upkeep+{'cashout':2,'probe':1,'edit0':2,'edit1':2,'generalize':4,'sync':3}.get(a,0)
        if r-fee<RESERVE:return ()
        y=w;bb=b;reward=0;obs=-1;gain=0
        if a=='harvest':
            reward=2*int(b in (w,2));gain=self.grant*int(reward>0)
        elif a=='cashout':reward=4
        elif a=='probe':obs=w
        elif a in ('edit0','edit1'):bb=int(a[-1])
        elif a=='generalize':bb=2
        elif a=='release':bb=-1
        elif a=='sync':y=0
        rr=min(CAP,r-fee+gain)
        out=[((0,reward,fee,obs,bb,rr,max(0,d-1)),F(1) if d else F(3,4),(y,bb,rr,max(0,d-1)))]
        if d==0:
            for z in (0,1):out.append(((1,reward,fee,obs,bb,rr,self.dwell),F(1,8),(z,bb,rr,self.dwell)))
        return tuple(out)
    def goal(self,mu):
        # A certified productive capability (not a claim of global optimality).
        return all(b in (w,2) and self.row('harvest',x) for x,p in mu for w,b,r,d in [x])
    def beliefs(self):
        for b,r,d in product(range(-1,3) if self.general else range(-1,2),range(1,CAP+1),range(self.dwell+1)):
            for ws in ((0,),(1,),(0,1)):
                yield tuple(((w,b,r,d),F(1,len(ws))) for w in ws)
    def graph(self):
        B=tuple(self.beliefs());ix={b:i for i,b in enumerate(B)}
        rows=[]
        for b in B:
            row={}
            for a in A:
                es=branches(b,lambda x:self.row(a,x))
                if es:row[a]=tuple((m,p,ix[y]) for m,p,y in es)
            rows.append(row)
        T={i for i,b in enumerate(B) if self.goal(b)}
        return B,tuple(rows),T

def support(rows):return {i:{a:{j for m,p,j in es if p} for a,es in row.items()} for i,row in enumerate(rows)}
def cpre(S,actions,domain):return {i for i in domain if any(s and s<=S for s in actions[i].values())}
def recurrent(actions,safe,T):
    # ν Z. μ Y. ((T ∩ CPre(Z)) ∪ CPre(Y)) restricted to Z.
    # Attractor target must have a safe NEXT move into Z, not just be visited once.
    Z=set(safe);sizes=[len(Z)]
    while True:
        seed=T & cpre(Z,actions,Z)
        Y,layers=recover_kernel(actions,seed,Z)
        if Y==Z:
            rank={i:t for t,L in enumerate(layers) for i in L if not t or i not in layers[t-1]}
            return Z,rank,sizes
        Z=Y;sizes.append(len(Z))

def deadline(rows,T,L):
    # Augment with elapsed consecutive off-target ticks. Overflow goes to an unsafe sink.
    X=tuple((i,k) for i in range(len(rows)) for k in ([0] if i in T else range(1,L+1)))
    ix={z:i for i,z in enumerate(X)};bad=len(X)
    R=[]
    for i,k in X:
        R.append({a:tuple((m,p,ix.get((j,0 if j in T else k+1),bad)) for m,p,j in es) for a,es in rows[i].items()})
    R.append({'fail':(((0,0,0,-1,-1,0,0),F(1),bad),)})
    act=support(R);K,_,menu=safety_kernel(range(len(R)),act,set(range(bad)))
    # Solve on dense IDs for viable subgraph, preserving exact rewards and marks.
    ids=sorted(K);idx={i:j for j,i in enumerate(ids)}
    viable=tuple({a:tuple((m,p,idx[j]) for m,p,j in R[i][a]) for a in menu[i]} for i in ids)
    return X,ix,R,K,ids,idx,viable

def dp(rows,H):
    # Independent Bellman implementation (old solve is used as cross-check).
    V=[[F(0)]*len(rows)];P=[None];Q=[None]
    for h in range(1,H+1):
        q=[{a:sum(p*(m[1]+GAMMA*V[-1][j]) for m,p,j in es) for a,es in row.items()} for row in rows]
        pol=[max(r,key=lambda a:(r[a],-A.index(a) if a in A else 0)) for r in q]
        V.append([r[a] for r,a in zip(q,pol)]);P.append(pol);Q.append(q)
    return V,P,Q

def evaluate(rows,policy,H):
    v=[F(0)]*len(rows);fees=v.copy()
    for h in range(1,H+1):
        nv=[];nf=[]
        for i,row in enumerate(rows):
            es=row[policy[h][i]]
            nv.append(sum(p*(m[1]+GAMMA*v[j]) for m,p,j in es))
            nf.append(sum(p*(m[2]+fees[j]) for m,p,j in es))
        v,fees=nv,nf
    return v,fees

def defect(rows,V,Q,policy,H):
    d=[F(0)]*len(rows)
    for h in range(1,H+1):
        d=[V[h][i]-Q[h][i][policy[h][i]]+GAMMA*sum(p*d[j] for m,p,j in row[policy[h][i]]) for i,row in enumerate(rows)]
    return d
