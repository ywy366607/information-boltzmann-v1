"""Finite paid active recovery, exact rational belief / support.
Unknown current state, declared hypothesis kernel; no true state input to policy.
Every mark is public. Terminal decision targets current state, not past identity.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from collections import defaultdict

A=('group','left','right','sync','cal')
C={'group':1,'left':1,'right':1,'sync':2,'cal':1}

def kernel(world,x,a):
    if x==4:return ((0,F(1),4),)
    if world in ('unknown','opaque'):
        mode,i=divmod(x-10,4)
        if a=='cal':return ((mode,F(1),x),) if world=='unknown' else ()
        if a=='sync':return ()
        actual=({'left':'right','right':'left'}.get(a,a) if mode else a)
        return tuple((y,p,4 if j==4 else 10+4*mode+j) for y,p,j in kernel('fragile',i,actual))
    if a=='cal':return ()
    if a=='sync':
        if world=='renew':return ((0,F(1),0),)
        return ()
    if world=='fragile' and ((a=='left' and x>=2) or (a=='right' and x<2)):
        return ((0,F(1),4),)
    y=x//2 if a=='group' else int(x==1) if a=='left' else int(x==3)
    if world=='noisy':return ((y,F(9,10),x),(1-y,F(1,10),x))
    return ((y,F(1),x),)

def target(x,kind):
    i=(x-10)%4 if x>=10 else x
    return i if kind=='full' else i//2 if kind=='group' else 0

def norm(d):
    z=sum(d.values());return tuple(sorted((x,p/z) for x,p in d.items() if p))

INIT=tuple((x,F(1,4)) for x in range(4))
def initial(world):return tuple((x,F(1,8)) for x in range(10,18)) if world in ('unknown','opaque') else INIT

class Solver:
    def __init__(self,world,kind='full',reserve=1):self.world=world;self.kind=kind;self.reserve=reserve
    def branches(self,b,a):
        d=defaultdict(lambda:defaultdict(F))
        for x,p in b:
            row=kernel(self.world,x,a)
            if not row:return ()
            for y,v,j in row:d[y][j]+=p*v
        return tuple((y,sum(row.values()),norm(row)) for y,row in sorted(d.items()))
    def legal(self,b,r,a,safe=True):
        if r-C[a]<self.reserve:return False
        br=self.branches(b,a)
        return bool(br) and (not safe or all(x!=4 for _,_,bb in br for x,p in bb))
    def goal(self,b):return all(x!=4 for x,p in b) and len({target(x,self.kind) for x,p in b})==1
    def terminal(self,b):
        d=defaultdict(F)
        for x,p in b:
            if x!=4:d[target(x,self.kind)]+=p
        if not d:return F(0),-1
        a=max(d,key=lambda j:(d[j],-j));return d[a],a
    @lru_cache(None)
    def robust(self,b,r,h):
        # Return minimum worst-case fee with a guaranteed correct terminal action.
        if self.goal(b):return 0,'stop'
        if not h:return None,'stop'
        vals=[]
        for a in A:
            if not self.legal(b,r,a):continue
            ch=[self.robust(bb,r-C[a],h-1)[0] for _,_,bb in self.branches(b,a)]
            if all(v is not None for v in ch):vals.append((C[a]+max(ch),a))
        return min(vals,default=(None,'stop'))
    @lru_cache(None)
    def bayes(self,b,r,h):
        # Maximize success probability under robust safety; tie: lower expected fee.
        p,_=self.terminal(b);best=(p,F(0),'stop')
        if not h:return best
        for a in A:
            if not self.legal(b,r,a):continue
            ch=[(p,*self.bayes(bb,r-C[a],h-1)[:2]) for _,p,bb in self.branches(b,a)]
            v=(sum(p*v for p,v,c in ch),F(C[a])+sum(p*c for p,v,c in ch),a)
            if (v[0],-v[1])>(best[0],-best[1]):best=v
        return best
    def fixed(self,b,r,h):
        # A single action word shared by every receipt branch; no early stops.
        best=None
        for n in range(h+1):
            for w in product(A,repeat=n):
                cost=sum(C[a] for a in w)
                if cost>r-self.reserve:continue
                bs=[b];rr=r;ok=True
                for a in w:
                    if not all(self.legal(bb,rr,a) for bb in bs):ok=False;break
                    bs=list({cc for bb in bs for _,_,cc in self.branches(bb,a)});rr-=C[a]
                if ok and all(self.goal(bb) for bb in bs):
                    v=(cost,w)
                    if best is None or v<best:best=v
        return best
    def openbayes(self,b,r,h):
        # Optimize a fixed, precommitted word for expected success, not certainty.
        best=(self.terminal(b)[0],0,())
        for n in range(1,h+1):
            for w in product(A,repeat=n):
                fee=sum(C[a] for a in w)
                if fee>r-self.reserve:continue
                bs=[(F(1),b)];rr=r;ok=True
                for a in w:
                    if not all(self.legal(bb,rr,a) for _,bb in bs):ok=False;break
                    bs=[(p*q,cc) for p,bb in bs for _,q,cc in self.branches(bb,a)];rr-=C[a]
                if ok:
                    v=sum(p*self.terminal(bb)[0] for p,bb in bs)
                    if (v,-fee)>(best[0],-best[1]):best=(v,fee,w)
        return best
    def greedy(self,b,r,h):
        if self.goal(b) or not h:return 'stop'
        # Single-step expected terminal success improvement per cost.
        p,_=self.terminal(b);best=(F(0),'stop')
        for a in A:
            if self.legal(b,r,a):
                gain=(sum(v*self.terminal(bb)[0] for _,v,bb in self.branches(b,a))-p)/C[a]
                if gain>best[0]:best=(gain,a)
        return best[1]
