"""Finite typed effect algebra. Not an open-world learner or a physical-cost model.
One sparse contraction used for positive kernels, deterministic projections,
and signed affine/tangent maps. Only positive normalized rows have probability
semantics; no signed derivative is permitted in a support certificate.
"""
from fractions import Fraction as F
from collections import defaultdict
from itertools import product, combinations
from functools import lru_cache


def contract(vector, rows):
    """The one bilinear operation: row vector * sparse operator."""
    out = {}
    for x, w in vector.items():
        for y, v in rows[x].items():
            out[y] = out.get(y, 0) + w*v
    return {y:v for y,v in out.items() if v != 0}


class Map:
    def __init__(self, src, dst, rows):
        self.src, self.dst = frozenset(src), frozenset(dst)
        if set(rows) != self.src or any(not set(r)<=self.dst for r in rows.values()):
            raise ValueError('type mismatch')
        self.rows = {x:{y:v for y,v in r.items() if v!=0} for x,r in rows.items()}
        self.transpose = {y:{} for y in self.dst}
        for x,r in self.rows.items():
            for y,v in r.items(): self.transpose[y][x]=v
    def push(self, v):
        if not v.keys()<=self.src: raise ValueError('input type')
        return contract(v,self.rows)
    def pull(self, f):
        if not f.keys()<=self.dst: raise ValueError('effect type')
        return contract(f,self.transpose)
    def then(self, g):
        if self.dst!=g.src: raise ValueError('composition type')
        return Map(self.src,g.dst,{x:g.push(r) for x,r in self.rows.items()})
    def minus(self, g):
        if (self.src,self.dst)!=(g.src,g.dst): raise ValueError('change type')
        return Map(self.src,self.dst,{x:{y:self.rows[x].get(y,0)-g.rows[x].get(y,0)
                   for y in self.rows[x].keys()|g.rows[x].keys()} for x in self.src})
    @classmethod
    def projection(cls, domain, q):
        values={x:q(x) for x in domain}
        return cls(values,values.values(),{x:{y:1} for x,y in values.items()})


class Kernel(Map):
    def __init__(self, src,dst,rows):
        super().__init__(src,dst,rows)
        for r in self.rows.values():
            if any(v<0 for v in r.values()) or (r and sum(r.values())!=1):
                raise ValueError('not a positive normalized partial kernel')
        self.enabled=frozenset(x for x,r in self.rows.items() if r)
    def wp(self, good):
        """Must be enabled AND have zero mass outside good. Never vacuous."""
        bad=self.pull({y:1 for y in self.dst-set(good)})
        return set(self.enabled)-set(bad)
    def bind(self, followers):
        """Kleisli composition: continuation selected ONLY by the first mark.
        An illegal positive successor disables the entire incoming row.
        Preserve joint mark words, not just marginal marks or final state.
        """
        rows={};dst=set()
        for e,y in self.dst:
            if e not in followers or y not in followers[e].src:
                rows[e,y]={};continue
            rows[e,y]={( (e,f),z):p for (f,z),p in followers[e].rows[y].items()}
            dst.update(rows[e,y])
        middle=Kernel(self.dst,dst,rows)
        allowed=self.wp(middle.enabled)
        composed=self.then(middle)
        return Kernel(self.src,dst,{x:composed.rows[x] if x in allowed else {} for x in self.src})
    def observe(self, mu, mark):
        if not mu or any(w<=0 for w in mu.values()) or sum(mu.values())!=1 or not mu.keys()<=self.enabled:
            raise ValueError('illegal or unnormalized support')
        mass=self.push(mu)
        r={y:p for (e,y),p in mass.items() if e==mark}
        z=sum(r.values())
        if not z:raise ValueError('contradiction, not empty proof')
        return z,{y:p/z for y,p in r.items()}


class Graph:
    """Public information graph, with marks and explicit legal rows."""
    def __init__(self, rows):
        self.states=set(range(len(rows))); self.menus=[tuple(row) for row in rows]
        self.actions=tuple(dict.fromkeys(a for row in rows for a in row))
        self.k={}
        for a in self.actions:
            table={i:{} for i in self.states}
            for i,row in enumerate(rows):
                seen={}
                for m,p,j in row.get(a,()):
                    if p<=0 or j not in self.states or m[2]<0 or seen.setdefault(m,j)!=j:raise ValueError('invalid public graph')
                    table[i][m,j]=table[i].get((m,j),0)+p
            self.k[a]=Kernel(self.states,{y for r in table.values() for y in r},table)
    def menu(self,Z):
        return {a:k.wp({(m,j) for m,j in k.dst if j in Z}) for a,k in self.k.items()}
    def pre(self,Z):
        return set().union(*self.menu(Z).values())
    def safety(self,safe):
        Z=set(safe)
        while True:
            Y=Z&self.pre(Z)
            if Y==Z:return Z
            Z=Y
    def attract(self,Z,T):
        Y=Z&T; ranks={i:0 for i in Y}; n=0
        while True:
            N=Y|(Z&self.pre(Y))
            if N==Y:return Y,ranks
            n+=1;ranks.update({i:n for i in N-Y});Y=N
    def recurrent(self,safe,T):
        Z=set(safe)
        while True:
            Y,rank=self.attract(Z,Z&T&self.pre(Z))
            if Y==Z:
                policy={i:next(a for a in self.menus[i] if i in self.k[a].wp({(m,j) for m,j in self.k[a].dst if j in Z and (rank[i]==0 or rank[j]<rank[i])})) for i in Z}
                return Z,rank,policy
            Z=Y
    def dp(self,H,gamma=F(9,10),domain=None):
        Z=self.states if domain is None else domain
        menus=self.menu(Z);V=[{i:F(0) for i in Z}];Q=[None];P=[None]
        for _ in range(H):
            q={i:{} for i in Z}
            for a,k in self.k.items():
                v=k.pull({(m,j):m[1]+gamma*V[-1].get(j,0) for m,j in k.dst})
                for i in Z&menus[a]:q[i][a]=v.get(i,0)
            pol={i:max((a for a in self.menus[i] if a in q[i]),key=q[i].get) for i in Z}
            Q.append(q);P.append(pol);V.append({i:q[i][a] for i,a in pol.items()})
        return V,Q,P
    def signature(self,q):
        # Projection is a genuine operator, not a separate quotient kernel.
        projected={a:k.then(Map.projection(k.dst,lambda y:(y[0],q[y[1]]))) for a,k in self.k.items()}
        return tuple(tuple((a,tuple(sorted(projected[a].rows[i].items(),key=repr))) for a in sorted(self.menus[i],key=repr)) for i in range(len(self.states)))
    def refine(self,labels):
        def canon(xs):
            d={};return tuple(d.setdefault(x,len(d)) for x in xs)
        q=canon(labels)
        while True:
            r=canon(zip(q,self.signature(q)))
            if r==q:return q
            q=r


def recovery_family(raw, world, budget, horizon):
    """Compile common public continuation domains using the SAME wp as safety.
    Costs are the historical constant action fees. No receipt identity created.
    This enumerates a finite menu, not a paid online planner.
    """
    X=frozenset(x for x,_ in raw.initial(world));ks={}
    for a in raw.A:
        rows={x:{(m,y):p for m,p,y in raw.kernel(world,x,a) if p} for x in X}
        ks[a]=Kernel(X,{y for r in rows.values() for y in r},rows)
    terminal={frozenset(x for x in X if raw.target(x,'full')==v):v for v in set(raw.target(x,'full') for x in X)}
    def maximal(c):
        out={}
        for s in sorted(c,key=lambda s:(-len(s),tuple(sorted(s)))):
            if not any(s<=t for t in out):out[s]=c[s]
        return out
    @lru_cache(None)
    def build(b,h):
        candidates=dict(terminal)
        if h:
            for a,k in ks.items():
                if raw.C[a]>b or not k.enabled:continue
                children=build(b-raw.C[a],h-1)
                marks=sorted({m for m,y in k.dst})
                for choices in product(children,repeat=len(marks)):
                    selected=dict(zip(marks,choices))
                    good={(m,y) for m,y in k.dst if y in selected[m]}
                    U=frozenset(k.wp(good))
                    if U:candidates.setdefault(U,(a,tuple((m,children[s]) for m,s in selected.items())))
        return maximal(candidates)
    return build(budget,horizon)


def guards(reads, ok, origin):
    """Finite supplied intervention domain: find smallest equality guards.
    Uses projection of all BAD assignments, the same Map.push as quotient.
    No counterfactual becomes an external receipt. No complete domain => no
    complete certificate. Return all minima (not a unique causal explanation).
    """
    U=tuple(reads); n=len(reads[origin]); bad={h:1 for h in U if not ok[h]}
    if not ok[origin]:raise ValueError('origin not valid')
    for k in range(n+1):
        found=[]
        for S in combinations(range(n),k):
            q=Map.projection(U,lambda h:tuple(reads[h][i] for i in S))
            if tuple(reads[origin][i] for i in S) not in q.push(bad):found.append(S)
        if found:return found
    raise ValueError('observations cannot distinguish a refutation')


def dual_affine(A,b,dA,db):
    """One affine row and one direction lifted to ordinary linear composition.
    [s,1,j,0] [[H,dH],[0,H]], H=[[A,0],[b,1]].
    Float coefficients are allowed here, but NEVER passed to Kernel.wp.
    """
    n=len(b)+1; X=range(2*n);r={i:{} for i in X}
    for i in range(n):
        for j in range(n):
            a=A[i,j] if i<n-1 and j<n-1 else b[j] if i==n-1 and j<n-1 else int(i==j==n-1)
            d=dA[i,j] if i<n-1 and j<n-1 else db[j] if i==n-1 and j<n-1 else 0
            r[i][j]=float(a);r[i][j+n]=float(d);r[i+n][j+n]=float(a)
    return Map(X,X,r)
