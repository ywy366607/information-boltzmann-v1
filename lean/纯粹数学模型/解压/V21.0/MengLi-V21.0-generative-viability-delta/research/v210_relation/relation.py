"""V21.0 exact finite information-state contracts. Python stdlib, rational arithmetic.
Rows: action -> tuple of (public mark, probability, next information state).
Public mark=(receipt, net reward, resource cost). Resource legality in rows.
All positive-probability marks have unique next information state per row.
"""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict

def canon(labels):
    d={}; return tuple(d.setdefault(v,len(d)) for v in labels)

def partitions(n):
    if n==0: yield (); return
    def rec(p):
        if len(p)==n: yield p; return
        for k in range(max(p)+2): yield from rec(p+(k,))
    yield from rec((0,))

def validate(w):
    assert w and all(row for row in w)
    for row in w:
        for a,edges in row.items():
            assert edges and sum(p for m,p,j in edges)==1
            assert len({m for m,p,j in edges})==len(edges)
            assert all(p>0 and 0<=j<len(w) and m[2]>=0 for m,p,j in edges)
    return w

def signature(w,i,q):
    return tuple((a,tuple(sorted((m,p,q[j]) for m,p,j in edges))) for a,edges in sorted(w[i].items()))

def refine(w):
    q=(0,)*len(w); sizes=[1]
    while True:
        r=canon([(q[i],signature(w,i,q)) for i in range(len(w))])
        if r==q:return q,sizes
        q=r;sizes.append(max(q)+1)

def exact(w,q):
    return all(q[i]!=q[j] or signature(w,i,q)==signature(w,j,q) for i in range(len(w)) for j in range(i))

def compile_body(w,q):
    assert exact(w,q)
    return tuple(signature(w,q.index(s),q) for s in range(max(q)+1))

def encoders(w,b):
    """Exact inverse by propagation of compatible marked transitions.
    Initial encoding is a declared interface, not inference of unknown world ID.
    """
    base=lambda row:tuple((a,tuple((m,p) for m,p,j in es)) for a,es in row)
    raw=[tuple((a,tuple(sorted(es))) for a,es in sorted(row.items())) for row in w]
    allowed=[tuple(s for s,br in enumerate(b) if base(row)==base(br)) for row in raw]
    def extend(q,i,s):
        pending=[(i,s)];q=q.copy()
        while pending:
            i,s=pending.pop()
            if i in q:
                if q[i]!=s:return None
                continue
            if s not in allowed[i]:return None
            q[i]=s
            for (_,es),(_,bs) in zip(raw[i],b[s]):
                pending.extend((j,k) for (m,p,j),(mm,pp,k) in zip(es,bs))
        return q
    def rec(q):
        if len(q)==len(w):yield tuple(q[i] for i in range(len(w)));return
        i=min((i for i in range(len(w)) if i not in q),key=lambda i:len(allowed[i]))
        for s in allowed[i]:
            r=extend(q,i,s)
            if r is not None:yield from rec(r)
    yield from rec({})

def union_bodies(*bs):
    out=[]
    for b in bs:
        offset=len(out);out.extend(tuple((a,tuple((m,p,j+offset) for m,p,j in es)) for a,es in row) for row in b)
    return tuple(out)

def solve(w,H,gamma=F(9,10)):
    V=[tuple(F(0) for _ in w)];Q=[None]
    for t in range(1,H+1):
        Q.append(tuple({a:sum(p*(m[1]+gamma*V[-1][j]) for m,p,j in edges) for a,edges in row.items()} for row in w))
        V.append(tuple(max(row.values()) for row in Q[-1]))
    return V,Q

def interface(w,q):
    """Common legal actions with deterministic receipt update on each fiber.
    Inexact distributions allowed, not claimed as an exact predictor."""
    blocks=[[i for i,x in enumerate(q) if x==s] for s in range(max(q)+1)]
    out=[]
    for block in blocks:
        row={}
        for a in sorted(set.intersection(*(set(w[i]) for i in block))):
            dest=defaultdict(set)
            for i in block:
                for m,p,j in w[i][a]: dest[m].add(q[j])
            if all(len(v)==1 for v in dest.values()):row[a]={m:next(iter(v)) for m,v in dest.items()}
        out.append(row)
    return out

def certify(w,q,V,Q,gamma=F(9,10)):
    menu=interface(w,q)
    if not all(menu): return None
    H=len(V)-1; policy=[None];gaps=[F(0)]; actual=[tuple(F(0) for _ in w)];bound=F(0)
    for t in range(1,H+1):
        choices=[]; worst=F(0)
        for s,actions in enumerate(menu):
            scores={a:max(V[t][i]-Q[t][i][a] for i in range(len(w)) if q[i]==s) for a in actions}
            a=min(scores,key=lambda a:(scores[a],a));choices.append(a);worst=max(worst,scores[a])
        policy.append(tuple(choices));gaps.append(worst);bound=worst+gamma*bound
        actual.append(tuple(sum(p*(m[1]+gamma*actual[-1][j]) for m,p,j in w[i][choices[q[i]]]) for i in range(len(w))))
    loss=max(v-u for v,u in zip(V[-1],actual[-1])); assert 0<=loss<=bound
    return dict(q=q,k=max(q)+1,policy=policy,gaps=gaps,bound=bound,loss=loss,exact=exact(w,q))

def frontier(w,H,gamma=F(9,10)):
    V,Q=solve(w,H,gamma);rows=[]
    for q in partitions(len(w)):
        r=certify(w,q,V,Q,gamma)
        if r is not None:rows.append(r)
    # Minimize a certified worst-case bound, not necessarily true optimum regret.
    return [min((r for r in rows if r['k']<=k),key=lambda r:(r['bound'],r['loss'],r['k'],r['q']),default=None) for k in range(1,len(w)+1)],rows

def extent(R,Y):return frozenset(i for i,row in enumerate(R) if all(row[j] for j in Y))
def intent(R,X):return frozenset(j for j in range(len(R[0])) if all(R[i][j] for i in X))
def subsets(n):return (frozenset(i for i in range(n) if mask>>i&1) for mask in range(1<<n))
def concepts(R):return sorted({(extent(R,intent(R,X)),intent(R,X)) for X in subsets(len(R))},key=lambda c:(len(c[0]),sorted(c[0])))

def safety_kernel(states,actions,good):
    """Perfect-information, adversarial support safety; choices exist before disturbance."""
    K=set(good); layers=[sorted(K)]
    while True:
        N={x for x in K if any(succ and set(succ)<=K for succ in actions[x].values())}
        if N==K:return K,layers,{x:tuple(a for a,succ in actions[x].items() if succ and set(succ)<=K) for x in K}
        K=N;layers.append(sorted(K))

def recover_kernel(actions,K,safe):
    """Guaranteed finite-time recovery into K while staying safe."""
    A=set(K); layers=[sorted(A)]
    while True:
        N=A|{x for x in safe if any(succ and set(succ)<=A for succ in actions[x].values())}
        if N==A:return A,layers
        A=N;layers.append(sorted(A))
