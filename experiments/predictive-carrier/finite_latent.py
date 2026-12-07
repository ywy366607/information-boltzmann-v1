"""Exact compiler of test-closed finite rational process charts.

A kernel is column-oriented: x' = K x. Labels may select observation
branches, controlled operations, or typed edits. Inapplicable branches
have zero mass. Which labels are actual/authorized is enforced by the
source model, not inferred from probabilities.
"""
from fractions import Fraction as Q


def mv(m, v):
    return tuple(sum(a*b for a, b in zip(row, v, strict=True)) for row in m)


def mm(m, n):
    cols = list(zip(*n))
    return tuple(tuple(sum(a*b for a, b in zip(row,c,strict=True)) for c in cols) for row in m)


class Basis:
    def __init__(self, width):
        self.width = width
        self.rows = []
        self.elimination = []

    def residual(self, v):
        r=list(map(Q,v))
        if len(r)!=self.width: raise ValueError('inconsistent chart dimension')
        out=[Q(0)]*len(self.rows)
        for i, row, transform in self.elimination:
            x=r[i]
            r=[a-x*b for a,b in zip(r,row,strict=True)]
            for j,c in enumerate(transform):
                out[j]+=x*c
        return r,out

    def insert(self, v):
        r,used=self.residual(v)
        i=next((i for i,x in enumerate(r) if x),None)
        if i is None:return False
        x=r[i]
        self.elimination.append((i,tuple(a/x for a in r),tuple([-a/x for a in used]+[1/x])))
        self.rows.append(tuple(map(Q,v)))
        return True

    def express(self,v):
        r,c=self.residual(v)
        if any(r):raise ValueError('row cannot descend to this chart')
        return tuple(c)


def close_tests(observations, kernels):
    """Close observable rows under every supplied legal command branch.

    Exact finite arithmetic, at most n independent rows. Returns P,R,T
    satisfying O=RP and P K=T[K] P. The zeroth observation is normally
    all-ones (the retained mass). Kernels here are nonnegative and
    sub-stochastic, which is checked, but the reduced coordinates need
    not themselves be a probability distribution.
    """
    obs=tuple(tuple(map(Q,row)) for row in observations)
    if not obs or not obs[0]:raise ValueError('need a nonempty observation')
    n=len(obs[0])
    k={name:tuple(tuple(map(Q,r)) for r in m) for name,m in kernels.items()}
    for m in k.values():
        if len(m)!=n or any(len(row)!=n for row in m):
            raise ValueError('kernel is not square on the declared chart')
        if any(x<0 for r in m for x in r) or any(sum(col)>1 for col in zip(*m)):
            raise ValueError('not a sub-stochastic kernel')
    b=Basis(n)
    for v in obs:b.insert(v)
    i=0
    while i<len(b.rows):
        v=b.rows[i]
        for m in k.values(): b.insert(mm((v,),m)[0])
        i+=1
    p=tuple(b.rows)
    if not p:raise ValueError('need a nonzero observation, e.g. retained mass')
    read=tuple(b.express(v) for v in obs)
    step={a:tuple(b.express(row) for row in mm(p,m)) for a,m in k.items()}
    assert mm(read,p)==obs
    assert all(mm(step[a],p)==mm(p,k[a]) for a in k)
    return p,read,step


def cross_chart(old_p, edit_kernel, new_p):
    """Return the exact migration matrix or reject a lossy old chart."""
    b=Basis(len(old_p[0]))
    if not all(b.insert(r) for r in old_p):
        raise ValueError('old chart rows must be independent')
    targets=mm(new_p,edit_kernel)
    t=tuple(b.express(r) for r in targets)
    assert mm(t,old_p)==targets
    return t
