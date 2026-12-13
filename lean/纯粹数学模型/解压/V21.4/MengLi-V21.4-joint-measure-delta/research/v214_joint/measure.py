"""One finite marked-kernel contract. Exact rational, row convention.
Unnormalized measures carry branch mass; normalized beliefs carry conditional state.
No external evidence is created by preview or composition.
"""
from fractions import Fraction as F
from collections import defaultdict


def canon(d):
    if any(p < 0 for p in d.values()): raise ValueError('negative mass')
    return tuple(sorted((x,F(p)) for x,p in d.items() if p))


def normalize(mu):
    z=sum((p for x,p in mu),F(0))
    if not z: raise ValueError('impossible receipt / empty model')
    return z,tuple((x,p/z) for x,p in mu)


def push(mu,row,mark):
    out=defaultdict(F)
    for x,w in mu:
        for e,p,y in row(x):
            if e==mark:out[y]+=w*p
    return canon(out)


def branches(mu,row):
    # A partial action is illegal if unavailable in ANY supported state.
    out=defaultdict(lambda:defaultdict(F))
    for x,w in mu:
        es=tuple(row(x))
        if not es:return ()
        if sum((p for e,p,y in es),F(0))!=1 or any(p<0 for e,p,y in es):raise ValueError('invalid kernel')
        for e,p,y in es:out[e][y]+=w*p
    return tuple((e,*normalize(canon(d))) for e,d in sorted(out.items()) if any(d.values()))


def observe(mu,row,e):
    bs={m:(z,b) for m,z,b in branches(mu,row)}
    if e not in bs:raise ValueError('invalid or impossible receipt')
    return bs[e]


def bind_rows(first,continuation):
    # conditional two-step program; next row depends only on first public mark.
    # Joint marks retained; undefined if any positive branch illegal
    def row(x):
        out=defaultdict(F)
        es=tuple(first(x))
        if not es:return ()
        for e,p,y in es:
            if not p:continue
            es2=tuple(continuation(e)(y))
            if not es2:return ()
            for f,q,z in es2:out[(e,f),z]+=p*q
        return tuple((m,p,z) for (m,z),p in sorted(out.items()) if p)
    return row


def compose_rows(first,second):
    return bind_rows(first,lambda e:second)

def marginal(mu,q):
    d=defaultdict(F)
    for x,p in mu:d[q(x)]+=p
    return canon(d)


def certificate(mu,q):
    if not mu:raise ValueError('empty support is not a certificate')
    m=marginal(mu,q)
    return m[0][0] if len(m)==1 else None


def likelihood_row(lik):
    return lambda x:((0,1-F(lik(x)),x),(1,F(lik(x)),x))


def marked_quotient(states,actions,getrow,q):
    """Check exact controlled lumpability, including availability and mark/destination coupling.
    q is a candidate compression, not assumed to be sound. Return quotient rows or fail.
    """
    table={}
    for x in states:
        for a in actions:
            d=defaultdict(F);es=tuple(getrow(a)(x))
            for e,p,y in es:d[e,q(y)]+=p
            sig=tuple((e,p,j) for (e,j),p in sorted(d.items()) if p)
            key=(q(x),a)
            if key in table and table[key]!=sig:raise ValueError('compression violates marked kernel')
            table[key]=sig
    return lambda a:lambda s:table[s,a]
