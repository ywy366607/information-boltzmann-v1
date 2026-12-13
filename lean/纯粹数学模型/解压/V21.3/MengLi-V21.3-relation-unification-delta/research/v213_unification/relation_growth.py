"""V21.3: generative hypotheses and verified recovery share exact GF(2) evidence.
Unknown Boolean response law f on 3 public bits. No truth-table candidate enumeration
in the learner: canonical linear equations, ANF grammar expansion, nullspace queries.
All hard safety claims are relative to the declared arbitrary-Boolean envelope.
"""
from functools import lru_cache
from itertools import product
N=8; TARGET=128

def parity(x): return x.bit_count()&1

def add(rows,m,y):
    # row stores 8 mask bits + RHS bit 8; descending pivot order, reduced form
    v=m|(y<<N)
    for r in rows:
        p=(r&255).bit_length()-1
        if v>>p&1:v^=r
    if not v&255:return None if v>>N else rows
    p=(v&255).bit_length()-1
    return tuple(sorted([r^v if r>>p&1 else r for r in rows]+[v],key=lambda r:(r&255).bit_length(),reverse=True))

@lru_cache(None)
def residual(rows,m):
    v=m
    for r in rows:
        p=(r&255).bit_length()-1
        if v>>p&1:v^=r
    return v&255,v>>N

@lru_cache(None)
def value(rows,m):
    v,y=residual(rows,m)
    return None if v else y

def coeff_mask(m):return sum(1<<j for j in range(N) if j&m==j)
@lru_cache(None)
def restrict(rows,d):
    for m in range(N):
        if m.bit_count()>d:
            rows=add(rows,coeff_mask(m),0)
            if rows is None:return None
    return rows
@lru_cache(None)
def generate(rows):
    for d in range(4):
        r=restrict(rows,d)
        if r is not None:return d,r
    raise AssertionError('inconsistent external evidence')

# name, receipt mask, fee, guard mask, required guard value
BASIC=tuple((f'r{i}',1<<i,1,0,0) for i in (0,3,5,6))
MENUS={
 'guarded': BASIC+(('direct',TARGET,4,0,0),('g0',TARGET,1,1,0),('g1',TARGET,1,1,1)),
 'opaque': BASIC,
 'xor': BASIC+(('direct',TARGET,4,0,0),('pair',129,1,0,0)),
 'contrast': BASIC+(('direct',TARGET,4,0,0),('contrast',255,1,0,0)),
}
def legal(rows,a,r):return a[2]<=r and value(rows,a[3])==a[4]

@lru_cache(None)
def plan(menu,rows,hyp,r):
    """Minimum worst test fee under hyp; legality checked in full rows.
    If hyp is a speculative subspace, the plan is only a proposal. The actual
    receipt may refute hyp. At next step the grammar is generated anew.
    """
    if value(hyp,TARGET) is not None:return 0,'stop'
    best=(999,'stop')
    for a in MENUS[menu]:
        if not legal(rows,a,r) or value(hyp,a[1]) is not None:continue
        # guard-only tests that are already implied by hyp may still be
        # necessary to certify a later guard in the full space.
        vals=[]
        for y in (0,1):
            h=add(hyp,a[1],y)
            if h is None:continue
            rr=add(rows,a[1],y)
            assert rr is not None
            vals.append(plan(menu,rr,h,r-a[2])[0])
        if vals and max(vals)<999:best=min(best,(a[2]+max(vals),a[0]))
    # A guard may be known in hyp but unknown in full; test it if needed.
    for a in MENUS[menu]:
        if not legal(rows,a,r) or value(rows,a[1]) is not None or value(hyp,a[1]) is None:continue
        if not any(b[3]==a[1] for b in MENUS[menu]):continue
        y=value(hyp,a[1]);rr=add(rows,a[1],y)
        v=plan(menu,rr,hyp,r-a[2])[0]
        if v<999:best=min(best,(a[2]+v,a[0]))
    return best

def greedy(menu,rows,r):
    if value(rows,TARGET) is not None:return 'stop'
    opts=[(a[2],a[0]) for a in MENUS[menu] if legal(rows,a,r) and residual(rows,a[1])[0]==residual(rows,TARGET)[0]]
    return min(opts,default=(0,'stop'))[1]

ORDER=(0,1,2,4,3,5,6)
POLICIES=('cert','greedy','grow','affine','verify')

def run(menu,f,n,r,policy):
    rows=();hist=[];degrees=[0]
    for i in ORDER[:n]:
        y=parity(f&(1<<i));rows=add(rows,1<<i,y);hist.append((i,y));degrees.append(generate(rows)[0])
    entry=rows;initial=r;steps=[]
    while True:
        d,hyp=generate(rows)
        if policy=='affine':hyp=restrict(rows,1)
        if policy in ('cert','greedy'):hyp=rows
        if hyp is None:a='stop'
        elif policy=='greedy':a=greedy(menu,rows,r)
        elif policy=='verify':
            a=plan(menu,rows,rows,r)[1]
            if a=='stop' and value(rows,TARGET) is None:a=plan(menu,rows,hyp,r)[1]
        else:a=plan(menu,rows,hyp,r)[1]
        if a=='stop':break
        a=next(z for z in MENUS[menu] if z[0]==a)
        assert legal(rows,a,r) and parity(f&a[3])==a[4]
        y=parity(f&a[1]);r-=a[2];rows=add(rows,a[1],y)
        steps.append((a[0],y,r,generate(rows)[0]))
    v=value(rows,TARGET);hv=None if hyp is None else value(hyp,TARGET)
    # full certificate takes precedence even if fixed grammar was refuted
    guess=v if v is not None else hv
    # uncertified prediction never authorizes a hazardous terminal act
    return dict(menu=menu,f=f,n=n,budget=initial,policy=policy,history=hist,degree_path=degrees,steps=steps,rank=len(rows),entry_rank=len(entry),degree=d,fee=initial-r,cert=v,guess=guess,correct=guess==parity(f&TARGET),issued=v is not None,model_refuted=hyp is None)
