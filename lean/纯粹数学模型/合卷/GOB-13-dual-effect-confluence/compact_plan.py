"""Exact query-specific quotient of marked kernels; V21.7/GOB8 interval refinement.
No posterior rows are deleted or merged. Grouping is temporary and keyed by immutable node identity.
"""
from confluence import *
from dataclasses import dataclass

@dataclass
class Stats:
    work:int=0
    additions:int=0
    pairs:int=0
    groups:int=0

def aggregate(b,keys,stats):
    out={}
    for k,x in zip(keys,b):
        if k in out:
            out[k]+=x;stats.additions+=len(x)
        else:out[k]=x.copy()
    return out

def contributions(b,models,target,menu,stats):
    n=len(models[0].nodes);nodes=[g.nodes for g in models];mass=float(b.sum());direct=np.zeros(n);branch=np.zeros((len(menu),2,n))
    for a in range(n):
        for k,x in aggregate(b,[v[a] for v in nodes],stats).items():
            direct[a]+=REWARD*(x@k.L[target]).sum()-COST[a]*x.sum();stats.work+=1
    for j,p in enumerate(menu):
        for a in range(n):
            for (k,l),x in aggregate(b,[(v[p],v[a]) for v in nodes],stats).items():
                stats.pairs+=1
                for e in (0,1):
                    z=x@k.L[e];branch[j,e,a]+=REWARD*(z@l.L[target]).sum()-COST[a]*z.sum();stats.work+=2
    return np.concatenate([direct,*[(v[0,:,None]+v[1,None,:]-COST[p]*mass).ravel() for p,v in zip(menu,branch)]])

def plan(b,models,target,budget,mode='full'):
    n=len(models[0].nodes);menu=tuple(p for p in range(n) if COST[p]<=budget)
    programs=[(None,a,a) for a in range(n)]+[(p,a,c) for p in menu for a in range(n) for c in range(n)]
    low=np.array([-COST[a] if p is None else -COST[p]-max(COST[a],COST[c]) for p,a,c in programs]);high=np.array([REWARD-COST[a] if p is None else REWARD-COST[p]-min(COST[a],COST[c]) for p,a,c in programs]);st=Stats();trace=[]
    if mode=='full': groups=[np.arange(len(b))]
    else:
        # Same C blocks used in the historical conditional structural transport.
        assert len(b)%8==0;groups=list(np.arange(len(b)).reshape(8,-1));groups.sort(key=lambda ix:-b[ix].sum())
    s=np.zeros(len(programs));rem=1.;choice=None
    for ix in groups:
        st.groups+=1;s+=contributions(b[ix],[models[i] for i in ix],target,menu,st);rem=max(0.,rem-float(b[ix].sum()));l=s+rem*low;u=s+rem*high
        choice=int(l.argmax());gap=max(0.,float(np.delete(u,choice).max()-l[choice]));trace.append(dict(mass=rem,choice=choice,gap=gap,work=st.work,lower=float(l[choice]),upper=float(u[choice])))
        # GOB8 certificate, strict separation to preserve old tie rule. No early
        # exit in full. Economic tolerance is measured, not claimed exact.
        if mode=='cert' and rem>1e-14 and l[choice]>np.delete(u,choice).max()+1e-12:break
        if mode=='economic' and rem>1e-14 and gap<=RATE*max(1,st.work/st.groups):break
    # Historical tie policy: direct first, then probe order; within probe choose
    # each mark's first maximizing action. Full scores use the same 1e-12 tolerance.
    if rem<1e-14:
        i=int(s[:n].argmax());choice=i
        for j,p in enumerate(menu):
            k=n+j*n*n;v=s[k:k+n*n].reshape(n,n);a=int(v[:,0].argmax());c=int(v[0,:].argmax());candidate=k+a*n+c
            if s[candidate]>s[choice]+1e-12:choice=candidate
    p,a,c=programs[choice];value=float(s[choice]+rem*low[choice]);gap=max(0.,float(np.delete(s+rem*high,choice).max()-value));return (value,p,a,c),dict(mode=mode,work=st.work,additions=st.additions,pairs=st.pairs,groups=st.groups,remaining=rem,gap=gap,trace=trace,programs=programs,scores=s.tolist())

class CompactBody(ReopenBody):
    def plan(self,target,budget,allow_probe):
        best,rec=plan(self.b,self.models,target,budget if allow_probe else 0,self.compact_mode);self.plan_work+=rec['work'];self.last_plan=rec;return best,[],[]

class CompactLifecycle(Lifecycle):
    def plan_primary(self,target,budget):
        g=self.g;m=self.n+self.k;models=tuple(g.models[i*m+j] for i in range(8) for j in range(self.n));best,rec=plan(self.views()[0],models,target,budget,g.compact_mode);g.plan_work+=rec['work'];g.last_plan=rec;return best,[],[]
