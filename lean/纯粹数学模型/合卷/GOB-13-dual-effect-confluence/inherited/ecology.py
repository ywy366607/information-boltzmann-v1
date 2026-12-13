"""GOB-5: joint measure on versioned expression graphs; rectangular structural transport.
No retrospective use of a receipt as a new transition. Candidate fitting is proposal,
not likelihood evidence. All updates happen through one ordered factor chain.
"""
from dataclasses import dataclass
import numpy as np
from algebra import Expr, WORDS, frozen, valid
from joint import Ticket

@dataclass(eq=False,frozen=True)
class Model:
    name:int
    A:np.ndarray
    B:np.ndarray
    escape:object=None
    def __post_init__(self):
        atoms=(self.A,self.B)
        roots=tuple(Expr(tuple(atoms[a] for a in w)) for w in WORDS)
        object.__setattr__(self,'roots',roots)
        # Cache derived macro kernels, explicitly counted as storage. B is shared.
        Q=tuple(self.escape if a==2 and self.escape is not None else atoms[a] if a<2 else frozen(x.matrix()) for a,x in enumerate(roots))
        object.__setattr__(self,'Q',Q)
        U=tuple(x.sum(0) for x in Q)
        for x in U:x.flags.writeable=False
        object.__setattr__(self,'U',U)
    def arrays(self):return (*self.Q,*self.U)
    def apply(self,b,a,e):return b@(self.U[a] if e is None else self.Q[a][e])

@dataclass(eq=False,frozen=True)
class LazyModel:
    name:int
    A:np.ndarray
    B:np.ndarray
    escape:object=None
    def __post_init__(self):
        atoms=(self.A,self.B);object.__setattr__(self,"roots",tuple(Expr(tuple(atoms[i] for i in w)) for w in WORDS));u=tuple(x.sum(0) for x in atoms)
        for x in u:x.flags.writeable=False
        object.__setattr__(self,"marginal",u)
        if self.escape is not None:
            u=self.escape.sum(0);u.flags.writeable=False;object.__setattr__(self,"esc_u",u)
    @property
    def Q(self):return tuple(self.escape if a==2 and self.escape is not None else self.roots[a].matrix() for a in range(len(WORDS)))
    @property
    def U(self):return tuple(x.sum(0) for x in self.Q)
    def apply(self,b,a,e):
        if a==2 and self.escape is not None:return b@(self.esc_u if e is None else self.escape[e])
        w=WORDS[a];atoms=(self.A,self.B)
        for k in w[:-1]:b=b@self.marginal[k]
        return b@(self.marginal[w[-1]] if e is None else atoms[w[-1]][e])
    def arrays(self):return (self.A,self.B,*self.marginal)+(() if self.escape is None else (self.escape,self.esc_u))

@dataclass(frozen=True)
class Issue:
    ticket:Ticket
    models:tuple
    hazard:float
    e:object=None
    def apply(self,b):
        y=np.stack([g.apply(x,self.ticket.action,self.e) for x,g in zip(b,self.models)])
        return (1-self.hazard)*y+self.hazard*y.sum(0)[None,:]/len(y)
    def dense(self):
        m=len(self.models);r=self.models[0].A.shape[-1];H=(1-self.hazard)*np.eye(m)+self.hazard/m
        return np.block([[H[i,j]*(g.U[self.ticket.action] if self.e is None else g.Q[self.ticket.action][self.e]) for j in range(m)] for i,g in enumerate(self.models)])

@dataclass(frozen=True)
class Edit:
    before:tuple
    after:tuple
    T:np.ndarray
    def apply(self,b):return self.T.T@b
    def dense(self):return np.kron(self.T,np.eye(self.before[0].A.shape[-1]))

def norm(y):
    s=y.sum()
    if not np.isfinite(s) or s<=0 or y.min() < 0:raise ValueError('contradiction')
    return y/s

class Body:
    def __init__(self,K,hazard=.015,cap=3,session='gob5',audit=False,lazy=False):
        self.Model=LazyModel if lazy else Model;self.B=frozen(K[1]);self.models=(self.Model(0,frozen(K[0]),self.B),);self.r=K.shape[-1];self.base=np.ones((1,self.r))/self.r;self.b=self.base.copy();self.rows=[];self.next=0;self.version=0;self.serial=1;self.session=session;self.hazard=hazard;self.cap=cap;self.commits=0;self.rejects=0;self.ops=0;self.peak=0;self.peak_bytes=0;self.peak_versions=0;self.births=0;self.releases=0;self.audit=[] if audit else None;self.protect_error=0.;self.max_mass_error=0.;self.observe_peak()
    def observe_peak(self):
        versions={id(g):g for g in self.models}
        arrays={id(x):x for x in (self.base,self.b,self.B)}
        for row in self.rows:
            gs=row.models if isinstance(row,Issue) else row.before+row.after
            versions.update((id(g),g) for g in gs)
            if isinstance(row,Edit):arrays[id(row.T)]=row.T
        for g in versions.values():arrays.update((id(x),x) for x in g.arrays())
        self.peak=max(self.peak,len(self.rows));self.peak_versions=max(self.peak_versions,len(versions));self.peak_bytes=max(self.peak_bytes,sum(x.nbytes for x in arrays.values()))
    def advance(self,b,row):
        self.ops+=len(b) if isinstance(row,Issue) else len(row.before)*len(row.after)
        return norm(row.apply(b))
    def issue(self,a):
        if a not in range(len(WORDS)) or len(self.rows)>=32:raise ValueError('admission')
        t=Ticket(self.next,a,self.version,self.session);row=Issue(t,self.models,self.hazard);new=self.advance(self.b,row);self.rows.append(row);self.b=new;self.next+=1
        if self.audit is not None:self.audit.append(row)
        self.observe_peak();return t
    def settle(self,t,e):
        if e not in (0,1):self.rejects+=1;return False
        j=next((j for j,x in enumerate(self.rows) if isinstance(x,Issue) and x.ticket==t and x.e is None),None)
        if j is None:self.rejects+=1;return False
        rows=self.rows.copy();old=rows[j];rows[j]=Issue(old.ticket,old.models,old.hazard,e);updated=rows[j];base=self.base.copy()
        # Compact both closed actual factors and internal structural factors.
        while rows and (isinstance(rows[0],Edit) or rows[0].e is not None):base=self.advance(base,rows.pop(0))
        b=base.copy()
        for row in rows:b=self.advance(b,row)
        self.rows,self.base,self.b=rows,base,b;self.commits+=1
        if self.audit is not None:
            q=next(i for i,x in enumerate(self.audit) if isinstance(x,Issue) and x.ticket==t);self.audit[q]=updated
        self.observe_peak();return True
    def make(self,K,free=None):
        if not np.array_equal(K[1],self.B):raise ValueError('protected B changed')
        g=self.Model(self.serial,frozen(K[0]),self.B,None if free is None else frozen(free));self.serial+=1;return g
    def birth(self,g,rho=.15):
        before=self.models;old=self.b.copy();m=len(before)
        if self.cap==1:after=(g,);T=np.ones((m,1))
        else:
            # Keep the original as a regeneration route; release lowest mass noninitial version.
            keep=list(range(m));
            if m==self.cap:keep.remove(min(range(1,m),key=lambda i:(self.b[i].sum(),before[i].name)))
            after=tuple(before[i] for i in keep)+(g,);T=np.zeros((m,len(after)))
            for i in range(m):
                if i in keep:T[i,keep.index(i)]=1-rho;T[i,-1]=rho
                else:T[i,-1]=1.
        T.flags.writeable=False;row=Edit(before,after,T);new=self.advance(self.b,row)
        err=float(abs(old.sum(0)-new.sum(0)).max());assert err<1e-12;self.max_mass_error=max(self.max_mass_error,err)
        # Protected action kernel B is common to all before/after versions, hence all B words hold.
        p=old.sum(0)@self.B[1]@np.ones(self.r);q=new.sum(0)@self.B[1]@np.ones(self.r);self.protect_error=max(self.protect_error,abs(p-q));assert all(x.B is self.B for x in after)
        self.models=after;self.b=new;self.version+=1;self.births+=1;self.releases+=m+1-len(after)
        if self.rows:self.rows.append(row)
        else:self.base=new.copy()
        if self.audit is not None:self.audit.append(row)
        self.observe_peak()
    def forecast(self,a,b=None):
        b=self.b if b is None else b;return np.array([sum(g.apply(x,a,e).sum() for x,g in zip(b,self.models)) for e in (0,1)])
    def word(self,aa):
        states=[self.b]
        for a in aa:
            nxt=[]
            for b in states:
                for e in (0,1):
                    y=np.stack([g.apply(x,a,e) for x,g in zip(b,self.models)]);nxt.append((1-self.hazard)*y+self.hazard*y.sum(0)[None,:]/len(y))
            states=nxt
        return np.array([x.sum() for x in states])
    def dense_audit(self):
        x=np.ones(self.r)/self.r
        for row in self.audit:x=norm(x@row.dense())
        return float(abs(x.reshape(self.b.shape)-self.b).max())
