"""Shared marked operators; immutable version references and finite changes."""
from dataclasses import dataclass
import numpy as np
from birth import compose
from joint import propagate,Ticket
WORDS=((0,),(1,),(0,1),(1,0),(0,1,0))
def valid(x):
 return np.all(np.isfinite(x)) and np.min(x)>=0 and np.max(abs(x.sum(axis=(0,2))-1))<1e-10
def frozen(x):
 x=np.array(x,copy=True);assert valid(x);x.flags.writeable=False;return x
@dataclass(frozen=True)
class Expr:
 leaves:tuple
 def matrix(self):
  m=np.eye(self.leaves[0].shape[-1]);
  for x in self.leaves[:-1]:m=m@x.sum(axis=0)
  return np.stack([m@x for x in self.leaves[-1]])
def delta_word(old,new,w):
 r=old.shape[-1];x=np.eye(r);dx=np.zeros((r,r))
 for a in w[:-1]:
  y=old[a].sum(0);dy=new[a].sum(0)-y;dx=dx@y+x@dy+dx@dy;x=x@y
 return np.stack([dx@y+x@dy+dx@dy for y,dy in zip(old[w[-1]],new[w[-1]]-old[w[-1]])])
class Graph:
 def __init__(self,K,protected=(1,)):
  self.atoms=tuple(frozen(x) for x in K);self.protected=frozenset(protected);self.version=0;self.r=K.shape[-1];self.roots=self.make(self.atoms)
 def make(self,atoms):return tuple(Expr(tuple(atoms[i] for i in w)) for w in WORDS)
 def matrix(self):return np.stack([x.matrix() for x in self.roots])
 def edit(self,K,policy='reject'):
  if policy not in ('reject','snapshot'):raise ValueError('policy')
  if len(K)!=len(self.atoms) or any(x.shape!=y.shape for x,y in zip(self.atoms,K)):raise ValueError('interface')
  atoms=tuple(x if np.array_equal(x,y) else frozen(y) for x,y in zip(self.atoms,K));roots=self.make(atoms)
  changed=[i for i in self.protected if not np.array_equal(roots[i].matrix(),self.roots[i].matrix())]
  if changed and policy=='reject':return False
  self.roots=tuple(self.roots[i] if i in self.protected else x for i,x in enumerate(roots));self.atoms=atoms;self.version+=1;return True
class Body:
 def __init__(self,graph,bound=16,session='gob4'):
  self.g=graph;self.bound=bound;self.session=session;self.base=np.ones(graph.r)/graph.r;self.b=self.base.copy();self.pending=[];self.next=0;self.front=0;self.commits=0;self.peak=0
 def issue(self,a):
  if not 0<=a<len(WORDS) or len(self.pending)>=self.bound:raise ValueError('admission')
  t=Ticket(self.next,a,self.g.version,self.session);expr=self.g.roots[a];nxt=propagate(self.b,expr.matrix().sum(0));self.next+=1;self.pending.append([t,expr,None]);self.b=nxt;self.peak=max(self.peak,len(self.pending));return t
 def factor(self,row):
  _,expr,e=row;L=expr.matrix();return L.sum(0) if e is None else L[e]
 def commit(self,t,e):
  j=t.slot-self.front
  if not 0<=j<len(self.pending) or self.pending[j][0]!=t or self.pending[j][2] is not None or e not in (0,1):return False
  # Compute transaction in local variables; contradictions leave live state unchanged.
  pending=[row.copy() for row in self.pending];pending[j][2]=e;base=self.base.copy();front=self.front
  while pending and pending[0][2] is not None:
   base=propagate(base,self.factor(pending.pop(0)));front+=1
  nxt=base.copy()
  for row in pending:nxt=propagate(nxt,self.factor(row))
  self.pending=pending;self.base=base;self.front=front;self.b=nxt;self.commits+=1
  return True
