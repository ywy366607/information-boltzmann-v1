"""Finite *information*-graph acceptance contract. Not an unknown-world learner.
Each edge (mark, probability, destination); mark includes receipt,reward,fee.
Labels include all protected predicates (safe, target, any protocol flags).
Exact Fractions. No silent projection of actual evidence or costs.
"""
from fractions import Fraction as F
from collections import defaultdict

def canon(seq):
 d={};return tuple(d.setdefault(x,len(d)) for x in seq)

def validate(rows,labels):
 assert len(rows)==len(labels) and rows
 for row in rows:
  for a,es in row.items():
   assert es and sum(p for m,p,j in es)==1
   assert all(p>0 and 0<=j<len(rows) and m[2]>=0 for m,p,j in es)
   # information state after action and actual visible mark must be unique
   dest={}
   for m,p,j in es:
    assert dest.setdefault(m,j)==j

def signature(row,q,view=lambda m:m):
 out=[]
 for a,es in sorted(row.items(),key=lambda x:repr(x[0])):
  d=defaultdict(F)
  for m,p,j in es:
   v=view(m);assert v[1:]==m[1:], "view must preserve reward/cost marks"
   d[v,q[j]]+=p
  out.append((a,tuple(sorted(((m,p,j) for (m,j),p in d.items()),key=repr))))
 return tuple(out)

def quotient(rows,labels,q,view=lambda m:m):
 assert len(rows)==len(q) and q==canon(q)
 tab={};ls={}
 for i,row in enumerate(rows):
  v=signature(row,q,view);s=q[i]
  if s in tab and (tab[s]!=v or ls[s]!=labels[i]):raise ValueError('incompatible protected effect')
  tab[s]=v;ls[s]=labels[i]
 out=tuple(dict(tab[i]) for i in range(len(tab))); lab=tuple(ls[i] for i in range(len(tab)))
 validate(out,lab)
 return out,lab

def refine(rows,labels,view=lambda m:m):
 validate(rows,labels);q=canon(labels);sizes=[len(set(q))]
 while True:
  z=canon((q[i],signature(row,q,view)) for i,row in enumerate(rows))
  if z==q:return q,sizes
  q=z;sizes.append(len(set(q)))

def pre(rows,Z):return {i for i,row in enumerate(rows) if any(all(j in Z for m,p,j in es) for es in row.values())}
def safety(rows,safe):
 Z=set(safe)
 while True:
  Y=Z&pre(rows,Z)
  if Y==Z:return Z
  Z=Y

def attract(rows,Z,T):
 Y=Z&T;layers=[set(Y)]
 while True:
  N=Y|(Z&pre(rows,Y))
  if N==Y:return Y,layers
  Y=N;layers.append(set(Y))

def recurrent(rows,safe,T):
 Z=set(safe);outer=[]
 while True:
  seed=Z&T&pre(rows,Z);Y,L=attract(rows,Z,seed);outer.append(len(Z))
  if Y==Z:
   rank={i:k for k,layer in enumerate(L) for i in layer if not k or i not in L[k-1]}
   policy={i:next(a for a,es in rows[i].items() if all(j in Z and (rank[i]==0 or rank[j]<rank[i]) for m,p,j in es)) for i in Z}
   return Z,rank,policy,outer
  Z=Y

def dp(rows,H,gamma=F(9,10),domain=None):
 Z=set(range(len(rows))) if domain is None else domain
 V=[{i:F(0) for i in Z}];Q=[None];P=[None]
 for h in range(1,H+1):
  q={i:{a:sum(p*(m[1]+gamma*V[-1][j]) for m,p,j in es) for a,es in rows[i].items() if all(j in Z for m,p,j in es)} for i in Z}
  assert all(q.values())
  Q.append(q);P.append({i:max(v,key=v.get) for i,v in q.items()});V.append({i:q[i][a] for i,a in P[-1].items()})
 return V,Q,P

def evaluate(rows,P,H,gamma=F(9,10),domain=None):
 Z=set(range(len(rows))) if domain is None else domain;v={i:F(0) for i in Z}
 for h in range(1,H+1):v={i:sum(p*(m[1]+gamma*v[j]) for m,p,j in rows[i][P[h][i]]) for i in Z}
 return v

def tv(a,b):return sum(abs(a.get(k,0)-b.get(k,0)) for k in a.keys()|b.keys())/2

def approx_bound(H,gamma,eps,reward_span):
 # uniform TV on joint (reward mark,destination), same menus, 0<=r<=R.
 # delta_h <= gamma delta_{h-1} + eps R sum_{j=0}^{h-1} gamma^j
 d=F(0);span=F(0)
 for h in range(H):span=reward_span+gamma*span;d=gamma*d+eps*span
 return d
