import numpy as np
from itertools import combinations
# Fixed world: 12 tasks, learned linear functions, each child = sum of parent functions + innovation.
P=[[],[],[],[0],[0],[1],[2],[3,4],[3,5],[6],[7,8],[9]]
N=12; d=64; budgets=[4,8,16,32,64,128,256]; threshold=.025
noise=np.array([.10,.03,.05,.09,.07,.04,.06,.08,.05,.04,.09,.06])
def world(seed):
 r=np.random.default_rng(seed); w=[]
 for i,p in enumerate(P):
  z=r.normal(size=d);z/=np.linalg.norm(z)
  w.append(z if not p else sum(w[j] for j in p)/len(p)+.12*z)
 X=r.normal(size=(N,256,d)); Y=np.einsum('nid,nd->ni',X,w)+r.normal(size=(N,256))*noise[:,None]
 return np.array(w),X,Y
# Bayesian/ridge residual fitting; same estimator in every arm. Test risk exact under isotropic Gaussian inputs.
def fit(X,y,prior,n):
 a=X[:n]; return prior+a.T@np.linalg.solve(a@a.T+np.eye(n)*.1,y[:n]-a@prior) if n<d else prior+np.linalg.solve(a.T@a+np.eye(d)*.1,a.T@(y[:n]-a@prior))
def learn(w,X,y,prior):
 for n in [0]+budgets:
  v=fit(X,y,prior,n) if n else prior.copy()
  if np.sum((v-w)**2)<=threshold:return n,v,True
 return 256,v,False
# D scores measured on separate calibration worlds, using learned (not true) parent estimates.
M=np.zeros((N,N)); cal_cost=0
for seed in range(8):
 w,X,Y=world(seed); base=[learn(w[i],X[i],Y[i],np.zeros(d)) for i in range(N)]
 cal_cost+=sum(a[0] for a in base)
 for i in range(N):
  for j in range(N):
   if i==j:continue
   c,_,_=learn(w[j],X[j],Y[j],base[i][1]/max(1,len(P[j])))
   M[i,j]+=base[j][0]-c;cal_cost+=c
M/=8

def order(mode,r):
 if mode=='A':return list(r.permutation(N))
 if mode=='B':return list(np.argsort(noise))
 out=[]
 while len(out)<N:
  avail=[i for i in range(N) if i not in out and set(P[i])<=set(out)]
  out.append(min(avail,key=lambda i:(-sum(max(0,M[i,j]) for j in range(N) if j not in out and j!=i),i) if mode=='D' else (len(P[i]),noise[i],i)))
 return out
results={}
for body in ['scratch','reuse','shuffled']:
 for mode in 'ABCD':
  rows=[]
  for seed in range(100,132):
   w,X,Y=world(seed);r=np.random.default_rng(seed); mem={}; costs=[]; ok=[]; child=[]
   for i in order(mode,r):
    p=[j for j in P[i] if j in mem]
    if body=='shuffled' and p:p=list(r.choice(list(mem),size=len(p),replace=False))
    prior=sum((mem[j] for j in p),np.zeros(d))/max(1,len(P[i])) if body!='scratch' else np.zeros(d)
    c,v,s=learn(w[i],X[i],Y[i],prior);mem[i]=v;costs.append(c);ok.append(s)
    if P[i]:child.append(c)
   rows.append([sum(costs),np.mean(ok),np.mean(child)])
  results[body,mode]=np.array(rows)
  print(body,mode,np.mean(rows,axis=0).round(3),flush=True)
print('calibration examples',cal_cost,'C/D orders',order('C',np.random.default_rng(0)),order('D',np.random.default_rng(0)))
for m in 'ABCD':
 delta=results['scratch',m][:,0]-results['reuse',m][:,0]; print('paired savings',m,delta.mean(), 'SE',delta.std(ddof=1)/np.sqrt(len(delta)))
