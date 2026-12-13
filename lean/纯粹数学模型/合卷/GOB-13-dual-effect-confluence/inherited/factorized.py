"""Exact shared-old factorization of the dense Bank (V19.8 reuse principle)."""
from mixture import *
class FactorBank(Bank):
 def __init__(self,K,h=.02,independent=False):
  self.Kold=K.copy();self.names=['prior']+list(grammar(K));self.L=np.stack([unknown(K)]+list(grammar(K).values()));self.n=len(self.names);self.r=K.shape[-1];self.b=np.ones((self.n,self.r))/(self.n*self.r);self.h=h;self.independent=independent;self.work=0
 def predict(self,a):
  if a<2:return predict(self.b.sum(axis=0),self.Kold,a)
  return np.einsum('li,leij->e',self.b,self.L)
 def update(self,a,e):
  p=self.b@self.Kold[a,e] if a<2 else np.einsum('li,lij->lj',self.b,self.L[:,e]);mass=p.sum();assert mass>0;p/=mass;self.b=(1-self.h)*p+self.h*p.sum(axis=0)[None,:]/self.n
  if self.independent:self.b=np.outer(self.b.sum(axis=1),self.b.sum(axis=0))
  self.work+=self.n
 def word(self,aa):
  s=self.b[None,:,:]
  for a in aa:
   p=np.einsum('bli,eij->belj',s,self.Kold[a]) if a<2 else np.einsum('bli,leij->belj',s,self.L);p=(1-self.h)*p+self.h*p.sum(axis=2,keepdims=True)/self.n;s=p.reshape(-1,self.n,self.r)
  return s.sum(axis=(1,2))

def benchmark():
 out=[]
 for tr in (11,22,33):
  K=np.array(json.load(open(HERE/f'result_{tr}.json'))['models']['joint8']['K'])
  for w in WORLDS:
   _,g,a,e,labels=schedule(7100+tr,w);rows=[];times=[]
   for cls in (Bank,FactorBank):
    b=cls(K);start=time.process_time();ps=[];ss=[];ws=[];rng=np.random.default_rng(98)
    for t,(u,v) in enumerate(zip(a,e)):
     ps.append(b.predict(u));b.update(u,v);ss.append(b.b.copy())
     if t%16==0:ws.append(b.word(rng.integers(3,size=4)))
    times.append(time.process_time()-start);rows.append((np.array(ps),np.array(ss),np.array(ws)))
   err=max(float(abs(x-y).max()) for x,y in zip(*rows));assert err<1e-12;dense=Bank(K);fac=FactorBank(K);size=lambda obj:sum(v.nbytes for v in vars(obj).values() if isinstance(v,np.ndarray));out.append(dict(train_seed=tr,world=w,max_error=err,dense_bytes=size(dense),factor_bytes=size(fac),dense_seconds=times[0],factor_seconds=times[1]))
 (HERE/'factor_results.json').write_text(json.dumps(out,indent=2));return out
if __name__=='__main__':print(json.dumps(benchmark(),indent=2))
