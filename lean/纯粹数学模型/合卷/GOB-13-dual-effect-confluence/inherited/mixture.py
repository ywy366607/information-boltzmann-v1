"""Joint law-state belief on generated operator bank. V21.4 evidence transport.
An unknown fallback is always present. Static finite declared grammar, not arbitrary birth.
"""
from birth import *

class Bank:
 def __init__(self,K,h=.02,independent=False):
  self.Kold=K.copy();self.names=['prior']+list(grammar(K));self.L=np.stack([unknown(K)]+list(grammar(K).values()));self.n=len(self.names);self.r=K.shape[-1];self.b=np.ones((self.n,self.r))/(self.n*self.r);self.h=h;self.independent=independent;self.ops=np.stack([augment(K,L) for L in self.L]);self.work=0
 def predict(self,a):return np.einsum('li,leij->e',self.b,self.ops[:,a])
 def update(self,a,e):
  p=np.einsum('li,lij->lj',self.b,self.ops[:,a,e]);mass=p.sum();assert mass>0;p/=mass
  # Law switches after action. Shared old coordinate chart by construction.
  self.b=(1-self.h)*p+self.h*p.sum(axis=0)[None,:]/self.n
  if self.independent:self.b=np.outer(self.b.sum(axis=1),self.b.sum(axis=0))
  self.work+=self.n
 def word(self,aa):
  s=self.b[None,:,:]
  for a in aa:
   p=np.einsum('bli,leij->belj',s,self.ops[:,a]);p=(1-self.h)*p+self.h*p.sum(axis=2,keepdims=True)/self.n;s=p.reshape(-1,self.n,self.r)
  return s.sum(axis=(1,2))
 def protected_word(self,aa):return word(self.b.sum(axis=0),self.Kold,aa)

def run_bank(K,g,a,e,labels,w,seed,ind):
 b=Bank(K,independent=ind);q=np.ones(8)/8;loss=[];tv=[];ptrue=[];err=0.;start=time.process_time();rng=np.random.default_rng(311)
 for t,(u,v) in enumerate(zip(a,e)):
  Q=g[labels[t]];p=b.predict(u);loss.append(float(-math.log(p[v])));lab=labels[t];ptrue.append(float(b.b.sum(axis=1)[b.names.index(lab)]) if lab in b.names else None)
  if t%16==0:
   aa=rng.integers(3,size=4);p4=b.word(aa);assert abs(p4.sum()-1)<1e-10 and p4.min()>=0;tv.append([t,float(abs(p4-word(q,Q,aa)).sum()/2)]);aa=rng.integers(2,size=4);err=max(err,float(abs(b.word(aa)-b.protected_word(aa)).max()))
  b.update(u,v);q=propagate(q,Q[u,v])
 return dict(world=w,seed=seed,mode='bank_ind' if ind else 'bank_joint',nll=float(np.mean(loss)),late=float(np.mean(loss[-512:])),post_change=float(np.mean(loss[N//2:N//2+BLOCK])),tv4=float(np.mean([v for t,v in tv])),late_tv4=float(np.mean([v for t,v in tv if t>=N-512])),old_interface_error=err,old_checks=len(tv),work=b.work,actual_receipts=len(a),loss=loss,tv=tv,true_mass=ptrue,seconds=time.process_time()-start,b=b.b.tolist())
if __name__=='__main__':
 out=[]
 for train in (11,22,33):
  K=np.array(json.load(open(HERE/f'result_{train}.json'))['models']['joint8']['K'])
  for w in WORLDS:
   for seed in (7100+train,7200+train):
    _,g,a,e,labels=schedule(seed,w)
    for ind in (False,True):
     r=run_bank(K,g,a,e,labels,w,seed,ind);r['train_seed']=train;out.append(r);print(train,w,seed,r['mode'],round(r['nll'],5),round(r['tv4'],5),flush=True)
 (HERE/'bank_results.json').write_text(json.dumps(out,separators=(',',':')))
