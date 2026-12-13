"""GOB-3: birth of a new marked operator from old operators and real evidence."""
import numpy as np,itertools,math,json,time
from pathlib import Path
from joint import joint,predict,propagate,word,Body,Ticket
from gob1_reference import kernel
HERE=Path(__file__).resolve().parent
WORDS=tuple(w for n in (1,2,3) for w in itertools.product(range(2),repeat=n))
MODES=('prior','reuse','scratch','hybrid'); WORLDS=('composition','outside','switch','return')
N=2048; BLOCK=256; TRAIN=192; PENALTY=.002

def compose(K,w):
 M=np.eye(K.shape[-1])
 for a in w[:-1]:M=M@K[a].sum(axis=0)
 return np.stack([M@L for L in K[w[-1]]])
def augment(K,L):
 assert np.min(L)>=0 and np.max(abs(L.sum(axis=(0,2))-1))<1e-10
 return np.concatenate([K,L[None]],axis=0)
def unknown(K):return np.broadcast_to(K.sum(axis=(0,1))[None]/4,(2,*K.shape[-2:])).copy()
def grammar(K):return {''.join(map(str,w)):compose(K,w) for w in WORDS}
def world_new(K,seed):
 rng=np.random.default_rng(seed+173);r=K.shape[-1];P=np.zeros((2,r,r));perm=rng.permutation(r);em=rng.uniform(.04,.96,r)
 for i in range(r):
  P[:,i,:]=np.array([1-em[i],em[i]])[:,None]*.08/r;P[:,i,perm[i]]+=np.array([1-em[i],em[i]])*.92
 return P
def schedule(seed,world):
 K=joint(np.stack([kernel(),kernel(True)]),.012);g={'011':augment(K,compose(K,(0,1,1))),'10':augment(K,compose(K,(1,0))),'outside':augment(K,world_new(K,seed))};labels=['outside' if world=='outside' else '10' if (world=='switch' and t>=N//2) or (world=='return' and N//4<=t<3*N//4) else '011' for t in range(N)];rng=np.random.default_rng(seed+773);a=rng.integers(3,size=N);e=[];z=int(rng.integers(8));u=rng.random(N)
 for t,v in enumerate(a):
  k=min(15,np.searchsorted(np.cumsum(g[labels[t]][v,:,z,:].reshape(-1)),u[t]));y,z=divmod(k,8);e.append(y)
 return K,g,a,np.array(e),labels

def filter_block(K,b,a,e):
 b=b.copy();loss=0.
 for u,v in zip(a,e):
  x=b@K[u,v];p=x.sum();loss-=math.log(p);b=x/p
 return loss,b

def fit_new(K,initial,b,a,e,iters=6):
 L=initial.copy();r=len(b);n=len(a);F=np.empty((n+1,r));sc=np.empty(n)
 for _ in range(iters):
  Q=augment(K,L);F[0]=b
  for t,(u,v) in enumerate(zip(a,e)):
   x=F[t]@Q[u,v];sc[t]=x.sum();F[t+1]=x/sc[t]
  back=np.ones(r);cnt=np.ones_like(L)*.05
  for t in range(n-1,-1,-1):
   u,v=a[t],e[t];M=Q[u,v];bwd=back/sc[t]
   if u==2:cnt[v]+=M*np.outer(F[t],bwd)
   back=M@bwd
  L=cnt/cnt.sum(axis=(0,2),keepdims=True)
 return L,2*n*iters

class VersionedBody(Body):
 def __init__(self,K):super().__init__(K,bound=32,session='birth');self.old=K[:2].copy()
 def issue(self,a):
  if len(self.pending)>=self.bound or not 0<=a<len(self.K):raise ValueError('invalid admission')
  t=Ticket(self.next,int(a),self.version,self.session);self.next+=1;self.pending.append([t,None]);self.b=self._step(self.b,self.K[a].sum(axis=0));self.peak=max(self.peak,len(self.pending));return t
 def revise(self,L):
  if self.pending:raise ValueError('unsettled frontier')
  K=augment(self.old,L);assert np.array_equal(K[:2],self.old);K.flags.writeable=False;self.K=K;self.version+=1

def select(K,mode,active,active_name,b,a,e):
 start=time.process_time();at,et=a[:TRAIN],e[:TRAIN];av,ev=a[TRAIN:],e[TRAIN:];candidates={'incumbent':active};ops=0;train_scores={}
 if mode in ('reuse','hybrid'):
  g=grammar(K)
  for name,L in g.items():
   s,_=filter_block(augment(K,L),b,at,et);train_scores[name]=s;ops+=len(at)
  for name in sorted(g,key=lambda n:(train_scores[n],n))[:3]:candidates[name]=g[name]
 if mode in ('scratch','hybrid'):
  L,steps=fit_new(K,unknown(K),b,at,et);ops+=steps;candidates['scratch']=L
 scores={}
 for name,L in candidates.items():
  Q=augment(K,L);_,mid=filter_block(Q,b,at,et);loss,end=filter_block(Q,mid,av,ev);ops+=len(a);scores[name]=loss/len(av)
 winner=min(scores,key=lambda n:(scores[n]+(0 if n=='incumbent' else PENALTY),n))
 return (active_name if winner=='incumbent' else winner),candidates[winner],dict(winner=winner,scores=scores,train_scores=train_scores,work=ops,seconds=time.process_time()-start)

def run(K,g,a,e,labels,world,seed,mode):
 b=VersionedBody(augment(K,unknown(K)));active='prior';anchor=b.b.copy();loss=[];joint_err=[];old_err=[];edits=[];q=np.ones(8)/8;work=0;rng=np.random.default_rng(311);start=time.process_time();check=0
 for t,(u,v) in enumerate(zip(a,e)):
  Q=g[labels[t]];p=predict(b.b,b.K,u);loss.append(float(-math.log(p[v])))
  if t%16==0:
   aa=rng.integers(3,size=4);p4=word(b.b,b.K,aa);q4=word(q,Q,aa);assert p4.min()>=0 and abs(p4.sum()-1)<1e-10;joint_err.append([t,float(abs(p4-q4).sum()/2)])
   aa=rng.integers(2,size=4);old_err.append(float(abs(word(b.b,b.K,aa)-word(b.b,K,aa)).sum()/2));check+=1
  ticket=b.issue(int(u));assert b.commit(ticket,int(v));q=propagate(q,Q[u,v]);assert not b.pending
  if (t+1)%BLOCK==0 and mode!='prior':
   name,L,info=select(K,mode,b.K[2],active,anchor,a[t+1-BLOCK:t+1],e[t+1-BLOCK:t+1]);work+=info['work'];changed=not np.array_equal(L,b.K[2]);oldb=b.b.copy();version=b.version
   if changed:b.revise(L)
   assert np.array_equal(oldb,b.b) and np.array_equal(b.K[:2],K)
   edits.append(dict(t=t+1,old=active,new=name,changed=bool(changed),version_before=version,version_after=b.version,**info));active=name;anchor=b.b.copy()
 return dict(world=world,seed=seed,mode=mode,nll=float(np.mean(loss)),late=float(np.mean(loss[-512:])),post_change=float(np.mean(loss[N//2:N//2+BLOCK])),tv4=float(np.mean([v for t,v in joint_err])),late_tv4=float(np.mean([v for t,v in joint_err if t>=N-512])),old_interface_error=max(old_err),old_checks=check,work=work,actual_receipts=b.commits,edits=edits,loss=loss,tv=joint_err,seconds=time.process_time()-start,K=b.K.tolist(),b=b.b.tolist())

def main():
 out=[]
 for train in (11,22,33):
  K=np.array(json.load(open(HERE/f'result_{train}.json'))['models']['joint8']['K'])
  for world in WORLDS:
   for seed in (7100+train,7200+train):
    _,g,a,e,labels=schedule(seed,world)
    for mode in MODES:
     r=run(K,g,a,e,labels,world,seed,mode);r['train_seed']=train;out.append(r);print(train,seed,world,mode,round(r['nll'],4),round(r['late_tv4'],4),r['edits'][-1]['new'] if r['edits'] else '-',flush=True)
  (HERE/'birth_results.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':main()
