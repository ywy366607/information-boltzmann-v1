"""A model-space edit is a mass-preserving generative map, not a new observation.
Proposals fit past data, validated on subsequently arriving real receipts.
"""
from mixture import *

class Growing(Bank):
 def __init__(self,K,with_grammar=True,h=.02):
  super().__init__(K,h);self.born=0;self.dropped=0;self.proposal_work=0;self.edits=[]
  if not with_grammar:
   self.names=self.names[:1];self.L=self.L[:1];self.ops=self.ops[:1];self.n=1;self.b=self.b.sum(axis=0,keepdims=True)
 def birth(self,L,t,share=.15,cap=2):
  old=self.b.sum(axis=0).copy();before=self.n;retired=None
  if sum(n.startswith('born') for n in self.names)>=cap:
   j=min((i for i,n in enumerate(self.names) if n.startswith('born')),key=lambda i:self.b[i].sum());retired=self.names[j];m=self.b[j].copy();self.b=np.delete(self.b,j,axis=0);self.L=np.delete(self.L,j,axis=0);self.names.pop(j);self.b+=m[None,:]/len(self.names);self.dropped+=1
  new=share*self.b.sum(axis=0);self.b=np.concatenate([self.b*(1-share),new[None]],axis=0);self.names.append(f'born{t}');self.L=np.concatenate([self.L,L[None]],axis=0);self.n=len(self.names);self.ops=np.stack([augment(self.Kold,q) for q in self.L]);self.born+=1
  err=float(abs(old-self.b.sum(axis=0)).max());assert err<1e-12 and abs(self.b.sum()-1)<1e-12
  self.edits.append(dict(t=t,before=before,after=self.n,retired=retired,marginal_error=err))

def run_grow(K,g,a,e,labels,w,seed,with_grammar):
 b=Growing(K,with_grammar);q=np.ones(8)/8;loss=[];tv=[];rng=np.random.default_rng(311);start=time.process_time();anchor=b.b.sum(axis=0);candidate=None;closs=0.;cb=None;train_records=[];proposals=[];err=0.;peak=b.n
 for t,(u,v) in enumerate(zip(a,e)):
  Q=g[labels[t]];p=b.predict(u);loss.append(float(-np.log(p[v])))
  if t%16==0:
   aa=rng.integers(3,size=4);p4=b.word(aa);assert p4.min()>=0 and abs(p4.sum()-1)<1e-10;tv.append([t,float(abs(p4-word(q,Q,aa)).sum()/2)]);aa=rng.integers(2,size=4);err=max(err,float(abs(b.word(aa)-b.protected_word(aa)).max()))
  if candidate is not None:
   x=cb@candidate[u,v];closs-=math.log(x.sum());cb=x/x.sum();b.proposal_work+=1
  b.update(u,v);q=propagate(q,Q[u,v]);j=t%BLOCK
  if j<TRAIN:train_records.append((u,v))
  if j==TRAIN-1:
   ar=np.array(train_records);L,work=fit_new(K,unknown(K),anchor,ar[:,0],ar[:,1]);b.proposal_work+=work;candidate=augment(K,L);cb=b.b.sum(axis=0).copy();closs=0.
  if j==BLOCK-1:
   incumbent=float(np.mean(loss[-(BLOCK-TRAIN):]));proposal=closs/(BLOCK-TRAIN);accept=proposal+.01<incumbent;proposals.append(dict(t=t+1,incumbent=incumbent,proposal=proposal,accept=bool(accept)))
   if accept:b.birth(candidate[2],t+1)
   peak=max(peak,b.n);candidate=None;anchor=b.b.sum(axis=0).copy();train_records=[]
 return dict(world=w,seed=seed,mode='grow' if with_grammar else 'grow_nogrammar',nll=float(np.mean(loss)),late=float(np.mean(loss[-512:])),post_change=float(np.mean(loss[N//2:N//2+BLOCK])),tv4=float(np.mean([v for t,v in tv])),late_tv4=float(np.mean([v for t,v in tv if t>=N-512])),old_interface_error=err,old_checks=len(tv),work=b.work+b.proposal_work,actual_receipts=len(a),loss=loss,tv=tv,seconds=time.process_time()-start,edits=b.edits,proposals=proposals,born=b.born,dropped=b.dropped,peak=peak,b=b.b.tolist(),names=b.names,L=b.L.tolist())
if __name__=='__main__':
 out=[]
 for train in (11,22,33):
  K=np.array(json.load(open(HERE/f'result_{train}.json'))['models']['joint8']['K'])
  for w in WORLDS:
   for seed in (7100+train,7200+train):
    _,g,a,e,labels=schedule(seed,w)
    for use in (True,False):
     r=run_grow(K,g,a,e,labels,w,seed,use);r['train_seed']=train;out.append(r);print(train,w,seed,r['mode'],round(r['nll'],5),round(r['tv4'],5),r['born'],flush=True)
 (HERE/'grow_results.json').write_text(json.dumps(out,separators=(',',':')))
