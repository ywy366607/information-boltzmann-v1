import json,gzip,hashlib,statistics as st
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
WORLDS=('valid','mismatch','outside_word','outside');MODES=('full','cert','economic')
def read(p):return json.load(gzip.open(p))
def comparison(x,y):
 assert all(x[k]==y[k] for k in ('train','seed','mode','world','net','hits','commits','tail'))
 d=0.
 def check(a,b):
  nonlocal d
  d=max(d,float(np.max(np.abs(np.array(a)-np.array(b)))));assert d<1e-10
 check(x['final'],y['final'])
 for a,b in zip(x['trials'],y['trials']):
  assert all(a[k]==b[k] for k in ('start','end','accept','n','D','outstanding'));check(a['gain'],b['gain']);assert a['proposal']['word']==b['proposal']['word'];assert a['proposal']['C']==b['proposal']['C'];
  if a['proposal']['scratch'] is not None:check(a['proposal']['scratch'],b['proposal']['scratch'])
 for a,b in zip(x['rows'],y['rows']):
  assert a['settled']==b['settled'] and a['target']==b['target'] and len(a['events'])==len(b['events'])
  if a['program'] is not None:assert a['program'][1:]==b['program'][1:]
  for e,f in zip(a['events'],b['events']):
   assert all(e[k]==f[k] for k in ('a','e','slot','immediate'));check(e['p'],f['p']);check(e['truth'],f['truth']);assert (e['s'] is None)==(f['s'] is None)
   if e['s'] is not None:check(e['s'],f['s'])
 return d

def summary(xs):
 plans=[r['plan_certificate'] for x in xs for r in x['rows'] if r['plan_certificate']];n=len(xs);a={k:st.mean(x[k] for x in xs) for k in ('net','net_paid','work','commits','cpu','hits','regret','proposal_work','compile_work')};a.update(flows=n,receipts=sum(x['commits'] for x in xs),plans=len(plans),early=sum(p['remaining']>1e-14 for p in plans),maxgap=max(p['gap'] for p in plans) if plans else None,planwork=sum(p['work'] for p in plans)/n,additions=sum(p['additions'] for p in plans)/n,pairs=sum(p['pairs'] for p in plans)/n);a['paid_with_additions']=a['net_paid']-.001*a['additions']/64;return a
if __name__=='__main__':
 baseline=HERE.parent/'GOB-11';out={};allm={m:[] for m in MODES};old=[];pairs=[]
 for w in WORLDS:
  path=baseline/(w+'.json.gz');ys=read(path);old.extend(ys);out[w]={}
  for m in MODES:
   xs=read(HERE/(w+'_'+m+'.json.gz'));allm[m]+=xs;out[w][m]=summary(xs)
   if m!='economic':
    for x,y in zip(xs,ys):pairs.append(dict(world=w,mode=m,train=x['train'],seed=x['seed'],shadow=x['mode'],error=comparison(x,y),baseline_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 out['all']={m:summary(xs) for m,xs in allm.items()};out['baseline']={k:st.mean(x[k] for x in old) for k in ('net','net_paid','work','cpu','regret','hits')};out['comparison']=pairs
 audit=[a for w in WORLDS for m in MODES for a in json.load(open(HERE/('audit_'+w+'_'+m+'.json')))];out['audit']={k:sum(a[k] for a in audit) for k in ('predictions','plans','proposals','checks','nonoptimal')};out['audit']['max_regret']=max(a['max_regret'] for a in audit);out['audit']['max_error']=max(a['error'] for a in audit);(HERE/'summary.json').write_text(json.dumps(out,indent=2));print(out['all'],out['audit'],max(a['error'] for a in pairs))
