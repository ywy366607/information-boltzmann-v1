"""Independent GOB-10 dense audit and fresh separate-body semantic/cost baseline."""
from confluence import *
from audit10 import audit
import hashlib

def compare(x,y):
 assert (x['train'],x['seed'],x['mode'],x['world'])==(y['train'],y['seed'],y['mode'],y['world'])
 err=0.
 def check(a,b):
  nonlocal err
  d=float(np.max(abs(np.asarray(a)-np.asarray(b))));err=max(err,d);assert d<1e-10
 assert x['net']==y['net'] and x['hits']==y['hits'] and x['commits']==y['commits'] and x['tail']==y['tail'];check(x['final'],y['final'])
 for t,u in zip(x['trials'],y['trials']):
  assert all(t[k]==u[k] for k in ('start','end','accept','D','n','outstanding'));check(t['gain'],u['gain']);assert t['proposal']['word']==u['proposal']['word'];assert t['proposal']['C']==u['proposal']['C'];
  if t['proposal']['scratch'] is not None:check(t['proposal']['scratch'],u['proposal']['scratch'])
 for r,s in zip(x['rows'],y['rows']):
  assert r['settled']==s['settled'] and r['target']==s['target'];assert len(r['events'])==len(s['events'])
  if r['program'] is not None:check(r['program'][0],s['program'][0]);assert r['program'][1:]==s['program'][1:]
  for e,f in zip(r['events'],s['events']):
   assert all(e[k]==f[k] for k in ('a','e','slot','immediate'));check(e['p'],f['p']);check(e['truth'],f['truth']);assert (e['s'] is None)==(f['s'] is None)
   if e['s'] is not None:check(e['s'],f['s'])
 return err

def main(world):
 p=HERE/(world+'.json.gz');out=[]
 for x in json.load(gzip.open(p)):
  a=audit(x);y=json.loads(json.dumps(run(x['train'],x['seed'],world,x['mode'])));err=compare(x,y)
  keep=('world','train','seed','mode','net','net_paid','hits','work','compile_work','proposal_work','max_models','peak_bytes_proxy','commits','cpu','Dtv','nll','regret')
  out.append(dict(audit=a,comparison_error=err,fused={k:x[k] for k in keep},separate={k:y[k] for k in keep},selection_pending=x['selection_pending'],selects=x['selects'],accepts=sum(t['accept'] for t in x['trials'])))
 print(world,len(out),max(r['audit']['error'] for r in out),max(r['comparison_error'] for r in out),flush=True)
 (HERE/('audit_'+world+'.json')).write_text(json.dumps(out,indent=2))
if __name__=='__main__':main(sys.argv[1])
