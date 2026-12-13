"""Use unchanged GOB12 full lifecycle. Temporarily substitute only pure query evaluation.
Every run has its own disposable cache; finally restores historical functions.
"""
import compact_plan as cp
from run12 import run12
from effects import *
from audit12 import audit
import hashlib,sys,json,gzip
RENT=.00002
MODES={'none':(0,'lru'),'lru64':(64,'lru'),'second64':(64,'second')}
def run13(train,seed,world,mode,policy):
    cache=EffectCache(*MODES[policy]);oldplan,oldcon=cp.plan,cp.contributions
    def wrapped(b,models,target,budget,mode='cert'):
        cache.start(models);best,rec=oldplan(b,models,target,budget,mode);cache.finish();return best,rec
    cp.plan=wrapped;cp.contributions=lambda b,models,target,menu,st:contribution(b,models,target,menu,st,cache)
    try:x=run12(train,seed,world,mode,'cert')
    finally:cp.plan,cp.contributions=oldplan,oldcon
    x['cache']=cache.stats();x['policy']=policy;x['net_paid_rent']=x['net_paid']-RENT*cache.rent_steps
    return x

def behavior(x):
    # Exact behavior and evidence, independent of planner value rounding.
    return [([list(v) for v in r['settled']],[e['a'] for e in r['events']],[e['e'] for e in r['events']],None if r['program'] is None else list(r['program'][1:])) for r in x['rows']]
def compare(x,y):
    assert behavior(x)==behavior(y);assert [r['accept'] for r in x['trials']]==[r['accept'] for r in y['trials']]
    err=max(float(np.max(abs(np.array(x['final'])-y['final']))),max(np.max(abs(np.array(e["p"])-f["p"])) for r,s in zip(x['rows'],y['rows']) for e,f in zip(r['events'],s['events'])))
    assert err<1e-10;return err

def main():
    world,policy=sys.argv[1:3];out=[];aud=[];summary=[]
    src=HERE.parent/'GOB-12'
    if all((src/f'{world}_{m}.json.gz').exists() for m in ('cert','fixed')):
        hist=json.load(gzip.open(src/f'{world}_cert.json.gz'))+json.load(gzip.open(src/f'{world}_fixed.json.gz'))
    else:
        # Standalone reproduction: generate the byte-identical inherited GOB12 control.
        hist=[run12(t,102000+100*k+t,world,m,'cert') for t in (11,22,33) for k in range(2) for m in ('shadow_word','shadow_both')]+[run12(t,102000+100*k+t,world,'linked','cert') for t in (11,22,33) for k in range(2)]
    for h in hist:
        x=run13(h['train'],h['seed'],world,h['mode'],policy);e=compare(x,h);a=audit(x);aud.append(a)
        s={k:v for k,v in x.items() if k not in ('rows','tail','trials','final')};s.update(compare_error=e,audit=a,hist_work=h['work'],hist_paid=h['net_paid'],hist_cpu=h['cpu'],digest=hashlib.sha256(json.dumps(behavior(x),separators=(',',':')).encode()).hexdigest());summary.append(s)
        if policy=='second64':out.append(x)
        print(world,policy,h['mode'],h['train'],round(x['work']),round(x['net_paid_rent'],2),cache_str(x),flush=True)
    (HERE/f'{world}_{policy}_summary.json').write_text(json.dumps(summary,indent=2));
    if out:
        with gzip.GzipFile(filename=str(HERE/f'{world}_{policy}.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(out,separators=(',',':')).encode())
def cache_str(x):return (x['cache']['hit'],x['cache']['miss'],x['cache']['peak'])
if __name__=='__main__':main()
