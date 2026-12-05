"""Chronological dispatch/arrival replay on real mother contacts, no provider."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scripts.ib_local.question_before_reply import QuestionBeforeReply
from scripts.run_language_consequence_transfer import features, load_rows, ridge, menu
from scripts.ib_local.life_runtime import load_strict_engine


def schedule(directory, rows):
    sent, replies = {}, {}
    with (directory/'metrics.jsonl').open(encoding='utf8') as f:
        for i,line in enumerate(f):
            r=json.loads(line); e=r.get('event_world') or {}
            if e.get('phase')=='express': sent[e['dispatch']['action_id']]=i
            if e.get('phase')=='receive':
                links=(r.get('world') or {}).get('reply_to_action_ids') or []
                if len(links)==1: replies[r['cycle']]=(links[0],i)
    events=[]
    for j,r in enumerate(rows):
        aid,end=replies[r['cycle']]
        if aid in sent and sent[aid]<end:
            events.extend([(sent[aid],0,j),(end,1,j)])
    return sorted(events)


def key_arrays(read, q, cuts):
    ctx=read(q['blind']).ravel(); contrast=read(q['base']).ravel()-ctx
    c=(ctx>cuts[0]).astype(int); a=(contrast>cuts[1]).astype(int)
    return {'rate':0*c, 'context':c, 'world':2*c+a,
            'surface':2*c+(q['form'][:,0]>cuts[2]).astype(int)}


def retrospective(y,k):
    # Best *constant per recorded cell* in hindsight, not the world's noise.
    residual=np.empty_like(y,dtype=float)
    for c in set(k): residual[k==c]=y[k==c]-y[k==c].mean()
    return float(np.mean(residual**2))


@torch.no_grad()
def run(args):
    args.work.mkdir(parents=True,exist_ok=False)
    l=load_strict_engine(args.source/'last.pt.gz',args.work,temp_dir=args.work/'tmp',warm_runtime=True)
    e=l.engine; m=e.model; ar=m._causal_archive
    try:
        rows=load_rows(args.source,ar._unpack); tr=features(m,rows,e.device)
        read=ridge(tr['outcome'],tr['y'][:,1]); tc=read(tr['blind']); cuts=[np.median(tc),np.median(read(tr['base'])-tc),np.median(tr['form'][:,0])]
        oldkeys=key_arrays(read,tr,cuts); history=schedule(args.source,rows)
        report=dict(cycle=l.cycle,signature=l.source_sha,history_receipts=len(history)//2,branches={})
        prior_act={r['action'].strip() for r in rows};prior_rep={r['reply'].strip() for r in rows}
        spec={'rate':1,'context':2,'world':4,'surface':4}
        def setup(d, inherit):
            m.question_before_reply=torch.nn.ModuleDict({k:QuestionBeforeReply(n,d) for k,n in spec.items()})
            heads=m.question_before_reply
            if inherit:
                for _,received,j in history:
                    if received:
                        for k,h in heads.items(): h.receive(oldkeys[k][j],tr['y'][j,1])
            return heads
        for path in args.future:
            r=load_rows(path,ar._unpack); q=features(m,r,e.device); keys=key_arrays(read,q,cuts); events=schedule(path,r)
            test=[];seen=set()
            for i,row in enumerate(r):
                a=row['action'].strip();y=row['reply'].strip()
                if row['cycle']>l.cycle and a not in prior_act and y not in prior_rep and y not in seen:test.append(i);seen.add(y)
            ix=np.array(sorted(set(test)&{j for _,_,j in events})); labels=q['y'][ix,1]
            out=dict(scored=len(ix),arrivals=len(events)//2, positives=int(labels.sum()), retrospective_cell_loss={k:retrospective(labels,v[ix]) for k,v in keys.items()},variants={})
            for name,d,inherit in [('static_history',1.,True),('stationary',1.,True),('discounted',15/16,True),('cold_discounted',15/16,False)]:
                heads=setup(d,inherit); saved={}; predictions={k:np.full(len(r),np.nan) for k in heads}
                for _,received,j in events:
                    if not received:
                        saved[j]={k:int(v[j]) for k,v in keys.items()}
                        for k,h in heads.items(): predictions[k][j]=h(saved[j][k])
                    else:
                        cell=saved.pop(j)
                        if name!='static_history':
                            for k,h in heads.items():h.receive(cell[k],q['y'][j,1])
                out['variants'][name]={k:float(np.mean((v[ix]-labels)**2)) for k,v in predictions.items()}
                if name=='discounted':
                    out['windows']=[{k:float(np.mean((v[w]-q['y'][w,1])**2)) for k,v in predictions.items()} for w in np.array_split(ix,4)]
            # Iteration 2: do not relearn the current speaker's rate in each action bin.
            m.question_rate=QuestionBeforeReply(1,15/16)
            m.question_contrast=QuestionBeforeReply(1,1.,initial=0.)
            for schedule_,keys_,ys in [(history,oldkeys,tr['y'][:,1]),(events,keys,q['y'][:,1])]:
                saved={}; combined=np.zeros(len(ys)); pooled=np.zeros(len(ys))
                for _,received,j in schedule_:
                    if not received:
                        p=m.question_rate(0); sign=2*int(keys_['world'][j]%2)-1
                        saved[j]=(p,sign); pooled[j]=p
                        combined[j]=np.clip(p+sign*m.question_contrast(0),0,1)
                    else:
                        p,sign=saved.pop(j)
                        m.question_rate.receive(0,ys[j]);m.question_contrast.receive(0,sign*(ys[j]-p))
            out['second_iteration']=dict(common_rate=float(np.mean((pooled[ix]-labels)**2)),
                shared_rate_plus_action=float(np.mean((combined[ix]-labels)**2)))
            report['branches'][path.parent.name]=out
        # Menu read before either alternative's reply. Do not pay either label.
        pair=[r for r in json.loads(args.probes.read_text('utf8'))['step1_and_2']['candidates'] if r['real_mother_outcome']]
        heads=setup(15/16,True); cand=menu(e,pair); q=features(m,cand,e.device); keys=key_arrays(read,q,cuts)
        report['pair']=[dict(bytes=len(r['action']),cell=int(keys['world'][i]),question_score=heads['world'](keys['world'][i]),actual=int(r['label'][1])) for i,r in enumerate(cand)]
        return report
    finally:ar.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('work',type=Path);p.add_argument('future',type=Path,nargs='+');p.add_argument('--probes',type=Path,default=Path('scratch/xiude_divergence_case_12653_20261128.json'));args=p.parse_args();out=run(args)
    (args.work/'result.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out))
