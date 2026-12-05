"""Offline: does a predicted interlocutor consequence guide a real draft choice?"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

import numpy as np
import torch

from scripts.ib_local.language_action import peek
from scripts.ib_local.life_runtime import load_strict_engine
from scripts.ib_local.navigation_generative_cycle import question_choices
from scripts.ib_local.prospective_self_execution import typed_filler
from scripts.ib_local.table_branch import table_branch
from scripts.ib_local.variable_expression import film


def effects(text):
    # Score the interlocutor's own act, not words quoted from the child's draft.
    t = re.sub(r'"[^"\n]*"|“[^”\n]*”', ' ', text.lower())
    return [int(bool(re.search(r'\b(whole|smooth(?:ly)?|clear(?:ly)?|steady stretch|fluent(?:ly)?)\b|说得很清楚|读得很顺|很流畅|完整地|听得很清楚', t))),
            int('?' in t or '？' in t)]


def load_rows(directory, unpack):
    meta = json.loads((directory/'last.metadata.json').read_text('utf8'))
    store = meta['mother_world']['mother_unified_port']['event_world_v21']['store']
    db_path, = directory.glob('*.sqlite')
    rows = []
    with closing(sqlite3.connect(db_path.as_uri()+'?mode=ro',uri=True)) as db, (directory/'metrics.jsonl').open(encoding='utf8') as f:
        for row in map(json.loads,f):
            ew = row.get('event_world') or {}; links = (row.get('world') or {}).get('reply_to_action_ids') or []
            rev = (row.get('shared_unknown') or {}).get('revision') or {}
            if ew.get('phase')!='receive' or len(links)!=1 or len(ew.get('event_ids',[]))!=1 or not rev.get('committed'): continue
            e = store['events'].get(ew['event_ids'][0],{}); a = store['actions'].get(links[0])
            if not a or e.get('producer_id')!='mother' or e.get('reply_to_action_ids')!=links: continue
            # Exclude partial replies: the scored act must have reached the body.
            raw = bytes.fromhex(e['payload_hex']); aid=rev['observed_episode']
            consumptions = [c for c in store['consumptions'] if c['consumption_id'] in ew['consumption_ids']]
            if not consumptions or sum(c['payload_end']-c['payload_start'] for c in consumptions)!=len(raw): continue
            item=db.execute('select payload from episodes where id=?',(aid,)).fetchone()
            if not item: continue
            d=unpack(item[0]); act=bytes.fromhex(a['payload_hex'])
            if not act or int(d['count'])!=1 or not bool(d['mother_valid']) or int(d['mother_stamp'])!=int(d['last_write']): continue
            rows.append(dict(cycle=row['cycle'], action=act, reply=raw, label=effects(raw.decode('utf8','replace')), source=d['source'], mother_next=d['mother_next'], action_tensor=d['action']))
    return rows


def ridge(x,y):
    # Fixed shrinkage. Centering and scale fitted only on available history.
    mu=x.mean(0); my=y.mean(0); z=x-mu
    reg=max(float(np.sum(z*z)/len(z)),1e-8)
    return lambda q, w=np.linalg.solve(z.T@z + reg*np.eye(z.shape[1]),z.T@(y-my)): (q-mu)@w+my


def menu(engine, pair):
    m=engine.model; engine.decision.start(engine.recurrent)
    _,h=engine.decision.step(engine.pending,peek(engine.table,engine.pending)); src=h[None]
    st=m.causal_relations.bind(m,src); prop=question_choices(engine,st,h)['proposals'][3]
    m._question_context=m.question_reactivation(typed_filler(m,src,{k:prop[k] for k in ('role','source','action','target')}))[0].detach().clone()
    torch.manual_seed(20261128); engine._draft_actions=[]; found={}
    for _ in range(4):
        with table_branch(engine.table) as br: w,*_=film(engine,None,br)
        found[bytes(w).decode('utf8','replace')]=engine._draft_actions.pop()
    m._question_context=None
    return [dict(source=h.cpu().numpy(),action_tensor=found[c['text']].cpu().numpy(),action=c['text'].encode(),label=effects(c['real_mother_outcome']['reply'])) for c in pair]


def features(m, rows, device):
    def enc(key): return m.encoder(torch.as_tensor(np.stack([r[key] for r in rows]),device=device,dtype=m.encoder.weight.dtype))
    s,a=enc('source'),enc('action_tensor')
    def base(u):
        n=m.long_predictor(torch.cat((s,u),-1));return (n+m.mother_from_boundary(n)).cpu().double().numpy()
    form=np.array([[np.log1p(len(r['action'])), np.mean([b>=128 for b in r['action']]),r['action'].count(b' ')] for r in rows]); y=np.array([r['label'] for r in rows])
    return dict(s=s.cpu().double().numpy(),a=(a-s).cpu().double().numpy(),base=base(a),blind=base(s),form=form,y=y,
                outcome=enc('mother_next').cpu().double().numpy() if 'mother_next' in rows[0] else None)


def train(d,n):
    s,a,b,z,form,y=(d[k][:n] for k in ('s','a','base','outcome','form','y'))
    read=ridge(z,y); trans=ridge(np.c_[s,a],z-b); ctx=ridge(s,z-d['blind'][:n]); surface=ridge(form,y)
    def evaluate(q):
        pred=q['base']+trans(np.c_[q['s'],q['a']]); pred0=q['blind']+ctx(q['s'])
        preds=dict(prior=np.broadcast_to(y.mean(0),q['y'].shape),context=read(pred0),surface=surface(q['form']),world=read(pred),native=read(q['base']))
        if q['outcome'] is not None:
            preds['arrived_diagnostic_only']=read(q['outcome'])
        return {k:v.clip(0,1) for k,v in preds.items()}, pred
    return evaluate


def next_stream_cost(history, rows, q):
    # Fixed test tail, no action reused from the adaptation window. Both arms
    # get the same recent feedback for estimating the new speaker's base rate.
    keys={r['action'].strip() for r in rows[:32]}
    idx=[i for i in range(32,len(rows)) if rows[i]['action'].strip() not in keys]
    test={k:v[idx] for k,v in q.items()}; truth=test['y']; curves={}
    constant=np.mean((truth-truth.mean(0))**2,axis=0)
    for n in (2,4,8,16,32):
        fresh={k:v[:n] for k,v in q.items()}; arms={}
        for kind,source in [('reuse',history),('local',fresh)]:
            model=train(source,len(source['s'])); base=model(fresh)[0]['world']; prediction=model(test)[0]['world']
            pred=np.clip(prediction+(fresh['y']-base).mean(0),0,1)
            arms[kind]=np.mean((pred-truth)**2,axis=0).tolist()
        curves[n]=arms
    threshold=0.9*constant
    return dict(heldout=len(idx),positive=truth.sum(0).tolist(),threshold=threshold.tolist(),brier=curves,
                first_both={arm:next((n for n,v in curves.items() if np.all(np.array(v[arm])<=threshold)),None) for arm in ('reuse','local')})


@torch.no_grad()
def run(args):
    args.work.mkdir(parents=True,exist_ok=False); loaded=load_strict_engine(args.source/'last.pt.gz',args.work,temp_dir=args.work/'tmp',warm_runtime=True)
    e=loaded.engine;m=e.model; arch=m._causal_archive
    try:
        history=load_rows(args.source,arch._unpack); tr=features(m,history,e.device)
        report=dict(cycle=loaded.cycle,source_sha=loaded.source_sha,training=len(history),effects=['explicit_positive_clarity_assessment','explicit_question'],sets={})
        past_replies={r['reply'].strip() for r in history}; past_actions={r['action'].strip() for r in history}
        for path in args.future:
            seen=set();test=[]
            for r in load_rows(path,arch._unpack):
                rep=r['reply'].strip(); act=r['action'].strip()
                if r['cycle']<=loaded.cycle or rep in past_replies or rep in seen or act in past_actions: continue
                seen.add(rep);test.append(r)
            q=features(m,test,e.device); metrics={}
            for n in sorted({k for k in [4,8,16,32,64,128,len(history)] if k<=len(history)}):
                ps,z=train(tr,n)(q); metrics[n]={k:np.mean((v-q['y'])**2,axis=0).tolist() for k,v in ps.items()}
                metrics[n]['observed_reply_latent_mse']=float(np.mean((z-q['outcome'])**2))
            report['sets'][path.parent.name]=dict(test=len(test),positive=q['y'].sum(0).tolist(),brier_by_exposures=metrics, adaptation=next_stream_cost(tr,test,q))
        records=json.loads(args.probes.read_text('utf8'))['step1_and_2']['candidates']; pair=[r for r in records if r['real_mother_outcome']]
        cand=menu(e,pair); q=features(m,cand,e.device);ps,_=train(tr,len(history))(q)
        report['paired_menu']=dict(text=[r['text'] for r in pair],observed=q['y'].tolist(),predicted={k:v.tolist() for k,v in ps.items()},
            prefer_explicit_assessment=pair[int(np.argmax(ps['world'][:,0]))]['text'],avoid_explicit_assessment=pair[int(np.argmin(ps['world'][:,0]))]['text'])
        return report
    finally:arch.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('work',type=Path);p.add_argument('future',type=Path,nargs='+');p.add_argument('--probes',type=Path,default=Path('scratch/xiude_divergence_case_12653_20261128.json'));args=p.parse_args(); report=run(args)
    (args.work/'result.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report))
