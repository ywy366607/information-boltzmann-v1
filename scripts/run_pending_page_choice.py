"""Paired private reads: does an outstanding same-question page replace a new search?"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.ib_local.event_world_ledger import EventWorldStore
from scripts.ib_local.life_runtime import load_strict_engine
from scripts.ib_local.navigation_live_witness import frozen_table_logp


def cases(path, *, contrast=False):
    data=json.loads((path/'last.metadata.json').read_text('utf8'))['mother_world']['mother_unified_port']['event_world_v21']['store']
    spans={s['consumption_id']:s for s in data['consumptions']}; events=data['events']; store=EventWorldStore()
    store.load_state_dict(dict(schema=1,events=events,event_order=list(events)))
    pend={}; candidates={}; previous={}; contexts={}; problems={}; out=[]; counts=dict(search=0,same=0,exact=0,asked_both=0)
    def read_page(eid,t):
        # The log scan has already excluded any earlier exposure to this page.
        store.cursors.pop(('mengli',eid),None)
        return store.consume_span('mengli',eid,128,now=t)[0]
    for line in (path/'metrics.jsonl').open(encoding='utf8'):
        row=json.loads(line); ew=row.get('event_world') or {}; q=(row.get('shared_unknown') or {}).get('identity'); dispatch=ew.get('dispatch') or {}; aid=dispatch.get('action_id')
        if aid:
            a=data['actions'][aid]; problems[aid]=q
            pages=[i for i in dispatch['produced_event_ids'] if events[i]['metadata'].get('interaction_kind')=='book_search']
            if pages:
                counts['search']+=1; t=a['dispatched_at']; speech=bytes.fromhex(a['payload_hex']);new=pages[0]
                same=[(i,k) for i,(oq,k) in pend.items() if q and oq==q and events[i]['available_at']<=t]
                if same:
                    counts['same']+=1;counts['exact']+=int(any(k==speech for _,k in same))
                    if 'mother' in a['intended_recipients']:
                        counts['asked_both']+=1
                        # Choose from action-before information only: exact search first,
                        # otherwise the oldest still-unread search for this unknown.
                        old=next((i for i,k in same if k==speech),same[0][0]);ctx=b''.join(contexts.get(i,b'') for i in a['parent_context_event_ids'])[-128:]
                        if ctx and q in previous:
                            candidates[aid]=dict(cycle=row['cycle'],q=q,old_id=old,new_id=new,action=aid,speech=speech,ctx=ctx,foil=previous[q],old=read_page(old,t),new=read_page(new,max(t,events[new]['available_at'])))
                            if contrast:
                                c=candidates[aid]; c['prior_speech']=pend[old][1]
                                other=next((i for i,(oq,_) in reversed(pend.items()) if oq!=q and events[i]['available_at']<=t),None)
                                if other is not None:c['control']=read_page(other,t)
                pend[new]=(q,speech)
        if ew.get('phase')!='receive':continue
        for cid in ew['consumption_ids']:
            if cid not in spans:pend.clear();continue
            s=spans[cid];eid=s['event_id'];e=events[eid];raw=bytes.fromhex(e['payload_hex']); chunk=raw[s['payload_start']:s['payload_end']]
            if not chunk:continue
            contexts[eid]=chunk;pend.pop(eid,None)
            links=e['reply_to_action_ids'];
            if e['producer_id']!='mother' or len(links)!=1 or len(chunk)!=len(raw):continue
            origin=links[0];c=candidates.pop(origin,None)
            if c and c['q']==q and c['foil']!=raw and c['old'] and c['new']:
                out.append(dict(c,observed=raw))
            if problems.get(origin)==q and q:previous[q]=raw
    return counts,out


@torch.no_grad()
def evaluate(engine,c):
    m=engine.model
    def feed(raw,state):
        arr=np.frombuffer(raw,dtype=np.uint8).copy();lp=torch.as_tensor(frozen_table_logp(engine.table,arr),device=engine.device)[None];ids=torch.as_tensor(arr.astype('int64'),device=engine.device)[None]
        for pos in range(0,len(arr),m.max_chunk):
            sl=slice(pos,pos+m.max_chunk);_,state,_,h,_=m.predict_observed(ids[:,sl],state,lp[:,sl],decode=False)
        return m.encoder(h.reshape(-1,m.memory.width)[-1:]),state
    s,root=feed(c['ctx'],engine.recurrent.detach().clone()); a,issued=feed(c['speech'],root.clone())
    target,_=feed(c['observed'],issued.clone()); foil,_=feed(c['foil'],issued.clone())
    scores={}; before={}
    if 'prior_speech' in c:
        former,_=feed(c['prior_speech'],root.clone())
        def consequence(action):
            z=m.long_predictor(torch.cat((s,action),-1));return z+m.mother_from_boundary(z)
        before['action_change']=float((consequence(former)-consequence(a)).square().mean())
        before['length_change']=abs(len(c['prior_speech'])-len(c['speech']))
    for name in ['none','old','new']+(['control'] if c.get('control') else []):
        if name=='none': src,act=s,a
        else:
            src,seen=feed(c[name],root.clone());act,_=feed(c['speech'],seen)
        pred=m.long_predictor(torch.cat((src,act),-1));pred=pred+m.mother_from_boundary(pred)
        true=float((pred-target).square().mean()); wrong=float((pred-foil).square().mean()); scores[name]=dict(target_mse=true,foil_mse=wrong,margin=wrong-true,correct=wrong>true)
    return dict(**{k:c[k] for k in ('cycle','q','old_id','new_id','action')},search_bytes=len(c['speech']),old_bytes=len(c['old']),new_bytes=len(c['new']),scores=scores,**before)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('work',type=Path);p.add_argument('futures',nargs='+',type=Path);p.add_argument('--contrast',action='store_true');a=p.parse_args();a.work.mkdir(parents=True,exist_ok=False)
    l=load_strict_engine(a.source/'last.pt.gz',a.work,temp_dir=a.work/'tmp',warm_runtime=False)
    try:
        # Fit before opening the future branches. Among equally successful routes
        # on source examples prefer fewer marginal book contacts (0 / 1 / 2).
        _,history=cases(a.source,contrast=a.contrast); training=[evaluate(l.engine,x) for x in history]
        wins={k:sum(r['scores'][k]['correct'] for r in training) for k in ('none','old','new')}
        choice=max(wins,key=wins.get)
        result={}; thresholds={}
        if a.contrast:
            for key in ('action_change','length_change'):
                def cost(t):
                    picks=['new' if r[key]>t else 'old' for r in training]
                    return sum(r['scores'][arm]['target_mse'] for r,arm in zip(training,picks)),picks.count('new')
                thresholds[key]=min([-1]+sorted({r[key] for r in training}),key=cost)
        for f in a.futures:
            count,c=cases(f,contrast=a.contrast); paired=[evaluate(l.engine,x) for x in c]
            for r in paired:r['pre_read_choice']={k:('new' if r[k]>t else 'old') for k,t in thresholds.items()}
            result[f.parent.name]=dict(count=count,paired=paired); print(f.parent.name,count,len(c),flush=True)
        (a.work/'result.json').write_text(json.dumps(dict(source_sha=l.source_sha,training_pairs=len(history),training_hits=wins,frozen_choice=choice,thresholds=thresholds,branches=result),indent=2),encoding='utf8')
    finally:l.engine.model._causal_archive.close()
