"""Replay actual v21 output targets and inbound pointer choices, without provider calls."""
import argparse
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path

import numpy as np
from torch import nn
from scripts.ib_local.question_before_reply import QuestionBeforeReply as Mean
from scripts.ib_local.life_runtime import load_strict_engine
from scripts.run_language_consequence_transfer import effects


OBJECTS = ('book','mother')


def groups(path):
    store=json.loads((path/'last.metadata.json').read_text('utf8'))['mother_world']['mother_unified_port']['event_world_v21']['store']
    reads={c['consumption_id']:c for c in store['consumptions']}
    pending=[]
    with (path/'metrics.jsonl').open(encoding='utf8') as stream:
        for r in map(json.loads,stream):
            e=r.get('event_world') or {}
            if e.get('phase')=='express':
                aid=e['dispatch']['action_id']; a=store['actions'][aid]; ids=a['intended_recipients']
                active=a['operation'] not in ('wait','think') and a['audience_scope']!='private_internal'
                route=('public' if a['audience_scope']=='public_aloud' else '+'.join(sorted(ids))) if active else 'wait'
                pending.append((aid,route,[active and ('book' in ids or a['operation']=='book_navigate'), active and ('mother' in ids or route=='public')]))
            if e.get('phase')!='receive': continue
            attention=e['attention_decision']['selected_object_ids']
            # A receive is a single choice, even when it reads several outstanding actions.
            spans=[reads.get(cid) for cid in e['consumption_ids']]
            if any(c is None for c in spans):
                pending=[]; continue   # bounded ledger may not retain old consumption records
            linked=defaultdict(list)
            for c in spans:
                ev=store['events'][c['event_id']]; data=bytes.fromhex(ev['payload_hex'])[c['payload_start']:c['payload_end']]
                if not data: continue
                for aid in ev['reply_to_action_ids']:
                    linked[aid,ev['producer_id']].append((ev,data))
            batch=[]
            for aid,route,can in pending:
                for k,obj in enumerate(OBJECTS):
                    parts=linked[aid,obj]; read=bool(parts)
                    outcome=any(ev['causal_link_kind']=='book_page' and ev['metadata'].get('interaction_kind')=='book_search' for ev,_ in parts) if obj=='book' else bool(effects(''.join(data.decode('utf8','replace') for _,data in parts))[1])
                    batch.append((obj,route,can[k],obj in attention,read,outcome))
            if batch: yield batch
            pending=[]


def page_horizon(model,path):
    store=json.loads((path/'last.metadata.json').read_text('utf8'))['mother_world']['mother_unified_port']['event_world_v21']['store']
    spans={c['consumption_id']:c for c in store['consumptions']}
    pending={};look=0;delays=[];loss=Counter();terms=0;incomplete=0
    with (path/'metrics.jsonl').open(encoding='utf8') as stream:
        for r in map(json.loads,stream):
            e=r.get('event_world') or {}
            if e.get('phase')=='express':
                aid=e['dispatch']['action_id'];a=store['actions'][aid]
                if a['operation']=='book_navigate' or ('book' in a['intended_recipients'] and a['operation']=='speak'):
                    pending[aid]=look
            if e.get('phase')!='receive' or 'book' not in e['attention_decision']['selected_object_ids']:continue
            look+=1
            if any(cid not in spans for cid in e['consumption_ids']):
                incomplete+=len(pending); pending.clear();continue
            hit=set()
            for cid in e['consumption_ids']:
                c=spans[cid];v=store['events'][c['event_id']]
                if v['producer_id']=='book' and v['metadata'].get('interaction_kind')=='book_search' and c['payload_end']>c['payload_start']:
                    hit.update(v['reply_to_action_ids'])
            updates=[]
            for rank,(aid,opened) in enumerate(pending.items()):
                age=look-opened; y=aid in hit
                cells={'flat':0,'age':min((age-1)//4,7),'order':min(rank,3)}
                for name,cell in cells.items():loss[name]+=(model[name](cell)-y)**2
                updates.append((aid,y,cells));terms+=1
                if y:delays.append(age)
            for aid,y,cells in updates:
                for name,cell in cells.items():model[name].receive(cell,y)
                if y:del pending[aid]
    return dict(found=len(delays),right_censored=len(pending),missing_span_censored=incomplete,
                visits_min_median_mean_max=[min(delays),float(np.median(delays)),float(np.mean(delays)),max(delays)] if delays else [],
                exposure_pairs=terms,brier={k:v/terms for k,v in loss.items()})


class Routed(nn.Module):
    def __init__(self):
        super().__init__()
        self.banks=nn.ModuleDict({obj:nn.ModuleDict({k:Mean(1,15/16) for k in ('blind','sent','gated','link','content')}) for obj in OBJECTS})

    def forecast(self,obj,can,attend):
        b=self.banks[obj];g=int(can and attend)
        return dict(blind=b['blind'](0),dispatch=can*b['sent'](0),pointer=g*b['gated'](0),
                    linked=g*b['link'](0)*b['content'](0))

    def receive(self,obj,can,attend,read,y):
        b=self.banks[obj]; b['blind'].receive(0,y)
        if can:b['sent'].receive(0,y)
        if can and attend:
            b['gated'].receive(0,y); b['link'].receive(0,read)
            if read:b['content'].receive(0,y)


def replay(model,path):
    errors=defaultdict(list); counts=Counter(); routes=Counter(); patterns=Counter()
    for batch in groups(path):
        for obj,route,can,attend,read,y in batch:
            pred=model.forecast(obj,can,attend)
            for scope,eligible in [('all',True),('eligible',can and attend)]:
                if eligible:
                    for name,p in pred.items():errors[obj,scope,name].append((p-y)**2)
            for key,yes in [('sent',can),('attended',attend),('eligible',can and attend),('read',read),('positive',y),('violations',read and not(can and attend))]:
                counts[obj,key]+=int(yes)
            if obj=='book':routes[route]+=1
            patterns[obj,route,'look' if attend else 'away', 'read' if read else 'not_read']+=1
        for obj,_,can,attend,read,y in batch:model.receive(obj,can,attend,read,y)
    return dict(routes=dict(routes),counts={o:{k:v for (obj,k),v in counts.items() if o==obj} for o in OBJECTS},brier={'/'.join(k):float(np.mean(v)) for k,v in errors.items()},patterns={'/'.join(k):v for k,v in patterns.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('work',type=Path);p.add_argument('futures',nargs='+',type=Path);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=False)
    l=load_strict_engine(a.source/'last.pt.gz',a.work,temp_dir=a.work/'tmp',warm_runtime=False);m=l.engine.model
    try:
        m.routed_consequences=Routed(); train=replay(m.routed_consequences,a.source); history=copy.deepcopy(m.routed_consequences.state_dict()); result={}
        m.navigation_horizon=nn.ModuleDict({k:Mean(n,1.) for k,n in [('flat',1),('order',4),('age',8)]})
        train['page_horizon']=page_horizon(m.navigation_horizon,a.source); nav=copy.deepcopy(m.navigation_horizon.state_dict())
        for f in a.futures:
            m.routed_consequences.load_state_dict(history); result[f.parent.name]=replay(m.routed_consequences,f)
            m.navigation_horizon.load_state_dict(nav);result[f.parent.name]['page_horizon']=page_horizon(m.navigation_horizon,f)
        report=dict(source_sha=l.source_sha,cycle=l.cycle,train=train,branches=result)
        (a.work/'result.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(result))
    finally:l.engine.model._causal_archive.close()
