"""Bounded same-source continuation comparison using the existing life runner.

Research driver only: native learning/reward/scheduler remain in the body.
One intervention removes the issued-request part of previously read references.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import os

ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)

def plain_reference(reference):
    from scripts.ib_local.event_world_ledger import EventReference
    return EventReference(reference.event_id,reference.payload_start,reference.payload_end,reference.payload_hex)

def sealed_cases(source,corpus):
    metadata=json.loads(source.with_name('last.metadata.json').read_text(encoding='utf-8'))
    cursor=metadata['mother_world']['mother_unified_port']['dialogue_cursor']
    rows=[json.loads(x) for x in corpus.read_text(encoding='utf-8').splitlines() if x.strip()]
    # This is a fixed source-position reserve, not selected by a model score.
    lo=min(len(rows)-12,cursor+1024)
    if lo<=cursor: raise ValueError('No untouched future dialogue reserve')
    cases=[]
    for line in range(lo,len(rows)):
        turns=rows[line]['turns']
        if len(turns)<4: continue
        context='\n'.join(f"{t['speaker']}: {t['text']}" for t in turns[:-1])+'\n'+turns[-1]['speaker']+': '
        reply=turns[-1]['text'].strip().encode('utf-8')[:128].decode('utf-8','ignore')
        if len(context.encode())>1200 or len(reply.encode())<24: continue
        cases.append(dict(line=line,context=context,reply=reply))
        if len(cases)==8: break
    if len(cases)<8: raise ValueError('Insufficient fixed reserve cases')
    for i,c in enumerate(cases): c['foil']=cases[(i+1)%len(cases)]['reply']
    return dict(corpus=str(corpus),corpus_sha256=digest(corpus),source_cursor=cursor,
                first_reserved_line=min(c['line'] for c in cases),cases=cases,
                metric='sealed observed next-turn versus other-dialogue foil; byte-normalized predictive score, no training or semantic answer label',
                interpretation='consequence discrimination diagnostic only; not C_epsilon or power-law evidence')

def score_cases(engine,spec):
    import numpy as np
    import torch
    from scripts.ib_local.navigation_live_witness import frozen_table_logp
    start=time.perf_counter();was_training=engine.model.training;engine.model.eval()
    answer=[]
    try:
        with torch.no_grad():
            for c in spec['cases']:
                scores=[]
                for completion in (c['reply'],c['foil']):
                    prefix=c['context'].encode();tail=completion.encode();raw=prefix+tail
                    ids=np.frombuffer(raw[:-1],np.uint8).copy();targets=np.frombuffer(raw[1:],np.uint8).copy()
                    logp=frozen_table_logp(engine.table,ids)
                    state=engine.model.initial_state(1,device=engine.device);total=0.;count=0
                    for offset in range(0,len(ids),engine.model.max_chunk):
                        end=min(len(ids),offset+engine.model.max_chunk)
                        x=torch.as_tensor(ids[offset:end].astype('int64'),device=engine.device)[None]
                        lp=torch.as_tensor(logp[offset:end],device=engine.device)[None]
                        logits,state,_=engine.model.predict(x,state,lp)
                        mask=np.arange(offset,end)>=len(prefix)-1
                        if mask.any():
                            y=torch.as_tensor(targets[offset:end].astype('int64'),device=engine.device)
                            loss=torch.nn.functional.cross_entropy(logits[0],y,reduction='none')
                            total+=float(loss[torch.as_tensor(mask,device=engine.device)].sum());count+=int(mask.sum())
                    scores.append(total/count)
                answer.append(dict(line=c['line'],true_nll=scores[0],foil_nll=scores[1],margin=scores[1]-scores[0],correct=scores[0]<scores[1]))
    finally: engine.model.train(was_training)
    return dict(rows=answer,accuracy=sum(x['correct'] for x in answer)/len(answer),
                mean_margin=sum(x['margin'] for x in answer)/len(answer),seconds=time.perf_counter()-start)

def worker(args):
    import torch
    from scripts.ib_local import alif_executive as alif
    from scripts.ib_local.event_world_ledger import EventWorldStore
    from scripts.ib_local.unified_world_port import UnifiedWorldPort
    from scripts.ib_local.event_participation import pending_expressions
    from scripts.check_shared_event_consequence_body import tree_hash
    spec=json.loads((args.work.parent/'sealed_cases.json').read_text(encoding='utf-8'))
    args.work.mkdir(parents=True,exist_ok=False)
    tick=time.perf_counter();counts=dict(boundaries=0,training_updates=0,zero_update_schedules=0,express=0,receive=0,calm=0,polls=0,external_bytes=0,references=0,exchanges=0,linked_replies=0)
    detail=args.work/'boundary_detail.jsonl';native_step=alif.step_body
    original_refs=EventWorldStore.observed_references
    if args.arm=='literal':
        def refs(store,*a,**k): return [plain_reference(r) for r in original_refs(store,*a,**k)]
        EventWorldStore.observed_references=refs
    original_load=UnifiedWorldPort.load_state_dict
    def load(port,state):
        original_load(port,state)
        if port.caregiver is not None:
            port.join_mother();port.caregiver.inherit_world_history(port.mother_transcript)
    UnifiedWorldPort.load_state_dict=load
    # Attach/load restores the source API count, so the cap is applied once at
    # the first scheduled event; source counts are not charged a second time.
    initialized=False;start_api=0;probes=[];frozen={}
    def step(engine,*a,**k):
        nonlocal initialized,start_api
        port=engine.world;adapter=port.event_world_v21
        if not initialized:
            initialized=True;start_api=adapter.api_calls_used;adapter.api_budget_calls=start_api+32
            adapter.bind_outbox_journal(args.work/'pair_outbox.jsonl')
            frozen.update(model=tree_hash(engine.model.state_dict()),recurrent=tree_hash(engine.recurrent),
                          pending=tree_hash(pending_expressions(engine)),rng=tree_hash(engine.rng.bit_generator.state),
                          corpus_cursor=port.dialogue_demo.cursor,world_source_position=getattr(port.base,'position',None))
            probes.append(dict(boundaries=0,cost_seconds=time.perf_counter()-tick,result=score_cases(engine,spec)))
            write(args.work/'start.json',frozen)
        started=time.perf_counter();sub,row=native_step(engine,*a,**k)
        phase=(row.get('event_world') or {}).get('phase')
        if row.get('kind')=='event_wait': counts['polls']+=1
        elif row.get('kind')=='calm_sensory_piece': counts['calm']+=1
        elif int(row.get('updates') or 0)>0:
            counts['boundaries']+=1
            if phase in ('express','receive'): counts[phase]+=1
        else: counts['zero_update_schedules']+=1
        counts['training_updates']+=int(row.get('updates') or 0)
        counts['external_bytes']+=int(row.get('external_bytes',0))
        if phase=='express':
            action=adapter.store.actions.get((row['event_world'].get('dispatch') or {}).get('action_id'))
            if action:
                counts['references']+=len(action.references);counts['exchanges']+=sum(r.request_action_id is not None for r in action.references)
        if phase=='receive' and row.get('response_condition_learning',{}).get('applied'): counts['linked_replies']+=1
        record=dict(boundary=counts['boundaries'],elapsed=time.perf_counter()-tick,step_seconds=time.perf_counter()-started,
                    phase=phase,kind=row.get('kind'),updates=int(row.get('updates') or 0),external_bytes=row.get('external_bytes',0),self_bytes=row.get('self_bytes',0),
                    metal_g=row.get('metal_g'),text_g=row.get('world_learning',{}).get('settlement'),
                    causal_use=row.get('causal_use'),response_condition_learning=row.get('response_condition_learning'),
                    dialogue_cursor=port.dialogue_demo.cursor,world=row.get('world'),event_world=row.get('event_world'))
        with detail.open('a',encoding='utf-8') as f: f.write(json.dumps(record,ensure_ascii=False,default=lambda x:None)+'\n')
        if counts['boundaries'] and counts['boundaries']%16==0 and (not probes or probes[-1]['boundaries']!=counts['boundaries']):
            probes.append(dict(boundaries=counts['boundaries'],cost_seconds=time.perf_counter()-tick,result=score_cases(engine,spec)))
        write(args.work/'progress.json',dict(arm=args.arm,counts=counts,api_calls=adapter.api_calls_used-start_api,seconds=time.perf_counter()-tick))
        if (counts['boundaries']>=args.boundaries or adapter.api_calls_used-start_api>=32
                or time.perf_counter()-tick>=args.worker_wall):
            (args.work/'STOP').touch()
        return sub,row
    alif.step_body=step
    sys.argv=['run_unified_mengli_life', '--source',str(args.source),'--work',str(args.work/'life'),
        '--temp-root',str(args.work/'runtime'),'--report',str(args.work/'life_report.json'),
        '--budget-seconds',str(args.worker_wall),'--save-every-seconds','100000',
        '--english-v21','--mirror-ratio','0.25','--reflect-every-turns','0','--context-baseline',
        '--piece-bytes','1600','--calm-lr-scale','1.5811388300841898','--extra-hippocampal-steps','1',
        '--skip-final-eval','--mother-notes',str(args.work/'mother_notes.md')]
    if getattr(args, 'no_mother', False):
        sys.argv.append('--no-mother')
    # Native cooperative stop lives in the runner's work directory.
    original_step=step
    def scheduled(engine,*a,**k):
        result=original_step(engine,*a,**k)
        if (args.work/'STOP').exists(): (args.work/'life'/'STOP').touch()
        return result
    alif.step_body=scheduled
    from scripts.run_unified_mengli_life import main
    main()
    write(args.work/'mechanism_report.json',dict(arm=args.arm,counts=counts,probes=probes,
        full_seconds=time.perf_counter()-tick,start=frozen,source_sha256=digest(args.source),
        stopping='fixed completed native boundaries with total wall/call caps; no forced question or reference',
        caveat='short mechanism comparison; independent response contrast is a diagnostic, not semantic or scaling evidence'))

def main(args):
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr, 'reconfigure'): sys.stderr.reconfigure(encoding='utf-8')
    os.environ['PYTHONIOENCODING']='utf-8'
    if args.arm: return worker(args)
    args.work.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();manifest=sealed_cases(args.source,ROOT/'data/cgb_english_dialogue_20261128/dialogues.jsonl')
    write(args.work/'sealed_cases.json',manifest)
    files=['scripts/run_continuation_contact_pair.py']+[f'scripts/ib_local/{x}.py' for x in ('event_world_ledger','event_world_runtime','event_world_adapter','gaze_pointer','hnet_chunking','world_learning_cycle','life_runtime')]
    hashes={p:digest(ROOT/p) for p in files};source_hash=digest(args.source)
    target=args.boundaries;arms={}
    for arm in ('literal','exchange'):
        remaining=args.total_seconds-(time.perf_counter()-start)
        if remaining<150: break
        budget=min(720,remaining-100)
        cmd=[sys.executable,'-m','scripts.run_continuation_contact_pair','--source',str(args.source),'--work',str(args.work/arm),
             '--arm',arm,'--boundaries',str(target),'--worker-wall',str(budget)]
        with (args.work/f'{arm}.log').open('w',encoding='utf-8') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                if time.perf_counter()-start>args.total_seconds-100:
                    (args.work/arm/'life'/'STOP').touch()
                time.sleep(1)
            arms[arm]=dict(exit_code=proc.returncode)
        p=args.work/arm/'mechanism_report.json'
        if p.exists():
            result=json.loads(p.read_text(encoding='utf-8'));arms[arm].update(result)
            if arm=='literal': target=result['counts']['boundaries']
        if proc.returncode: break
    for p,h in hashes.items():
        if digest(ROOT/p)!=h: raise RuntimeError('Production source changed during pair: '+p)
    write(args.work/'pair_report.json',dict(source=str(args.source),source_sha256=source_hash,source_unchanged=digest(args.source)==source_hash,
        code_sha256=hashes,total_seconds=time.perf_counter()-start,target_boundaries=args.boundaries,arms=arms,
        scope='native loop, autonomous references, matched boundary trajectories, full costs; short budget does not establish power-law escape'))
    print(json.dumps(dict(arms={k:v.get('counts',{}) for k,v in arms.items()},seconds=time.perf_counter()-start)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--work',type=Path,required=True)
    p.add_argument('--arm',choices=['literal','exchange']);p.add_argument('--boundaries',type=int,default=64)
    p.add_argument('--worker-wall',type=float,default=720.)
    p.add_argument('--total-seconds',type=float,default=1500.)
    main(p.parse_args())
