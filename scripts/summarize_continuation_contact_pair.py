"""Summarize the bounded native continuation comparison without scoring private intent."""
import json
from pathlib import Path
import statistics
ROOT=Path(r'D:\information-boltzmann-v1')
RUN=ROOT/'scratch/continuation_contact_pair_utf8_20261129'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):return [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
def avg(xs):return statistics.mean(xs) if xs else None
source=read(Path('E:/cgb-shared-event-life-12653-20261128/body/last.metadata.json'))
source_store=source['mother_world']['mother_unified_port']['event_world_v21']['store']
original_ids=set(source_store['actions']); original_events=set(source_store['events'])
report=dict(arms={},meaning='Autonomous native-loop comparison, including failed preparation; no scaling/capability extrapolation')
for arm in ('literal','exchange'):
    work=RUN/arm
    if not (work/'life/body/last.metadata.json').exists():continue
    meta=read(work/'life/body/last.metadata.json');store=meta['mother_world']['mother_unified_port']['event_world_v21']['store']
    metric=rows(work/'life/body/metrics.jsonl');detail=rows(work/'boundary_detail.jsonl')
    events=store['events'];actions=store['actions'];new=[a for aid,a in actions.items() if aid not in original_ids]
    chain=[]; selected=[]
    for a in new:
        for r in a.get('references',[]):
            ev=events.get(r['event_id'],{});parents=ev.get('reply_to_action_ids',[])
            item=dict(action_id=a['action_id'],reference_event_id=r['event_id'],reference_producer=ev.get('producer_id'),
                      request_action_id=r.get('request_action_id'),source_new=r['event_id'] not in original_events,
                      expression=bytes.fromhex(a['payload_hex']).decode('utf-8','replace'),
                      quoted_text=bytes.fromhex(r['payload_hex']).decode('utf-8','replace')[:400],
                      local_exchange=bool(r.get('request_action_id')))
            selected.append(item)
            if any(p not in original_ids and p in actions for p in parents):
                item=dict(item,parent_action_ids=parents);chain.append(item)
    total=sum(int(r.get("updates") or 0) for r in metric)
    cum=0
    trajectory=[];traffic=0
    for r in metric:
        cum+=int(r.get('updates')or 0);traffic+=int(r.get('external_bytes')or 0)
        if r.get('updates'):trajectory.append(dict(cycle=r['cycle'],updates=cum,bytes=traffic,
            phase=(r.get('event_world')or{}).get('phase'),metal_g=r.get('metal_g'),elapsed_seconds=r.get('elapsed_seconds')))
    origins={}; later_use=[]
    for row in metric:
        shared=row.get('shared_unknown') or {}; revision=shared.get('revision') or {}
        finite=(row.get('causal_use') or {}).get('finite_U') or {}
        for fact,value in (finite.get('fresh_use') or {}).get('benefits',{}).items():
            if fact in origins:
                origin=origins[fact]
                later_use.append(dict(fact=fact,origin_cycle=origin['cycle'],later_cycle=row['cycle'],
                    original_unknown=origin['unknown'],later_unknown=shared.get('identity'),
                    contribution=value,units='nats_per_latent_coordinate',
                    meaning='recorded leave-one-fact-out response prediction contribution, not external semantic truth'))
        if revision.get('observed_episode') is not None:
            origins['episode:'+str(revision['observed_episode'])]=dict(cycle=row['cycle'],unknown=shared.get('identity'))
    conseq=[r for r in metric if (r.get('event_world')or{}).get('phase')=='receive']
    truelearning=[r for r in conseq if(r.get('response_condition_learning')or{}).get('applied')]
    requests=[a for a in new if dict(a.get('delivery_receipts',[])).get('mother')=='delivered']
    usage=[]
    for eid,e in events.items():
        if eid in original_events:continue
        md=e.get('metadata')or{}
        if md.get('caregiver_api_usage') is not None or md.get('caregiver_cache_hit_tokens') is not None:usage.append(dict(event_id=eid,metadata=md))
    mechanism=read(work/'mechanism_report.json') if(work/'mechanism_report.json').exists()else{}
    report['arms'][arm]=dict(start=read(work/'start.json'),cycle=meta['cycle'],completed_learning_boundaries=len(trajectory),
        optimizer_updates=total,external_bytes=traffic,new_actions=len(new),mother_deliveries=len(requests),
        references=len(selected),local_exchange_references=sum(s['local_exchange']for s in selected),
        new_reply_reuse=len(chain),new_reply_reuse_chain=chain,selected_references=selected,
        later_prediction_uses=later_use,
        actual_response_learning=len(truelearning),mean_receive_metal_g=avg([r['metal_g']for r in conseq if r.get('metal_g')is not None]),
        signed_receive_progress=[r.get('progress') for r in conseq],trajectory=trajectory,probes=mechanism.get('probes',[]),
        full_seconds=mechanism.get('full_seconds'),final_dialogue_cursor=meta['mother_world']['mother_unified_port'].get('dialogue_cursor'),
        usage_events=usage,provider_state=meta['mother_world'].get('mother_provider_state'))
if len(report['arms'])==2:
    a,b=(report['arms'][k]for k in ('literal','exchange'))
    report['same_initial_state']={k:a['start'].get(k)==b['start'].get(k)for k in a['start']}
    common=sorted(set(t['updates']for t in a['trajectory'])&set(t['updates']for t in b['trajectory']))
    report['equal_update_slices']=[dict(updates=n,literal=next(t for t in a['trajectory']if t['updates']==n),exchange=next(t for t in b['trajectory']if t['updates']==n))for n in common]
    spec=read(RUN/'sealed_cases.json');report['sealed_future_cursor_not_reached']=all(x['final_dialogue_cursor']<spec['first_reserved_line']for x in report['arms'].values())
failed=ROOT/'scratch/continuation_contact_pair_20261129'
if(failed/'pair_report.json').exists():report['failed_first_attempt']=read(failed/'pair_report.json')
if(RUN/'pair_report.json').exists():report['pair_costs']=read(RUN/'pair_report.json')
out=ROOT/'results/published/cgb_continuation_contact_pair_20261129.json';out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:{f:v.get(f)for f in ('optimizer_updates','external_bytes','references','local_exchange_references','new_reply_reuse','actual_response_learning','full_seconds')}for k,v in report['arms'].items()},ensure_ascii=False))
