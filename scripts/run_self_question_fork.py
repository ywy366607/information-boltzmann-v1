"""Follow the body's own pending unknown across a matched, offline reply fork."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch
from scripts.ib_local import alif_executive as alif
from scripts.ib_local.event_participation import pending_expressions
from scripts.ib_local.life_runtime import load_strict_engine
from scripts.ib_local.unified_world_port import UnifiedWorldPort


def preview(engine,p):
    from scripts.ib_local.causal_relation_program import compose,revise,Evidence,Port,response_hypotheses
    from scripts.ib_local.prospective_decision import value
    ctx=p['decision_context']; st=ctx['_program_question_state']; src=ctx['_internal_source'].reshape(1,-1)
    pick=p['causal_use']['choice']; act=ctx['_internal_action'][pick:pick+1]
    path=ctx['_program_forecasts']['path']; dist=path['mother']; _,ys,_=response_hypotheses(engine.model,dist)
    mom=path.get('prediction_momentum');mom=None if mom is None else mom[pick:pick+1];ans=[]
    for y in ys[pick]:
        y=y[None];st1=revise(st,Evidence(src,act,y,Port.MOTHER,observed=False,encoded=True),model=engine.model)
        dec=compose(engine.model,st1,src,act,ridge=engine.relation_ridge,reward_valid=engine.reward_label_valid(wood=True),momentum=mom,mother=y if st.program_weights is not None else None)['decision']['mean']
        value(engine,st1,src,act,y,dec,mom); row=engine.prospective_decision_last[0];i=max(range(len(row['cases'])),key=row['question_probability'].__getitem__);q=row['cases'][i];j=max(range(len(q['proposal_probability'])),key=q['proposal_probability'].__getitem__)
        ans.append(dict(role=q['role'],identity=q['identity'],question_probabilities=row['question_probability'],preferred_program=q['programs'][j] if q['programs'] else None,proposal_probability=q['proposal_probability']))
    return ans


def run(source,work,arm):
    work.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    l=load_strict_engine(source,work,temp_dir=work/'tmp',warm_runtime=True);e=l.engine
    try:
        base=e.world;port=UnifiedWorldPort(base,caregiver=None,auto_commit=False);merged=base.state_dict();merged.update(getattr(base,'retained',None) or {});port.load_state_dict(merged);port.attach_engine(e);ad=port.attach_event_world_v21();e.world=port
        # No provider is configured, but a delivered social reply remains a legal
        # gaze target. Restore the saved presence instead of hiding its inbox.
        meta=json.loads((source.parent/'last.metadata.json').read_text('utf8')); original=meta['mother_world']['mother_unified_port']['event_world_v21']['store']['objects']['mother']
        if original['presence']=='present':
            port.presence_roster['mother']={k:original[k] for k in ('label','description')};port.mother_present=True
        ad.sync_objects_from_port()
        store=ad.store;origin='action:353'; eid='event:486';ev=store.events[eid];alt=store.events['event:395'];p=next(x for x in pending_expressions(e) if x['action_id']==origin);ctx=p['decision_context']
        report=dict(source=l.source_sha,cycle=l.cycle,arm=arm,origin=origin,roles=ctx['_program_question_roles'],pre_question=ctx['_program_pre_question'],route=list(store.actions[origin].intended_recipients),utterance=store.actions[origin].payload_bytes.decode(),rows=[])
        if arm=='preview':
            with torch.no_grad():report['conditional_next']=preview(e,p)
            return report
        if arm=='other':
            assert len(alt.payload_bytes)==len(ev.payload_bytes) and store.actions[alt.reply_to_action_ids[0]].payload_bytes==store.actions[origin].payload_bytes
            store.events[eid]=replace(ev,payload_bytes=alt.payload_bytes,payload_hash='')
        t0=store.clocks.world_time; report['incoming']=store.events[eid].payload_bytes.decode()
        for i in range(12):
            ad._now(t0+i+1)
            if not e.alif_executive_state['pending_spike'] and (port.has_pending_interrupt() or port.has_followup_opportunity()):
                e.alif_executive_state.update(pending_spike=True,external_interrupt=True)
            port.set_cycle_hint(l.cycle+i+1);_,row=alif.step_body(e);ew=row.get('event_world') or {};phase=ew.get('phase');su=row.get('shared_unknown') or {};roles=(row.get('causal_program') or {}).get('roles') or {};dispatch=ew.get('dispatch') or {};world=row.get('world') or {}
            report['rows'].append(dict(i=i,phase=phase,kind=row.get('kind'),consumed=ew.get('event_ids',[]),objects=(ew.get('attention_decision') or {}).get('selected_object_ids',[]),unknown=su.get('identity'),role=su.get('role'),signature=roles.get('binding_signature'),selected=(row.get('causal_program') or {}).get('pre_question',{}).get('selected'),anchor=roles.get('anchor_identity'),revision=(su.get('revision') or {}).get('observed_episode'),recipients=ew.get('recipients'),send=dispatch.get('action_id'),speech=world.get('child_text'),choice=row.get('choice'),probabilities=(row.get('causal_program') or {}).get('pre_question',{}).get('question_probabilities')))
            if phase=='express' and any(eid in rec['consumed'] for rec in report['rows']):break
        return report
    finally:e.model._causal_archive.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('work',type=Path);p.add_argument('arm',choices=['preview','actual','other']);a=p.parse_args();r=run(a.source,a.work,a.arm);(a.work/'result.json').write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf8');print(ascii(r))
