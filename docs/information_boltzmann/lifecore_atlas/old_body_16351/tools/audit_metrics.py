"""Recompute the published-run telemetry denominators; does not run the body."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
from zipfile import ZipFile

def summary(x):
    x = [float(v) for v in x if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)]
    return dict(n=len(x),mean=statistics.mean(x),median=statistics.median(x),min=min(x),max=max(x),
                nonzero=sum(v!=0 for v in x),total=sum(x)) if x else dict(n=0)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('logs',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    with a.logs.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='b1997c13a1da5105b479c90843ba8e6d2ad38ca61555f10b85719efc22a4e549'
    with ZipFile(a.logs) as z:
        m=[json.loads(l) for l in z.read('metrics.jsonl').splitlines()]
        ev=[json.loads(l) for l in z.read('events.jsonl').splitlines()]
        cfg=json.loads(z.read('last.metadata.json'))['config']
    def get(obj,*keys):
        for k in keys:
            obj=(obj or {}).get(k)
        return obj
    def hist(vals):
        return dict(Counter(str(v) for v in vals))
    def stat(rows,*ks):
        return summary(get(r,*ks) for r in rows)
    phases={p:[r for r in m if get(r,'event_world','phase')==p] for p in ('receive','express')}
    sp=[r for r in m if (r.get('self_bytes') or 0)>0 and r.get('utterance_hex')]
    down=[]
    for r in sp:
        drafts=get(r,'event_world','conditioned_drafts')
        if not drafts:
            continue
        d=drafts['candidates'][drafts['selected']]
        recipients=get(r,'event_world','recipients') or []
        receipts=get(r,'event_world','dispatch','delivery_receipts') or {}
        down.append(dict(cycle=r['cycle'],draft_object=d['object'], intended=recipients,
                         delivered=[k for k,v in receipts.items() if v=='delivered'],
                         payload_matches=d['words']==r['utterance_hex'],
                         unknown_role=get(r,'shared_unknown','role'),
                         unknown_participant=get(r,'shared_unknown','participant_id'),
                         unknown_identity=get(r,'shared_unknown','identity')))
    logits_tv={}
    for p, rows in {**phases,'spoken':sp}.items():
        tv=[]; margins=0
        for r in rows:
            h=r['habit_logits']
            e=[math.exp(v-max(h)) for v in h]
            q=[v/sum(e) for v in e]
            t=r['choice_probability']
            tv.append(.5*sum(abs(x-y) for x,y in zip(q,t)))
            margins+=max(range(len(h)),key=h.__getitem__)!=max(range(len(t)),key=t.__getitem__)
        logits_tv[p]=dict(tv=summary(tv),argmax_diff=margins)
    ri=[r for r in m if r.get('internal_rollout')]
    # Exclude the third masked/unavailable option in the declared speech-only action menu.
    rollout={k:summary(max(v[:2])-min(v[:2]) for r in ri if (v:=get(r,'internal_rollout',k)))
             for k in ('predicted_future','baseline_future','shuffled_future')}
    cond=[d for d in down if d['draft_object'] is not None]
    directed=[d for d in cond if d['intended']]
    named=[d for d in down if d['unknown_participant'] not in ('open',None) and d['intended']]
    efs=[f for r in m for f in r.get('expression_feedback') or []]
    credits=[f for r in m for f in get(r,'event_world','credit_results') or []]
    d=dict(
        rows=len(m), event_kinds=hist(r['kind'] for r in ev),
        phase_counts={k:len(v) for k,v in phases.items()},speech_only=cfg['speech_only'],spoken=len(sp),
        ui_activities=hist(get(r,'learning_trace','situation','activity') for r in m),
        driver_labels={k:hist(get(r,'learning_trace','expression_choice','push_summary')=='习惯主导' for r in rows)
                       for k,rows in {**phases,'spoken':sp}.items()},
        mirror_memory={k:{field:{'present':sum(get(r,'learning_trace','memory_recall',field) is not None for r in rows),
                                  'nonempty':sum(bool(get(r,'learning_trace','memory_recall',field)) for r in rows)}
                          for field in ('warmed_relations','top_slots','loaded_episodes')}
                        for k,rows in {**phases,'spoken':sp}.items()},
        rooted_gaze_credit=stat(m,'gaze_credit'),
        gaze_receipt_credit_rows=hist((f.get('kind'),f.get('application_status'),f.get('applied')) for f in credits),
        question_context_byte_tv={k:stat(rows,'question_context','decision_byte_probability_tv')
                                  for k,rows in {**phases,'spoken':sp}.items()},
        habit_vs_actual=logits_tv,
        imagination_abs={k:summary(abs(r['imagination_offset'][0]) for r in rows)
                         for k,rows in {**phases,'spoken':sp}.items()},
        module_tv={k:{p:stat(rows,k) for p,rows in {**phases,'spoken':sp}.items()}
                   for k in ('wood_policy_tv','residual_policy_tv','water_direct_choice_tv','episodic_policy_tv')},
        directed=dict(conditioned=len(cond), abs_tuple_conflict=sum(z['draft_object'] not in z['intended'] for z in cond),
                      directed=len(directed), directed_conflict=sum(z['draft_object'] not in z['intended'] for z in directed),
                      actual_delivered=sum(bool(d['delivered']) for d in directed),
                      named_unknown_directed=len(named),
                      named_unknown_directed_miss=sum(d['unknown_participant'] not in d['intended'] for d in named),
                      unknown_participants=hist(d['unknown_participant'] for d in down),
                      unknown_roles=hist(d['unknown_role'] for d in down),
                      events=[r for r in down if r['cycle'] in (16042,16101)]),
        nll={k:stat(m,k) for k in ('mother_response_nll','ambient_response_nll','self_speech_nll')},
        gate=hist(get(r,'three_tier_gate','tier') for r in m),
        slow_read_validation={k:hist(get(r,'slow_response_validation',k) for r in m if r.get('slow_response_validation'))
                              for k in ('qualified','envelope_qualified','contrast_flipped')},
        epi={k:hist(get(r,'causal_use','epistemic_value','state') for r in rows) for k,rows in phases.items()},
        internal_rollout=rollout,
        rollout_errors={k:stat(ri,'internal_rollout',k) for k in ('next_boundary_prequential_mse','unchanged_state_prequential_mse','other_action_prequential_mse','choice_probability_tv')},
        internal_samples=dict(top=stat(m,'internal_transition_samples'),
                              self_nested=stat(m,'self_evolution','internal_transition_samples'),
                              alif_nested=stat(m,'alif_executive','internal_transition_samples')),
        native_boundary_counts={k:stat(m,k) for k in ('boundary_intervention_samples','recipient_prediction_samples')},
        native_boundary_diagnostic_keys=hist(k for r in m for k in r if ('intervention' in k or 'recipient_prediction' in k)),
        self_mode=hist(get(r,'self_evolution','self_cons_credit_mode') for r in phases['express']),
        self_heard_bytes=stat(sp,'self_evolution','self_heard_bytes'),
        self_memory_committed=hist(get(r,'self_evolution','memory_committed') for r in phases['express']),
        nonempty_reused_from_self=sum(bool(get(r,'learning_trace','followup','reused_from_self')) for r in m),
        self_coord=stat(m,'self_evolution','self_cons_coord_shift'),
        self_reuse_probability=summary(r['choice_probability'][2] for r in m if r.get('choice_probability')),
        self_reused_slot=hist(r.get('reused_slot') for r in m),
        lexical_followup=hist(get(r,'learning_trace','followup','status') for r in m),
        temp={k:stat(m,'phase_boltzmann',k) for k in ('last_pressure','last_thermostat_scale','lang_inv_temp_scale','mem_inv_temp_scale','act_inv_temp_scale')},
        write={k:stat(m,'write_side_diagnostics',k) for k in ('grad_step_cosine','encoder_gram_drift','raw_encoder_gram_drift','distilled_to_slow_weights')},
        expression_feedback=hist(f.get('gain_source') for f in efs),
        expression_feedback_optimizer=hist((f.get('gain_source'),f.get('optimizer_called')) for f in efs),
        revisions_committed=sum(get(r,'shared_unknown','revision','committed') is True for r in m),
    )
    a.out.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')

if __name__=='__main__':
    main()
