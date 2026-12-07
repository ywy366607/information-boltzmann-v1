"""Read-only audit of 16351. Usage: python verify_mengli_16351.py logs.zip [archive.sqlite].
Use assets from github.com/ywy366607/information-boltzmann-v1/releases/tag/checkpoint-old-body-16351-20261207.
"""
import hashlib,json,sqlite3,statistics,sys,zipfile
from collections import Counter
from pathlib import Path
L='b1997c13a1da5105b479c90843ba8e6d2ad38ca61555f10b85719efc22a4e549'
D='6f39a72f91af89ac0e298cd3eae822743fc97bb514e8fbe313abec3b0b49536d'
def valid(p,d):
 with open(p,'rb') as f:
  if hashlib.file_digest(f,'sha256').hexdigest()!=d:raise SystemExit('SHA-256 mismatch: '+str(p))
def path(x,*ks):
 for k in ks:x=x.get(k) if isinstance(x,dict) else None
 return x
def vals(rs,*ks):
 return [x for r in rs if (x:=path(r,*ks)) is not None]
def stats(xs):
 return dict(n=len(xs),mean=statistics.mean(xs),minimum=min(xs),maximum=max(xs))
def main():
 valid(sys.argv[1],L)
 with zipfile.ZipFile(sys.argv[1]) as z:
  rows=[json.loads(l) for l in z.read('metrics.jsonl').splitlines() if l.strip()]
  meta=json.loads(z.read('report.json'))
 fired=[r for r in rows if r.get('spoke')]
 receive=[r for r in rows if path(r,'event_world','phase')=='receive']
 raw=Counter(); admiss=Counter(); participants=Counter()
 examples={}
 for r in fired:
  event=r['event_world']; s=event['conditioned_drafts']
  draft=s['candidates'][s['selected']]['object']; to=event['recipients']
  raw[(('specified' if draft else 'generic'),('directed' if to else 'public'),draft in to)]+=1
  u=r.get('shared_unknown') or {}
  participants[u.get('participant_id')]+=1
  scope=tuple(to)
  g=lambda d: () if d['object'] is None else (d['object'],)
  if g(s['candidates'][s['selected']])==scope:state='keep'
  elif any(g(d)==scope for d in s['candidates']):state='alternate'
  else:state='replan'
  admiss[state]+=1
  if r['cycle'] in (16042,16101):examples[r['cycle']]=dict(chosen_condition=draft,recipients=to,concern_participant=u.get('participant_id'),concern_type=u.get('role'),action_id=event['dispatch']['action_id'])
 print('cycles',len(rows),'receive',len(receive),'express_phase',sum(path(r,'event_world','phase')=='express' for r in rows),'spoken',len(fired))
 print('activity',Counter(vals(rows,'learning_trace','situation','activity')))
 print('draft_scope',raw,'strict_scope_replay',admiss,'participant',participants,'examples',examples)
 for name,rs in [('receive',receive),('spoken',fired)]:
  for k in ('warmed_relations','top_slots','loaded_episodes'):
   x=[path(r,'learning_trace','memory_recall',k) for r in rs]
   print('recall',name,k,len(x),sum(bool(v) for v in x),sum(v is None for v in x))
 priors=[path(r,'learning_trace','expression_choice','push_summary') for r in fired]
 print('speech_summary',Counter(priors))
 for key in ('wood_policy_tv','episodic_policy_tv','water_direct_choice_tv','residual_policy_tv','response_nll','ambient_response_nll','mother_response_nll','self_speech_nll'):
  print(key,stats(vals(rows,key)))
 print('qcontext_all',stats(vals(rows,'question_context','decision_byte_probability_tv')))
 print('qcontext_spoken',stats(vals(fired,'question_context','decision_byte_probability_tv')))
 print('qcontext_transition_steps',sum(x>0 for x in vals(rows,'question_context','conditional_transition','parameter_step')))
 gaze=[x for r in rows for x in path(r,'event_world','credit_results') or []]
 print('credit',len(gaze),Counter((x['decision_id'].split(':')[0],x.get('application_status')) for x in gaze))
 print('gaze_credit_legacy_nonempty',sum(bool(r.get('gaze_credit')) for r in rows))
 for pathx in [('internal_transition_samples',),('self_evolution','internal_transition_samples'),('self_evolution','self_cons_coord_shift'),('write_side_diagnostics','grad_step_cosine'),('write_side_diagnostics','raw_encoder_gram_drift'),('write_side_diagnostics','encoder_gram_drift'),('write_side_diagnostics','distilled_to_slow_weights')]:
  y=vals(rows,*pathx);print('.'.join(pathx),stats(y),'zero',y.count(0))
 print('self_cons_credit_mode',Counter(vals(rows,'self_evolution','self_cons_credit_mode')))
 print('reuse_slot_nonnull',len(vals(rows,'reused_slot')),'reuse_prob_nonzero',sum(p[2]!=0 for p in vals(rows,'choice_probability')))
 print('three_tier',Counter(vals(rows,'three_tier_gate','tier')))
 for k in ('predicted_future','shuffled_future'):
  print('within-row range',k,stats([max(x)-min(x) for x in vals(rows,'internal_rollout',k)]))
 print('next-boundary_MSE',[(k,stats(vals(rows,'internal_rollout',k))) for k in ('next_boundary_prequential_mse','other_action_prequential_mse','unchanged_state_prequential_mse')])
 print('imagination max abs per row',stats([max(map(abs,x)) for x in vals(rows,'imagination_offset')]))
 for k in ('last_pressure','lang_inv_temp_scale','mem_inv_temp_scale','act_inv_temp_scale'):
  print('phase',k,stats(vals(rows,'phase_boltzmann',k)))
 admits=vals(rows,'shared_unknown','revision','discovered_relation_admitted')
 print('causal_commit',sum(vals(rows,'learning_trace','response_revision','causal_committed')),'discovered',len(admits),'with_parents',sum(bool(x.get('parent_ids')) for x in admits))
 print('terminal eval',meta['restore_exact'],meta['evaluation']['combined_16384_mean_nll'],meta['evaluation']['fresh_64_facts']['mean_mse'])
 if len(sys.argv)>2:
  valid(sys.argv[2],D)
  db=sqlite3.connect(Path(sys.argv[2]).resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
  assert db.execute('pragma quick_check').fetchone()==('ok',)
  records={i:(s,json.loads(p)) for i,s,p in db.execute('select id,status,payload from discovered_relations')}
  active={i for i,(s,_) in records.items() if s=='active'}
  blocked={i:sorted(set(records[i][1].get('parent_ids') or ())-active) for i in active if not set(records[i][1].get('parent_ids') or ())<=active}
  print('archive',len(records),len(active),len(blocked),sorted(blocked.items()))
  print('slots',Counter(records[i][1].get('comp_slot') for i in active))
  print('episodes',db.execute('select count(*) from episodes').fetchone()[0])
if __name__=='__main__': main()
