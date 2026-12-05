from pathlib import Path
import os, sys, hashlib, json, time, copy
os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r))
import torch
from scripts.ib_local.life_runtime import load_strict_engine
from scripts.ib_local.finite_use_value import configure_revision_learning,response_calibration,revision_training_loss,expected
from scripts.ib_local.causal_use_value import queries
from scripts.ib_local.shared_unknown_bindings import _row,_with_constraints
from scripts.ib_local.causal_relation_program import mechanism
from scripts.ib_local.preview_runtime import preview_scope
from scripts.check_shared_event_consequence_body import tree_hash

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
import argparse
parser=argparse.ArgumentParser(description='Read-only actual-body conditional-learning component verification; no world or optimizer steps.')
parser.add_argument('--source',type=Path,required=True)
parser.add_argument('--work',type=Path,required=True)
parser.add_argument('--report',type=Path,required=True)
parser.add_argument('--unknown')
args=parser.parse_args()
source=args.source
work=args.work
work.mkdir(exist_ok=False)
source_hash=digest(source)
loaded=load_strict_engine(source,work,temp_dir=work/'runtime',warm_runtime=False)
e=loaded.engine;archive=e.model._causal_archive
state=_with_constraints(archive,e._program_question_state,_row(archive,args.unknown or e._program_question_state.binding.identity))
e._program_question_state=state
facts=queries(e,state)[:e.replay_batch]
# A model component check uses only already observed material; no external step.
s=e._internal_source.reshape(1,-1)
a=e._internal_action[:2]
sources=s.expand_as(a)
before=tree_hash(e.model.state_dict());opt_before=tree_hash(e.optimizer.state_dict());changes=archive.db.total_changes
old_predict=e.model.predict_observed
e.model.predict_observed=lambda *a,**k: (_ for _ in ()).throw(AssertionError('unexpected extra GDN execution'))
report=dict(source=str(source),source_sha256=source_hash,queries=len(facts),parameters=sum(p.numel() for p in e.model.parameters()),new_world_calls=0,optimizer_steps=0,unknown=state.binding.identity,query_identities=[f.fact_id for f in facts])
try:
 with torch.no_grad(),preview_scope(e.model):
  configure_revision_learning(e,loaded.config,schema=4)
  d=mechanism(e.model,state,sources,a,ridge=e.relation_ridge)
  t=time.perf_counter();old_current,old_future=expected(e,state,sources,a,d,facts,return_future=True)
  if e.device=='cuda' or str(e.device).startswith('cuda'):torch.cuda.synchronize()
  report['schema4_component_seconds']=time.perf_counter()-t
 with torch.no_grad(),preview_scope(e.model):
  configure_revision_learning(e,loaded.config,schema=5)
  t=time.perf_counter();cal=response_calibration(e,state,facts)
  if str(e.device).startswith('cuda'):torch.cuda.synchronize()
  report['conditional_calibration_seconds']=time.perf_counter()-t
  d=mechanism(e.model,state,sources,a,ridge=e.relation_ridge)
  t=time.perf_counter();cur,fut=expected(e,state,sources,a,d,facts,return_future=True)
  if str(e.device).startswith('cuda'):torch.cuda.synchronize()
  report['schema5_component_seconds_after_calibration']=time.perf_counter()-t
  torch.testing.assert_close(cur,old_current,rtol=0,atol=0)
  report.update(calibration=cal,current_U_exact=True,old_future=old_future.tolist(),qualified_future=fut.tolist())
 e.optimizer.zero_grad(set_to_none=True)
 loss,training=revision_training_loss(e,s[0],a[0],None,facts)
 loss.backward()
 report['shared_training']=training
 report['gradient_parameters']=sum(p.grad is not None and bool((p.grad!=0).any()) for p in e.model.parameters())
 e.optimizer.zero_grad(set_to_none=True)
 if len(facts)>1:
  from scripts.ib_local.finite_use_value import conditional_response_scores,conditional_response_loss
  ds=[mechanism(e.model,state,f.source,f.action,exclude_fact=f.fact_id,ridge=e.relation_ridge) for f in facts]
  ys=e.model.encoder(torch.cat([f.outcome for f in facts]))
  paired=conditional_response_loss(conditional_response_scores(e.model,ds,ys,shared_base=True))/ys.shape[-1]
  names,params=zip(*((n,p) for n,p in e.model.named_parameters() if p.requires_grad))
  grads=torch.autograd.grad(paired,params,allow_unused=True)
  report['conditional_gradient_norms']={n:float(g.norm()) for n,g in zip(names,grads) if g is not None and bool((g!=0).any())}
  assert report['conditional_gradient_norms']
 report.update(model_unchanged=tree_hash(e.model.state_dict())==before,optimizer_unchanged=tree_hash(e.optimizer.state_dict())==opt_before,sql_unchanged=archive.db.total_changes==changes,source_unchanged=digest(source)==source_hash)
 assert all(report[k] for k in ('model_unchanged','optimizer_unchanged','sql_unchanged','source_unchanged'))
 report['scope']='actual source read-only latent component/gradient check; no growth, external accuracy or scaling claim; timings are one cold component sample'
 report['code_sha256']={name:digest(r/name) for name in ('scripts/ib_local/finite_use_value.py','scripts/ib_local/causal_use_value.py','scripts/ib_local/persistent_rhythm.py')}
 out=args.report;out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False),flush=True)
finally:
 e.model.predict_observed=old_predict
 archive.close()
