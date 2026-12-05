"""Read-only whole-body conditional adaptation/gradient and cost check.

Uses only actual retained transitions. No optimizer step, external dispatch,
paid caregiver call or synthetic capability task is run.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from scripts.check_shared_event_consequence_body import tree_hash
from scripts.ib_local.life_runtime import load_strict_engine
from scripts.ib_local import causal_relation_program as program
from scripts.ib_local.finite_use_value import (
    causal_replay_distributions, configure_revision_learning, revision_training_loss,
    response_calibration, expected,
)
from scripts.ib_local.causal_use_value import queries
from scripts.ib_local.shared_unknown_bindings import _row, _with_constraints
from scripts.ib_local.preview_runtime import preview_scope
from scripts.ib_local.joint_response import predictive_score

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()


def main(args):
    tick=time.perf_counter(); original_source=digest(args.source)
    args.work.mkdir(parents=True,exist_ok=False)
    loaded=load_strict_engine(args.source,args.work,temp_dir=args.work/'runtime',warm_runtime=False)
    print('restored actual source; checking held-out support learning',flush=True)
    e=loaded.engine; model=e.model; archive=model._causal_archive
    state=_with_constraints(archive,e._program_question_state,_row(archive,args.unknown))
    e._program_question_state=state
    facts=queries(e,state)[:e.replay_batch]
    if len(facts)<2: raise ValueError('two actual retained queries required for this component check')
    original_predict=model.predict_observed; original_posterior=program.posterior
    before_model=tree_hash(model.state_dict()); before_optimizer=tree_hash(e.optimizer.state_dict())
    writes=archive.db.total_changes
    try:
        model.predict_observed=lambda *a,**kw: (_ for _ in ()).throw(AssertionError('extra full backbone execution'))
        source=e._internal_source.reshape(1,-1); actions=e._internal_action[:2]
        with torch.no_grad(),preview_scope(model):
            configure_revision_learning(e,loaded.config,schema=6)
            distribution=program.mechanism(model,state,source.expand_as(actions),actions,ridge=e.relation_ridge)
            old_u=expected(e,state,source.expand_as(actions),actions,distribution,facts)
            configure_revision_learning(e,loaded.config,schema=7)
            current_u=expected(e,state,source.expand_as(actions),actions,distribution,facts)
            torch.testing.assert_close(current_u,old_u,rtol=0,atol=0)
            cal=response_calibration(e,state,facts)
            latest=max(facts,key=lambda f:f.stamp)
        target=model.encoder(latest.outcome).detach()
        params=[(n,p) for n,p in model.named_parameters() if p.requires_grad and
                (n.startswith('encoder.') or n.startswith('long_predictor.') or
                 n.startswith('mother_from_boundary.') or n.startswith('relation_basis.'))]
        def adaptation_grad():
            ds,counts=causal_replay_distributions(e,state,[latest])
            loss=-predictive_score(model,ds[0],target).mean()
            gs=torch.autograd.grad(loss,[p for n,p in params],allow_unused=True)
            assert all(g is None or bool(torch.isfinite(g).all()) for g in gs)
            return loss.detach(),gs,counts
        loss,full,latest_counts=adaptation_grad()
        if latest_counts[0]<1: raise ValueError('source contains no strictly ordered retained support for this check')
        def frozen_support(x,y,q,ridge,**kw):
            return original_posterior(x.detach(),y.detach(),q,ridge,**kw)
        program.posterior=frozen_support
        _,detached,_=adaptation_grad()
        program.posterior=original_posterior
        contributions={}
        for (name,p),a,b in zip(params,full,detached):
            a=torch.zeros_like(p) if a is None else a
            b=torch.zeros_like(p) if b is None else b
            norm=float((a-b).norm())
            if norm>0: contributions[name]=norm
        assert contributions
        # The same prefix constraints drive both loss and extra-lookahead qualification.
        _,counts=causal_replay_distributions(e,state,facts)
        timings={6:[],7:[]}; reports={}
        for repeat in range(args.repeats+1):
            for schema in ((6,7) if repeat%2==0 else (7,6)):
                configure_revision_learning(e,loaded.config,schema=schema)
                e.optimizer.zero_grad(set_to_none=True)
                if str(e.device).startswith('cuda'): torch.cuda.synchronize()
                start=time.perf_counter()
                value,detail=revision_training_loss(e,source[0],actions[0],None,facts)
                value.backward()
                assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
                if str(e.device).startswith('cuda'): torch.cuda.synchronize()
                if repeat: timings[schema].append(time.perf_counter()-start)
                reports[schema]=detail
                e.optimizer.zero_grad(set_to_none=True)
        assert reports[7]['causal_support_counts']==counts
        result=dict(date='2026-11-30',source=str(args.source),source_sha256=original_source,
            parameters=sum(p.numel() for p in model.parameters()),unknown=args.unknown,
            queries=[dict(identity=f.fact_id,stamp=f.stamp,earlier_supports=c) for f,c in zip(facts,counts)],
            later_query=latest.fact_id,later_query_causal_loss=float(loss),
            support_gradient_contribution_norms=contributions,calibration=cal,
            shared_training={str(k):v for k,v in reports.items()},
            seconds={str(k):dict(samples=v,median=statistics.median(v)) for k,v in timings.items()},
            timing_target=None,
            timing_protocol='bounded replay component with no incoming reply; one warmup; alternating old/new order; same actual queries and parameters; forward+backward without optimizer step; no whole-life throughput claim',
            current_U_exact=True,model_unchanged=tree_hash(model.state_dict())==before_model,
            optimizer_unchanged=tree_hash(e.optimizer.state_dict())==before_optimizer,
            sql_unchanged=archive.db.total_changes==writes,source_unchanged=digest(args.source)==original_source,
            optimizer_steps=0,new_world_calls=0,full_verification_seconds=time.perf_counter()-tick,
            scope='strict earlier-support adaptation at CURRENT shared parameters; not frozen historical predictions or new-task external accuracy',
            code_sha256={name:digest(ROOT/name) for name in (
                'scripts/ib_local/finite_use_value.py','scripts/ib_local/causal_relation_program.py',
                'scripts/ib_local/navigation_causal_program.py')})
        assert all(result[k] for k in ('model_unchanged','optimizer_unchanged','sql_unchanged','source_unchanged'))
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({k:result[k] for k in ('parameters','queries','support_gradient_contribution_norms','seconds','current_U_exact','model_unchanged','optimizer_unchanged','sql_unchanged','source_unchanged')},ensure_ascii=False),flush=True)
    finally:
        model.predict_observed=original_predict; program.posterior=original_posterior
        archive.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True); p.add_argument('--work',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True); p.add_argument('--unknown',required=True)
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    if args.repeats<1: p.error('positive timing repeats required')
    main(args)
