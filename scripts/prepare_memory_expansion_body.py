"""Expand a complete real body without learning or new world requests.

The function-preserving workspace can grow at this committed boundary. The
native relation replacement waits for the original issued actions and actor
credit; their shapes, identities and predictions are never discarded.
"""
from __future__ import annotations
import argparse,copy,gc,json,math,time
from pathlib import Path
import numpy as np
import torch
from scripts.prepare_shared_learning_body import metadata,restored,release,same_archive_rows
from scripts.ib_local.audit_joint_restore import canonical,fingerprints
from scripts.ib_local.checkpoint_digest import state_digest
from scripts.ib_local.compressed_checkpoint import checkpoint_stream
from scripts.ib_local.mother_checkpoint import save
from scripts.ib_local.relation_read_adoption import request
from scripts.ib_local.past_present_coevolution import refresh_workset
from scripts.ib_local.run_causal_water_reply import sha256_file
from scripts.ib_local.language_action import peek

ROOT=Path(__file__).resolve().parents[1]


def physical_fingerprints(path, old_slots):
    with checkpoint_stream(path) as stream:state=torch.load(stream,map_location='cpu',weights_only=False)
    field=state['config']['past_present_coevolution'];slots,rank=field['slots'],field['rank']
    new_shape=tuple(state['engine']['recurrent'].shape)
    old_size=new_shape[-1]-(slots-old_slots)*rank
    if slots>old_slots:
        for name,value in list(state['model'].items()):
            if '.coevolution.' not in name:continue
            local=name.split('.coevolution.',1)[1]
            if local not in ('anchors','slots_id','versions','valid','preference'):continue
            axis=1 if local=='anchors' else 0
            index=[slice(None)]*value.ndim;index[axis]=slice(old_slots,None)
            assert bool((value[tuple(index)]==(-1 if local=='versions' else 0)).all()),name
            index[axis]=slice(0,old_slots)
            state['model'][name]=value[tuple(index)].contiguous()
    def project(value):
        if torch.is_tensor(value) and tuple(value.shape)==new_shape and slots>old_slots:
            assert not bool(value[...,old_size:].any()),'new recurrent cells must initially be zero'
            return value[...,:old_size].contiguous()
        if isinstance(value,dict):return {k:project(v) for k,v in value.items()}
        if isinstance(value,(tuple,list)):return type(value)(project(v) for v in value)
        return value
    state['engine']=project(state['engine'])
    state['engine'].pop('pending_relation_read_spec',None)
    for plan in state['engine'].get('rhythm_state',{}).get('plans',{}).values():plan['stamp']=None
    result={k:state_digest(canonical(v))['sha256'] for k,v in state.items() if k!='config'}
    del state;gc.collect()
    return result


def decode_samples(engine, repeats=5):
    times=[]
    probability=peek(engine.table,int(engine.pending))
    for i in range(repeats+1):
        engine.decision.start(engine.recurrent)
        torch.cuda.synchronize() if engine.device.type=='cuda' else None
        tick=time.perf_counter()
        engine.decision.step(int(engine.pending),probability)
        torch.cuda.synchronize() if engine.device.type=='cuda' else None
        if i:times.append(time.perf_counter()-tick)
    return times


def main(args):
    import statistics
    if args.output.exists() or args.runtime.exists():raise ValueError('new output/runtime required')
    started=time.perf_counter();origin=metadata(args.source)
    spec=json.loads(args.spec.read_text(encoding='utf-8-sig'))
    old_slots=origin['config']['past_present_coevolution']['slots']
    before=physical_fingerprints(args.source,old_slots)
    print('source history fingerprints captured',flush=True)
    loaded=restored(args.source,args.output,args.runtime/'adoption',adopt=False)
    engine=loaded.engine
    try:
        data=np.asarray(engine.world.data,dtype=np.uint8)
        start=min(int(engine.world.cursor),max(0,len(data)-8))
        ids=torch.as_tensor(data[start:start+8].copy(),device=engine.device,dtype=torch.long)[None]
        lp=engine.model.encoder.weight.new_full((1,len(ids[0]),256),-math.log(256))
        original_recurrent=engine.recurrent.detach().clone()
        with torch.no_grad():baseline=engine.model.predict(ids,engine.recurrent,lp)[0].detach().clone()
        old_decode=decode_samples(engine)
        receipt=request(engine,loaded.config,spec)
        assert receipt['status']=='waiting_for_issued_credit',receipt
        assert torch.equal(engine.recurrent[...,:original_recurrent.shape[-1]],original_recurrent)
        with torch.no_grad():expanded=engine.model.predict(ids,engine.recurrent,lp)[0]
        delta=float((expanded-baseline).abs().max())
        torch.testing.assert_close(expanded,baseline,rtol=5e-5,atol=1e-5)
        new_decode=decode_samples(engine)
        committed=save(engine,args.output,loaded.cycle,loaded.config)
        after=physical_fingerprints(args.output/'last.pt.gz',old_slots)
        assert before==after,{k:before[k]==after.get(k) for k in before}
        archive_rows=same_archive_rows(origin['config']['causal_archive']['snapshot'],loaded.config['causal_archive']['snapshot'])
        # Actual signed history chooses the supplemental read; this private
        # component is performed AFTER the complete continuation is saved.
        real_admission=refresh_workset(engine)
        # Native-coordinate gradient check uses the SAME original real queries;
        # the temporary candidate is not installed in the pending individual.
        from scripts.ib_local.shared_relation_basis import NativeRelationBasis
        from scripts.ib_local.shared_unknown_bindings import _row,_with_constraints
        from scripts.ib_local.causal_use_value import queries
        from scripts.ib_local.finite_use_value import revision_training_loss
        archive=engine.model._causal_archive
        state=_with_constraints(archive,engine._program_question_state,_row(archive,args.unknown))
        engine._program_question_state=state
        facts=queries(engine,state)[:engine.replay_batch]
        module=NativeRelationBasis(engine.model.encoder.out_features,device=engine.device)
        initialization=module.initialize(engine.model)
        old=engine.model.relation_basis;module.log_noise=old.log_noise
        try:
            engine.model.relation_basis=module
            value,detail=revision_training_loss(engine,facts[0].source[0],facts[0].action[0],None,facts)
            grad,=torch.autograd.grad(value,[module.log_relevance])
            assert bool(torch.isfinite(grad).all()) and float(grad.norm())>0
            native=dict(initialization=initialization,gradient_norm=float(grad.norm()),queries=len(facts),report=detail)
        finally:engine.model.relation_basis=old
        cycle=loaded.cycle;count=sum(p.numel() for p in engine.model.parameters())
        archive_path=Path(loaded.config['causal_archive']['snapshot'])
    finally:
        release(loaded);del loaded,engine;gc.collect();torch.cuda.empty_cache()
    checkpoint=args.output/'last.pt.gz'
    saved=fingerprints(checkpoint)
    check=restored(checkpoint,args.runtime/'restore'/'body',args.runtime/'restore'/'work',adopt=False)
    try:
        assert check.engine.model.body.coevolution.slots==spec['workspace_slots']
        assert check.engine.pending_relation_read_spec==spec
        assert check.engine.model.relation_basis.schema==1
        save(check.engine,check.output,check.cycle,check.config)
        check_path=check.output/'last.pt.gz'
    finally:
        release(check);del check;gc.collect();torch.cuda.empty_cache()
    roundtrip=fingerprints(check_path)
    assert saved==roundtrip,'full expanded continuation must restore exactly'
    assert sha256_file(args.source)==origin['checkpoint_sha256']
    result=dict(date='2026-11-30',source=str(args.source),source_sha256=origin['checkpoint_sha256'],
        output=str(checkpoint),output_sha256=committed,cycle=cycle,parameters=count,
        specification=spec,request_status=receipt,physical_history_preserved=before==after,
        function_max_abs_error=delta,exact_full_restore=saved==roundtrip,
        causal_archive_rows_preserved=archive_rows,causal_archive_snapshot=str(archive_path),
        actual_history_admission=real_admission,native_candidate=native,
        decode_seconds=dict(old=old_decode,expanded=new_decode,old_median=statistics.median(old_decode),expanded_median=statistics.median(new_decode)),
        cost_scope='same real anchor, one-byte original captured decision; five warm samples per layout, no whole-life speed claim; decode uses fixed-capacity graph, differentiable training selects active cells',
        active_relation_schema=1,requested_relation_schema=2,active_support_capacity=8,
        requested_support_capacity=spec['evidence_budget'],
        source_unchanged=True,world_events=0,optimizer_updates=0,paid_calls=0,
        elapsed_seconds=time.perf_counter()-started,
        code_sha256={name:sha256_file(ROOT/name) for name in (
            'scripts/prepare_memory_expansion_body.py','scripts/ib_local/past_present_coevolution.py',
            'scripts/ib_local/relation_read_adoption.py','scripts/ib_local/coev_decode_fused.py',
            'scripts/ib_local/run_mother_continuation.py','scripts/run_unified_mengli_life.py',
            'scripts/ib_local/autonomous_runtime.py')})
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('cycle','parameters','request_status','function_max_abs_error','physical_history_preserved','exact_full_restore','actual_history_admission','decode_seconds')},ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','output','runtime','spec','report'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--unknown',default='unknown:6891')
    main(p.parse_args())
