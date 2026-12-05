"""Carry issued relation maps across the actual continuous-body metric upgrade."""
from pathlib import Path
from contextlib import contextmanager
import gc,json,time,copy
import torch
from scripts.ib_local import compressed_checkpoint
from scripts.prepare_shared_learning_body import restored,release,metadata,same_archive_rows
from scripts.ib_local.mother_checkpoint import save
from scripts.ib_local.relation_read_adoption import apply_requested,issued_geometry
from scripts.ib_local.event_participation import pending_expressions
from scripts.ib_local.finite_use_value import score_scope
from scripts.check_shared_event_consequence_body import tree_hash,file_hash
from scripts.ib_local.audit_joint_restore import canonical
from scripts.ib_local.checkpoint_digest import state_digest
R=Path(__file__).resolve().parents[1]

def expanded_archive_rows(left,right):
    """Only support-buffer tails may grow; all old entries stay exact."""
    import sqlite3,itertools
    dbs=[sqlite3.connect(Path(x).resolve().as_uri()+'?mode=ro',uri=True) for x in (left,right)]
    def empty(value):
        if isinstance(value,list):return all(empty(x) for x in value)
        return value == 0 or value is False
    def padded(a,b,path=()):
        if isinstance(a,dict) and isinstance(b,dict):
            assert a.keys()==b.keys(),path
            for k in a:padded(a[k],b[k],path+(k,))
        elif isinstance(a,list) and isinstance(b,list):
            assert len(b)>=len(a),path
            for i,(x,y) in enumerate(zip(a,b)):padded(x,y,path+(i,))
            assert all(empty(x) for x in b[len(a):]),path
        else:assert a==b,path
    try:
        schema='select type,name,tbl_name,sql from sqlite_master order by type,name'
        assert dbs[0].execute(schema).fetchall()==dbs[1].execute(schema).fetchall()
        result={}
        for name, in dbs[0].execute("select name from sqlite_master where type='table' order by name"):
            quoted='"'+name.replace('"','""')+'"'
            info=dbs[0].execute('pragma table_info('+quoted+')').fetchall()
            keys=[r[1] for r in sorted(info,key=lambda r:r[5]) if r[5]] or [r[1] for r in info]
            query='select * from '+quoted+' order by '+','.join('"'+k.replace('"','""')+'"' for k in keys)
            n=changed=0
            for a,b in itertools.zip_longest(*(d.execute(query) for d in dbs)):
                assert a is not None and b is not None,name
                if a!=b:
                    assert name=='relation_program' and a[0]==b[0],name
                    padded(json.loads(a[1]),json.loads(b[1]));changed+=1
                n+=1
            result[name]=dict(rows=n,zero_padded_support_records=changed)
        return result
    finally:
        for d in dbs:d.close()


def main():
    source=R/'scratch/joint_learning_growth_20261130/continuation_fast/life/body/last.pt.gz'
    output=R/'results/bodies/mengli_native_learning_13073_20261130'
    work=R/'scratch/native_learning_adoption_13073_20261130'
    retry=output.exists()
    if retry:assert (work/'adoption').exists(),'only retry this owned incomplete preparation'
    else:assert not work.exists()
    work.mkdir(exist_ok=retry);original=compressed_checkpoint.checkpoint_stream
    @contextmanager
    def stream(path,**kw):
        kw.setdefault('max_buffer_bytes',4*1024**3);kw.setdefault('spool_directory',work/'spool')
        with original(path,**kw) as f:yield f
    compressed_checkpoint.checkpoint_stream=stream
    def fingerprints(path):
        with stream(path) as f:data=torch.load(f,map_location='cpu',weights_only=False)
        for plan in data['engine'].get('rhythm_state',{}).get('plans',{}).values():plan['stamp']=None
        answer={k:state_digest(canonical(v))['sha256'] for k,v in data.items() if k!='config'}
        del data;gc.collect();return answer
    origin=metadata(source);started=time.perf_counter()
    loaded=restored(source,work/'retry_construct_output' if retry else output,work/('adoption_retry' if retry else 'adoption'),adopt=False);e=loaded.engine
    try:
        before_params={n:tree_hash(p) for n,p in e.model.named_parameters() if not n.startswith('relation_basis.')}
        noise=e.model.relation_basis.log_noise;noisehash=tree_hash(noise)
        before_moments={id(p):tree_hash(v) for p,v in e.optimizer.state.items()}
        recurrent=tree_hash(e.recurrent);world=tree_hash(e.world.state_dict());rng=tree_hash((torch.get_rng_state(),torch.cuda.get_rng_state_all(),e.rng.bit_generator.state))
        old_order=list(e.params);pending=pending_expressions(e)
        packet_hashes={p['action_id']:tree_hash({k:v for k,v in p.items() if k!='previous'}) for p in pending}
        prior_scores={}
        with torch.no_grad():
            for p in pending:
                use=p.get('causal_use') or {};f=use.get('finite') or {};facts=f.get('facts') or ()
                if facts:prior_scores[p['action_id']]=score_scope(e,f.get('settlement_state',f['state']),facts).cpu().clone()
        result=apply_requested(e,loaded.config)
        assert result['status']=='applied',result
        assert e.model.relation_basis.schema==2 and e.model.causal_relations.evidence_budget==32
        assert not hasattr(e,'pending_relation_read_spec')
        assert e.model.relation_basis.log_noise is noise and tree_hash(noise)==noisehash
        assert before_params=={n:tree_hash(p) for n,p in e.model.named_parameters() if not n.startswith('relation_basis.')}
        assert all(tree_hash(e.optimizer.state[p])==v for p in e.optimizer.state for key,v in before_moments.items() if id(p)==key)
        assert recurrent==tree_hash(e.recurrent) and world==tree_hash(e.world.state_dict())
        assert rng==tree_hash((torch.get_rng_state(),torch.cuda.get_rng_state_all(),e.rng.bit_generator.state))
        pairs=[];positions={id(p):i for i,p in enumerate(e.params)}
        # The incoming packet fields are byte/tensor unchanged; only covector
        # indexing and the explicit old-read snapshot are added.
        for p in pending_expressions(e):
            fields={k:v for k,v in p.items() if k not in ('previous','relation_read_geometry')}
            assert packet_hashes[p['action_id']]==tree_hash(fields)
            assert p['relation_read_geometry']['schema']==1
            if p['action_id'] in prior_scores:
                f=p['causal_use']['finite']
                with torch.no_grad(),issued_geometry(e,p):
                    after=score_scope(e,f.get('settlement_state',f['state']),f['facts']).cpu()
                torch.testing.assert_close(after,prior_scores[p['action_id']],rtol=0,atol=0)
                pairs.append(dict(action_id=p['action_id'],queries=len(after),max_abs_error=float((after-prior_scores[p['action_id']]).abs().max())))
        committed=save(e,output,loaded.cycle,loaded.config)
        pre_report=dict(migration=result,pending_actions=len(pending),issued_score_comparisons=pairs,shared_parameters_unchanged=True,retained_optimizer_moments_unchanged=True,recurrent_world_rng_unchanged=True)
        (work/'migration_checks.json').write_text(json.dumps(pre_report,ensure_ascii=False,indent=2),encoding='utf-8')
        rows=expanded_archive_rows(origin['config']['causal_archive']['snapshot'],loaded.config['causal_archive']['snapshot'])
        cycle=loaded.cycle
    finally:
        release(loaded);del loaded,e;gc.collect();torch.cuda.empty_cache()
    print('native body saved; verifying second complete restore',flush=True)
    before=fingerprints(output/'last.pt.gz')
    check=restored(output/'last.pt.gz',work/'restore/body',work/'restore/work',adopt=False)
    try:
        assert check.engine.model.relation_basis.schema==2 and check.engine.model.causal_relations.evidence_budget==32
        assert len(pending_expressions(check.engine))==len(pending)
        assert all(p.get('relation_read_geometry',{}).get('schema')==1 for p in pending_expressions(check.engine))
        save(check.engine,check.output,check.cycle,check.config)
        comparison=check.output/'last.pt.gz'
    finally:release(check);del check;gc.collect();torch.cuda.empty_cache()
    after=fingerprints(comparison)
    assert before==after,{k:before[k]==after.get(k) for k in before}
    assert file_hash(source)==origin['checkpoint_sha256']
    report=dict(source=str(source),source_sha256=origin['checkpoint_sha256'],output=str(output/'last.pt.gz'),output_sha256=committed,cycle=cycle,migration=result,pending_actions=len(pending),issued_score_comparisons=pairs,shared_parameters_unchanged=True,retained_optimizer_moments_unchanged=True,recurrent_world_rng_unchanged=True,causal_archive_rows_preserved=rows,exact_full_restore=before==after,source_preserved=True,world_events=0,optimizer_updates=0,paid_calls=0,seconds=time.perf_counter()-started)
    (R/'results/published/cgb_native_learning_adoption_13073_20261130.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
