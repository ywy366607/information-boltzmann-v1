"""Version and execution wiring contracts; no world or training tasks."""
import json
from types import SimpleNamespace

import pytest

from scripts import run_shared_generative_growth_pair as runner


def args_for(tmp_path, *, baseline=4, target=7):
    source=tmp_path/'last.pt.gz';source.write_bytes(b'checkpoint identity fixture')
    source.with_name('last.metadata.json').write_text(json.dumps(dict(
        checkpoint_sha256=runner.digest(source),config=dict(shared_revision_learning=dict(schema=baseline)))),encoding='utf-8')
    return runner.parser().parse_args(['--source',str(source),'--work',str(tmp_path/'prepared'),
        '--shared-schema',str(target),'--prepare-only'])


def test_preparation_records_selected_law_without_starting_workers(tmp_path,monkeypatch):
    args=args_for(tmp_path)
    monkeypatch.setattr(runner,'sealed_cases',lambda *a:dict(cases=[]))
    monkeypatch.setattr(runner,'code_manifest',lambda:{'production':'frozen'})
    monkeypatch.setattr(runner.subprocess,'Popen',lambda *a,**k:pytest.fail('prepare-only launched a worker'))
    runner.run(args)
    spec=json.loads((args.work/'run_manifest.json').read_text(encoding='utf-8'))
    assert spec['source_schema']==4 and spec['shared_schema']==7
    assert not (args.work/'source').exists() and not (args.work/'shared').exists()


@pytest.mark.parametrize('baseline,target',[(7,7),(7,6)])
def test_pair_rejects_same_or_newer_source_before_creating_work(tmp_path,baseline,target):
    args=args_for(tmp_path,baseline=baseline,target=target)
    with pytest.raises(ValueError,match='earlier saved source law'):
        runner.prepare(args)
    assert not args.work.exists()


def test_prepared_manifest_cannot_silently_change_selected_law(tmp_path):
    args=args_for(tmp_path)
    args.work.mkdir()
    (args.work/'run_manifest.json').write_text(json.dumps(dict(shared_schema=6)),encoding='utf-8')
    with pytest.raises(ValueError,match='differs from the prepared'):
        runner.run(args)


def test_selected_law_reaches_worker_loading_without_native_world_execution(tmp_path,monkeypatch):
    from scripts.ib_local import life_runtime,finite_use_value
    from scripts import run_continuation_contact_pair as native
    loaded=SimpleNamespace(engine=SimpleNamespace(),config={})
    monkeypatch.setattr(life_runtime,'load_strict_engine',lambda *a,**k:loaded)
    recorded=[]
    monkeypatch.setattr(finite_use_value,'configure_revision_learning',
                        lambda engine,config,*,schema:recorded.append(schema))
    monkeypatch.setattr(native,'worker',lambda args:life_runtime.load_strict_engine())
    args=args_for(tmp_path);args.arm='shared'
    runner.worker(args)
    assert recorded==[7]


def test_parent_passes_selected_law_to_subprocess(tmp_path,monkeypatch):
    args=args_for(tmp_path);args.prepare_only=False
    args.report = tmp_path/'pair_report.json'
    monkeypatch.setattr(runner,'sealed_cases',lambda *a:dict(cases=[]))
    monkeypatch.setattr(runner,'code_manifest',lambda:{'production':'frozen'})
    commands=[]
    class StoppedProcess:
        returncode=1
        def poll(self):return 1
    def start(command,**kw):
        commands.append(command);return StoppedProcess()
    monkeypatch.setattr(runner.subprocess,'Popen',start)
    monkeypatch.setattr(runner,'summarize',lambda *a:{})
    runner.run(args)
    assert len(commands)==1
    i=commands[0].index('--shared-schema')
    assert commands[0][i+1]=='7'


def test_restoring_planner_keeps_last_real_root_record():
    from scripts.ib_local.latent_action_planner import configure
    receipt={'before_critic':[1.0],'after_critic':[1.0],'bank_revision':17}
    e=SimpleNamespace(native_amortization={'root_native_correction':'observe'},
                      _root_native_correction_last=receipt)
    configure(e)
    assert e._root_native_correction_last is receipt
    assert e._latent_action_fit is None and e._latent_teacher_checks==[]


def test_plan_cache_stamp_projection_preserves_every_raw_recipe(tmp_path):
    import copy,gzip,torch
    from scripts.ib_local.audit_joint_restore import fingerprints
    state={'engine':{'rhythm_state':{'plans':{'a':{'packet':{'raw':torch.tensor([1.,2.])},
              'stamp':(17,3),'value':2.0,'read_clock':19}},'reads':7}}}
    def write(name,value):
        path=tmp_path/name
        with gzip.open(path,'wb') as f:torch.save(value,f)
        return path
    before=write('before.gz',state)
    restored=copy.deepcopy(state);restored['engine']['rhythm_state']['plans']['a']['stamp']=None
    after=write('after.gz',restored)
    assert fingerprints(before)['engine']!=fingerprints(after)['engine']
    assert fingerprints(before,invalidate_plan_cache=True)==fingerprints(after)
    restored['engine']['rhythm_state']['plans']['a']['packet']['raw'][0]=9
    different=write('different.gz',restored)
    assert fingerprints(before,invalidate_plan_cache=True)['engine']!=fingerprints(different,invalidate_plan_cache=True)['engine']


def test_worker_records_actual_shared_learning_report(tmp_path,monkeypatch):
    from scripts.ib_local import life_runtime,alif_executive,finite_use_value
    from scripts import run_continuation_contact_pair as native
    e=SimpleNamespace(shared_revision_learning_schema=7)
    loaded=SimpleNamespace(engine=e,config={})
    detail={'queries':2,'causal_support_counts':[1,0]}
    monkeypatch.setattr(life_runtime,'load_strict_engine',lambda *a,**k:loaded)
    monkeypatch.setattr(finite_use_value,'configure_revision_learning',lambda *a,**kw:None)
    monkeypatch.setattr(alif_executive,'step_body',lambda *a,**k:(0,dict(updates=1,cycle=12941,shared_revision_learning=detail)))
    monkeypatch.setattr(native,'worker',lambda args:alif_executive.step_body(life_runtime.load_strict_engine().engine))
    args=args_for(tmp_path);args.arm='shared'
    runner.worker(args)
    row=json.loads((args.work/'application_detail.jsonl').read_text(encoding='utf-8'))
    assert row['schema']==7 and row['revision_learning']==detail
