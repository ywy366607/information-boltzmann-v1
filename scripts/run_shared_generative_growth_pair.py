"""Same-source whole-loop growth, using the existing bounded life driver.

The source arm and explicitly selected shared-learning arm keep identical reference/world handling.
Only the shared-revision objective differs. Natural feedback is never replayed
as counterfactual ground truth. A short run is a growth record, not a scaling fit.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from scripts.ib_local.revision_rules import SUPPORTED_REVISIONS
from scripts.run_continuation_contact_pair import digest, sealed_cases, write

ROOT=Path(__file__).resolve().parents[1]

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--arm',choices=['source','shared'])
    p.add_argument('--shared-schema',type=int,choices=range(4,SUPPORTED_REVISIONS.stop),default=7,
                   help='explicit shared learning law; the source arm inherits its saved law')
    p.add_argument('--boundaries',type=int,default=64)
    p.add_argument('--worker-wall',type=float,default=720.)
    p.add_argument('--total-seconds',type=float,default=1800.)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--no-mother',action='store_true',help='use local English prose and observed dialogue only')
    p.add_argument('--report',type=Path,help='optional curated report destination')
    return p

def code_manifest():
    paths=[Path(__file__).resolve(),ROOT/'scripts/run_unified_mengli_life.py',
           ROOT/'scripts/run_continuation_contact_pair.py']
    paths+=list((ROOT/'scripts/ib_local').glob('*.py'))
    paths+=list((ROOT/'information_boltzmann').glob('*.py'))
    paths+=list((ROOT/'scripts/ib_local/mengli_harness').glob('*.mjs'))
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(set(paths))}

def prepare(args):
    if args.boundaries<=0 or not 0<args.total_seconds<=1800:
        raise ValueError('positive boundaries and explicit total budget no greater than 1800 seconds required')
    metadata=json.loads(args.source.with_name('last.metadata.json').read_text(encoding='utf-8'))
    if metadata['checkpoint_sha256'] != digest(args.source):
        raise ValueError('source metadata must match the complete checkpoint')
    baseline_schema=int((metadata['config'].get('shared_revision_learning') or {}).get('schema',0))
    if baseline_schema >= args.shared_schema:
        raise ValueError('paired growth requires an earlier saved source law; use the pre-adoption source for the baseline')
    args.work.mkdir(parents=True,exist_ok=False)
    spec=sealed_cases(args.source,ROOT/'data/cgb_english_dialogue_20261128/dialogues.jsonl')
    write(args.work/'sealed_cases.json',spec)
    manifest=dict(source=str(args.source.resolve()),source_sha256=digest(args.source),
        code_sha256=code_manifest(),target_boundaries=args.boundaries,total_seconds=args.total_seconds,
        no_mother=args.no_mother, worker_wall_seconds=args.worker_wall,
        arm_order=['source','shared'],source_schema=baseline_schema,shared_schema=args.shared_schema,
        intervention=f'source saved objective schema {baseline_schema} versus shared_revision_learning schema {args.shared_schema}',
        same_world='English v21; actual issued-expression references enabled for BOTH arms; same saved world cursor/history',
        caregiver=('local English text and observed dialogue' if args.no_mother else
                   'same source history, 64K context profile, mirror ratio .25; independent branch sessions; no forced speech/questions'),
        call_budget=('0 calls' if args.no_mother else
                     '32 scheduled mother requests per arm; actual retries/cache/usage and failed work recorded separately'),
        checkpoints='source remains untouched; keep both complete outcome checkpoints',
        units='report wall time, learner updates, observed bytes, billed/cache tokens separately; no arbitrary currency sum',
        interpretation='short whole-loop growth and cost record; sealed contrast is NOT functional correctness or C_epsilon')
    write(args.work/'run_manifest.json',manifest)
    return manifest

def worker(args):
    import copy
    from scripts.ib_local import life_runtime, alif_executive, compressed_checkpoint
    from scripts.run_continuation_contact_pair import worker as run_native
    original_load=life_runtime.load_strict_engine
    original_step=alif_executive.step_body
    original_stream=compressed_checkpoint.checkpoint_stream

    @contextmanager
    def spool(path, **kwargs):
        kwargs.setdefault('max_buffer_bytes', 4 * 1024**3)
        env_spool = os.environ.get('CGB_CHECKPOINT_SPOOL')
        kwargs.setdefault('spool_directory', Path(env_spool) if env_spool else args.work/'runtime'/'spool')
        with original_stream(path, **kwargs) as handle:
            yield handle

    compressed_checkpoint.checkpoint_stream=spool
    trajectory=args.work/'application_detail.jsonl'
    def load(*a,**k):
        loaded=original_load(*a,**k)
        if args.arm=='shared':
            from scripts.ib_local.finite_use_value import configure_revision_learning
            configure_revision_learning(loaded.engine,loaded.config,schema=args.shared_schema)
        return loaded
    life_runtime.load_strict_engine=load
    def step(engine,*a,**k):
        started=time.perf_counter()
        sub,row=original_step(engine,*a,**k)
        if int(row.get('updates') or 0)>0:
            shared=row.get('shared_unknown') or {}
            finite=(row.get('causal_use') or {}).get('finite_U') or {}
            record=dict(cycle=row.get('cycle'),step_seconds=time.perf_counter()-started,
                schema=getattr(engine,'shared_revision_learning_schema',0),
                updates=row.get('updates'),phase=(row.get('event_world') or {}).get('phase'),
                shared_unknown=copy.deepcopy(shared),causal_use=copy.deepcopy(row.get('causal_use')),
                application=shared.get('application'),generative_relation=row.get('generative_relation'),
                self_bytes=row.get('self_bytes'),external_bytes=row.get('external_bytes'),
                metal_g=row.get('metal_g'),revision_learning=row.get('shared_revision_learning',row.get('revision_learning')),
                three_tier_gate=row.get('three_tier_gate'),
                slow_response_validation=row.get('slow_response_validation'),
                write_side_diagnostics=row.get('write_side_diagnostics'),
                response_condition_learning=row.get('response_condition_learning'),
                selective_inheritance=row.get('selective_inheritance'))
            trajectory.parent.mkdir(parents=True,exist_ok=True)
            with trajectory.open('a',encoding='utf-8') as f:
                f.write(json.dumps(record,ensure_ascii=False,default=lambda x:None)+'\n')
        return sub,row
    alif_executive.step_body=step
    run_native(args)

def summarize(work):
    arms={}
    for arm in ('source','shared'):
        path=work/arm
        if not (path/'mechanism_report.json').exists(): continue
        report=json.loads((path/'mechanism_report.json').read_text(encoding='utf-8'))
        rows=[json.loads(l) for l in (path/'application_detail.jsonl').read_text(encoding='utf-8').splitlines()]
        applications=[r for r in rows if r.get('application')]
        own={};uses=[]
        for r in rows:
            q=r.get('shared_unknown') or {};rev=q.get('revision') or {}
            finite=(r.get('causal_use') or {}).get('finite_U') or {}
            for fact,benefit in (finite.get('fresh_use') or {}).get('benefits',{}).items():
                if fact in own:
                    uses.append(dict(fact=fact,origin=own[fact],later=q.get('identity'),benefit=benefit))
            eid=rev.get('observed_episode')
            if eid is not None: own['episode:'+str(eid)]=q.get('identity')
        arms[arm]=dict(report,applications=len(applications),
            application_ids=sorted({r['shared_unknown']['identity'] for r in applications}),
            application_verified=sum(bool((r.get('causal_use')or{}).get('finite_U',{}).get('verified')) for r in applications),
            later_observed_fact_uses=uses,cross_unknown_uses=[u for u in uses if u['origin']!=u['later']],
            shared_supports=[r['selective_inheritance']['shared_support'] for r in rows
                             if (r.get('selective_inheritance') or {}).get('shared_support')],
            shared_support_reads=sum(bool((r.get('shared_unknown') or {}).get('shared_support_episode'))
                                     for r in rows),
            notes='application counts and latent use do not by themselves establish reusable semantic rules')
    return arms

def run(args):
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr,'reconfigure'):sys.stderr.reconfigure(encoding='utf-8')
    os.environ['PYTHONIOENCODING']='utf-8'
    if args.arm:return worker(args)
    manifest_file=args.work/'run_manifest.json'
    if manifest_file.exists():
        manifest=json.loads(manifest_file.read_text(encoding='utf-8'))
        if int(manifest.get('shared_schema',4)) != args.shared_schema:
            raise ValueError('requested shared schema differs from the prepared run manifest')
        if manifest.get('no_mother',False) != args.no_mother:
            raise ValueError('requested source world differs from the prepared run manifest')
        if any((args.work/a).exists() for a in ('source','shared')):
            raise ValueError('this paired run already has worker artifacts; do not restart or overwrite')
    else:manifest=prepare(args)
    if args.prepare_only:
        print(json.dumps(dict(prepared=str(manifest_file)),ensure_ascii=False));return
    if code_manifest()!=manifest['code_sha256'] or digest(args.source)!=manifest['source_sha256']:
        raise ValueError('source or production code changed after preparation')
    start=time.perf_counter();target=args.boundaries;statuses={}
    for arm in ('source','shared'):
        remaining=args.total_seconds-(time.perf_counter()-start)
        if remaining<180: break
        budget=min(args.worker_wall,remaining-120)
        cmd=[sys.executable,'-m','scripts.run_shared_generative_growth_pair',
             '--source',str(args.source),'--work',str(args.work/arm),'--arm',arm,
             '--boundaries',str(target),'--worker-wall',str(budget),
             '--shared-schema',str(args.shared_schema)]
        if args.no_mother:
            cmd.append('--no-mother')
        with (args.work/f'{arm}.log').open('w',encoding='utf-8') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                if time.perf_counter()-start>args.total_seconds-120:
                    stop=args.work/arm/'life'/'STOP'
                    if stop.parent.exists():stop.touch()
                write(args.work/'status.json',dict(status='running',arm=arm,pid=proc.pid,
                    elapsed_seconds=time.perf_counter()-start,target_boundaries=target))
                time.sleep(2)
            statuses[arm]=dict(exit_code=proc.returncode)
        completed=args.work/arm/'mechanism_report.json'
        if completed.exists() and arm=='source':
            target=json.loads(completed.read_text(encoding='utf-8'))['counts']['boundaries']
        if proc.returncode == 0:
            shutil.rmtree(args.work/arm/'runtime', ignore_errors=True)
        if proc.returncode: break
    arms=summarize(args.work)
    same={}
    if len(arms)==2:
        same={k:arms['source']['start'][k]==arms['shared']['start'][k] for k in arms['source']['start']}
    report=dict(manifest=manifest,statuses=statuses,arms=arms,same_initial_state=same,
        elapsed_seconds=time.perf_counter()-start,code_frozen=(code_manifest()==manifest['code_sha256']),
        source_preserved=(digest(args.source)==manifest['source_sha256']),
        full_functional_cost='not inferred from sealed next-response contrast; future externally scored multi-batch learning is required',
        result='whole-loop growth trajectories; no scaling exponent fitted')
    write(args.work/'pair_report.json',report)
    if args.report is not None:
        write(args.report,report)
    elif not args.no_mother:
        write(ROOT/'results/published/cgb_shared_generative_growth_pair_20261129.json',report)
    write(args.work/'status.json',dict(status='complete' if len(arms)==2 and all(v['exit_code']==0 for v in statuses.values()) else 'incomplete',
        elapsed_seconds=report['elapsed_seconds'],statuses=statuses,same_initial_state=same))
    print(json.dumps(dict(statuses=statuses,counts={a:r['counts'] for a,r in arms.items()},same=same),ensure_ascii=False))

if __name__=='__main__':run(parser().parse_args())
