"""Prepare a complete shared-learning body without executing a life event.

Uses the original continuation constructor, full disk serializer and declared
state comparison. No training, environment dispatch or caregiver request.
"""
from __future__ import annotations

import argparse
import gc
import json
import itertools
import sqlite3
from pathlib import Path
import time

import torch

from scripts.ib_local.audit_joint_restore import fingerprints, preview_runtime
from scripts.ib_local.mother_checkpoint import save
from scripts.ib_local.run_causal_water_reply import sha256_file
from scripts.ib_local.run_mother_continuation import continuation_parser, prepare_continuation


def metadata(path):
    value = json.loads(path.with_name('last.metadata.json').read_text(encoding='utf-8'))
    if value['checkpoint_sha256'] != sha256_file(path):
        raise ValueError('checkpoint metadata must match its complete payload')
    return value



def same_archive_rows(left, right):
    """Compare authoritative SQL records, independent of SQLite backup headers."""
    connections=[sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True) for path in (left,right)]
    try:
        schema="SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name"
        assert connections[0].execute(schema).fetchall()==connections[1].execute(schema).fetchall()
        counts={}
        tables=connections[0].execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
        quote=lambda name:'"'+name.replace('"','""')+'"'
        for (name,) in tables:
            info=connections[0].execute('PRAGMA table_info('+quote(name)+')').fetchall()
            keys=[v[1] for v in sorted(info,key=lambda v:v[5]) if v[5]] or [v[1] for v in info]
            query='SELECT * FROM '+quote(name)+' ORDER BY '+','.join(map(quote,keys))
            count=0
            for a,b in itertools.zip_longest(*(db.execute(query) for db in connections)):
                assert a==b, 'causal archive row changed: '+name
                count+=1
            counts[name]=count
        return counts
    finally:
        for db in connections:db.close()


def release(loaded):
    archive = getattr(loaded.engine.model, '_causal_archive', None)
    if archive is not None:
        archive.close()


def restored(source, output, runtime, *, adopt):
    options = continuation_parser(for_loading=True).parse_args([
        '--checkpoint', str(source), '--output', str(output), '--world-source', 'text',
        '--table-storage', str(runtime/'table'), '--causal-storage', str(runtime/'causal'),
        *(['--shared-revision-learning'] if adopt else []),
    ])
    return prepare_continuation(options, publish_initial=False)


def prepare(args):
    started = time.perf_counter()
    if args.output.exists() or args.runtime.exists():
        raise ValueError('new output and private runtime directories required')
    origin = metadata(args.source)
    if origin['config'].get('world_source') != 'text':
        raise ValueError('this no-request preparation requires the inherited text boundary')
    original_sha = origin['checkpoint_sha256']
    before = fingerprints(args.source, invalidate_plan_cache=True)
    print('source complete-state fingerprints captured', flush=True)
    loaded = restored(args.source, args.output, args.runtime/'adoption', adopt=True)
    try:
        engine = loaded.engine
        assert engine.shared_revision_learning_schema == 7
        assert loaded.config['life_identity'] == origin['config']['life_identity']
        assert preview_runtime(engine, loaded.config)['passed']
        ready_sha = save(engine, args.output, loaded.cycle, loaded.config)
        cycle = loaded.cycle
        parameters = sum(p.numel() for p in engine.model.parameters())
        optimizer = type(engine.optimizer).__name__
    finally:
        release(loaded)
        del loaded, engine
        gc.collect()
        torch.cuda.empty_cache()
    ready = args.output/'last.pt.gz'
    ready_meta = metadata(ready)
    assert ready_sha == ready_meta['checkpoint_sha256']
    after = fingerprints(ready)
    same_sections = {k:before[k] == after.get(k) for k in before if k not in ('engine', 'engine_fields')}
    fields = set(before['engine_fields']) | set(after['engine_fields'])
    changed_fields = sorted(k for k in fields if before['engine_fields'].get(k) != after['engine_fields'].get(k))
    assert all(same_sections.values()), same_sections
    assert changed_fields == ['shared_revision_learning_schema'], changed_fields
    assert set(before) == set(after)
    old_config, new_config = origin['config'], ready_meta['config']
    changed_config = sorted(k for k in set(old_config) | set(new_config) if old_config.get(k) != new_config.get(k))
    permitted_config = {'shared_revision_learning', 'causal_archive', 'life_card', 'parameter_topology', 'native_replay_runtime'}
    assert set(changed_config) <= permitted_config, changed_config
    assert new_config['shared_revision_learning']['schema'] == 7
    archive_rows=same_archive_rows(old_config['causal_archive']['snapshot'],new_config['causal_archive']['snapshot'])
    assert sha256_file(Path(new_config['causal_archive']['snapshot'])) == new_config['causal_archive']['sha256']
    print('configuration 7 committed; model/optimizer/table/world/RNG and all other carried fields preserved', flush=True)
    check_output = args.runtime/'restore'/'body'
    check = restored(ready, check_output, args.runtime/'restore'/'work', adopt=False)
    try:
        assert check.engine.shared_revision_learning_schema == 7
        runtime_check = preview_runtime(check.engine, check.config)
        assert runtime_check['passed']
        save(check.engine, check_output, check.cycle, check.config)
    finally:
        release(check)
        del check
        gc.collect()
        torch.cuda.empty_cache()
    reloaded = fingerprints(check_output/'last.pt.gz')
    restore_same = {k:after[k] == reloaded.get(k) for k in after}
    assert all(restore_same.values()) and set(after) == set(reloaded), restore_same
    assert sha256_file(args.source) == original_sha
    assert sha256_file(Path(old_config['causal_archive']['snapshot'])) == old_config['causal_archive']['sha256']
    result = dict(date='2026-11-30', source=str(args.source), source_sha256=original_sha,
        output=str(ready), output_sha256=ready_sha, cycle=cycle, parameters=parameters,
        individual_id=new_config['life_identity']['individual_id'], optimizer=optimizer,
        from_schema=old_config['shared_revision_learning']['schema'], to_schema=7,
        changed_engine_fields=changed_fields, changed_config_fields=changed_config,
        unchanged_sections=same_sections, exact_full_restore=restore_same,
        identity_preview_runtime=runtime_check,
        causal_archive_sha256=new_config['causal_archive']['sha256'],
        causal_archive_rows_preserved=archive_rows,
        source_archive_sha256=old_config['causal_archive']['sha256'],
        source_and_original_archive_unchanged=True, world_events=0, optimizer_updates=0, paid_calls=0,
        source_comparison_normalization='only parameter-version-dependent plan cache stamps invalidated, as required by the original rhythm restoration; all raw recipes, cached values, counters and other carried fields compared',
        preservation='all declared model, optimizer, table, world, gaze state, RNG and carried values modulo explicit runtime-only cache-stamp invalidation; learning-law version changes',
        pending_law='all issued pending state fields retained exactly; new decisions use schema 7',
        readiness='complete zero-learning adoption and exact runtime restoration; neural weights retain their existing learning history',
        elapsed_seconds=time.perf_counter()-started,
        code_sha256={name:sha256_file(Path(__file__).resolve().parents[1]/name) for name in (
            'scripts/prepare_shared_learning_body.py','scripts/ib_local/finite_use_value.py',
            'scripts/ib_local/navigation_checkpoint.py','scripts/ib_local/run_mother_continuation.py',
            'scripts/ib_local/run_causal_water_reply.py','scripts/run_shared_generative_growth_pair.py',
            'scripts/ib_local/latent_action_planner.py','scripts/ib_local/audit_joint_restore.py')})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.output/'config.json').write_text(json.dumps(new_config, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('cycle','parameters','output','from_schema','to_schema','changed_engine_fields','changed_config_fields','optimizer','source_and_original_archive_unchanged','world_events','optimizer_updates','paid_calls')},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    prepare(p.parse_args())
