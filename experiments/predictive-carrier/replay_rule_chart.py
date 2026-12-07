"""Compare native 16351 laws to compiled semantic charts, including one true archived edit."""
import argparse
import copy
import inspect
from rule_chart import RuleChart, new_direction_relative_residue
from unittest.mock import patch
from scripts.ib_local import relation_discovery as rd
import hashlib
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

from scripts.ib_local.causal_archive import CausalArchive
from scripts.ib_local.causal_water_body import configure_components
from scripts.ib_local.language_navigation_kanli_v4h import ReplyTopicWorld
from scripts.ib_local.native_navigation_body import construct_engine
from scripts.ib_local.relation_discovery import evaluate_relations, _body_mother_prior, COMP_WIDTH, COMP_RANK

HASHES = (
    '362423892f60796187ce42a903b50701d82b0b163f0112958e11ee61b4003c67',
    '6f39a72f91af89ac0e298cd3eae822743fc97bb514e8fbe313abec3b0b49536d',
    'b1997c13a1da5105b479c90843ba8e6d2ad38ca61555f10b85719efc22a4e549',
)

def verify(path, digest):
    with path.open('rb') as st:
        if hashlib.file_digest(st, 'sha256').hexdigest() != digest:
            raise ValueError(f'Not the exact published 16351 asset: {path.name}')

def codec(db):
    schema = json.loads(db.execute("select value from meta where key='schema'").fetchone()[0])
    offset = 0
    layouts = []
    for k, spec in sorted(schema.items()):
        size = int(np.prod(spec['shape'])) * np.dtype(spec['dtype']).itemsize
        layouts.append((k, spec, offset, size))
        offset += size
    return SimpleNamespace(layouts=layouts, record_bytes=offset)

@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'archive', 'logs', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    args = p.parse_args()
    for path, digest in zip((args.checkpoint, args.archive, args.logs), HASHES):
        verify(path, digest)
    torch.set_num_threads(2)
    x = torch.load(args.checkpoint, map_location='cpu', mmap=True, weights_only=False)
    cfg = x['config']
    with ZipFile(args.logs) as z:
        replies = [json.loads(l) for l in z.read('event_outbox.jsonl').splitlines()]
    raw = b'\n'.join((r.get('raw_reply') or '').encode() for r in replies if r['kind'] == 'result')
    world = ReplyTopicWorld(np.frombuffer(raw, np.uint8), window=cfg['topic_window'], seed=cfg['seed'])
    engine = construct_engine(cfg, world, restoring=True, device='cpu', response_bytes=x['engine']['response_bytes'],
                              holdout_bytes=x['engine']['holdout_bytes'])
    configure_components(engine, cfg, restoring=True)
    model = engine.model.eval()
    from scripts.ib_local.finite_use_value import configure_revision_learning
    configure_revision_learning(engine, cfg, schema=cfg['shared_revision_learning']['schema'])
    model.load_state_dict(x['model'], strict=True)
    from scripts.ib_local.gaze_checkpoint import restore_body_gaze
    restore_body_gaze(engine, x)
    gp = model.gaze_pointer
    gaze_summary = {k:v for k,v in gp.diagnostics().items()
                    if k in ('raw_fp_max_cos','rel_fp_max_cos','delta_unit_sep','d_gaze','d_model','param_count')}

    with sqlite3.connect(args.archive.resolve().as_uri()+'?mode=ro&immutable=1', uri=True) as db:
        records = []
        for rid, clock, status, payload in db.execute(
                'SELECT id,created_clock,status,payload FROM discovered_relations ORDER BY created_clock,id'):
            rec = json.loads(payload)
            records.append(dict(rec, id=rid, status=status, created_clock=clock))
        active = [r for r in records if r['status']=='active']
        ids = {r['id'] for r in active}
        blocked = {r['id']: sorted(set(r.get('parent_ids') or [])-ids) for r in active
                   if set(r.get('parent_ids') or [])-ids}
        # Crucial: do not remove these records, as this changes the parent
        # membership test downstream. Change only the comp_buf write.
        no_zero_writes = [dict(r, comp_slot=-1) if r['id'] in blocked else r for r in active]
        filtered = [r for r in active if r['id'] not in blocked]
        b = []
        decoder = codec(db)
        for eid, payload in db.execute('SELECT id,payload FROM episodes ORDER BY id'):
            row = CausalArchive._unpack(decoder, payload)
            b.append((eid, row['source'], row['action'], row['mother_next'],
                      bool(row['mother_valid']), bool(row['mother_stamp'] == row['last_write']), int(row['count'])))


    b=[q for q in b if q[4] and q[5] and q[6]==1]
    sources=torch.from_numpy(np.stack([q[1] for q in b]))
    actions=torch.from_numpy(np.stack([q[2] for q in b]))
    targets=torch.from_numpy(np.stack([q[3] for q in b]))
    model._causal_archive=object()
    j=next(i for i,row in enumerate(b) if row[0]==24)
    change=copy.deepcopy(active)
    with patch.object(rd,'_load_records',return_value=change), patch.object(rd,'_save_record'):
        events=rd.observe_consequence(engine,sources[j],actions[j],targets[j])
    # Replace the selected laws' numerical evaluators (not just score
    # beside them). Keep native effect ordering, fitting and evidence edits.
    chosen={'disc_rel:3','disc_rel:45','disc_rel:47'}
    source=inspect.getsource(rd.evaluate_relations)
    start=source.index("        req_parents = rec.get('parent_ids')")
    stop=source.index('        if return_all:',start)
    prior=source[start:stop]
    replacement="""        if rec['id'] in chosen:
            chart = chart_for(rec)
            parents_ok = all(pid in active_ids for pid in rec.get('parent_ids', ()))
            in_scope, coords_masked, shift = chart.read(chart.encode(psi), parents_ok)
            shift = shift.to(source_enc)
            coords_masked = coords_masked.to(source_enc)
            coords = coords_masked
        else:
"""+"".join('    '+line if line.strip() else line for line in prior.splitlines(keepends=True))
    cache={}
    def chart_for(rec):
        identity=id(rec)
        if identity not in cache:
            cache[identity]=(rec,RuleChart.compile(rec))
        return cache[identity][1]
    namespace=dict(vars(rd),chosen=chosen,chart_for=chart_for)
    exec(compile(source[:start]+replacement+source[stop:],'<compiled-rule-prefix>','exec'),namespace)
    replaced=namespace['evaluate_relations']
    live=copy.deepcopy(active)
    with patch.object(rd,'_load_records',return_value=live), patch.object(rd,'_save_record'), patch.object(rd,'evaluate_relations',replaced):
        trial_events=rd.observe_consequence(engine,sources[j],actions[j],targets[j])
    assert events==trial_events
    # The same comparison is repeated after chart growth. Cache keys are
    # invalidated when the committed object changes, not when the row moves.
    cache.clear()
    chain=dict(pre_max_abs=0.,post_max_abs=0.)
    for i in range(0,len(b),256):
        s=model.encoder(sources[i:i+256]); a=model.encoder(actions[i:i+256])
        for key,native,candidate in (('pre',active,active),('post',change,live)):
            want=rd.evaluate_relations(model,native,s,a)
            got=replaced(model,candidate,s,a)
            chain[key+'_max_abs']=max(chain[key+'_max_abs'],float((want-got).abs().max()))
    assert max(chain.values()) < 1e-4

    all_results={}
    for rid in ('disc_rel:3','disc_rel:45','disc_rel:47'):
        rec=next(r for r in active if r['id']==rid)
        edited=next(r for r in change if r['id']==rid)
        orig,alt=RuleChart.compile(rec),RuleChart.compile(edited)
        res=dict(native_dim=len(rec['mu_in']), latent_before=orig.width,latent_after=alt.width,
                 scope_disagreements_before=0,scope_disagreements_after=0,
                 max_shift_error_before=0.,max_shift_error_after=0., observed_scope_changes=0,
                 new_linear_probe_relative_residue=None,episode24=None)
        if len(edited.get('scope_cuts',()))>len(rec.get('scope_cuts',())):
            normal=torch.tensor(edited['scope_cuts'][-1]['normal'])
            res['new_linear_probe_relative_residue']=new_direction_relative_residue(orig,normal)
        ids={r['id'] for r in active}
        for i in range(0,len(b),256):
            s=model.encoder(sources[i:i+256]); a=model.encoder(actions[i:i+256])
            _,*_,tb=rd.evaluate_relations(model,active,s,a,return_all=True)
            _,*_,ta=rd.evaluate_relations(model,change,s,a,return_all=True)
            for chart,tr,suffix in ((orig,tb,'before'),(alt,ta,'after')):
                t=next(w for w in tr if w['record']['id']==rid)
                parents_ok=all(pid in ids for pid in t['record'].get('parent_ids',[]))
                mask,coords,shift=chart.read(chart.encode(t['psi']),parents_ok)
                res['scope_disagreements_'+suffix]+=int((mask!=t['in_scope']).sum())
                k='max_shift_error_'+suffix
                res[k]=max(res[k],float((shift-t['shift']).abs().max()))
            n0=next(w['in_scope'] for w in tb if w['record']['id']==rid)
            n1=next(w['in_scope'] for w in ta if w['record']['id']==rid)
            res['observed_scope_changes']+=int((n0!=n1).sum())
            if i<=j<i+len(s):
                res['episode24']=[bool(n0[j-i]),bool(n1[j-i])]
        all_results[rid]=res
    out=dict(cycle=x['cycle'],evaluator=rd.__file__.split('/')[-1],
             archived_inputs=len(b),historical_feedback_episode=24,edits=events,
             rules=all_results,actual_executor_replacement=chain)
    args.out.write_text(json.dumps(out,indent=2)+'\n')

if __name__ == '__main__':main()
