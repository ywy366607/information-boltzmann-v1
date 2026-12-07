"""Read-only same-checkpoint counterfactual on the published 16351 relation evaluator."""
import argparse
import copy
import inspect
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

    # Build a second evaluator by changing only how a masked lane is written.
    src = inspect.getsource(rd.evaluate_relations)
    old = 'comp_buf[:, comp_slot:comp_slot + r_dim] = coords_masked[:, :r_dim]'
    new = ('comp_buf[:, comp_slot:comp_slot + r_dim] = '
           'torch.where(in_scope[:, None], coords_masked[:, :r_dim], '
           'comp_buf[:, comp_slot:comp_slot + r_dim])')
    assert src.count(old)==1
    ns=dict(vars(rd))
    exec(compile(src.replace(old,new), '<same-evaluator-guarded-write>', 'exec'), ns)
    guard=ns['evaluate_relations']
    b=[q for q in b if q[4] and q[5] and q[6]==1]
    sources = torch.from_numpy(np.stack([q[1] for q in b]))
    actions = torch.from_numpy(np.stack([q[2] for q in b]))
    targets = torch.from_numpy(np.stack([q[3] for q in b]))
    ids = [r['id'] for r in active]
    def winner(traces):
        n=torch.stack([t['shift'].norm(dim=-1) for t in traces],dim=-1)
        vals, ix = n.max(dim=-1)
        return [ids[int(i)] if v>0 else None for i,v in zip(ix,vals)]

    out=dict(cycle=x['cycle'],episodes=len(b),probe_input='identical (s,s) for both paths',
             probe_score='largest strictly positive shift norm, first record wins ties',
             forecast_uses_zero_write=True,alternative_uses_guarded_write=True,
             probe_winner_changed=0,probe_scope_changed=0,probe_shift_changed=0,
             inquiry_actual_checks=0, examples=[],factual_witness=None)
    model._causal_archive=object()
    for start in range(0,len(b),256):
        raw = sources[start:start+256]
        s=model.encoder(raw)
        d1, *_, t1=rd.evaluate_relations(model,active,s,s,return_all=True)
        d2, *_, t2=guard(model,active,s,s,return_all=True)
        win1,win2=winner(t1),winner(t2)
        sd=torch.stack([t['in_scope']!=u['in_scope'] for t,u in zip(t1,t2)]).any(0)
        vd=torch.stack([(t['shift']-u['shift']).abs().amax(-1)>1e-6
                        for t,u in zip(t1,t2)]).any(0)
        out['probe_scope_changed']+=int(sd.sum())
        out['probe_shift_changed']+=int(vd.sum())
        for j,(v1,v2) in enumerate(zip(win1,win2)):
            any_diff=v1!=v2
            out['probe_winner_changed']+=int(any_diff)
            # Verify direct real single-state inquiry implementation on regular
            # samples and early changed-winner examples, not only an imitation.
            if j%127==0 or (any_diff and len(out['examples'])<8):
                with patch.object(rd,'_load_records',return_value=active):
                    choice=rd.propose_unknown_binding(engine,raw[j],f"episode:{b[start+j][0]}")
                chosen=None if choice is None else choice['discovered_relation_id']
                if chosen != v2:
                    raise AssertionError((b[start+j][0],chosen,v2))
                out['inquiry_actual_checks']+=1
            if any_diff and len(out['examples'])<8:
                out['examples'].append(dict(episode=b[start+j][0],forecast_trace_winner=v1,
                                            actual_inquiry_rule=v2,scope_diff=bool(sd[j]),shift_diff=bool(vd[j])))

    def factual(j,evaluate):
        local=copy.deepcopy(active)
        with patch.object(rd,'_load_records',return_value=local), patch.object(rd,'_save_record') as saved, patch.object(rd,'evaluate_relations',evaluate):
            events=rd.observe_consequence(engine,sources[j],actions[j],targets[j])
        stored={c.args[1]['id'] for c in saved.call_args_list}
        summary={r['id']:dict(status=r['status'],post_uses=r.get('post_uses'),
                              reversal_count=r.get('reversal_count'),
                              cumulative_post_gain=r.get('cumulative_post_gain')) for r in local if r['id'] in stored}
        return dict(events=events,updated=summary)

    normal=rd.evaluate_relations
    j=next(j for j,q in enumerate(b) if q[0]==24)
    old,alt=factual(j,normal),factual(j,guard)
    out['factual_witness']=dict(episode=24,old=old,guarded_write=alt)
    args.out.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__ == '__main__':
    main()
