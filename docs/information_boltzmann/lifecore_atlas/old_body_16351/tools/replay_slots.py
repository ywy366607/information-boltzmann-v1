"""Read-only same-checkpoint counterfactual on the published 16351 relation evaluator."""
import argparse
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

    out = dict(cycle=x['cycle'], modulated_revision=getattr(model,'_shared_revision_learning_schema',None),
               feature_schema=getattr(model.relation_basis,'schema',None), active=len(active),
               blocked=blocked, comp_width=COMP_WIDTH, comp_rank=COMP_RANK,
               comp_slots={r['id']:r.get('comp_slot') for r in active}, cohorts={},
               model_parameters=sum(v.numel() for v in model.parameters()),
               backbone_parameters=sum(v.numel() for v in model.base.parameters()),
               gaze_registered_parameters=sum(v.numel() for v in model.gaze_pointer.parameters()),
               gaze_summary=gaze_summary,
               blocked_overwrites={rid:0 for rid in blocked})
    sources = torch.from_numpy(np.stack([q[1] for q in b]))
    actions = torch.from_numpy(np.stack([q[2] for q in b]))
    mtargets = torch.from_numpy(np.stack([q[3] for q in b]))
    ds = [[], []]
    losses = [[], [], []]
    for start in range(0,len(b),256):
        stop = min(start+256,len(b))
        s, a, t = [model.encoder(q[start:stop]) for q in (sources,actions,mtargets)]
        base = _body_mother_prior(model,s,a)
        orig, _, fm, fe, traced = evaluate_relations(model, active, s, a, return_all=True)
        assert all(not bool(z['in_scope'].any()) and not bool(z['shift'].any())
                   for z in traced if z['record']['id'] in blocked)
        assert torch.equal(orig, evaluate_relations(model, active, s, a))
        for row in traced:
            rec = row['record']
            if rec['id'] not in blocked:
                continue
            i, n = rec['comp_slot'], min(COMP_RANK,len(rec['b_out']))
            if 0 <= i and i+n <= COMP_WIDTH:
                nonzero=(row['psi'][:,fm+fe+i:fm+fe+i+n]!=0).any(-1)
                mask=torch.tensor([q[4] for q in b[start:stop]])
                out['blocked_overwrites'][rec['id']]+=int((nonzero&mask).sum())
        no, _, _, _, alt = evaluate_relations(model, no_zero_writes, s, a, return_all=True)
        effects=(orig-no).abs().amax(-1)
        if 'witness' not in out and bool((effects>.05).any()):
            j=next((j for j in range(stop-start) if b[start+j][4] and effects[j]>.05),None)
            if j is not None:
                out['witness']=dict(episode=b[start+j][0], absmax=float(effects[j]),
                    changed_rules=[dict(id=p['record']['id'], orig_gate=bool(p['in_scope'][j]),
                        alt_gate=bool(q['in_scope'][j]),
                        max_shift_change=float((p['shift'][j]-q['shift'][j]).abs().max()))
                        for p,q in zip(traced,alt) if not torch.equal(p['shift'][j],q['shift'][j])])
        drop = evaluate_relations(model, filtered, s, a)
        for i, y in enumerate((no,drop)):
            ds[i].extend((orig-y).abs().amax(-1).tolist())
        for i, y in enumerate((orig,no,drop)):
            losses[i].extend(((base+y-t)**2).mean(-1).tolist())

    stats_sets = {'all': [True]*len(b), 'mother_valid':[q[4] for q in b],
                  'mother_valid_and_same_stamp':[q[4] and q[5] for q in b],
                  'mother_valid_same_stamp_unmerged':[q[4] and q[5] and q[6] == 1 for q in b]}
    for k, mask in stats_sets.items():
        def summarize(values):
            vals=np.array(values)[mask]
            return dict(changed={str(eps):int((vals>eps).sum()) for eps in (0,1e-8,1e-7,1e-6,1e-5,1e-4,.001,.01)},
                        mean_absmax=float(vals.mean()), max_absmax=float(vals.max()))
        out['cohorts'][k]=dict(n=sum(mask), suppress_writes_only=summarize(ds[0]),
                              remove_records_and_recheck_parents=summarize(ds[1]),
                              prior_plus_delta_mse=[float(np.array(y)[mask].mean()) for y in losses])
    args.out.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__ == '__main__':
    main()
