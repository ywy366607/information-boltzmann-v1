"""Compare two reads of the previous episode on a later observed response (no updates)."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scripts.ib_local.life_runtime import load_strict_engine
from scripts.ib_local.navigation_live_witness import frozen_table_logp
from scripts.ib_local.shared_unknown_bindings import _evidence
from scripts.ib_local.causal_relation_program import posterior, relation_features


def pairs(body):
    store = json.loads((body/'last.metadata.json').read_text('utf8'))['mother_world']['mother_unified_port']['event_world_v21']['store']
    reads = {c['consumption_id']: c for c in store['consumptions']}
    last = None
    pending, previous = {}, {}
    with (body/'metrics.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            event = row.get('event_world') or {}
            if event.get('phase') == 'express':
                aid = event['dispatch']['action_id']
                act = store['actions'].get(aid)
                if act and last and act['parent_context_event_ids'] == last[0]:
                    pending[aid] = last[1], bytes.fromhex(act['payload_hex'])
            if event.get('phase') != 'receive':
                continue
            chunks = []
            for cid in event['consumption_ids']:
                c = reads.get(cid)
                e = store['events'].get(c['event_id']) if c else None
                if e is None:
                    break
                chunks.append(e['envelope_prefix'].encode() + bytes.fromhex(e['payload_hex'])[c['payload_start']:c['payload_end']])
            last = None
            if chunks and len(chunks) == len(event['consumption_ids']):
                raw = b''.join(chunks)
                last = event['event_ids'], raw[-128:]
                links = row['world'].get('reply_to_action_ids', [])
                su = row.get('shared_unknown') or {}
                rev = su.get('revision') or {}
                eid = rev.get('observed_episode')
                if len(links) != 1 or links[0] not in pending or not (eid and rev.get('committed')):
                    continue
                context, action = pending.pop(links[0])
                uid = su['identity']
                if uid in previous and previous[uid][0] != eid:
                    yield previous[uid], eid
                previous[uid] = eid, context, action, raw[-128:]


@torch.no_grad()
def compare(engine, cases):
    from scripts.ib_local.learnable_precision_scales import effective_ridge
    model = engine.model
    ridge = effective_ridge(model, engine.relation_ridge)
    archive = model._causal_archive
    rows = []
    start = time.perf_counter()
    for (eid, context, action, response), later in cases:
        if not all(archive.db.execute('SELECT 1 FROM episodes WHERE id=?', (i,)).fetchone() for i in (eid,later)):
            continue
        old, target = (_evidence(archive, i)[0] for i in (eid,later))
        raw = np.frombuffer(context+action+response, np.uint8).copy()
        logp = torch.as_tensor(frozen_table_logp(engine.table, raw), device=engine.device)[None]
        ids = torch.as_tensor(raw.astype(np.int64), device=engine.device)[None]
        state = engine.recurrent.detach().clone()
        hs = []
        for off in range(0,len(raw),model.max_chunk):
            sl = slice(off,off+model.max_chunk)
            _,state,_,h,_ = model.predict_observed(ids[:,sl],state,logp[:,sl],decode=False)
            hs.append(h.reshape(-1,model.memory.width))
        h = torch.cat(hs)
        reread = [h[i:i+1] for i in (len(context)-1,len(context)+len(action)-1,len(raw)-1)]
        def view(xs):
            s,a,y = map(model.encoder,xs)
            b = model.long_predictor(torch.cat((s,a),-1)); b = b + model.mother_from_boundary(b)
            return relation_features(model,s,a), y-b
        q, truth = view((target.source,target.action,target.outcome))
        def mse(xs):
            x,y = view(xs)
            delta = posterior(x,y,q,ridge)['mean']
            return float((truth-delta).square().mean())
        rows.append((eid,later,float(truth.square().mean()),mse((old.source,old.action,old.outcome)),mse(reread)))
    return dict(columns=['earlier','later','neural_only','stored_slot','byte_capsule'], rows=rows,
                elapsed_seconds=time.perf_counter()-start, endpoint='later recorded response under current encoder',
                scope='fixed checkpoint, previous committed same-question episode, last 128 observed bytes per context and reply')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('body',type=Path); parser.add_argument('work',type=Path)
    args=parser.parse_args(); args.work.mkdir(parents=True,exist_ok=False)
    loaded=load_strict_engine(args.body/'last.pt.gz',args.work,temp_dir=args.work/'tmp',warm_runtime=False)
    engine=loaded.engine
    try:
        cases=list(pairs(args.body)); result=compare(engine,cases)
        result.update(source_cycle=loaded.cycle, source_sha=loaded.source_sha, available_pairs=len(cases))
        (args.work/'comparison.json').write_text(json.dumps(result,indent=2),encoding='utf8')
        print(len(result['rows']), 'pairs; MSE (base, slot, reread):',np.mean([row[2:] for row in result['rows']],0))
    finally:
        engine.model._causal_archive.close()


if __name__ == '__main__':
    main()
