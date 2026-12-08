"""Frozen third-body issue-boundary audit. Historical receipts are labels, never inputs to a proposal."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import torch
from torch.nn import functional as F

from scripts.ib_local.unified_causal_body import UnifiedCausalBody, serialize_membrane_frame
from scripts.ib_local.unified_membrane_archive import MembraneObs


def tv(p, q):
    return float((p-q).abs().sum(-1).mul(.5).mean())


def angle(p, q):
    return float(F.cosine_similarity(p.flatten(), q.flatten(), dim=0))


@torch.no_grad()
def boundary(source, out, rows, suffix):
    body = UnifiedCausalBody.inherit_from_16025(source, spool_dir=out, conditional_successor=True, chunk_bytes=64)
    context, utterance = rows[0][1:3]
    body.observe_passive(MembraneObs('book', context, 1), learn=False)
    body._start_decision()
    body._mount_decision_workset()
    q, h, z, context_q = [], [], [], []
    for port, ctx, utt, receipt, *_ in rows:
        q.append(body.successor_target(receipt))
        _, f, _ = body.conditional_nll_loss(receipt, b'', base_state=body.body.initial_state(1, device=body.device),
                                            forecast_only=True, neutral_evidence=True)
        h.append(f)
        z.append(body.encoder(f))
        # conditional_nll_loss may remount; isolate its workset from the subsequent live proposal.
        field = body.body.coevolution
        buffers = {k: getattr(field,k).clone() for k in ('enabled','slots_id','versions','valid','anchors','preference')}
        _, cf, _ = body.conditional_nll_loss(ctx,receipt,port=port,utterance_bytes=utt,use_checkpoint=False)
        for k,v in buffers.items(): field._buffers[k] = v
        field._decode_projection_cache = None
        soft, _, sim = body.causal_head.quantize_receipt_target(body.encoder(cf[None]))
        sink = .02 if sim > .30 else .25
        context_q.append(torch.cat((soft*(1-sink),soft.new_tensor([sink]))))
    q = torch.stack(q)
    qr = (q[0]-q[1]).double()
    def summarize(outcomes):
        p = torch.cat([o['p_full_mix'] for o in outcomes]).double()
        lp = p.log()[0]-p.log()[1]
        return dict(prob=p.cpu().tolist(), psi=[float(o['psi']) for o in outcomes],
                    tv=tv(*p), log_direction_cos=angle(qr,lp), gap=float(qr@lp/2))
    mixed = [body.successor(ctx,p,u) for p,ctx,u,*_ in rows]
    tol = body.causal_head.fold_tol
    body.causal_head.fold_tol = -1
    full = [body.successor(ctx,p,u) for p,ctx,u,*_ in rows]
    body.causal_head.fold_tol = tol
    # Both proposals have identical self-heard bytes. Advance a PRIVATE copy once;
    # score both ports on exactly the same current workset, S, M and action representation.
    wire = serialize_membrane_frame('ACT', rows[0][0], utterance)
    body._advance_bytes_no_grad(wire, assimilate_table=False, update_span_mean=False)
    s,m = body._top_state_views(body.recurrent)
    live = [body.causal_head.evaluate_modes_and_potential(body.last_boundary_feat[None],s,m,body.u_tension,p,body.port_costs[p]) for p,*_ in rows]
    qlog=q.double().log()
    return dict(ids=[r[4:] for r in rows], source=body.source_meta['sha256'], suffix=suffix,
                h_cos=angle(*h), z_cos=angle(*z), target_tv=tv(*q), context_target_tv=tv(*context_q),
                neutral_vs_context_tv=[tv(a,b) for a,b in zip(q,context_q)],
                calibrated_gap=float(qr@(qlog[0]-qlog[1])/2), hybrid=summarize(mixed),
                full_hops=summarize(full), live=summarize(live), target=q.cpu().tolist(),
                updates=body.updates, table_events=body.fast_table.events)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('source','contacts','output'): ap.add_argument('--'+k,type=Path,required=True)
    args=ap.parse_args()
    with closing(sqlite3.connect(args.contacts.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        rows=db.execute('SELECT port,context,expression,receipt,action_id,event_id FROM contacts ORDER BY id').fetchall()
    if len(rows)!=2 or rows[0][1:3]!=rows[1][1:3] or rows[0][0]==rows[1][0]: raise ValueError('not a matched port pair')
    a,b=[boundary(args.source,args.output.parent,rows,i) for i in (1,2)]
    repeat=max(abs(x-y) for k in ('hybrid','live') for u,v in zip(a[k]['prob'],b[k]['prob']) for x,y in zip(u,v))
    result=dict(contact_sha=hashlib.sha256(args.contacts.read_bytes()).hexdigest(),private_run=a,
                repeat_max_probability_delta=repeat, provider_calls=0)
    with args.output.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2,allow_nan=False)
    for k in ('hybrid','live','full_hops'): print(k,{n:v for n,v in a[k].items() if n!='prob'})
    print({k:v for k,v in a.items() if k not in ('hybrid','live','full_hops','target')},'repeat',repeat)

if __name__=='__main__': main()
