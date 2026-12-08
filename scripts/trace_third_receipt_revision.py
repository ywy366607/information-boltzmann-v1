"""Trace the second matched receipt at real write boundaries; never send a world request."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re

import torch
from scripts.ib_local.unified_causal_body import UnifiedCausalBody, serialize_membrane_frame
from scripts.ib_local.unified_membrane_archive import UmweltMembraneHost
from scripts.run_unified_causal_life import DEFAULT_16025_CKPT, DEFAULT_READER_DIR, replay_contact_stream
from scripts.run_third_successor_slice import load_contacts, timeline


@contextmanager
def probe_scope(body):
    field = body.body.coevolution
    buffers = {k: field._buffers[k] for k in ('enabled','slots_id','versions','valid','anchors','preference')}
    for k,v in buffers.items(): field._buffers[k] = v.clone()
    hidden, cache = body._last_final_hidden, field._decode_projection_cache
    field._decode_projection_cache = None
    head = body.causal_head
    counters = head._reentry_calls,head._reentry_hops_executed,head._reentry_hops_max
    try:
        yield
    finally:
        field._buffers.update(buffers)
        body._last_final_hidden, field._decode_projection_cache = hidden,cache
        head._reentry_calls,head._reentry_hops_executed,head._reentry_hops_max = counters


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archives',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    controls=ap.add_mutually_exclusive_group()
    controls.add_argument('--hold-slow',type=int,choices=(1,2),default=0)
    controls.add_argument('--withhold',action='store_true')
    args=ap.parse_args()
    if args.out.exists(): raise FileExistsError(args.out)
    rows,dist,_=load_contacts(args.archives,'matched-interventions-v1')
    pages=[s.encode() for s in re.split(r'\n\s*\n',(DEFAULT_READER_DIR/'14640.txt').read_text(encoding='utf8')) if len(s)>48]
    i,=[i for i,s in enumerate(pages) if s[:132]==rows[0][2]]
    text=pages[i+2][:132]  # The following page after the context and the book reply.
    body=UnifiedCausalBody.inherit_from_16025(DEFAULT_16025_CKPT,spool_dir=args.out.parent,chunk_bytes=64,conditional_successor=True)
    host=UmweltMembraneHost(tuple(r[1] for r in rows))
    q=torch.stack([body.successor_target(r[5]) for r in rows]).double()
    dq=q[0]-q[1]
    result=dict(source=body.source_meta['sha256'],initial=body.initial_state_hash(),action=rows[1][0],
                eid=rows[1][4],following_page_sha=hashlib.sha256(text).hexdigest(),target=q.tolist(),hold_slow=args.hold_slow, stages={})

    @torch.no_grad()
    def probe(stage):
        omit=tuple(body.archive.hot_slot_of(r[0]) for r in rows)
        def read(out):
            p=torch.cat([ev['p_full_mix'] for ev in out]).to(dq)
            val=[float(ev['psi']) for ev in out]
            return dict(G=float(dq@(p[0].log()-p[1].log())/2),p=p.tolist(),value=val,preferred=rows[int(val[1]>val[0])][1])
        with probe_scope(body):
            hybrid=read([body.successor(r[2],r[1],r[3],exclude_slot=omit) for r in rows])
        with probe_scope(body):
            # Same live S/M and actual ACT wire for both ports; no context re-ingestion.
            wire=serialize_membrane_frame('ACT',rows[0][1],rows[0][3]); ids=torch.tensor([list(wire)],device=body.device)
            _,nxt,_=body.body.predict(ids,body.recurrent.clone(),body._query_fast_table_readonly(wire)[0],decode=True)
            h=body._center_span_feat(body._last_final_hidden[0,:-1].mean(0))[None]
            s,m=body._top_state_views(nxt)
            live=read([body.causal_head.evaluate_modes_and_potential(h,s,m,body.u_tension,r[1],body.port_costs[r[1]]) for r in rows])
        lang=[]
        for exclude in (None,omit[1]):
            with probe_scope(body):
                ce,_,diag=body.conditional_nll_loss(text[:24],text[24:],port='book',base_state=body.recurrent,
                                                   use_checkpoint=False,exclude_slot=exclude)
                lang.append(dict(nll=float(ce),mounted=diag['mount_diag']['mounted_action_ids']))
        result['stages'][stage]=dict(live=live,reconstructed=hybrid,next_page=lang,table_events=body.fast_table.events,
                                     tick=body.tick,updates=body.updates)

    settle=body.settle_receipt
    def traced(host,receipt):
        if receipt.action_id!=rows[1][0]: return settle(host,receipt)
        probe('before_settlement')
        if args.withhold:
            host.verify_receipt(receipt)
            body.tick=max(body.tick+1,receipt.tick)
            body.archive.withhold_receipt_for_audit(receipt.action_id,body.tick)
            probe('after_censor')
            return
        step=body.optimizer.step
        calls=[]
        def conditional_write():
            calls.append(1)
            if len(calls)!=args.hold_slow: return step()
        if args.hold_slow: body.optimizer.step=conditional_write
        try:
            rep=settle(host,receipt,revision_observer=probe)
        finally:
            body.optimizer.step=step
        probe('after_archive')
        result['fast_report']={k:v for k,v in rep.items() if k in ('fast_revision','revision','tension_norm')}
        return rep
    body.settle_receipt=traced
    events=timeline(rows,dist,pages,'source_matched')
    replay_contact_stream(body,host,events)
    # Identical subsequent real page for all three arms; no receipt is fabricated for the audit shadow.
    from scripts.ib_local.unified_membrane_archive import MembraneObs
    from scripts.run_unified_causal_life import _apply_common_event
    result['withhold']=args.withhold
    _apply_common_event(body,host,'observe',MembraneObs('book',text,body.tick+1))
    decision=body.decide_and_act(host,max_bytes=12,seed=16025)
    result['next_potentials']=decision['port_potentials']
    act=decision.get('act'); result['private_choice']=None if act is None else dict(port=act.port,utterance=act.utterance.hex())
    result['event_order']=[k for k,_ in events]; result['provider_calls']=0
    with args.out.open('x',encoding='utf8') as f: json.dump(result,f,indent=2,allow_nan=False)
    for k,v in result['stages'].items(): print(k, v['live']['G'],v['reconstructed']['G'],v['next_page'][0]['nll'],v['live']['value'])
    print('fast:',result.get('fast_report'),'private choice:',result['private_choice'])

if __name__=='__main__': main()
