"""Replay two documented source schedules on the same third-body/AdamW path.

For the prior four-arm serial diagnostic use this file at 99c3f89. The two
held-dispatch arms here differ ONLY in when the second forecast is formed.
"""
import argparse
from contextlib import closing
import gc
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time

import torch
from scripts.ib_local.unified_causal_body import UnifiedCausalBody
from scripts.ib_local.unified_membrane_archive import MembraneObs, UmweltMembraneHost
from scripts.run_unified_causal_life import DEFAULT_16025_CKPT, DEFAULT_READER_DIR, replay_contact_stream


def load_contacts(root, stem):
    archive = root / (stem + '.contacts.sqlite')
    with closing(sqlite3.connect(archive.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        rows = db.execute('select action_id,port,context,expression,event_id,receipt from contacts order by id').fetchall()
    report = json.loads((root / (stem+'.json')).read_text(encoding='utf8'))
    ep = report['episodes']
    matched = 'paired' in ep[0] and isinstance(ep[0]['paired'], list)
    records = ep[0]['paired'] if matched else ep
    if [r['settlement']['action'] for r in records] != [r[0] for r in rows]:
        raise ValueError('report and archive identities differ')
    return rows, [r['settlement']['byte_gap'] for r in records], matched


def timeline(rows, distances, pages, mode):
    a,b = rows
    i, = [i for i,p in enumerate(pages) if p[:132] == a[2]]
    paired = mode != 'source_sequential'
    gap_stream = b'\n\n'.join(pages[i+(1 if paired else 2)+5:])
    def obs(payload):
        return ('observe', MembraneObs('book', payload, 0))  # common transition advances the clock
    def forecast(rs, seen=()):
        return ('forecast', ([r[:4] for r in rs], seen))
    def send(r): return ('dispatch',r[0])
    def receive(r): return ('receipt',(r[0],r[4],r[5]))
    g = distances[0]
    if paired:
        if a[2:4] != b[2:4] or distances[1] != g+len(a[5]):
            raise ValueError('incompatible matched history')
        if mode == 'source_matched':
            return [obs(a[2]),forecast(rows),send(a),send(b),obs(gap_stream[:g]),receive(a),receive(b)]
        early = mode == 'held_early'
        return [obs(a[2]),forecast(rows if early else [a]),send(a),obs(gap_stream[:g]),receive(a),
                *([] if early else [forecast([b],(a[4],))]),send(b),receive(b)]
    # 927d22e: each iteration observes context, sends, reads gap, receives,
    # then reads the held-out passage before the next episode begins.
    if pages[i+1][:132] != b[2]: raise ValueError('sequential onset mismatch')
    return [obs(a[2]),forecast([a]),send(a),obs(gap_stream[:g]),receive(a),obs(pages[i+2][:132]),
            obs(b[2]),forecast([b],(a[4],)),send(b),obs(gap_stream[g:g+distances[1]]),receive(b),obs(pages[i+3][:132])]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=DEFAULT_16025_CKPT)
    ap.add_argument('--book',type=Path,default=DEFAULT_READER_DIR/'14640.txt')
    ap.add_argument('--archives',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    pages=[s.encode() for s in re.split(r'\n\s*\n',args.book.read_text(encoding='utf8')) if len(s)>48]
    results={}
    for mode in ('source_matched','held_early','held_late','source_sequential'):
        paired=mode!='source_sequential'
        rows,distances,matched=load_contacts(args.archives,'matched-interventions-v1' if paired else 'reuse-dual-bounded')
        if matched != paired: raise ValueError('report schedule mismatch')
        events=timeline(rows,distances,pages,mode)
        start=time.perf_counter()
        body=UnifiedCausalBody.inherit_from_16025(args.source,spool_dir=args.out,chunk_bytes=64,conditional_successor=True)
        host=UmweltMembraneHost(tuple(dict.fromkeys(r[1] for r in rows)))
        q=torch.stack([body.successor_target(r[5]) for r in rows]).double()
        def gap(p):
            l=p.to(q).clamp_min(1e-12).log()
            return float((q[0]-q[1])@(l[0]-l[1])/2) if paired else None
        initial=body.initial_state_hash()
        issued=replay_contact_stream(body,host,events)
        ids=[r[0] for r in rows]
        with torch.no_grad():
            omit=tuple(body.archive.hot_slot_of(a) for a in ids)
            ps=[body.successor(r[2],r[1],r[3],exclude_slot=omit) for r in rows]
            post=torch.cat([e['p_full_mix'] for e in ps])
        sealed=[json.loads(body.archive.db.execute('select modal_pred_json from commitments where action_id=?',(a,)).fetchone()[0]) for a in ids]
        if not all(stored==issued[a]['p'][:-1] for stored,a in zip(sealed,ids)): raise AssertionError('dispatch did not use sealed forecast')
        results[mode]=dict(initial=initial,source=body.source_meta['sha256'],ids=ids,issued=issued,
            issued_gap=gap(torch.tensor([issued[a]['p'] for a in ids],dtype=torch.float64)),post_gap=gap(post),
            post=post.tolist(),post_psi=[float(e['psi']) for e in ps],updates=body.updates,tick=body.tick,
            obs_bytes=body.bytes_digested,table_events=body.fast_table.events,seconds=time.perf_counter()-start,
            events=[(k,hashlib.sha256(d.payload).hexdigest() if k=='observe' else d[1] if k=='receipt' else
                     [p[0] for p in d[0]] if k=='forecast' else d) for k,d in events])
        (args.out/'report.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf8')
        print(mode,results[mode]['issued_gap'],results[mode]['post_gap'],body.updates,flush=True)
        del body,host
        gc.collect()
        torch.cuda.empty_cache()

if __name__=='__main__': main()
