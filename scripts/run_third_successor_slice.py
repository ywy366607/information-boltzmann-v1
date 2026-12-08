"""One private reading boundary per arm. Archived interventions are held out."""
from __future__ import annotations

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
from scripts.ib_local.unified_membrane_archive import MembraneAct, MembraneObs, UmweltMembraneHost


def passage(path):
    data = path.read_bytes()
    lesson = re.search(rb'(?im)^lesson (?:I\.|1[.\r]?$)', data)
    if lesson is None:
        raise ValueError(f'no lesson boundary: {path}')
    return data[lesson.end():].lstrip()[:160]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'train', 'heldout', 'contacts', 'out'):
        ap.add_argument('--'+key, type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    train, held = passage(args.train), passage(args.heldout)
    with closing(sqlite3.connect(args.contacts.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        pair = db.execute('SELECT port, context, expression, receipt, action_id, event_id FROM contacts ORDER BY id').fetchall()
    if len(pair) != 2 or pair[0][1:3] != pair[1][1:3] or pair[0][0] == pair[1][0] or train == held:
        raise ValueError('requires distinct readers and matched observed interventions')
    result = dict(arms={}, real_contact_ids=[row[4:] for row in pair], provider_calls=0,
                  train_sha=hashlib.sha256(train).hexdigest(), held_sha=hashlib.sha256(held).hexdigest())
    for shared in (False, True):
        for budget in (False, True):
            name = f'{"shared" if shared else "legacy"}-{"budget" if budget else "adam"}'
            t = time.perf_counter()
            body = UnifiedCausalBody.inherit_from_16025(args.source, spool_dir=args.out,
                chunk_bytes=64, conditional_successor=shared, budget_calibration=train if budget else None)
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                targets = [body.successor_target(r[3]) for r in pair]
                horizons = (32, len(held)-64)
                book_targets = [body.successor_target(held[32+h:64+h]) for h in horizons]
            @torch.no_grad()
            def assess():
                omit = tuple(body.archive.hot_slot_of(r[4]) for r in pair)
                ev = [body.successor(r[1], r[0], r[2], exclude_slot=omit) for r in pair]
                ps = [body.successor(held[:32], 'book', horizon=h) for h in horizons]
                return dict(receipt_gap=float(body.successor_pair_loss(ev, targets)[1]),
                            horizon_gap=float(body.successor_pair_loss(ps, book_targets)[1]),
                            reader_nll=float(body.sequence_nll_loss(held[:2], held[2:], use_checkpoint=False)[0]))
            before = assess()
            obs = body.observe_passive(MembraneObs('book', train, 1))
            after = assess()
            host = UmweltMembraneHost(tuple(row[0] for row in pair))
            settlements = []
            for port, context, utterance, receipt, aid, eid in pair:
                act = MembraneAct(aid, port, utterance, context, body.tick + 1, body.tick + 24)
                body.replay_decision(act, mounted=True, dispatch=dict(
                    port_cost=body.port_costs[port], total_cost=body.port_costs[port], prefix_meta={'path_kind':'copy'}))
                host.register_dispatch(act)
                observed = host.mint_receipt(aid, receipt, tick=body.tick+1)
                settlement = body.settle_receipt(host, observed)
                settlements.append(dict(action_id=aid, event_id=eid, partner=settlement['successor_partner_id']))
            post_contact = assess()
            # Private autonomous proposal only; do not deliver anything to a provider.
            decision = body.decide_and_act(host, max_bytes=12, seed=16025)
            result['arms'][name] = dict(before=before, after=after, after_replay=post_contact,
                settlements=settlements, next_port=decision['selected_port'], potentials=decision.get('port_potentials'), updates=body.updates,
                nll=obs['nll'], elapsed_including_setup=time.perf_counter()-t,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                inherited_sha=body.source_meta['sha256'], history=body.source_meta.get('budget_adoption'))
            (args.out/'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
            print(name, before, after, flush=True)
            del body
            gc.collect()
            torch.cuda.empty_cache()

if __name__ == '__main__':
    main()
