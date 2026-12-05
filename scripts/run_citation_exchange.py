"""Paired, provider-free source attribution with a restored v21 body and real articles."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from functools import partial
import gc
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from scripts.ib_local.citation_exchange import CitationDesk, check_source, load_articles, passages, quote_ranges
from scripts.ib_local.event_world_ledger import ActionPlan, AttentionPlan, EventReference
from scripts.ib_local.event_world_runtime import select_witnessed_reference
from scripts.ib_local.life_runtime import load_text_engine
from scripts.ib_local.navigation_live_witness import frozen_table_logp
from scripts.ib_local.unified_world_port import UnifiedWorldPort
from scripts.ib_local import verified_contact_work, compressed_checkpoint


COST_CONTRACT = 'source verification / one archive open or one catalogue request / v1'


@torch.no_grad()
def absorb(engine, raw):
    # The recurrent state precedes pending, just as it does at a life boundary.
    ids = np.frombuffer(bytes([engine.pending]) + raw[:-1], np.uint8).copy()
    logp = frozen_table_logp(engine.table, ids)
    for start in range(0, len(ids), engine.model.max_chunk):
        end = start + engine.model.max_chunk
        seq = torch.as_tensor(ids[start:end], dtype=torch.long, device=engine.device)[None]
        probs = torch.as_tensor(logp[start:end], device=engine.device)[None]
        _, nxt, _, _, _ = engine.model.predict_observed(seq, engine.recurrent, probs, decode=False)
        engine.recurrent = nxt.detach()
    engine.pending = raw[-1]


def receive(engine, adapter, ev, action=None):
    batch = adapter.consume(AttentionPlan((ev.producer_id,)),
                            exclusive_reply_actions={action} if action else None)
    if len(batch.spans) != 1 or batch.spans[0].event_id != ev.event_id:
        raise RuntimeError('unexpected event delivered')
    if action and batch.spans[0].reply_to_action_ids != (action,):
        raise RuntimeError('reply has no unique originating action')
    raw = batch.payload.tobytes()
    if raw != ev.payload_bytes:
        raise RuntimeError('citation activity requires the complete observed payload')
    absorb(engine, raw)
    return raw




class Session:
    def __init__(self, engine):
        self.engine = engine
        self.port = UnifiedWorldPort(engine.world, caregiver=None)
        self.port.attach_engine(engine)
        self.adapter = self.port.attach_event_world_v21()
        engine.world = self.port

    def incoming(self, text):
        ev = self.adapter.commit_external_message(producer_id='editor', text=text, addressee_ids=('mengli',))
        receive(self.engine, self.adapter, ev)
        return ev

    def send(self, recipient, refs, did, tag, parents=()):
        issued = self.adapter.dispatch(ActionPlan(
            decision_id=did, operation='speak', intended_recipients=(recipient,), references=refs,
            parent_context_event_ids=parents),
            idempotency_key=tag)
        eid, = issued['produced_event_ids']
        ev = self.adapter.store.events[eid]
        raw = receive(self.engine, self.adapter, ev, issued['action_id'])
        return ev, raw, issued['action_id']


def task_stream(articles, count, width, seed):
    rng = np.random.default_rng(seed)
    data = [a for a in articles if passages(a)]
    for index in rng.permutation(len(data))[:count]:
        target = data[index]
        early, later = passages(target)
        eligible = [i for i, a in enumerate(data) if i != index and later not in a.body
                    and a.address != target.address]
        shelf = [target] + [data[i] for i in rng.choice(eligible, width-1, replace=False)]
        rng.shuffle(shelf)
        yield target, early, later, shelf


def trial(session, task, mode, train, rng, tag, desk):
    target, early, later, shelf = task
    start = time.perf_counter()
    calls0, postings0, partner0 = desk.calls, desk.postings_read, desk.seconds
    first = session.incoming(early.decode('utf-8'))
    decisions, links = [], []
    outgoing = 0
    wire = len(first.payload_bytes)
    if mode == 'whole':
        refs = (EventReference(first.event_id, 0, len(early), early.hex()),)
        did = None
    elif mode == 'scan':
        refs, did = (), None
    else:
        spans = quote_ranges(early)
        values = None
        gp = session.engine.model.gaze_pointer
        if mode == 'verified':
            values = []
            for span in spans:
                saving = verified_contact_work.expected_saving(gp, COST_CONTRACT, 'catalog',
                                                                span == (0, len(early)))
                values.append(0. if saving is None else max(0., saving) - 1.)
        did, refs = select_witnessed_reference(session.engine, session.adapter, first, spans, rng, values)
        decisions.append(did)
    message = b''
    response = None
    if refs:
        message = refs[0].content_bytes()
        response, raw, ask_id = session.send('catalog', refs, did, tag+'/ask')
        links.append((ask_id, response.event_id))
        wire += len(message) + len(raw)
        outgoing += len(message)

    subsequent = session.incoming(later.decode('utf-8'))
    wire += len(subsequent.payload_bytes)
    used = ()
    use_id = None
    if response is not None:
        span = (0, len(response.payload_bytes))
        if mode == 'whole':
            used = (EventReference(response.event_id, *span, response.payload_bytes.hex()),)
        else:
            use_values = None
            if mode == 'verified':
                saving = verified_contact_work.expected_saving(gp, COST_CONTRACT, 'catalog', message == early)
                use_values = [saving or 0.]
            use_id, used = select_witnessed_reference(session.engine, session.adapter, response, [span], rng, use_values)
            decisions.append(use_id)

    # The verifier receives the second clipping as its job and only the hint the
    # body actually forwards. It cannot consult the target identity.
    performed = {}
    def verify(address):
        digest, reads, size = check_source(shelf, later, address)
        performed.update(digest=digest, reads=reads, read_bytes=size)
        return f'Verified {digest}. Opened {reads} sources.'
    session.port.register_object('verifier', verify)
    parents = (first.event_id, subsequent.event_id)
    if response is not None:
        parents += (response.event_id,)
    result, raw, aid = session.send('verifier', used, use_id, tag+'/verify', parents)
    links.append((aid, result.event_id))
    forwarded = sum(len(ref.content_bytes()) for ref in used)
    outgoing += forwarded
    wire += forwarded + len(raw)
    correct = performed['digest'] == target.digest
    if not correct:
        raise RuntimeError('independent source verification failed')
    calls = desk.calls-calls0
    work = calls + performed['reads']
    version = session.engine.model.gaze_pointer._policy_version
    # Opening pages until this receipt reveals the correct source identifies
    # its position in the public search order. No unopened content is read.
    original_rank = next(i for i, a in enumerate(shelf, 1) if a.digest == performed['digest'])
    if mode == 'verified' and train and response is not None:
        hint = response.payload_bytes.decode('utf-8')
        alternate = promoted_rank([a.address for a in shelf], original_rank, hint)
        verified_contact_work.observe(session.adapter, gp, contract=COST_CONTRACT,
            action_id=ask_id, reply_id=response.event_id, verified_id=result.event_id,
            direct_work=original_rank, work_with_reply=alternate,
            comparison_basis='stable public shelf order, conditional on verified digest')
    if mode in ('learn', 'verified') and train:
        # A bounded change of units for actual joint operations. Both issuing
        # decisions are frozen before external verification finishes.
        session.engine.model.gaze_pointer.settle_trajectory_credit(
            decisions, settlement_id=f'citation/{result.event_id}',
            measured_value=((original_rank if mode == 'verified' else 0)-work)/(4*(1+len(shelf))),
            include_future=False)
    return dict(target=target.digest, correct=correct, quote=message.decode('utf-8'),
                quote_is_full=message==early, forwarded=bool(used), paired_events=links,
                first_page_correct=performed['reads']==1, pages=performed['reads'],
                archive_bytes=performed['read_bytes'], catalog_calls=calls, postings=desk.postings_read-postings0,
                wire_bytes=wire, sent_bytes=outgoing, work=work,
                seconds=time.perf_counter()-start, catalog_seconds=desk.seconds-partner0,
                updated=session.engine.model.gaze_pointer._policy_version>version)


def promoted_rank(addresses, rank, hint):
    """Position of a confirmed source after a stable move of matching URLs to the front."""
    hint = hint.strip()
    target = addresses[rank-1]
    if hint == target:
        return 1 + addresses[:rank-1].count(hint)
    return rank + addresses[rank:].count(hint)


def run(args):
    start = time.perf_counter()
    args.work.mkdir(parents=True, exist_ok=False)
    data = {s:load_articles(args.data,s) for s in ('train','validation')}
    if {a.digest for a in data['train']} & {a.digest for a in data['validation']}:
        raise ValueError('overlapping corpus splits')
    held_hosts = {a.address.split('/')[2] for a in data['validation'] if '://' in a.address}
    data['train'] = [a for a in data['train'] if a.address.split('/')[2] not in held_hosts]
    tasks = {s:list(task_stream(d, args.train if s=='train' else len(d), args.width, args.seed))
             for s,d in data.items()}
    init = time.perf_counter()-start
    output = dict(seed=args.seed, shelf_size=args.width, corpus_setup_seconds=init, arms={})
    for mode in args.arms:
        tick = time.perf_counter()
        root = args.work/mode
        with ExitStack() as stack:
            if args.spool:
                stream = partial(compressed_checkpoint.checkpoint_stream, max_buffer_bytes=4*1024**3,
                                 spool_directory=args.spool)
                stack.enter_context(patch.object(compressed_checkpoint,'checkpoint_stream',stream))
            loaded = load_text_engine(args.checkpoint, root/'body', table_storage=root/'table', causal_storage=root/'archive')
        output['checkpoint_sha256'] = loaded.source_sha
        engine = loaded.engine
        session = Session(engine)
        session.port.register_object('editor',lambda _: '')
        gp = engine.model.gaze_pointer
        arm = dict(restore_seconds=time.perf_counter()-tick, phases={})
        try:
            for split,trials in tasks.items():
                train = split=='train'
                if train and mode in ('whole','scan'):
                    continue
                since = time.perf_counter()
                desk = CitationDesk([] if mode == 'scan' else data[split])
                session.port.register_object('catalog', desk)
                index_seconds = time.perf_counter()-since
                rows = []
                for i,task in enumerate(trials):
                    rng = np.random.default_rng([args.seed, int(train), i])
                    rows.append(trial(session,task,mode,train,rng,f'{split}/{i}',desk))
                arm['phases'][split] = dict(index_seconds=index_seconds, rows=rows,
                    total_seconds=time.perf_counter()-since, policy_version=gp._policy_version)
                if train and mode in ('learn','verified'):
                    policy = root/'citation_policy.pt'
                    torch.save(dict(source_sha=loaded.source_sha, contract=COST_CONTRACT,
                                    weights=gp.state_dict(), dynamic=gp.export_dynamic_state()), policy)
                    snapshot = torch.load(policy, map_location='cpu', weights_only=False)
                    gp.load_state_dict(snapshot['weights'])
                    gp.load_dynamic_state(snapshot['dynamic'])
                    arm['training_policy'] = str(policy)
                    arm['verified_work'] = snapshot['dynamic'].get('verified_contact_work', {})
                print(mode,split,len(rows),sum(r['work'] for r in rows),flush=True)
        finally:
            engine.model._causal_archive.close()
        arm['total_seconds'] = time.perf_counter()-tick
        output['arms'][mode] = arm
        (args.work/'result.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
        del gp, session, engine, loaded
        gc.collect()
        torch.cuda.empty_cache()
    output['total_seconds']=time.perf_counter()-start
    (args.work/'result.json').write_text(json.dumps(output,indent=2),encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('work',type=Path)
    parser.add_argument('--data',type=Path,default=Path('data/cgb_natural_text_20261115'))
    parser.add_argument('--train',type=int,default=256)
    parser.add_argument('--width',type=int,default=12)
    parser.add_argument('--seed',type=int,default=14240)
    parser.add_argument('--spool',type=Path)
    parser.add_argument('--arms',nargs='+',choices=('frozen','learn','whole','scan','verified'),
                        default=('frozen','learn','whole','scan','verified'))
    run(parser.parse_args())
