"""Private experiment: discover a distinguishing experiment on a menu of two
native drafts. The bounded world receives utterances; the planner composes
menu handles in its learned observable latent space. No external provider.
"""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.ib_local.life_runtime import load_strict_engine
from scripts.ib_local.navigation_live_witness import frozen_table_logp
from scripts.ib_local.observable_probe_search import fit, predict
from scripts.ib_local.table_branch import table_branch
from scripts.ib_local.variable_expression import film


class ObservableRead(nn.Module):
    def __init__(self, initial, operators):
        super().__init__()
        self.register_buffer('initial', torch.tensor(initial))
        self.register_buffer('operators', torch.tensor(operators))
        self.query = None

    def read(self, ids, logits):
        if self.query is None:
            return logits
        z = self.initial
        for action in self.query:
            z = (z[:, None] * self.operators[action]).sum(0).remainder(2).to(torch.uint8)
        out = logits.clone()
        out[0,-1].fill_(torch.finfo(out.dtype).min)
        out[0,-1,48+int(z[0])] = 0
        return out


@torch.no_grad()
def run(ckpt, work):
    start = time.perf_counter()
    work.mkdir(parents=True, exist_ok=False)
    loaded = load_strict_engine(ckpt, work, temp_dir=work/'tmp', warm_runtime=True)
    engine, model = loaded.engine, loaded.engine.model
    try:
        model.eval()
        torch.manual_seed(20261128)
        engine._draft_actions = []
        menu = {}
        for _ in range(4):
            with table_branch(engine.table) as branch:
                words, _, _, _ = film(engine, None, branch)
            endpoint = engine._draft_actions.pop()
            payload = bytes(words)
            if payload:
                menu.setdefault(payload, model.encoder(endpoint).detach())
        payloads = sorted(menu, key=lambda p:(len(p),p))[:2]
        if len(payloads) != 2:
            raise ValueError('menu lacks two distinct utterances')
        separation = float((menu[payloads[0]]-menu[payloads[1]]).norm())
        if not separation:
            raise ValueError('identical latent endpoints')
        # An independent finite world. Only emitted payloads enter; only one
        # externally observed bit leaves. No matrices or prefix labels returned.
        world_ops = {payloads[0]: np.array([[1,0],[1,1]]), payloads[1]: np.array([[1,1],[0,1]])}
        def world(emitted):
            s = np.array([1,0]);
            for payload in emitted:
                s = s @ world_ops[payload] % 2
            return bytes([48+int(s[0])])

        def forward(raw, state, organ=None, word=None):
            raw = np.frombuffer(raw, dtype=np.uint8).copy()
            lp = torch.as_tensor(frozen_table_logp(engine.table, raw), device=engine.device)[None]
            ids = torch.as_tensor(raw.astype(np.int64), device=engine.device)[None]
            for pos in range(0,len(raw),model.max_chunk):
                sl = slice(pos,pos+model.max_chunk)
                if organ is not None:
                    organ.query = word if sl.stop >= len(raw) else None
                logits,state,*_ = model.predict_observed(ids[:,sl], state, lp[:,sl])
            if organ is not None:
                organ.query = None
            return logits[0,-1], state.detach()

        def send(word):
            emitted = [payloads[a] for a in word]
            raw = b''.join(bytes([len(p)])+p for p in emitted)+b'?'
            return emitted, raw

        trace = []
        def contact(word):
            emitted, raw = send(word)
            _, state = forward(raw, engine.recurrent)
            arrived = world(emitted)
            _, engine.recurrent = forward(arrived,state)
            trace.append(dict(actions=word, response=int(arrived)-0, output_bytes=len(raw)))
            return arrived[0]-48

        prepared = time.perf_counter()
        z, ops, p, s, data = fit(contact, [len(t)+1 for t in payloads])
        fit_seconds = time.perf_counter()-prepared
        organ = ObservableRead(z, ops).to(engine.device)
        model.finite_operation_read = organ
        held = list(itertools.product(range(2), repeat=6))
        hits = base_hits = byte_hits = 0
        for w in held:
            emitted, raw = send(w)
            base, _ = forward(raw,engine.recurrent.detach().clone())
            proposed, _ = forward(raw,engine.recurrent.detach().clone(),organ,w)
            y = world(emitted)[0]
            base_hits += 48+int(base[48:50].argmax()) == y
            byte_hits += int(base.argmax()) == y
            hits += int(proposed.argmax()) == y
        return dict(cycle=loaded.cycle,source_sha=loaded.source_sha,
                    menu=[dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for b in payloads],
                    latent_endpoint_distance=separation,prefixes=p,suffixes=s,rank=len(z),
                    probes=trace, contacts=len(data), probe_action_uses=sum(map(len,data)),
                    search_output_bytes=sum(r['output_bytes'] for r in trace), search_received_bytes=len(trace),
                    hypothesis_bytes=z.nbytes+ops.nbytes, fit_seconds=fit_seconds,
                    test_sequences=len(held), hits=hits, withdrawal_binary_hits=base_hits, withdrawal_full_byte_hits=byte_hits,
                    lookup_full_coverage_contacts=len(held), lookup_full_coverage_output_bytes=sum(len(send(w)[1]) for w in held),
                    load_and_menu_seconds=prepared-start, total_seconds=time.perf_counter()-start,
                    peak_cuda=torch.cuda.max_memory_allocated(), protocol='fixed menu of native drafts; independent noiseless rank-2 transaction world; no long-sequence feedback or weight updates')
    finally:
        engine.model._causal_archive.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path); parser.add_argument('work',type=Path)
    args=parser.parse_args(); result=run(args.checkpoint,args.work)
    (args.work/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result))
