"""Reach a finite shared rule through byte contacts in a private checkpoint copy."""
import argparse
import hashlib
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from scripts.ib_local.finite_operation_read import OperationRead
from scripts.ib_local.life_runtime import load_strict_engine
from scripts.ib_local.navigation_live_witness import frozen_table_logp


@torch.no_grad()
def run(ckpt, work, width, seed):
    start = time.perf_counter()
    work.mkdir(parents=True, exist_ok=False)
    loaded = load_strict_engine(ckpt, work, temp_dir=work/'tmp', warm_runtime=False)
    engine, model = loaded.engine, loaded.engine.model
    try:
        model.eval()
        alphabet = range(97, 97+width)
        rng = random.Random(seed)
        world = {c: rng.randrange(2) for c in alphabet}
        def reply(prompt):
            return bytes([48 + sum(world[c] for c in prompt[1:-1]) % 2])

        def forward(raw, *, advance=False):
            ids = np.frombuffer(raw, dtype=np.uint8).copy()
            logp = torch.as_tensor(frozen_table_logp(engine.table, ids), device=engine.device)[None]
            tokens = torch.as_tensor(ids.astype(np.int64), device=engine.device)[None]
            logits, state, *_ = model.predict_observed(tokens, engine.recurrent.detach().clone(), logp)
            if advance:
                engine.recurrent = state.detach()
            return logits[0,-1]

        queries = [b'?'+bytes(cs)+b'=' for n in range(2,width+1) for cs in itertools.combinations(alphabet,n)]
        def evaluate():
            errors, unrestricted = 0, 0
            for q in queries:
                v = forward(q)
                y = reply(q)[0]
                errors += 48+int(v[48:50].argmax()) != y
                unrestricted += int(v.argmax()) != y
            return dict(binary_errors=errors, byte_errors=unrestricted, queries=len(queries))

        load_seconds = time.perf_counter()-start
        native = evaluate()
        organ = OperationRead(width).to(engine.device)
        model.finite_operation_read = organ
        before = evaluate()
        history = []
        while (q := organ.probe()) is not None:
            tic = time.perf_counter()
            v = forward(q, advance=True)
            predicted = 48+int(v[48:50].argmax())
            y = reply(q)
            forward(y, advance=True)
            assert organ.receive(q, y, external=True)
            history.append(dict(probe=q.decode(), predicted=chr(predicted), reply=y.decode(), seconds=time.perf_counter()-tic))
        after = evaluate()
        del model.finite_operation_read
        withdrawal = evaluate()
        assert native == before and after['byte_errors'] == 0 and len(history) == width
        with ckpt.open('rb') as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(8 << 20), b''):
                digest.update(block)
            assert digest.hexdigest() == loaded.source_sha
        return dict(cycle=loaded.cycle, source_sha=loaded.source_sha, model=type(model).__name__,
                    body_parameters=sum(p.numel() for p in model.parameters()), organ_state_bytes=sum(t.nbytes for t in organ.buffers()),
                    seed=seed, width=width, before=native, untrained=before, trained=after, withdrawal=withdrawal,
                    history=history, external_training_bytes=width, probe_bytes=3*width, load_seconds=load_seconds,
                    wall_seconds=time.perf_counter()-start, peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                    condition='noiseless byte protocol, all singleton expressions deliver a matched reply; composition law supplied, generator effects learned')
    finally:
        engine.model._causal_archive.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path); parser.add_argument('work', type=Path)
    parser.add_argument('--width', type=int, default=5); parser.add_argument('--seed', type=int, default=28)
    args = parser.parse_args()
    result = run(args.checkpoint, args.work, args.width, args.seed)
    (args.work/'result.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result))
