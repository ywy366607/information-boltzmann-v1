"""T1: can reading 1600 bytes with gradient fit the 4 GB card and run faster? (infra, 12-22)

T0 measured 7.7 s of a 10.6 s tick in _learn and a 4.5 GB peak on a 4 GB GTX 1650. This probe
times forward+backward on the same 1600 book bytes from the same state and parameters, without
an optimizer step, under variants, and reports time, peak memory, loss and the gradient's
difference from the baseline. Variants that change numbers (fp16, larger chunk) need a declared
tolerance before adoption; checkpointing must match the baseline up to float noise.
Budget: <= 10 min GPU; writes runs/t1/result.json only. Run from a git-archive export.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mengli_n.body import MengLiN  # noqa: E402
from mengli_n.a2_life import BOOK  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'runs' / 't1'
out.mkdir(parents=True, exist_ok=True)
body = MengLiN(seed=7)
data = Path(BOOK).read_bytes()[20000:21600]
target = torch.as_tensor(np.frombuffer(data, np.uint8).astype(np.int64), device=body.device)
start = body._branch()


def run(chunk, *, amp=False, ckpt=False):
    body._return(body._copy(start))
    body.opt.zero_grad(set_to_none=True)
    ids, prior = body._inputs(data), body._prior(data)
    state, logits = body.state, []
    for s in range(0, len(data), chunk):
        e = min(s + chunk, len(data))
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            if ckpt:
                o, state = checkpoint(lambda i, st, p: body.body.predict(i, st, p)[:2],
                                      ids[:, s:e], state, prior[:, s:e], use_reentrant=False)
            else:
                o, state, _ = body.body.predict(ids[:, s:e], state, prior[:, s:e])
        logits.append(o[0])
    ce = F.cross_entropy(torch.cat(logits).float(), target, reduction='sum')
    ce.backward()
    g = torch.cat([p.grad.flatten() for p in body.params if p.grad is not None]).float()
    body._return(body._copy(start))
    return float(ce) / len(data), g


variants = {'base128': dict(chunk=128), 'ckpt128': dict(chunk=128, ckpt=True),
            'base512': dict(chunk=512), 'ckpt512': dict(chunk=512, ckpt=True),
            'amp128': dict(chunk=128, amp=True), 'amp_ckpt512': dict(chunk=512, amp=True, ckpt=True)}
result, ref = {}, None
for name, kw in variants.items():
    times = []
    try:
        for rep in range(3):
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            loss, g = run(**kw)
            torch.cuda.synchronize(); times.append(time.perf_counter() - t)
        if ref is None:
            ref = g
        rel = float((g - ref).norm() / ref.norm())
        result[name] = {'s': [round(x, 3) for x in times], 'peak_mb': torch.cuda.max_memory_allocated() / 2**20,
                        'nats_per_byte': loss, 'grad_rel_diff_vs_base128': rel}
    except Exception as exc:  # record and continue (e.g. out of memory)
        result[name] = {'error': repr(exc)[:300]}
        torch.cuda.empty_cache()
    print(name, result[name], flush=True)
(out / 'result.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
