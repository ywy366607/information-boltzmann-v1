"""Can k candidates be generated as one batch? Check equivalence with single runs, and speed.

Teacher-forced: the same k byte strings are fed one byte at a time, alone (batch 1) and together
(batch k, streaming state expanded along the batch). Logits must match row by row.
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, 'E:/mengli-runs/mengli_n')
from mengli_n.body import MengLiN, STREAM_FIELDS  # noqa: E402

body = MengLiN(seed=1)
body._hear('【mother】Good morning. The cup is on the table. Where is the box?\n'.encode())
texts = [b'\xe2\x86\x92mother\xef\xbc\x9awhere is the box?\n', b'I see the cup on the table.\n',
         b'hello hello hello hello hello\n', b'\n']
n = max(len(t) for t in texts)
pad = [t + b'\n' * (n - len(t)) for t in texts]


def single(text):
    saved = body._branch()
    out = []
    with torch.no_grad():
        for i in range(len(text)):
            logits, body.state = body._run(text[i:i + 1])
            body.context.append(text[i])
            out.append(logits[-1].float())
    body._return(saved)
    return torch.stack(out)


def batched(rows):
    saved = body._branch()
    k = len(rows)
    state = body.state.repeat(1, k, 1)
    for f in STREAM_FIELDS:
        v = getattr(body.stream, f)
        if torch.is_tensor(v):
            setattr(body.stream, f, v.repeat(k, *([1] * (v.dim() - 1))))
    contexts = [bytearray(body.context) for _ in rows]
    out = []
    with torch.no_grad():
        for i in range(len(rows[0])):
            ids = torch.tensor([[c[-1]] for c in contexts], device=body.device)
            prior = torch.cat([body._prior_for(c) for c in contexts])
            logits, state, _ = body.body.predict(ids, state, prior)
            out.append(logits[:, -1].float())
            for c, r in zip(contexts, rows):
                c.append(r[i])
    body._return(saved)
    return torch.stack(out, 1)


def prior_for(context):
    stream = bytes(context[-body.reach:])
    logp = body.table_logp(body.table, np.frombuffer(stream, np.uint8).copy())[-1:]
    return torch.as_tensor(logp, device=body.device)[None]


body._prior_for = prior_for
torch.cuda.synchronize(); t = time.time()
ref = [single(p) for p in pad]
torch.cuda.synchronize(); t_single = time.time() - t
t = time.time()
got = batched(pad)
torch.cuda.synchronize(); t_batch = time.time() - t
for j, r in enumerate(ref):
    print('row', j, 'max |logit diff|', float((got[j] - r).abs().max()))
print(f'single total {t_single:.1f}s for {len(pad)}x{n} bytes; batched {t_batch:.1f}s')
