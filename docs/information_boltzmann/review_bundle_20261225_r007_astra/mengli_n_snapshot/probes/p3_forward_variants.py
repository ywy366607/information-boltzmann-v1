"""P3: which parts of the old body's forward carry its language? (spine estimate, 12-25)

MengLi-N runs only TableGDN.predict. The old body ran predict_observed: the experience-memory
read hook at the table layer, question and expression-budget conditioning, and phase-space
modulation, with S/P momentum moving the state quietly before each decision. Held-out NLL on the
same 16 KiB (LAMBADA validation prefix), no learning, one streaming H-Net state per variant:
  V1 trunk only            engine.model.body.predict           (what MengLi-N runs)
  V2 full observed forward engine.model.predict_observed
  V3 V2 + quiet S/P motion quiet_packed once per 1600 bytes (one decision boundary per tick)
"""
import importlib.util
import json
import sys
from pathlib import Path

sys.argv = [sys.argv[0], '--src', 'E:/mengli-runs/oldbody_exam_20261224/k1-claude-dev', '--deterministic'] + sys.argv[1:]
spec = importlib.util.spec_from_file_location(
    'calib_ticks', 'D:/information-boltzmann-v1/experiments/20261224-oldbody-calib/calib_ticks.py')
calib = importlib.util.module_from_spec(spec)
sys.modules['calib_ticks'] = calib
spec.loader.exec_module(calib)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, 'E:/mengli-runs/mengli_n/probes')
from val import validation_bytes  # noqa: E402

out = Path('E:/mengli-runs/mengli_n/runs/p3')
work, temp = out / 'work', out / 'tmp'
for d in (work, temp):
    d.mkdir(parents=True, exist_ok=True)
ctx = calib.setup(calib.ROOT / 'source_16351' / 'body' / 'last.pt.gz', work, temp)
engine = ctx['engine']
from scripts.ib_local.hnet_chunking import HNetStepState  # noqa: E402
from scripts.ib_local.navigation_live_witness import frozen_table_logp  # noqa: E402
from scripts.ib_local.bfss_gdn_capture import quiet_packed  # noqa: E402

data = validation_bytes()
raw = np.frombuffer(data, np.uint8)
ids = torch.as_tensor(raw[:-1].astype(np.int64), device=engine.device)[None]
target = torch.as_tensor(raw[1:].astype(np.int64), device=engine.device)
logp = torch.as_tensor(frozen_table_logp(engine.table, raw[:-1].copy()), device=engine.device)[None]
CHUNK, TICK = 128, 1600


def quiet(state, momenta):
    """The old body's own quiet-dynamics entry (head_coupling.quiet or quiet_packed, as configured),
    run on copies: the engine's recurrent state, momenta and _momentum_current are restored after."""
    saved = (engine.recurrent, getattr(engine, 'bfss_momenta', None), getattr(engine.model, '_momentum_current', None))
    engine.recurrent, engine.bfss_momenta = state, momenta
    try:
        calib_alif._step_quiet_physics(engine)
        return engine.recurrent, engine.bfss_momenta
    finally:
        engine.recurrent, engine.bfss_momenta = saved[0], saved[1]
        engine.model._momentum_current = saved[2]


def run(variant: str) -> float:
    """Slice the stream into 1600-byte ticks first, then 128-byte chunks inside each tick (Astra
    12-25: 1600 is not a multiple of 128, so a % TICK == 0 fired every 3200 bytes)."""
    st = HNetStepState()
    st.observation_length = 1 << 20
    body = engine.model.body
    body._hnet_step_state = st
    state = engine.recurrent.detach().clone()
    momenta = [p.clone() for p in getattr(engine, 'bfss_momenta', [])]
    model = engine.model
    q = getattr(model, '_question_context', None)
    model._question_context = None  # quiet reading only: no question held (limits the verdict)
    # Astra 12-25: the forward consumes model._momentum_current (MomentumBody.objective's capture
    # hook, bridge_state when _momentum_active), and the real engine writes the captured P back
    # after every step (MomentumEngine._advance). The branch keeps its own state and momenta in
    # step through the whole forward, and restores the engine's fields only when the branch ends.
    saved = {k: getattr(model, k, None) for k in ('_momentum_current', '_momentum_active', '_momentum_captured')}
    live = variant != 'V1' and bool(momenta)
    out, quiet_calls, p_writes = [], 0, 0
    try:
        if live:
            model._momentum_active = True
            model._momentum_current = momenta
        with torch.no_grad():
            for tick in range(0, ids.shape[1], TICK):
                if variant == 'V3' and getattr(engine, 'bfss_enabled', False):
                    state, momenta = quiet(state, momenta)
                    model._momentum_current = momenta
                    quiet_calls += 1
                for a in range(tick, min(tick + TICK, ids.shape[1]), CHUNK):
                    end = min(a + CHUNK, tick + TICK, ids.shape[1])
                    x, lp = ids[:, a:end], logp[:, a:end]
                    if variant == 'V1':
                        logits, state, _ = body.predict(x, state, lp)
                    else:
                        model._momentum_captured = None
                        item = model.predict_observed(x, state, lp)
                        logits, state = item[0], item[1]
                        captured = getattr(model, '_momentum_captured', None)
                        if live and captured is not None:
                            momenta = [c[0].detach() for c in captured]
                            model._momentum_current = momenta
                            p_writes += 1
                    out.append(logits[0].float())
    finally:
        model._question_context = q
        for k, v in saved.items():
            setattr(model, k, v)
        del body._hnet_step_state
    calls[variant] = {'quiet': quiet_calls, 'p_writes': p_writes}
    return float(F.cross_entropy(torch.cat(out), target))


calls = {}
calib_alif = ctx['alif']
res = {'bfss_enabled': bool(getattr(engine, 'bfss_enabled', False)),
       'model_class': type(engine.model).__name__, 'engine_class': type(engine).__name__}
for v in ('V1', 'V2', 'V3'):
    res[v] = run(v)
    print(v, round(res[v], 4), flush=True)
res['quiet_calls'] = calls
(out / 'p3.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
print(json.dumps(res))
