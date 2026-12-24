"""T0: where does a tick's time go? (spec 22.19, three-review verdict 12-22: time before building).

Same body configuration as P5 (inherited trunk, ways, chain credit, k=1, max_output=48) plus
silence, on the pinned A2 world, for a short life. Every body method of interest is wrapped by a
CUDA-synchronised timer (inclusive times; nested calls are also counted under their parent).
Writes runs/t0/timing.json and a per-tick runs/t0/ticks.jsonl. Budget: <= 40 ticks, <= 15 min GPU,
only writes under runs/t0. Behaviour is unchanged: wrappers only time and count.
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mengli_n.body import MengLiN  # noqa: E402
from mengli_n.a2_life import live  # noqa: E402

out = ROOT / 'runs' / 't0'
out.mkdir(parents=True, exist_ok=True)
ticks = int(sys.argv[1]) if len(sys.argv) > 1 else 30

total = defaultdict(float)
calls = defaultdict(int)
per_tick = defaultdict(float)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def wrap(obj, name, label=None):
    fn = getattr(obj, name)
    label = label or name

    def timed(*a, **k):
        sync(); t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            sync(); dt = time.perf_counter() - t
            total[label] += dt; calls[label] += 1; per_tick[label] += dt
    setattr(obj, name, timed)


body = MengLiN(seed=7, ways=True, credit=True, k=1, max_output=48, silence=True)
for name in ('_learn', '_settle', '_choose', '_speak', '_feature', '_score_act', '_hear', '_replay_logp', 'step'):
    wrap(body, name)
wrap(body.ways, 'observe', 'ways.observe')
wrap(body.ways, 'propose', 'ways.propose')
wrap(body.opt, 'step', 'opt.step')

# body.predict split by whether gradients are on (learning vs. hearing/speaking/rating)
predict = body.body.predict


def timed_predict(ids, state, prior):
    label = 'predict.grad' if torch.is_grad_enabled() else 'predict.nograd'
    sync(); t = time.perf_counter()
    try:
        return predict(ids, state, prior)
    finally:
        sync(); dt = time.perf_counter() - t
        total[label] += dt; calls[label] += 1; per_tick[label] += dt
        total[label + '.bytes'] += ids.shape[1]


body.body.predict = timed_predict

# backward of the world-byte loss: time Tensor.backward globally
backward = torch.Tensor.backward


def timed_backward(self, *a, **k):
    sync(); t = time.perf_counter()
    try:
        return backward(self, *a, **k)
    finally:
        sync(); dt = time.perf_counter() - t
        total['backward'] += dt; calls['backward'] += 1; per_tick['backward'] += dt


torch.Tensor.backward = timed_backward

log = (out / 'ticks.jsonl').open('w', encoding='utf-8')


def on_tick(t, obs, raw, act, wall):
    row = {'tick': t, 'wall_s': wall, 'obs_bytes': len(obs), 'act_bytes': len(act or b''),
           'source': body.chosen_from[-1]['source'] if body.chosen_from else None,
           'parts': {k: round(v, 4) for k, v in per_tick.items()}}
    log.write(json.dumps(row, ensure_ascii=False) + '\n'); log.flush()
    per_tick.clear()


torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
summary = live(body, out / 'world', ticks=ticks, seed=7, log_every=10, on_tick=on_tick)
wall = time.perf_counter() - t0
report = {'ticks': ticks, 'wall_s': wall, 'per_tick_s': wall / ticks,
          'peak_gpu_mb': torch.cuda.max_memory_allocated() / 2**20,
          'total_s': {k: round(v, 3) for k, v in sorted(total.items(), key=lambda kv: -kv[1])},
          'calls': dict(calls), 'device': torch.cuda.get_device_name(0)}
(out / 'timing.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
print(json.dumps(report, ensure_ascii=False, indent=1))
