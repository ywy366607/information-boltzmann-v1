"""CPU read-path diagnostic only; expires after this review. No archive or body loaded.
Tests the pinned field directly, independent of D1, choice and delayed credit.
Two identical slots vs one: isolate reset, softmax mass, and weight-dependent write.
12 seeds, one thread, <60 s, <1.5 GB, stdout only. Run python -B merge_read.py.
"""
import math
import statistics
import sys
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, 'E:/mengli-runs/oldbody_inventory_20261224/src_c6acc16b')
from scripts.ib_local.gated_deltanet import GatedDeltaNetLayer
from scripts.ib_local.past_present_coevolution import PastPresentField


@torch.no_grad()
def probe(seed, slots):
    torch.manual_seed(seed)
    field = PastPresentField(32, 16, slots, 8)
    layer = GatedDeltaNetLayer(32, 4, recurrence='decay_then_delta', mlp_hidden=64)
    owner = SimpleNamespace(encoder=nn.Linear(32, 16), memory=None)
    field.anchors.normal_()
    field.anchors[:, 1] = field.anchors[:, 0]
    field.valid.fill_(True)
    hidden = torch.randn(1, 32, 32)

    def read(x, previous, merge=False, reset=False, mass=False):
        field.valid[1] = not merge
        field.preference[0] = math.log(2) if mass else 0.
        prev = previous.clone()
        if reset:
            prev[:, :2] = 0.
        values, keys, bias = field.prepare(owner, 1, x.size(1))
        out, work, _ = field.exchange(layer, x, values, prev.flatten(1), keys, bias)
        return out - x, work[:, -1]

    _, warm = read(hidden[:, :16], torch.zeros(1, slots, 8))
    x = hidden[:, 16:]
    base, _ = read(x, warm)
    def change(**kwargs):
        diff = read(x, warm, **kwargs)[0] - base
        return float(diff.norm() / base.norm())

    result = dict(reset_only=change(reset=True), count_only=change(merge=True),
                  actual=change(merge=True, reset=True), mass=change(merge=True, mass=True),
                  mass_reset=change(merge=True, mass=True, reset=True))
    # Negative control: remove the current hidden -> workspace write in BOTH branches.
    layer.v_proj.weight.zero_()
    base, _ = read(x, warm)
    result['mass_no_write'] = change(merge=True, mass=True)
    return result


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    for slots in (2, 8, 32):
        rows = [probe(seed, slots) for seed in range(12)]
        for arm in rows[0]:
            vals = [row[arm] for row in rows]
            print(slots, arm, 'min/median/mean/max', *[f'{v:.5g}' for v in
                  (min(vals), statistics.median(vals), statistics.mean(vals), max(vals))])
