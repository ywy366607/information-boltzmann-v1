"""The fused Gated DeltaNet recurrence equals the original per-position loop (GPU): outputs, next
state, diagnostics and every gradient (input, parameters, incoming state), with and without the
content budget binding, for lengths 1, 7 and 300."""
import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA and Triton')


def layer_cls():
    from mengli_n.ways import OLD_TREE
    if str(OLD_TREE) not in sys.path:
        sys.path.insert(0, str(OLD_TREE))
    from scripts.ib_local.gated_deltanet import GatedDeltaNetLayer
    return GatedDeltaNetLayer


def run(layer, x, state):
    x = x.clone().requires_grad_(True)
    state = state.clone().requires_grad_(True)
    out, nxt, diag = layer(x, state)
    loss = out.square().sum() + 0.3 * nxt.square().sum()
    loss.backward()
    grads = {n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None}
    return out.detach(), nxt.detach(), diag, x.grad, state.grad, grads


@pytest.mark.parametrize('T,scale', [(1, 1.0), (7, 1.0), (300, 1.0), (300, 30.0)])
def test_fused_equals_loop(T, scale):
    from mengli_n import fast_gdn
    cls = layer_cls()
    torch.manual_seed(T)
    ref = cls(d=256, heads=8, recurrence='decay_then_delta', mlp_hidden=768, conv_kernel=4,
              content_budget=32.0, decay_init='log_timescale').cuda()
    if scale > 1:  # large values so the content budget binds (inputs are RMS-normalised)
        with torch.no_grad():
            ref.v_proj.weight.mul_(scale)
    fused = copy.deepcopy(ref)
    x = torch.randn(1, T, 256, device='cuda')
    state = torch.randn(1, ref.state_size, device='cuda') * 0.1
    fast_gdn.uninstall()
    a = run(ref, x, state)
    fast_gdn.install(cls)
    try:
        b = run(fused, x, state)
    finally:
        fast_gdn.uninstall()
    def close(u, w, tol=2e-4):
        return float((u - w).abs().max()) <= tol * max(1.0, float(w.abs().max()))
    assert close(b[0], a[0]) and close(b[1], a[1])
    for key in ('error_norm', 'state_norm', 'budget_correction_rms', 'content_mass_max'):
        assert close(b[2][key], a[2][key]), key
    assert close(b[3], a[3]) and close(b[4], a[4])
    for n in a[5]:
        assert close(b[5][n], a[5][n], 1e-3), n
    if scale > 1:  # the budget actually bound somewhere
        assert float(a[2]['budget_correction_rms']) > 0


def test_one_byte_decode_step_equals_loop():
    """No-grad one-byte decoding through the fused step equals the original layer (30 bytes)."""
    from mengli_n import fast_gdn
    cls = layer_cls()
    torch.manual_seed(5)
    layer = cls(d=256, heads=8, recurrence='decay_then_delta', mlp_hidden=768, conv_kernel=4,
                content_budget=32.0, decay_init='log_timescale').cuda()
    with torch.no_grad():
        layer.v_proj.weight.mul_(20.)  # let the budget bind sometimes
    xs = torch.randn(30, 1, 1, 256, device='cuda')
    state0 = torch.randn(1, layer.state_size, device='cuda') * 0.1

    def roll():
        st, outs = state0.clone(), []
        with torch.no_grad():
            for x in xs:
                y, st, _ = layer(x, st)
                outs.append(y)
        return torch.cat(outs), st

    fast_gdn.uninstall()
    ref = roll()
    fast_gdn.install(cls)
    try:
        got = roll()
    finally:
        fast_gdn.uninstall()
    for a, b in zip(got, ref):
        assert float((a - b).abs().max()) <= 2e-4 * max(1.0, float(b.abs().max()))
