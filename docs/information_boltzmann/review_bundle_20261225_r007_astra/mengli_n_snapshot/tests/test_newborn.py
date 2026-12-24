"""Newborn-arm source independence (Astra 12-25): with the same configuration and seed, changing
everything the donor learned leaves the newborn's initial state, outputs and one update unchanged;
its encoder sits on the body's device; save/restore never reaches back into the donor."""
import gc
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
torch.use_deterministic_algorithms(True)

import mengli_n.body as nb  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs the GPU trunk')

OBS = [b'Good morning. The cup is on the table.\n', b'page one of the book. ' * 30, b'Where is the cup?\n']


def _life(tmp_path, tag, perturb):
    lm_module = nb._loader()
    original = lm_module.load_minimal_lm
    donor = {}

    def load(*a, **kw):
        lm, extra = original(*a, **kw)
        if perturb:  # a different donor: every learned tensor moved, same shapes and configuration
            g = torch.Generator(device='cpu').manual_seed(99)
            with torch.no_grad():
                for t in [*lm.body.parameters(), *lm.body.buffers(), *lm.encoder.parameters()]:
                    if t.is_floating_point():
                        t.add_(torch.randn(t.shape, generator=g).to(t.device))
        donor['body'] = {k: v.detach().cpu().clone() for k, v in lm.body.state_dict().items()}
        return lm, extra

    lm_module.load_minimal_lm = load
    try:
        body = nb.MengLiN(seed=3, fresh=True)
    finally:
        lm_module.load_minimal_lm = original
    enc = body.body._coev_owner_strong.encoder
    assert enc.weight.device.type == body.device.type
    first = body.state_digest()
    path = tmp_path / f'{tag}.pt.gz'
    body.save(str(path))
    outs = [body.step(o)[0] for o in OBS]
    after = body.state_digest()
    body.restore(str(path))
    assert [body.step(o)[0] for o in OBS] == outs and body.state_digest() == after
    mine = body.body.state_dict()
    same = [k for k, v in donor['body'].items()
            if k in mine and v.is_floating_point() and v.numel() > 1 and torch.equal(v, mine[k].cpu())]
    del body
    gc.collect(); torch.cuda.empty_cache()
    return first, outs, after, same


def test_newborn_does_not_depend_on_what_the_donor_learned(tmp_path):
    a = _life(tmp_path, 'a', perturb=False)
    b = _life(tmp_path, 'b', perturb=True)
    assert a[0] == b[0], 'initial state differs with the donor'
    assert a[1] == b[1], 'outputs differ with the donor'
    assert a[2] == b[2], 'one-step update differs with the donor'
    assert a[3] == [] and b[3] == [], f'learned tensors copied from the donor: {a[3][:5]}'
