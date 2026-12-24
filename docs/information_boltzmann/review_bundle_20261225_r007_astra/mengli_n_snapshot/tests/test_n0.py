"""N0 acceptance (kernel spec 22.6): determinism, save/restore, her own bytes are never targets."""
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
torch.use_deterministic_algorithms(True)

from mengli_n.body import MengLiN  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs the GPU trunk')

OBS = [('【mother】Good morning. The cup is on the table.\n' * (1 + i % 3)).encode() + b'page %d ' % i * 20
       for i in range(12)]


@pytest.fixture(scope='module')
def body():
    return MengLiN(seed=7)


def test_life_is_deterministic_and_restores_bit_for_bit(body, tmp_path):
    start = tmp_path / 'start.pt.gz'
    body.save(str(start))
    first = [body.step(o)[0] for o in OBS[:6]]
    mid = tmp_path / 'mid.pt.gz'
    body.save(str(mid))
    first += [body.step(o)[0] for o in OBS[6:]]
    end_digest = body.state_digest()

    body.restore(str(start))
    again = [body.step(o)[0] for o in OBS]
    assert again == first
    assert body.state_digest() == end_digest

    body.restore(str(mid))
    resumed = [body.step(o)[0] for o in OBS[6:]]
    assert resumed == first[6:]
    assert body.state_digest() == end_digest


def test_her_own_bytes_advance_state_without_gradient(body):
    before = {k: v.detach().clone() for k, v in body.body.state_dict().items()}
    state = body.state.clone()
    for p in body.params:
        p.grad = None
    body._hear(b'I want the cup.\n')
    assert all(p.grad is None for p in body.params)
    assert all(torch.equal(v, before[k]) for k, v in body.body.state_dict().items())
    assert not torch.equal(body.state, state)


def test_probe_changes_nothing(body):
    digest = body.state_digest()
    scores = body.probe('【mother】Where is the cup?\n'.encode(), [b'table\n', b'zzzzz\n'])
    assert len(scores) == 2 and all(s < 0 for s in scores)
    assert body.state_digest() == digest
