"""R-001 positive control (integrator review 12-25): in chain mode a verdict on a task she
delivered is settled on her proven chain, end to end through the body: settlement reading v1,
the membrane confirmation, ``ways.participants``, the payment marks. She has not yet produced a
legal delivery in a life (0 of 244 acts), so the test issues the one delivery for her; everything
after the issue is the real path."""
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

from mengli_n.body import MengLiN  # noqa: E402

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class Env:
    membrane_tick = 0


@pytest.fixture(scope='module')
def body():
    b = MengLiN(seed=3, small=True, device=DEVICE, ways=True, credit=True, k=1, max_output=24, notes=True)
    assert b.credit_mode == 'chain'
    b.env = Env()
    return b


def step(b, t, text):
    b.env.membrane_tick = t
    return b.step(text.encode())


def test_a_delivered_task_is_settled_on_her_proven_chain(body):
    step(body, 0, '【Ben】#t1 Bring the cup.\n')
    t0 = max(body.changes)
    body.received.issue(t0, '→Ben：#t1 cup'.encode())  # her delivery (issued for her, see docstring)
    step(body, 1, f'【界膜】签发 拍={t0} 行动号=a1\n')
    assert body.ways.keeps(t0)  # a confirmed issue is kept for its chain
    v0 = float(body.value(body.changes[t0]['feature'].to(body.device)))
    step(body, 2, '【Ben】Task t1 done.\n')
    assert ('t1', t0) in body.settled and 't1' not in body.unattributed
    v1 = float(body.value(body.changes[t0]['feature'].to(body.device)))
    assert v1 > v0 and abs(v1 - 1.0) < abs(v0 - 1.0)  # toward +1, without overshooting past it
    assert v1 <= 1.0 + 1e-6


def test_a_delivery_to_someone_else_is_not_her_settling_act(body):
    step(body, 3, '【Dana】#t2 Ask Gus.\n')
    t3 = max(body.changes)
    body.received.issue(t3, '→Gus：#t2 jar'.encode())
    step(body, 4, f'【界膜】签发 拍={t3} 行动号=a2\n')
    step(body, 5, '【Dana】Task t2 wrong.\n')
    assert ('t2', t3) not in body.settled
    assert body.unattributed['t2'] == 'her record has no act that settled it'
