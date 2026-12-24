"""N1 acceptance (kernel spec 22.6, 22.8 item 2): credit from received verdicts, paid once.
Since R-001 the facts are lines she observes (a task notice and its verdict), not obligation rows."""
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


class FakeWorld:
    def __init__(self):
        self.membrane_tick = 0
        self.lines: dict[int, str] = {}  # tick -> extra lines delivered at that tick


@pytest.fixture(scope='module')
def body():
    b = MengLiN(seed=5, credit=True, k=2, max_output=24)
    b.env = FakeWorld()
    return b


def live(body, ticks):
    for t in ticks:
        body.env.membrane_tick = t
        body.step(('【mother】tick %d. Where is the cup?\n' % t + body.env.lines.get(t, '')).encode())


def test_closed_obligation_pays_every_output_once_and_never_again(body, tmp_path):
    body.env.lines = {1: '【Ben】#t1 Bring the cup.\n', 6: '【Ben】Task t1 done.\n'}
    live(body, range(0, 6))
    assert sorted(body.changes) == list(range(6))  # silence and self-talk are recorded too
    before = [p.detach().clone() for p in body.params]
    live(body, [6])  # the verdict reaches her at 6: every output from being shown (1) to 5 is paid
    assert body.settled == {('t1', t) for t in range(1, 6)}
    assert float(body.value.weight.abs().sum()) > 0  # the value readout learned from the fact
    assert any(not torch.equal(p, q) for p, q in zip(body.params, before))
    path = tmp_path / 'after.pt.gz'
    body.save(str(path))
    live(body, [7, 8])
    assert len(body.settled) == 5  # the same fact is not paid again
    body.restore(str(path))
    live(body, [7, 8])
    assert len(body.settled) == 5  # nor after a restore


def test_a_second_fact_pays_only_its_own_window(body):
    body.env.lines = {9: '【Dana】#t2 Ask Gus.\n', 11: '【Dana】Task t2 expired.\n'}
    live(body, [9, 10, 11])
    assert {k for k in body.settled if k[0] == 't2'} == {('t2', t) for t in (9, 10)}


def test_replayed_logp_matches_issue_time_before_learning(body):
    entry = body.changes[max(body.changes)]
    with torch.no_grad():
        replay = float(body._replay_logp(entry))
    # parameters changed by at most one step since issue: the replay is close, not necessarily equal
    assert abs(replay - entry['logp']) < 0.5 * max(1., abs(entry['logp']))
