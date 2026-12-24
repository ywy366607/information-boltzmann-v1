"""Notes in the body (spec 22.19 with the three-review verdict 12-22), GPU contract level:
inherited slots masked; the field's encoder trains; segments come free with learning; a hold
changes the field from the record and clears that slot's working coordinate; a replayed issue
reads the field as it was then; settlement measures gain once and feeds the value readout; a
restore replays the life bit for bit, notes included."""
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

PAGE = 'The little dog ran to the gate and waited for the boy. Then the rain came down. '


def obs(t):
    return (f'[{t}] ' + PAGE * 14)[:1100].encode()


def force_hold(body, seg_index=0):
    """Take the first hold offer as if her value had chosen it (the contract, not the choice)."""
    body.notes.offer_segments(body._now(), body._segments)
    cands = [c for c in body.notes.propose(body._now(), None) if c['op'] == 'hold']
    if not cands:  # make one segment holdable whatever its surprise
        seg = dict(body._segments[seg_index]); seg['tick'] = body._now()
        cands = [{'kind': 'note', 'op': 'hold', 'bytes': b'x', 'segment': seg, 'action': None,
                  'definition': ('note.hold', 1)}]
    done = body.notes.execute(body._now(), cands[0])
    body._apply_notes(done['changed'])
    return done


def test_notes_in_the_body(tmp_path):
    body = MengLiN(seed=5, ways=True, credit=True, notes=True, max_output=16)
    f = body.body.coevolution
    assert int(f.valid.sum()) == 0  # inherited 16351 slots masked
    enc = list(body.body._coev_owner().encoder.parameters())
    assert all(any(p is q for q in body.params) for p in enc)
    w0 = enc[0].detach().clone()

    body.step(obs(0))
    assert len(body._segments) == 3 and all(s['successor'].shape == (256,) for s in body._segments)
    assert torch.equal(w0, enc[0].detach())  # no live slot: the field is not read, the encoder gets nothing
    body.step(obs(1))
    issued_before = dict(body.changes[max(body.changes)])

    # a hold writes the field from the record and clears that slot's working coordinate
    done = force_hold(body)
    slot = done['changed'][0]
    assert bool(f.valid[slot]) and int(f.valid.sum()) == 1
    phys = body.body.base.layers[0].state_size
    work = body.state[..., phys:].view(body.state.shape[0], body.state.shape[1], f.slots, f.rank)
    assert float(work[:, :, slot].abs().sum()) == 0.

    # a replayed issue reads the field as it was when issued (no slot then); only her own sampled
    # bytes keep what a replay needs (body review 12-25), the rest keep just the feature
    if issued_before['source'] == 'speech' and issued_before['out']:
        assert issued_before['field'] is not None and int(issued_before['field']['valid'].sum()) == 0
        with torch.no_grad():
            again = float(body._replay_logp(issued_before))
        assert abs(again - issued_before['logp']) < 1e-3 * max(1., abs(issued_before['logp']))
    else:
        assert 'field' not in issued_before and 'issue' not in issued_before
    assert int(f.valid.sum()) == 1  # and the current field is back

    # settlement after the horizon: once, gain recorded, value target queued then consumed
    note = body.notes.records[done['note']]
    note['settle_at'] = [body._now() + 1]
    body.step(obs(2)); body.step(obs(3))
    assert not torch.equal(w0, enc[0].detach())  # with a live slot the encoder learns through the field
    assert note['gain'] is not None
    assert sum(1 for h in body.notes.history if h['op'] == 'settle') == 1
    assert body._note_values == []

    # offers made in a real choice: every segment holdable (a test version of the definition)
    from mengli_n.notes import NOTE_HOLD_V1
    body.ways.define('note.hold', NOTE_HOLD_V1.replace('0.25', '-100.0'), {'author': 'engineer', 'test': True})
    body.step(obs(4))
    assert 'note' in body.chosen_from[-1]['sources']

    # restore replays bit for bit, notes included
    body.save(str(tmp_path / 'a.pt.gz'))
    a = [body.step(obs(t))[0] for t in (5, 6)]
    da = body.state_digest()
    other = MengLiN(seed=5, ways=True, credit=True, notes=True, max_output=16)
    other.restore(str(tmp_path / 'a.pt.gz'))
    b = [other.step(obs(t))[0] for t in (5, 6)]
    assert a == b and other.state_digest() == da
    assert other.notes.slot_of == body.notes.slot_of
