"""Contract tests for notes (spec 22.19 with the three-review verdict 12-22), CPU only, no trunk:
seed definitions are versioned Lifecore, hold offers by surprise, release by gain through the
definition, merge by consequences (not by source), records are the only source of the tensors,
settlement timing, and persistence."""
import io
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mengli_n.notes import NOTE_HOLD_V1, Notes  # noqa: E402
from mengli_n.ways import Ways  # noqa: E402
from mengli_n.address import Index  # noqa: E402

W = 8


def vec(*xs):
    v = torch.zeros(W)
    v[:len(xs)] = torch.tensor(xs, dtype=torch.float)
    return v


def seg(offset, surprise, source=(1,), succ=(0, 1), long=(0, 0, 1)):
    return {'offset': offset, 'length': 512, 'surprise': surprise,
            'source': vec(*source), 'successor': vec(*succ), 'long': vec(*long)}


def hold(n, tick, segment, action=None):
    filler = dict(segment, offset=segment['offset'] + 4096, surprise=0.0)  # relative seed: needs a calmer neighbour
    n.offer_segments(tick, [segment, filler])
    offers = [c for c in n.propose(tick, action) if c['op'] == 'hold']
    assert offers, 'expected a hold offer'
    return n.execute(tick, offers[0])


def test_seeds_are_versioned_definitions_and_hold_offers_by_surprise():
    w = Ways()
    n = Notes(w, slots=4, width=W, index=Index(W))
    assert w.head('note.hold') == 1 and w.defs['note.hold'][0]['origin']['author'] == 'engineer'
    n.offer_segments(5, [seg(0, 1.0), seg(512, 3.5), seg(1024, 2.5), seg(1536, 4.0)])
    offers = [c for c in n.propose(5, None) if c['op'] == 'hold']
    got = sorted(c['segment']['offset'] for c in offers)
    assert got == [512, 1536]  # 0.25 nats/byte above the tick's mean (2.75); at most two
    assert offers[0]['bytes'].decode('utf-8').startswith('→我：记住 拍=5 偏移=')
    # a new version of the definition changes later offers only (no silent knob)
    w.define('note.hold', NOTE_HOLD_V1.replace('0.25', '0.1'), {'author': 'engineer', 'test': True})
    n.offer_segments(6, [seg(0, 3.5), seg(512, 4.0)])
    assert [c['segment']['offset'] for c in n.propose(6, None) if c['op'] == 'hold'] == [512]


def test_hold_writes_a_record_with_a_membrane_address_and_tensors_come_from_records_only():
    n = Notes(Ways(), slots=3, width=W, index=Index(W))
    out = hold(n, 7, seg(512, 3.0))
    rec = n.records[out['note']]
    assert rec['members'] == [(7, 512, 512, 'obs')] and rec['slot'] == out['changed'][0]
    t = n.tensors('cpu')
    assert t['valid'].tolist() == [True, False, False]
    assert torch.equal(t['anchors'][2, 0], vec(0, 1))  # successor anchor in row 2
    assert t['versions'][0] == 1 and t['versions'][1] == -1


def test_release_through_the_definition_picks_the_lowest_gain():
    n = Notes(Ways(), slots=2, width=W, index=Index(W))
    a = hold(n, 1, seg(0, 3.0))['note']
    b = hold(n, 2, seg(512, 3.0))['note']
    n.now = 20
    n.settle(a, 5.0, 0.0, 256)
    n.settle(b, -1.0, 0.0, 256)
    c = hold(n, 21, seg(1024, 3.0))
    assert n.records[b]['slot'] is None and n.records[a]['slot'] is not None
    assert c['changed'] == [1]
    assert any(h['op'] == 'release' and h['note'] == b for h in n.history)


def test_merge_follows_consequences_not_source():
    n = Notes(Ways(), slots=4, width=W, index=Index(W))
    # same consequences, different sources -> offered
    hold(n, 1, seg(0, 3.0, source=(1,)))
    hold(n, 2, seg(512, 3.0, source=(0, 0, 0, 1)))
    merges = [c for c in n.propose(3, None) if c['op'] == 'merge']
    assert len(merges) == 1
    m = Notes(Ways(), slots=4, width=W, index=Index(W))
    # same source, different successor -> not offered (bisimulation, not deduplication)
    hold(m, 1, seg(0, 3.0, source=(1,), succ=(0, 1)))
    hold(m, 2, seg(512, 3.0, source=(1,), succ=(0, 0, 0, 0, 1)))
    assert not [c for c in m.propose(3, None) if c['op'] == 'merge']


def test_merge_keeps_member_addresses_and_frees_a_slot():
    n = Notes(Ways(), slots=4, width=W, index=Index(W))
    a = hold(n, 1, seg(0, 3.0, source=(1,)))['note']
    b = hold(n, 2, seg(512, 3.0, source=(0, 0, 1)))['note']
    cand = [c for c in n.propose(3, None) if c['op'] == 'merge'][0]
    out = n.execute(3, cand)
    rec = n.records[out['note']]
    assert rec['parents'] == [a, b] and rec['origin'] == 'merge'
    assert sorted(rec['members']) == [(1, 0, 512, 'obs'), (2, 512, 512, 'obs')]
    assert int(n.tensors('cpu')['valid'].sum()) == 1 and len(out['changed']) == 2


def test_settlement_follows_the_notes_own_definition_and_nets_out_the_control():
    w = Ways()
    n = Notes(w, slots=2, width=W, index=Index(W))
    a = hold(n, 10, seg(0, 3.0))['note']
    rec = n.records[a]
    assert rec['settle_at'] == [18, 42, 138] and rec['rate'] == 0.01 and rec['probe'] == 256
    assert not n.due(17) and [r['id'] for r in n.due(18)] == [a]
    n.now = 18
    assert n.settle(a, 0.5, 0.2, 256) == 0.5 - 0.2
    assert not n.due(30) and [r['id'] for r in n.due(42)] == [a] and n.pending_ticks() == {10}
    # a new version of note.settle changes later notes only
    w.define('note.settle', '(fn (x) (record "at" (list 4) "rate" 0.5 "probe" 128))', {'author': 'engineer', 'test': True})
    b = hold(n, 20, seg(512, 3.0))['note']
    assert n.records[b]['settle_at'] == [24] and n.records[a]['settle_at'] == [42, 138]


def test_a_merge_passes_unmeasured_parents_choices_on_and_retired_notes_drop_features():
    n = Notes(Ways(), slots=4, width=W, index=Index(W))
    a = hold(n, 1, seg(0, 3.0, source=(1,)))['note']
    b = hold(n, 2, seg(512, 3.0, source=(0, 0, 1)))['note']
    out = n.execute(3, [c for c in n.propose(3, None) if c['op'] == 'merge'][0])
    child = n.records[out['note']]
    assert child['credit_ticks'] == [3, 1, 2]
    assert n.records[a]['anchors'] is None and n.records[b]['anchors'] is None
    assert n.pending_ticks() == {1, 2, 3}


def test_state_survives_a_save_and_load():
    w = Ways()
    n = Notes(w, slots=2, width=W, index=Index(W))
    hold(n, 1, seg(0, 3.0))
    buf = io.BytesIO()
    torch.save(n.state(), buf)
    m = Notes(w, slots=2, width=W, index=Index(W))
    m.load(torch.load(io.BytesIO(buf.getvalue()), weights_only=False))
    assert torch.equal(m.tensors('cpu')['anchors'], n.tensors('cpu')['anchors'])
    assert m.slot_of == n.slot_of and m.next_id == n.next_id


def test_an_unsettled_note_is_not_scored_zero_and_its_lost_measurements_are_censored():
    """R-029: release gets a settled flag, not 0 for 'pending'. Old seed: a positive measured note
    (gain 5 > 0) outlived an unmeasured one; now the unmeasured one is kept until measured."""
    n = Notes(Ways(), slots=2, width=W, index=Index(W))
    a = hold(n, 1, seg(0, 3.0))['note']
    b = hold(n, 2, seg(512, 3.0))['note']
    n.now = 9
    n.settle(a, 5.0, 0.0, 256)  # a is measured and good; b is still waiting
    hold(n, 10, seg(1024, 3.0))
    assert n.records[a]['slot'] is None and n.records[b]['slot'] is not None
    assert 'censored' in n.records[a] and n.records[a]['censored']['missing'] == 2
    assert n.records[a]['censored']['observed_range'] == (5.0, 5.0) and n.cost['censored'] == 2
    assert 'censored' not in n.records[b]


def test_with_nothing_measured_the_oldest_note_goes():
    n = Notes(Ways(), slots=2, width=W, index=Index(W))
    a = hold(n, 1, seg(0, 3.0))['note']
    b = hold(n, 2, seg(512, 3.0))['note']
    hold(n, 3, seg(1024, 3.0))
    assert n.records[a]['slot'] is None and n.records[b]['slot'] is not None
    assert n.records[a]['censored']['observed_range'] is None  # nothing measured yet: no range to give


def test_a_fully_settled_note_goes_before_a_partly_measured_one():
    """R-029 (body review 12-25): releasing a partly measured note censors its late measurements,
    the only ones past the 81-tick horizon, so a fully settled note goes first even if better."""
    n = Notes(Ways(), slots=2, width=W, index=Index(W))
    a = hold(n, 1, seg(0, 3.0))['note']
    b = hold(n, 2, seg(512, 3.0))['note']
    for _ in range(3):
        n.settle(a, 5.0, 0.0, 256)
    n.settle(b, -1.0, 0.0, 256)
    hold(n, 200, seg(1024, 3.0))
    assert n.records[a]['slot'] is None and 'censored' not in n.records[a]
    assert n.records[b]['slot'] is not None


def test_a_merged_parents_pending_measurements_are_censored_and_its_choices_paid_only_as_proxy():
    # fix 12-25 (metabolism line): an unmeasured parent's own measurements were silently dropped
    n = Notes(Ways(), slots=4, width=W, index=Index(W))
    a = hold(n, 1, seg(0, 3.0, source=(1,)))['note']
    b = hold(n, 2, seg(512, 3.0, source=(0, 0, 1)))['note']
    missing = len(n.records[a]['settle_at'])
    out = n.execute(3, [c for c in n.propose(3, None) if c['op'] == 'merge'][0])
    child = n.records[out['note']]
    for p in (a, b):
        cen = n.records[p]['censored']
        assert cen['proxy_to'] == child['id'] and cen['missing'] >= 1
    assert n.records[a]['censored']['missing'] == missing
    assert child['inherited_ticks'] == [1, 2]
