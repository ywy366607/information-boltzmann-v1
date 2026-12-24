"""R-004/R-016 (platform spec 12-25), CPU only, no trunk: every incremental index equals the full
refold it replaces, at every step of a random history, and is rebuilt identically after a save and
load; the read-back index folds the effective history (an abandoned segment is not read); the
state digest is canonical and refuses objects it cannot put in a canonical form."""
import hashlib
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mengli_n.a2_life import Services  # noqa: E402
from mengli_n.body import _canon  # noqa: E402
from mengli_n.notes import Notes  # noqa: E402
from mengli_n.ways import Ways  # noqa: E402
from mengli_n.address import Index  # noqa: E402
from scripts.exam.ledger import Ledger  # noqa: E402

W = 8


def old_due(n, now):
    return [r for r in n.records.values() if r['slot'] is not None and r['settle_at'] and now >= r['settle_at'][0]]


def old_pending(n):
    return {t for r in n.records.values() if r['slot'] is not None and r['settle_at'] for t in r['credit_ticks']}


def seg(rng, tick):
    v = lambda: torch.tensor([rng.random() for _ in range(W)])  # noqa: E731
    return {'tick': tick, 'offset': rng.randrange(4096), 'length': 64, 'surprise': rng.random(),
            'source': v(), 'successor': v(), 'long': v(), 'action': None}


def test_live_note_index_equals_full_scan_through_a_random_history():
    rng = random.Random(20261225)
    n = Notes(Ways(), slots=4, width=W, index=Index(W))
    for now in range(400):
        n.now = now
        live = [nid for nid in n.slot_of if nid is not None]
        r = rng.random()
        if r < 0.45:
            n.execute(now, {'op': 'hold', 'segment': seg(rng, now), 'action': None, 'definition': ('note.hold', 1)})
        elif r < 0.6 and len(live) >= 2:
            a, b = rng.sample(live, 2)
            n.execute(now, {'op': 'merge', 'pair': (a, b), 'definition': ('note.merge', 1)})
        for rec in n.due(now):
            if rng.random() < 0.7:
                n.settle(rec['id'], rng.random(), rng.random(), 64)
        assert [r['id'] for r in n.due(now)] == [r['id'] for r in old_due(n, now)]
        assert n.pending_ticks() == old_pending(n)
    assert len(n.records) > 4 * n.slots  # retired records accumulated: the scan would have grown


def old_keep(w):
    return set(w.issued.values()) | {u['issued_tick'] for u in w.uses if u.get('kind') == 'reopen'}


def test_ways_indexes_equal_full_scan_and_survive_save_and_load():
    rng = random.Random(7)
    w = Ways()
    for t in range(300):
        if rng.random() < 0.5:  # a confirmed issue, sometimes re-confirming an older action id
            w._issue(f'a2/A{rng.randrange(120)}', t)
        if rng.random() < 0.2:
            kind = rng.choice(['reopen', 'act'])
            if kind != 'act':
                w._recall_ticks.add(t)
            w.uses.append({'use_id': len(w.uses), 'kind': kind, 'issued_tick': t, 'status': 'opened',
                           'bytes': b'x', 'continuation': None, 'next': None})
        ref = old_keep(w)
        assert all(w.keeps(x) == (x in ref) for x in range(-1, t + 2))
    w2 = Ways()
    w2.load(w.state())
    assert w2._issued_ticks == w._issued_ticks and w2._recall_ticks == w._recall_ticks and w2._cont == w._cont


def test_continuing_uses_index_skips_uses_handed_on_or_revoked():
    w = Ways()
    for i in range(5):
        w.uses.append({'use_id': i, 'status': 'continues' if i % 2 == 0 else 'done'})
    w._reindex()
    assert w._cont == {0, 2, 4}
    w.uses[2]['status'] = 'handed_on'
    w.lines, w.recalled = [], []
    w._render_cont = lambda cont: None
    w.uses[0]['next'] = w.uses[4]['next'] = None
    w.propose([], fresh=False)
    assert w._cont == {0, 4}


class _Membrane:
    def __init__(self, ledger):
        self.ledger = ledger


def ref_read(ledger, kind, tick):
    return next((r for r in reversed(list(ledger.effective())) if r.kind == kind and r.tick == tick), None)


def test_read_back_index_folds_the_effective_history(tmp_path):
    led = Ledger(tmp_path / 'ledger')
    svc = Services(_Membrane(led))
    for t in range(30):
        led.append('action', t, {'blob': f'a{t}'})
        if t % 3 == 0:
            led.append('internal', t, {'blob': f'i{t}'})
        for k in ('action', 'internal'):
            for q in range(t + 1):
                got, ref = svc._fold().get((k, q)), ref_read(led, k, q)
                assert (got is None and ref is None) or got.seq == ref.seq
    first_abandoned = led.records[-1].seq + 1
    led.append('action', 30, {'blob': 'lost'})  # a segment later abandoned by a resume
    svc._fold()
    led.append('resume', 31, {'abandon_from': first_abandoned})
    assert svc._fold().get(('action', 30)) is None and ref_read(led, 'action', 30) is None
    led.close()


def digest(x):
    h = hashlib.sha256()
    _canon(x, h)
    return h.hexdigest()


def test_canonical_digest():
    a = {'b': {1, 2, 3}, 'a': [torch.arange(4), b'xy', (1, 2.5, None)]}
    b = {'a': [torch.arange(4), b'xy', (1, 2.5, None)], 'b': {3, 2, 1}}
    assert digest(a) == digest(b)
    assert digest(a) != digest({**a, 'a': [torch.arange(4).float(), b'xy', (1, 2.5, None)]})  # dtype counts
    with pytest.raises(TypeError):
        digest({'x': object()})


def test_a_definition_that_raises_is_a_failed_candidate_not_the_end_of_her_life():
    """R-021: a missing name inside a definition used to raise LanguageError out of the tick."""
    from mengli_n.ways import lifecore
    ex, lang, _ = lifecore()
    w = Ways()
    term = lang.compile_form(lang.parse('(fn (x) (head "form"))')[0])
    res = w._eval(term, [1])
    assert res.status == ex.OutcomeStatus.PARTIAL_FAILURE and w.cost['eval_errors'] == 1
    n = Notes(w, slots=2, width=W, index=Index(W))
    w.define('note.release', '(fn (x) (head "form"))', {'author': 'test'})
    assert n._call('note.release', {'slots': []}) is None and n.cost['failed_evals'] == 1
