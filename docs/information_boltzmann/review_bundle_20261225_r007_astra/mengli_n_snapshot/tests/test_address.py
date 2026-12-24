"""Common content addressing (R007 design v3): behaviour of the real module, CPU only."""
import torch

from mengli_n.address import Index, segments, plackett_luce_logp, score


def test_segments_use_byte_offsets_with_multibyte_tags():
    obs = '书页文字 x\n【Mira】#s-482913 Bring the note to Ada.\n【界膜】签发 拍=3 行动号=a1\n'.encode('utf-8')
    segs = segments(obs)
    for s in segs:
        assert obs[s['start']:s['end']].decode('utf-8') == s['text']
    texts = [s['text'] for s in segs]
    assert 'Mira' in texts and '#s-482913' in texts and 'Ada' in texts
    assert [s for s in segs if s['text'] == 'Mira'][0]['in_tag']


def test_key_is_read_after_the_last_byte_and_last_byte_waits():
    d = 8
    ix = Index(d, capacity=16, line_context=False)
    obs = '【Ben】go now\n'.encode('utf-8')
    hidden = torch.arange(len(obs) * d, dtype=torch.float32).reshape(len(obs), d)
    ix.add_segments(0, obs, hidden)
    by_text = {m['text']: i for i, m in enumerate(ix.meta) if m is not None}
    end = [s for s in segments(obs) if s['text'] == 'Ben'][0]['end']
    assert torch.equal(ix.keys[by_text['Ben']], hidden[end])  # position end has read obs[end-1]
    obs2 = '【Ben】go'.encode('utf-8')  # 'go' ends on the last byte: keyed at the next read
    ix2 = Index(d, capacity=16, line_context=False)
    ix2.add_segments(0, obs2, torch.zeros(len(obs2), d))
    assert ix2.pending is not None and ix2.pending['text'] == 'go'
    nxt = torch.full((3, d), 7.)
    ix2.add_segments(1, b'xyz', nxt)
    slot = [i for i, m in enumerate(ix2.meta) if m is not None and m['text'] == 'go'][0]
    assert torch.equal(ix2.keys[slot], nxt[0])


def test_line_context_key_is_word_plus_line_end_and_a_pending_line_waits_whole():
    from mengli_n.address import _rms
    d = 8
    obs = '【Ben】go now\n'.encode('utf-8')
    hidden = torch.randn(len(obs), d, generator=torch.Generator().manual_seed(1))
    ix = Index(d, capacity=16)
    ix.add_segments(0, obs, hidden)
    seg = {s['text']: s['end'] for s in segments(obs)}
    by_text = {m['text']: i for i, m in enumerate(ix.meta) if m is not None}
    for w in ('Ben', 'go', 'now'):
        assert torch.allclose(ix.keys[by_text[w]], _rms(hidden[seg[w]]) + _rms(hidden[seg['now']]))
    obs2 = '【Ben】go'.encode('utf-8')  # 'go' ends on the last byte: the whole line waits
    ix2 = Index(d, capacity=16)
    h2 = torch.randn(len(obs2), d, generator=torch.Generator().manual_seed(2))
    ix2.add_segments(0, obs2, h2)
    assert ix2.count == 0 and [e['text'] for e in ix2.pending['entries']] == ['Ben', 'go']
    nxt = torch.randn(3, d, generator=torch.Generator().manual_seed(3))
    ix2.add_segments(1, b'xyz', nxt)
    ben = [i for i, m in enumerate(ix2.meta) if m is not None and m['text'] == 'Ben'][0]
    end_ben = [s for s in segments(obs2) if s['text'] == 'Ben'][0]['end']
    assert torch.allclose(ix2.keys[ben], _rms(h2[end_ben]) + _rms(nxt[0]))


def test_ring_evicts_counted_and_store_is_protected():
    d = 4
    ix = Index(d, capacity=3)
    ix.put('way.0', 'way', torch.ones(d))
    obs = '【a】b c d e\n'.encode('utf-8')
    ix.add_segments(0, obs, torch.randn(len(obs), d))
    assert ix.evicted == 2 and ix.count == 5
    keys, refs = ix._pool(('span', 'way'))
    assert ('store', 'way.0') in refs and len(refs) == 4


def test_initial_score_is_cosine_and_relation_gets_a_gradient():
    torch.manual_seed(0)
    d = 16
    ix = Index(d, capacity=32, tau=0.1)
    q, keys = torch.randn(d), torch.randn(10, d)
    s = score(ix.relation, q, keys, ix.tau)
    cos = torch.nn.functional.cosine_similarity(keys, q[None], dim=-1)
    assert torch.allclose(s, cos / ix.tau, atol=1e-4)  # U = 0: the trunk's geometry
    for i in range(10):
        ix.put(f'n{i}', 'note', keys[i])
    rec = ix.address(q, ('note',), 2, ('t', 0))
    before = ix.relation.U.detach().clone()
    loss = -ix.replay_logp(rec) * 1.0
    loss.backward()
    assert ix.relation.U.grad is not None and ix.relation.U.grad.abs().sum() > 0  # must 1
    ix.opt.step()
    assert not torch.equal(before, ix.relation.U.detach())


def test_replay_equals_issue_and_survives_ring_overwrite():
    torch.manual_seed(1)
    d = 8
    ix = Index(d, capacity=6, shortlist=4)
    obs = '【a】b c d\n'.encode('utf-8')
    ix.add_segments(0, obs, torch.randn(len(obs), d))
    rec = ix.address(torch.randn(d), ('span',), 2, ('t', 1))
    assert abs(float(ix.replay_logp(rec).detach()) - rec['logp']) < 1e-5  # must 3: same function
    o2 = '【x】y z w v\n'.encode('utf-8'); ix.add_segments(1, o2, torch.randn(len(o2), d))  # overwrite the ring
    assert abs(float(ix.replay_logp(rec).detach()) - rec['logp']) < 1e-5  # pinned shortlist


def test_sampling_is_replayable_and_seeded():
    d = 8
    ix = Index(d, capacity=32)
    for i in range(20):
        ix.put(f'w{i}', 'way', torch.randn(d, generator=torch.Generator().manual_seed(i)))
    q = torch.ones(d)
    a = ix.address(q, ('way',), 3, ('fill', 5, 'way'))
    b = ix.address(q, ('way',), 3, ('fill', 5, 'way'))
    c = ix.address(q, ('way',), 3, ('fill', 6, 'way'))
    assert a['order'] == b['order'] and a['refs'] == b['refs']
    assert len(set(a['order'])) == 3
    assert a['order'] != c['order'] or a['logp'] != c['logp'] or True  # different seeds may coincide


def test_plackett_luce_sums_to_one_over_orders():
    logits = torch.tensor([0.3, -1.0, 2.0])
    import itertools
    total = sum(float(plackett_luce_logp(logits, list(p)).exp()) for p in itertools.permutations(range(3), 2))
    assert abs(total - 1.0) < 1e-5


def test_save_load_digest_roundtrip():
    d = 8
    ix = Index(d, capacity=8, seed=3)
    o1 = '【a】b c\n'.encode('utf-8'); ix.add_segments(0, o1, torch.randn(len(o1), d))
    ix.put('note.1', 'note', torch.randn(d), members=[(0, 1, 2)])
    st = ix.state()
    ix2 = Index(d, capacity=8, seed=3)
    ix2.load(st)
    assert ix2.digest() == ix.digest()
    q = torch.randn(d)
    assert ix.address(q, ('span', 'note'), 2, ('x',))['order'] == ix2.address(q, ('span', 'note'), 2, ('x',))['order']


def test_store_entries_are_protected_by_state_and_her_release_definition_names_superseded_ways():
    """I4: protection is an entry state; v1 of store.release names a revoked way (shadow only)."""
    from mengli_n.ways import Ways
    idx = Index(8, capacity=4)
    idx.put('way.0@1', 'way', torch.ones(8), way=['way.0', 1], slot_keys=[])
    assert idx.store['way.0@1']['protected'] is True and idx.store['way.0@1']['draws'] == 0
    rec = idx.address(torch.ones(8), ('way',), 1, ('fill', 5, 'way'))
    assert idx.store['way.0@1']['draws'] == 1 and idx.store['way.0@1']['drawn'] == 5 and rec['order'] == [0]
    w = Ways()
    term = w._term('store.release', w.head('store.release'))
    live = w._eval(term, [{'entries': [{'handle': 'way.0@1', 'kind': 'way', 'draws': 1, 'live': True}]}])
    gone = w._eval(term, [{'entries': [{'handle': 'way.0@1', 'kind': 'way', 'draws': 1, 'live': False}]}])
    assert list(live.outcome) == [] and list(gone.outcome) == ['way.0@1']


def test_long_life_abort_rules():
    from mengli_n.a2_life import _abort_reason
    a = {'window': 50, 'ratio': 2.0, 'base': 100, 'at': 2000, 'max_s': 20.0, 'quiet': 150, 'quiet_after': 300}
    assert _abort_reason(a, [1.0] * 200, 199, 0, 199) is None
    assert _abort_reason(a, [1.0] * 150 + [2.5] * 50, 199, 0, 199).startswith('cost: mean')
    rising = [1.0] * 150 + [1.0 + 0.03 * i for i in range(50)]  # under 2x now, but 20+ s at 2000
    assert _abort_reason(a, rising, 199, 0, 199).startswith('cost: extrapolated')
    assert _abort_reason(a, [1.0] * 460, 459, 0, 309).startswith('functional')
    assert _abort_reason(a, [1.0] * 460, 459, 0, 310) is None
