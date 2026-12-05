"""Finite-precision instance of CGB.ObservableWordOperators over GF(2)."""
from itertools import product

import numpy as np

from scripts.ib_local.observable_probe_search import fit, predict


def test_active_search_all_two_coordinate_worlds():
    mats = [np.array(x, dtype=np.uint8).reshape(2,2) for x in product(range(2), repeat=4)]
    orders = list(product(range(2), repeat=6))
    for hidden in product(mats, repeat=2):
        def observed(w):
            return predict(np.array([1,0]), hidden, w)
        start, ops, _, _, paid = fit(observed, [1,23])
        assert all(len(w) <= 3 for w in paid)
        assert all(predict(start, ops, w) == observed(w) for w in orders)


def test_learn_noncommuting_actions_from_observed_answers():
    hidden = {'A': np.array([[1, 1], [0, 1]]), 'B': np.array([[1, 0], [1, 1]])}

    def walk(state, actions, word):
        for a in word:
            state = state @ actions[a] % 2
        return state

    def world(word):
        return int(walk(np.array([1, 0]), hidden, word)[0])

    prefixes, suffixes = ('', 'A'), ('', 'B')
    probes = {p+a+s for p in prefixes for a in ('', 'A', 'B') for s in suffixes}
    data = {w: world(w) for w in probes}

    def block(a):
        return np.array([[data[p+a+s] for s in suffixes] for p in prefixes])

    h = block('')
    inv = np.array([[h[1, 1], -h[0, 1]], [-h[1, 0], h[0, 0]]]) % 2
    assert np.array_equal(h @ inv % 2, np.eye(2))
    learned = {a: inv @ block(a) % 2 for a in ('A', 'B')}
    assert not np.array_equal(learned['A'] @ learned['B'] % 2, learned['B'] @ learned['A'] % 2)
    for seq in product('AB', repeat=6):
        w = ''.join(seq)
        assert w not in data
        assert walk(h[0], learned, w)[0] == world(w)
