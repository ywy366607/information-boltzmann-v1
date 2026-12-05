"""Learn observable operators over GF(2) from actual replies. Two available
latent actions, accessible dimension at most two, unit empty-word response.
The order of the probes depends on their cost and on returned data.
"""
import itertools

import numpy as np


def fit(contact, costs):
    data = {}

    def ask(w):
        if w not in data:
            data[w] = int(contact(w))
        return data[w]

    if ask(()) != 1:
        raise ValueError('unit initial observation required')
    actions = sorted(range(2), key=costs.__getitem__)
    singles = [ask((a,)) for a in range(2)]
    # If the current one-coordinate rule is wrong, a two-step innovation
    # supplies BOTH an independent reachable row and an observable column.
    pairs = sorted(itertools.product(actions, repeat=2), key=lambda w: sum(costs[a] for a in w))
    for a, b in pairs:
        if ask((a,b)) != singles[a]*singles[b]:
            prefixes, suffixes = ((), (a,)), ((), (b,))
            break
    else:
        prefixes = suffixes = ((),)

    def block(mid):
        return np.array([[ask(p+mid+s) for s in suffixes] for p in prefixes], dtype=np.uint8)

    h = block(())
    inv = h if len(h) == 1 else h[np.ix_([1,0], [1,0])].T
    operators = np.stack([inv @ block((a,)) % 2 for a in range(2)])
    return h[0], operators, prefixes, suffixes, data


def predict(start, operators, word):
    state = start
    for a in word:
        state = state @ operators[a] % 2
    return int(state[0])
