"""Which marked word probabilities do the archived GOB-13 prices determine?"""

from __future__ import annotations

from fractions import Fraction
from importlib import import_module
from itertools import product
from pathlib import Path

import numpy as np

from .audit import archive_imports


_PORTS = (2, 3)
_MARKS = tuple(product(_PORTS, (0, 1)))


class _RowSpace:
    def __init__(self, rows=()):
        self.basis = {}
        for row in rows:
            self.add(row)

    def reduce(self, row):
        remaining = {j: Fraction(x) for j, x in enumerate(row) if x}
        for pivot, basis in sorted(self.basis.items()):
            factor = remaining.get(pivot)
            if factor:
                for j, x in basis.items():
                    y = remaining.get(j, 0) - factor * x
                    if y:
                        remaining[j] = y
                    else:
                        remaining.pop(j, None)
        return remaining

    def add(self, row):
        remaining = self.reduce(row)
        if remaining:
            pivot = min(remaining)
            divisor = remaining[pivot]
            self.basis[pivot] = {j: x / divisor for j, x in remaining.items()}

    @property
    def rank(self):
        return len(self.basis)


def _add(left, right, scale=1):
    return tuple(x + scale * y for x, y in zip(left, right))


def _words():
    paths = tuple(tuple(product(_MARKS, repeat=d)) for d in range(4))
    coordinates = {(w, a): i for i, (w, a) in enumerate(
        (w, a) for level in paths[:3] for w in level for a in _PORTS)}
    n = len(coordinates)
    mass = {(): (1, *([0] * n))}
    for level in paths[1:]:
        for w in level:
            prefix, (a, e) = w[:-1], w[-1]
            cell = coordinates[prefix, a] + 1
            if e == 0:
                mass[w] = tuple(int(j == cell) for j in range(n + 1))
            else:
                mass[w] = tuple(x - int(j == cell) for j, x in enumerate(mass[prefix]))
    return paths, coordinates, mass


def _effect(tree, mass, reward, costs, prefix=()):
    kind, a, *parts = tree
    value = tuple(-costs[a] * x for x in mass[prefix])
    if kind == "goal":
        return _add(value, mass[prefix + ((a, parts[0]),)], reward)
    assert kind == "probe"
    for e, child in enumerate(parts):
        value = _add(value, _effect(child, mass, reward, costs, prefix + ((a, e),)))
    return value


def _depth(tree):
    return 1 if tree[0] == "goal" else 1 + max(_depth(child) for child in tree[2:])


def _wire(word):
    return [list(step) for step in word]


def _describe(programs, rows, paths, mass):
    space = _RowSpace(rows)
    lengths = []
    for depth, words in enumerate(paths):
        test_rows = [mass[w][1:] for w in words]
        missing = [w for w, row in zip(words, test_rows) if space.reduce(row)]
        word_rank = _RowSpace(test_rows).rank
        union_rank = _RowSpace([*rows, *test_rows]).rank
        item = dict(length=depth, word_count=len(words), recovered=len(words) - len(missing),
                    all_recovered=not missing, word_rank=word_rank,
                    identifiable_word_directions=space.rank + word_rank - union_rank)
        if missing:
            item["first_unidentified_word"] = _wire(missing[0])
        lengths.append(item)
    rank_by_horizon = [_RowSpace(r for t, r in zip(programs, rows) if _depth(t) <= h).rank
                       for h in (1, 2, 3)]
    return dict(program_count=len(programs), rank=space.rank, rank_by_horizon=rank_by_horizon,
                words_by_length=lengths)


def _blind(coordinates, paths, mass, rows):
    late = []
    late_reads = []
    for prefix in paths[1]:
        for a in _PORTS:
            vector = [0] * len(coordinates)
            for e in (0, 1):
                for terminal in _PORTS:
                    vector[coordinates[prefix + ((a, e),), terminal]] = 1 - 2 * e
            late.append(vector)
            late_reads.append(prefix + ((a, 0), (_PORTS[0], 0)))

    # Two additional blind directions change the second receipt law. Each
    # first receipt moves the third success mass by the same amount as the
    # second success mass, whichever second or third port was chosen.
    earlier = []
    earlier_reads = []
    for a in _PORTS:
        vector = [0] * len(coordinates)
        for e in (0, 1):
            prefix = ((a, e),)
            sign = 1 - 2 * e
            for second in _PORTS:
                vector[coordinates[prefix, second]] = sign
                for terminal in _PORTS:
                    vector[coordinates[prefix + ((second, 1),), terminal]] = sign
        earlier.append(vector)
        earlier_reads.append(((a, 0), (_PORTS[0], 0)))

    vectors = late + earlier
    dot = lambda row, vector: sum(x * y for x, y in zip(row, vector))
    assert all(dot(row, v) == 0 for row in rows for v in vectors)
    assert all(dot(mass[w][1:], v) == 0 for level in paths[:3] for w in level for v in late)
    missing_reads = late_reads + earlier_reads
    added = [mass[w][1:] for w in missing_reads]
    assert all(dot(row, v) == int(i == j) for i, row in enumerate(added) for j, v in enumerate(vectors))
    late_supplemented_rank = _RowSpace([*rows, *added[:len(late_reads)]]).rank
    supplemented_rank = _RowSpace([*rows, *added]).rank
    assert supplemented_rank == len(coordinates)
    first = vectors[0]
    shifts = [dict(word=_wire(w), mass_delta=dot(mass[w][1:], first))
              for w in paths[3] if dot(mass[w][1:], first)]
    assert len(shifts) == 8 and sum(edge["mass_delta"] for edge in shifts) == 0
    return dict(verified=len(vectors), independent_rank=_RowSpace(vectors).rank,
                prices_checked_per_direction=len(rows),
                terminal_only_directions=len(late), earlier_receipt_directions=len(earlier),
                terminal_word_reads=[_wire(w) for w in late_reads],
                rank_after_terminal_word_reads=late_supplemented_rank,
                additional_word_reads=[_wire(w) for w in missing_reads],
                supplemented_rank=supplemented_rank,
                example=dict(common_prefix=_wire(paths[1][0]), second_action=_PORTS[0],
                             word_mass_deltas=shifts))


def _plug(path, target):
    (a, e), *tail = path
    if not tail:
        assert e == 0
        return ("goal", a, target)
    branches = [("goal", _PORTS[0], 0)] * 2
    branches[e] = _plug(tail, target)
    return ("probe", a, *branches)


def _complete(folder, paths, mass, reward, costs, originals, rows):
    """Change one goal on a *public* path of a pre-existing program.

    The archive solver already prices such trees. Its original generator
    restricts all leaves to the same target. Keep the two menus distinct.
    """
    pairs = [(_plug(word, 0), _plug(word, 1)) for word in paths]
    basis = _RowSpace(rows)
    ranks = [basis.rank]
    for word, (old, new) in zip(paths, pairs):
        assert old in originals and new not in originals
        a = _effect(old, mass, reward, costs)
        b = _effect(new, mass, reward, costs)
        # New minus old = reward * (mass(prefix) - 2 * mass(prefix, C, 0)).
        assert _add(b, a, -1) == tuple(
            reward * x for x in _add(mass[tuple(word[:-1])], mass[tuple(word)], -2))
        basis.add(b[1:])
        ranks.append(basis.rank)
    assert ranks == list(range(32, 43))
    err, dual_error, checked = 0.0, 0.0, 0
    with archive_imports(folder, folder / "inherited"):
        ref = import_module("tree_witness")
        rng = np.random.default_rng(741)
        for seed in (11, 22, 33):
            body = ref.ReopenBody(ref.load(seed), "linked")
            body.birth_closure()
            kernels = np.array([m.Q for m in body.models])
            for _ in range(4):
                prior = ref.norm(rng.random(body.b.shape))
                cache = ref.EffectCache(64, "second")
                cache.start(body.models)
                for word, pair in zip(paths, pairs):
                    values = [ref.forward(prior, kernels, tree) for tree in pair]
                    dual = [ref.tree_value(prior, body.models, tree, cache)[0] for tree in pair]
                    dual_error = max(dual_error, *(abs(a - b) for a, b in zip(values, dual)))
                    mu = prior
                    for a, e in word[:-1]:
                        mu = np.einsum("ix,ixj->ij", mu, kernels[:, a, e])
                    a, e = word[-1]
                    prob = np.einsum("ix,ixj->", mu, kernels[:, a, e])
                    recovered = (mu.sum() - (values[1] - values[0]) / reward) / 2
                    err = max(err, abs(prob - recovered))
                    checked += 1
    assert max(err, dual_error) < 1e-12
    return dict(rank_path=ranks, price_pairs=checked,
                max_price_error=float(dual_error), max_identity_error=float(err),
                public_tests=[dict(path=_wire(path), old=pair[0], new=pair[1])
                              for path, pair in zip(paths, pairs)])


def run_menu_span(root: Path) -> dict:
    """Check the original uniform-target price menus as exact affine readings."""
    folder = root / "合卷/GOB-13-dual-effect-confluence"
    with archive_imports(folder, folder / "inherited"):
        ref = import_module("tree_witness")
        programs = [ref.trees(_PORTS, y, 2) for y in (0, 1)]
        reward, costs = int(ref.REWARD), {a: int(ref.COST[a]) for a in _PORTS}
        assert reward == ref.REWARD and all(costs[a] == ref.COST[a] for a in _PORTS)
    assert [len(group) for group in programs] == [202, 202]
    paths, coordinates, mass = _words()
    assert len(coordinates) == 42
    # The leading affine coordinate is known root mass. Only the remaining
    # coefficients determine which word laws can be reconstructed from prices.
    rows = [[_effect(t, mass, reward, costs)[1:] for t in group] for group in programs]
    targets = [dict(target=y, **_describe(group, data, paths, mass))
               for y, (group, data) in enumerate(zip(programs, rows))]
    both = _describe(programs[0] + programs[1], rows[0] + rows[1], paths, mass)
    blind = _blind(coordinates, paths, mass, rows[0] + rows[1])
    nullity = len(coordinates) - both["rank"]
    additions = [tuple(map(tuple, word)) for word in blind["additional_word_reads"]]
    supplement = _complete(folder, additions, mass, reward, costs,
                           programs[0] + programs[1], rows[0] + rows[1])
    return dict(coordinate_count=len(coordinates), targets=targets, combined=both,
                single_leaf_changes=supplement,
                common_nullity=nullity, common_blind_directions=blind,
                listed_directions_span_common_nullspace=blind["independent_rank"] == nullity)
