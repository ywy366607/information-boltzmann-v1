"""Algebra, visibility and report regressions only. No language ability score."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import pytest

from scripts.witness.lifecore_kernel.language_use_study import (
    call, compound, index, resume, separate, specialize, words,
)


def test_marked_pages_not_sql_rows():
    db = index()
    try:
        db.executemany('INSERT INTO pages VALUES (?,?)',
                       [('page', 'good time'), ('page', 'weeks')])
        assert call(db, ('good time', 'weeks')) == ('page',)
        assert call(db, ('time weeks',)) == ()
        for forms in ((), ('',), ('a" OR "b',), ('a  b',)):
            with pytest.raises(ValueError):
                call(db, forms)
    finally:
        db.close()


def test_residual_law_and_indispensability():
    # Exhaust all incidence matrices with three tests, one desired and
    # three competing rows. Independent of any particular surface names.
    rivals = range(1, 4)
    live = {0, *rivals}
    for mask in range(512):
        bank = {str(i): {0} | {j for j in rivals if mask & (1 << (3*i+j-1))}
                for i in range(3)}
        expected = [fs for n in range(1, 4) for fs in combinations(bank, n)
                    if set.intersection(*(bank[f] for f in fs)) == {0}]
        answer = separate(0, live, bank, Counter())
        if not expected:
            assert answer is None
        else:
            assert answer == expected[0]
        for left in bank:
            found = specialize(0, bank, (left,), Counter())
            if not expected:
                assert found is None
            else:
                assert tuple(sorted(found)) in expected
                assert all(not set(other) < set(found)
                           for other in expected)


def test_no_evidence_and_already_solved_are_distinct():
    assert separate(0, {0, 1}, {}, Counter()) is None
    assert separate(0, {0}, {}, Counter()) == ()
    with pytest.raises(ValueError):
        separate(0, {1}, {}, Counter())
    with pytest.raises(ValueError):
        separate(0, {0}, {str(i): {0} for i in range(13)}, Counter())


def test_split_requires_fresh_contact():
    db = index()
    try:
        db.executemany('INSERT INTO pages VALUES (?,?)',
                       [('p', 'x y z'), ('q', 'x z'), ('r', 'y')])
        offers = {f: set(call(db, (f,))) for f in words('x y z')}
        # No privileged label in the public vote.
        assert compound(db, {'x': offers['x']}, {'p','q','r'}, Counter()) is None
        page, recipe, extra, _ = compound(db, offers, {'p','q','r'}, Counter())
        assert page == 'p'
        db.execute("INSERT INTO pages VALUES ('s','x y')")
        assert resume(db, page, recipe, (), Counter()) is None
        assert resume(db, page, recipe, extra, Counter()) == (*recipe, 'z')
    finally:
        db.close()


def test_published_effects_and_controls():
    path = Path(__file__).parents[1] / 'results/published/lifecore_language_use_20261217.json'
    result = json.loads(path.read_text(encoding='utf8'))
    assert result['paired']['frozen_vs_both']['responses'] == 0
    assert result['paired']['one_vs_recursive']['changed'] == 1
    for kind, ex in result['effects']['examples'].items():
        a, b = ex['forms']
        assert set(words(a)).isdisjoint(words(b))
        assert all(set(ex['before']) <= set(e) for e in ex['later'])
        assert (ex['later'][0] != ex['later'][1]) == kind.startswith('split')
    for arm in result['arms'].values():
        stats = arm['joint']['revisit']
        assert stats.get('refuted', 0) == stats.get('repaired', 0) + stats.get('unresolved', 0)
    for arm in result['methods'].values():
        for parent, child in zip(arm['first_deepest_chain'], arm['first_deepest_chain'][1:]):
            assert child['parent'] == parent['key']
            assert child['event'][1] > parent['event'][1]
            assert child['event'][0] != parent['event'][0]
