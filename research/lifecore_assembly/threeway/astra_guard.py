"""least/discover excerpt from da3772a1 condition_discovery.py.
Git blob 1689d74a915e6920f57c453f0cb5a502f1f0a9a2; only imports and ANSWERS added.
"""
from functools import lru_cache
ANSWERS = (None, 0, 1, 2)

def least(clashes):
    """Minimum transversal of observed counterexamples, with reproducible ties."""
    @lru_cache(None)
    def solve(rest):
        if not rest:
            return ()
        return min((tuple(sorted((i, *solve(tuple(r for r in rest if i not in r)))))
                    for i in rest[0]), key=lambda x: (len(x), x))
    return solve(tuple(sorted(clashes, key=lambda s: (len(s), s))))


def discover(trace, bad, verify):
    """Propose the cheapest surviving equality guard and try to falsify it.

    The separator sees forbidden regions. The learner sees one concrete reply
    per failed proposal. Its one-read ablation keeps only singleton witnesses.
    """
    keys = tuple(trace)
    trials = {}
    for cell in bad:
        diff = tuple(i for i, k in enumerate(keys)
                     if k in cell and trace[k] not in cell[k])
        if not diff:
            raise ValueError("original recording fails under a compatible completion")
        trials.setdefault(diff, cell)
    order = sorted(trials, key=lambda x: (len(x), x))
    rejected = []
    while True:
        guard = least(rejected)
        change = next((d for d in order if set(guard).isdisjoint(d)), None)
        if change is None:
            break
        # Run the old effect again, outside the classifier, on a concrete
        # joint edit. Preserve every unchanged read, including unknowns.
        edited = trace.copy()
        for q, values in trials[change].items():
            if q not in trace or trace[q] not in values:
                edited[q] = next(v for v in ANSWERS if v in values)
        if not verify(edited):
            raise AssertionError("failed to replay the counterexample")
        rejected.append(tuple(i for i, k in enumerate(keys) if edited[k] != trace[k]))
    single = tuple(d[0] for d in rejected if len(d) == 1)
    assert set(single).issubset(guard)
    # Leaving out any retained literal must expose a replayed counterexample.
    assert all(any(set(d).intersection(guard) == {i} for d in rejected) for i in guard)
    return tuple((keys[i], trace[keys[i]]) for i in guard), rejected
