import json
from pathlib import Path

from scripts.witness.v_gob.action_domains import Direct, LocalRelations, Queries
from scripts.witness.v_gob import domain_study, local_audit
from scripts.witness.v_gob.local_audit import Sites, Uses, archive, environment, module


def test_score_counts_alone_do_not_determine_common_optimum():
    # Same scores and multiplicities for both actions. Change ONLY which
    # histories receive each score. Each row is computed by the same diagram.
    r = LocalRelations([0, 1])
    r.limit = 3
    r.observe(0, 0, (-1, -2))
    q = Queries(r)
    left, right = r.values(0).values()
    low, high = (0, 0, 0), (0, 0, 1)
    row = {low: left, high: right}
    assert q.decide({0: row, 1: row}, False) == (0, True, 0)
    assert q.decide({0: row, 1: {high: left, low: right}}, False) == (0, False, 0)


def test_complete_published_flow_and_reopening_without_a_representative(monkeypatch):
    ref = Path(__file__).resolve().parents[1]/'results/published/v_gob_trails_20261213.json'
    case = next(x for x in json.loads(ref.read_bytes()) if
                (x['world'], x['seed'], x['law'], x['start']) == ('uniform', 27210, 'dihedral', 2))
    with archive(module) as m:
        C = m.C
        try:
            rows = C.run(C.Planner('uniform', 'cold'), 'uniform', 'cold', 27210)['rows']
            u = Uses(Sites(C, 'uniform', (0, 1, 2), grow=True))
            local = local_audit.compare(u, rows, case)
            direct = domain_study.compare(u, rows, case)
            assert (local['cert'], local['cost']) == (direct['cert'], direct['cost']) == (48, 408)
            assert direct['reopens'] == 4
            first, second, _ = direct['peak']
            assert first['before'] == 12 and first['after'] == second['before'] == 479
            assert second['parents'] == (36, 39) and second['after'] == 140
            assert second['work'][1] < second['work'][0] * second['groups']

            def fail(*args):
                raise AssertionError('the direct run requested a complete interpretation')

            for fn in ('groups', 'representative'):
                monkeypatch.setattr(LocalRelations, fn, fail)
            a = Direct(u, [0, 1], {t: (2+t//6) % 3 for t in range(6, 48, 6)},
                       environment(27210, 'dihedral', [0, 1]))
            stats = u.p.play(rows, makers=a)['stats']
            assert (stats['cert'], stats['cost']) == (48, 408)
            assert a.log[39]['receipt'] not in a.log[39]['counts']
            assert a.log[40]['counts'] == {0: 152, 1: 25, 2: 242, None: 60}
        finally:
            C.Planner.solve.cache_clear()
 

def test_all_peak_scores_match_hidden_histories_after_public_choice(monkeypatch):
    # This oracle may expand histories only AFTER Direct has chosen.
    from scripts.witness.v_gob.purpose import Purpose

    captured = []
    original = Queries.decide
    def record(q, scores, probe):
        result = original(q, scores, probe)
        if probe and q.relations.width == 479:
            captured.append((q.d, q.root, list(q.relations.prefix), scores))
        return result

    class Observe(Direct):
        def plan(self, q, g, cue, cash):
            choice = super().plan(q, g, cue, cash)
            if self.relations.width == 479:
                self.snapshot = dict(self.live), g, cue, cash
            return choice

    monkeypatch.setattr(Queries, 'decide', record)
    with archive(module) as m:
        C = m.C
        try:
            rows = C.run(C.Planner('uniform', 'cold'), 'uniform', 'cold', 27210)['rows']
            u = Uses(Sites(C, 'uniform', (0, 1, 2), grow=True))
            actor = Observe(u, [0, 1], {t: (2+t//6) % 3 for t in range(6, 48, 6)},
                            environment(27210, 'dihedral', [0, 1]))
            u.p.play(rows, makers=actor)
            (d, root, prefix, domains), = captured
            live, g, cue, cash = actor.snapshot
            oracle = Purpose(u, [0, 1], {}, None, 'lookup')

            def histories(node):
                if node == 1:
                    yield ()
                for z, prev in d.nodes[node]:
                    for h in histories(prev):
                        yield h + (z,)

            level = {}
            for a, row in domains.items():
                for score, scope in row.items():
                    for h in histories(scope):
                        assert (a, h) not in level
                        level[a, h] = score
            assert len(level) == 479 * 7
            optima = set()
            for h in histories(root):
                labels = {event[0]: z for event, z in zip(prefix, h, strict=True)}
                rules = {tuple(labels[i] for i in pair): labels[k] for k, _, pair in prefix if pair}
                items = {s: labels[i] for s, i in live.items()}
                oracle.book = {pair: (z, None) for pair, z in rules.items()}
                fresh = 3*(len(prefix)+1)
                _, scores, _ = oracle.decide(40, g, cue, cash, items, rules, range(fresh, fresh+3))
                best = max(scores.values())
                winners = set()
                for pair, score in scores.items():
                    a = tuple(live[z % 3] for z in pair) if pair else None
                    assert level[a, h] == score
                    if score == best:
                        winners.add(a)
                optima.add(frozenset(winners))
            assert len(optima) == 16
        finally:
            C.Planner.solve.cache_clear()
