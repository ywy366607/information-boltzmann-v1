"""Which paid read could remove the obstacles to a *common* continuation?

Only the no-common-optimum case is open. Keep the ranking of present
obligations, then prefer removing objections to an action over identifying
hidden models. A receipt updates the real relation diagram once in Direct.
"""
from collections import Counter

from .action_domains import Queries
from .condition_discovery import defeats
from .residual import Residual


def objections(q, scores):
    # A tie is acceptable for common optimality. Unlike the strict comparison
    # used for program replacement, no existing tie break is being reproduced.
    join = q.d.combine
    result = {}
    regions = {a: list(row.items()) for a, row in scores.items()}
    for action in scores:
        bad = 0
        for area in defeats(regions, action, lambda a, b: join(a, b, '&'), stable=False):
            bad = join(bad, area, '|')
        result[action] = bad
    return result


def exposure(q, bad, action):
    """Worst remaining objections to the best common act on old support.

    Evaluate today's question on the filtered population, not the value of
    tomorrow's inventory. Never issue to score. An unknown predicts nothing.
    """
    join = q.d.combine
    def debt(scope):
        return min(q.d.count[join(b, scope, '&')] for b in bad.values())

    if action is None:
        return debt(q.root), 0, {}
    answers = q.answers(action)
    unknown = answers.get(None, 0)
    residuals = {}
    for slot in range(3):
        scope = join(unknown, answers.get(slot, 0), '|')
        if scope:
            residuals[slot] = debt(scope)
    counts = q.counts(action)
    counts.pop(None, None)
    return max(residuals.values()), sum(counts.values())-max(counts.values(), default=0), residuals


class Question(Queries):
    def decide(self, scores, probe):
        old = super().decide(scores, probe)
        if not probe or old[1]:
            return old
        bad = objections(self, scores)
        assert all(bad.values())
        prices = {a: exposure(self, bad, a) for a in scores}

        def rank(a):
            worst = min(scores[a])
            remaining, split, _ = prices[a]
            return worst[:2], -remaining, split, worst[2:]

        choice = max(scores, key=rank)
        actual = choice if self.intervene else old[0]
        self.audit.append(dict(t=self.tick, width=self.d.count[self.root],
                               prior=prices[None][0], old=old[0], trial=choice,
                               price_old=prices[old[0]], price_trial=prices[choice],
                               candidates=list(prices.items())))
        return actual, False, prices[actual][1]


class Inquiry(Residual):
    def plan(self, q, g, cue, cash):
        question = Question(q.relations)
        question.tick, question.audit = self.t, self.audit
        question.intervene = self.intervene
        return super().plan(question, g, cue, cash)


def paired(C, case, rows, library, expected):
    from .residual_study import build

    runs, counts = [], Counter()
    for adapt in (False, True):
        base = build(C, case, 'frozen')
        a = Inquiry(base.uses, list(base.live), base.losses, base.issue, mode='frozen')
        a.intervene, a.audit = adapt, []
        a.share(*library)
        flow = a.p.play(rows, makers=a)
        counts.update({('trial_' if adapt else 'old_')+k: v for k, v in dict(
            cert=flow['stats']['cert'], cost=flow['stats']['cost'],
            attempts=sum(bool(x['parents']) for x in a.log),
            open=len(a.audit), reopens=a.relations.reopens).items()})
        for question in a.audit:
            step = a.log[question['t']]
            question.update(receipt=step['receipt'], parents=step['parents'], after=step['after'])
            assert question['parents'] == question['trial' if adapt else 'old']
        runs.append((flow, a.log, a.audit))
    (old, log, questions), (new, other, comparison) = runs
    assert (old, log) == expected
    delta = new['stats']['cert'] - old['stats']['cert']
    counts.update(streams=1, win=int(delta > 0), loss=int(delta < 0))
    cuts = [q for q in questions if q['old'] != q['trial']]
    counts['different_plan'] += len(cuts)
    counts['would_resolve'] += sum(q['price_trial'][0] == 0 for q in questions)
    counts['split_but_unresolved'] += sum(q['price_old'][1] > 0 and q['price_old'][0] > 0
                                         for q in questions)
    if not cuts:
        assert old == new and log == other
        return counts, None
    t = cuts[0]['t']
    assert log[:t] == other[:t] and old['trace'][:t] == new['trace'][:t]
    assert log[t]['parents'] != other[t]['parents']
    counts['changed'] += 1
    return counts, dict(t=t, before=cuts[0], after=next(q for q in comparison if q['t'] == t),
                        net_cert=delta, net_cost=new['stats']['cost']-old['stats']['cost'],
                        paths=[[dict(t=x['t'], parents=x['parents'], receipt=x['receipt'],
                                     keep=x['keep'], before=x['before'], after=x['after'],
                                     cert=int(bool(y['ops'])), cost=y['cost'], wallet=y['wallet'])
                                for x, y in zip(h[t:], f['trace'][t:], strict=True)]
                               for f, h in [(old, log), (new, other)]])

