"""LC04 / LC10 / LC11 / LC21: Online conditional partition formation and paid maintenance.

Zero offline `effects.contest` precomputation and zero precomputed guard bundles.
At any entrance miss (`Residual.starts` miss or cold bank), walk the persisted
anonymous conditional tree on the current joint BDD support:
- Covered subsets of `q.root` resolve directly from stored leaves with 0 solver calls;
- Only the uncovered sub-support triggers `Direct.price` (`AnonRead`), recording its
  anonymous read trace into the branch tree and folding sibling leaves when all 4
  possible outcomes `(None, 0, 1, 2)` agree;
- Surviving entries pay maintenance rent on reuse and expire if unused beyond lease.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from itertools import permutations
from pathlib import Path
from time import perf_counter

from ..v_gob.action_domains import Direct, Divide, Read
from ..v_gob.condition_inquiry import Question, Inquiry
from ..v_gob.condition_study import BASE, REPORT, SOURCE, archive, build, load, module
from ..v_gob.residual import Branch, Residual, bind
from .continuation import compare

ANSWERS = (None, 0, 1, 2)


class AnonRead:
    """Wrap `Queries` on a single sub-support and log anonymous term answers."""

    def __init__(self, q, scope, inv):
        self.q = q
        self.scope = scope
        self.inv = inv
        self.assume = None
        self.trace = {}

    def __getitem__(self, pair):
        if self.assume:
            if self.assume[0] == pair:
                return self.assume[1]
            if None in pair:
                return None
        rows = self.q.answers(pair)
        if len(rows) == 1:
            ans = next(iter(rows))
        else:
            parts = {s: m for s, r in rows.items() if (m := self.q.d.combine(r, self.scope, '&'))}
            if len(parts) > 1:
                raise Divide(*parts.values())
            ans = next(iter(parts))
        anon_term = bind(pair, self.inv)
        if anon_term not in self.trace:
            self.trace[anon_term] = ans
        return ans

    def __contains__(self, pair):
        return self[pair] is not None


def _try_fold(node):
    """Fold a node into a single leaf if all 4 outcomes yield equal leaf scores."""
    if node.ask is None or len(node.edges) < len(ANSWERS):
        return node
    children = [node.edges[v] for v in ANSWERS]
    if all(ch.ask is None for ch in children):
        first_res = children[0].result
        if all(ch.result == first_res for ch in children[1:]):
            return Branch(result=first_res, at=max(ch.at for ch in children))
    return node


def _insert_trace(node, items, idx, score, stamp, stats):
    """Insert an ordered `(anon_term, answer)` trace and fold redundant branches."""
    if idx == len(items):
        if node.ask is not None:
            raise AssertionError('trace ended on internal branch node')
        if node.result is None:
            node.result, node.at = score, stamp
            stats['leaves_born'] += 1
        elif node.result != score:
            raise AssertionError((node.result, score))
        return node, True
    if node.ask is None and node.result is not None:
        # An earlier sibling fold already proved subsequent reads redundant.
        if node.result != score:
            raise AssertionError(('folded_mismatch', node.result, score))
        return node, False
    ask, ans = items[idx]
    if node.ask is None:
        node.ask = ask
    elif node.ask != ask:
        # Handle equivalent sub-branches reached in an alternative read order cleanly:
        # insert via linear branch only when matching existing node's ask.
        other = node.edges.get(ans)
        if other is None:
            # Find if ask appears later in items; reorder that literal up if present.
            for j in range(idx + 1, len(items)):
                if items[j][0] == node.ask:
                    reordered = list(items)
                    reordered[idx], reordered[j] = reordered[j], reordered[idx]
                    return _insert_trace(node, reordered, idx, score, stamp, stats)
            raise AssertionError(('ask_order_mismatch', node.ask, ask, items))
        child, born = _insert_trace(other, items, idx, score, stamp, stats)
        node.edges[ans] = child
        return _try_fold(node), born
    child = node.edges.get(ans, Branch())
    child, born = _insert_trace(child, items, idx + 1, score, stamp, stats)
    node.edges[ans] = child
    folded = _try_fold(node)
    if folded is not node:
        stats['nodes_folded'] += 1
    return folded, born


def _partition_with_tree(q, live, tree):
    """Cover `q.root` with stored leaves; return `(cells, missing_supports)`."""
    join = q.d.combine
    cells = {}
    missing = []
    todo = [(tree, q.root)]
    while todo:
        node, sup = todo.pop()
        if not sup:
            continue
        if node is None:
            missing.append(sup)
            continue
        if node.ask is None:
            if node.result is None:
                missing.append(sup)
            else:
                cells[node.result] = join(cells.get(node.result, 0), sup, '|')
            continue
        answers = q.answers(bind(node.ask, live))
        covered = 0
        for ans, r_sup in answers.items():
            sub = join(r_sup, sup, '&')
            if not sub:
                continue
            covered = join(covered, sub, '|')
            child = node.edges.get(ans)
            if child is None:
                missing.append(sub)
            else:
                todo.append((child, sub))
        # Defensive: `answers` partitions `q.root`, so `covered == sup`.
        assert covered == sup
    return cells, missing


class OnlinePartition(Residual):
    """Online formation + paid maintenance of anonymous conditional score partitions."""

    def __init__(self, *args, mode='frozen', bank=None, policy_mode='online',
                 lease_steps=24, birth_fee=2, maint_fee=1, probe=False,
                 step_clock=None, use_starts=True, learn_tails=False):
        super().__init__(*args, mode=mode)
        self.cond_bank = {} if bank is None else bank
        self.policy_mode = policy_mode  # 'cut' or 'online'
        self.lease_steps = lease_steps
        self.birth_fee = birth_fee
        self.maint_fee = maint_fee
        self.probe = probe
        self.step_clock = step_clock if step_clock is not None else [0]
        self.use_starts = use_starts
        if learn_tails:
            self.sealed = False
        self.audit = []

    def _clock(self):
        return self.step_clock[0]

    def _purge_expired(self, now):
        expired = [k for k, ent in self.cond_bank.items() if ent['expires'] < now]
        for k in expired:
            del self.cond_bank[k]
            self.stats['cond_expired'] += 1

    def plan(self, q, g, cue, cash):
        self.step_clock[0] += 1
        now = self._clock()
        self._purge_expired(now)
        if self.use_starts:
            try:
                return self.enter(q, g, cue, cash)
            except self._unformed_cls():
                pass
        if self.policy_mode == 'cut':
            self.stats['fallback_entry'] += 1
            self.plain = True
            try:
                return Direct.plan(self, q, g, cue, cash)
            finally:
                self.plain = False
        return self._plan_online(q, g, cue, cash, now)

    @staticmethod
    def _unformed_cls():
        from ..v_gob.residual import Unformed
        return Unformed

    def _plan_online(self, q, g, cue, cash, now):
        try:
            key = self.entrance(g, cue, cash)
        except self._unformed_cls():
            self.stats['fallback_entry'] += 1
            self.plain = True
            try:
                return Direct.plan(self, q, g, cue, cash)
            finally:
                self.plain = False
        join = q.d.combine
        anon_actions = [None]
        if cash >= self.p.C.RES + self.p.gate:
            anon_actions.extend(permutations(self.live, 2))
        entry = self.cond_bank.get(key)
        had_entry = entry is not None
        trees = entry['trees'] if had_entry else {}
        inv = {h: s for s, h in self.live.items()}
        offers = {}
        new_leaves_here = 0
        reused_leaf_hit = False
        invoked_solver = False
        self.plain = True
        try:
            for anon_a in anon_actions:
                act = None if anon_a is None else bind(anon_a, self.live)
                tree = trees.get(anon_a)
                cells, missing = _partition_with_tree(q, self.live, tree)
                if cells:
                    reused_leaf_hit = True
                if missing:
                    invoked_solver = True
                    if tree is None:
                        tree = Branch()
                    todo = list(missing)
                    while todo:
                        sub = todo.pop()
                        reader = AnonRead(q, sub, inv)
                        try:
                            score = Direct.price(self, act, reader, g, cue, cash)
                        except Divide as branch:
                            for b_sub in branch.args:
                                sub_b = join(b_sub, sub, '&')
                                if sub_b:
                                    todo.append(sub_b)
                        else:
                            self.stats['online_price_leaves'] += 1
                            cells[score] = join(cells.get(score, 0), sub, '|')
                            items = list(reader.trace.items())
                            tree, born = _insert_trace(tree, items, 0, score, now, self.stats)
                            if born:
                                new_leaves_here += 1
                # Assert exact disjoint cover of `q.root`.
                union_cov = 0
                for reg in cells.values():
                    assert not join(union_cov, reg, '&')
                    union_cov = join(union_cov, reg, '|')
                assert union_cov == q.root
                trees[anon_a] = tree
                offers[act] = cells
        finally:
            self.plain = False

        if not had_entry:
            self.cond_bank[key] = dict(trees=trees, born=now, expires=now + self.lease_steps, hits=0)
            self.stats['cond_programs_born'] += 1
        elif reused_leaf_hit:
            entry['expires'] = now + self.lease_steps
            entry['hits'] += 1
            self.stats['cond_maint_calls'] += 1
            self.stats['cond_maint_fee'] += self.maint_fee
        if new_leaves_here:
            self.stats['cond_birth_fee'] += self.birth_fee * new_leaves_here

        # Decide via unified `compare` first, handing conflicts directly to `Question.decide`.
        verdict = compare(q.root, join, offers)
        if not invoked_solver:
            self.stats['cond_full_hit'] += 1
            self.record['entry'] = -2
        elif reused_leaf_hit:
            self.stats['cond_partial_hit'] += 1
        if verdict.accepted:
            self.stats['cond_common_selected'] += 1
            return verdict.program, True, 0

        self.stats['cond_conflict_resumed'] += 1
        inquiry = Question(q.relations)
        inquiry.tick, inquiry.audit, inquiry.intervene = self.t, self.audit, self.probe
        decision = inquiry.decide(offers, True)
        assert not decision[1]
        return decision


def _run_world_split(C, world, cases, schedule_map, library, policy_mode,
                      lease_steps=24, persist_across_cases=False, probe=False):
    bank = {} if persist_across_cases else None
    step_clock = [0]
    totals = Counter()
    for case in cases:
        schedule = schedule_map[case['seed']]
        if probe:
            other = build(C, case, 'frozen')
            ref = Inquiry(other.uses, list(other.live), other.losses, other.issue, mode='frozen')
            ref.intervene, ref.audit = True, []
            ref.share(*library)
            expected = ref.p.play(schedule, makers=ref), ref.log
        else:
            ref = build(C, case, 'direct')
            expected = ref.p.play(schedule, makers=ref), ref.log
        base = build(C, case, 'frozen')
        arm_bank = bank if persist_across_cases else {}
        arm = OnlinePartition(
            base.uses, list(base.live), base.losses, base.issue,
            mode='frozen', bank=arm_bank, policy_mode=policy_mode,
            lease_steps=lease_steps, probe=probe, step_clock=step_clock,
        )
        arm.share(*library)
        flow = arm.p.play(schedule, makers=arm)
        assert (flow, arm.log) == expected, (world, policy_mode, case['seed'], case['law'], case['start'])

        totals['streams'] += 1
        totals['steps'] += len(arm.log)
        totals['cost'] += flow['stats']['cost']
        totals['cert'] += flow['stats']['cert']
        totals['complete'] += int(all(r['closed'] for r in arm.records))
        for k in ('fallback_entry', 'cond_full_hit', 'cond_partial_hit', 'cond_programs_born',
                  'cond_maint_calls', 'cond_maint_fee', 'cond_birth_fee', 'cond_expired',
                  'leaves_born', 'nodes_folded', 'online_price_leaves',
                  'cond_common_selected', 'cond_conflict_resumed'):
            totals[k] += arm.stats[k]
        for x, r in zip(arm.log, arm.records, strict=True):
            if x['parents']:
                totals['paid'] += 1
                totals['paid_closed'] += int(r['closed'])
                if x['t'] >= 24:
                    totals['late_paid'] += 1
                    totals['late_paid_closed'] += int(r['closed'])
        if policy_mode == 'cut':
            # Baseline solver work on fallback calls for direct comparison.
            totals['direct_fallback_leaves'] += sum(w[1] for w in arm.work)
    return dict(totals), len(bank) if bank is not None else 0


def run():
    all_rows = json.loads(REPORT.read_bytes())['rows']
    old = json.loads(SOURCE.read_bytes())['methods']
    arms_summary = {arm: Counter() for arm in ('cut', 'online_stream', 'online_life', 'online_probe')}
    worlds_out = {}

    t0 = perf_counter()
    with archive(module) as m:
        C = m.C
        for world in sorted(old):
            prior = load(old[world])
            empty_lib = (prior[0], ({}, {}, {}))
            train_cases = [r for r in all_rows if r['world'] == world and r['seed'] < 27208]
            held_cases = [r for r in all_rows if r['world'] == world and r['seed'] >= 27208]
            train_sched = {s: C.run(C.Planner(world, 'cold'), world, 'cold', s)['rows'] for s in range(27200, 27208)}
            held_sched = {s: C.run(C.Planner(world, 'cold'), world, 'cold', s)['rows'] for s in range(27208, 27216)}

            cut_tot, _ = _run_world_split(C, world, held_cases, held_sched, prior, 'cut', persist_across_cases=False)
            stream_tot, _ = _run_world_split(C, world, held_cases, held_sched, prior, 'online_stream',
                                             lease_steps=24, persist_across_cases=False)
            # `online_life`: zero offline `prior` AND zero offline `effects.contest`; continuous live stream 27200..27215.
            # Set lease_steps=240 (~5 streams) so unused rules expire while active call-paid rules renew and survive.
            life_bank = {}
            life_tails, life_code = {}, {}
            life_clock = [0]
            life_warm_tot = Counter()
            for case in train_cases:
                sched = train_sched[case['seed']]
                ref = build(C, case, 'direct')
                expected = ref.p.play(sched, makers=ref), ref.log
                base = build(C, case, 'frozen')
                arm = OnlinePartition(
                    base.uses, list(base.live), base.losses, base.issue,
                    mode='frozen', bank=life_bank, policy_mode='online',
                    lease_steps=240, step_clock=life_clock,
                    use_starts=False, learn_tails=True,
                )
                arm.share(prior[0], ({}, life_tails, life_code))
                flow = arm.p.play(sched, makers=arm)
                assert (flow, arm.log) == expected
                for k in ('cond_full_hit', 'cond_partial_hit', 'cond_programs_born', 'cond_maint_calls',
                          'cond_maint_fee', 'cond_birth_fee', 'cond_expired', 'leaves_born', 'nodes_folded',
                          'online_price_leaves'):
                    life_warm_tot['train_' + k] += arm.stats[k]

            life_held_tot = Counter()
            for case in held_cases:
                sched = held_sched[case['seed']]
                ref = build(C, case, 'direct')
                expected = ref.p.play(sched, makers=ref), ref.log
                base = build(C, case, 'frozen')
                arm = OnlinePartition(
                    base.uses, list(base.live), base.losses, base.issue,
                    mode='frozen', bank=life_bank, policy_mode='online',
                    lease_steps=240, step_clock=life_clock,
                    use_starts=False, learn_tails=True,
                )
                arm.share(prior[0], ({}, life_tails, life_code))
                flow = arm.p.play(sched, makers=arm)
                assert (flow, arm.log) == expected
                life_held_tot['streams'] += 1
                life_held_tot['steps'] += len(arm.log)
                life_held_tot['cost'] += flow['stats']['cost']
                life_held_tot['cert'] += flow['stats']['cert']
                life_held_tot['complete'] += int(all(r['closed'] for r in arm.records))
                for k in ('cond_full_hit', 'cond_partial_hit', 'cond_programs_born',
                          'cond_maint_calls', 'cond_maint_fee', 'cond_birth_fee', 'cond_expired',
                          'leaves_born', 'nodes_folded', 'online_price_leaves',
                          'cond_common_selected', 'cond_conflict_resumed'):
                    life_held_tot[k] += arm.stats[k]
                for x, r in zip(arm.log, arm.records, strict=True):
                    if x['parents']:
                        life_held_tot['paid'] += 1
                        life_held_tot['paid_closed'] += int(r['closed'])
                        if x['t'] >= 24:
                            life_held_tot['late_paid'] += 1
                            life_held_tot['late_paid_closed'] += int(r['closed'])

            probe_tot, _ = _run_world_split(C, world, held_cases, held_sched, prior, 'online',
                                            lease_steps=24, persist_across_cases=False, probe=True)

            C.Planner.solve.cache_clear()
            for name, d in [('cut', cut_tot), ('online_stream', stream_tot),
                            ('online_life', life_held_tot), ('online_probe', probe_tot)]:
                arms_summary[name].update(d)
            if 'train_cond_programs_born' not in arms_summary['online_life']:
                pass
            for k, v in life_warm_tot.items():
                arms_summary['online_life'][k] += v
            worlds_out[world] = dict(
                cut=cut_tot,
                online_stream=stream_tot,
                online_life={**life_held_tot, **life_warm_tot, 'surviving_entries': len(life_bank)},
                online_probe=probe_tot,
            )
            print(
                f"{world:10s} cut={cut_tot['paid_closed']}/767 "
                f"stream_full={stream_tot['cond_full_hit']} "
                f"life_full={life_held_tot['cond_full_hit']} (late={life_held_tot['late_paid_closed']}/112, "
                f"alive={len(life_bank)}, expired={life_held_tot['cond_expired']}+{life_warm_tot['train_cond_expired']})",
                flush=True,
            )

    seconds = perf_counter() - t0
    files = {p.name: sha256(p.read_bytes()).hexdigest()
             for p in [Path(__file__), Path(__file__).with_name('continuation.py'), SOURCE, REPORT]}
    return dict(
        schema=1,
        seconds=seconds,
        totals={k: dict(v) for k, v in arms_summary.items()},
        worlds=worlds_out,
        files=files,
    )


def main():
    if not __debug__:
        raise RuntimeError('assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = run()
    print("TOTALS:", json.dumps(out['totals'], indent=2, ensure_ascii=False))
    with args.output.open('w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
