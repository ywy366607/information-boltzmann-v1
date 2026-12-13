"""LC04 / LC11 / LC18 / LC19: Strict pre-execution compute budget across ALL operations.

Eliminates post-hoc `min(escrow, solve_fee)` fee truncation and meters every
cognitive/computational operation *before* it occurs:
1. `index_op`: entrance / command-cache lookup;
2. `bdd_split_op`: BDD support intersection/answers (`_partition_with_tree`, `Read`, `AnonRead`, `Question`);
3. `leaf_eval_op`: value leaf evaluation (1 unit on compiled `tails` hit, 2 units on cold `Purpose.value`);
4. `compile_op`: online branch insertion / folding / command & tail compilation;
5. `guard_verify_op`: joint-support dominance & objection verification;
6. `fallback_op`: pre-certified O(1) conservative safe action & retention contract (`0` BDD reads when `escrow == 0`).

Contract guarantees:
- Budget bounds computation occurrence: `meter.spent <= escrow * WORK_UNITS_PER_CASH` holds before every op;
  `org_fee = ceil(meter.spent / WORK_UNITS_PER_CASH) <= escrow` without post-hoc truncation.
- Non-vanishing partial work: on `BudgetExhausted`, work already executed is still billed to `wallet`,
  and already-certified partial tree branches remain persisted so subsequent steps resume from the cut.
- Unknown preservation: sub-supports not reached before `BudgetExhausted` remain `partial_unknown`
  (`unknown_support != 0`), never fabricated as negative scores or non-existent legal actions.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from itertools import permutations
from time import perf_counter

from ..v_gob.action_domains import Direct, Divide, Queries, merge_score
from ..v_gob.common_objects import Selector, seeds
from ..v_gob.condition_inquiry import Question, exposure, objections
from ..v_gob.condition_study import REPORT, SOURCE, archive, build, load, module
from ..v_gob.purpose import Purpose
from ..v_gob.residual import Branch, Reads, Unformed, bind, follow, grow
from .continuation import compare
from .online_partition import _insert_trace, OnlinePartition

WORK_UNITS_PER_CASH = 8
DEFAULT_MAX_ESCROW = 4
MAINT_UNITS = 2          # Maintenance verification units for reusing an existing conditional entry
COMPILE_UNITS = 1        # Per trace/tail/command compilation write
INDEX_UNITS = 1          # Entrance / command index lookup
BDD_SPLIT_UNITS = 1      # Per BDD `q.answers` / support partition operation
TAIL_HIT_UNITS = 1       # Compiled `tails` leaf lookup
COLD_LEAF_EXTRA_UNITS = 1  # Cold `Purpose.value` leaf evaluation costs `TAIL_HIT_UNITS + COLD_LEAF_EXTRA_UNITS = 2`
GUARD_VERIFY_UNITS = 1   # Joint-support dominance check
FALLBACK_RESERVE_UNITS = 1  # Pre-reserved O(1) conservative retention fallback unit when `escrow > 0`
LEASE_STEPS = 240


class BudgetExhausted(Exception):
    """Raised *before* executing an operation whose cost exceeds remaining pre-locked compute units."""


class ComputeMeter:
    """Strict pre-execution work-unit meter (`0 <= spent <= quota`)."""

    def __init__(self, quota: int, reserve_fallback: int = 0):
        assert quota >= 0 and 0 <= reserve_fallback <= quota
        self.quota = int(quota)
        self.reserve_fallback = int(reserve_fallback)
        self.spent = 0
        self.by_op = Counter()
        self.exhaustions = 0

    @property
    def active_limit(self) -> int:
        return self.quota - self.reserve_fallback

    @property
    def remaining_active(self) -> int:
        return max(0, self.active_limit - self.spent)

    def spend(self, units: int, op: str, allow_reserved: bool = False):
        assert units >= 0
        if units == 0:
            return
        limit = self.quota if allow_reserved else self.active_limit
        if self.spent + units > limit:
            self.exhaustions += 1
            raise BudgetExhausted((op, units, self.spent, limit))
        self.spent += units
        self.by_op[op] += units

    def cash_fee(self) -> int:
        fee = math.ceil(self.spent / WORK_UNITS_PER_CASH) if self.spent > 0 else 0
        # Exact invariant, NEVER truncated via `min(escrow, fee)`:
        assert fee * WORK_UNITS_PER_CASH >= self.spent
        assert self.spent <= self.quota
        return fee


class MeteredRead:
    """BDD lookup wrapper for `Direct` / `retain` charging `bdd_split` BEFORE `q.answers`."""

    def __init__(self, queries: Queries, scope: int, meter: ComputeMeter):
        self.q = queries
        self.scope = scope
        self.meter = meter
        self.assume = None
        self._local_cache = {}

    def __getitem__(self, pair):
        if self.assume:
            if self.assume[0] == pair:
                return self.assume[1]
            if None in pair:
                return None
        if pair in self._local_cache:
            return self._local_cache[pair]
        if pair not in self.q.slots:
            self.meter.spend(BDD_SPLIT_UNITS, 'bdd_split')
        rows = self.q.answers(pair)
        if len(rows) == 1:
            ans = next(iter(rows))
        else:
            self.meter.spend(BDD_SPLIT_UNITS, 'bdd_split')
            parts = {s: m for s, r in rows.items() if (m := self.q.d.combine(r, self.scope, '&'))}
            if len(parts) > 1:
                raise Divide(*parts.values())
            ans = next(iter(parts))
        self._local_cache[pair] = ans
        return ans

    def __contains__(self, pair):
        return self[pair] is not None


class MeteredAnonRead:
    """Anonymous BDD lookup wrapper charging `bdd_split` BEFORE `q.answers` / intersection."""

    def __init__(self, q: Queries, scope: int, inv: dict, meter: ComputeMeter):
        self.q = q
        self.scope = scope
        self.inv = inv
        self.meter = meter
        self.assume = None
        self.trace = {}

    def __getitem__(self, pair):
        if self.assume:
            if self.assume[0] == pair:
                return self.assume[1]
            if None in pair:
                return None
        anon_term = bind(pair, self.inv)
        if anon_term in self.trace:
            return self.trace[anon_term]
        if pair not in self.q.slots:
            self.meter.spend(BDD_SPLIT_UNITS, 'bdd_split')
        rows = self.q.answers(pair)
        if len(rows) == 1:
            ans = next(iter(rows))
        else:
            self.meter.spend(BDD_SPLIT_UNITS, 'bdd_split')
            parts = {s: m for s, r in rows.items() if (m := self.q.d.combine(r, self.scope, '&'))}
            if len(parts) > 1:
                raise Divide(*parts.values())
            ans = next(iter(parts))
        self.trace[anon_term] = ans
        return ans

    def __contains__(self, pair):
        return self[pair] is not None


def _partition_with_tree_metered(q: Queries, live: dict, tree: Branch | None, meter: ComputeMeter):
    """Walk stored branch tree under strict `meter`; return `(cells, missing, unknown_due_to_budget)`.

    If `BudgetExhausted` occurs mid-tree, covered `cells` stay valid and all remaining stack
    supports are returned as `unknown_supports` (never treated as evaluated or impossible).
    """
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
        try:
            pair = bind(node.ask, live)
            if pair not in q.slots:
                meter.spend(BDD_SPLIT_UNITS, 'bdd_split')
            else:
                meter.spend(BDD_SPLIT_UNITS, 'guard_verify')
            answers = q.answers(pair)
        except BudgetExhausted:
            unknown = sup
            for _, rem_sup in todo:
                unknown = join(unknown, rem_sup, '|')
            for m_sup in missing:
                unknown = join(unknown, m_sup, '|')
            return cells, [], unknown
        for ans, r_sup in answers.items():
            sub = join(r_sup, sup, '&')
            if not sub:
                continue
            child = node.edges.get(ans)
            if child is None:
                missing.append(sub)
            else:
                todo.append((child, sub))
    return cells, missing, 0


class StrictBudgetPartition(OnlinePartition):
    """Strict pre-execution metered planner & conditional organization learner (`LC19`)."""

    def __init__(self, *args, billing_mode='strict_org_adaptive', max_escrow=DEFAULT_MAX_ESCROW, **kwargs):
        super().__init__(*args, **kwargs)
        if billing_mode not in ('free_oracle_ref', 'strict_cold', 'strict_org_cut', 'strict_org_adaptive'):
            raise ValueError(billing_mode)
        self.billing_mode = billing_mode
        self.max_escrow = int(max_escrow)
        self._meter: ComputeMeter | None = None
        self._escrow = 0
        self._last_org_fee = 0
        self.step_audits = []

    def conservative_fallback_contract(self, cash: int):
        """Pre-certified O(1) safe idle & affordable slot-retention contract (`0` BDD reads).

        Executability proof:
        - `parents = None`, `ops = ()` -> `act_fee = 0`, `task_fee = 0`.
        - `max_slots = min(p.capacity, max(0, (cash - C.RES) // C.RENT))`.
        - `rent = C.RENT * len(keep) <= cash - C.RES`, so post-step `wallet >= C.RES` always holds.
        """
        assert cash >= self.p.C.RES
        max_slots = min(self.p.capacity, max(0, (cash - self.p.C.RES) // self.p.C.RENT))
        keep = tuple(sorted(self.live)[:max_slots])
        return keep, ()

    def commands(self, mask, cash, g, cue, make):
        if self._meter is not None:
            self._meter.spend(INDEX_UNITS, 'index_op')
        limit = self.p.C.LIMIT - make
        key = g, cue
        for rights, funds, steps, need, minimum, fee, ops in self.code.get(key, ()):
            if mask & ~rights or limit > steps:
                continue
            if ops and (mask & need != need or limit < len(ops)):
                continue
            if not ops and cash > funds:
                continue
            self.stats['interval_extra'] += mask != rights or limit != steps
            if cash < minimum:
                return 0, ()
            return fee, ops
        self.allowed()
        if self._meter is not None:
            self._meter.spend(COMPILE_UNITS, 'compile_op')
        fee, ops = self.uses.answer(mask, cash, g, cue, make)
        required = {a[0] for op in ops if (a := self.p.asset(op)) is not None}
        need = sum(1 << s for s in required)
        self.code.setdefault(key, []).append((mask, cash, limit, need, self.p.C.RES + fee, fee, ops))
        self.stats['commands_formed'] += 1
        return fee, ops

    def value(self, items, cash, make, g, cue, table, offers=None):
        if self._meter is None:
            return super().value(items, cash, make, g, cue, table, offers)
        if self.plain:
            self._meter.spend(TAIL_HIT_UNITS + COLD_LEAF_EXTRA_UNITS, 'leaf_eval')
            return Purpose.value(self, items, cash, make, g, cue, table, offers)

        mask = sum(1 << s for s in items)
        fee, ops = self.commands(mask, cash, g, cue, make)
        left = cash - fee + self.p.C.BONUS * bool(ops)
        key = (mask, left)
        if self.mode == 'separate':
            key += (g, cue, self.phase, make)
        context = self.phase, g, cue, make

        def read(pair):
            i, j = pair
            return table[items[i], items[j]]

        self._meter.spend(TAIL_HIT_UNITS, 'leaf_eval')
        root = self.tails.get(key)
        found = follow(root, read)
        cost = fee + make * self.p.gate
        if found is None:
            self.allowed()
            self._meter.spend(COLD_LEAF_EXTRA_UNITS, 'leaf_eval')
            audit = Reads(read)
            choices = {}
            self.stats['tail_started'] += 1
            result = Purpose.value(self, {i: i for i in items}, cash, make, g, cue, audit, choices)
            assert result[1] == ops
            val_tuple = tuple((k, v[1], v[2], v[3] + cost) for k, v in choices.items())
            self._meter.spend(COMPILE_UNITS, 'compile_op')
            grow(self.tails.setdefault(key, Branch()), audit.trace, val_tuple, self.stamp, context)
            self.stats['tail_formed'] += 1
            self.stats['tail_new_branch'] += root is not None
            if self.phase == 'settle':
                self.record['post_misses'] += 1
            if offers is not None:
                offers.update(choices)
            return result

        self.stats['tail_hit'] += 1
        if found.at < self.t:
            self.stats['prior_tail'] += 1
            self.stats['prior_changed_task'] += found.use[1:3] != (g, cue)
        if self.phase == 'settle':
            self.record['post_hits'] += 1
            self.record['old_hits'] += found.at < self.t
            self.record['pre_reopen'] += 0 <= found.at < self.last_reopen < self.t
            self.record['foreign_post'] += found.at < 0
            self.record['from_preview'] += found.use[0] == 'preview'
        best = None
        for keep, valid, later, neg_rent in found.result:
            score = int(bool(ops)), valid, later, neg_rent - cost
            if offers is not None:
                offers[keep] = score
            if best is None or score > best[0]:
                best = score, ops, keep
        return best

    def _metered_parts(self, q: Queries, price_fn, meter: ComputeMeter):
        """Partition `q.root` under `meter`; stop cleanly on `BudgetExhausted` keeping uncovered unknown."""
        join = q.d.combine
        todo = [q.root]
        covered = 0
        cells = []
        exhausted = False
        while todo:
            support = todo.pop()
            try:
                score = price_fn(MeteredRead(q, support, meter))
            except Divide as branch:
                todo.extend(branch.args)
            except BudgetExhausted:
                exhausted = True
                break
            else:
                cells.append((score, support))
                covered = join(covered, support, '|')
        unknown = join(q.root, covered, '-')
        return cells, unknown, exhausted

    def _plan_cold_metered(self, q: Queries, g, cue, cash: int, meter: ComputeMeter, compile_discarded: bool):
        self.phase = 'preview'
        actions = [None]
        if cash >= self.p.C.RES + self.p.gate:
            actions.extend(permutations(self.live.values(), 2))
        certified_scores = {}
        partial_unknown_actions = []
        total_leaves = 0
        budget_cut = False
        old_plain = self.plain
        self.plain = not self.learn_tails_flag
        try:
            for action in actions:
                row = {}
                cells, unknown_sup, exhausted = self._metered_parts(
                    q, lambda r, a=action: self.price(a, r, g, cue, cash), meter
                )
                for v, scope in cells:
                    merge_score(q.d, row, v, scope)
                    total_leaves += 1
                    if compile_discarded:
                        try:
                            meter.spend(COMPILE_UNITS, 'compile_op')
                        except BudgetExhausted:
                            exhausted = True
                            unknown_sup = q.d.combine(q.root, 0, '|')
                            break
                if unknown_sup == 0 and not exhausted:
                    certified_scores[action] = row
                else:
                    partial_unknown_actions.append((action, int(unknown_sup != 0)))
                    budget_cut = True
                    break
        finally:
            self.plain = old_plain

        self.stats['metered_leaves'] += total_leaves
        if partial_unknown_actions:
            self.stats['partial_unknown_actions'] += len(partial_unknown_actions)
        if budget_cut:
            self.stats['budget_exhausted_plan'] += 1

        if len(certified_scores) == len(actions):
            try:
                meter.spend(GUARD_VERIFY_UNITS, 'guard_verify')
                return q.decide(certified_scores, True), dict(
                    status='complete', unknown_actions=0, leaves=total_leaves
                )
            except BudgetExhausted:
                self.stats['budget_exhausted_plan'] += 1

        # Partial budget cut: uncovered actions remain UNKNOWN (not negative).
        # Among fully certified actions (always evaluate `None` first!), only choose a certified
        # action if `None` and `act` are certified and `compare` proves strict/weak dominance on `q.root`.
        if len(certified_scores) >= 2:
            try:
                meter.spend(GUARD_VERIFY_UNITS, 'guard_verify')
                verdict = compare(q.root, q.d.combine, certified_scores)
                if verdict.accepted:
                    return (verdict.program, True, 0), dict(
                        status='partial_certified', unknown_actions=len(actions) - len(certified_scores), leaves=total_leaves
                    )
            except BudgetExhausted:
                pass
        self.stats['fallback_safe_plan'] += 1
        return (None, False, 0), dict(
            status='fallback_partial_unknown',
            unknown_actions=len(actions) - len(certified_scores),
            leaves=total_leaves,
        )

    def _plan_online_metered(self, q: Queries, g, cue, cash: int, now: int, meter: ComputeMeter):
        self.phase = 'preview'
        try:
            key = self.entrance(g, cue, cash)
        except BudgetExhausted:
            self.stats['budget_exhausted_plan'] += 1
            self.stats['fallback_safe_plan'] += 1
            return (None, False, 0), dict(status='fallback_entrance_budget', unknown_actions=1, leaves=0)
        except Unformed:
            self.stats['fallback_entry'] += 1
            return self._plan_cold_metered(q, g, cue, cash, meter, compile_discarded=False)

        join = q.d.combine
        anon_actions = [None]
        if cash >= self.p.C.RES + self.p.gate:
            anon_actions.extend(permutations(self.live, 2))

        entry = self.cond_bank.get(key)
        had_entry = entry is not None
        was_partial_entry = bool(entry and entry.get('partial', False))
        if had_entry:
            try:
                meter.spend(MAINT_UNITS, 'org_maint')
            except BudgetExhausted:
                self.stats['budget_exhausted_plan'] += 1
                self.stats['fallback_safe_plan'] += 1
                return (None, False, 0), dict(status='fallback_maint_budget', unknown_actions=len(anon_actions), leaves=0)
        trees = entry['trees'] if had_entry else {}
        inv = {h: s for s, h in self.live.items()}
        certified_offers = {}
        unknown_by_action = {}
        reused_leaf_hit = False
        invoked_solver = False
        budget_cut = False
        solved_leaves = 0

        old_plain = self.plain
        self.plain = not self.learn_tails_flag
        try:
            for anon_a in anon_actions:
                act = None if anon_a is None else bind(anon_a, self.live)
                tree = trees.get(anon_a)
                cells, missing, tree_unknown = _partition_with_tree_metered(q, self.live, tree, meter)
                if cells:
                    reused_leaf_hit = True
                if tree_unknown:
                    unknown_by_action[anon_a] = tree_unknown
                    budget_cut = True
                    break
                if missing:
                    invoked_solver = True
                    if tree is None:
                        tree = Branch()
                    todo = list(missing)
                    while todo:
                        sub = todo.pop()
                        reader = MeteredAnonRead(q, sub, inv, meter)
                        try:
                            score = Direct.price(self, act, reader, g, cue, cash)
                            meter.spend(COMPILE_UNITS, 'compile_op')
                        except Divide as branch:
                            for b_sub in branch.args:
                                sub_b = join(b_sub, sub, '&')
                                if sub_b:
                                    todo.append(sub_b)
                        except BudgetExhausted:
                            rem_unknown = sub
                            for r_sub in todo:
                                rem_unknown = join(rem_unknown, r_sub, '|')
                            unknown_by_action[anon_a] = rem_unknown
                            budget_cut = True
                            break
                        else:
                            solved_leaves += 1
                            self.stats['online_price_leaves'] += 1
                            self.stats['metered_leaves'] += 1
                            cells[score] = join(cells.get(score, 0), sub, '|')
                            items = list(reader.trace.items())
                            tree, _ = _insert_trace(tree, items, 0, score, now, self.stats)
                    # Persist partial or complete `tree` immediately so paid partial work is NEVER lost!
                    trees[anon_a] = tree
                    if budget_cut:
                        break
                else:
                    trees[anon_a] = tree

                union_cov = 0
                for reg in cells.values():
                    assert not join(union_cov, reg, '&')
                    union_cov = join(union_cov, reg, '|')
                assert union_cov == q.root
                certified_offers[act] = cells
        finally:
            self.plain = old_plain

        # Persist any paid branches (including partial progress!) for interrupted recovery.
        if trees:
            is_partial = budget_cut or (len(certified_offers) < len(anon_actions))
            if not had_entry:
                self.cond_bank[key] = dict(
                    trees=trees, born=now, expires=now + self.lease_steps, hits=0, partial=is_partial,
                )
                self.stats['cond_programs_born'] += 1
                if is_partial:
                    self.stats['cond_partial_saved'] += 1
            else:
                entry['expires'] = now + self.lease_steps
                entry['partial'] = is_partial
                if reused_leaf_hit:
                    entry['hits'] += 1
                    self.stats['cond_maint_calls'] += 1
                if was_partial_entry and reused_leaf_hit:
                    self.stats['resumed_from_partial'] += 1
                    if not is_partial:
                        self.stats['completed_after_partial'] += 1

        if budget_cut:
            self.stats['budget_exhausted_plan'] += 1
            self.stats['partial_unknown_actions'] += len(anon_actions) - len(certified_offers)
            if len(certified_offers) >= 2:
                try:
                    meter.spend(GUARD_VERIFY_UNITS, 'guard_verify')
                    verdict = compare(q.root, join, certified_offers)
                    if verdict.accepted:
                        return (verdict.program, True, 0), dict(
                            status='partial_certified',
                            unknown_actions=len(anon_actions) - len(certified_offers),
                            leaves=solved_leaves,
                        )
                except BudgetExhausted:
                    pass
            self.stats['fallback_safe_plan'] += 1
            return (None, False, 0), dict(
                status='fallback_partial_unknown',
                unknown_actions=len(anon_actions) - len(certified_offers),
                leaves=solved_leaves,
            )

        if not invoked_solver:
            self.stats['cond_full_hit'] += 1
            self.record['entry'] = -2
        elif reused_leaf_hit:
            self.stats['cond_partial_hit'] += 1

        try:
            meter.spend(GUARD_VERIFY_UNITS, 'guard_verify')
            verdict = compare(q.root, join, certified_offers)
            if verdict.accepted:
                self.stats['cond_common_selected'] += 1
                return (verdict.program, True, 0), dict(status='complete_common', unknown_actions=0, leaves=solved_leaves)
            # Meter `Question.decide` objection/exposure BDD checks!
            meter.spend(BDD_SPLIT_UNITS * max(1, len(certified_offers) // 2), 'guard_verify')
            inquiry = Question(q.relations)
            inquiry.tick, inquiry.audit, inquiry.intervene = self.t, self.audit, self.probe
            decision = inquiry.decide(certified_offers, True)
            self.stats['cond_conflict_resumed'] += 1
            return decision, dict(status='complete_conflict', unknown_actions=0, leaves=solved_leaves)
        except BudgetExhausted:
            self.stats['budget_exhausted_plan'] += 1
            self.stats['fallback_safe_plan'] += 1
            return (None, False, 0), dict(status='fallback_decide_budget', unknown_actions=0, leaves=solved_leaves)

    def _retain_metered(self, q: Queries, g, cue, cash_after_act: int, made: int, meter: ComputeMeter):
        """Meter post-action retention; on `BudgetExhausted` spend the 1 reserved fallback unit."""
        self.phase = 'settle'

        def price(r):
            choices = {}
            _, ops, _ = self.value(self.live, cash_after_act, made, g, cue, r, choices)
            return choices, ops

        old_plain = self.plain
        self.plain = not self.learn_tails_flag
        try:
            cells, unknown_sup, exhausted = self._metered_parts(q, price, meter)
            if not exhausted and unknown_sup == 0:
                scores = {}
                last_ops = ()
                for (choices, ops), scope in cells:
                    last_ops = ops
                    for keep, score in choices.items():
                        merge_score(q.d, scores.setdefault(keep, {}), score, scope)
                meter.spend(GUARD_VERIFY_UNITS, 'guard_verify')
                keep, shared, _ = q.decide(scores, False)
                return keep, shared, last_ops, False
        except (BudgetExhausted, Unformed):
            pass
        finally:
            self.plain = old_plain

        # Spend pre-reserved fallback unit for O(1) conservative retention contract.
        meter.spend(FALLBACK_RESERVE_UNITS, 'fallback_op', allow_reserved=True)
        self.stats['fallback_safe_retain'] += 1
        keep, ops = self.conservative_fallback_contract(cash_after_act)
        return keep, True, ops, True

    def select(self, t, g, cue, cash, held):
        self.live.pop(self.losses.get(t), None)
        self.step_clock[0] += 1
        now = self._clock()
        self._purge_expired(now)
        self.learn_tails_flag = not self.sealed

        self.t = t
        self.stamp = -1 if self.mode == 'teacher' else t
        self.record = dict(
            t=t, entry=None, post_hits=0, old_hits=0, post_misses=0,
            from_preview=0, composed=False, pre_reopen=0, foreign_post=0,
        )
        before_cmd = self.stats['commands_formed']
        opened = self.relations.reopens

        if self.billing_mode == 'free_oracle_ref':
            self._meter = None
            self._escrow = 0
            q = Queries(self.relations)
            parents, shared, split = OnlinePartition.plan(self, q, g, cue, cash)
            self.step_clock[0] -= 1  # undo double increment from OnlinePartition.plan
            counts = q.counts(parents)
            receipt, self.build_fee = None, 0
            if parents is not None:
                self.build_fee = self.p.gate
                receipt = self.issue(t, parents)
                self.relations.observe(t, receipt, parents)
                self.live[receipt] = t
                q = Queries(self.relations)
            keep, shared_keep, ops = OnlinePartition.retain(self, q, g, cue, cash - self.build_fee, int(bool(parents)))
            self.active = {s: Selector(seeds()[s].table, h) for s, h in self.live.items()}
            self.live = {s: self.live[s] for s in keep}
            self.log.append(dict(
                t=t, before=sum(counts.values()), after=self.relations.width,
                shared=shared, shared_keep=shared_keep, split=split,
                parents=parents, receipt=receipt, keep=keep, writes=[],
                counts=Counter(counts),
            ))
            return ops, ()

        # Strict pre-execution escrow & meter setup!
        avail_cash = max(0, cash - self.p.C.RES)
        self._escrow = min(self.max_escrow, avail_cash)
        plan_cash = cash - self._escrow

        # Case 0: `escrow == 0` -> ZERO BDD queries (`Queries` not even touched!), O(1) fallback contract!
        if self._escrow == 0:
            self._meter = ComputeMeter(0, reserve_fallback=0)
            self._last_org_fee = 0
            self.build_fee = 0
            self.stats['zero_escrow_safe_fallback'] += 1
            keep, ops = self.conservative_fallback_contract(cash)
            self.active = {s: Selector(seeds()[s].table, h) for s, h in self.live.items()}
            self.live = {s: self.live[s] for s in keep}
            width = self.relations.width
            self.log.append(dict(
                t=t, before=width, after=width,
                shared=False, shared_keep=True, split=0,
                parents=None, receipt=None, keep=keep, writes=[],
                counts=Counter({None: width}),
            ))
            self.step_audits.append(dict(
                t=t, escrow=0, spent_units=0, org_fee=0, status='zero_escrow_fallback',
                unknown_actions=1 + int(len(self.live) >= 2), retain_fallback=True,
            ))
            self.records.append(self.record)
            return ops, ()

        meter = ComputeMeter(
            quota=self._escrow * WORK_UNITS_PER_CASH,
            reserve_fallback=FALLBACK_RESERVE_UNITS,
        )
        self._meter = meter
        try:
            q = Queries(self.relations)
            if self.billing_mode == 'strict_cold':
                (parents, shared, split), p_info = self._plan_cold_metered(
                    q, g, cue, plan_cash, meter, compile_discarded=False
                )
            elif self.billing_mode == 'strict_org_cut':
                (parents, shared, split), p_info = self._plan_cold_metered(
                    q, g, cue, plan_cash, meter, compile_discarded=True
                )
            else:
                (parents, shared, split), p_info = self._plan_online_metered(
                    q, g, cue, plan_cash, now, meter
                )

            act_fee = 0
            receipt = None
            if parents is not None:
                act_fee = self.p.gate
                receipt = self.issue(t, parents)
                self.relations.observe(t, receipt, parents)
                self.live[receipt] = t
                q = Queries(self.relations)

            # Retention runs on the SAME meter before final fee settlement so total `spent <= quota`!
            # Conservative cash passed to `retain` assumes full `escrow` might be consumed, guaranteeing
            # `left - rent >= C.RES` even if `retain` uses remaining meter units!
            keep, shared_keep, ops, retain_fb = self._retain_metered(
                q, g, cue, plan_cash - act_fee, int(bool(parents)), meter
            )
            org_fee = meter.cash_fee()
            # HARD INVARIANT: `org_fee <= self._escrow` WITHOUT `min(self._escrow, ...)` truncation!
            assert org_fee <= self._escrow, (org_fee, self._escrow, meter.spent, meter.quota)
            assert (meter.spent == 0) == (org_fee == 0)

            self._last_org_fee = org_fee
            self.build_fee = act_fee + org_fee
            self.stats['wallet_total_org_fee'] += org_fee
            self.stats['metered_units_total'] += meter.spent
            for op_k, op_v in meter.by_op.items():
                self.stats[f'units_{op_k}'] += op_v

            self.active = {s: Selector(seeds()[s].table, h) for s, h in self.live.items()}
            self.live = {s: self.live[s] for s in keep}
            width = self.relations.width
            self.log.append(dict(
                t=t, before=width, after=width,
                shared=shared, shared_keep=shared_keep, split=split,
                parents=parents, receipt=receipt, keep=keep, writes=[],
                counts=Counter({None: width}),
            ))
            self.step_audits.append(dict(
                t=t, escrow=self._escrow, spent_units=meter.spent, org_fee=org_fee,
                status=p_info['status'], unknown_actions=p_info['unknown_actions'],
                retain_fallback=retain_fb,
            ))
            r = self.record
            r['reopen'] = self.relations.reopens > opened
            if r['reopen']:
                self.last_reopen = t
            r['closed'] = (
                r['entry'] is not None and not r['post_misses']
                and self.stats['commands_formed'] == before_cmd
            )
            self.records.append(r)
            return ops, ()
        finally:
            self._meter = None


def verify_interrupted_partial_recovery_counterexample():
    """Tight-budget (`escrow=0` and `max_escrow=2` = 16 work units) counterexample audit:
    1. `escrow=0` executes 0 units (`spent_units == 0`), 0 BDD splits, 0 fee.
    2. `max_escrow=2` interrupts multi-action solves mid-way (`BudgetExhausted`), STILL charges
       `org_fee >= 1` for already-executed units (no vanishing compute), keeps uncovered actions
       `unknown_actions > 0`, persists partial branch trees, and resumes from those saved partial
       branches on subsequent ticks!
    """
    all_rows = json.loads(REPORT.read_bytes())['rows']
    old = json.loads(SOURCE.read_bytes())['methods']
    cases = [c for c in all_rows if c['world'] == 'uniform' and c['seed'] >= 27208][:3]
    with archive(module) as m:
        C = m.C
        prior = load(old['uniform'])
        sched0 = C.run(C.Planner('uniform', 'cold'), 'uniform', 'cold', cases[0]['seed'])['rows']

        # 1. Zero-escrow hard lock: zero compute occurs!
        b_zero = build(C, cases[0], 'frozen')
        zero_actor = StrictBudgetPartition(
            b_zero.uses, list(b_zero.live), b_zero.losses, b_zero.issue,
            mode='frozen', bank={}, billing_mode='strict_org_adaptive',
            max_escrow=0, lease_steps=LEASE_STEPS, use_starts=False, learn_tails=True,
        )
        zero_actor.share(prior[0], ({}, {}, {}))
        f_zero = zero_actor.p.play(sched0, makers=zero_actor)
        assert zero_actor.stats['metered_units_total'] == 0
        assert zero_actor.stats['wallet_total_org_fee'] == 0
        assert zero_actor.stats['zero_escrow_safe_fallback'] == len(sched0)
        assert all(st['wallet'] >= C.RES for st in f_zero['trace'])

        # 2. Tight 2-cash-unit (`16` work units) interrupted partial solve & multi-stream recovery!
        tight_bank, tight_tails, tight_code = {}, {}, {}
        agg = Counter()
        total_cert = 0
        for case in cases:
            sched = C.run(C.Planner('uniform', 'cold'), 'uniform', 'cold', case['seed'])['rows']
            b_tight = build(C, case, 'frozen')
            tight_actor = StrictBudgetPartition(
                b_tight.uses, list(b_tight.live), b_tight.losses, b_tight.issue,
                mode='frozen', bank=tight_bank, billing_mode='strict_org_adaptive',
                max_escrow=2, lease_steps=LEASE_STEPS, use_starts=False, learn_tails=True,
            )
            tight_actor.share(prior[0], ({}, tight_tails, tight_code))
            f_tight = tight_actor.p.play(sched, makers=tight_actor)
            total_cert += f_tight['stats']['cert']
            agg.update(tight_actor.stats)
            for aud in tight_actor.step_audits:
                assert aud['spent_units'] <= aud['escrow'] * WORK_UNITS_PER_CASH
                if aud['spent_units'] > 0:
                    assert aud['org_fee'] >= 1
            assert all(st['wallet'] >= C.RES for st in f_tight['trace'])

        assert agg['budget_exhausted_plan'] > 0
        assert agg['partial_unknown_actions'] > 0
        assert agg['resumed_from_partial'] > 0
        C.Planner.solve.cache_clear()
        return dict(
            zero_escrow_steps=zero_actor.stats['zero_escrow_safe_fallback'],
            zero_escrow_units=zero_actor.stats['metered_units_total'],
            tight_streams=len(cases),
            tight_max_escrow=2,
            tight_budget_exhausted_steps=agg['budget_exhausted_plan'],
            tight_partial_saved=agg['cond_partial_saved'],
            tight_resumed_from_partial=agg['resumed_from_partial'],
            tight_completed_after_partial=agg['completed_after_partial'],
            tight_partial_unknown_actions=agg['partial_unknown_actions'],
            tight_cert=total_cert,
            tight_org_fee=agg['wallet_total_org_fee'],
        )


def run():
    t0 = perf_counter()
    counterexample_audit = verify_interrupted_partial_recovery_counterexample()

    all_rows = json.loads(REPORT.read_bytes())['rows']
    old = json.loads(SOURCE.read_bytes())['methods']
    arms = ('free_oracle_ref', 'strict_cold', 'strict_org_cut', 'strict_org_adaptive')
    totals = {arm: Counter() for arm in arms}
    worlds_out = {}
    witnesses = []

    with archive(module) as m:
        C = m.C
        for world in sorted(old):
            prior = load(old[world])
            train_cases = [r for r in all_rows if r['world'] == world and r['seed'] < 27208]
            held_cases = [r for r in all_rows if r['world'] == world and r['seed'] >= 27208]
            train_sched = {s: C.run(C.Planner(world, 'cold'), world, 'cold', s)['rows'] for s in range(27200, 27208)}
            held_sched = {s: C.run(C.Planner(world, 'cold'), world, 'cold', s)['rows'] for s in range(27208, 27216)}

            world_res = {}
            per_case_held = {arm: [] for arm in arms}
            for arm_name in arms:
                bank = {}
                tails, code = {}, {}
                clock = [0]
                t_sum = Counter()

                def play_split(cases, sched_map, record_held=False):
                    for case in cases:
                        sched = sched_map[case['seed']]
                        base = build(C, case, 'frozen')
                        actor = StrictBudgetPartition(
                            base.uses, list(base.live), base.losses, base.issue,
                            mode='frozen', bank=bank, billing_mode=arm_name,
                            max_escrow=DEFAULT_MAX_ESCROW, lease_steps=LEASE_STEPS,
                            step_clock=clock, use_starts=False, learn_tails=True,
                        )
                        actor.share(prior[0], ({}, tails, code))
                        flow = actor.p.play(sched, makers=actor)
                        assert all(st['wallet'] >= C.RES for st in flow['trace'])
                        if record_held:
                            per_case_held[arm_name].append((case, flow, actor.log))
                            t_sum['streams'] += 1
                            t_sum['steps'] += len(actor.log)
                            t_sum['cost'] += flow['stats']['cost']
                            t_sum['cert'] += flow['stats']['cert']
                            t_sum['make'] += flow['stats']['make']
                            t_sum['reuse'] += flow['stats']['reuse']
                            t_sum['paid'] += sum(bool(x['parents']) for x in actor.log)
                            for k in (
                                'wallet_total_org_fee', 'metered_units_total', 'metered_leaves',
                                'units_index_op', 'units_bdd_split', 'units_leaf_eval',
                                'units_compile_op', 'units_guard_verify', 'units_org_maint',
                                'units_fallback_op', 'budget_exhausted_plan',
                                'partial_unknown_actions', 'resumed_from_partial',
                                'completed_after_partial', 'fallback_safe_plan',
                                'fallback_safe_retain', 'zero_escrow_safe_fallback',
                                'cond_full_hit', 'cond_partial_hit', 'cond_programs_born',
                                'tail_hit', 'tail_formed', 'commands_formed',
                            ):
                                t_sum[k] += actor.stats[k]

                play_split(train_cases, train_sched, record_held=False)
                play_split(held_cases, held_sched, record_held=True)
                t_sum['surviving_entries'] = len(bank)
                world_res[arm_name] = dict(t_sum)
                totals[arm_name].update(t_sum)

            for (c_cold, f_cold, _), (c_cut, f_cut, _), (c_org, f_org, _) in zip(
                per_case_held['strict_cold'], per_case_held['strict_org_cut'], per_case_held['strict_org_adaptive'], strict=True
            ):
                assert (c_cold['seed'], c_cold['law'], c_cold['start']) == (c_org['seed'], c_org['law'], c_org['start'])
                if f_org['stats']['cert'] > f_cold['stats']['cert']:
                    witnesses.append(dict(
                        world=world, seed=c_org['seed'], law=c_org['law'], start=c_org['start'],
                        cold_cert=f_cold['stats']['cert'], cut_cert=f_cut['stats']['cert'], org_cert=f_org['stats']['cert'],
                        cold_cost=f_cold['stats']['cost'], cut_cost=f_cut['stats']['cost'], org_cost=f_org['stats']['cost'],
                    ))

            C.Planner.solve.cache_clear()
            worlds_out[world] = world_res
            print(
                f"{world:10s} free={world_res['free_oracle_ref']['cert']}/{world_res['free_oracle_ref']['cost']} "
                f"cold={world_res['strict_cold']['cert']}/{world_res['strict_cold']['cost']} "
                f"cut={world_res['strict_org_cut']['cert']}/{world_res['strict_org_cut']['cost']} "
                f"org={world_res['strict_org_adaptive']['cert']}/{world_res['strict_org_adaptive']['cost']} "
                f"(org_fee={world_res['strict_org_adaptive']['wallet_total_org_fee']}, "
                f"exhausted={world_res['strict_org_adaptive']['budget_exhausted_plan']}, "
                f"resumed={world_res['strict_org_adaptive']['resumed_from_partial']})",
                flush=True,
            )

    seconds = round(perf_counter() - t0, 4)
    files = {p.name: sha256(p.read_bytes()).hexdigest()
             for p in [Path(__file__), Path(__file__).with_name('online_partition.py'), SOURCE, REPORT]}
    return dict(
        schema=1,
        seconds=seconds,
        work_units_per_cash=WORK_UNITS_PER_CASH,
        max_escrow=DEFAULT_MAX_ESCROW,
        counterexample_audit=counterexample_audit,
        totals={k: dict(v) for k, v in totals.items()},
        worlds=worlds_out,
        cert_gain_witnesses=witnesses[:12],
        total_cert_gain_streams=len(witnesses),
        files=files,
    )


def main():
    if not __debug__:
        raise RuntimeError('assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = run()
    print('STRICT_BUDGET_COUNTEREXAMPLE:', json.dumps(out['counterexample_audit'], ensure_ascii=False))
    print('STRICT_BUDGET_TOTALS:', json.dumps(out['totals'], indent=2, ensure_ascii=False))
    print('CERT_GAIN_STREAMS_VS_COLD:', out['total_cert_gain_streams'])
    with args.output.open('w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
