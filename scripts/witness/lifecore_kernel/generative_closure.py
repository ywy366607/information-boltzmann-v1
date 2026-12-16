"""LC02 / LC04 / LC06 / LC09 / LC10 / LC11 / LC12 / LC13 / LC14 / LC15 / LC18 / LC19 / LC21:
Unified generative continuation substrate (`kind='continuation'`) inside `Material`.

Dissolves three separate organ mechanisms (`counterfactual`, `revision_scope`, `plan_region`)
into one conditioned, executable, regenerable continuation relation:
    p : x --[D_p, C_p]--> y
sharing:
1. One durable `Organization(kind='continuation', ...)` schema in `Material`;
2. Real `Material.produce(Step(name, uses, Phase(guard, debit), makes, emit))` execution
   with zero dummy `lambda: True` emitters and explicit compilation fees;
3. Shared `LC13/14` public conditional policy trees, `Step.pull` + `Need.both` backward
   resource pullback, and strict interior belief-region merging (`0 < lo <= hi < 1000`);
4. Cross-continuation capability dependencies (`RIGHT_PREFIX_STATE`, `RIGHT_POLICY_SCOPE`,
   `RIGHT_DUTY_PLAN`) enabling lower downstream formation/reserve cost and regeneration;
5. Causal triadic learning admission `Q(e | H_t) = E_{c_use ~ P(. | H_t)}[Delta(e, c_birth, c_use)]`
   with zero future leak, unknown-context protection in `discover`, symmetric shadow
   counterfactual verification on skipped (`postgate`) edits to prevent self-confirmation
   lock-in, and V20.6/9 4-mask joint edit variation (`Gamma_12` + Shapley attribution).
"""
from fractions import Fraction
from hashlib import sha256
import json
import math

import numpy as np

from ..v_gob.condition_discovery import discover
from ..v_gob.production import Step
from ..v_gob.requirements import Phase, Stock, one
from .continuation import first_common, contract_expected
from .paid_program import ROWS, body_type as base_body_type, common_prefix, contract, quotient, row_data
from .unified_material import Material, Organization, digest, pack, prefix_digest, prev_class

CLOSURE_MODEL = 'lifecore_generative_closure_v1'

# Cross-continuation public capability rights in `Stock(tools, cash)` (`LC15 / LC18`).
RIGHT_PREFIX_STATE = 1   # Certified prefix state (`archive` or `alt_state` continuation)
RIGHT_POLICY_SCOPE = 2   # Certified `edit_policy` continuation active in `Material`
RIGHT_DUTY_PLAN = 4      # Certified `duty_plan` continuation active in `Material`

# Explicit continuation fees (zero hidden/unbilled compilation!).
ALT_BIRTH_FEE = 10
ALT_MAINT_FEE = 4
PLAN_CERT_COLD_FEE = 2
PLAN_REPLAY_FEE = 1
COMPILE_WITH_PREFIX_FEE = 1
COMPILE_COLD_FEE = 3

# Physical memory ceiling only (never used as core decision heuristic; active retention is governed by rent + Step.pull).
PHYS_MAX_CONTINUATIONS = 24
BELIEF_SCALE = 1000
QUANT_SCALE = 1_000_000

SOURCES = ('contract', 'history')
PREV_CLASSES = ('init', 'ascii', 'utf8')
EDIT_DIRS = ('d0_pos', 'd0_neg')


def edit_dir_label(delta: np.ndarray) -> str:
    """Public discrete direction coordinate of a 2D parameter edit vector."""
    return 'd0_pos' if float(delta[0]) >= 0.0 else 'd0_neg'


def dyadic_anchor(b: int) -> int:
    """Fixed LC14 dyadic interior anchor (`0` and `1000` boundary supports stay separate)."""
    assert 0 <= b <= BELIEF_SCALE
    if b in (0, BELIEF_SCALE):
        return b
    if b < 250:
        return 250
    if b < 500:
        return 500
    if b == 500:
        return 250
    if b > 750:
        return 750
    if b > 500:
        return 500
    raise AssertionError(b)


def tree_shape(t):
    """Strip ONLY branch probabilities, keeping action, mark, reward, guard, debit, and subtrees (`LC14`)."""
    if t is None:
        return None
    act, edges = t
    return [act, [[m, r_str, int(guard), int(debit), tree_shape(child)] for m, _p, r_str, guard, debit, child in edges]]


def tree_nodes(t) -> int:
    return 0 if t is None else 1 + sum(tree_nodes(e[5]) for e in t[1])


def pull_tree(t, safe_floor: int) -> int:
    """Recursive backward `Step.pull` + `Need.both` cash requirement across all branches (`LC13`)."""
    if t is None:
        return int(safe_floor)
    act, edges = t
    need = one()
    for _mark, _p_str, _r_str, guard, debit, child in edges:
        tail_cash = pull_tree(child, safe_floor)
        d = Step(act, 0, Phase(int(guard), int(debit)), 0, lambda: None).pull(Stock(0, tail_cash))
        need = need.both(one(d.tools, d.cash))
    assert len(need.minima) == 1
    return int(need.minima[0].cash)


def eval_tree(t) -> Fraction:
    """Exact rational expected value of a public conditional continuation tree."""
    if t is None:
        return Fraction(0)
    return contract_expected(
        Fraction(0), ((Fraction(p), (r, child)) for _, p, r, _, _, child in t[1]),
        lambda post: Fraction(post[0]) + eval_tree(post[1]))


def project_public_word(t, safe_floor):
    """Joint (net value, entry requirement) of ONE fixed public word.

    Rewards in this representation are already net of the debit. Each
    public outcome pulls its own actual suffix; the worst entry demand,
    not expected cash, protects every branch. Zero-mass edges preserve
    the historical pull_tree contract. No successor choices are invented.
    """
    if t is None:
        return Fraction(0), int(safe_floor)
    act, edges = t
    value, demand = Fraction(0), Stock()
    for _, mass, reward, guard, debit, child in edges:
        tail_value, tail_cash = project_public_word(child, safe_floor)
        step = Step(act, 0, Phase(int(guard), int(debit)), 0, None)
        demand = demand.both_tests(step.pull(Stock(0, tail_cash)))
        value += Fraction(mass) * (Fraction(reward) + tail_value)
    return value, demand.cash


def instantiate_shape(sh, menu_at_b: dict):
    """Replay a stored policy tree shape against the legal public menu at belief `b` (`LC14` contract)."""
    if sh is None:
        return None
    act, sh_edges = sh
    if act not in menu_at_b:
        return None
    menu_edges = menu_at_b[act]
    if len(menu_edges) != len(sh_edges):
        return None
    rebuilt = []
    for (m_cur, p_cur, r_cur, g_cur, d_cur, child_menu_fn), (m_sh, r_sh, g_sh, d_sh, child_sh) in zip(
        menu_edges, sh_edges, strict=True
    ):
        if (m_cur, str(r_cur), int(g_cur), int(d_cur)) != (m_sh, str(r_sh), int(g_sh), int(d_sh)):
            return None
        sub_menu = child_menu_fn() if child_menu_fn is not None else {}
        child_inst = instantiate_shape(child_sh, sub_menu) if child_sh is not None else None
        if (child_sh is not None) and (child_inst is None):
            return None
        rebuilt.append([m_cur, str(p_cur), str(r_cur), int(g_cur), int(d_cur), child_inst])
    return [act, rebuilt]


def solve_public_menu(menu_at_b: dict, action_order: tuple[str, ...]):
    """Exact endpoint Bellman maximization over legal public trees with base-preserving tie-break."""
    best_tree = None
    best_val = None
    for act in action_order:
        if act not in menu_at_b:
            continue
        edges = []
        for mark, p_frac, r_frac, guard, debit, child_menu_fn in menu_at_b[act]:
            if child_menu_fn is None:
                child_tree = None
            else:
                child_tree, _ = solve_public_menu(child_menu_fn(), action_order)
            edges.append([mark, str(p_frac), str(r_frac), int(guard), int(debit), child_tree])
        cand_tree = [act, edges]
        cand_val = eval_tree(cand_tree)
        if best_val is None or cand_val > best_val:
            best_val = cand_val
            best_tree = cand_tree
    assert best_tree is not None and best_val is not None
    return best_tree, best_val


def solve_projected_public_menu(menu_at_b, action_order, safe_floor):
    """The existing fixed public policy choice and its resource projection.

    For each candidate, recursively select the same public continuation as
    solve_public_menu, then contract the selected child value AND demand.
    The objective and earlier-action tie rule are unchanged. This is a
    conditional certificate: stock admission remains a separate check,
    not a claim that the unconditional best policy can be paid.
    """
    best = None
    for act in action_order:
        if act not in menu_at_b:
            continue
        edges, value, demand = [], Fraction(0), Stock()
        for mark, mass, reward, guard, debit, child_fn in menu_at_b[act]:
            child, child_value, child_need = (
                (None, Fraction(0), int(safe_floor)) if child_fn is None
                else solve_projected_public_menu(child_fn(), action_order, safe_floor)
            )
            edges.append([mark, str(mass), str(reward), int(guard), int(debit), child])
            step = Step(act, 0, Phase(int(guard), int(debit)), 0, None)
            demand = demand.both_tests(step.pull(Stock(0, child_need)))
            value += Fraction(mass) * (Fraction(reward) + child_value)
        if best is None or value > best[1]:
            best = ([act, edges], value, demand.cash)
    assert best is not None
    return best


def certify_public_tree(menu_fn, action_order: tuple[str, ...], b: int, safe_floor: int,
                        context_sig: str, extra_anchor: bool = True):
    """Compile and certify an `LC13/14` conditional continuation certificate at belief `b`."""
    assert 0 <= b <= BELIEF_SCALE
    menu_b = menu_fn(b)
    t_b, val_b = solve_public_menu(menu_b, action_order)
    sh_b = tree_shape(t_b)
    need_b = pull_tree(t_b, safe_floor)
    anchors = [dict(b=int(b), value=str(val_b))]
    lo = hi = int(b)

    if extra_anchor and 0 < b < BELIEF_SCALE:
        a = dyadic_anchor(b)
        if a != b and 0 < a < BELIEF_SCALE:
            menu_a = menu_fn(a)
            if set(menu_a) == set(menu_b):
                t_a, val_a = solve_public_menu(menu_a, action_order)
                inst_a = instantiate_shape(sh_b, menu_a)
                if inst_a is not None:
                    need_inst = pull_tree(inst_a, safe_floor)
                    # Require identical optimal action/shape, value optimality, AND identical `Step.pull` protection!
                    if eval_tree(inst_a) == val_a and tree_shape(t_a) == sh_b and need_inst == need_b:
                        lo, hi = sorted((int(b), int(a)))
                        anchors = [
                            dict(b=lo, value=str(val_b if lo == b else val_a)),
                            dict(b=hi, value=str(val_a if hi == a else val_b)),
                        ]

    return dict(
        context_sig=context_sig,
        lo=lo,
        hi=hi,
        action=sh_b[0],
        shape=sh_b,
        tree=t_b,
        need=need_b,
        proof_nodes=tree_nodes(t_b),
        value=str(val_b),
        anchors=anchors,
    )


def merge_interior_region(cert_new: dict, cert_old: dict) -> tuple[dict, bool]:
    """LC14 convex belief-region merge: ONLY interior supports `(0, 1000)` with identical
    context contract, full policy tree shape (menu/rewards/fees), and `Step.pull` `need` can merge.
    Boundary supports `0` and `1000` NEVER merge with interior regions.
    """
    if (
        cert_new['context_sig'] != cert_old['context_sig']
        or cert_new['shape'] != cert_old['shape']
        or cert_new['need'] != cert_old['need']
    ):
        return cert_new, False
    if not (0 < cert_new['lo'] <= cert_new['hi'] < BELIEF_SCALE and 0 < cert_old['lo'] <= cert_old['hi'] < BELIEF_SCALE):
        return cert_new, False
    ends = {int(e['b']): e for e in cert_old['anchors'] + cert_new['anchors']}
    lo = min(int(cert_new['lo']), int(cert_old['lo']))
    hi = max(int(cert_new['hi']), int(cert_old['hi']))
    merged = dict(
        cert_new,
        lo=lo,
        hi=hi,
        anchors=[ends[x] for x in sorted({lo, hi}) if x in ends] or cert_new['anchors'],
    )
    return merged, (lo != cert_new['lo'] or hi != cert_new['hi'] or lo != cert_old['lo'] or hi != cert_old['hi'])


def shapley_four_mask(l00: float, l10: float, l01: float, l11: float) -> dict:
    """V20.6/9 exact 4-mask joint variation decomposition and symmetric Shapley attribution."""
    d1 = float(l10 - l00)
    d2 = float(l01 - l00)
    d12 = float(l11 - l00)
    gamma = float(l11 + l00 - l10 - l01)
    g_hat1 = 0.5 * ((l10 - l00) + (l11 - l01))
    g_hat2 = 0.5 * ((l01 - l00) + (l11 - l10))
    return dict(d1=d1, d2=d2, d12=d12, gamma=gamma, g_hat1=float(g_hat1), g_hat2=float(g_hat2))


def discover_unknown_protected_guards(refuted_cells: set[tuple[int, int, int]],
                                      admitted_cells: set[tuple[int, int, int]],
                                      unknown_cells: set[tuple[int, int, int]]):
    """Extract minimal refutation guards via Astra `discover` while strictly protecting
    BOTH evidenced non-negative (`admitted_cells`) AND unobserved (`unknown_cells`) cells!
    """
    protected = set(admitted_cells) | set(unknown_cells)
    assert refuted_cells.isdisjoint(protected), 'refuted cell cannot overlap protected/unknown set'
    if not refuted_cells:
        return []
    if not protected:
        # Even if every single cell in the finite universe were evidenced negative, keep full guard check safe.
        return [(tuple((i, c[i]) for i in range(3)), c) for c in sorted(refuted_cells)]

    bad_regions = [{0: {c[0]}, 1: {c[1]}, 2: {c[2]}} for c in sorted(protected)]
    out = []
    seen_guards = set()
    for cell in sorted(refuted_cells):
        trace = {0: cell[0], 1: cell[1], 2: cell[2]}
        guard, _ = discover(
            trace,
            bad_regions,
            lambda x, prot=protected: (x[0], x[1], x[2]) in prot,
        )
        # Double-check invariant: no unknown cell matches `guard`!
        for u in unknown_cells:
            assert not all(u[idx] == val for idx, val in guard), ('unknown_cell_violated', guard, u)
        if guard not in seen_guards:
            seen_guards.add(guard)
            out.append((guard, cell))
    return out


def body_type(root):
    """Build `GenerativeClosureBody` over V21.32/33 `PaidProgram` + single `'continuation'` `Material`."""
    PaidProgram, U, A = base_body_type(root)
    T, P = A.T, U.P

    class GenerativeClosureBody(PaidProgram):
        def __init__(self, path):
            super().__init__(path)
            self.material = Material(self.c)
            self._current_commit_ctx = None
            self.c.executescript("""
                CREATE TABLE IF NOT EXISTS evidence(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    reader TEXT NOT NULL,
                    edit INTEGER NOT NULL,
                    edit_applied INTEGER NOT NULL DEFAULT 1,
                    cut INTEGER NOT NULL,
                    obs_index INTEGER NOT NULL,
                    route TEXT NOT NULL,
                    status TEXT NOT NULL,
                    gain REAL,
                    shapley_gain REAL,
                    joint_partner INTEGER,
                    joint_gamma REAL,
                    value REAL,
                    edit_source TEXT NOT NULL,
                    edit_prev_cls TEXT NOT NULL,
                    edit_dir TEXT NOT NULL DEFAULT 'd0_pos',
                    reader_source TEXT NOT NULL,
                    reader_prev_cls TEXT NOT NULL,
                    belief_permille INTEGER NOT NULL DEFAULT 500,
                    detail TEXT NOT NULL
                );
            """)

        def init(self, arm='base', carrier='factored'):
            allowed_arms = ('base', 'old_feedback', 'gen_closure_cut', 'gen_closure')
            if arm not in allowed_arms or carrier not in ('dense', 'factored'):
                raise ValueError(('unsupported experiment', arm, carrier))
            U.Use.init(self, policy='checkpoint')
            self.c.execute('INSERT INTO continuation VALUES(1,?,?)', (arm, carrier))

        def continuations(self, role: str | None = None) -> list[Organization]:
            rows = self.material.rows('continuation')
            if role is None:
                return rows
            return [o for o in rows if o.domain.get('role', {}).get('eq') == role]

        def active_rights(self, cut: int) -> int:
            """Derive current cross-continuation capability bitmask from live `archive` + `Material`."""
            arm, _ = self.config()
            rights = 0
            if self.archive_row(cut) is not None or (arm == 'gen_closure' and bool(self.continuations('alt_state'))):
                rights |= RIGHT_PREFIX_STATE
            if bool(self.continuations('edit_policy')):
                rights |= RIGHT_POLICY_SCOPE
            if arm == 'gen_closure' and bool(self.continuations('duty_plan')):
                rights |= RIGHT_DUTY_PLAN
            return rights

        def causal_source_belief(self, current_source: str | None = None) -> int:
            """Causal empirical permille `P(source == 'contract' | H_t)` from settled history ONLY (zero future leak)."""
            rows = self.c.execute(
                'SELECT source FROM ticket WHERE settled_version IS NOT NULL ORDER BY settled_version DESC LIMIT 15'
            ).fetchall()
            srcs = [r['source'] for r in rows]
            if current_source in SOURCES:
                srcs.append(current_source)
            valid = [s for s in srcs if s in SOURCES]
            if not valid:
                return 500
            n_c = sum(1 for s in valid if s == 'contract')
            return int(round(BELIEF_SCALE * n_c / len(valid)))

        def run_step(self, step_name: str, ledger_kind: str | None, uses_rights: int,
                     guard_cash: int, debit_cash: int, makes_rights: int,
                     rights_now: int, tail: Stock, detail: dict, emit_fn):
            """Execute a real production `Step` through `Material.produce` (zero `lambda: True` dummy gates)."""
            wallet_now = int(self.state()[0]['wallet'])

            def _real_emit():
                if debit_cash > 0:
                    assert ledger_kind is not None
                    self.charge(ledger_kind, int(debit_cash), detail)
                return emit_fn()

            step = Step(step_name, int(uses_rights), Phase(int(guard_cash), int(debit_cash)), int(makes_rights), _real_emit)
            return self.material.produce(step, Stock(int(rights_now), wallet_now), tail)

        def _byte_rent(self) -> int:
            arm, _ = self.config()
            if arm != 'gen_closure':
                return 0
            total_bytes = self.material.payload_bytes('continuation')
            return math.ceil(total_bytes / 4096) if total_bytes > 0 else 0

        def _observed_grant_and_ticket_cost(self, max_req_n: int) -> tuple[int, int]:
            """Read observed grant quantum and per-ticket base interaction+edit debit from settled `ledger`."""
            g_row = self.c.execute(
                "SELECT delta FROM ledger WHERE kind='grant' ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            grant_obs = int(g_row['delta']) if g_row else 0
            n_settled = int(self.c.execute('SELECT COUNT(*) FROM events').fetchone()[0])
            if n_settled > 0:
                net_inter = int(self.c.execute(
                    "SELECT COALESCE(-SUM(delta), 0) FROM ledger "
                    "WHERE kind IN ('reserve', 'refund', 'edit') AND ticket IN "
                    "(SELECT id FROM ticket WHERE settled_version IS NOT NULL)"
                ).fetchone()[0])
                per_ticket = max(1, int(math.ceil(net_inter / n_settled)))
            else:
                per_ticket = int(max_req_n * P.BYTE + (2 * max_req_n + 1) * 2 * P.WORK + P.EDIT)
            return grant_obs, per_ticket

        def _duty_menu_builder(self, work_bucket: int, max_ticket_work: int, rem_tickets: int,
                               future_grants: int, horizon_work: int, grant_obs: int,
                               round_base_cost: int, in_round_hold: int, has_policy: bool):
            """Build multi-round backward `Step.pull` + `reveal(grant)` obligation readiness menu (`LC13/14`)."""
            refuted_sources = set()
            if has_policy:
                for o in self.continuations('edit_policy'):
                    src_dom = o.domain.get('source', {})
                    if 'eq' in src_dom and o.domain.get('prev_cls', {}).get('in') == list(PREV_CLASSES):
                        refuted_sources.add(src_dom['eq'])

            def _multi_round_tail_menu(rounds_left: int, terminal_debit: int, r_cost: int):
                if rounds_left <= 0:
                    return {
                        'protect_duty': [
                            ['fulfill', Fraction(1), Fraction(1), P.SAFE + terminal_debit, terminal_debit, None]
                        ]
                    }

                def next_fn():
                    return _multi_round_tail_menu(rounds_left - 1, terminal_debit, r_cost)

                # One round transition: spend `r_cost` on base tickets, then `reveal` grant replenishment `grant_obs`
                # (`Step.pull` equivalent: `max(SAFE, next_need + r_cost - grant_obs)` per `regenerate.py`).
                sub_tree, _ = solve_public_menu(next_fn(), ('protect_duty',))
                sub_need = pull_tree(sub_tree, P.SAFE)
                pulled_after_grant = max(P.SAFE, sub_need + r_cost - grant_obs)
                eff_debit = max(0, pulled_after_grant - P.SAFE)
                return {
                    'protect_duty': [
                        ['round', Fraction(1), Fraction(0), P.SAFE + eff_debit, eff_debit, None]
                    ]
                }

            def menu_at(b: int):
                p_c = Fraction(b, BELIEF_SCALE)
                p_h = Fraction(BELIEF_SCALE - b, BELIEF_SCALE)
                edges = []
                terminal_debit = min(P.CAP - P.SAFE, 2 * horizon_work + U.READOUT + U.ARCHIVE + in_round_hold)
                for src, prob in (('contract', p_c), ('history', p_h)):
                    if prob == 0:
                        continue
                    edit_allowance = 0 if src in refuted_sources else max(1, rem_tickets) * P.EDIT
                    r_cost = max(0, round_base_cost - (P.EDIT if src in refuted_sources else 0))
                    current_work = work_bucket + rem_tickets * max_ticket_work
                    current_debit = 2 * current_work + U.READOUT + U.ARCHIVE
                    current_guard = P.SAFE + current_debit + edit_allowance
                    child_fn = (lambda fl=future_grants, td=terminal_debit, rc=r_cost:
                                _multi_round_tail_menu(fl, td, rc))
                    edges.append([src, prob, Fraction(1), current_guard, 0, child_fn])
                return {'protect_duty': edges}

            return menu_at

        def _resolve_duty_tail_stock(self, t: str | None, cut: int, belief_b: int) -> tuple[Stock, dict]:
            """Compute endogenous `Step.pull` obligation reserve via `duty_plan` continuation (`no magic 200/34`)."""
            arm, _ = self.config()
            if arm not in ('gen_closure', 'gen_closure_cut'):
                return Stock(0, P.SAFE + 200), dict(mode='legacy_200', need=P.SAFE + 200)

            pending_req = self.c.execute(
                "SELECT * FROM obligation WHERE status='pending' ORDER BY rowid LIMIT 1"
            ).fetchone()
            if pending_req is not None:
                work, _, _ = self.plan_use(pending_req)
                exact_need = P.SAFE + 2 * int(work) + U.READOUT + U.ARCHIVE
                return Stock(0, exact_need), dict(mode='pending_obligation', need=exact_need, hit=False, merged=False)

            arch = self.archive_row(cut)
            has_arch = arch is not None
            start = int(arch['front']) if has_arch else 0
            work_settled = int(self.c.execute(
                'SELECT COALESCE(SUM(2*events.n+1),0) FROM events '
                'JOIN ticket ON events.ticket=ticket.id '
                'WHERE ticket.rowid>? AND ticket.rowid<=?',
                (start, cut),
            ).fetchone()[0])

            max_req_n = int(self.c.execute('SELECT COALESCE(MAX(n), 8) FROM events').fetchone()[0] or 8)
            one_ticket_work = 2 * max_req_n + 1

            inflight_rows = self.c.execute(
                'SELECT ticket.request FROM slot JOIN ticket ON slot.ticket=ticket.id'
            ).fetchall()
            inflight_other = max(0, len(inflight_rows) - (1 if t is not None else 0))
            n_sources = max(1, int(self.c.execute('SELECT COUNT(*) FROM cursor').fetchone()[0] or 2))
            last_grant_seq = self.c.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM ledger WHERE kind='grant'"
            ).fetchone()[0]
            settled_since_grant = int(self.c.execute(
                "SELECT COUNT(*) FROM ledger WHERE seq>? AND kind='refund'", (last_grant_seq,)
            ).fetchone()[0])
            rem_unissued = max(0, n_sources - settled_since_grant - len(inflight_rows))
            rem_tickets = inflight_other + rem_unissued + (1 if t is not None else 0)

            tickets_since_start = max(0, cut - start)
            half_lease_tickets = U.LEASE // 2
            if has_arch:
                # Public `U.LEASE` expiry horizon: `archive` at `start` expires after `U.LEASE` tickets,
                # reverting `start -> 0` (`expiry_tickets = start + U.LEASE + n_sources` from `0`).
                expiry_tickets = start + U.LEASE + n_sources
                rem_lease_rounds = max(0, (U.LEASE - tickets_since_start) // n_sources)
                horizon_tickets = expiry_tickets
                future_grants = rem_lease_rounds
            else:
                horizon_tickets = max(tickets_since_start + rem_tickets, half_lease_tickets)
                future_grants = max(0, (horizon_tickets - tickets_since_start - rem_tickets) // n_sources)
            horizon_work = horizon_tickets * one_ticket_work
            grant_obs, per_ticket_cost = self._observed_grant_and_ticket_cost(max_req_n)
            # Include transient in-round `issue` reserve hold above settled net cost so `wallet >= SAFE` mid-round.
            in_round_hold = int(P.reserve(max_req_n) * 2)
            round_base_cost = n_sources * per_ticket_cost

            work_bucket = int(math.ceil(work_settled / one_ticket_work) * one_ticket_work) if work_settled > 0 else 0
            has_pol = bool(self.continuations('edit_policy'))
            rights_now = self.active_rights(cut)
            req_rights = (RIGHT_PREFIX_STATE if has_arch else 0) | (RIGHT_POLICY_SCOPE if has_pol else 0)
            ctx_sig = (
                f'duty:{int(has_arch)}:{int(has_pol)}:{work_bucket}:{rem_tickets}:'
                f'{future_grants}:{grant_obs}:{per_ticket_cost}'
            )
            menu_fn = self._duty_menu_builder(
                work_bucket, one_ticket_work, rem_tickets, future_grants,
                horizon_work, grant_obs, round_base_cost, in_round_hold, has_pol,
            )

            if arm == 'gen_closure' and t is not None and self.c.in_transaction:
                ctx = {
                    'role': 'duty_plan',
                    'archive_ready': bool(has_arch),
                    'policy_ready': bool(has_pol),
                    'work_bucket': int(work_bucket),
                    'rem_tickets': int(rem_tickets),
                    'belief': int(belief_b),
                }
                wallet_now = int(self.state()[0]['wallet'])
                matches = self.material.find('continuation', CLOSURE_MODEL, ctx, Stock(rights_now, wallet_now))
                if matches and matches[0][1]:
                    org_hit = matches[0][0]
                    if org_hit.payload.get('context_sig') == ctx_sig:
                        inst = instantiate_shape(org_hit.payload['shape'], menu_fn(belief_b))
                        if inst is not None:
                            need_cash = pull_tree(inst, P.SAFE)
                            assert need_cash == int(org_hit.cash)
                            ok_rep, _ = self.run_step(
                                'replay_duty_plan', 'plan-replay', req_rights,
                                PLAN_REPLAY_FEE, PLAN_REPLAY_FEE, RIGHT_DUTY_PLAN,
                                rights_now, Stock(0, need_cash),
                                dict(ticket=t, key=org_hit.key, belief=belief_b, need=need_cash),
                                lambda: dict(hits=org_hit.payload.get('hits', 0) + 1),
                            )
                            if ok_rep:
                                upd_payload = dict(org_hit.payload, hits=org_hit.payload.get('hits', 0) + 1)
                                self.material.publish(Organization(
                                    'continuation', org_hit.key, CLOSURE_MODEL, org_hit.domain,
                                    org_hit.rights, org_hit.cash, upd_payload, org_hit.origin, cut,
                                ))
                            return Stock(0, need_cash), dict(mode='duty_plan_hit', need=need_cash, hit=True, merged=False)

                preview_cert = certify_public_tree(menu_fn, ('protect_duty',), belief_b, P.SAFE, ctx_sig, extra_anchor=True)
                need_cash = int(preview_cert['need'])

                def _emit_duty_cert():
                    cert = preview_cert
                    merged_flag = False
                    # Release superseded `duty_plan` rows from past `work_bucket` steps so `duty_plan`
                    # never bloats byte rent or evicts active `edit_policy` / `alt_state` continuations!
                    for old_o in self.continuations('duty_plan'):
                        old_c = old_o.payload.get('cert')
                        if old_o.domain.get('work_bucket', {}).get('eq') != int(work_bucket):
                            self.material.release('continuation', old_o.key)
                            continue
                        if old_c is not None:
                            cand_c, did_merge = merge_interior_region(cert, old_c)
                            if did_merge or (
                                cand_c['context_sig'] == old_c['context_sig']
                                and cand_c['shape'] == old_c['shape']
                                and cand_c['lo'] == old_c['lo']
                                and cand_c['hi'] == old_c['hi']
                            ):
                                self.material.release('continuation', old_o.key)
                                cert = cand_c
                                merged_flag = merged_flag or did_merge
                    key = f'duty:{int(has_arch)}:{int(has_pol)}:{work_bucket}:{rem_tickets}:{cert["lo"]}:{cert["hi"]}'
                    dom = {
                        'role': {'eq': 'duty_plan'},
                        'archive_ready': {'eq': bool(has_arch)},
                        'policy_ready': {'eq': bool(has_pol)},
                        'work_bucket': {'eq': int(work_bucket)},
                        'rem_tickets': {'eq': int(rem_tickets)},
                        'belief': {'interval': [int(cert['lo']), int(cert['hi'])]},
                    }
                    org = Organization(
                        'continuation', key, CLOSURE_MODEL, dom,
                        req_rights, need_cash,
                        dict(
                            role='duty_plan', makes=RIGHT_DUTY_PLAN, context_sig=ctx_sig,
                            shape=cert['shape'], cert=cert, hits=0, merged=merged_flag,
                        ),
                        t, cut,
                    )
                    self.material.publish(org)
                    return merged_flag

                ok_cert, merged_res = self.run_step(
                    'certify_duty_plan', 'plan-cert', req_rights,
                    PLAN_CERT_COLD_FEE, PLAN_CERT_COLD_FEE, RIGHT_DUTY_PLAN,
                    rights_now, Stock(0, need_cash),
                    dict(ticket=t, belief=belief_b, need=need_cash, archive=has_arch, policy=has_pol),
                    _emit_duty_cert,
                )
                return Stock(0, need_cash), dict(
                    mode='duty_plan_born' if ok_cert else 'duty_plan_unfunded_bound',
                    need=need_cash, hit=False, merged=bool(merged_res),
                )

            cert_cut = certify_public_tree(menu_fn, ('protect_duty',), belief_b, P.SAFE, ctx_sig, extra_anchor=False)
            return Stock(0, int(cert_cut['need'])), dict(mode='duty_pull_direct', need=int(cert_cut['need']), hit=False, merged=False)

        def enough(self, fee, cut=None):
            v_cut = int(cut if cut is not None else self.state()[0]['version'])
            b_now = self.causal_source_belief()
            tail, _ = self._resolve_duty_tail_stock(None, v_cut, b_now)
            req = Step('check', 0, Phase(int(fee), int(fee)), 0, lambda: None).pull(tail)
            return Stock(self.active_rights(v_cut), int(self.state()[0]['wallet'])).covers(req)

        def _prune_uneconomical_continuations(self, cut: int):
            """Endogenous rent-vs-continuation release (`no hardcoded ORG_SLOTS = 4`)."""
            alt_orgs = self.continuations('alt_state')
            for o in alt_orgs:
                front = int(o.payload['front'])
                # Release `alt_state` once its edit's birth-edit cell has resolved across both reader sources,
                # or if age gap exceeds checkpoint lease `U.LEASE` where incremental work no longer saves over archive.
                v_edit = int(o.payload['edit'])
                seen_readers = int(self.c.execute(
                    "SELECT COUNT(DISTINCT reader_source) FROM evidence WHERE status='observed' AND edit=?",
                    (v_edit,),
                ).fetchone()[0])
                cnt_edit = int(self.c.execute(
                    "SELECT COUNT(*) FROM evidence WHERE status='observed' AND edit=?",
                    (v_edit,),
                ).fetchone()[0])
                if (seen_readers >= 2 and cnt_edit >= 3) or (cut - front > U.LEASE):
                    self.material.release('continuation', o.key)

            # Physical hardware ceiling only (`PHYS_MAX_CONTINUATIONS = 24`), protecting active `edit_policy` scopes!
            non_policy = [o for o in self.material.rows('continuation') if o.domain.get('role', {}).get('eq') != 'edit_policy']
            keep_non_pol = max(4, PHYS_MAX_CONTINUATIONS - len(self.continuations('edit_policy')))
            for o in non_policy[keep_non_pol:]:
                self.material.release('continuation', o.key)

        def _mask_supported_by_guards(self, masks, guards, recipes_meta, rows_suffix, v, signed_vec):
            valid_masks = set()
            alt_target = recipes_meta.get('alt')
            base_target = recipes_meta.get('base')
            for m in masks:
                found = {pid for g, pid in guards if all(m[k] == val for k, val in g)}
                expected_pid = alt_target if m[0] == 1 else base_target
                if len(found) != 1 or next(iter(found)) != expected_pid:
                    continue
                bounds_ok = True
                for row in rows_suffix:
                    th = np.array(json.loads(row['frozen']['theta']))
                    if m[0] == 1 and T.issued(row) >= v:
                        th = th - signed_vec
                    if len(m) > 1 and m[1] == 1 and 'other_delta' in recipes_meta and T.issued(row) >= recipes_meta['other_v']:
                        th = th - np.asarray(recipes_meta['other_delta'])
                    if not np.all(np.abs(th) <= P.BOUND + 1e-12):
                        bounds_ok = False
                        break
                if bounds_ok:
                    valid_masks.add(m)
            return frozenset(valid_masks)

        def _classify_triadic_cells(self, belief_b: int):
            """Classify all 12 `(source, prev_cls, edit_dir)` cells at causal belief `b` into
            `refuted_certs`, `admitted_ids`, and `unknown_ids` using `LC13/14` affine expected value.
            Requires `COUNT(DISTINCT edit) >= 2` (independent edit replication, `Requirement 4` / `G8`)
            plus observations on every positive-probability reader branch before leaving `UNKNOWN`!
            """
            rows = self.c.execute(
                "SELECT edit_source, edit_prev_cls, edit_dir, reader_source, "
                "COUNT(*) AS cnt, COUNT(DISTINCT edit) AS d_edits, COALESCE(AVG(shapley_gain), 0.0) AS gmean "
                "FROM evidence WHERE status='observed' "
                "GROUP BY edit_source, edit_prev_cls, edit_dir, reader_source"
            ).fetchall()
            distinct_rows = self.c.execute(
                "SELECT edit_source, edit_prev_cls, edit_dir, COUNT(DISTINCT edit) AS total_edits "
                "FROM evidence WHERE status='observed' "
                "GROUP BY edit_source, edit_prev_cls, edit_dir"
            ).fetchall()
            cell_distinct_edits = {
                (r['edit_source'], r['edit_prev_cls'], r['edit_dir']): int(r['total_edits'])
                for r in distinct_rows
            }
            stats = {}
            for r in rows:
                key = (r['edit_source'], r['edit_prev_cls'], r['edit_dir'])
                stats.setdefault(key, {})[r['reader_source']] = (int(r['cnt']), float(r['gmean']))

            src_to_id = {'contract': 0, 'history': 1}
            pcls_to_id = {'init': 0, 'ascii': 1, 'utf8': 2}
            dir_to_id = {'d0_pos': 0, 'd0_neg': 1}

            refuted_certs = {}
            admitted_ids = set()
            unknown_ids = set()

            need_contract = belief_b > 0
            need_history = belief_b < BELIEF_SCALE

            for s in SOURCES:
                for pc in PREV_CLASSES:
                    for ed in EDIT_DIRS:
                        cid = (src_to_id[s], pcls_to_id[pc], dir_to_id[ed])
                        by_reader = stats.get((s, pc, ed), {})
                        c_cnt, c_mean = by_reader.get('contract', (0, 0.0))
                        h_cnt, h_mean = by_reader.get('history', (0, 0.0))
                        n_edits = cell_distinct_edits.get((s, pc, ed), 0)

                        # Strict Unknown & Non-Independence Rule (`LC02 / LC04 / Requirement 4`):
                        # 1) Multiple receipts of ONE single edit (`n_edits < 2`) are NOT independent cell evidence!
                        # 2) Any positive-probability reader branch with `0` observations remains UNKNOWN.
                        if (need_contract and c_cnt == 0) or (need_history and h_cnt == 0) or n_edits < 2 or (c_cnt + h_cnt < 3):
                            unknown_ids.add(cid)
                            continue

                        r_c = Fraction(int(round(c_mean * QUANT_SCALE)), QUANT_SCALE)
                        r_h = Fraction(int(round(h_mean * QUANT_SCALE)), QUANT_SCALE)
                        ev_sig = f'edit_pol:{s}:{pc}:{ed}:{r_c}:{r_h}'

                        def make_edit_menu(rc=r_c, rh=r_h):
                            def menu_at(b_val: int):
                                pc_w = Fraction(b_val, BELIEF_SCALE)
                                ph_w = Fraction(BELIEF_SCALE - b_val, BELIEF_SCALE)
                                apply_edges = []
                                skip_edges = []
                                for r_src, w, rew in (('contract', pc_w, rc), ('history', ph_w, rh)):
                                    if w == 0:
                                        continue
                                    apply_edges.append([r_src, w, rew, P.SAFE + P.EDIT, P.EDIT, None])
                                    skip_edges.append([r_src, w, Fraction(0), P.SAFE, 0, None])
                                return {'apply': apply_edges, 'skip': skip_edges}
                            return menu_at

                        # `'apply'` first so ties preserve the base legal policy!
                        # Only perform interior `[lo, hi]` anchor expansion when BOTH branches are observed!
                        both_branches_known = (c_cnt >= 1 and h_cnt >= 1)
                        cert = certify_public_tree(
                            make_edit_menu(), ('apply', 'skip'), belief_b, P.SAFE, ev_sig,
                            extra_anchor=both_branches_known,
                        )
                        # LC04 + LC14: for interior empirical belief `0 < belief_b < 1000`, require `'skip'`
                        # to hold across the non-degenerate credible interval `[lo, hi]` (`lo < hi`) between
                        # `belief_b` and `dyadic_anchor(belief_b)` (or at exact boundary `{0, 1000}`).
                        credible_common = (belief_b in (0, BELIEF_SCALE)) or (cert['lo'] < cert['hi'])
                        if cert['action'] == 'skip' and credible_common:
                            refuted_certs[cid] = dict(
                                cert=cert, cnt=c_cnt + h_cnt, c_cnt=c_cnt, h_cnt=h_cnt,
                                c_mean=c_mean, h_mean=h_mean,
                            )
                        else:
                            admitted_ids.add(cid)

            return refuted_certs, admitted_ids, unknown_ids

        def _compile_edit_policies(self, t: str, cut: int, belief_b: int, tail: Stock):
            """Compile/update `edit_policy` continuations via paid `Material.produce` when classification changes."""
            arm, _ = self.config()
            if arm not in ('gen_closure', 'gen_closure_cut'):
                return

            refuted_certs, admitted_ids, unknown_ids = self._classify_triadic_cells(belief_b)
            guards = discover_unknown_protected_guards(
                set(refuted_certs.keys()), admitted_ids, unknown_ids,
            )

            # Check if existing `edit_policy` continuations already cover the exact same refuted set at `belief_b`.
            existing = self.continuations('edit_policy')
            desired_sig = pack([
                [list(g), refuted_certs[cid]['cert']['lo'], refuted_certs[cid]['cert']['hi'], refuted_certs[cid]['cert']['shape']]
                for g, cid in guards
            ])
            current_sig = pack([
                o.payload.get('guard_sig_item') for o in sorted(existing, key=lambda x: x.key)
            ])
            if desired_sig == current_sig:
                return

            rights_now = self.active_rights(cut)
            has_prefix = bool(rights_now & RIGHT_PREFIX_STATE) and (arm == 'gen_closure')
            compile_fee = COMPILE_WITH_PREFIX_FEE if has_prefix else COMPILE_COLD_FEE
            req_rights = RIGHT_PREFIX_STATE if has_prefix else 0

            id_to_src = {0: 'contract', 1: 'history'}
            id_to_pcls = {0: 'init', 1: 'ascii', 2: 'utf8'}
            id_to_dir = {0: 'd0_pos', 1: 'd0_neg'}

            def _emit_compile():
                old_policies = {o.key: o for o in self.continuations('edit_policy')}
                for ok_key in list(old_policies):
                    self.material.release('continuation', ok_key)

                for guard, rep_cid in guards:
                    info = refuted_certs[rep_cid]
                    cert = info['cert']
                    guard_list = [[int(idx), int(val)] for idx, val in guard]
                    guard_tag = '_'.join(f'{idx}={val}' for idx, val in guard)
                    guard_ctx_sig = f'guard:{guard_tag}:{cert["shape"]}:{cert["need"]}'
                    cert_for_merge = dict(cert, context_sig=guard_ctx_sig)

                    # Merge convex interior belief region `[lo, hi]` with prior resident policy on same guard!
                    merged_flag = False
                    for old_o in old_policies.values():
                        old_c = old_o.payload.get('cert')
                        if old_c is not None and old_c.get('context_sig') == guard_ctx_sig:
                            cert_for_merge, did_m = merge_interior_region(cert_for_merge, old_c)
                            merged_flag = merged_flag or did_m

                    dom = {'role': {'eq': 'edit_policy'}}
                    for idx, val in guard:
                        if idx == 0:
                            dom['source'] = {'eq': id_to_src[val]}
                        elif idx == 1:
                            dom['prev_cls'] = {'eq': id_to_pcls[val]}
                        elif idx == 2:
                            dom['edit_dir'] = {'eq': id_to_dir[val]}
                    if 'source' not in dom:
                        dom['source'] = {'in': list(SOURCES)}
                    if 'prev_cls' not in dom:
                        dom['prev_cls'] = {'in': list(PREV_CLASSES)}
                    if 'edit_dir' not in dom:
                        dom['edit_dir'] = {'in': list(EDIT_DIRS)}
                    dom['belief'] = {'interval': [int(cert_for_merge['lo']), int(cert_for_merge['hi'])]}

                    key = f'policy:{guard_tag}:{cert_for_merge["lo"]}:{cert_for_merge["hi"]}'
                    sig_item = [guard_list, cert_for_merge['lo'], cert_for_merge['hi'], cert_for_merge['shape']]
                    org = Organization(
                        'continuation', key, CLOSURE_MODEL, dom,
                        0, int(cert_for_merge['need']),
                        dict(
                            role='edit_policy',
                            makes=RIGHT_POLICY_SCOPE,
                            action=cert_for_merge['action'],
                            guard=guard_list,
                            lo=int(cert_for_merge['lo']),
                            hi=int(cert_for_merge['hi']),
                            shape=cert_for_merge['shape'],
                            cert=cert_for_merge,
                            cnt=info['cnt'],
                            c_cnt=info['c_cnt'],
                            h_cnt=info['h_cnt'],
                            c_mean=info['c_mean'],
                            h_mean=info['h_mean'],
                            unknown_protected=len(unknown_ids),
                            merged=merged_flag,
                            guard_sig_item=sig_item,
                            cut=cut,
                        ),
                        t, cut,
                    )
                    self.material.publish(org)
                return len(guards)

            self.run_step(
                'compile_edit_policy', 'cond-compile', req_rights,
                compile_fee, compile_fee, RIGHT_POLICY_SCOPE,
                rights_now, tail,
                dict(ticket=t, cut=cut, belief=belief_b, prefix_dep=has_prefix, guards=len(guards)),
                _emit_compile,
            )

        def _candidate_edits(self, cut: int, exposed: int):
            """Collect applied (`reason='edit'`) and skipped (`reason='postgate'`) candidates up to `cut`."""
            applied_edits = []
            shadow_probes = []
            for x in self.c.execute(
                "SELECT c.ticket, c.settle_version, c.grad, c.theta_before, c.theta_after, c.reason, t.request AS req_json "
                "FROM credit c JOIN ticket t ON t.id=c.ticket "
                "WHERE c.reason IN ('edit', 'postgate') AND c.settle_version<=? ORDER BY c.settle_version",
                (cut,),
            ):
                eq = json.loads(x['req_json'])
                esrc = eq['source']
                epcls = prev_class(eq['prev'])
                v = int(x['settle_version'])
                if x['reason'] == 'edit':
                    delta = np.array(json.loads(x['theta_after'])) - np.array(json.loads(x['theta_before']))
                    applied_edits.append((v, delta, esrc, epcls, edit_dir_label(delta), 1))
                elif x['reason'] == 'postgate' and x['grad'] is not None:
                    th_before = np.array(json.loads(x['theta_before']))
                    grad = np.array(json.loads(x['grad']))
                    cand = np.clip(th_before - P.RATE * np.clip(grad, -1, 1), -P.BOUND, P.BOUND)
                    delta_prop = cand - th_before
                    if not np.array_equal(cand, th_before):
                        # `signed_vec = -delta_prop` so `theta_frozen - signed_vec = theta_frozen + delta_prop`!
                        shadow_probes.append((v, -delta_prop, esrc, epcls, edit_dir_label(delta_prop), 0))
            return applied_edits, shadow_probes

        def _select_verification_target(self, arm: str, applied_edits: list, shadow_probes: list,
                                        exposed: int, reader_src: str):
            """Endogenous epistemic target selection (replaces hardcoded `obs_counts < 3` and `eligible % 8 == 0`)."""
            obs_by_edit = {}
            sources_by_edit = {}
            for r in self.c.execute(
                "SELECT edit, reader_source, COUNT(*) AS cnt FROM evidence WHERE status='observed' GROUP BY edit, reader_source"
            ):
                ev_id = int(r['edit'])
                obs_by_edit[ev_id] = obs_by_edit.get(ev_id, 0) + int(r['cnt'])
                sources_by_edit.setdefault(ev_id, set()).add(r['reader_source'])

            cell_branch_cnt = {}
            for r in self.c.execute(
                "SELECT edit_source, edit_prev_cls, edit_dir, reader_source, COUNT(*) AS cnt "
                "FROM evidence WHERE status='observed' GROUP BY edit_source, edit_prev_cls, edit_dir, reader_source"
            ):
                cell_branch_cnt[(r['edit_source'], r['edit_prev_cls'], r['edit_dir'], r['reader_source'])] = int(r['cnt'])

            if arm == 'old_feedback':
                return next((e for e in applied_edits if e[0] <= exposed and obs_by_edit.get(e[0], 0) == 0), None), obs_by_edit

            persisted_edits = {
                (int(o.payload['edit']), int(o.payload['applied']))
                for o in self.continuations('alt_state')
            }
            all_chronological = sorted(applied_edits + shadow_probes, key=lambda e: e[0])

            def needs_more_evidence(e):
                v, _vec, esrc, epcls, edir, is_app = e
                if v > exposed:
                    return False
                cnt = obs_by_edit.get(v, 0)
                seen_srcs = sources_by_edit.get(v, set())
                cell_here = cell_branch_cnt.get((esrc, epcls, edir, reader_src), 0)
                if not is_app:
                    return cnt == 0 or (reader_src not in seen_srcs and cnt < 2)
                return cnt == 0 or (reader_src not in seen_srcs) or (cell_here < 2 and cnt < 3)

            # 1. Continue an already-persisted `alt_state` continuation (`O(cut - front)` incremental cost).
            active = next(
                (e for e in all_chronological if (e[0], e[5]) in persisted_edits and needs_more_evidence(e)),
                None,
            )
            # 2. Chronological order across BOTH applied and skipped (`postgate` shadow) candidates!
            #    Interleaving skipped edits chronologically prevents self-confirmation lock-in without blind mutations.
            if active is None:
                active = next((e for e in all_chronological if needs_more_evidence(e)), None)
            return active, obs_by_edit

        def postuse_credit(self, t, q, data, p):
            arm, carrier = self.config()
            cut = int(q['version'])
            reader_src = q['source']
            reader_pcls = prev_class(q['prev'])
            belief_b = self.causal_source_belief(reader_src)

            # Record current ticket's public proposed edit profile causally from `(frozen, theta, p, data[0])`!
            f_row = self.c.execute('SELECT theta, dlogit FROM frozen WHERE ticket=?', (t,)).fetchone()
            _, theta_now, _, Q = self.medium()
            if Q.shape[1] and f_row is not None:
                dl = np.array(json.loads(f_row['dlogit'])).reshape(Q.shape[1], T.D)
                grad_now = Q @ (dl @ (np.asarray(p) - T.bits(data[0])))
                cand_now = np.clip(theta_now - P.RATE * np.clip(grad_now, -1, 1), -P.BOUND, P.BOUND)
                edir_now = edit_dir_label(cand_now - theta_now)
            else:
                edir_now = 'd0_pos'
            self._current_commit_ctx = (t, reader_src, reader_pcls, edir_now, belief_b, cut)

            if arm == 'base' or cut < 2:
                return

            self._prune_uneconomical_continuations(cut)
            tail, duty_info = self._resolve_duty_tail_stock(t, cut, belief_b)
            rights_now = self.active_rights(cut)
            rent = self._byte_rent()
            scan = 1 + 2 * cut + rent

            ok_scan, rows = self.run_step(
                'post_scan', 'post-scan', 0, scan, scan, 0,
                rights_now, tail, dict(reader=t, cut=cut, rent=rent, duty_need=tail.cash),
                lambda: [row_data(x) for x in self.c.execute(ROWS + 'ticket.settled_version<=? ORDER BY ticket.rowid', (cut,))],
            )
            if not ok_scan:
                self.c.execute(
                    'INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,'
                    'joint_partner,joint_gamma,value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,'
                    'belief_permille,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (t, 0, 1, cut, 1, 'none', 'scan-budget', None, None, None, None, None,
                     'none', 'init', 'd0_pos', reader_src, reader_pcls, belief_b,
                     P.pack(dict(scan=scan, tail=tail.cash, duty_mode=duty_info['mode']))),
                )
                if arm == 'old_feedback':
                    self.mark(t, None, 'scan-budget', fee=0)
                return

            if len(rows) != cut:
                raise ValueError('missing settled history')

            exposed = max((T.issued(x) for x in rows if T.data(x)), default=-1)
            applied_edits, shadow_probes = self._candidate_edits(cut, exposed)
            active, obs_counts = self._select_verification_target(arm, applied_edits, shadow_probes, exposed, reader_src)

            if active is None:
                self.c.execute(
                    'INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,'
                    'joint_partner,joint_gamma,value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,'
                    'belief_permille,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (t, 0, 1, cut, 1, 'none', 'unexposed', None, None, None, None, None,
                     'none', 'init', 'd0_pos', reader_src, reader_pcls, belief_b,
                     P.pack(dict(scan=scan, duty_need=tail.cash))),
                )
                if arm == 'old_feedback':
                    self.mark(t, None, 'unexposed', scan=scan)
                return

            v, signed_vec, edit_src, edit_pcls, edit_dir, is_applied = active
            obs_index = obs_counts.get(v, 0) + 1

            # Partner selection: if another EXPOSED applied edit exists (`v2 != v`, `v2 <= exposed`), pair it
            # for V20.6/9 4-mask joint variation; else pair unexposed edit for WP invariance check.
            joint_exposed_partner = None
            other = None
            if is_applied and arm in ('gen_closure', 'gen_closure_cut'):
                joint_exposed_partner = next(
                    (e for e in reversed(applied_edits) if e[0] <= exposed and e[0] != v),
                    None,
                )
            if joint_exposed_partner is not None:
                other = joint_exposed_partner
            else:
                other = next((e for e in reversed(applied_edits) if e[0] > exposed), None)

            chosen = [(v, signed_vec)] + ([(other[0], other[1])] if other is not None else [])
            variants = 2 ** len(chosen)

            min_active_v = min(x[0] for x in chosen)
            inert = 0
            for row in rows:
                if T.issued(row) >= min_active_v:
                    break
                th = json.loads(row['frozen']['theta'])
                if not all(-P.BOUND <= x <= P.BOUND for x in th):
                    raise ValueError('invalid factual prefix')
                inert += 1

            proof = variants * (2 * (cut - inert) + 16) + 32
            work = [2 * len(T.data(x)) + 1 for x in rows]
            alt_mask = (1,) + (0,) * (len(chosen) - 1)
            base_mask = (0,) * len(chosen)
            support = frozenset({base_mask, alt_mask})

            # 1. Genuine `first_common` continuation reuse check over `Material('continuation', role='alt_state')`!
            candidates = []
            org_obj = None
            org_rejected_reason = None
            if arm == 'gen_closure':
                for o in self.continuations('alt_state'):
                    if o.key == f'alt:{v}:{is_applied}':
                        org_obj = o
                        break
                if org_obj is not None:
                    front = int(org_obj.payload['front'])
                    guards = org_obj.payload['guards']
                    rec_meta = org_obj.payload['recipes_meta']
                    dom_match = (
                        0 < front < cut
                        and org_obj.matches(CLOSURE_MODEL, {'role': 'alt_state', 'word_prefix': prefix_digest(rows[:front])})
                        and all(x['settled'] <= front for x in rows[:front])
                        and digest(org_obj.payload['S_alt']) == org_obj.payload['S_digest']
                    )
                    if not dom_match:
                        org_rejected_reason = 'invalidated_prefix_or_digest'
                        self.material.release('continuation', org_obj.key)
                        candidates.append((('org', front, org_obj), frozenset()))
                    else:
                        inc_work = sum(work[front:])
                        inc_fee = ALT_MAINT_FEE + inc_work
                        wallet_now = int(self.state()[0]['wallet'])
                        req_inc = Step('check_inc', RIGHT_PREFIX_STATE, Phase(inc_fee, inc_fee), 0, lambda: None).pull(tail)
                        if not Stock(self.active_rights(cut), wallet_now).covers(req_inc):
                            org_rejected_reason = 'unaffordable'
                            candidates.append((('org', front, org_obj), frozenset()))
                        else:
                            # Reuse `org` single-edit state continuation on `{base_mask_1, alt_mask_1}`
                            s1_base = (0,) * len(rec_meta.get('mask_len_tuple', [0]))
                            s1_alt = (1,) + (0,) * (len(s1_base) - 1)
                            sup1 = frozenset({s1_base, s1_alt})
                            d_org = self._mask_supported_by_guards(
                                sup1, guards, rec_meta, rows[front:cut], v, signed_vec,
                            )
                            if d_org != sup1:
                                org_rejected_reason = 'guard_mismatch'
                                candidates.append((('org', front, org_obj), frozenset()))
                            else:
                                candidates.append((('org', front, org_obj), support))

            if candidates:
                verdict_org = first_common(support, lambda u, w, _op: u - w, candidates)
                if verdict_org.accepted:
                    _, front, o = verdict_org.program
                    inc_work = sum(work[front:])

                    def _emit_org_step():
                        self.charge('post-build', inc_work, dict(reader=t, edit=v, start=front, route='org', applied=is_applied))
                        s_blob = bytes.fromhex(o.payload['S_alt'])
                        init_s = P.read(s_blob, U.SHAPE)
                        th_suffix = [
                            np.array(json.loads(x['frozen']['theta'])) - (signed_vec if T.issued(x) >= v else 0.0)
                            for x in rows[front:cut]
                        ]
                        s_out, _ = contract(A, carrier, rows[front:cut], th_suffix, init_s)
                        new_hex = P.array(s_out).hex()
                        updated = Organization(
                            'continuation', o.key, CLOSURE_MODEL,
                            {'role': {'eq': 'alt_state'}, 'word_prefix': {'eq': prefix_digest(rows[:cut])}},
                            0, ALT_MAINT_FEE,
                            dict(
                                role='alt_state', makes=RIGHT_PREFIX_STATE,
                                edit=v, applied=is_applied, front=cut, inert=int(o.payload['inert']),
                                guards=o.payload['guards'], recipes_meta=o.payload['recipes_meta'],
                                S_alt=new_hex, S_digest=digest(new_hex),
                                hits=o.payload.get('hits', 0) + 1,
                            ),
                            t, cut,
                        )
                        self.material.publish(updated)
                        return s_out

                    ok_org, s_alt = self.run_step(
                        'continue_alt_state', 'cond-maint', RIGHT_PREFIX_STATE,
                        ALT_MAINT_FEE + inc_work, ALT_MAINT_FEE, RIGHT_PREFIX_STATE,
                        self.active_rights(cut), tail,
                        dict(reader=t, edit=v, front=front, cut=cut, applied=is_applied),
                        _emit_org_step,
                    )
                    assert ok_org
                    loss_alt = float(T.loss(T.logit(s_alt, q), data[0]))
                    loss_fact = float(P.loss(p, data[0]))
                    gain = (loss_alt - loss_fact) if is_applied else (loss_fact - loss_alt)
                    value = float(np.clip(gain / max(float(np.linalg.norm(signed_vec)), 0.001), -1, 1))
                    self.c.execute(
                        'INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,'
                        'joint_partner,joint_gamma,value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,'
                        'belief_permille,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                        (t, v, is_applied, cut, obs_index, 'org', 'observed', gain, gain, None, None, value,
                         edit_src, edit_pcls, edit_dir, reader_src, reader_pcls, belief_b,
                         P.pack(dict(
                             cut=cut, front=front, fee=ALT_MAINT_FEE + inc_work, tail=tail.cash,
                             duty_mode=duty_info['mode'], applied=is_applied,
                         ))),
                    )
                    self._compile_edit_policies(t, cut, belief_b, tail)
                    return

            # 2. Cold / checkpoint proof & build via real `Material.produce`!
            ok_proof, domain_pack = self.run_step(
                'post_proof', 'post-proof', 0, proof, proof, 0,
                self.active_rights(cut), tail,
                dict(reader=t, edit=v, cut=cut, variants=variants, applied=is_applied),
                lambda: A.domain(rows[inert:], chosen, A.Arena()),
            )
            if not ok_proof:
                self.c.execute(
                    'INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,'
                    'joint_partner,joint_gamma,value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,'
                    'belief_permille,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (t, v, is_applied, cut, obs_index, 'none', 'proof-budget', None, None, None, None, None,
                     edit_src, edit_pcls, edit_dir, reader_src, reader_pcls, belief_b,
                     P.pack(dict(cut=cut, quote=proof, tail=tail.cash, invalidated=org_rejected_reason))),
                )
                if arm == 'old_feedback' and obs_index == 1 and is_applied:
                    self.mark(t, v, 'proof-budget', scan=scan, quote=proof)
                return

            K, recipes, paths, _invalid = domain_pack
            selected, _kept = quotient(K, paths)
            raw_guards = []
            for m_sel, pid_sel in selected.items():
                good_set = K.wp({pid_sel})
                bad_list = [dict(enumerate(({val} for val in mask))) for mask in K.src if mask not in good_set]
                g_sel, _ = discover(
                    dict(enumerate(m_sel)), bad_list,
                    lambda x, gs=good_set, ln=len(m_sel): tuple(x[k] for k in range(ln)) not in gs,
                )
                raw_guards.append([[[int(k), int(val)] for k, val in g_sel], int(pid_sel)])

            if alt_mask not in selected:
                self.c.execute(
                    'INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,'
                    'joint_partner,joint_gamma,value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,'
                    'belief_permille,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (t, v, is_applied, cut, obs_index, 'none', 'invalid', None, None, None, None, None,
                     edit_src, edit_pcls, edit_dir, reader_src, reader_pcls, belief_b,
                     P.pack(dict(cut=cut, scan=scan, proof=proof, applied=is_applied))),
                )
                if arm == 'old_feedback' and obs_index == 1 and is_applied:
                    self.mark(t, v, 'invalid', scan=scan, proof=proof)
                return

            starts = self.starts(cut)
            # Check if full 4-mask joint variation `{(0,0), (1,0), (0,1), (1,1)}` is valid and affordable!
            can_4mask = (
                joint_exposed_partner is not None
                and len(chosen) == 2
                and all(m in selected for m in ((0, 0), (1, 0), (0, 1), (1, 1)))
            )
            best = common_prefix(rows, recipes, selected, starts, inert)
            label, n = best.program
            single_work = sum(work[n:])
            joint_fee = 3 * single_work
            rights_now = self.active_rights(cut)

            # Run 4-mask joint variation selectively when `v` has not yet had a joint interaction audit
            # and wallet has comfortable surplus above `tail + 2 * joint_fee`, preventing 3x build fees from starving observation coverage!
            already_joint = int(self.c.execute(
                "SELECT COUNT(*) FROM evidence WHERE status='observed' AND edit=? AND joint_partner IS NOT NULL",
                (v,),
            ).fetchone()[0])
            do_joint = False
            if can_4mask and already_joint == 0:
                req_j = Step('check_joint', 0, Phase(2 * joint_fee, joint_fee), 0, lambda: None).pull(tail)
                do_joint = Stock(rights_now, int(self.state()[0]['wallet'])).covers(req_j)

            build_fee = joint_fee if do_joint else single_work
            use_arch_right = RIGHT_PREFIX_STATE if label == 'archive' else 0

            def _emit_build():
                init_s = np.zeros(U.SHAPE) if not n else P.read(starts[best.program], U.SHAPE)
                th_pre = [np.array(json.loads(x['frozen']['theta'])) for x in rows[n:inert]]

                def _run_mask(m_key):
                    _, suf = recipes[selected[m_key]]
                    th_full = list(th_pre) + list(suf[max(0, n - inert):])
                    s_m, _ = contract(A, carrier, rows[n:], th_full, init_s)
                    return s_m

                s_10 = _run_mask(alt_mask)
                if not do_joint:
                    return s_10, None, None
                s_01 = _run_mask((0, 1))
                s_11 = _run_mask((1, 1))
                return s_10, s_01, s_11

            ok_build, built_states = self.run_step(
                'post_build', 'post-build', use_arch_right, build_fee, build_fee, 0,
                rights_now, tail,
                dict(reader=t, edit=v, start=n, route=label, joint=do_joint, applied=is_applied),
                _emit_build,
            )
            if not ok_build:
                self.c.execute(
                    'INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,'
                    'joint_partner,joint_gamma,value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,'
                    'belief_permille,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (t, v, is_applied, cut, obs_index, label, 'build-budget', None, None, None, None, None,
                     edit_src, edit_pcls, edit_dir, reader_src, reader_pcls, belief_b,
                     P.pack(dict(cut=cut, quote=build_fee, tail=tail.cash, invalidated=org_rejected_reason))),
                )
                if arm == 'old_feedback' and obs_index == 1 and is_applied:
                    self.mark(t, v, 'build-budget', scan=scan, quote=build_fee)
                return

            s_10, s_01, s_11 = built_states
            l00 = float(P.loss(p, data[0]))
            l10 = float(T.loss(T.logit(s_10, q), data[0]))
            gain = (l10 - l00) if is_applied else (l00 - l10)
            shapley_g = gain
            j_partner = None
            j_gamma = None
            joint_detail = {}

            if do_joint and s_01 is not None and s_11 is not None:
                l01 = float(T.loss(T.logit(s_01, q), data[0]))
                l11 = float(T.loss(T.logit(s_11, q), data[0]))
                jf = shapley_four_mask(l00, l10, l01, l11)
                shapley_g = jf['g_hat1']
                j_partner = int(joint_exposed_partner[0])
                j_gamma = jf['gamma']
                joint_detail = dict(
                    d1=jf['d1'], d2=jf['d2'], d12=jf['d12'],
                    gamma=jf['gamma'], g_hat1=jf['g_hat1'], g_hat2=jf['g_hat2'],
                )

            value = float(np.clip(shapley_g / max(float(np.linalg.norm(signed_vec)), 0.001), -1, 1))

            # Publish `alt_state` continuation via real `Material.produce` when future incremental reuse is expected!
            born_org = False
            if arm == 'gen_closure' and proof > ALT_BIRTH_FEE and obs_index < 3:
                def _emit_alt_birth():
                    s_hex = P.array(s_10).hex()
                    rec_meta = dict(
                        base=int(selected[base_mask]),
                        alt=int(selected[alt_mask]),
                        mask_len_tuple=list(base_mask),
                        other_v=int(other[0]) if other is not None else -1,
                        other_delta=other[1].tolist() if other is not None else [],
                    )
                    org = Organization(
                        'continuation', f'alt:{v}:{is_applied}', CLOSURE_MODEL,
                        {'role': {'eq': 'alt_state'}, 'word_prefix': {'eq': prefix_digest(rows[:cut])}},
                        0, ALT_MAINT_FEE,
                        dict(
                            role='alt_state', makes=RIGHT_PREFIX_STATE,
                            edit=v, applied=is_applied, front=cut, inert=inert,
                            guards=raw_guards, recipes_meta=rec_meta,
                            S_alt=s_hex, S_digest=digest(s_hex), hits=0,
                        ),
                        t, cut,
                    )
                    self.material.publish(org)
                    return True

                ok_birth, _ = self.run_step(
                    'birth_alt_state', 'cond-birth', 0, ALT_BIRTH_FEE, ALT_BIRTH_FEE, RIGHT_PREFIX_STATE,
                    self.active_rights(cut), tail,
                    dict(reader=t, edit=v, front=cut, applied=is_applied),
                    _emit_alt_birth,
                )
                born_org = bool(ok_birth)

            self.c.execute(
                'INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,'
                'joint_partner,joint_gamma,value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,'
                'belief_permille,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (t, v, is_applied, cut, obs_index, label, 'observed', gain, shapley_g, j_partner, j_gamma, value,
                 edit_src, edit_pcls, edit_dir, reader_src, reader_pcls, belief_b,
                 P.pack(dict(
                     cut=cut, start=n, proof=proof, fee=build_fee, tail=tail.cash,
                     born_org=born_org, invalidated=org_rejected_reason,
                     applied=is_applied, duty_mode=duty_info['mode'], joint=joint_detail,
                 ))),
            )
            if arm == 'old_feedback' and obs_index == 1 and is_applied:
                self.mark(t, v, 'observed', gain=gain, value=value, route=label, cut=cut, fee=build_fee)
            self._compile_edit_policies(t, cut, belief_b, tail)

        def admit_edit(self, t, eligible):
            """Causal learning admission as lookup of certified `edit_policy` continuation in `Material`.

            Zero future leak (`c_use` comes solely from `H_t`-measurable belief `b_t`),
            zero periodic blind live mutations (`eligible % 8` eliminated in favor of shadow verification),
            and unknown cells preserve the base legal `'apply'` action.
            """
            arm, _ = self.config()
            if arm == 'base':
                return True
            if arm == 'old_feedback':
                values = [
                    r['value'] for r in self.c.execute(
                        "SELECT value FROM evidence WHERE status='observed' AND obs_index=1 AND edit_applied=1"
                    )
                ]
                return not values or sum(values) / (4 + len(values)) > 0 or eligible % P.LAG == 0

            if self._current_commit_ctx is not None and self._current_commit_ctx[0] == t:
                _, esrc, epcls, edir, belief_b, cut = self._current_commit_ctx
            else:
                row = self.c.execute('SELECT request FROM ticket WHERE id=?', (t,)).fetchone()
                q = json.loads(row['request'])
                esrc = q['source']
                epcls = prev_class(q['prev'])
                edir = 'd0_pos'
                belief_b = self.causal_source_belief(esrc)
                cut = int(q['version'])

            ctx = {
                'role': 'edit_policy',
                'source': esrc,
                'prev_cls': epcls,
                'edit_dir': edir,
                'belief': int(belief_b),
            }
            wallet_now = int(self.state()[0]['wallet'])
            matches = self.material.find(
                'continuation', CLOSURE_MODEL, ctx,
                Stock(self.active_rights(cut), wallet_now + P.EDIT),
            )
            if not matches:
                return True
            org, admitted = matches[0]
            if not admitted:
                return True
            return org.payload.get('action', 'skip') != 'skip'

    return GenerativeClosureBody, U, A
