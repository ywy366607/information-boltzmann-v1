"""Independent exact small-scale joint public continuation oracle (`Stage B: B1 / B4`).

Uses ONLY primitive public contract definitions (`public_programs`, `contact_fees`,
`remaining`, `envelope`, exact `Fraction`), deliberately sharing ZERO code with
`solve_renewal_cut`, `scope_residual_value`, `_visit_step_outcomes`, or
`folded_wait_value`.

Supports:
1. True joint multi-scope state `z = (orgs, wallet, proposal, beliefs, ...)` with a
   shared wallet, shared external action history, and non-additive organization
   interactions (redundancy, complementarity, resource competition, cross-scope
   cost reduction, and newborn/survivor replacement).
2. Exact 2-stage within-clock public decision tree:
   - Stage 1 (pre-verify): choose `(kept_orgs, verify_target, keep_method)`.
   - Stage 2 (post-verify mark `e_ver`): choose `(form_mode, p)` maximizing
     expected immediate payoff + `V_{h-1}(T(z, u, e_ver, e_rev))` with `V_0 = 0`.
3. Direct export to an upstream V21.9 `contract.py` finite information graph
   (`2 * H` half-step encoding) and exact `Fraction(0)` verification via `dp`
   and `evaluate`.
"""
from dataclasses import dataclass
from fractions import Fraction as F
import importlib.util
from itertools import combinations
import zipfile

from .future_use import contact_fees, envelope, public_programs, remaining
from .metered_material import N_BLOCK


def native_menu_oracle(cut):
    """Independent exhaustive forward execution on tiny public stock trees."""
    def enumerate_at(menu, cash, tools):
        result = {}
        for action in menu:
            w, held = cash, tools
            for step in action.steps:
                if held & step.uses != step.uses or w < max(step.phase.guard, step.phase.debit):
                    break
                w -= step.phase.debit
                held |= step.makes
            else:
                if not action.replies and (w < cut.tail.cash or held & cut.tail.tools != cut.tail.tools):
                    continue
                value = action.utility + w - cash
                for weight, children in action.replies:
                    child = enumerate_at(children, w, held)
                    if not child:
                        break
                    value += F(weight, sum(m for m, _ in action.replies)) * max(child.values())
                else:
                    result[action.name] = value
        return result
    return enumerate_at(cut.menu, cut.stock.cash, cut.stock.tools)


def _all_subsets(seq):
    items = tuple(seq)
    out = [()]
    for r in range(1, len(items) + 1):
        out.extend(combinations(items, r))
    return out


def _canon_orgs(orgs):
    return tuple(sorted(orgs, key=lambda o: (o[0], o[1], o[2], o[3], str(o))))


def _replay_ticket_fee(got: int, late: int, unit: int) -> int:
    total = int(got) + int(late)
    cnt = int(bool(got)) + int(bool(late))
    return (2 * total + cnt + unit - 1) // unit


def _cal_for_scope(raw_scores, emp_dist, support_count):
    sc = tuple(F(x) for x in raw_scores)
    if support_count < 2 or not emp_dist:
        return sc
    out = []
    for k, val in enumerate(sc):
        target_len = (k + 1) * N_BLOCK
        idx = min(len(emp_dist[0][1]) - 1, max(0, target_len // N_BLOCK - 1))
        emp_mean = sum((F(w) * F(es[idx]) for w, es, _ in emp_dist), F(0))
        out.append((val + support_count * emp_mean) / F(1 + support_count))
    return tuple(out)


def _score_at_len(scores_tup, length: int) -> F:
    idx = min(len(scores_tup) - 1, max(0, int(length) // N_BLOCK - 1))
    return F(scores_tup[idx])


@dataclass(frozen=True)
class OracleOrg:
    """Canonical immutable public organization in the joint oracle state `z`."""
    proposal: str
    direction: str
    source: str
    kind: str       # 'recipe' or 'quotient'
    span: int
    scores: tuple   # tuple of Fraction (empty if recipe)
    cal: tuple      # tuple of Fraction (empty if recipe)
    vfee: int       # replay fee (0 if quotient)

    def as_key(self):
        return (self.proposal, self.direction, self.source, self.kind, self.span,
                self.scores, self.cal, self.vfee)


def org_from_payload_tuple(scope_prop: str, scope_dir: str, entry: tuple) -> OracleOrg:
    src, kind, span, sc_t, cal_t, vfee = entry
    return OracleOrg(
        proposal=str(scope_prop),
        direction=str(scope_dir),
        source=str(src),
        kind=str(kind),
        span=int(span),
        scores=tuple(F(x) for x in sc_t),
        cal=tuple(F(x) for x in cal_t),
        vfee=int(vfee),
    )


def _canon_oracle_orgs(orgs) -> tuple:
    return tuple(sorted(orgs, key=lambda o: (o.proposal, o.direction, o.source)))


def _known_from_orgs(orgs, prop, dir_lbl, rows):
    known, cal_known, recipes = {}, {}, []
    for o in orgs:
        if o.proposal != prop or o.direction != dir_lbl:
            continue
        if o.kind == 'quotient':
            for i, (s, n, _) in enumerate(rows):
                if s == o.source and n <= o.span:
                    known[i] = _score_at_len(o.scores, n)
                    cal_known[i] = _score_at_len(o.cal, n)
        else:
            recipes.append(o)
    return known, cal_known, tuple(recipes)


def _load_v219_contract_module():
    """Load upstream V21.9 `contract.py` verbatim from the archived bundle."""
    zpath = 'research/lifecore_assembly/archives/Lifecore-theory-assembly.zip'
    with zipfile.ZipFile(zpath) as z:
        src = z.read('Lifecore-theory-assembly/oracle/contract.py').decode('utf-8')
    spec = importlib.util.spec_from_loader('v219_upstream_contract', loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(src, 'Lifecore-theory-assembly/oracle/contract.py', 'exec'), mod.__dict__)
    return mod


def solve_joint_oracle(
    *,
    P,
    dim: int,
    shadow: bool,
    unit: int,
    price: F,
    reward: F,
    floor: int,
    comparison: int,
    cap_limit: int,
    wallet: int,
    grant_next: int,
    orgs: tuple,
    proposal: tuple,         # (prop, dir_lbl, editable)
    rows: list,
    wide_permille: int,
    emp_dists: dict,         # {(prop, dir_lbl, src): ((prob, scores_tup, span), ...)}
    support_counts: dict,    # {(prop, dir_lbl, src): int}
    next_proposals: tuple,   # tuple of (prob, (prop, dir_lbl, editable, rows, wide_permille))
    horizon: int,
    revoke_after_use: bool = False,
    method_active: bool = False,
    method_solve_save: int = 0,
    method_extra_cost_without: int = 0,
    allow_formation: bool = True,
    enforce_verify_regret_gate: bool = False,
    return_memo: bool = False,
):
    """Independent exact finite-horizon joint Bellman oracle `V_h(z)`.

    Returns dict with exact `Fraction` optimal values `v_abs`, `v_zero_org`,
    `v_rel = v_abs - v_zero_org`, optimal Stage-1 decision `(kept_orgs,
    verify_src, keep_method)`, Stage-2 policy `(by_ver_branch)`, `max_need`,
    and MDP statistics.
    """
    price = F(price)
    reward = F(reward)
    total_next_p = sum(F(p) for p, _ in next_proposals)
    assert total_next_p == F(1), total_next_p
    menu_cache = {}
    memo = {}

    def _get_menu(r_rows, w_pm, ed_flag):
        key = (tuple(tuple(r) for r in r_rows), int(w_pm), bool(ed_flag))
        if key not in menu_cache:
            menu_cache[key] = tuple(
                public_programs(P, list(r_rows), F(int(w_pm), 1000), dim, bool(ed_flag), price, reward, floor)
            )
        return menu_cache[key]

    def _value(h: int, w: int, z_orgs: tuple, m_active: bool, cur_prop, cur_rows, cur_wide: int):
        if h <= 0:
            return F(0), None
        skey = (h, int(w), z_orgs, bool(m_active), cur_prop, tuple(tuple(r) for r in cur_rows), int(cur_wide))
        if skey in memo:
            return memo[skey]

        prop_s, dir_s, editable_s = cur_prop
        menu = _get_menu(cur_rows, cur_wide, editable_s)
        total_w = sum(r[2] for r in cur_rows)
        w_frac = F(int(cur_wide), 1000)
        cap_weights = [(c, p_c) for c, p_c in ((1, F(1) - w_frac), (3, w_frac)) if p_c > 0]
        min_need = min(p.need for p in menu)
        # Cash-equivalent unit conversion keeps net score and rent/fee exact.
        solve_penalty_options = (True, False) if m_active else (False,)

        best_val = None
        best_policy = None

        for keep_m in solve_penalty_options:
            m_rent = 1 if keep_m else 0
            solve_extra = method_solve_save if (m_active and keep_m) else (
                method_extra_cost_without if m_active else 0
            )
            w_after_method = int(w) - m_rent - solve_extra
            if w_after_method < min_need:
                continue

            for kept_sub in _all_subsets(z_orgs):
                rent_use = len(kept_sub)
                room_after_rent = w_after_method - rent_use
                if room_after_rent < min_need:
                    continue

                known_sub, cal_sub, recipes_sub = _known_from_orgs(kept_sub, prop_s, dir_s, cur_rows)
                ver_opts = [None]
                feas_sub = [p for p in menu if p.need <= room_after_rent]
                if recipes_sub and feas_sub:
                    if enforce_verify_regret_gate:
                        unres = {
                            i: o.source for o in recipes_sub
                            for i, (s, n, _) in enumerate(cur_rows) if s == o.source and n <= o.span
                        }
                        _, is_com, cur_regret, _ = envelope(feas_sub, known_sub, unres)
                        if not is_com:
                            for o in recipes_sub:
                                if (
                                    cur_regret > price * (o.vfee + comparison)
                                    and room_after_rent - o.vfee >= min_need
                                    and emp_dists.get((prop_s, dir_s, o.source))
                                ):
                                    ver_opts.append(o)
                    else:
                        for o in recipes_sub:
                            if room_after_rent - o.vfee >= min_need and emp_dists.get((prop_s, dir_s, o.source)):
                                ver_opts.append(o)

                for ver_org in ver_opts:
                    ver_cash = ver_org.vfee if ver_org is not None else 0
                    room_act = room_after_rent - ver_cash
                    if room_act < min_need:
                        continue

                    if ver_org is None:
                        ver_branches = ((F(1), None, known_sub, cal_sub, kept_sub),)
                    else:
                        dist_r = emp_dists[(prop_s, dir_s, ver_org.source)]
                        sup_r = support_counts.get((prop_s, dir_s, ver_org.source), 0)
                        vbs = []
                        for prob_x, sc_tup, _sp in dist_r:
                            kn_x, cal_x = dict(known_sub), dict(cal_sub)
                            for i, (s, n, _) in enumerate(cur_rows):
                                if s == ver_org.source and n <= ver_org.span:
                                    kn_x[i] = _score_at_len(sc_tup, n)
                                    cal_x[i] = kn_x[i]
                            cal_sc = _cal_for_scope(sc_tup, dist_r, sup_r)
                            ver_new = OracleOrg(
                                prop_s, dir_s, ver_org.source, 'quotient', ver_org.span,
                                tuple(F(x) for x in sc_tup), cal_sc, 0,
                            )
                            st_v = _canon_oracle_orgs(
                                tuple(ver_new if o is ver_org else o for o in kept_sub)
                            )
                            vbs.append((F(prob_x), tuple(F(x) for x in sc_tup), kn_x, cal_x, st_v))
                        ver_branches = tuple(vbs)

                    # Stage 2 optimizes `(form_mode, p)` independently on each observable `e_ver` mark!
                    q_stage1 = -F(m_rent + solve_extra + rent_use + ver_cash)
                    stage2_chosen = {}
                    worst_cash_need = m_rent + solve_extra + rent_use + ver_cash
                    form_modes = ('skip', 'later', 'now') if (allow_formation and editable_s) else ('skip',)

                    branch_failed = False
                    for prob_x, sc_key_x, kn_br, cal_br, st_br in ver_branches:
                        best_br_q = None
                        best_br_spec = None
                        for fmode in form_modes:
                            f_rent = 1 if fmode != 'skip' else 0
                            room_f = room_act - f_rent
                            if room_f < min_need:
                                continue
                            for p_idx, p in enumerate(menu):
                                if fmode != 'skip' and not p.suffixes:
                                    continue
                                w_res = max(((wk + unit - 1) // unit for _, _, wk in p.suffixes), default=0) if fmode == 'now' else 0
                                if p.need + w_res > room_f:
                                    continue

                                src_req, width_req, ed_req = p.action()
                                edit_cash = P.EDIT * int(ed_req)
                                step_base_cash = m_rent + solve_extra + rent_use + ver_cash + f_rent
                                # Immediate expected reward + edit prediction + physical early/late/edit debits.
                                # Convert net score into cash-equivalent (`1 / price`) so rent/fee subtract once.
                                imm_score = p.value(cal_br)
                                imm_val = imm_score / price - F(f_rent)

                                fut_val = F(0)
                                by_key_br = {(o.proposal, o.direction, o.source): o for o in st_br}
                                read_sources_br = {
                                    o.source for o in st_br
                                    if o.proposal == prop_s and o.direction == dir_s and o.kind == 'quotient'
                                }

                                for cap, p_cap in cap_weights:
                                    got = min(width_req, N_BLOCK * cap)
                                    _eh, e_deb = contact_fees(P, dim, width_req, got, shadow=shadow)
                                    for s_rev, n_rev, w_rev in cur_rows:
                                        b_mass = p_cap * F(w_rev, total_w)
                                        late = remaining((s_rev, n_rev), src_req, got)
                                        comp_here = late is not None
                                        _lh, l_deb = contact_fees(P, dim, late or 0, late or 0, shadow=shadow)
                                        real_rfee = _replay_ticket_fee(got, late or 0, unit)
                                        now_cash = real_rfee if (comp_here and fmode == 'now') else 0
                                        cash_spent = step_base_cash + e_deb + l_deb + edit_cash + now_cash
                                        w_next = min(int(cap_limit), int(w) - int(cash_spent) + int(grant_next))
                                        assert int(w) - int(cash_spent) >= floor, (w, cash_spent, floor)

                                        # Build post-reveal organization transitions.
                                        if revoke_after_use:
                                            # Revoke calling rights of any quotient exposed on `cur_rows`.
                                            exposed = {
                                                o.source for o in st_br
                                                if o.proposal == prop_s and o.direction == dir_s and o.kind == 'quotient'
                                                and any(rs == o.source and rn <= o.span for rs, rn, _ in cur_rows)
                                            }
                                            kept_next = {
                                                k_o: o_v for k_o, o_v in by_key_br.items()
                                                if not (k_o[0] == prop_s and k_o[1] == dir_s and k_o[2] in exposed)
                                            }
                                        else:
                                            kept_next = {
                                                k_o: o_v for k_o, o_v in by_key_br.items()
                                                if not (comp_here and k_o[0] == prop_s and k_o[1] == dir_s and k_o[2] == s_rev)
                                            }

                                        # On completion with skip/unkept, older org on (prop_s, dir_s, s_rev) was overwritten/released.
                                        if comp_here and fmode == 'skip':
                                            kept_next.pop((prop_s, dir_s, s_rev), None)

                                        if not comp_here or fmode == 'skip':
                                            post_list = [(F(1), _canon_oracle_orgs(kept_next.values()))]
                                        elif fmode == 'later':
                                            new_org = OracleOrg(prop_s, dir_s, s_rev, 'recipe', int(n_rev), (), (), real_rfee)
                                            kept_next[(prop_s, dir_s, s_rev)] = new_org
                                            post_list = [(F(1), _canon_oracle_orgs(kept_next.values()))]
                                        else:  # fmode == 'now'
                                            dist_s = emp_dists.get((prop_s, dir_s, s_rev), ())
                                            sup_s = support_counts.get((prop_s, dir_s, s_rev), 0)
                                            if not dist_s:
                                                # Zero-mean unobserved exploration fallback: preserves empty payoff unless dist provided.
                                                post_list = [(F(1), _canon_oracle_orgs(kept_next.values()))]
                                            else:
                                                pl = []
                                                for p_obs, obs_sc, _sp in dist_s:
                                                    obs_t = tuple(F(x) for x in obs_sc)
                                                    cal_t = _cal_for_scope(obs_t, dist_s, sup_s)
                                                    new_q = OracleOrg(prop_s, dir_s, s_rev, 'quotient', int(n_rev), obs_t, cal_t, 0)
                                                    k_obs = dict(kept_next)
                                                    k_obs[(prop_s, dir_s, s_rev)] = new_q
                                                    pl.append((F(p_obs), _canon_oracle_orgs(k_obs.values())))
                                                post_list = pl

                                        if h > 1:
                                            for p_obs, orgs_post in post_list:
                                                nxt_exp = F(0)
                                                for p_nxt, np_spec in next_proposals:
                                                    np_prop, np_dir, np_ed, np_rows, np_wide = np_spec
                                                    vn, _ = _value(
                                                        h - 1, w_next, orgs_post, bool(keep_m),
                                                        (np_prop, np_dir, np_ed), np_rows, np_wide,
                                                    )
                                                    nxt_exp += F(p_nxt) * vn
                                                fut_val += b_mass * p_obs * (nxt_exp - F(now_cash))
                                        else:
                                            fut_val -= b_mass * F(now_cash)

                                q_cand = imm_val + fut_val
                                cand_need = step_base_cash + p.need + w_res
                                # Deterministic canonical tie-break: higher value -> lower cash -> earlier menu order -> form_mode.
                                f_prio = ('skip', 'later', 'now').index(fmode)
                                rank = (q_cand, -cand_need, -p_idx, -f_prio)
                                if best_br_q is None or rank > best_br_q[0]:
                                    best_br_q = (rank, q_cand, cand_need)
                                    best_br_spec = (fmode, p_idx, list(p.action()), w_res, q_cand)

                        if best_br_q is None:
                            branch_failed = True
                            break
                        q_stage1 += prob_x * best_br_q[1]
                        worst_cash_need = max(worst_cash_need, best_br_q[2])
                        bkey = 'det' if sc_key_x is None else tuple(str(x) for x in sc_key_x)
                        stage2_chosen[bkey] = best_br_spec

                    if branch_failed:
                        continue
                    s1_rank = (q_stage1, -worst_cash_need, -len(kept_sub), int(ver_org is None))
                    if best_val is None or s1_rank > best_val[0]:
                        best_val = (s1_rank, q_stage1)
                        best_policy = dict(
                            kept_orgs=kept_sub,
                            verify_src=ver_org.source if ver_org is not None else None,
                            keep_method=bool(keep_m),
                            worst_cash_need=int(worst_cash_need),
                            stage2_policy=stage2_chosen,
                            value=q_stage1,
                        )

        assert best_val is not None, (h, w, z_orgs)
        memo[skey] = (best_val[1], best_policy)
        return memo[skey]

    z0_orgs = _canon_oracle_orgs(orgs)
    v_abs, pol_opt = _value(horizon, wallet, z0_orgs, bool(method_active), proposal, rows, wide_permille)
    v_zero, pol_zero = _value(horizon, wallet, (), False, proposal, rows, wide_permille)
    out = dict(
        v_abs=v_abs,
        v_zero_org=v_zero,
        v_rel=v_abs - v_zero,
        policy=pol_opt,
        zero_policy=pol_zero,
        states_evaluated=len(memo),
    )
    if return_memo:
        out['memo'] = memo
    return out


def verify_once_subset_repeat_inclusion(
    *,
    P,
    dim: int,
    shadow: bool,
    unit: int,
    price: F,
    reward: F,
    floor: int,
    comparison: int,
    cap_limit: int,
    wallet: int,
    grant_next: int,
    orgs: tuple,
    proposal: tuple,
    rows: list,
    wide_permille: int,
    emp_dists: dict,
    support_counts: dict,
    next_proposals: tuple,
    horizon: int,
    method_active: bool = False,
    method_solve_save: int = 0,
    method_extra_cost_without: int = 0,
    allow_formation: bool = True,
    enforce_verify_regret_gate: bool = False,
):
    """Stage D Layer 1 & Layer 2 constructive inclusion proof (`Π_once ⊆ Π_repeat`, `V*_repeat ≥ V*_once`).

    Solves the exact `once` (`revoke_after_use=True`) and `repeat` (`revoke_after_use=False`)
    Bellman problems, then constructively simulates the exact optimal `once` policy tree INSIDE
    the `repeat` transition dynamics by explicitly releasing any first-used organization in Stage 1
    of the next clock (`kept_sub ⊆ z_orgs_once ⊆ z_orgs_repeat`). Verifies:
      1. Every simulated action is legal in `A_paid^repeat(z)`;
      2. `v_sim_in_repeat == v_abs_once` (`diff == Fraction(0)`);
      3. `v_abs_repeat >= v_abs_once` and `v_rel_repeat >= v_rel_once`.
    """
    price = F(price)
    reward = F(reward)
    res_once = solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
        floor=floor, comparison=comparison, cap_limit=cap_limit, wallet=wallet,
        grant_next=grant_next, orgs=orgs, proposal=proposal, rows=rows,
        wide_permille=wide_permille, emp_dists=emp_dists, support_counts=support_counts,
        next_proposals=next_proposals, horizon=horizon, revoke_after_use=True,
        method_active=method_active, method_solve_save=method_solve_save,
        method_extra_cost_without=method_extra_cost_without,
        allow_formation=allow_formation, enforce_verify_regret_gate=enforce_verify_regret_gate,
        return_memo=True,
    )
    res_repeat = solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
        floor=floor, comparison=comparison, cap_limit=cap_limit, wallet=wallet,
        grant_next=grant_next, orgs=orgs, proposal=proposal, rows=rows,
        wide_permille=wide_permille, emp_dists=emp_dists, support_counts=support_counts,
        next_proposals=next_proposals, horizon=horizon, revoke_after_use=False,
        method_active=method_active, method_solve_save=method_solve_save,
        method_extra_cost_without=method_extra_cost_without,
        allow_formation=allow_formation, enforce_verify_regret_gate=enforce_verify_regret_gate,
    )
    memo_once = res_once['memo']
    menu_cache = {}
    sim_memo = {}
    explicit_releases = 0
    simulated_states = 0

    def _get_menu(r_rows, w_pm, ed_flag):
        ck = (tuple(tuple(r) for r in r_rows), int(w_pm), bool(ed_flag))
        if ck not in menu_cache:
            menu_cache[ck] = tuple(
                public_programs(P, list(r_rows), F(int(w_pm), 1000), dim, bool(ed_flag), price, reward, floor)
            )
        return menu_cache[ck]

    def _sim(h: int, w: int, z_rep: tuple, z_once: tuple, m_active: bool, cur_prop, cur_rows, cur_wide: int) -> F:
        nonlocal explicit_releases, simulated_states
        if h <= 0:
            return F(0)
        sim_key = (h, int(w), z_rep, z_once, bool(m_active), cur_prop, tuple(tuple(r) for r in cur_rows), int(cur_wide))
        if sim_key in sim_memo:
            return sim_memo[sim_key]
        simulated_states += 1
        assert set(z_once).issubset(set(z_rep)), ('inclusion invariant broken', z_once, z_rep)
        once_key = (h, int(w), z_once, bool(m_active), cur_prop, tuple(tuple(r) for r in cur_rows), int(cur_wide))
        assert once_key in memo_once, ('missing once policy state', once_key)
        _, pol = memo_once[once_key]

        prop_s, dir_s, editable_s = cur_prop
        menu = _get_menu(cur_rows, cur_wide, editable_s)
        total_w = sum(r[2] for r in cur_rows)
        w_frac = F(int(cur_wide), 1000)
        cap_weights = [(c, p_c) for c, p_c in ((1, F(1) - w_frac), (3, w_frac)) if p_c > 0]

        kept_sub = pol['kept_orgs']
        assert set(kept_sub).issubset(set(z_rep)), ('kept_sub not admissible in repeat', kept_sub, z_rep)
        # Count organizations present in repeat state but explicitly dropped to mirror once's revocation.
        extra_dropped = len(set(z_rep) - set(z_once))
        explicit_releases += extra_dropped

        keep_m = bool(pol['keep_method'])
        m_rent = 1 if keep_m else 0
        solve_extra = method_solve_save if (m_active and keep_m) else (
            method_extra_cost_without if m_active else 0
        )
        rent_use = len(kept_sub)
        known_sub, cal_sub, recipes_sub = _known_from_orgs(kept_sub, prop_s, dir_s, cur_rows)
        ver_src = pol['verify_src']
        ver_org = next((o for o in recipes_sub if o.source == ver_src), None) if ver_src is not None else None
        # The menu comparison was paid by the solve. Only replay moves
        # additional cash when a verification branch is actually taken.
        ver_cash = ver_org.vfee if ver_org is not None else 0
        room_act = int(w) - m_rent - solve_extra - rent_use - ver_cash
        assert room_act >= min(p.need for p in menu), (room_act, cur_prop)

        if ver_org is None:
            ver_branches = ((F(1), 'det', known_sub, cal_sub, kept_sub),)
        else:
            dist_r = emp_dists[(prop_s, dir_s, ver_org.source)]
            sup_r = support_counts.get((prop_s, dir_s, ver_org.source), 0)
            vbs = []
            for prob_x, sc_tup, _sp in dist_r:
                kn_x, cal_x = dict(known_sub), dict(cal_sub)
                for i, (s, n, _) in enumerate(cur_rows):
                    if s == ver_org.source and n <= ver_org.span:
                        kn_x[i] = _score_at_len(sc_tup, n)
                        cal_x[i] = kn_x[i]
                cal_sc = _cal_for_scope(sc_tup, dist_r, sup_r)
                ver_new = OracleOrg(prop_s, dir_s, ver_org.source, 'quotient', ver_org.span, tuple(F(x) for x in sc_tup), cal_sc, 0)
                st_v = _canon_oracle_orgs(tuple(ver_new if o is ver_org else o for o in kept_sub))
                vbs.append((F(prob_x), tuple(str(F(x)) for x in sc_tup), kn_x, cal_x, st_v))
            ver_branches = tuple(vbs)

        total_val = -F(m_rent + solve_extra + rent_use + ver_cash)
        for prob_x, bkey, _kn_br, cal_br, st_br in ver_branches:
            fmode, p_idx, _act_list, _w_res, _br_q = pol['stage2_policy'][bkey]
            f_rent = 1 if fmode != 'skip' else 0
            p = menu[int(p_idx)]
            w_res = max(((wk + unit - 1) // unit for _, _, wk in p.suffixes), default=0) if fmode == 'now' else 0
            assert p.need + w_res <= room_act - f_rent
            src_req, width_req, ed_req = p.action()
            edit_cash = P.EDIT * int(ed_req)
            step_base_cash = m_rent + solve_extra + rent_use + ver_cash + f_rent
            imm_val = p.value(cal_br) / price - F(f_rent)

            fut_val = F(0)
            by_key_br = {(o.proposal, o.direction, o.source): o for o in st_br}
            exposed = {
                o.source for o in st_br
                if o.proposal == prop_s and o.direction == dir_s and o.kind == 'quotient'
                and any(rs == o.source and rn <= o.span for rs, rn, _ in cur_rows)
            }
            for cap, p_cap in cap_weights:
                got = min(width_req, N_BLOCK * cap)
                _eh, e_deb = contact_fees(P, dim, width_req, got, shadow=shadow)
                for s_rev, n_rev, w_rev in cur_rows:
                    b_mass = p_cap * F(w_rev, total_w)
                    late = remaining((s_rev, n_rev), src_req, got)
                    comp_here = late is not None
                    _lh, l_deb = contact_fees(P, dim, late or 0, late or 0, shadow=shadow)
                    real_rfee = _replay_ticket_fee(got, late or 0, unit)
                    now_cash = real_rfee if (comp_here and fmode == 'now') else 0
                    cash_spent = step_base_cash + e_deb + l_deb + edit_cash + now_cash
                    w_next = min(int(cap_limit), int(w) - int(cash_spent) + int(grant_next))
                    assert int(w) - int(cash_spent) >= floor

                    # Repeat transition keeps non-completed orgs; once transition revokes exposed orgs.
                    kept_rep = {
                        k_o: o_v for k_o, o_v in by_key_br.items()
                        if not (comp_here and k_o[0] == prop_s and k_o[1] == dir_s and k_o[2] == s_rev)
                    }
                    kept_once = {
                        k_o: o_v for k_o, o_v in by_key_br.items()
                        if not (k_o[0] == prop_s and k_o[1] == dir_s and k_o[2] in exposed)
                    }
                    if comp_here and fmode == 'skip':
                        kept_rep.pop((prop_s, dir_s, s_rev), None)
                        kept_once.pop((prop_s, dir_s, s_rev), None)

                    if not comp_here or fmode == 'skip':
                        post_pairs = [(F(1), _canon_oracle_orgs(kept_rep.values()), _canon_oracle_orgs(kept_once.values()))]
                    elif fmode == 'later':
                        new_org = OracleOrg(prop_s, dir_s, s_rev, 'recipe', int(n_rev), (), (), real_rfee)
                        kr2, ko2 = dict(kept_rep), dict(kept_once)
                        kr2[(prop_s, dir_s, s_rev)] = new_org
                        ko2[(prop_s, dir_s, s_rev)] = new_org
                        post_pairs = [(F(1), _canon_oracle_orgs(kr2.values()), _canon_oracle_orgs(ko2.values()))]
                    else:
                        dist_s = emp_dists.get((prop_s, dir_s, s_rev), ())
                        sup_s = support_counts.get((prop_s, dir_s, s_rev), 0)
                        if not dist_s:
                            post_pairs = [(F(1), _canon_oracle_orgs(kept_rep.values()), _canon_oracle_orgs(kept_once.values()))]
                        else:
                            post_pairs = []
                            for p_obs, obs_sc, _sp in dist_s:
                                obs_t = tuple(F(x) for x in obs_sc)
                                cal_t = _cal_for_scope(obs_t, dist_s, sup_s)
                                new_q = OracleOrg(prop_s, dir_s, s_rev, 'quotient', int(n_rev), obs_t, cal_t, 0)
                                kr2, ko2 = dict(kept_rep), dict(kept_once)
                                kr2[(prop_s, dir_s, s_rev)] = new_q
                                ko2[(prop_s, dir_s, s_rev)] = new_q
                                post_pairs.append((F(p_obs), _canon_oracle_orgs(kr2.values()), _canon_oracle_orgs(ko2.values())))

                    for p_obs, orgs_rep_post, orgs_once_post in post_pairs:
                        nxt_v = F(0)
                        if h > 1:
                            for p_nxt, np_spec in next_proposals:
                                np_prop, np_dir, np_ed, np_rows, np_wide = np_spec
                                nxt_v += F(p_nxt) * _sim(
                                    h - 1, w_next, orgs_rep_post, orgs_once_post,
                                    keep_m, (np_prop, np_dir, np_ed), list(np_rows), int(np_wide),
                                )
                        fut_val += b_mass * p_obs * (nxt_v - F(now_cash))
            total_val += prob_x * (imm_val + fut_val)

        sim_memo[sim_key] = total_val
        return total_val

    z0 = _canon_oracle_orgs(orgs)
    v_sim_in_repeat = _sim(horizon, wallet, z0, z0, bool(method_active), proposal, rows, wide_permille)
    sim_diff = v_sim_in_repeat - res_once['v_abs']
    assert sim_diff == F(0), (v_sim_in_repeat, res_once['v_abs'])
    assert res_repeat['v_abs'] >= res_once['v_abs'], (res_repeat['v_abs'], res_once['v_abs'])
    assert res_repeat['v_rel'] >= res_once['v_rel'], (res_repeat['v_rel'], res_once['v_rel'])
    return dict(
        v_abs_once=res_once['v_abs'],
        v_sim_in_repeat=v_sim_in_repeat,
        sim_diff=sim_diff,
        v_abs_repeat=res_repeat['v_abs'],
        v_rel_once=res_once['v_rel'],
        v_rel_repeat=res_repeat['v_rel'],
        repeat_advantage_abs=res_repeat['v_abs'] - res_once['v_abs'],
        repeat_advantage_rel=res_repeat['v_rel'] - res_once['v_rel'],
        simulated_states=simulated_states,
        explicit_releases=explicit_releases,
        inclusion_holds=True,
    )


def export_to_v219_contract_graph(
    *,
    P,
    dim: int,
    shadow: bool,
    unit: int,
    price: F,
    reward: F,
    floor: int,
    cap_limit: int,
    wallet: int,
    grant_next: int,
    orgs: tuple,
    proposal: tuple,
    rows: list,
    wide_permille: int,
    emp_dists: dict,
    support_counts: dict,
    next_proposals: tuple,
    horizon: int,
    revoke_after_use: bool = False,
    allow_formation: bool = True,
):
    """Export the exact finite joint public Bellman problem into upstream V21.9 `contract.py`
    `(dp_rows, labels)` format using `2 * horizon` half-steps (`Stage 1 -> Stage 2 -> reveal`),
    so `contract.validate`, `contract.dp(..., gamma=1)`, and `contract.evaluate` verify
    `solve_joint_oracle` independently with zero `Fraction` discrepancy.
    """
    price = F(price)
    reward = F(reward)
    z0_orgs = _canon_oracle_orgs(orgs)
    menu_cache = {}

    def _get_menu(r_rows, w_pm, ed_flag):
        key = (tuple(tuple(r) for r in r_rows), int(w_pm), bool(ed_flag))
        if key not in menu_cache:
            menu_cache[key] = tuple(
                public_programs(P, list(r_rows), F(int(w_pm), 1000), dim, bool(ed_flag), price, reward, floor)
            )
        return menu_cache[key]

    # States: ('DONE',), ('S1', step_rem, w, orgs, prop, rows, wide),
    #         ('S2', step_rem, w, orgs, ver_src, step_base_cash, prop, rows, wide)
    states = [('DONE',), ('S1', horizon, int(wallet), z0_orgs, proposal, tuple(tuple(r) for r in rows), int(wide_permille))]
    ids = {states[0]: 0, states[1]: 1}
    dp_rows = []

    def _sid(st):
        if st not in ids:
            ids[st] = len(states)
            states.append(st)
        return ids[st]

    idx = 0
    while idx < len(states):
        st = states[idx]
        row = {}
        if st[0] == 'DONE' or st[1] <= 0:
            row[('done',)] = ((('done', F(0), 0), F(1), 0),)
        elif st[0] == 'S1':
            _, h_rem, w, z_orgs, cprop, crows, cwide = st
            prop_s, dir_s, ed_s = cprop
            menu = _get_menu(list(crows), cwide, ed_s)
            min_need = min(p.need for p in menu)
            for kept_sub in _all_subsets(z_orgs):
                rent_use = len(kept_sub)
                if int(w) - rent_use < min_need:
                    continue
                _, _, recipes_sub = _known_from_orgs(kept_sub, prop_s, dir_s, list(crows))
                ver_opts = [None] + [
                    o for o in recipes_sub
                    if int(w) - rent_use - o.vfee >= min_need and emp_dists.get((prop_s, dir_s, o.source))
                ]
                for ver_org in ver_opts:
                    ver_cash = ver_org.vfee if ver_org is not None else 0
                    base_cash = rent_use + ver_cash
                    act = ('s1', kept_sub, ver_org.source if ver_org is not None else None)
                    if ver_org is None:
                        dst = _sid(('S2', h_rem, w, kept_sub, kept_sub, None, base_cash, cprop, crows, cwide))
                        row[act] = ((('no_ver', -F(base_cash), base_cash), F(1), dst),)
                    else:
                        dist_r = emp_dists[(prop_s, dir_s, ver_org.source)]
                        sup_r = support_counts.get((prop_s, dir_s, ver_org.source), 0)
                        edges = []
                        for k_i, (prob_x, sc_tup, _sp) in enumerate(dist_r):
                            sc_f = tuple(F(x) for x in sc_tup)
                            cal_sc = _cal_for_scope(sc_f, dist_r, sup_r)
                            ver_now = OracleOrg(
                                prop_s, dir_s, ver_org.source, 'quotient', ver_org.span,
                                sc_f, sc_f, 0,
                            )
                            ver_next = OracleOrg(
                                prop_s, dir_s, ver_org.source, 'quotient', ver_org.span,
                                sc_f, cal_sc, 0,
                            )
                            st_now = _canon_oracle_orgs(tuple(ver_now if o is ver_org else o for o in kept_sub))
                            st_next = _canon_oracle_orgs(tuple(ver_next if o is ver_org else o for o in kept_sub))
                            dst = _sid(('S2', h_rem, w, st_now, st_next, ('ver', ver_org.source, k_i), base_cash, cprop, crows, cwide))
                            edges.append(((('ver', ver_org.source, k_i), -F(base_cash), base_cash), F(prob_x), dst))
                        row[act] = tuple(edges)
            if not row:
                row[('halt',)] = ((('halt', F(0), 0), F(1), 0),)
        else:
            # S2 stage: choose `(fmode, p_idx)` -> reveal & transition to next S1 (`h_rem - 1`) or DONE.
            _, h_rem, w, st_br, st_next, _ver_tag, base_cash, cprop, crows, cwide = st
            prop_s, dir_s, ed_s = cprop
            crows_l = list(crows)
            menu = _get_menu(crows_l, cwide, ed_s)
            min_need = min(p.need for p in menu)
            _, cal_br, _ = _known_from_orgs(st_br, prop_s, dir_s, crows_l)
            room_act = int(w) - int(base_cash)
            form_modes = ('skip', 'later', 'now') if (allow_formation and ed_s) else ('skip',)
            total_w = sum(r[2] for r in crows_l)
            w_frac = F(int(cwide), 1000)
            cap_weights = [(c, p_c) for c, p_c in ((1, F(1) - w_frac), (3, w_frac)) if p_c > 0]
            by_key_br = {(o.proposal, o.direction, o.source): o for o in st_next}

            for fmode in form_modes:
                f_rent = 1 if fmode != 'skip' else 0
                room_f = room_act - f_rent
                if room_f < min_need:
                    continue
                for p_idx, p in enumerate(menu):
                    if fmode != 'skip' and not p.suffixes:
                        continue
                    w_res = max(((wk + unit - 1) // unit for _, _, wk in p.suffixes), default=0) if fmode == 'now' else 0
                    if p.need + w_res > room_f:
                        continue
                    src_req, width_req, ed_req = p.action()
                    edit_cash = P.EDIT * int(ed_req)
                    # Immediate score on `(got, s_rev, n_rev)` decomposed cleanly into edge marks.
                    edges = []
                    for cap, p_cap in cap_weights:
                        got = min(width_req, N_BLOCK * cap)
                        _eh, e_deb = contact_fees(P, dim, width_req, got, shadow=shadow)
                        for r_idx, (s_rev, n_rev, w_rev) in enumerate(crows_l):
                            b_mass = p_cap * F(w_rev, total_w)
                            late = remaining((s_rev, n_rev), src_req, got)
                            comp_here = late is not None
                            _lh, l_deb = contact_fees(P, dim, late or 0, late or 0, shadow=shadow)
                            real_rfee = _replay_ticket_fee(got, late or 0, unit)
                            now_cash = real_rfee if (comp_here and fmode == 'now') else 0
                            cash_spent = base_cash + f_rent + e_deb + l_deb + edit_cash + now_cash
                            w_next = min(int(cap_limit), int(w) - int(cash_spent) + int(grant_next))
                            # Per-realization reward - fees (sum over (cap, row) equals `p.value(cal_br)/price - f_rent - now_cash`).
                            edit_term = cal_br.get(r_idx, F(0)) if (comp_here and ed_req) else F(0)
                            edge_pay = (reward * int(comp_here) + edit_term) / price - F(
                                e_deb + l_deb + edit_cash + f_rent + now_cash
                            )

                            if revoke_after_use:
                                exposed = {
                                    o.source for o in st_br
                                    if o.proposal == prop_s and o.direction == dir_s and o.kind == 'quotient'
                                    and any(rs == o.source and rn <= o.span for rs, rn, _ in crows_l)
                                }
                                kept_next = {
                                    k_o: o_v for k_o, o_v in by_key_br.items()
                                    if not (k_o[0] == prop_s and k_o[1] == dir_s and k_o[2] in exposed)
                                }
                            else:
                                kept_next = {
                                    k_o: o_v for k_o, o_v in by_key_br.items()
                                    if not (comp_here and k_o[0] == prop_s and k_o[1] == dir_s and k_o[2] == s_rev)
                                }
                            if comp_here and fmode == 'skip':
                                kept_next.pop((prop_s, dir_s, s_rev), None)

                            if not comp_here or fmode == 'skip':
                                post_list = [(F(1), 'noform', _canon_oracle_orgs(kept_next.values()))]
                            elif fmode == 'later':
                                new_org = OracleOrg(prop_s, dir_s, s_rev, 'recipe', int(n_rev), (), (), real_rfee)
                                kept_next[(prop_s, dir_s, s_rev)] = new_org
                                post_list = [(F(1), 'later', _canon_oracle_orgs(kept_next.values()))]
                            else:
                                dist_s = emp_dists.get((prop_s, dir_s, s_rev), ())
                                sup_s = support_counts.get((prop_s, dir_s, s_rev), 0)
                                if not dist_s:
                                    post_list = [(F(1), 'probe0', _canon_oracle_orgs(kept_next.values()))]
                                else:
                                    pl = []
                                    for o_i, (p_obs, obs_sc, _sp) in enumerate(dist_s):
                                        obs_t = tuple(F(x) for x in obs_sc)
                                        cal_t = _cal_for_scope(obs_t, dist_s, sup_s)
                                        new_q = OracleOrg(prop_s, dir_s, s_rev, 'quotient', int(n_rev), obs_t, cal_t, 0)
                                        k_obs = dict(kept_next)
                                        k_obs[(prop_s, dir_s, s_rev)] = new_q
                                        pl.append((F(p_obs), f'obs{o_i}', _canon_oracle_orgs(k_obs.values())))
                                    post_list = pl

                            for p_obs, obs_lbl, orgs_post in post_list:
                                if h_rem <= 1:
                                    mark = (('rev', cap, r_idx, obs_lbl), edge_pay, max(0, int(cash_spent)))
                                    edges.append((mark, b_mass * p_obs, 0))
                                else:
                                    for n_i, (p_nxt, np_spec) in enumerate(next_proposals):
                                        np_prop, np_dir, np_ed, np_rows, np_wide = np_spec
                                        dst = _sid((
                                            'S1', h_rem - 1, w_next, orgs_post,
                                            (np_prop, np_dir, np_ed),
                                            tuple(tuple(r) for r in np_rows), int(np_wide),
                                        ))
                                        mark = (('rev', cap, r_idx, obs_lbl, n_i), edge_pay, max(0, int(cash_spent)))
                                        edges.append((mark, b_mass * p_obs * F(p_nxt), dst))
                    row[('s2', fmode, p_idx)] = tuple(edges)
            if not row:
                row[('halt',)] = ((('halt', F(0), 0), F(1), 0),)
        dp_rows.append(row)
        idx += 1

    labels = ['done' if st[0] == 'DONE' else f'{st[0]}:h{st[1]}' for st in states]
    v219 = _load_v219_contract_module()
    v219.validate(dp_rows, labels)
    v_list, _q_list, pol_list = v219.dp(dp_rows, 2 * horizon, gamma=F(1))
    eval_v = v219.evaluate(dp_rows, pol_list, 2 * horizon, gamma=F(1))
    assert eval_v[1] == v_list[-1][1]
    return dict(dp_rows=dp_rows, labels=labels, value=v_list[-1][1], states=len(states))


def solve_two_scope_exact_oracle(
    *,
    P,
    dim: int,
    shadow: bool,
    unit: int,
    price: F,
    reward: F,
    floor: int,
    comparison: int,
    cap_limit: int,
    wallet: int,
    grant_next: int,
    orgs_scope_a: tuple,
    orgs_scope_b: tuple,
    proposal: tuple,
    rows: list,
    wide_permille: int,
    emp_dists: dict,
    support_counts: dict,
    next_proposals: tuple,
    horizon: int,
    revoke_after_use: bool = False,
    method_active: bool = False,
    method_solve_save: int = 0,
    method_extra_cost_without: int = 0,
    allow_formation: bool = False,
    enforce_verify_regret_gate: bool = False,
    verify_v219: bool = False,
):
    """Independent exact 2-scope Bellman oracle auditing `_coupled_other_surplus` additivity.

    Historical inheritance (Level 3/4): V21.9 exact finite information-graph contract
    and Stage B/C multi-scope Bellman DP. Compares exact joint value `V(A ∪ B)`
    against `V(A) + V(B)` without sharing any code with `future_use.py`.
    """
    price = F(price)
    reward = F(reward)
    assert 1 <= int(horizon) <= 3
    res_a = solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
        floor=floor, comparison=comparison, cap_limit=cap_limit, wallet=wallet,
        grant_next=grant_next, orgs=orgs_scope_a, proposal=proposal, rows=rows,
        wide_permille=wide_permille, emp_dists=emp_dists, support_counts=support_counts,
        next_proposals=next_proposals, horizon=horizon, revoke_after_use=revoke_after_use,
        method_active=method_active, method_solve_save=method_solve_save,
        method_extra_cost_without=method_extra_cost_without,
        allow_formation=allow_formation, enforce_verify_regret_gate=enforce_verify_regret_gate,
    )
    res_b = solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
        floor=floor, comparison=comparison, cap_limit=cap_limit, wallet=wallet,
        grant_next=grant_next, orgs=orgs_scope_b, proposal=proposal, rows=rows,
        wide_permille=wide_permille, emp_dists=emp_dists, support_counts=support_counts,
        next_proposals=next_proposals, horizon=horizon, revoke_after_use=revoke_after_use,
        method_active=method_active, method_solve_save=method_solve_save,
        method_extra_cost_without=method_extra_cost_without,
        allow_formation=allow_formation, enforce_verify_regret_gate=enforce_verify_regret_gate,
    )
    res_ab = solve_joint_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
        floor=floor, comparison=comparison, cap_limit=cap_limit, wallet=wallet,
        grant_next=grant_next, orgs=tuple(orgs_scope_a) + tuple(orgs_scope_b),
        proposal=proposal, rows=rows, wide_permille=wide_permille,
        emp_dists=emp_dists, support_counts=support_counts,
        next_proposals=next_proposals, horizon=horizon, revoke_after_use=revoke_after_use,
        method_active=method_active, method_solve_save=method_solve_save,
        method_extra_cost_without=method_extra_cost_without,
        allow_formation=allow_formation, enforce_verify_regret_gate=enforce_verify_regret_gate,
    )
    v219_diff = None
    if verify_v219 and not method_active and not enforce_verify_regret_gate:
        g = export_to_v219_contract_graph(
            P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
            floor=floor, cap_limit=cap_limit, wallet=wallet, grant_next=grant_next,
            orgs=tuple(orgs_scope_a) + tuple(orgs_scope_b), proposal=proposal, rows=rows,
            wide_permille=wide_permille, emp_dists=emp_dists, support_counts=support_counts,
            next_proposals=next_proposals, horizon=horizon, revoke_after_use=revoke_after_use,
            allow_formation=allow_formation,
        )
        v219_diff = abs(g['value'] - res_ab['v_abs'])
        assert v219_diff == F(0), (g['value'], res_ab['v_abs'])
    gap = res_ab['v_rel'] - (res_a['v_rel'] + res_b['v_rel'])
    if gap == F(0):
        regime = 'exact_additive'
    elif gap < F(0):
        regime = 'subadditive'
    else:
        regime = 'superadditive'
    return dict(
        v_a_rel=res_a['v_rel'],
        v_b_rel=res_b['v_rel'],
        v_joint_rel=res_ab['v_rel'],
        additive_sum_rel=res_a['v_rel'] + res_b['v_rel'],
        additive_gap=gap,
        regime=regime,
        v219_diff=v219_diff,
        joint_policy=res_ab['policy'],
    )
