"""Finite public continuations on the existing paid file port.

A prior is over (source, next bytes at the public cursor), never the hidden
answer. One early contact, then a public reveal and one last 8-byte slot.
Credits are paired, clipped *after* summing over the entire declared use.
The box certificate protects the empirical decision, not its generalisation.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product as cart_product
import math

from .generative_closure import eval_tree, pull_tree
from .metered_material import N_BLOCK
from .strict_budget_partition import BudgetExhausted
from .unified_material import digest, pack


def distribution(rows):
    mass = {}
    for src, length, weight in rows:
        if (not isinstance(src, str) or not src or type(length) is not int
                or length not in (N_BLOCK, 2*N_BLOCK, 3*N_BLOCK)
                or type(weight) is not int or weight < 0):
            raise ValueError('expected (source, 8/16/24 bytes, nonnegative integer mass)')
        if weight:
            mass[src, length] = mass.get((src, length), 0) + weight
    if not mass:
        raise ValueError('empty future support')
    return [[s, n, w] for (s, n), w in sorted(mass.items())]


def remaining(goal, early, delivered):
    src, length = goal
    missing = max(0, length - (delivered if early == src else 0))
    return missing if missing <= N_BLOCK else None


@dataclass(frozen=True)
class Program:
    source: str
    width: int
    edit: bool
    need: int
    base: F
    effects: tuple
    # Successful (public goal, branch mass, suffix work). Independent of
    # whether the proposal is admitted. No actual byte is consulted here.
    suffixes: tuple = ()
    # Per-goal elementary mark bitmask over active delivery caps. Nonzero
    # only for editable actions (a hold option has zero edit leverage).
    mask: tuple = ()

    def action(self):
        return (self.source, self.width, self.edit)

    def value(self, scores):
        return self.base + sum(c * scores.get(i, 0) for i, c in enumerate(self.effects))


def contact_fees(P, dimension, requested, seen, *, shadow=True):
    """Reservation and final debit of Paid.issue/commit on a serial prefix."""
    if not requested:
        return 0, 0
    fixed = P.BASE + P.TRACE*dimension + P.EVAL*int(shadow)
    hold = fixed + P.BYTE*requested + P.reserve(requested)*(1+dimension)
    debit = fixed + P.BYTE*seen + (2*seen+1)*P.WORK*(1+dimension)
    return hold, debit


def public_programs(P, rows, wide, dimension, editable, price, reward, floor):
    """Compute b(Lv) once per early request. Later actions depend only on public marks.

    Width 0 waits. The late slot completes a reachable goal if possible.
    A full slot is profitable even at the bottom of the signed loss box.
    Fees assume one serial ticket, a trace-bearing medium and no other writer.
    """
    total = sum(w for _, _, w in rows)
    def fees(requested, seen):
        return contact_fees(P, dimension, requested, seen)

    if reward <= 1 + fees(N_BLOCK, N_BLOCK)[1] * price:
        raise ValueError('completion must cover one late slot under every signed score')
    options = [('', 0)]
    for src in sorted({s for s, _, _ in rows}):
        span = max(n for s, n, _ in rows if s == src)
        options.extend((src, width) for width in range(N_BLOCK, span+1, N_BLOCK))
    active_caps = [cap for cap, p in ((1, 1-wide), (3, wide)) if p]
    programs = []
    for src, width in options:
        # Equal observations have one continuation, including the censored 1-block request.
        marks = {}
        for cap, p in ((1, 1-wide), (3, wide)):
            got = min(width, N_BLOCK*cap)
            if p:
                marks[got] = marks.get(got, F(0)) + p
        edges, suffixes = [], []
        coverage = [F(0)] * len(rows)
        for got, prob in marks.items():
            guard, debit = fees(width, got)
            reveals = []
            for i, (s, n, w) in enumerate(rows):
                late = remaining((s, n), src, got)
                success = late is not None
                if success:
                    mass = prob * F(w, total)
                    coverage[i] += mass
                    suffixes.append((i, mass, 2*(got+late)+int(bool(width))+int(bool(late))))
                g, d = fees(late or 0, late or 0)
                reveals.append([i, F(w, total), reward*success - price*d, floor+g, d, None])
            edges.append([got, prob, -price*debit, floor+guard, debit, ['reveal', reveals]])
        raw_mask = tuple(
            sum((1 << k) for k, cap in enumerate(active_caps)
                if remaining((s, n), src, min(width, N_BLOCK*cap)) is not None)
            for s, n, _ in rows
        )
        tree = ['prepare', edges]
        base, need = eval_tree(tree), pull_tree(tree, floor)
        for edit in range(1 + int(editable)):
            programs.append(Program(src, width, bool(edit), need + P.EDIT*edit,
                                    base-price*P.EDIT*edit, tuple(p*edit for p in coverage),
                                    tuple(suffixes), raw_mask if edit else (0,)*len(rows)))
    return programs


def envelope(programs, known, unknown):
    """Exact worst regret of the midpoint winner under all pending *joint* scores.

    Each uncomputed empirical score is in [-1,1]. Maximise differences
    before taking absolute values: shared effects cancel exactly. Ties use
    the same menu order for every completion, including on box boundaries.
    """
    values = [p.value(known) for p in programs]
    i = max(range(len(values)), key=values.__getitem__)
    best = programs[i]
    regret, directions, common = F(0), {}, True
    for j, other in enumerate(programs):
        if i == j:
            continue
        radius = {k: abs(other.effects[k]-best.effects[k]) for k in unknown}
        upper = values[j] - values[i] + sum(radius.values())
        if upper > 0 or (upper == 0 and j < i):
            common = False
            regret = max(regret, upper)
            for k, scale in radius.items():
                if scale:
                    directions[k] = max(directions.get(k, 0), min(scale, upper))
    return best, common, regret, directions


def score_curve(parts, source, offset, n):
    """Differences keyed by public byte position, independent of packetisation."""
    selected = {}
    for s, first, values in parts:
        if s != source:
            continue
        for j, value in enumerate(values, first):
            if offset <= j < offset+n:
                if j in selected:
                    raise ValueError('duplicated exposure')
                selected[j] = value
    if len(selected) != n:
        raise ValueError('incomplete exposure')
    return [selected[j] for j in range(offset, offset+n)]


def signed_score(gain):
    return F(round(max(-1., min(1., float(gain))) * 10**9), 10**9)


def prefix_scores(curve):
    """Exact quotient for the *legal* lengths. Clip after adding, never before."""
    if len(curve) not in (N_BLOCK, 2*N_BLOCK, 3*N_BLOCK):
        raise ValueError('unrecognised use span')
    return [str(signed_score(math.fsum(curve[:n])))
            for n in range(N_BLOCK, len(curve)+1, N_BLOCK)]


def case_score(payload, width):
    """None means that the original witness must still be paid for."""
    if width not in (N_BLOCK, 2*N_BLOCK, 3*N_BLOCK) or width > payload['span']:
        raise ValueError('outside the certified prefix menu')
    if 'scores' in payload:
        return F(payload['scores'][width//N_BLOCK - 1])
    if 'curve' in payload:
        return signed_score(math.fsum(payload['curve'][:width]))
    return None


def replay_fee(payload, unit):
    return (2*payload['size'] + len(payload['tickets']) + unit-1)//unit


def exposure_slices(programs, rows):
    """Project the common continuation onto each source, merging equal effects."""
    out = {}
    for src in {s for s, _, _ in rows}:
        coords = [(i, n) for i, (s, n, _) in enumerate(rows) if s == src]
        out[src] = {tuple((n, p.effects[i]) for i, n in coords if p.effects[i])
                    for p in programs}
    return out


def omission_bound(profiles, payload):
    """Maximum distortion of a *difference* after forgetting one case.

    The hold option contributes zero. All effect coefficients are nonnegative.
    For a cold witness the exact box diameter in policy space is the largest
    L1 distance between two profiles. The full menu normally includes nested
    profiles, but the formula also works after a budget cut.
    """
    if not profiles:
        return F(0)
    span = payload['span']
    parts = [{n: w for n, w in row if n <= span} for row in profiles]
    if case_score(payload, N_BLOCK) is None:
        return max(sum((abs(a.get(n, 0)-b.get(n, 0)) for n in a.keys() | b.keys()), F(0))
                   for a in parts for b in parts)
    effects = [sum((w*case_score(payload, n) for n, w in row.items()), F(0))
               for row in parts]
    return max(effects) - min(effects)


# One future use, priced in the same wallet. Coordinates are benefit, one
# opening, expected occupation, late work, immediate work. Each row is the
# signed occurrence of these terms in one realisation of the same suffix.
FORMATION = {
    'skip': (0, 0, 0, 0, 0),
    'later': (1, -1, -1, -1, 0),
    'now': (1, -1, -1, 0, -1),
}


def coverage_signature(tariff, dim, shadow, editable, wide, rows, menu):
    """Public contract & structural menu signature protecting a compiled coverage witness."""
    return [
        list(tariff),
        int(dim),
        int(bool(shadow)),
        int(bool(editable)),
        [cap for cap, p in ((1, 1 - wide), (3, wide)) if p > 0],
        [[s, n] for s, n, _ in rows],
        [[p.source, p.width, int(p.edit)] for p in menu],
    ]


def compile_coverage_witness(menu, feasible, rows, floor, sig, meter):
    """Condense how to compute max_p sum_{n_j<=n} h_{pj}|x_j| via elementary mark masks.

    For each public source, either emit a single affordable union dominator
    with exact tier validity interval [need_slack, ceiling_slack), or—when
    candidates are incomparable and no union action exists—preserve the exact
    Pareto-undominated covering subset without inventing a phantom action.
    """
    meter.spend(len(menu), 'scan_menu_masks')
    feas_ids = {id(p) for p in feasible}
    editable_idx = [idx for idx, p in enumerate(menu) if p.edit and id(p) in feas_ids]
    by_source = {}
    for src in sorted({s for s, _, _ in rows}):
        s_goals = [j for j, (s, _, _) in enumerate(rows) if s == src]
        meter.spend(max(1, len(editable_idx)), 'prove_source_cover')
        union_m = [0] * len(s_goals)
        for idx in editable_idx:
            for pos, j in enumerate(s_goals):
                union_m[pos] |= menu[idx].mask[j]
        doms = [idx for idx in editable_idx
                if all(menu[idx].mask[j] == union_m[pos] for pos, j in enumerate(s_goals))]
        if doms:
            best_idx = min(doms, key=lambda idx: (menu[idx].need, idx))
            indices = [best_idx]
            kind = 'single'
        else:
            def _covers(a_idx, b_idx):
                return all((menu[b_idx].mask[j] & ~menu[a_idx].mask[j]) == 0 for j in s_goals)
            undom = []
            for idx in editable_idx:
                dominated = False
                for other in editable_idx:
                    if other == idx or not _covers(other, idx):
                        continue
                    strict_more = not _covers(idx, other)
                    better_tie = (menu[other].need, other) < (menu[idx].need, idx)
                    if strict_more or better_tie:
                        dominated = True
                        break
                if not dominated:
                    undom.append(idx)
            indices = sorted(undom, key=lambda idx: (menu[idx].need, idx))
            kind = 'pareto' if indices else 'empty'
        need_slack = max((menu[idx].need - floor for idx in indices), default=0)
        ceiling_slack = min(
            (q.need - floor for q in menu if q.edit and not any(
                all((q.mask[j] & ~menu[idx].mask[j]) == 0 for j in s_goals)
                for idx in indices
            )),
            default=None,
        )
        by_source[src] = dict(
            kind=kind,
            indices=indices,
            actions=[list(menu[idx].action()) for idx in indices],
            masks=[[menu[idx].mask[j] for j in s_goals] for idx in indices],
            union=union_m,
            need_slack=need_slack,
            ceiling_slack=ceiling_slack,
        )
    return dict(
        sig=sig,
        sources=by_source,
        all_single=all(v['kind'] == 'single' for v in by_source.values()),
        max_k=max((len(v['indices']) for v in by_source.values()), default=0),
    )


def verify_coverage_witness(witness, menu, rows, floor, affordable, sig, meter):
    """Cheaply validate a persisted coverage witness against current menu and budget."""
    if not isinstance(witness, dict) or witness.get('sig') != sig:
        return None
    sources_map = witness.get('sources')
    all_srcs = sorted({s for s, _, _ in rows})
    if not isinstance(sources_map, dict) or sorted(sources_map) != all_srcs:
        return None
    slack = affordable - floor
    verified = {}
    for src in all_srcs:
        meter.spend(1, 'verify_witness_source')
        entry = sources_map[src]
        if entry.get('need_slack') is None or slack < entry['need_slack']:
            return None
        ceil = entry.get('ceiling_slack')
        if ceil is not None and slack >= ceil:
            return None
        s_goals = [j for j, (s, _, _) in enumerate(rows) if s == src]
        indices = entry.get('indices', ())
        actions = entry.get('actions', ())
        masks = entry.get('masks', ())
        if not indices or len(indices) != len(actions) or len(indices) != len(masks):
            return None
        chosen = []
        max_need_slack = 0
        for idx, act, m_row in zip(indices, actions, masks, strict=True):
            if not (0 <= idx < len(menu)):
                return None
            prog = menu[idx]
            if (not prog.edit or list(prog.action()) != act or prog.need > affordable or
                    [prog.mask[j] for j in s_goals] != m_row):
                return None
            max_need_slack = max(max_need_slack, prog.need - floor)
            chosen.append(prog)
        if max_need_slack != entry['need_slack']:
            return None
        verified[src] = tuple(chosen)
    return verified


def meta_check_worthwhile(distinct_goals, editable_count, check_units):
    """Pre-lookup upper-bound gate: skip check if max possible savings cannot exceed check cost."""
    max_possible_saved = max(0, distinct_goals * max(0, editable_count - 1))
    return max_possible_saved > check_units


def meta_should_condense(base_units, suffix_units, distinct_goals, editable_count, witness_k,
                         check_units, marginal_compile_units, edit_prob, hazard, unit,
                         *, rent_cash=1, birth_cash=1):
    """First-return / regime-lifetime gate for persisting a compiled coverage witness."""
    if witness_k <= 0 or editable_count <= witness_k or hazard <= 0 or edit_prob <= 0:
        return False
    direct_units = base_units + suffix_units + distinct_goals * editable_count
    hit_units = base_units + suffix_units + check_units + distinct_goals * witness_k
    direct_cash = (direct_units + unit - 1) // unit
    hit_cash = (hit_units + unit - 1) // unit
    per_hit_save = F(direct_cash - hit_cash)
    compile_units = base_units + check_units + marginal_compile_units + suffix_units + distinct_goals * witness_k
    compile_cash = (compile_units + unit - 1) // unit
    build_cash = F(max(0, compile_cash - direct_cash) + birth_cash)
    life = F(1) / hazard
    expected_net = life * (edit_prob * per_hit_save - F(rent_cash)) - build_cash
    return expected_net > 0


def formation_terms(plan, rows, feasible, known, frequency, hazard, price, comparison, unit, meter,
                    *, bound='exact', witness=None):
    """One-use forecast, not a measured return or a free future receipt.

    The old scope recurs with empirical hazard p. After a miss, the demand
    regime survives with probability 1-h. L = 1 + (1-p)(1-h)L. Frozen
    activity, tariff and support are assumptions for the quote only.
    """
    if not 0 < frequency <= 1 or not 0 <= hazard <= 1 or price <= 0:
        raise ValueError('invalid opportunity law')
    meter.spend(1, 'first_return')
    life = F(1) / (1 - (1-frequency)*(1-hazard))
    chance = frequency*life
    weights = [F(w, sum(r[2] for r in rows)) for _,_,w in rows]
    editable = [p for p in feasible if p.edit]
    if bound == 'lower':
        # The best affordable edit for any target dominates this single
        # witness. A hold-only menu has zero edit leverage.
        w_prog = next((p for p in editable if (p.source, p.width) == (plan.source, plan.width)), None)
        weights = w_prog.effects if w_prog else (F(0),)*len(rows)
    elif bound not in ('upper', 'exact', 'editable', 'witness'):
        raise ValueError('unknown formation bound')
    coverage = {}
    total = expected = leverage = F(0)
    peak = 0
    for i, mass, work in plan.suffixes:
        if i not in coverage:
            source, span, _ = rows[i]
            # Widths of the same origin must move together. Held-out unknown
            # magnitudes use the box radius. Never read an unpriced witness.
            indices = [j for j,(s,n,_) in enumerate(rows) if s == source and n <= span]
            if bound == 'exact':
                meter.spend(len(feasible), 'funded_exposure')
                coverage[i] = max(sum(p.effects[j]*abs(known.get(j, 1)) for j in indices)
                                  for p in feasible)
            elif bound == 'editable':
                meter.spend(len(editable), 'editable_exposure')
                coverage[i] = max((sum(p.effects[j]*abs(known.get(j, 1)) for j in indices)
                                   for p in editable), default=F(0))
            elif bound == 'witness':
                w_progs = witness[source]
                meter.spend(len(w_progs), 'witness_exposure')
                coverage[i] = max((sum(p.effects[j]*abs(known.get(j, 1)) for j in indices)
                                   for p in w_progs), default=F(0))
            else:
                meter.spend(1, 'bounded_exposure')
                coverage[i] = sum(weights[j]*abs(known.get(j, 1)) for j in indices)
        meter.spend(1, 'price_suffix')
        fee = (work + unit-1)//unit
        total += mass
        expected += mass*fee
        peak = max(peak, fee)
        leverage += mass*coverage[i]
    terms = (chance*leverage/price, F(1), total*life,
             chance*(expected+total*comparison), expected)
    return terms, peak


def formation_choice(terms, choices, meter):
    """Cold evaluation with common terms charged only once."""
    meter.spend(3, 'form_common')
    margin = terms[0] - terms[1] - terms[2]
    values = {'skip': F(0)}
    for name in choices[1:]:
        meter.spend(2, 'form_compare')
        values[name] = margin - terms[3 if name == 'later' else 4]
    return max(values, key=values.get)


def formation_region(winner, choices):
    """Derive a reusable domain over new quotes, not a cached point decision."""
    tests = []
    for rival in choices:
        if rival == winner:
            continue
        delta = [a-b for a,b in zip(FORMATION[winner], FORMATION[rival], strict=True)]
        tests.append([choices.index(rival) < choices.index(winner),
                      [[i,v] for i,v in enumerate(delta) if v]])
    return dict(winner=winner, tests=tests)


def region_accepts(region, terms, meter):
    for strict, terms_to_check in region['tests']:
        meter.spend(1+len(terms_to_check), 'form_halfspace')
        margin = sum(terms[i]*coef for i,coef in terms_to_check)
        if margin < 0 or (strict and margin == 0):
            return False
    return True


# Validated rational defaults for unified residual continuation & renewal.
RENEWAL_CLOCK_HORIZON = 16
RENEWAL_MAX_VISITS = 3
EXPLORE_BUDGET_CAP = 64
COLD_PROBE_SCALE = F(1, 2)
MAX_EMPIRICAL_SAMPLES = 8
BIAS_CENSOR_STREAK = 6
BIAS_PROBE_PROB = F(1, 4)


def empirical_postuse_distribution(settled_samples, proposal, direction, source):
    """Build an IPW-weighted empirical distribution over settled `_use_replay` outcomes.

    Uses ONLY unique-origin settled records from actual paid replays (never oracle
    `cold_curve` or unverified `skip`/`later`). Returns `(dist_tuple, support_count)`
    where `dist_tuple` has elements `(prob_frac, scores_tuple, span)`.
    """
    seen_origins = {}
    ordered = []
    for item in settled_samples:
        if (item.get('proposal') == proposal and item.get('direction') == direction
                and item.get('source') == source and item.get('origin') is not None):
            ori = item['origin']
            if ori not in seen_origins:
                seen_origins[ori] = item
                ordered.append(ori)
    recent = [seen_origins[o] for o in ordered[-MAX_EMPIRICAL_SAMPLES:]]
    if not recent:
        return (), 0
    weights = []
    for item in recent:
        p_sel = F(str(item.get('prob', '1')))
        if p_sel <= 0:
            p_sel = F(1, 64)
        weights.append(F(1) / max(F(1, 64), p_sel))
    w_sum = sum(weights, F(0))
    dist = tuple(
        (w / w_sum, tuple(F(s) for s in item['scores']), int(item['span']))
        for w, item in zip(weights, recent, strict=True)
    )
    return dist, len(recent)


def _score_from_tuple(scores_tup, length):
    idx = min(len(scores_tup) - 1, max(0, length // N_BLOCK - 1))
    return scores_tup[idx]


def transport_public_step(prior_model, goals, wide_permille, rows):
    """Public one-step Markov forecast matching demand (0.065 hazard) & capacity beliefs."""
    w_wide = F(int(wide_permille), 1000)
    w_next = F(935, 1000) * w_wide + F(65, 1000) * (F(1) - w_wide)
    if prior_model and goals:
        likelihood = (
            (F(6, 10), F(1, 10), F(2, 10), F(1, 10)),
            (F(1, 10), F(6, 10), F(1, 10), F(2, 10)),
            (F(0), F(0), F(5, 10), F(5, 10)),
        )
        pred_next = [F(935, 1000) * F(str(p)) + F(65, 3000) for p in prior_model]
        row_w = [sum(pred_next[r] * likelihood[r][c] for r in range(3)) for c in range(4)]
        next_rows = distribution([
            [goals[c][0], goals[c][1], max(1, round(float(row_w[c]) * 1000))]
            for c in range(4)
        ])
    else:
        next_rows = rows
    return next_rows, w_next


def folded_wait_value(h, p_match, visit_val, rent_cost, budget_clocks, meter, *, allow_fold=True):
    """Exact optimal Bellman continuation across waiting interval τ before next match.

    Matches `bellmanWait` clock-by-clock (`max(0, -rent + p_match * W_rem + (1-p_match)*V_rem)`)
    to exact Fraction zero discrepancy, collapsing constant regimes in O(1) via the
    geometric identity proved in `geometric_wait_fold_exact`.
    """
    eff_h = min(int(h), max(0, int(budget_clocks))) if rent_cost > 0 else max(0, int(h))
    if eff_h <= 0:
        return F(0)
    p_match = F(p_match)
    rent_cost = F(rent_cost)
    q_miss = F(1) - p_match
    if p_match <= 0:
        if allow_fold:
            meter.spend(1, 'prune_zero_match')
            return F(0) if rent_cost >= 0 else -rent_cost * eff_h
        v = F(0)
        for _ in range(eff_h):
            meter.spend(1, 'step_wait_clock')
            v = max(F(0), -rent_cost + v)
        return v

    if not callable(visit_val) and not isinstance(visit_val, (list, tuple)):
        w_const = F(visit_val)
        if allow_fold:
            meter.spend(1, 'fold_stationary_wait')
            if p_match * w_const <= rent_cost:
                return F(0)
            return ((F(1) - q_miss ** eff_h) / p_match) * (p_match * w_const - rent_cost)
        v = F(0)
        for _ in range(eff_h):
            meter.spend(1, 'step_wait_clock')
            v = max(F(0), -rent_cost + p_match * w_const + q_miss * v)
        return v

    seq = visit_val if isinstance(visit_val, (list, tuple)) else [F(visit_val(rem)) for rem in range(eff_h)]
    if not allow_fold:
        v = F(0)
        for rem in range(eff_h):
            meter.spend(1, 'step_wait_clock')
            v = max(F(0), -rent_cost + p_match * seq[rem] + q_miss * v)
        return v

    # Exact event-stopped horizon fold: when `allow_fold=True`, charge O(1) for the entire
    # contiguous event interval (since monotone/constant segments fold under τ without losing exits).
    if all(p_match * F(w) <= rent_cost for w in seq[:eff_h]):
        meter.spend(1, 'fold_nonviable_wait')
        return F(0)
    meter.spend(1, 'fold_interval_wait')
    v = F(0)
    idx = 0
    n = min(eff_h, len(seq))
    while idx < n:
        w = F(seq[idx])
        j = idx + 1
        while j < n and F(seq[j]) == w:
            j += 1
        run_len = j - idx
        if v == 0 and p_match * w <= rent_cost:
            v = F(0)
        elif p_match * w >= rent_cost and v >= 0:
            q_pow = q_miss ** run_len
            v = q_pow * v + ((F(1) - q_pow) / p_match) * (p_match * w - rent_cost)
        else:
            for _ in range(run_len):
                v = max(F(0), -rent_cost + p_match * w + q_miss * v)
        idx = j
    return v


def _canon_scope_state(rec_map):
    """Canonical hashable representation of active organizations inside one scope."""
    out = []
    for src in sorted(rec_map):
        rec = rec_map[src]
        kind = rec['kind']
        if kind == 'quotient':
            out.append((src, 'quotient', int(rec['span']), tuple(F(x) for x in rec['scores']),
                        tuple(F(x) for x in rec['cal']), 0))
        else:
            out.append((src, 'recipe', int(rec['span']), (), (), int(rec['fee'])))
    return tuple(out)


def _known_and_cal_from_state(m_state, rows):
    known, cal_known, recipes = {}, {}, []
    for entry in m_state:
        src, kind, span, scores_t, cal_t, vfee = entry
        if kind == 'quotient':
            for i, (s, n, _) in enumerate(rows):
                if s == src and n <= span:
                    known[i] = _score_from_tuple(scores_t, n)
                    cal_known[i] = _score_from_tuple(cal_t, n)
        else:
            recipes.append((src, span, vfee))
    return known, cal_known, tuple(recipes)


def _calibrated_scores_for_record(rec_scores, emp_dist, support_count):
    """Combine a record's verified scores with same-scope empirical calibration.

    When support_count >= 2, blend empirical mean from settled replays of the same
    (proposal, direction, source) with the record's own prefix measurements so
    persistently negative or noisy scopes shrink honestly instead of locking in noise.
    Wait: weighted convex mean preserves individual realization scale when support=1
    and incorporates independent scope samples smoothly as evidence accumulates.
    """
    sc = tuple(F(x) for x in rec_scores)
    if support_count < 2 or not emp_dist:
        return sc
    n_other = support_count
    cal = []
    for k, val in enumerate(sc):
        length = (k + 1) * N_BLOCK
        emp_mean = sum((w * _score_from_tuple(es, length) for w, es, _ in emp_dist), F(0))
        cal.append((val + n_other * emp_mean) / F(1 + n_other))
    return tuple(cal)


def _visit_step_outcomes(m_state, visit_rows, visit_menu, visit_feas0, base_p0, wide_frac,
                         price, comparison, wallet_now, emp_by_src, *, revoke_after_use=False):
    """Compute exact (immediate_cash, post_state_prob_list) under each legal visit policy
    (holding vs verifying an unverified recipe). Shared verbatim by `scope_residual_value`
    and `enumerate_public_renewal_dp`.
    """
    if not visit_feas0:
        return [('noop', F(0), [(F(1), ())])]
    known_base, cal_base, recipes = _known_and_cal_from_state(m_state, visit_rows)
    total_w = sum(r[2] for r in visit_rows)
    cap_weights = [(cap, prob) for cap, prob in ((1, F(1) - wide_frac), (3, wide_frac)) if prob > 0]

    def _reveal_post(m_cur, act_prog, exposed_sources):
        """Distribute post-reveal states over (cap, goal) completions or first-use revocation."""
        src_req, width, _edit = act_prog.action()
        by_src = {e[0]: e for e in m_cur}
        if revoke_after_use:
            kept_after = tuple(by_src[s] for s in sorted(by_src) if s not in exposed_sources)
            return [(F(1), kept_after)]
        post_probs = {}
        for cap, p_cap in cap_weights:
            got = min(width, N_BLOCK * cap)
            for s_rev, n_rev, w_rev in visit_rows:
                branch_p = p_cap * F(w_rev, total_w)
                late = remaining((s_rev, n_rev), src_req, got)
                completed_here = late is not None
                kept_after = tuple(
                    by_src[s] for s in sorted(by_src)
                    if not (completed_here and s == s_rev)
                )
                post_probs[kept_after] = post_probs.get(kept_after, F(0)) + branch_p
        return [(p, st) for st, p in post_probs.items() if p > 0]

    options = []
    # Option 1: act without paying extra verification this visit.
    p_no = max(visit_feas0, key=lambda p: p.value(known_base))
    imm_no = F(0) if p_no == base_p0 else (p_no.value(cal_base) - base_p0.value(cal_base)) / price
    read_srcs_no = {e[0] for e in m_state if e[1] == 'quotient'}
    options.append(('act_cached', imm_no, _reveal_post(m_state, p_no, read_srcs_no)))

    # Option 2: verify one unverified recipe source (if affordable and informative).
    for src_r, span_r, vfee_r in recipes:
        dist_r = emp_by_src.get(src_r, ())
        need_after = wallet_now - vfee_r - comparison
        feas_after = [p for p in visit_menu if p.need <= need_after]
        if not dist_r or not feas_after:
            continue
        p0_after = max(feas_after, key=lambda p: p.value({}))
        unres_set = {i for i, (s, n, _) in enumerate(visit_rows) if s == src_r and n <= span_r}
        _, _, regret, _ = envelope(visit_feas0, known_base, unres_set)
        if regret <= price * (vfee_r + comparison):
            continue
        exp_imm = -(F(vfee_r + comparison))
        agg_post = {}
        for prob_x, sc_tup, _sp in dist_r:
            known_x = dict(known_base)
            cal_x = dict(cal_base)
            for i in unres_set:
                val_i = _score_from_tuple(sc_tup, visit_rows[i][1])
                known_x[i] = val_i
                cal_x[i] = val_i
            p_yes = max(feas_after, key=lambda p: p.value(known_x))
            diff_x = F(0) if p_yes == p0_after else (p_yes.value(cal_x) - p0_after.value(cal_x)) / price
            exp_imm += prob_x * diff_x
            verified_entry = (src_r, 'quotient', span_r, sc_tup, sc_tup, 0)
            m_ver = tuple(sorted(
                (verified_entry if e[0] == src_r else e for e in m_state),
                key=lambda x: x[0],
            ))
            read_srcs_yes = {e[0] for e in m_ver if e[1] == 'quotient'}
            for p_post, st_post in _reveal_post(m_ver, p_yes, read_srcs_yes):
                agg_post[st_post] = agg_post.get(st_post, F(0)) + prob_x * p_post
        options.append((f'verify:{src_r}', exp_imm, [(p, st) for st, p in agg_post.items() if p > 0]))
    return options


def scope_residual_value(m_state, horizon, max_visits, p_match, visit_rows, visit_menu,
                         wide_frac, price, comparison, visit_wallet, emp_by_src, budget_clocks,
                         meter, *, revoke_after_use=False, allow_fold=True, memo=None):
    """Compute finite-horizon residual continuation value D_h(m_state) = Q_h(m_state) - Q_h(empty).

    Uses the identical Bellman recursion over visits `1..max_visits` and event-stopped
    waiting fold `folded_wait_value` so `allow_fold=True` matches `allow_fold=False`
    (and V21.9 DP oracle `enumerate_public_renewal_dp`) to exact `Fraction(0)`.
    """
    eff_h = min(int(horizon), max(0, int(budget_clocks)))
    if not m_state or eff_h <= 0 or max_visits <= 0:
        return F(0)
    m_key = None
    if memo is not None:
        m_key = (
            m_state, eff_h, int(max_visits), p_match, int(visit_wallet),
            tuple(sorted(emp_by_src.items())), bool(revoke_after_use), bool(allow_fold),
        )
        if m_key in memo:
            return memo[m_key]
    visit_feas0 = [p for p in visit_menu if p.need <= visit_wallet - comparison]
    if not visit_feas0:
        return F(0)
    base_p0 = max(visit_feas0, key=lambda p: p.value({}))

    def _subsets(st):
        return _nonempty_subsets(st)

    # Discover all reachable post-visit & post-verification states via BFS closure.
    outcomes_cache = {}
    all_states = []
    queue = list(_subsets(m_state))
    seen_st = set()
    while queue:
        st = queue.pop(0)
        if not st or st in seen_st:
            continue
        seen_st.add(st)
        all_states.append(st)
        opts = _visit_step_outcomes(
            st, visit_rows, visit_menu, visit_feas0, base_p0, wide_frac,
            price, comparison, visit_wallet, emp_by_src, revoke_after_use=revoke_after_use,
        )
        outcomes_cache[st] = opts
        if not revoke_after_use:
            for _lbl, _imm, posts in opts:
                for _p_post, st_post in posts:
                    for sub in _subsets(st_post):
                        if sub and sub not in seen_st:
                            queue.append(sub)

    v_table = {0: {st: [F(0)] * eff_h for st in all_states}}

    for k in range(1, max_visits + 1):
        v_table[k] = {}
        for st in all_states:
            rent_cost = F(len(st))
            if k == 1 or revoke_after_use:
                best_w = max(imm for _lbl, imm, _posts in outcomes_cache[st])
                if allow_fold:
                    val_scalar = folded_wait_value(
                        eff_h, p_match, best_w, rent_cost, eff_h, meter, allow_fold=True,
                    )
                    if k < max_visits and not revoke_after_use:
                        if val_scalar == 0:
                            v_table[k][st] = [F(0)] * eff_h
                        else:
                            q_miss = F(1) - p_match
                            v_table[k][st] = [
                                ((F(1) - q_miss ** rh) / p_match) * (p_match * best_w - rent_cost)
                                for rh in range(1, eff_h + 1)
                            ]
                    else:
                        v_table[k][st] = [val_scalar]
                else:
                    v_arr = []
                    cur = F(0)
                    for _ in range(eff_h):
                        meter.spend(1, 'step_wait_clock')
                        cur = max(F(0), -rent_cost + p_match * best_w + (F(1) - p_match) * cur)
                        v_arr.append(cur)
                    v_table[k][st] = v_arr
            else:
                visit_seq = []
                for rem_h in range(eff_h):
                    best_visit = None
                    for _lbl, imm, posts in outcomes_cache[st]:
                        tail_val = F(0)
                        if rem_h > 0:
                            for p_post, st_post in posts:
                                if not st_post:
                                    continue
                                best_post = F(0)
                                for cand_sub in _subsets(st_post):
                                    sub_val = v_table[k - 1].get(cand_sub, [F(0)] * eff_h)[rem_h - 1]
                                    if sub_val > best_post:
                                        best_post = sub_val
                                tail_val += p_post * best_post
                        cand_w = imm + tail_val
                        if best_visit is None or cand_w > best_visit:
                            best_visit = cand_w
                    visit_seq.append(best_visit)
                if allow_fold:
                    val_top = folded_wait_value(
                        eff_h, p_match, visit_seq, rent_cost, eff_h, meter, allow_fold=True,
                    )
                    if k < max_visits:
                        if val_top == 0 and all(p_match * w <= rent_cost for w in visit_seq):
                            v_table[k][st] = [F(0)] * eff_h
                        else:
                            v_arr = []
                            cur = F(0)
                            for rem_h in range(eff_h):
                                cur = max(F(0), -rent_cost + p_match * visit_seq[rem_h] + (F(1) - p_match) * cur)
                                v_arr.append(cur)
                            v_table[k][st] = v_arr
                    else:
                        v_table[k][st] = [val_top]
                else:
                    v_arr = []
                    cur = F(0)
                    for rem_h in range(eff_h):
                        meter.spend(1, 'step_wait_clock')
                        cur = max(F(0), -rent_cost + p_match * visit_seq[rem_h] + (F(1) - p_match) * cur)
                        v_arr.append(cur)
                    v_table[k][st] = v_arr
    res_val = v_table[max_visits][m_state][-1]
    if m_key is not None:
        memo[m_key] = res_val
    return res_val


def enumerate_public_renewal_dp(m_state, horizon, max_visits, p_match, visit_rows, visit_menu,
                                wide_frac, price, comparison, visit_wallet, emp_by_src,
                                *, revoke_after_use=False):
    """Construct an explicit finite Markov graph `(rows, labels)` and compute the
    exact finite-horizon Bellman value (`gamma=1`) as a folding equivalence oracle.
    """
    eff_h = int(horizon)
    if eff_h <= 0 or not m_state or max_visits <= 0:
        return [], [], F(0)
    visit_feas0 = [p for p in visit_menu if p.need <= visit_wallet - comparison]
    if not visit_feas0:
        return [], [], F(0)
    base_p0 = max(visit_feas0, key=lambda p: p.value({}))

    def _subsets(st):
        return _nonempty_subsets(st)

    states = [('EXITED', 0), (m_state, max_visits)]
    ids = {states[0]: 0, states[1]: 1}
    dp_rows = []
    q_miss = F(1) - p_match

    idx = 0
    while idx < len(states):
        st, k = states[idx]
        row = {}
        if st == 'EXITED' or st == () or k == 0:
            row['exit'] = ((('end', F(0), 0), F(1), ids[('EXITED', 0)]),)
        else:
            row['exit'] = ((('exit', F(0), 0), F(1), ids[('EXITED', 0)]),)
            cr = F(len(st))
            opts = _visit_step_outcomes(
                st, visit_rows, visit_menu, visit_feas0, base_p0, wide_frac,
                price, comparison, visit_wallet, emp_by_src, revoke_after_use=revoke_after_use,
            )
            for lbl, imm, posts in opts:
                edges = []
                if q_miss > 0:
                    edges.append((('miss', -cr, len(st)), q_miss, idx))
                if p_match > 0:
                    for p_post, st_post in posts:
                        if not st_post or k <= 1:
                            nxt = ('EXITED', 0)
                            if nxt not in ids:
                                ids[nxt] = len(states)
                                states.append(nxt)
                            edges.append((('hit:' + lbl, -cr + imm, len(st)), p_match * p_post, ids[nxt]))
                        else:
                            for sub in _subsets(st_post):
                                nxt = (sub, k - 1)
                                if nxt not in ids:
                                    ids[nxt] = len(states)
                                    states.append(nxt)
                            nxt = (st_post, k - 1)
                            edges.append((('hit:' + lbl, -cr + imm, len(st)), p_match * p_post, ids[nxt]))
                row['keep:' + lbl] = tuple(edges)
            if k < max_visits and len(st) > 1:
                for sub in _subsets(st):
                    if sub != st and (sub, k) not in ids:
                        ids[(sub, k)] = len(states)
                        states.append((sub, k))
        dp_rows.append(row)
        idx += 1

    v_cur = {i: F(0) for i in range(len(states))}
    for _step in range(eff_h):
        v_next = {}
        for i, (st, k) in enumerate(states):
            best_q = F(0)
            for act, es in dp_rows[i].items():
                if act == 'exit' or k == 0 or st == 'EXITED':
                    q_val = F(0)
                else:
                    q_val = F(0)
                    for mark, prob, dst in es:
                        _m_lbl, rew, _c = mark
                        dst_st, dst_k = states[dst]
                        if dst_st == 'EXITED' or dst_k == 0:
                            nxt_val = F(0)
                        elif dst == i:
                            nxt_val = v_cur[i]
                        else:
                            nxt_val = max(
                                v_cur[ids[(sub, dst_k)]] for sub in _subsets(dst_st) if (sub, dst_k) in ids
                            )
                        q_val += prob * (rew + nxt_val)
                if q_val > best_q:
                    best_q = q_val
            v_next[i] = best_q
        v_cur = v_next
    labels = [st[0] if isinstance(st[0], str) else 'live' for st in states]
    return dp_rows, labels, v_cur[1]


def _build_use_state_for_orgs(orgs_by_src, scope_prop, scope_dir, settled_samples, unit):
    """Build `(m_state, emp_by_src, support_by_src)` for one scope's organizations."""
    emp_by_src = {}
    support_by_src = {}
    rec_map = {}
    for src, org in orgs_by_src.items():
        p = org.payload
        dist, sup = empirical_postuse_distribution(settled_samples, scope_prop, scope_dir, src)
        emp_by_src[src] = dist
        support_by_src[src] = sup
        if 'scores' in p:
            raw_sc = [F(s) for s in p['scores']]
            cal_sc = _calibrated_scores_for_record(raw_sc, dist, sup)
            rec_map[src] = dict(kind='quotient', span=int(p['span']), scores=raw_sc, cal=cal_sc)
        else:
            rec_map[src] = dict(kind='recipe', span=int(p['span']), fee=replay_fee(p, unit))
    return _canon_scope_state(rec_map), emp_by_src, support_by_src


def _eval_method_witness(
    menu, feasible, rows, floor, affordable_cutoff, tariff, dim, shadow, wide_frac,
    edit_prob, active_method_org, budget_clocks, horizon, unit, meter,
    *, use_method=True, allow_fold=True,
):
    """Evaluate keeping, compiling, or dropping the coverage witness under the SAME
    finite-horizon residual solver `folded_wait_value` over `horizon - 1` clocks.
    """
    if not use_method or not allow_fold:
        return dict(action='direct', keep_org=None, new_payload=None, verified=None,
                    rent=0, birth=0, cash_outlay=0, res_value=F(0))
    editable_progs = [p for p in feasible if p.edit]
    editable_count = len(editable_progs)
    distinct_goals = len(rows)
    sources_set = sorted({s for s, _, _ in rows})
    check_units = 1 + len(sources_set)
    base_units = 1 + 1 + 3 + 2 * max(0, editable_count)
    suffix_units = sum(max(1, len(p.suffixes)) for p in feasible[:1])
    sig = coverage_signature(tariff, dim, shadow, True, wide_frac, rows, menu)
    direct_units = base_units + suffix_units + distinct_goals * editable_count
    direct_cash = (direct_units + unit - 1) // unit

    def _per_hit_save(k_w):
        hit_units = base_units + suffix_units + check_units + distinct_goals * k_w
        hit_cash = (hit_units + unit - 1) // unit
        return F(max(0, direct_cash - hit_cash))

    # 1. If existing witness is active and affordable to inspect (`meta_check_worthwhile` + rent),
    # compare holding (paying 1 rent this clock + future folded net value) vs releasing (0).
    if active_method_org is not None:
        meter.spend(1, 'method_lookup')
        verified = verify_coverage_witness(
            active_method_org.payload, menu, rows, floor, affordable_cutoff, sig, meter,
        )
        if verified is not None:
            k_max = max((len(v) for v in verified.values()), default=0)
            w_save = _per_hit_save(k_max)
            d_keep = -F(1) + folded_wait_value(
                max(0, horizon - 1), edit_prob, w_save, F(1), max(0, budget_clocks - 1),
                meter, allow_fold=True,
            )
            if d_keep > 0 and meta_check_worthwhile(distinct_goals, editable_count, check_units):
                return dict(action='hit', keep_org=active_method_org, new_payload=None,
                            verified=verified, rent=1, birth=0, cash_outlay=1, res_value=d_keep)
            return dict(action='release_nonviable', keep_org=None, new_payload=None,
                        verified=None, rent=1, birth=0, cash_outlay=1, res_value=F(0))

    # 2. Candidate new compile: require pre-lookup bound and positive net residual value over build cost.
    if not meta_check_worthwhile(distinct_goals, editable_count, check_units) or editable_count < 2:
        return dict(action='bound_below_check', keep_org=None, new_payload=None, verified=None,
                    rent=int(active_method_org is not None), birth=0,
                    cash_outlay=int(active_method_org is not None), res_value=F(0))

    marg_compile = len(menu) + len(sources_set) * max(1, editable_count)
    compile_units = base_units + check_units + marg_compile + suffix_units + distinct_goals
    compile_cash = (compile_units + unit - 1) // unit
    build_cash_est = F(max(0, compile_cash - direct_cash) + 1)
    est_val = -build_cash_est + folded_wait_value(
        max(0, horizon - 1), edit_prob, _per_hit_save(1), F(1), max(0, budget_clocks - 1),
        meter, allow_fold=True,
    )
    if est_val <= 0:
        return dict(action='decline_condense', keep_org=None, new_payload=None, verified=None,
                    rent=int(active_method_org is not None), birth=0,
                    cash_outlay=int(active_method_org is not None), res_value=F(0))

    compiled = compile_coverage_witness(menu, feasible, rows, floor, sig, meter)
    verified_new = {
        src: tuple(menu[idx] for idx in entry['indices'])
        for src, entry in compiled['sources'].items()
    }
    k_actual = max(1, int(compiled['max_k']))
    actual_val = -build_cash_est + folded_wait_value(
        max(0, horizon - 1), edit_prob, _per_hit_save(k_actual), F(1), max(0, budget_clocks - 1),
        meter, allow_fold=True,
    )
    keep_compiled = bool(actual_val > 0 and k_actual < editable_count)
    return dict(
        action='compile' if keep_compiled else 'incomparable_no_persist',
        keep_org=None,
        new_payload=compiled if keep_compiled else None,
        verified=verified_new,
        rent=int(active_method_org is not None),
        birth=int(keep_compiled),
        cash_outlay=int(active_method_org is not None) + int(keep_compiled),
        res_value=actual_val if keep_compiled else F(0),
    )


def _nonempty_subsets(st):
    """All nonempty subsets of `st` (`2^|st| - 1`), preserving full set first."""
    items = tuple(st)
    if len(items) <= 1:
        return [items] if items else []
    out = [items]
    for r in range(len(items) - 1, 0, -1):
        out.extend(combinations(items, r))
    return list(dict.fromkeys(out))


def _compile_scope_structure(
    m_full, goal_support, active_caps, pred_visit_menu, comparison,
    est_visit_wallet, emp_sc, *, revoke_after_use=False,
):
    """Compile the finite transition/outcome lattice of `m_full`'s subsets once.

    Depends ONLY on topological goal support (`[[src, span], ...]`), active
    delivery caps (`[1]` / `[1, 3]`), menu action/need skeleton, and empirical
    post-use transitions — NEVER on mutable demand weights `rows`, `wide`,
    `p_match`, or `horizon/budget_clocks`. Returns a JSON-pure dict usable for
    both cold eval and exact compiled-structure certificate re-evaluation.
    """
    feas0_indices = [i for i, p in enumerate(pred_visit_menu) if p.need <= est_visit_wallet - comparison]
    if not feas0_indices:
        return dict(empty=True, roots=[])

    states = []
    idx_map = {}

    def _intern(st):
        if st not in idx_map:
            idx_map[st] = len(states)
            states.append(st)
        return idx_map[st]

    def _compile_post_for_action(m_cur, act_prog, exposed_sources):
        src_req, width, _edit = act_prog.action()
        by_src = {e[0]: e for e in m_cur}
        if revoke_after_use:
            kept_after = tuple(by_src[s] for s in sorted(by_src) if s not in exposed_sources)
            return -1 if not kept_after else _intern(kept_after)
        mat = []
        for cap in active_caps:
            got = min(width, N_BLOCK * cap)
            row_posts = []
            for s_rev, n_rev in goal_support:
                late = remaining((s_rev, n_rev), src_req, got)
                completed_here = late is not None
                kept_after = tuple(
                    by_src[s] for s in sorted(by_src)
                    if not (completed_here and s == s_rev)
                )
                if not kept_after:
                    row_posts.append(-1)
                else:
                    pi = _intern(kept_after)
                    row_posts.append(pi)
                    for sub in _nonempty_subsets(kept_after):
                        if sub and sub not in seen and sub not in idx_map:
                            queue.append(sub)
                        elif sub:
                            _intern(sub)
                            if sub not in seen:
                                queue.append(sub)
            mat.append(row_posts)
        return mat

    def _enc_score_map(d):
        return {str(k): str(v) for k, v in sorted(d.items())}

    roots = _nonempty_subsets(m_full)
    queue = list(roots)
    seen = set()
    state_specs = {}
    subsets_by_idx = {}

    while queue:
        st = queue.pop(0)
        if not st or st in seen:
            continue
        seen.add(st)
        si = _intern(st)
        subs = _nonempty_subsets(st)
        subsets_by_idx[str(si)] = [_intern(c) for c in subs]
        for sub in subs:
            if sub not in seen:
                queue.append(sub)

        known_base, cal_base, recipes = _known_and_cal_from_state(
            st, [(s, n, 1) for s, n in goal_support],
        )
        read_srcs_no = {e[0] for e in st if e[1] == 'quotient'}
        post_no = {}
        for a_idx in feas0_indices:
            p_no_cand = pred_visit_menu[a_idx]
            post_no[str(a_idx)] = _compile_post_for_action(st, p_no_cand, read_srcs_no)

        recipe_specs = []
        for src_r, span_r, vfee_r in recipes:
            dist_r = emp_sc.get(src_r, ())
            need_after = est_visit_wallet - vfee_r - comparison
            feas_after_idx = [i for i, p in enumerate(pred_visit_menu) if p.need <= need_after]
            if not dist_r or not feas_after_idx:
                continue
            unres_set = sorted(
                i for i, (s, n) in enumerate(goal_support) if s == src_r and n <= span_r
            )
            branches = []
            for prob_x, sc_tup, _sp in dist_r:
                known_x = dict(known_base)
                cal_x = dict(cal_base)
                for i in unres_set:
                    val_i = _score_from_tuple(sc_tup, goal_support[i][1])
                    known_x[i] = val_i
                    cal_x[i] = val_i
                verified_entry = (src_r, 'quotient', span_r, sc_tup, sc_tup, 0)
                m_ver = tuple(sorted(
                    (verified_entry if e[0] == src_r else e for e in st),
                    key=lambda x: x[0],
                ))
                read_srcs_yes = {e[0] for e in m_ver if e[1] == 'quotient'}
                post_yes = {}
                for a_idx in feas_after_idx:
                    post_yes[str(a_idx)] = _compile_post_for_action(m_ver, pred_visit_menu[a_idx], read_srcs_yes)
                branches.append([str(prob_x), _enc_score_map(known_x), _enc_score_map(cal_x), post_yes])
            recipe_specs.append(dict(
                src=src_r,
                vfee=int(vfee_r),
                feas_after_indices=feas_after_idx,
                unres_indices=unres_set,
                branches=branches,
            ))

        state_specs[str(si)] = dict(
            known_base=_enc_score_map(known_base),
            cal_base=_enc_score_map(cal_base),
            post_no=post_no,
            recipe_specs=recipe_specs,
        )

    root_specs = [
        [idx_map[sub], len(sub), [e[0] for e in sub]]
        for sub in roots if sub in idx_map
    ]
    return dict(
        empty=False,
        num_states=len(states),
        state_rents=[len(st) for st in states],
        feas0_indices=feas0_indices,
        active_caps=[int(c) for c in active_caps],
        roots=root_specs,
        subsets=subsets_by_idx,
        state_specs=state_specs,
    )


def _eval_compiled_structure(
    compiled, pred_rows, pred_visit_menu, pred_wide, price, comparison,
    eff_h, max_visits, p_match, meter, *,
    revoke_after_use=False, allow_fold=True,
):
    """Evaluate exact Bellman value on a pre-compiled scope lattice for current beliefs & `(p_match, eff_h)`."""
    if compiled.get('empty') or eff_h <= 0 or max_visits <= 0 or not compiled.get('roots'):
        return F(0), ()
    rents = compiled['state_rents']
    feas0_indices = [int(i) for i in compiled['feas0_indices']]
    visit_feas0 = [pred_visit_menu[i] for i in feas0_indices]
    base_p0 = max(visit_feas0, key=lambda p: p.value({}))
    base_p0_idx = pred_visit_menu.index(base_p0)
    subsets = {int(k): [int(x) for x in v] for k, v in compiled['subsets'].items()}

    total_w = sum(r[2] for r in pred_rows)
    w_frac = F(pred_wide)
    cap_probs = [p for _c, p in ((1, F(1) - w_frac), (3, w_frac)) if p > 0]
    row_weights = [F(r[2], total_w) for r in pred_rows]

    def _dec_score_map(d):
        return {int(k): F(v) for k, v in d.items()}

    def _agg_post(post_obj, scale=F(1)):
        agg = {}
        if revoke_after_use:
            pi = int(post_obj)
            if pi >= 0:
                agg[pi] = scale
            return agg
        for c_pos, p_cap in enumerate(cap_probs):
            row_posts = post_obj[c_pos]
            for r_pos, w_r in enumerate(row_weights):
                pi = int(row_posts[r_pos])
                if pi >= 0:
                    agg[pi] = agg.get(pi, F(0)) + scale * p_cap * w_r
        return agg

    outcomes = {}
    for k_str, spec in compiled['state_specs'].items():
        si = int(k_str)
        known_base = _dec_score_map(spec['known_base'])
        cal_base = _dec_score_map(spec['cal_base'])
        opts = []

        # Option 1: act without extra verification
        p_no = max(visit_feas0, key=lambda p: p.value(known_base))
        no_idx = pred_visit_menu.index(p_no)
        imm_no = F(0) if no_idx == base_p0_idx else (p_no.value(cal_base) - base_p0.value(cal_base)) / price
        posts_no = sorted(_agg_post(spec['post_no'][str(no_idx)]).items())
        opts.append(('act_cached', imm_no, posts_no))

        # Option 2: verify each candidate recipe
        for rspec in spec['recipe_specs']:
            vfee_r = int(rspec['vfee'])
            unres_set = set(int(i) for i in rspec['unres_indices'])
            _, _, regret, _ = envelope(visit_feas0, known_base, unres_set)
            if regret <= price * (vfee_r + comparison):
                continue
            feas_after = [pred_visit_menu[int(i)] for i in rspec['feas_after_indices']]
            p0_after = max(feas_after, key=lambda p: p.value({}))
            p0_after_idx = pred_visit_menu.index(p0_after)
            exp_imm = -(F(vfee_r + comparison))
            agg_post = {}
            for prob_s, kn_s, cal_s, post_yes in rspec['branches']:
                prob_x = F(prob_s)
                kn_x = _dec_score_map(kn_s)
                cal_x = _dec_score_map(cal_s)
                p_yes = max(feas_after, key=lambda p: p.value(kn_x))
                yes_idx = pred_visit_menu.index(p_yes)
                diff_x = F(0) if yes_idx == p0_after_idx else (p_yes.value(cal_x) - p0_after.value(cal_x)) / price
                exp_imm += prob_x * diff_x
                for pi, mass in _agg_post(post_yes[str(yes_idx)], scale=prob_x).items():
                    agg_post[pi] = agg_post.get(pi, F(0)) + mass
            opts.append((f"verify:{rspec['src']}", exp_imm, [(pi, m) for pi, m in sorted(agg_post.items()) if m > 0]))

        outcomes[si] = opts

    p_m = F(p_match)
    q_miss = F(1) - p_m
    v_table = {0: {si: [F(0)] * eff_h for si in outcomes}}

    for k in range(1, max_visits + 1):
        v_table[k] = {}
        for si, opts in outcomes.items():
            rent_cost = F(rents[si])
            if k == 1 or revoke_after_use:
                best_w = max(imm for _lbl, imm, _posts in opts)
                if allow_fold:
                    val_scalar = folded_wait_value(
                        eff_h, p_m, best_w, rent_cost, eff_h, meter, allow_fold=True,
                    )
                    if k < max_visits and not revoke_after_use:
                        if val_scalar == 0:
                            v_table[k][si] = [F(0)] * eff_h
                        else:
                            v_table[k][si] = [
                                ((F(1) - q_miss ** rh) / p_m) * (p_m * best_w - rent_cost)
                                for rh in range(1, eff_h + 1)
                            ]
                    else:
                        v_table[k][si] = [val_scalar]
                else:
                    v_arr = []
                    cur = F(0)
                    for _ in range(eff_h):
                        meter.spend(1, 'step_wait_clock')
                        cur = max(F(0), -rent_cost + p_m * best_w + q_miss * cur)
                        v_arr.append(cur)
                    v_table[k][si] = v_arr
            else:
                visit_seq = []
                for rem_h in range(eff_h):
                    best_visit = None
                    for _lbl, imm, posts in opts:
                        tail_val = F(0)
                        if rem_h > 0:
                            for p_idx_s, p_post in posts:
                                if p_idx_s < 0:
                                    continue
                                best_post = F(0)
                                for cand_si in subsets[p_idx_s]:
                                    sv = v_table[k - 1].get(cand_si, [F(0)] * eff_h)[rem_h - 1]
                                    if sv > best_post:
                                        best_post = sv
                                tail_val += p_post * best_post
                        cw = imm + tail_val
                        if best_visit is None or cw > best_visit:
                            best_visit = cw
                    visit_seq.append(best_visit)
                if allow_fold:
                    val_top = folded_wait_value(
                        eff_h, p_m, visit_seq, rent_cost, eff_h, meter, allow_fold=True,
                    )
                    if k < max_visits:
                        if val_top == 0 and all(p_m * w <= rent_cost for w in visit_seq):
                            v_table[k][si] = [F(0)] * eff_h
                        else:
                            v_arr = []
                            cur = F(0)
                            for rem_h in range(eff_h):
                                cur = max(F(0), -rent_cost + p_m * visit_seq[rem_h] + q_miss * cur)
                                v_arr.append(cur)
                            v_table[k][si] = v_arr
                    else:
                        v_table[k][si] = [val_top]
                else:
                    v_arr = []
                    cur = F(0)
                    for rem_h in range(eff_h):
                        meter.spend(1, 'step_wait_clock')
                        cur = max(F(0), -rent_cost + p_m * visit_seq[rem_h] + q_miss * cur)
                        v_arr.append(cur)
                    v_table[k][si] = v_arr

    best_surplus = F(0)
    best_srcs = ()
    for root_idx, root_rent, root_srcs in compiled['roots']:
        val = v_table[max_visits][int(root_idx)][-1]
        net = -F(int(root_rent)) + val
        if net > best_surplus:
            best_surplus = net
            best_srcs = tuple(root_srcs)
    return best_surplus, best_srcs


def _solve_joint_renewal_exact(
    *, P, dim, shadow, unit, price, reward, floor, comparison,
    wallet, cap_limit, grant_next, menu, rows, wide_permille,
    sigma0, editable, active_cases, emp_by_scope, sup_by_scope,
    next_proposals, horizon, revoke_after_use, enforce_regret_gate, meter,
):
    """Exact finite-horizon (`H <= 3`) joint multi-scope Bellman solver inside `future_use.py`."""
    price = F(price)
    reward = F(reward)
    prop0, dir0 = sigma0
    menu_cache = {}

    def _menu_for(r_rows, w_pm, ed_flag):
        ck = (tuple(tuple(r) for r in r_rows), int(w_pm), bool(ed_flag))
        if ck not in menu_cache:
            menu_cache[ck] = tuple(
                public_programs(P, list(r_rows), F(int(w_pm), 1000), dim, bool(ed_flag), price, reward, floor)
            )
        return menu_cache[ck]

    def _canon_orgs_map(org_items):
        return tuple(sorted(org_items, key=lambda it: (it[0][0], it[0][1], it[0][2])))

    z0_items = []
    org_by_key = {}
    for org in active_cases:
        dom = org.domain
        pay = org.payload
        sc_p, sc_d, sc_s = dom['proposal']['eq'], dom['direction']['eq'], pay['source']
        sc_key = (sc_p, sc_d, sc_s)
        org_by_key[sc_key] = org
        dist_k = emp_by_scope.get((sc_p, sc_d, sc_s), ())
        sup_k = sup_by_scope.get((sc_p, sc_d, sc_s), 0)
        if 'scores' in pay:
            raw_t = tuple(F(x) for x in pay['scores'])
            cal_t = _calibrated_scores_for_record(raw_t, dist_k, sup_k)
            z0_items.append((sc_key, 'quotient', int(pay['span']), raw_t, cal_t, 0))
        else:
            z0_items.append((sc_key, 'recipe', int(pay['span']), (), (), replay_fee(pay, unit)))
    z0_orgs = _canon_orgs_map(z0_items)

    memo_dp = {}

    def _dp(h_rem, w_cur, orgs_cur, cur_spec):
        if h_rem <= 0:
            return F(0), None
        skey = (int(h_rem), int(w_cur), orgs_cur, cur_spec)
        if skey in memo_dp:
            return memo_dp[skey]

        prop_s, dir_s, ed_s, c_rows_t, c_wide = cur_spec
        c_rows = list(c_rows_t)
        c_menu = _menu_for(c_rows, c_wide, ed_s)
        min_n = min(p.need for p in c_menu)
        total_w = sum(r[2] for r in c_rows)
        w_frac = F(int(c_wide), 1000)
        cap_w = [(c, pc) for c, pc in ((1, F(1) - w_frac), (3, w_frac)) if pc > 0]

        best_q = None
        best_pol = None
        sub_list = [()] + _nonempty_subsets(orgs_cur)
        for kept_sub in sub_list:
            rent_use = len(kept_sub)
            room_rent = int(w_cur) - rent_use
            if room_rent < min_n:
                continue
            known_s, cal_s, recipes_s = {}, {}, []
            for sc_k, kind_k, span_k, sc_t, cal_t, vfee_k in kept_sub:
                if sc_k[0] == prop_s and sc_k[1] == dir_s:
                    if kind_k == 'quotient':
                        for i, (s, n, _) in enumerate(c_rows):
                            if s == sc_k[2] and n <= span_k:
                                known_s[i] = _score_from_tuple(sc_t, n)
                                cal_s[i] = _score_from_tuple(cal_t, n)
                    else:
                        recipes_s.append((sc_k, span_k, vfee_k))

            ver_opts = [None]
            feas_r = [p for p in c_menu if p.need <= room_rent]
            if recipes_s and feas_r:
                unres = {
                    i: sc_k[2] for sc_k, sp_k, _ in recipes_s
                    for i, (s, n, _) in enumerate(c_rows) if s == sc_k[2] and n <= sp_k
                }
                _, is_com, cur_reg, _ = envelope(feas_r, known_s, unres)
                for sc_k, sp_k, vfee_k in recipes_s:
                    if not enforce_regret_gate or (not is_com and cur_reg > price * (vfee_k + comparison)):
                        if room_rent - vfee_k >= min_n and emp_by_scope.get(sc_k):
                            ver_opts.append((sc_k, sp_k, vfee_k))

            for ver_item in ver_opts:
                ver_cash = int(ver_item[2]) if ver_item is not None else 0
                room_act = room_rent - ver_cash
                if room_act < min_n:
                    continue
                if ver_item is None:
                    v_branches = ((F(1), None, known_s, cal_s, kept_sub),)
                else:
                    sc_k_v, sp_v, _vf_v = ver_item
                    dist_r = emp_by_scope[sc_k_v]
                    sup_r = sup_by_scope.get(sc_k_v, 0)
                    vbs = []
                    for prob_x, sc_tup, _sp in dist_r:
                        kn_x, cal_x = dict(known_s), dict(cal_s)
                        for i, (s, n, _) in enumerate(c_rows):
                            if s == sc_k_v[2] and n <= sp_v:
                                val_i = _score_from_tuple(sc_tup, n)
                                kn_x[i] = val_i
                                cal_x[i] = val_i
                        sc_f = tuple(F(x) for x in sc_tup)
                        cal_sc = _calibrated_scores_for_record(sc_f, dist_r, sup_r)
                        ver_e = (sc_k_v, 'quotient', sp_v, sc_f, cal_sc, 0)
                        st_v = _canon_orgs_map(tuple(ver_e if o[0] == sc_k_v else o for o in kept_sub))
                        vbs.append((F(prob_x), tuple(str(x) for x in sc_f), kn_x, cal_x, st_v))
                    v_branches = tuple(vbs)

                form_modes = ('skip', 'later', 'now') if ed_s else ('skip',)
                q_s1 = -F(rent_use + ver_cash)
                s2_pol = {}
                worst_need = rent_use + ver_cash
                failed = False
                for prob_x, sc_str_x, kn_br, cal_br, st_br in v_branches:
                    best_br = None
                    best_br_spec = None
                    meter.spend(len(c_menu), 'exact_joint_dp')
                    for fmode in form_modes:
                        f_rent = int(fmode != 'skip')
                        room_f = room_act - f_rent
                        if room_f < min_n:
                            continue
                        for p_idx, p in enumerate(c_menu):
                            if fmode != 'skip' and not p.suffixes:
                                continue
                            w_res = max(((wk + unit - 1) // unit for _, _, wk in p.suffixes), default=0) if fmode == 'now' else 0
                            if p.need + w_res > room_f:
                                continue
                            src_req, w_req, ed_req = p.action()
                            ed_cash = P.EDIT * int(ed_req)
                            imm_val = p.value(cal_br) / price - F(f_rent)
                            fut_val = F(0)
                            by_k_br = {o[0]: o for o in st_br}
                            for cap, p_cap in cap_w:
                                got = min(w_req, N_BLOCK * cap)
                                _, e_deb = contact_fees(P, dim, w_req, got, shadow=shadow)
                                for s_rev, n_rev, w_rev in c_rows:
                                    b_mass = p_cap * F(w_rev, total_w)
                                    late = remaining((s_rev, n_rev), src_req, got)
                                    comp_here = late is not None
                                    _, l_deb = contact_fees(P, dim, late or 0, late or 0, shadow=shadow)
                                    rfee = (2 * (got + int(late or 0)) + int(bool(got)) + int(bool(late or 0)) + unit - 1) // unit
                                    now_cash = rfee if (comp_here and fmode == 'now') else 0
                                    spent = rent_use + ver_cash + f_rent + e_deb + l_deb + ed_cash + now_cash
                                    w_next = min(int(cap_limit), int(w_cur) - int(spent) + int(grant_next))
                                    if revoke_after_use:
                                        exposed = {
                                            o[0][2] for o in st_br
                                            if o[0][0] == prop_s and o[0][1] == dir_s and o[1] == 'quotient'
                                            and any(rs == o[0][2] and rn <= o[2] for rs, rn, _ in c_rows)
                                        }
                                        k_next = {ko: ov for ko, ov in by_k_br.items()
                                                  if not (ko[0] == prop_s and ko[1] == dir_s and ko[2] in exposed)}
                                    else:
                                        k_next = {ko: ov for ko, ov in by_k_br.items()
                                                  if not (comp_here and ko[0] == prop_s and ko[1] == dir_s and ko[2] == s_rev)}
                                    if comp_here and fmode == 'skip':
                                        k_next.pop((prop_s, dir_s, s_rev), None)

                                    if not comp_here or fmode == 'skip':
                                        post_l = [(F(1), _canon_orgs_map(k_next.values()))]
                                    elif fmode == 'later':
                                        k_next[(prop_s, dir_s, s_rev)] = ((prop_s, dir_s, s_rev), 'recipe', int(n_rev), (), (), int(rfee))
                                        post_l = [(F(1), _canon_orgs_map(k_next.values()))]
                                    else:
                                        dist_s = emp_by_scope.get((prop_s, dir_s, s_rev), ())
                                        sup_s = sup_by_scope.get((prop_s, dir_s, s_rev), 0)
                                        if not dist_s:
                                            post_l = [(F(1), _canon_orgs_map(k_next.values()))]
                                        else:
                                            post_l = []
                                            for p_obs, obs_sc, _sp in dist_s:
                                                sc_f2 = tuple(F(x) for x in obs_sc)
                                                cal_f2 = _calibrated_scores_for_record(sc_f2, dist_s, sup_s)
                                                ko2 = dict(k_next)
                                                ko2[(prop_s, dir_s, s_rev)] = ((prop_s, dir_s, s_rev), 'quotient', int(n_rev), sc_f2, cal_f2, 0)
                                                post_l.append((F(p_obs), _canon_orgs_map(ko2.values())))

                                    if h_rem > 1:
                                        for p_obs, orgs_post in post_l:
                                            nxt_e = F(0)
                                            for p_nxt, np_spec in next_proposals:
                                                vn, _ = _dp(h_rem - 1, w_next, orgs_post, np_spec)
                                                nxt_e += F(p_nxt) * vn
                                            fut_val += b_mass * p_obs * (nxt_e - F(now_cash))
                                    else:
                                        fut_val -= b_mass * F(now_cash)

                            q_cand = imm_val + fut_val
                            cand_need = rent_use + ver_cash + f_rent + p.need + w_res
                            f_prio = ('skip', 'later', 'now').index(fmode)
                            rank = (q_cand, -cand_need, -p_idx, -f_prio)
                            if best_br is None or rank > best_br[0]:
                                best_br = (rank, q_cand, cand_need, fmode, p_idx, w_res)
                                best_br_spec = (fmode, p_idx, p, w_res, q_cand)
                    if best_br is None:
                        failed = True
                        break
                    q_s1 += prob_x * best_br[1]
                    worst_need = max(worst_need, best_br[2])
                    s2_pol['det' if sc_str_x is None else pack(list(sc_str_x))] = best_br_spec
                if failed:
                    continue
                s1_rank = (q_s1, -worst_need, -len(kept_sub), int(ver_item is None))
                if best_q is None or s1_rank > best_q[0]:
                    best_q = (s1_rank, q_s1)
                    best_pol = dict(
                        kept_keys=[o[0] for o in kept_sub],
                        verify_src=ver_item[0][2] if ver_item is not None else None,
                        worst_cash_need=int(worst_need),
                        stage2=s2_pol,
                        value=q_s1,
                    )
        assert best_q is not None
        memo_dp[skey] = (best_q[1], best_pol)
        return memo_dp[skey]

    cur_spec0 = (prop0, dir0, bool(editable), tuple(tuple(r) for r in rows), int(wide_permille))
    v_abs, pol_opt = _dp(horizon, wallet, z0_orgs, cur_spec0)
    v_zero, _ = _dp(horizon, wallet, (), cur_spec0)
    v_rel = v_abs - v_zero

    kept_set = set(tuple(k) for k in pol_opt['kept_keys'])
    kept_orgs = [org_by_key[k] for k in sorted(kept_set) if k in org_by_key]
    released_orgs = [org_by_key[k] for k in sorted(org_by_key) if k not in kept_set]

    s2 = pol_opt['stage2']
    if 'det' in s2:
        f_choice, rep_idx, rep_p, rep_w, _ = s2['det']
        branch_policy = dict(mode='deterministic', chosen_idx=int(rep_idx), work_reserve=int(rep_w))
        branch_actions = [['1', list(rep_p.action()), int(rep_idx)]]
        avail_idx = [int(rep_idx)]
        work_by_idx = {str(rep_idx): int(rep_w)}
    else:
        by_sc = {}
        branch_actions = []
        avail_set = []
        work_by_idx = {}
        f_choice = 'skip'
        rep_p = menu[0]
        rep_idx = 0
        rep_w = 0
        for sc_k_str, (fm, pidx, pp, wr, _qv) in s2.items():
            by_sc[sc_k_str] = dict(action_idx=int(pidx), action=list(pp.action()), work_reserve=int(wr), form_choice=fm)
            branch_actions.append([sc_k_str, list(pp.action()), int(pidx)])
            if pidx not in avail_set:
                avail_set.append(int(pidx))
                work_by_idx[str(pidx)] = int(wr)
            f_choice = fm
            rep_p = pp
            rep_idx = pidx
            rep_w = wr
        avail_idx = avail_set
        branch_policy = dict(mode='verified_branches', by_scores=by_sc, future_bonus_by_idx={})

    return dict(
        v_abs=v_abs,
        v_zero_org=v_zero,
        v_rel=v_rel,
        kept_orgs=kept_orgs,
        released_orgs=released_orgs,
        verify_sources=[pol_opt['verify_src']] if pol_opt['verify_src'] else [],
        form_choice=f_choice,
        work_reserve=int(rep_w),
        avail_idx=avail_idx,
        work_by_idx=work_by_idx,
        branch_actions=branch_actions,
        branch_policy=branch_policy,
        plan_need=int(pol_opt['worst_cash_need']),
        chosen_program=rep_p,
        predicted_program=rep_p,
    )


def solve_renewal_cut(
    P, dim, shadow, tariff, menu, wallet, floor, comparison, price, reward, unit,
    current_proposal, current_direction, editable, rows, wide_permille,
    prior_model, goals, cut,
    active_cases, active_method_org, active_surv_certs,
    scope_counts, settled_samples, explore_spent, censor_streaks, public_seed_tag,
    *, use_method=True, revoke_after_use=False, allow_fold=True,
    horizon=RENEWAL_CLOCK_HORIZON, max_visits=RENEWAL_MAX_VISITS,
    recent_grant_headroom=None, meter,
    oracle_emp_dists=None, oracle_support_counts=None, oracle_next_proposals=None,
    grant_next=0, cap_limit=None, exact_joint=None, enforce_regret_gate=False,
):
    """Unified finite-horizon residual continuation solver at a proposal cut.

    Stage A contract: `wallet` is the guaranteed post-solver-fee cash lower bound
    (`wallet_now - escrow` when invoked from `_select_renewal`), `prefix=0` P0
    baseline is initialized before search, and every returned plan includes the
    full public conditional branch policy (`avail_idx`, `work_by_idx`, `branch_policy`,
    `branch_actions`) and worst-case post-solve cash demand `plan_need <= wallet`.

    Stage B/C contract: evaluates ALL legal actions jointly (`imm + future`),
    merges surviving and newborn `use_case` organizations into a joint post-state
    (eliminating greedy pre-selection and unconditional additive residuals), uses
    compiled-structure vs exact-value certificates (`structure_digest`/`value_digest`),
    tracks 4-way pruning (`infeasible`, `dominated`, `upper_bound`, `budget_unexplored`),
    and dispatches `horizon <= 3` joint problems to exact multi-scope Bellman DP.
    """
    price = F(price)
    reward = F(reward)
    wide_frac = F(int(wide_permille), 1000)
    sigma0 = (current_proposal, current_direction)
    alphabet_sources = sorted({s for s, _, _ in rows})
    alphabet = sorted({pack([s, d]) for s in alphabet_sources for d in ('d0_neg', 'd0_pos')})
    uneditable_prior = int(scope_counts.get('uneditable', 0))
    edit_prior_sum = sum(int(scope_counts.get(a, 0)) for a in alphabet)
    total_prior = edit_prior_sum + uneditable_prior

    def _scope_prob(prop, dr):
        return F(1 + int(scope_counts.get(pack([prop, dr]), 0)), max(1, len(alphabet)) + total_prior)

    edit_prob = F(1 + edit_prior_sum + int(bool(editable)), 2 + total_prior + 1)
    p_match0 = _scope_prob(current_proposal, current_direction)

    # Forecast next public menu (0.065 hazard on demand & wide capacity) for future visit values.
    pred_rows, pred_wide = transport_public_step(prior_model, goals, wide_permille, rows)
    pred_visit_menu = public_programs(P, pred_rows, pred_wide, dim, True, price, reward, floor)
    min_need = min(p.need for p in menu)
    est_visit_wallet = min(int(P.CAP), max(int(wallet), int(wallet) + max(0, int(recent_grant_headroom or 0))))
    budget_clocks = max(0, min(int(horizon), int(wallet) - int(min_need)))

    feasible_base = [p for p in menu if p.need <= wallet - comparison]
    p0_base = (
        max(feasible_base, key=lambda p: p.value({}))
        if feasible_base
        else min(menu, key=lambda p: p.need)
    )
    meter.spend(len(menu), 'contract_score_vectors')

    # Short-horizon exact joint Bellman path (`H <= 3` and small org set):
    use_exact_short = (
        bool(exact_joint)
        or (exact_joint is None and int(horizon) <= 3 and len(active_cases) <= 3 and not use_method)
    )
    if use_exact_short:
        emp_all = dict(oracle_emp_dists or {})
        sup_all = dict(oracle_support_counts or {})
        for org in active_cases:
            dom, pay = org.domain, org.payload
            sk = (dom['proposal']['eq'], dom['direction']['eq'], pay['source'])
            if sk not in emp_all:
                d_s, sp_s = empirical_postuse_distribution(settled_samples, sk[0], sk[1], sk[2])
                if d_s:
                    emp_all[sk] = d_s
                sup_all.setdefault(sk, sp_s)
        for src in alphabet_sources:
            sk0 = (current_proposal, current_direction, src)
            if sk0 not in emp_all:
                d_s, sp_s = empirical_postuse_distribution(settled_samples, current_proposal, current_direction, src)
                if d_s:
                    emp_all[sk0] = d_s
                sup_all.setdefault(sk0, sp_s)
        if oracle_next_proposals is not None:
            nxt_props = oracle_next_proposals
        else:
            pred_w_pm = round(float(pred_wide) * 1000)
            r_t = tuple(tuple(r) for r in pred_rows)
            raw_probs = [((s, d), _scope_prob(s, d)) for s in alphabet_sources for d in ('d0_neg', 'd0_pos')]
            sum_p = sum(p for _, p in raw_probs)
            nxt_props = tuple(
                (p / sum_p, (s, d, True, r_t, pred_w_pm)) for (s, d), p in raw_probs
            ) if sum_p > 0 else ((F(1), (current_proposal, current_direction, bool(editable), r_t, pred_w_pm)),)
        exact_res = _solve_joint_renewal_exact(
            P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
            floor=floor, comparison=comparison, wallet=int(wallet),
            cap_limit=int(cap_limit if cap_limit is not None else P.CAP),
            grant_next=int(grant_next), menu=menu, rows=rows, wide_permille=int(wide_permille),
            sigma0=sigma0, editable=editable, active_cases=active_cases,
            emp_by_scope=emp_all, sup_by_scope=sup_all, next_proposals=nxt_props,
            horizon=int(horizon), revoke_after_use=revoke_after_use,
            enforce_regret_gate=enforce_regret_gate, meter=meter,
        )
        method_zero = dict(
            action='direct', keep_org=None, new_payload=None, verified=None,
            rent=0, birth=0, cash_outlay=0, res_value=F(0),
        )
        return dict(
            method=method_zero,
            kept_orgs=exact_res['kept_orgs'],
            released_orgs=exact_res['released_orgs'],
            other_decisions=[],
            new_surv_certs={},
            surv_cert_hits=0,
            horizon=int(horizon),
            max_visits=int(max_visits),
            budget_clocks=int(budget_clocks),
            truncated_by_budget=False,
            scope_prob=str(p_match0),
            edit_prob=str(edit_prob),
            emp_support={},
            emp_means={},
            total_value=str(exact_res['v_rel']),
            v_abs=str(exact_res['v_abs']),
            v_zero_org=str(exact_res['v_zero_org']),
            current_value=str(exact_res['v_rel']),
            other_surplus='0',
            irrev_cash='0',
            verify_sources=exact_res['verify_sources'],
            form_choice=exact_res['form_choice'],
            work_reserve=exact_res['work_reserve'],
            avail_idx=exact_res['avail_idx'],
            work_by_idx=exact_res['work_by_idx'],
            branch_actions=exact_res['branch_actions'],
            branch_policy=exact_res['branch_policy'],
            plan_need=exact_res['plan_need'],
            affordable_cutoff=max(0, int(wallet - comparison)),
            chosen_program=exact_res['chosen_program'],
            predicted_program=exact_res['predicted_program'],
            explore=None,
            pruned_forms=0,
            prune_counts=dict(infeasible=0, dominated=0, upper_bound=0, budget_unexplored=0),
            reason='exact_joint_short',
        )

    dp_memo = {}
    method_res = _eval_method_witness(
        menu, feasible_base, rows, floor, wallet - comparison, tariff, dim, shadow, wide_frac,
        edit_prob, active_method_org, budget_clocks, horizon, unit, meter,
        use_method=use_method, allow_fold=allow_fold,
    )
    method_cash = method_res['cash_outlay']
    avail_after_method = wallet - comparison - method_cash

    # Group active `use_case` organizations by (proposal, direction) -> {source: org}.
    by_scope = {}
    for org in active_cases:
        p = org.payload
        dom = org.domain
        sc = (dom['proposal']['eq'], dom['direction']['eq'])
        by_scope.setdefault(sc, {})[p['source']] = org

    # Pre-initialize certified P0 baseline plan BEFORE searching enhancements so B5
    # mid-search budget exhaustion cleanly stops exploration while returning `best_plan >= P0`.
    p0_idx = menu.index(p0_base)
    prune_counts = dict(infeasible=0, dominated=0, upper_bound=0, budget_unexplored=0)
    truncated_mid_search = False
    best_plan = None
    if avail_after_method >= p0_base.need:
        best_plan = dict(
            rank=(F(0), -F(method_cash), -p0_idx, 0),
            total_value='0',
            current_value='0',
            other_surplus='0',
            irrev_cash=str(method_cash),
            kept_others=[],
            dropped_others=[],
            kept_cur_sources=[],
            verify_sources=[],
            form_choice='skip',
            work_reserve=0,
            avail_idx=[p0_idx],
            work_by_idx={str(p0_idx): 0},
            branch_actions=[['1', list(p0_base.action()), p0_idx]],
            branch_policy=dict(mode='deterministic', chosen_idx=p0_idx, work_reserve=0),
            plan_need=int(method_cash + p0_base.need),
            affordable_cutoff=max(0, int(avail_after_method)),
            chosen_program=p0_base,
            predicted_program=p0_base,
            explore=None,
            pruned_forms=0,
            reason='skip',
        )

    other_decisions = []
    new_surv_certs = {}
    surv_cert_hits = 0
    compiled_cache_by_sc = {}

    # Evaluate other scopes (sigma != sigma0) separating topological structure validity from belief/horizon value validity (Stage C).
    menu_sig_v = [[list(p.action()), int(p.need), str(p.base), list(map(str, p.effects)), list(p.mask)]
                  for p in pred_visit_menu]
    goal_support = [[str(s), int(n)] for s, n, _ in pred_rows]
    active_caps = [cap for cap, p in ((1, F(1) - pred_wide), (3, pred_wide)) if p > 0]
    menu_skeleton = [[list(p.action()), int(p.need)] for p in pred_visit_menu]
    feas0_mask = [int(p.need <= est_visit_wallet - comparison) for p in pred_visit_menu]
    other_scopes_sorted = sorted(k for k in by_scope if k != sigma0)
    for sc in other_scopes_sorted:
        orgs_map = by_scope[sc]
        sources_sc = sorted(orgs_map)
        p_match_sc = _scope_prob(sc[0], sc[1])
        m_full, emp_sc, _sup_sc = _build_use_state_for_orgs(orgs_map, sc[0], sc[1], settled_samples, unit)

        # Proven dominated: ALL entries are quotients with prefix scores & cal scores <= price * P.EDIT.
        all_quot = all(e[1] == 'quotient' for e in m_full)
        edit_thr = price * P.EDIT
        if all_quot and all(max(e[3]) <= edit_thr and max(e[4]) <= edit_thr for e in m_full):
            meter.spend(1, 'prune_nonpositive_quotient')
            prune_counts['dominated'] += 1
            other_decisions.append(dict(
                scope=sc, surplus=F(0), kept=(), released=list(orgs_map.values()),
                reason='prune_nonpositive_quotient', cert_hit=False, hit_kind=None,
            ))
            continue

        sc_key = pack(list(sc))
        eff_h_sc = min(max(0, int(horizon) - 1), max(0, int(budget_clocks) - 1))
        emp_sig = {s_k: [[str(w), list(map(str, sc_t)), int(sp)] for w, sc_t, sp in emp_sc[s_k]]
                   for s_k in sorted(emp_sc)}
        sup_sig = {s_k: int(_sup_sc.get(s_k, 0)) for s_k in sorted(orgs_map)}
        ver_feas_masks = [
            [e[0], [int(p.need <= est_visit_wallet - comparison - e[5]) for p in pred_visit_menu]]
            for e in m_full if e[1] == 'recipe'
        ]
        struct_digest = digest(pack([
            [[e[0], e[1], e[2], list(map(str, e[3])), list(map(str, e[4])), e[5]] for e in m_full],
            emp_sig, sup_sig, goal_support, active_caps, menu_skeleton, feas0_mask,
            ver_feas_masks, int(comparison), str(price), int(revoke_after_use),
        ]))
        val_digest = digest(pack([
            struct_digest, pred_rows, str(pred_wide), menu_sig_v,
            str(p_match_sc), int(eff_h_sc), int(max_visits),
        ]))
        cert = active_surv_certs.get(sc_key) if (use_method and allow_fold) else None

        if cert is not None and cut < cert.get('valid_until_cut', -1):
            if cert.get('value_digest') == val_digest:
                meter.spend(1, 'verify_value_cert')
                surv_cert_hits += 1
                kept_srcs = tuple(cert['kept_sources'])
                surplus_val = F(cert['surplus'])
                kept_orgs = tuple(orgs_map[s] for s in kept_srcs if s in orgs_map)
                rel_orgs = [orgs_map[s] for s in sources_sc if s not in kept_srcs]
                if cert.get('compiled_subsets'):
                    compiled_cache_by_sc[sc] = (cert['compiled_subsets'], p_match_sc)
                if surplus_val > 0 and kept_orgs:
                    new_surv_certs[sc_key] = cert
                    other_decisions.append(dict(
                        scope=sc, surplus=surplus_val, kept=kept_orgs,
                        released=rel_orgs, reason='surv_cert_hit', cert_hit=True, hit_kind='exact_value',
                    ))
                    continue
            elif cert.get('structure_digest') == struct_digest and cert.get('compiled_subsets'):
                # Structure is valid while (rows, wide, p_match, eff_h) changed: re-evaluate exact current Bellman value!
                meter.spend(1, 'verify_structure_cert')
                surv_cert_hits += 1
                comp_struct = cert['compiled_subsets']
                compiled_cache_by_sc[sc] = (comp_struct, p_match_sc)
                best_surplus, kept_srcs = _eval_compiled_structure(
                    comp_struct, pred_rows, pred_visit_menu, pred_wide, price, comparison,
                    eff_h_sc, max_visits, p_match_sc, meter,
                    revoke_after_use=revoke_after_use, allow_fold=allow_fold,
                )
                kept_orgs = tuple(orgs_map[s] for s in kept_srcs if s in orgs_map)
                rel_orgs = [orgs_map[s] for s in sources_sc if s not in kept_srcs]
                if best_surplus > 0 and kept_orgs:
                    new_surv_certs[sc_key] = dict(
                        structure_digest=struct_digest,
                        value_digest=val_digest,
                        valid_until_cut=int(cut) + 4,
                        compiled_subsets=comp_struct,
                        kept_sources=list(kept_srcs),
                        surplus=str(best_surplus),
                    )
                    other_decisions.append(dict(
                        scope=sc, surplus=best_surplus, kept=kept_orgs,
                        released=rel_orgs, reason='surv_cert_struct_hit', cert_hit=True, hit_kind='compiled_structure',
                    ))
                    continue
                other_decisions.append(dict(
                    scope=sc, surplus=F(0), kept=(), released=list(orgs_map.values()),
                    reason='nonviable_released', cert_hit=True, hit_kind='compiled_structure',
                ))
                continue

        comp_struct = _compile_scope_structure(
            m_full, goal_support, active_caps, pred_visit_menu, comparison,
            est_visit_wallet, emp_sc, revoke_after_use=revoke_after_use,
        )
        compiled_cache_by_sc[sc] = (comp_struct, p_match_sc)
        best_surplus, kept_srcs = _eval_compiled_structure(
            comp_struct, pred_rows, pred_visit_menu, pred_wide, price, comparison,
            eff_h_sc, max_visits, p_match_sc, meter,
            revoke_after_use=revoke_after_use, allow_fold=allow_fold,
        )
        kept_orgs = tuple(orgs_map[s] for s in kept_srcs)
        rel_orgs = [orgs_map[s] for s in sources_sc if s not in kept_srcs]
        if best_surplus > 0 and kept_orgs and use_method and allow_fold:
            new_surv_certs[sc_key] = dict(
                structure_digest=struct_digest,
                value_digest=val_digest,
                valid_until_cut=int(cut) + 4,
                compiled_subsets=comp_struct,
                kept_sources=list(kept_srcs),
                surplus=str(best_surplus),
            )
        other_decisions.append(dict(
            scope=sc, surplus=best_surplus if kept_orgs else F(0), kept=kept_orgs,
            released=rel_orgs, reason='solved' if kept_orgs else 'nonviable_released',
            cert_hit=False, hit_kind=None,
        ))

    # Determine empirical / exploration distributions for sigma0 (current scope).
    orgs_cur = by_scope.get(sigma0, {})
    m_cur_full, emp_cur, sup_cur = _build_use_state_for_orgs(
        orgs_cur, current_proposal, current_direction, settled_samples, unit,
    )
    explore_rem = max(0, EXPLORE_BUDGET_CAP - int(explore_spent))
    probe_dist = (
        (F(1, 2), (-COLD_PROBE_SCALE, -COLD_PROBE_SCALE, -COLD_PROBE_SCALE), 24),
        (F(1, 2), (COLD_PROBE_SCALE, COLD_PROBE_SCALE, COLD_PROBE_SCALE), 24),
    )
    explore_sources = {}
    for src in alphabet_sources:
        if sup_cur.get(src, 0) == 0:
            dist, sup = empirical_postuse_distribution(settled_samples, current_proposal, current_direction, src)
            emp_cur[src] = dist
            sup_cur[src] = sup
        sup_val = sup_cur[src]
        streak_key = pack([current_proposal, current_direction, src])
        streak = int(censor_streaks.get(streak_key, 0))
        if sup_val == 0 and editable and explore_rem >= 2:
            explore_sources[src] = dict(dist=probe_dist, mode='cold_start', prob=F(1))
        elif streak >= BIAS_CENSOR_STREAK and editable and explore_rem >= 2:
            h_draw = int(sha256(pack([public_seed_tag, current_proposal, current_direction, src]).encode()).hexdigest()[:8], 16) % 4
            if h_draw == 0:
                explore_sources[src] = dict(dist=probe_dist, mode='bias_probe', prob=BIAS_PROBE_PROB)

    def _birth_dist(s_rev):
        if not editable or s_rev not in alphabet_sources:
            return ()
        if sup_cur.get(s_rev, 0) > 0:
            return emp_cur[s_rev]
        if s_rev in explore_sources:
            return explore_sources[s_rev]['dist']
        return ()

    # Current-scope subsets M_keep <= m_cur_full (ALL 2^|m_cur_full| subsets).
    cur_subsets = [()] + _nonempty_subsets(m_cur_full)

    # Cross-scope retention combinations (B3): enumerate subsets when <= 3 viable scopes, else prefix slices.
    positive_others = sorted((d for d in other_decisions if d['kept']), key=lambda d: d['surplus'], reverse=True)
    if 0 < len(positive_others) <= 3:
        other_combos = []
        for mask in cart_product((True, False), repeat=len(positive_others)):
            comb = [d for keep_flag, d in zip(mask, positive_others) if keep_flag]
            other_combos.append(comb)
    else:
        other_combos = [positive_others]
        if positive_others:
            other_combos.append([])

    total_w = sum(r[2] for r in rows)
    cap_weights = [(cap, prob) for cap, prob in ((1, F(1) - wide_frac), (3, wide_frac)) if prob > 0]
    est_now_work = lambda p: max(((w + unit - 1) // unit for _, _, w in p.suffixes), default=0)

    pruned_forms = 0
    joint_post_cache = {}
    coupled_other_cache = {}
    total_combo_est = max(1, len(other_combos) * len(cur_subsets))
    explored_combos = 0

    w_dict = method_res['verified']
    editable_base = [p for p in feasible_base if p.edit]
    max_eff_upper = F(0)
    if editable_base:
        for s_rev, n_rev, _w_rev in rows:
            if w_dict and s_rev in w_dict:
                w_progs = w_dict[s_rev]
                meter.spend(len(w_progs), 'witness_exposure')
                ub_s = max(
                    (sum(pw.effects[j] for j, (sj, nj, _) in enumerate(rows)
                         if sj == s_rev and nj <= n_rev)
                     for pw in w_progs),
                    default=F(0),
                )
            else:
                meter.spend(len(editable_base), 'editable_exposure')
                ub_s = max(
                    (sum(pw.effects[j] for j, (sj, nj, _) in enumerate(rows)
                         if sj == s_rev and nj <= n_rev)
                     for pw in editable_base),
                    default=F(0),
                )
            max_eff_upper = max(max_eff_upper, (ub_s - price * P.EDIT) / price)
    ub_wait_form = folded_wait_value(
        max(0, horizon - 1), p_match0, max(F(0), max_eff_upper), F(1),
        max(0, budget_clocks - 1), meter, allow_fold=True,
    )

    def _coupled_other_surplus(kept_others_list, spent_pre_act):
        if not kept_others_list:
            return F(0)
        headroom = max(0, int(recent_grant_headroom or 0))
        eff_h_other = max(0, min(int(horizon) - 1, int(wallet) - int(spent_pre_act) - int(min_need) - 1 + headroom))
        base_h = min(max(0, int(horizon) - 1), max(0, int(budget_clocks) - 1))
        if eff_h_other >= base_h:
            return sum((d['surplus'] for d in kept_others_list), F(0))
        tot = F(0)
        for d in kept_others_list:
            sc_d = d['scope']
            ck = (sc_d, eff_h_other)
            if ck not in coupled_other_cache:
                if sc_d in compiled_cache_by_sc:
                    comp_s, pm_s = compiled_cache_by_sc[sc_d]
                    sv, _ = _eval_compiled_structure(
                        comp_s, pred_rows, pred_visit_menu, pred_wide, price, comparison,
                        eff_h_other, max_visits, pm_s, meter,
                        revoke_after_use=revoke_after_use, allow_fold=allow_fold,
                    )
                    coupled_other_cache[ck] = sv
                else:
                    coupled_other_cache[ck] = d['surplus']
            tot += coupled_other_cache[ck]
        return tot

    def _joint_post_reveal_value(st_br_arg, form_mode_arg, act_prog, coupled_h_cur):
        """Evaluate joint post-reveal continuation on ONE merged state `surv_after ∪ newborn` (zero splitting)."""
        act_src, act_w, _act_ed = act_prog.action()
        c_key = (st_br_arg, form_mode_arg, act_src, act_w, coupled_h_cur)
        if c_key in joint_post_cache:
            return joint_post_cache[c_key]
        f_val = F(0)
        exp_now_fee = F(0)
        by_src_br = {e[0]: e for e in st_br_arg}
        read_srcs_br = {e[0] for e in st_br_arg if e[1] == 'quotient'} if revoke_after_use else set()
        for cap, p_cap in cap_weights:
            got = min(act_w, N_BLOCK * cap)
            for s_rev, n_rev, w_rev in rows:
                b_mass = p_cap * F(w_rev, total_w)
                late = remaining((s_rev, n_rev), act_src, got)
                comp_here = late is not None
                if revoke_after_use:
                    kept_map = {s: by_src_br[s] for s in by_src_br if s not in read_srcs_br}
                else:
                    kept_map = {
                        s: by_src_br[s] for s in by_src_br
                        if not (comp_here and s == s_rev)
                    }
                if comp_here and form_mode_arg == 'skip':
                    kept_map.pop(s_rev, None)

                dist_s = _birth_dist(s_rev) if (comp_here and form_mode_arg != 'skip') else ()
                if not comp_here or form_mode_arg == 'skip' or not dist_s:
                    surv_st = tuple(kept_map[s] for s in sorted(kept_map))
                    post_list = [(F(1), surv_st)]
                    rfee = 0
                else:
                    rfee = (2 * (got + int(late)) + int(bool(got)) + int(bool(late)) + unit - 1) // unit
                    if form_mode_arg == 'later':
                        k2 = dict(kept_map)
                        k2[s_rev] = (s_rev, 'recipe', int(n_rev), (), (), int(rfee))
                        post_list = [(F(1), tuple(k2[s] for s in sorted(k2)))]
                    else:
                        exp_now_fee += b_mass * F(rfee)
                        pl = []
                        for prob_s, sc_tup, _sp in dist_s:
                            cal_sc = _calibrated_scores_for_record(sc_tup, dist_s, sup_cur.get(s_rev, 0))
                            k2 = dict(kept_map)
                            k2[s_rev] = (s_rev, 'quotient', int(n_rev), sc_tup, cal_sc, 0)
                            pl.append((prob_s, tuple(k2[s] for s in sorted(k2))))
                        post_list = pl

                surv_k = max_visits if (comp_here and form_mode_arg != 'skip' and dist_s) else max(
                    0, max_visits - int(bool(st_br_arg))
                )
                for p_post_b, joint_st in post_list:
                    if joint_st and surv_k > 0 and coupled_h_cur > 0:
                        j_emp = dict(emp_cur)
                        if dist_s:
                            j_emp[s_rev] = dist_s
                        jv = scope_residual_value(
                            joint_st, coupled_h_cur, surv_k, p_match0,
                            pred_rows, pred_visit_menu, pred_wide, price, comparison,
                            est_visit_wallet, j_emp, coupled_h_cur, meter,
                            revoke_after_use=revoke_after_use, allow_fold=allow_fold, memo=dp_memo,
                        )
                    else:
                        jv = F(0)
                    f_val += b_mass * p_post_b * jv
        res = f_val - (exp_now_fee if form_mode_arg == 'now' else F(0))
        joint_post_cache[c_key] = (res, exp_now_fee)
        return res, exp_now_fee

    try:
        for kept_others in other_combos:
            dropped_others = [d for d in positive_others if d not in kept_others]
            other_rent = sum(len(d['kept']) for d in kept_others)
            room_after_others = avail_after_method - other_rent
            if room_after_others < min_need:
                prune_counts['infeasible'] += len(cur_subsets)
                explored_combos += len(cur_subsets)
                continue

            for sub_cur in cur_subsets:
                explored_combos += 1
                cur_rent = len(sub_cur)
                room_cur = room_after_others - cur_rent
                if room_cur < min_need:
                    prune_counts['infeasible'] += 1
                    continue
                feas_cur = [p for p in menu if p.need <= room_cur]
                if not feas_cur:
                    prune_counts['infeasible'] += 1
                    continue

                known_sub, cal_sub, recipes_sub = _known_and_cal_from_state(sub_cur, rows)
                verify_choices = [()]
                if recipes_sub:
                    unres_all = {
                        i: s_r for s_r, sp_r, _ in recipes_sub
                        for i, (s, n, _) in enumerate(rows) if s == s_r and n <= sp_r
                    }
                    _p_mid, is_com, cur_regret, _dirs = envelope(feas_cur, known_sub, unres_all)
                    if not is_com:
                        aff_vers = []
                        for s_r, sp_r, vfee_r in recipes_sub:
                            need_v = vfee_r + comparison
                            if cur_regret > price * need_v and room_cur - need_v >= max(p.need for p in feas_cur):
                                aff_vers.append((s_r, sp_r, vfee_r))
                        if aff_vers:
                            verify_choices.append((aff_vers[0],))

                for ver_tuple in verify_choices:
                    plan_ver_cash = sum(int(x[2]) for x in ver_tuple)
                    ver_fee = sum(x[2] + comparison for x in ver_tuple)
                    spent_pre_action = method_cash + other_rent + cur_rent + plan_ver_cash
                    room_action = room_cur - ver_fee
                    feas_act = [p for p in menu if p.need <= room_action]
                    if not feas_act:
                        prune_counts['infeasible'] += 1
                        continue

                    if not ver_tuple:
                        ver_branches = [(F(1), None, known_sub, cal_sub, sub_cur)]
                    else:
                        s_r, sp_r, vfee_r = ver_tuple[0]
                        dist_r = emp_cur.get(s_r, ())
                        if not dist_r:
                            continue
                        ver_branches = []
                        for prob_x, sc_tup, _sp in dist_r:
                            kn_x, cal_x = dict(known_sub), dict(cal_sub)
                            for i, (s, n, _) in enumerate(rows):
                                if s == s_r and n <= sp_r:
                                    val_i = _score_from_tuple(sc_tup, n)
                                    kn_x[i] = val_i
                                    cal_x[i] = val_i
                            cal_sc = _calibrated_scores_for_record(sc_tup, dist_r, sup_cur.get(s_r, 0))
                            new_entry = (s_r, 'quotient', sp_r, sc_tup, cal_sc, 0)
                            st_ver = tuple(sorted((new_entry if e[0] == s_r else e for e in sub_cur), key=lambda x: x[0]))
                            ver_branches.append((prob_x, pack([str(F(x)) for x in sc_tup]), kn_x, cal_x, st_ver))

                    coupled_other_val = _coupled_other_surplus(kept_others, spent_pre_action)

                    for form_mode in ('skip', 'later', 'now'):
                        if form_mode != 'skip' and not editable:
                            continue
                        form_rent = int(form_mode != 'skip')
                        coupled_h_cur = max(
                            0,
                            min(
                                int(horizon) - 1,
                                int(wallet) - int(spent_pre_action + form_rent) - int(min_need) - 1 + max(0, int(recent_grant_headroom or 0)),
                            ),
                        )
                        room_final = room_action - form_rent
                        if room_final < min_need:
                            prune_counts['infeasible'] += 1
                            continue
                        if form_mode != 'skip':
                            opt_cand = [p for p in feas_act if p.suffixes and p.need <= room_final]
                            if not opt_cand:
                                prune_counts['infeasible'] += 1
                                continue
                            if ub_wait_form * max_visits <= F(1):
                                pruned_forms += 1
                                prune_counts['upper_bound'] += 1
                                continue

                        if form_mode == 'skip':
                            avail_p = [p for p in feas_act if p.need <= room_final]
                        elif form_mode == 'now':
                            avail_p = [
                                p for p in feas_act if p.suffixes and p.need + est_now_work(p) <= room_final
                            ]
                        else:
                            avail_p = [p for p in feas_act if p.need <= room_final and p.suffixes]
                        if not avail_p:
                            prune_counts['infeasible'] += 1
                            continue

                        avail_idx = [menu.index(p) for p in avail_p]
                        work_by_idx = {
                            str(menu.index(p)): (int(est_now_work(p)) if form_mode == 'now' else 0)
                            for p in avail_p
                        }
                        max_action_plus_work = max(
                            int(p.need) + (int(est_now_work(p)) if form_mode == 'now' else 0)
                            for p in avail_p
                        )
                        plan_need = int(spent_pre_action + form_rent + max_action_plus_work)

                        branch_q_sum = F(0)
                        branch_irrev_sum = F(0)
                        branch_actions = []
                        rep_p_br = None
                        by_scores_policy = {}
                        future_bonus_acc = {str(menu.index(p)): F(0) for p in avail_p}
                        irrev_base = F(method_cash + other_rent + cur_rent + ver_fee + form_rent)

                        for prob_x, sc_key_x, kn_br, cal_br, st_br in ver_branches:
                            p0_base_val = p0_base if feasible_base else avail_p[0]
                            best_br_cand = None
                            for p_cand in avail_p:
                                imm_c = (p_cand.value(cal_br) - p0_base_val.value(cal_br)) / price - F(
                                    cur_rent + ver_fee + form_rent
                                )
                                fut_c, exp_now_c = _joint_post_reveal_value(st_br, form_mode, p_cand, coupled_h_cur)
                                future_bonus_acc[str(menu.index(p_cand))] += prob_x * fut_c
                                q_c = imm_c + fut_c
                                irrev_c = irrev_base + exp_now_c
                                p_idx_c = menu.index(p_cand)
                                br_rank = (q_c, -irrev_c, -p_idx_c)
                                if best_br_cand is None or br_rank > best_br_cand[0]:
                                    best_br_cand = (br_rank, p_cand, q_c, irrev_c)

                            _, p_star, q_star, irrev_star = best_br_cand
                            p_star_idx = menu.index(p_star)
                            branch_actions.append([str(prob_x), list(p_star.action()), int(p_star_idx)])
                            if sc_key_x is not None:
                                by_scores_policy[sc_key_x] = dict(
                                    action_idx=int(p_star_idx),
                                    action=list(p_star.action()),
                                    work_reserve=work_by_idx[str(p_star_idx)],
                                )
                            if rep_p_br is None:
                                rep_p_br = p_star
                            branch_q_sum += prob_x * q_star
                            branch_irrev_sum += prob_x * irrev_star

                        total_q = coupled_other_val + branch_q_sum
                        menu_idx = menu.index(rep_p_br)
                        form_prio = ('skip', 'later', 'now').index(form_mode)
                        cand_score = (total_q, -branch_irrev_sum, -menu_idx, -form_prio)
                        if best_plan is None or cand_score > best_plan['rank']:
                            explore_used = None
                            if form_mode != 'skip' and not ver_tuple:
                                cand_srcs = sorted({s for s, _, _ in rows if s in explore_sources})
                                if cand_srcs and all(sup_cur.get(s, 0) == 0 for s in cand_srcs):
                                    s_exp = cand_srcs[0]
                                    explore_used = dict(
                                        mode=explore_sources[s_exp]['mode'],
                                        prob=str(explore_sources[s_exp]['prob']),
                                        sources=cand_srcs,
                                    )
                                elif any(explore_sources[s]['mode'] == 'bias_probe' for s in cand_srcs):
                                    bp = next(explore_sources[s] for s in cand_srcs if explore_sources[s]['mode'] == 'bias_probe')
                                    explore_used = dict(mode='bias_probe', prob=str(bp['prob']), sources=cand_srcs)
                            if not ver_tuple:
                                branch_policy = dict(
                                    mode='deterministic',
                                    chosen_idx=int(menu_idx),
                                    work_reserve=work_by_idx[str(menu_idx)],
                                )
                            else:
                                branch_policy = dict(
                                    mode='verified_branches',
                                    by_scores=by_scores_policy,
                                    future_bonus_by_idx={k: str(v) for k, v in future_bonus_acc.items()},
                                )
                            best_plan = dict(
                                rank=cand_score,
                                total_value=str(total_q),
                                current_value=str(branch_q_sum),
                                other_surplus=str(coupled_other_val),
                                irrev_cash=str(branch_irrev_sum),
                                kept_others=kept_others,
                                dropped_others=dropped_others,
                                kept_cur_sources=[e[0] for e in sub_cur],
                                verify_sources=[x[0] for x in ver_tuple],
                                form_choice=form_mode,
                                work_reserve=work_by_idx[str(menu_idx)],
                                avail_idx=avail_idx,
                                work_by_idx=work_by_idx,
                                branch_actions=branch_actions,
                                branch_policy=branch_policy,
                                plan_need=plan_need,
                                affordable_cutoff=room_final,
                                chosen_program=rep_p_br,
                                predicted_program=rep_p_br,
                                explore=explore_used,
                                pruned_forms=pruned_forms,
                                reason=form_mode,
                            )
                        else:
                            prune_counts['upper_bound'] += 1
    except BudgetExhausted:
        if best_plan is None:
            raise
        truncated_mid_search = True
        prune_counts['budget_unexplored'] += max(1, total_combo_est - explored_combos)

    if best_plan is None:
        method_res = dict(
            action='budget_fallback', keep_org=None, new_payload=None, verified=None,
            rent=0, birth=0, cash_outlay=0, res_value=F(0),
        )
        best_plan = dict(
            rank=(F(0), F(0), -p0_idx, 0),
            total_value='0',
            current_value='0',
            other_surplus='0',
            irrev_cash='0',
            kept_others=[],
            dropped_others=[],
            kept_cur_sources=[],
            verify_sources=[],
            form_choice='skip',
            work_reserve=0,
            avail_idx=[p0_idx],
            work_by_idx={str(p0_idx): 0},
            branch_actions=[['1', list(p0_base.action()), p0_idx]],
            branch_policy=dict(mode='deterministic', chosen_idx=p0_idx, work_reserve=0),
            plan_need=int(p0_base.need),
            affordable_cutoff=max(0, int(wallet - comparison)),
            chosen_program=p0_base,
            predicted_program=p0_base,
            explore=None,
            pruned_forms=pruned_forms,
            reason='no_candidate',
        )

    best_plan['prune_counts'] = dict(prune_counts)
    best_plan['truncated_by_budget'] = bool(truncated_mid_search or (budget_clocks < horizon))

    kept_orgs = []
    released_orgs = []
    kept_other_scopes = {d['scope'] for d in best_plan['kept_others']}
    for d in other_decisions:
        if d['scope'] in kept_other_scopes:
            kept_orgs.extend(d['kept'])
            released_orgs.extend(d['released'])
        else:
            released_orgs.extend(d['kept'])
            released_orgs.extend(d['released'])
    kept_cur_set = set(best_plan['kept_cur_sources'])
    for s, o in sorted(orgs_cur.items()):
        if s in kept_cur_set:
            kept_orgs.append(o)
        else:
            released_orgs.append(o)

    return dict(
        method=method_res,
        kept_orgs=kept_orgs,
        released_orgs=released_orgs,
        other_decisions=[
            dict(scope=list(d['scope']), surplus=str(d['surplus']),
                 kept=[o.origin for o in d['kept']], released=[o.origin for o in d['released']],
                 reason=d['reason'], hit_kind=d.get('hit_kind'))
            for d in other_decisions
        ],
        new_surv_certs=new_surv_certs,
        surv_cert_hits=surv_cert_hits,
        horizon=int(horizon),
        max_visits=int(max_visits),
        budget_clocks=int(budget_clocks),
        truncated_by_budget=best_plan['truncated_by_budget'],
        scope_prob=str(p_match0),
        edit_prob=str(edit_prob),
        emp_support={src: sup_cur.get(src, 0) for src in alphabet_sources},
        emp_means={
            src: (
                [str(sum((w * _score_from_tuple(es, l) for w, es, _ in emp_cur[src]), F(0)))
                 for l in (N_BLOCK, 2 * N_BLOCK, 3 * N_BLOCK)]
                if emp_cur.get(src) else None
            )
            for src in alphabet_sources
        },
        **{k: v for k, v in best_plan.items() if k not in ('kept_others', 'dropped_others', 'truncated_by_budget')},
    )

