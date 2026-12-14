"""Finite public continuations on the existing paid file port.

A prior is over (source, next bytes at the public cursor), never the hidden
answer. One early contact, then a public reveal and one last 8-byte slot.
Credits are paired, clipped *after* summing over the entire declared use.
The box certificate protects the empirical decision, not its generalisation.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
import math

from .generative_closure import eval_tree, pull_tree
from .metered_material import N_BLOCK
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
        out = [st]
        if len(st) > 1:
            for e in st:
                out.append((e,))
        return list(dict.fromkeys(out))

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
        out = [st]
        if len(st) > 1:
            for e in st:
                out.append((e,))
        return list(dict.fromkeys(out))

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


def solve_renewal_cut(
    P, dim, shadow, tariff, menu, wallet, floor, comparison, price, reward, unit,
    current_proposal, current_direction, editable, rows, wide_permille,
    prior_model, goals, cut,
    active_cases, active_method_org, active_surv_certs,
    scope_counts, settled_samples, explore_spent, censor_streaks, public_seed_tag,
    *, use_method=True, revoke_after_use=False, allow_fold=True,
    horizon=RENEWAL_CLOCK_HORIZON, max_visits=RENEWAL_MAX_VISITS,
    recent_grant_headroom=None, meter,
):
    """Unified finite-horizon residual continuation solver at a proposal cut.

    Stage A contract: `wallet` is the guaranteed post-solver-fee cash lower bound
    (`wallet_now - escrow` when invoked from `_select_renewal`), `other_prefixes`
    always retains `0` (P0 baseline candidate), and every returned plan includes the
    full public conditional branch policy (`avail_idx`, `work_by_idx`, `branch_actions`)
    together with worst-case post-solve cash demand `plan_need <= wallet`.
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

    # Evaluate other scopes (sigma != sigma0) with exact subset residual value,
    # non-positive quotient pruning, and domain survival certificate caching.
    other_decisions = []
    new_surv_certs = {}
    surv_cert_hits = 0
    for sc in sorted(k for k in by_scope if k != sigma0):
        orgs_map = by_scope[sc]
        sources_sc = sorted(orgs_map)
        p_match_sc = _scope_prob(sc[0], sc[1])
        m_full, emp_sc, _sup_sc = _build_use_state_for_orgs(orgs_map, sc[0], sc[1], settled_samples, unit)

        # Prune 1: if ALL entries are quotients with all prefix scores <= price * P.EDIT, none can beat p0!
        all_quot = all(e[1] == 'quotient' for e in m_full)
        edit_thr = price * P.EDIT
        if all_quot and all(max(e[3]) <= edit_thr and max(e[4]) <= edit_thr for e in m_full):
            meter.spend(1, 'prune_nonpositive_quotient')
            other_decisions.append(dict(
                scope=sc, surplus=F(0), kept=(), released=list(orgs_map.values()),
                reason='prune_nonpositive_quotient', cert_hit=False,
            ))
            continue

        # Generate non-empty source subsets (2^|S|-1 <= 3).
        subsets = [m_full]
        if len(m_full) > 1:
            for e in m_full:
                subsets.append((e,))

        sc_key = pack(list(sc))
        sc_state_digest = digest(pack([
            [[e[0], e[1], e[2], list(map(str, e[3])), list(map(str, e[4])), e[5]] for e in m_full],
            sum(1 for x in settled_samples if x.get('proposal') == sc[0] and x.get('direction') == sc[1]),
            int(est_visit_wallet), int(comparison), str(price), int(revoke_after_use),
        ]))
        cert = active_surv_certs.get(sc_key) if (use_method and allow_fold) else None
        if (cert is not None and cert.get('state_digest') == sc_state_digest
                and cut < cert.get('valid_until_cut', -1)
                and budget_clocks >= cert.get('min_budget_clocks', horizon + 1)):
            meter.spend(1, 'verify_survival_cert')
            surv_cert_hits += 1
            kept_srcs = tuple(cert['kept_sources'])
            surplus_val = F(cert['surplus'])
            kept_orgs = [orgs_map[s] for s in kept_srcs if s in orgs_map]
            rel_orgs = [orgs_map[s] for s in sources_sc if s not in kept_srcs]
            if surplus_val > 0 and kept_orgs:
                new_surv_certs[sc_key] = cert
                other_decisions.append(dict(
                    scope=sc, surplus=surplus_val, kept=tuple(kept_orgs),
                    released=rel_orgs, reason='surv_cert_hit', cert_hit=True,
                ))
                continue

        best_surplus = F(0)
        best_sub = ()
        for sub in subsets:
            sub_val = scope_residual_value(
                sub, max(0, horizon - 1), max_visits, p_match_sc, pred_rows, pred_visit_menu,
                pred_wide, price, comparison, est_visit_wallet, emp_sc,
                max(0, budget_clocks - 1), meter, revoke_after_use=revoke_after_use,
                allow_fold=allow_fold, memo=dp_memo,
            )
            net_sub = -F(len(sub)) + sub_val
            if net_sub > best_surplus:
                best_surplus = net_sub
                best_sub = sub
        kept_srcs = tuple(e[0] for e in best_sub)
        kept_orgs = tuple(orgs_map[s] for s in kept_srcs)
        rel_orgs = [orgs_map[s] for s in sources_sc if s not in kept_srcs]
        if best_surplus > 0 and kept_orgs and use_method and allow_fold:
            new_surv_certs[sc_key] = dict(
                state_digest=sc_state_digest,
                valid_until_cut=int(cut) + 4,
                min_budget_clocks=int(horizon),
                kept_sources=list(kept_srcs),
                surplus=str(best_surplus),
            )
        other_decisions.append(dict(
            scope=sc, surplus=best_surplus if kept_orgs else F(0), kept=kept_orgs,
            released=rel_orgs, reason='solved' if kept_orgs else 'nonviable_released',
            cert_hit=False,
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

    # Current-scope subsets M_keep <= m_cur_full (always including () empty baseline).
    cur_subsets = [()]
    for e in m_cur_full:
        cur_subsets.append((e,))
    if len(m_cur_full) > 1:
        cur_subsets.append(m_cur_full)

    # Evaluate different budget allocations for retaining other scopes (highest surplus first),
    # guaranteeing that keeping low-surplus other orgs can NEVER blindly squeeze out high-value current actions!
    positive_others = sorted((d for d in other_decisions if d['kept']), key=lambda d: d['surplus'], reverse=True)
    # Consider keeping all positive others vs prefix slices down to 0 so tight budgets drop least-surplus others cleanly.
    other_prefixes = [len(positive_others)]
    if len(positive_others) > 0:
        # Test dropping lowest-surplus others whenever current menu has higher-need options blocked by rent,
        # and ALWAYS include prefix 0 so the zero-organization P0 baseline candidate is evaluated.
        max_menu_need = max(p.need for p in menu)
        other_rent_total = sum(len(d['kept']) for d in positive_others)
        if avail_after_method - other_rent_total < max_menu_need:
            other_prefixes = list(range(len(positive_others), -1, -1))
        elif 0 not in other_prefixes:
            other_prefixes.append(0)

    p_match0 = _scope_prob(current_proposal, current_direction)
    total_w = sum(r[2] for r in rows)
    cap_weights = [(cap, prob) for cap, prob in ((1, F(1) - wide_frac), (3, wide_frac)) if prob > 0]
    est_now_work = lambda p: max(((w + unit - 1) // unit for _, _, w in p.suffixes), default=0)

    # Helper to compute residual value of a new birth (later vs now) on goal completion.
    birth_tail_cache = {}
    surv_tail_cache = {}
    def _birth_tail_val(form_mode, s_rev, n_rev, est_fee):
        ck = (form_mode, s_rev, n_rev, est_fee)
        if ck in birth_tail_cache:
            return birth_tail_cache[ck]
        if not editable or s_rev not in alphabet_sources:
            birth_tail_cache[ck] = F(0)
            return F(0)
        # Choose distribution: settled empirical if available, else cold/bias explore probe if allowed!
        if sup_cur.get(s_rev, 0) > 0:
            dist_s = emp_cur[s_rev]
        elif s_rev in explore_sources:
            dist_s = explore_sources[s_rev]['dist']
        else:
            birth_tail_cache[ck] = F(0)
            return F(0)
        if form_mode == 'later':
            rec_state = ((s_rev, 'recipe', int(n_rev), (), (), int(est_fee)),)
            val = scope_residual_value(
                rec_state, max(0, horizon - 1), max_visits, p_match0, pred_rows, pred_visit_menu,
                pred_wide, price, comparison, est_visit_wallet, {s_rev: dist_s},
                max(0, budget_clocks - 1), meter, revoke_after_use=revoke_after_use,
                allow_fold=allow_fold, memo=dp_memo,
            )
            birth_tail_cache[ck] = val
            return val
        # 'now': averages residual value over verified quotient outcome realizations!
        exp_val = F(0)
        for prob_x, sc_tup, _sp in dist_s:
            cal_sc = _calibrated_scores_for_record(sc_tup, dist_s, sup_cur.get(s_rev, 0))
            rec_state = ((s_rev, 'quotient', int(n_rev), sc_tup, cal_sc, 0),)
            val_x = scope_residual_value(
                rec_state, max(0, horizon - 1), max_visits, p_match0, pred_rows, pred_visit_menu,
                pred_wide, price, comparison, est_visit_wallet, {s_rev: dist_s},
                max(0, budget_clocks - 1), meter, revoke_after_use=revoke_after_use,
                allow_fold=allow_fold, memo=dp_memo,
            )
            exp_val += prob_x * val_x
        birth_tail_cache[ck] = exp_val
        return exp_val

    best_plan = None
    pruned_forms = 0
    for pref_k in other_prefixes:
        kept_others = positive_others[:pref_k]
        dropped_others = positive_others[pref_k:]
        other_rent = sum(len(d['kept']) for d in kept_others)
        other_surplus_sum = sum((d['surplus'] for d in kept_others), F(0))
        room_after_others = avail_after_method - other_rent
        if room_after_others < min_need:
            continue

        for sub_cur in cur_subsets:
            cur_rent = len(sub_cur)
            room_cur = room_after_others - cur_rent
            if room_cur < min_need:
                continue
            feas_cur = [p for p in menu if p.need <= room_cur]
            if not feas_cur:
                continue
            p0_sub = max(feas_cur, key=lambda p: p.value({}))

            known_sub, cal_sub, recipes_sub = _known_and_cal_from_state(sub_cur, rows)
            # Consider verification policy on current clock if sub_cur holds any recipe.
            verify_choices = [()]
            if recipes_sub:
                unres_all = {
                    i: s_r for s_r, sp_r, _ in recipes_sub
                    for i, (s, n, _) in enumerate(rows) if s == s_r and n <= sp_r
                }
                _p_mid, is_com, cur_regret, _dirs = envelope(feas_cur, known_sub, unres_all)
                if not is_com:
                    # Only inspect affordable verify sources whose envelope regret exceeds fee.
                    aff_vers = []
                    for s_r, sp_r, vfee_r in recipes_sub:
                        need_v = vfee_r + comparison
                        if cur_regret > price * need_v and room_cur - need_v >= max(p.need for p in feas_cur):
                            aff_vers.append((s_r, sp_r, vfee_r))
                    if aff_vers:
                        verify_choices.append((aff_vers[0],))

            for ver_tuple in verify_choices:
                ver_fee = sum(x[2] + comparison for x in ver_tuple)
                room_action = room_cur - ver_fee
                feas_act = [p for p in menu if p.need <= room_action]
                if not feas_act:
                    continue

                # Build verification expectation if verifying a recipe now, else single branch.
                if not ver_tuple:
                    ver_branches = [(F(1), known_sub, cal_sub, sub_cur)]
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
                        ver_branches.append((prob_x, kn_x, cal_x, st_ver))

                # Evaluate each current action option across verification realizations -> average!
                # Precompute single upper bound for optimistic pruning of (later, now) on this menu.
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

                for form_mode in ('skip', 'later', 'now'):
                    if form_mode != 'skip' and not editable:
                        continue
                    form_rent = int(form_mode != 'skip')
                    room_final = room_action - form_rent
                    if room_final < min_need:
                        continue
                    # Optimistic pruning for later/now using coverage witness upper bound (|x| = 1).
                    if form_mode != 'skip':
                        opt_cand = [p for p in feas_act if p.suffixes and p.need <= room_final]
                        if not opt_cand or ub_wait_form * max_visits <= F(1):
                            pruned_forms += 1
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
                        continue

                    # Stage B: greedy per-branch `p_br` and additive `new_tail_val + surv_tail_val`
                    # remain untouched in Stage A and will be unified under joint Bellman in Stage B.
                    avail_idx = [menu.index(p) for p in avail_p]
                    work_by_idx = {
                        str(menu.index(p)): (int(est_now_work(p)) if form_mode == 'now' else 0)
                        for p in avail_p
                    }
                    plan_ver_cash = sum(int(x[2]) for x in ver_tuple)
                    max_action_plus_work = max(
                        int(p.need) + (int(est_now_work(p)) if form_mode == 'now' else 0)
                        for p in avail_p
                    )
                    plan_need = int(
                        method_cash + other_rent + cur_rent + form_rent + plan_ver_cash + max_action_plus_work
                    )
                    branch_q_sum = F(0)
                    branch_irrev_sum = F(0)
                    branch_actions = []
                    rep_p_br = None
                    rep_reason = form_mode
                    for prob_x, kn_br, cal_br, st_br in ver_branches:
                        p_br = max(avail_p, key=lambda p: p.value(kn_br))
                        branch_actions.append([str(prob_x), list(p_br.action()), int(menu.index(p_br))])
                        if rep_p_br is None:
                            rep_p_br = p_br
                        # Current-step net cash payoff relative to (other={}, cur={}, form=skip).
                        p0_ref = max(avail_p, key=lambda p: p.value({})) if form_mode == 'skip' else p0_sub
                        # True immediate value is relative to unconstrained empty baseline `max(feas_base, p.value({}))`
                        p0_base_val = p0_base if feasible_base else p_br
                        imm_br = (p_br.value(cal_br) - p0_base_val.value(cal_br)) / price - F(cur_rent + ver_fee + form_rent)
                        irrev_br = F(method_cash + other_rent + cur_rent + ver_fee + form_rent)

                        # Post-reveal continuation for surviving `st_br` + any new birth on completion!
                        future_br = F(0)
                        src_req, width_req, _ed = p_br.action()
                        by_src_br = {e[0]: e for e in st_br}
                        for cap, p_cap in cap_weights:
                            got = min(width_req, N_BLOCK * cap)
                            for s_rev, n_rev, w_rev in rows:
                                b_mass = p_cap * F(w_rev, total_w)
                                late = remaining((s_rev, n_rev), src_req, got)
                                comp_here = late is not None
                                if revoke_after_use:
                                    # All cached quotient sources read on this clock lose future calling rights.
                                    read_srcs_br = {e[0] for e in st_br if e[1] == 'quotient'}
                                    kept_after = {s: by_src_br[s] for s in by_src_br if s not in read_srcs_br}
                                else:
                                    kept_after = {
                                        s: by_src_br[s] for s in by_src_br
                                        if not (comp_here and s == s_rev)
                                    }
                                new_replay_cost = F(0)
                                new_tail_val = F(0)
                                if comp_here and form_mode != 'skip':
                                    est_rfee = (2 * n_rev + int(bool(width_req)) + int(bool(late)) + unit - 1) // unit
                                    if form_mode == 'now':
                                        new_replay_cost = F(est_rfee)
                                    # Build state combining surviving non-s_rev entries + new s_rev entry.
                                    new_tail_val = _birth_tail_val(form_mode, s_rev, n_rev, est_rfee)
                                    irrev_br += b_mass * new_replay_cost
                                # Residual value of any surviving OTHER-source org inside sigma0:
                                surv_state = tuple(kept_after[s] for s in sorted(kept_after) if not (comp_here and form_mode != 'skip' and s == s_rev))
                                surv_k = max(0, max_visits - int(bool(st_br)))
                                if surv_state and surv_k > 0:
                                    s_key = (surv_state, surv_k)
                                    if s_key not in surv_tail_cache:
                                        surv_tail_cache[s_key] = scope_residual_value(
                                            surv_state, max(0, horizon - 1), surv_k,
                                            p_match0, pred_rows, pred_visit_menu, pred_wide, price, comparison,
                                            est_visit_wallet, emp_cur, max(0, budget_clocks - 1), meter,
                                            revoke_after_use=revoke_after_use, allow_fold=allow_fold, memo=dp_memo,
                                        )
                                    surv_tail_val = surv_tail_cache[s_key]
                                else:
                                    surv_tail_val = F(0)
                                future_br += b_mass * (new_tail_val - new_replay_cost + surv_tail_val)
                        branch_q_sum += prob_x * (imm_br + future_br)
                        branch_irrev_sum += prob_x * irrev_br

                    if rep_p_br is None:
                        continue

                    total_q = other_surplus_sum + branch_q_sum
                    menu_idx = menu.index(rep_p_br)
                    form_prio = ('skip', 'later', 'now').index(form_mode)
                    # Tie-break: higher value -> lower irreversible immediate expenditure -> earlier public order.
                    cand_score = (total_q, -branch_irrev_sum, -menu_idx, -form_prio)
                    if best_plan is None or cand_score > best_plan['rank']:
                        explore_used = None
                        if form_mode != 'skip' and not ver_tuple:
                            # Identify if formation relied on cold/bias exploration probe on candidate sources.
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
                        best_plan = dict(
                            rank=cand_score,
                            total_value=str(total_q),
                            current_value=str(branch_q_sum),
                            other_surplus=str(other_surplus_sum),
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
                            plan_need=plan_need,
                            affordable_cutoff=room_final,
                            chosen_program=rep_p_br,
                            predicted_program=rep_p_br,
                            explore=explore_used,
                            pruned_forms=pruned_forms,
                            reason=rep_reason,
                        )

    if best_plan is None:
        # Fallback to funded baseline P0 without keeping method/use orgs when method outlay leaves zero room.
        p0_idx = menu.index(p0_base)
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
            plan_need=int(p0_base.need),
            affordable_cutoff=max(0, int(wallet - comparison)),
            chosen_program=p0_base,
            predicted_program=p0_base,
            explore=None,
            pruned_forms=pruned_forms,
            reason='no_candidate',
        )
    # Collect complete list of kept/released `use_case` organizations across all scopes.
    kept_orgs = []
    released_orgs = []
    for d in other_decisions:
        if d in best_plan['kept_others']:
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
                 reason=d['reason'])
            for d in other_decisions
        ],
        new_surv_certs=new_surv_certs,
        surv_cert_hits=surv_cert_hits,
        horizon=int(horizon),
        max_visits=int(max_visits),
        budget_clocks=int(budget_clocks),
        truncated_by_budget=bool(budget_clocks < horizon),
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
        **{k: v for k, v in best_plan.items() if k not in ('kept_others', 'dropped_others')},
    )

