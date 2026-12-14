"""Finite public continuations on the existing paid file port.

A prior is over (source, next bytes at the public cursor), never the hidden
answer. One early contact, then a public reveal and one last 8-byte slot.
Credits are paired, clipped *after* summing over the entire declared use.
The box certificate protects the empirical decision, not its generalisation.
"""
from dataclasses import dataclass
from fractions import Fraction as F
import math

from .generative_closure import eval_tree, pull_tree
from .metered_material import N_BLOCK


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
