"""Finite public continuations on the existing paid file port.

A prior is over (source, next bytes at the public cursor), never the hidden
answer. One early contact, then a public reveal and one last 8-byte slot.
Credits are paired, clipped *after* summing over the entire declared use.
The box certificate protects the empirical decision, not its generalisation.
"""
from dataclasses import dataclass, field
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product as cart_product
import math

from .generative_closure import eval_tree, pull_tree, project_public_word
from .continuation import contract_expected
from .metered_material import N_BLOCK
from .strict_budget_partition import BudgetExhausted, ComputeMeter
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


def contact_outcome(source, width, delivered, goal_source, goal_length, *, effect_prefix=False):
    """One physical public successor geometry, independent of its reader.

    This is also used for an actual delivery outside the forecast support.
    No hidden byte, score, or birth valuation enters the result.
    """
    if not 0 <= delivered <= width:
        raise ValueError('delivery outside requested width')
    late = remaining((goal_source, goal_length), source, delivered)
    # Only the terminal excess is dead. An intervening different source
    # still changes the state from which the goal is subsequently read.
    used = min(delivered,goal_length) if effect_prefix and source==goal_source else delivered
    work = (2*(used+late)+int(bool(width))+int(bool(late))
            if late is not None else 0)
    return late, work


def public_delivery_marks(width, wide):
    """Quotient equal public replies before constructing any successor."""
    marks = {}
    for cap, mass in ((1, 1-wide), (3, wide)):
        if mass:
            got = min(width, N_BLOCK*cap)
            marks[got] = marks.get(got, F(0)) + mass
    return tuple(marks.items())


def contact_successor_geometry(rows, source, width, wide, *, effect_prefix=False):
    """Ephemeral projection of a public word: (reply, mass, goal branches).

    Each goal branch carries the original goal index, late width (None
    if unreachable), and actual replay work. The same geometry is
    consumed by the candidate generator and its execution signature.
    """
    return tuple((got, mass, tuple(
        (i, *contact_outcome(source, width, got, s, n, effect_prefix=effect_prefix))
        for i,(s,n,_) in enumerate(rows)))
        for got,mass in public_delivery_marks(width,wide))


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
    # Not a new resident artifact or semantic identity. This is the
    # already generated public reply geometry of this candidate word.
    geometry: tuple = field(default=(), compare=False, repr=False)
    # None for future/legacy quotes: full tariff. A real current receipt
    # may already have a known refund, but never a speculative grant.
    receipt_debit: int | None = None
    effect_prefix: bool = False
    # Local predictions have no observation rights. Never carry them into
    # the next visit, the cold P0 contract, or a proof of empirical support.
    exposure_prior: tuple = field(default=(),compare=False,repr=False)

    def current_value(self, scores):
        return self.value(scores) + sum(self.effects[i]*v for i,v in self.exposure_prior
                                        if i not in scores)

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


def public_programs(P, rows, wide, dimension, editable, price, reward, floor, *, word_sink=None, receipt_debit=None, effect_prefix=False):
    """Compute b(Lv) once per early request. Later actions depend only on public marks.

    Width 0 waits. The late slot completes a reachable goal if possible.
    A full slot is profitable even at the bottom of the signed loss box.
    Fees assume one serial ticket, a trace-bearing medium and no other writer.
    """
    if receipt_debit is not None and not 0 <= receipt_debit <= P.EDIT:
        raise ValueError('invalid receipt edit debit')
    debit_edit=P.EDIT if receipt_debit is None else int(receipt_debit)
    # The same local edit terms as a complete ordinary receipt. Future
    # quotes use zero refund; current quotes use only the confirmed one.
    edit_terms=native_edit_terms(ReceiptSettlement(P.EDIT-debit_edit,P.EDIT,bool(editable)))
    from ..v_gob.requirements import Stock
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
        geometry = contact_successor_geometry(rows, src, width, wide, effect_prefix=effect_prefix)
        edges, suffixes = [], []
        coverage = [F(0)] * len(rows)
        for got, prob, branches in geometry:
            guard, debit = fees(width, got)
            reveals = []
            for i, late, work in branches:
                w = rows[i][2]
                success = late is not None
                if success:
                    mass = prob * F(w, total)
                    coverage[i] += mass
                    suffixes.append((i, mass, work))
                g, d = fees(late or 0, late or 0)
                reveals.append([i, F(w, total), reward*success - price*d, floor+g, d, None])
            edges.append([got, prob, -price*debit, floor+guard, debit, ['reveal', reveals]])
        raw_mask = tuple(
            sum((1 << k) for k, cap in enumerate(active_caps)
                if contact_outcome(src, width, min(width, N_BLOCK*cap), s, n)[0] is not None)
            for s, n, _ in rows
        )
        tree = ['prepare', edges]
        base, need = project_public_word(tree, floor)
        for term in edit_terms:
            # Contract the shared edit generator against the already
            # evaluated public contact word. Its full conditional tree is
            # retained for word_sink; no repeated traversal is required.
            edit=int(term.name=='apply')
            demand=Stock(0,need)
            for step in reversed(term.steps):
                demand=step.pull(demand)
            word_need=demand.cash
            word_value=base+price*term.utility
            if edit:
                # The guard includes the common floor already present
                # in the contact demand. The physical prefix is shared.
                edge=['settle',F(1),price*term.utility,floor+debit_edit,debit_edit,tree]
                word=['edit',[edge]]
            else:
                word=tree
            programs.append(Program(src, width, bool(edit), word_need,
                                    word_value, tuple(p*edit for p in coverage),
                                    tuple(suffixes), raw_mask if edit else (0,)*len(rows), geometry,
                                    receipt_debit if edit else None,effect_prefix))
            if word_sink is not None:
                word_sink.append(word)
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
    """Public contract & structural menu signature protecting a compiled coverage witness.

    For native public_programs, a common floor translates every cash need
    by the same amount. It is not a tariff or a mask dependency. The
    existing need_slack/ceiling_slack guards check the actual relative budget.
    Callers keep the absolute floor for admission, not this proof identity.
    """
    signature = [
        list(tariff),
        int(dim),
        int(bool(shadow)),
        int(bool(editable)),
        [cap for cap, p in ((1, 1 - wide), (3, wide)) if p > 0],
        [[s, n] for s, n, _ in rows],
        [[p.source, p.width, int(p.edit)] for p in menu],
    ]
    # A confirmed refund changes relative edit/hold cash needs, unlike
    # a shared floor translation. Old full-tariff proof keys remain valid
    # only for that same effective debit.
    debit=tuple(p.receipt_debit for p in menu if p.edit)
    if any(d is not None and d!=tariff[5] for d in debit):
        signature.append(['receipt_debit',list(debit)])
    return signature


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
COLD_PROBE_DIST = (
    (F(1, 2), (-COLD_PROBE_SCALE,) * 3, 24),
    (F(1, 2), (COLD_PROBE_SCALE,) * 3, 24),
)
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


def read_label(program, x, meter):
    """Run a finite read program. Only the visited branch buys a read."""
    path = ''
    while path in program:
        meter.spend(1, 'condition_read')
        i, bit = program[path]
        if not (0 <= i < len(x) and 0 <= bit < 63):
            raise ValueError('invalid inherited projection')
        path += str((x[i] >> bit) & 1)
    return path


def refine_read_program(samples, prior, meter, *, freeze=False, labels=None):
    """A paid read program is also a generator of residual subproblems.

    Apply the old quotient, then cover only opposing pairs still in the
    same fibre. The result has exactly the input language. A tie is not a
    counterexample. Never split identical observables by ticket identity.
    """
    from ..v_gob.condition_discovery import least
    if not samples or len({o for o, _, _ in samples}) != len(samples):
        raise ValueError('expected independent origins')
    width = len(samples[0][1])
    if any(len(x) != width or any(v < 0 or v >= 2**63 for v in x)
           for _, x, _ in samples):
        raise ValueError('invalid public fields')
    program = dict(prior)
    groups = {}
    for sample in samples:
        leaf = read_label(program, sample[1], meter)
        groups.setdefault(leaf, []).append(sample)
        if labels is not None:
            labels[sample[0]] = leaf
    witnesses = []
    for path, group in groups.items():
        clashes = set()
        for j, (o,x,u) in enumerate(group):
            for other,y,v in group[:j]:
                meter.spend(1, 'condition_pair')
                if not ((u < 0 < v) or (v < 0 < u)):
                    continue
                witnesses.append([o,other])
                if freeze:
                    continue
                delta = tuple(a^b for a,b in zip(x,y,strict=True))
                meter.spend(sum(z.bit_count() for z in delta), 'condition_expose')
                clashes.add(tuple((i,b) for i,z in enumerate(delta)
                                  for b in range(z.bit_length()) if z & (1<<b)))
        if not clashes or () in clashes:
            continue
        # Compile a local transversal to conditional branch instructions.
        # Stop extending a child as soon as its outcomes agree.
        frontier = {path: group}
        for i,bit in least(clashes, meter=meter):
            children = {}
            for label, members in frontier.items():
                if not min(r[2] for r in members) < 0 < max(r[2] for r in members):
                    continue
                meter.spend(len(members), 'condition_partition')
                sides = {}
                for r in members:
                    sides.setdefault(str((r[1][i] >> bit) & 1), []).append(r)
                if len(sides)>1:
                    program[label] = [i,bit]
                    children.update({label+k: v for k,v in sides.items()})
                    # The partition already computed these paths. Only the
                    # caller of this exact compilation may consume them.
                    if labels is not None:
                        for k, members_here in sides.items():
                            for origin, _, _ in members_here:
                                labels[origin] = label+k
            frontier = children
    return program, witnesses


def settled_edit_distribution(rows, cell, source):
    """Project paid edit observations onto the existing empirical contract.

    Input (edit origin, single gain, joint/ordinary attributed gain) is in
    descending settlement order, already restricted to the applicable cell.
    Bind the newest settled observation per actual edit origin, rather than
    treating repeated readers of one edit as independent edits. Selection
    probabilities are not observed here: unit empirical weights describe the
    sampled historical policy, not an unbiased intervention distribution.
    """
    latest = {}
    for origin, gain, attributed in rows:
        latest.setdefault(origin, (gain, attributed))
    samples = [dict(proposal=cell[:2], direction=cell[2], source=source,
                    origin=origin, scores=(str(gain), str(attributed)), span=1)
               for origin, (gain, attributed) in reversed(tuple(latest.items()))]
    return empirical_postuse_distribution(samples, cell[:2], cell[2], source)


def _birth_support(samples, proposal, direction, sources, editable, spent, streaks, seed,
                   *, open_support=False):
    """One forecast for pruning, planning and later recertification.

    Keep actual origins separate from the prior for one unseen origin.
    The prior has no reader, credit, or right to verify an existing recipe.
    """
    empirical, support, births, exploration = {}, {}, {}, {}
    for src in sources:
        dist,n = empirical_postuse_distribution(samples,proposal,direction,src)
        empirical[src],support[src] = dist,n
        if not editable:
            continue
        births[src] = dist
        if EXPLORE_BUDGET_CAP-int(spent)<2:
            continue
        if not n:
            births[src] = COLD_PROBE_DIST
            exploration[src] = dict(mode='cold_start',prob=F(1))
        elif open_support:
            # Posterior predictive with one prior unit. This is a forecast,
            # not a certificate that the next contact has the observed sign.
            births[src] = tuple((p*n/(n+1),sc,w) for p,sc,w in dist)+tuple(
                (p/(n+1),sc,w) for p,sc,w in COLD_PROBE_DIST)
            exploration[src] = dict(mode='open_support',prob=F(1))
        elif int(streaks.get(pack([proposal,direction,src]),0))>=BIAS_CENSOR_STREAK:
            draw = sha256(pack([seed,proposal,direction,src]).encode()).hexdigest()
            if int(draw[:8],16)%4==0:
                exploration[src] = dict(mode='bias_probe',prob=BIAS_PROBE_PROB)
    return empirical,support,births,exploration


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


def _aggregate_same_kernel_choices(entries, key_fn, allow_merge=True, meter=None):
    """GOB-12 temporary query-specific quotient over identical transition kernels.

    Historical inheritance (Level 3/4): `GOB-12/compact_plan.py:aggregate`.
    Groups choices/branches sharing an exact immutable transition & payoff kernel
    without erasing organization origins, evidence provenance, or future splits.
    """
    if not allow_merge:
        return [item[1] for item in entries], 0
    best_by_kernel = {}
    order = []
    merged_count = 0
    for rank_val, payload, k_sig in entries:
        if k_sig not in best_by_kernel:
            best_by_kernel[k_sig] = [rank_val, payload]
            order.append(k_sig)
        else:
            merged_count += 1
            if rank_val > best_by_kernel[k_sig][0]:
                best_by_kernel[k_sig] = [rank_val, payload]
    if meter is not None and merged_count > 0:
        meter.spend(1, 'kernel_merge_group')
    return [best_by_kernel[k][1] for k in order], merged_count


def _post_reveal_step(
    m_cur, act_prog, s_rev, n_rev, cap, *,
    revoke_after_use, form_mode='skip', birth_dist=(), birth_sup=0, unit=8,
    birth_calibrated=None,
):
    """Single canonical physical transition law across ALL evaluators (`cold`, `compiled`,
    `interval`, `online _post_terms`, and `evaluate_verified_branch_point`).

    Returns `(post_list, comp_here, formed_here)` where `post_list` holds
    `[(prob_branch, canon_post_state, rfee_now), ...]`.
    """
    src_req, width, _edit = act_prog.action()
    got = min(width, N_BLOCK * cap)
    late, work = contact_outcome(src_req, width, got, s_rev, n_rev, effect_prefix=act_prog.effect_prefix)
    comp_here = late is not None
    by_src = {e[0]: e for e in m_cur}
    if revoke_after_use:
        exposed_sources = {e[0] for e in m_cur if e[1] == 'quotient'}
        kept_map = {s: by_src[s] for s in by_src if s not in exposed_sources}
    else:
        kept_map = {s: by_src[s] for s in by_src if not (comp_here and s == s_rev)}
    if comp_here and form_mode == 'skip':
        kept_map.pop(s_rev, None)

    if not comp_here or form_mode == 'skip' or not birth_dist:
        surv_st = tuple(kept_map[s] for s in sorted(kept_map))
        return [(F(1), surv_st, 0)], comp_here, False

    rfee = (work + unit - 1) // unit
    if form_mode == 'later':
        k2 = dict(kept_map)
        k2[s_rev] = (s_rev, 'recipe', int(n_rev), (), (), int(rfee))
        return [(F(1), tuple(k2[s] for s in sorted(k2)), 0)], comp_here, True

    pl = []
    for sample_idx, (prob_s, sc_tup, _sp) in enumerate(birth_dist):
        cal_sc = (_calibrated_scores_for_record(sc_tup, birth_dist, birth_sup)
                  if birth_calibrated is None else birth_calibrated[sample_idx])
        k2 = dict(kept_map)
        k2[s_rev] = (s_rev, 'quotient', int(n_rev), sc_tup, cal_sc, 0)
        pl.append((prob_s, tuple(k2[s] for s in sorted(k2)), rfee))
    return pl, comp_here, True


def build_post_reveal_terms(
    m_cur, act_prog, rows, wide_frac, *,
    revoke_after_use, form_mode, birth_dist_fn, sup_map, emp_cur,
    max_visits, coupled_h_cur, unit, birth_material=None,
):
    """Compute exact joint post-reveal continuation terms `(terms, exp_now_fee)` using `_post_reveal_step`."""
    total_w = sum(r[2] for r in rows)
    cap_weights = [(cap, prob) for cap, prob in ((1, F(1) - wide_frac), (3, wide_frac)) if prob > 0]
    terms = {}
    exp_now_fee = F(0)
    dist_cache = {}
    cal_cache = {}
    for cap, p_cap in cap_weights:
        for s_rev, n_rev, w_rev in rows:
            b_mass = p_cap * F(w_rev, total_w)
            if form_mode == 'skip':
                dist_s = ()
            else:
                if s_rev not in dist_cache:
                    dist_cache[s_rev] = birth_dist_fn(s_rev)
                    # Consume only exact paid sample projections, never relaxed values.
                    material = (birth_material or {}).get(s_rev) if form_mode == 'now' else None
                    if material is not None:
                        old_dist, old_sup, calibrated = material[:3]
                        if old_dist == dist_cache[s_rev] and old_sup == sup_map.get(s_rev, 0):
                            cal_cache[s_rev] = calibrated
                dist_s = dist_cache[s_rev]
            post_list, comp_here, formed_here = _post_reveal_step(
                m_cur, act_prog, s_rev, n_rev, cap,
                revoke_after_use=revoke_after_use, form_mode=form_mode,
                birth_dist=dist_s, birth_sup=sup_map.get(s_rev, 0), unit=unit,
                birth_calibrated=cal_cache.get(s_rev),
            )
            if formed_here and form_mode == 'now':
                exp_now_fee += b_mass * sum((F(p_b) * F(rfee_b) for p_b, _st_b, rfee_b in post_list), F(0))
            surv_k = max_visits if (comp_here and form_mode != 'skip' and formed_here) else max(
                0, max_visits - int(bool(m_cur))
            )
            # The existing once residual evaluator has depth exactly one.
            # Do not distinguish larger visit limits for the same legal tail.
            if revoke_after_use:
                surv_k = min(1, surv_k)
            for p_post_b, joint_st, _rfee in post_list:
                if joint_st and surv_k > 0 and coupled_h_cur > 0:
                    key = (joint_st, coupled_h_cur, surv_k, s_rev if dist_s and not emp_cur.get(s_rev) else None)
                    terms[key] = terms.get(key, F(0)) + b_mass * p_post_b
    return terms, exp_now_fee


def _choice_first_gain(ch):
    """Exact first-visit gain; shared by the Bellman layer and its envelope."""
    if ch[0] == 'verify_branches':
        _, _src, base_g, branches = ch
        return base_g + sum(
            (px * max(im for im, _ in opts_x) for px, opts_x in branches),
            F(0),
        )
    return ch[1]


def _choice_with_continuation(ch, continuation):
    """Common one-edge Bellman contraction; continuation supplies a state value."""
    if ch[0] == 'verify_branches':
        _, _src, base_g, branches = ch
        return contract_expected(base_g, branches, lambda opts_x: max(
            contract_expected(im, ((p, post) for p, post in posts_x if p > 0), continuation)
            for im, posts_x in opts_x))
    _, gain, posts = ch
    return contract_expected(gain, ((p, post) for p, post in posts if p > 0), continuation)


def _visit_layers(options, rents, subsets, horizon, p, meter, *, compress,
                  state_meta=None, ub_params=None):
    """One recurrence for live and compiled scopes, in increasing visit depth."""
    zero = (F(0),) * horizon
    miss = 1 - p

    first = {}
    for s, choices in options.items():
        if compress:
            meter.spend(1, 'visit_first')
        else:
            meter.spend(horizon, 'step_wait_clock')
        # The envelope's first gain is exact, not a relaxed multi-visit bound.
        gain = (max(_choice_first_gain(ch) for ch in choices)
                if ub_params is None else ub_params[s][0])
        margin = p * gain - rents[s]
        if margin <= 0:
            first[s] = zero
        else:
            v = F(0)
            prefix = []
            for _ in range(horizon):
                v = margin + miss * v
                prefix.append(v)
            first[s] = tuple(prefix)

    changed = {s for s in first if first[s] != zero}
    if state_meta is not None:
        state_meta['changed_k1'] = set(changed)
        state_meta['closed'] = bool(compress and not changed)
        state_meta['next_dirty'] = 0 if state_meta['closed'] else len(options)
    yield first
    if compress and not changed:
        while True:
            yield first

    parents = {s: set() for s in options}
    if compress:
        for s, choices in options.items():
            meter.spend(1, 'visit_dependencies')
            if ub_params is not None:
                for u in ub_params[s][1]:
                    parents[u].add(s)
            else:
                for prob, after in _choice_posts_from_list(choices):
                    if prob > 0:
                        for u in subsets[after]:
                            parents[u].add(s)
    prev = first
    while True:
        dirty = ({s for u in changed for s in parents[u]} if compress else set(prev))
        if not dirty:
            if state_meta is not None:
                state_meta['closed'] = True
                state_meta['next_dirty'] = 0
            while True:
                yield prev
        nxt = dict(prev)
        changed = set()
        for s in options:
            if s not in dirty:
                continue
            if compress:
                meter.spend(1, 'visit_change')
            else:
                meter.spend(horizon, 'step_wait_clock')
            prefix = [first[s][0]]
            for h in range(horizon - 1):
                best = None
                for ch in options[s]:
                    val = _choice_with_continuation(
                        ch, lambda post: max((prev[u][h] for u in subsets[post]), default=F(0)))
                    if best is None or val > best:
                        best = val
                prefix.append(max(F(0), p * best - rents[s] + miss * prefix[-1]))
            nxt[s] = tuple(prefix)
            if nxt[s] != prev[s]:
                changed.add(s)
        prev = nxt
        if state_meta is not None:
            nxt_dirty = ({s for u in changed for s in parents[u]} if compress else set(prev))
            state_meta['closed'] = (len(nxt_dirty) == 0)
            state_meta['next_dirty'] = len(nxt_dirty)
        yield prev


def _choice_posts_from_list(choices):
    for ch in choices:
        if ch[0] == 'verify_branches':
            for _px, opts_x in ch[3]:
                for _im, posts_x in opts_x:
                    for prob, after in posts_x:
                        yield prob, after
        else:
            for prob, after in ch[2]:
                yield prob, after


def _choice_upper_bound_params(options, rents, subsets):
    """Extract state-level `(g_max_s, reach_u_s, r_s)` for sound finite-visit upper envelopes."""
    params = {}
    for s, choices in options.items():
        g_vals = []
        reach = set()
        for ch in choices:
            if ch[0] == 'verify_branches':
                _, _src, base_g, branches = ch
                g_vals.append(_choice_first_gain(ch))
                for _px, opts_x in branches:
                    for _im, posts_x in opts_x:
                        for prob, post in posts_x:
                            if prob > 0:
                                reach.update(subsets[post])
            else:
                g_vals.append(_choice_first_gain(ch))
                for prob, post in ch[2]:
                    if prob > 0:
                        reach.update(subsets[post])
        params[s] = (max(g_vals), tuple(reach), rents[s])
    return params


def _visit_upper_envelopes(layer_d, ub_params, horizon, p_match, d_cur, d_max, meter=None):
    """Compute sound Bellman upper envelope `U_k(s) >= D_{h, k}(s)` for `k in range(d_cur, d_max + 1)`
    using the finite-step upper operator `folded_wait_const(h, p, g_s + max_{u in reach(s)} U_{k-1}(u), r_s)`.
    Proven sound via `paid_continuation_stop` without touching `dp_memo` or expanding deeper DP layers.
    """
    miss = F(1) - p_match
    cur_u = {s: curve[-1] for s, curve in layer_d.items()}
    out = {int(d_cur): cur_u}
    for k in range(int(d_cur) + 1, int(d_max) + 1):
        if meter is not None:
            meter.spend(1, 'visit_upper_envelope')
        nxt_u = {}
        for s, (g_s, reach, r_s) in ub_params.items():
            tail_ub = max((cur_u[u] for u in reach if u in cur_u), default=F(0))
            eff_g = g_s + tail_ub
            if p_match <= 0 or p_match * eff_g <= r_s or horizon <= 0:
                nxt_u[s] = F(0)
            else:
                nxt_u[s] = ((F(1) - miss ** horizon) / p_match) * (p_match * eff_g - r_s)
        cur_u = nxt_u
        out[int(k)] = cur_u
    return out


def _advance_visit(layers, depth, values):
    while len(values) < depth:
        values.append(next(layers))
    return values[depth - 1]


def scope_residual_value(m_state, horizon, max_visits, p_match, visit_rows, visit_menu,
                         wide_frac, price, comparison, visit_wallet, emp_by_src, budget_clocks,
                         meter, *, revoke_after_use=False, allow_fold=True, memo=None,
                         allow_kernel_merge=True, return_bounds=False, max_bound_visits=None,
                         birth_zero_material=None):
    """Compute finite-horizon residual continuation value D_h(m_state) = Q_h(m_state) - Q_h(empty).

    Delegates transition compilation & Bellman recurrence directly to the unified
    `_compile_scope_structure` + `_eval_scope_lattice(..., mode='exact')` engine so
    cold, compiled, interval, and exact DP paths share one physical law.
    """
    eff_h = min(int(horizon), max(0, int(budget_clocks)))
    if not m_state or eff_h <= 0 or max_visits <= 0:
        return (F(0), {}) if return_bounds else F(0)
    depth = 1 if revoke_after_use else int(max_visits)

    # This consumer asks for the fixed root's value, not the best among
    # all subsets. At depth one no outgoing transition contributes to it.
    # Keep the full lattice for the unfolded oracle and repeat refinement.
    terminal = bool(revoke_after_use and allow_fold and
                    (max_bound_visits is None or int(max_bound_visits) <= 1)
                    and int(max_visits) == 1)

    def _named_bounds(layer_d, ub_params, state_tuples):
        bound_lim = max_visits if max_bound_visits is None else max(depth, int(max_bound_visits))
        converged = (
            all(all(x == 0 for x in curve) for curve in layer_d.values())
            and all(p_match * g_s <= r_s for g_s, _, r_s in ub_params.values())
        )
        if converged:
            raw_b = {
                int(k): {si: curve[-1] for si, curve in layer_d.items()}
                for k in range(depth, bound_lim + 1)
            }
        else:
            raw_b = _visit_upper_envelopes(layer_d, ub_params, eff_h, p_match, depth, bound_lim, meter=meter)
        return {
            int(k): {state_tuples[int(si)]: val for si, val in smap.items()}
            for k, smap in raw_b.items()
        }

    if memo is not None:
        m_key = (
            m_state, eff_h, p_match, int(visit_wallet), tuple(map(tuple, visit_rows)),
            tuple(visit_menu), wide_frac, price, comparison, tuple(sorted(emp_by_src.items())),
            bool(revoke_after_use), bool(allow_fold), bool(allow_kernel_merge),
        )
        # A terminal projection is not a full lattice for a different
        # diagnostic bound query. The existing transaction-local memo is
        # scoped to the actual computation, not expanded into a new cache.
        if terminal:
            m_key += ('terminal-root',)
        if m_key in memo:
            layers, values, ub_params, _state_meta, root_si, state_tuples, env_cache = memo[m_key]
            layer_d = _advance_visit(layers, depth, values)
            val_d = layer_d[root_si][-1]
            if not return_bounds:
                return val_d
            bound_lim = max_visits if max_bound_visits is None else max(depth, int(max_bound_visits))
            c_key = (int(depth), int(bound_lim))
            if c_key not in env_cache:
                if len(values) >= 2 and values[-1] == values[-2]:
                    env_cache[c_key] = {
                        int(k): {state_tuples[int(si)]: curve[-1] for si, curve in layer_d.items()}
                        for k in range(depth, bound_lim + 1)
                    }
                else:
                    env_cache[c_key] = _named_bounds(layer_d, ub_params, state_tuples)
            return val_d, env_cache[c_key]

    # The paid birth proof is another producer of the same fixed-root
    # terminal result. Consult the ordinary memo first; publish into it only
    # after the same first-visit charge succeeds. No independent result cache.
    if terminal and birth_zero_material is not None and any(
            p.need <= visit_wallet - comparison for p in visit_menu):
        material, support, edit_fee = birth_zero_material
        if _birth_terminal_zero(m_state, emp_by_src, support, visit_rows,
                                price, edit_fee, p_match, material):
            meter.spend(1, 'visit_first')
            val = F(0)
            bounds = {1: {m_state: val}}
            if memo is not None:
                layer = {0: (val,) * eff_h}
                meta = dict(changed_k1=set(), closed=True, next_dirty=0)
                # Only the terminal-root key can read this projection. There
                # is no higher-depth gain/reach contract in this result.
                memo[m_key] = (iter(()), [layer], {}, meta, 0, [m_state],
                               {(1, 1): bounds})
            return (val, bounds) if return_bounds else val

    goal_support = [[s, n] for s, n, _ in visit_rows]
    active_caps = [cap for cap, p_c in ((1, F(1) - F(wide_frac)), (3, F(wide_frac))) if p_c > 0]
    compiled, state_tuples = _compile_scope_structure(
        m_state, goal_support, active_caps, visit_menu, comparison, visit_wallet, emp_by_src,
        revoke_after_use=revoke_after_use, meter=None, return_states=True,
        terminal_root_only=terminal,
    )
    if compiled.get('empty') or not compiled.get('roots'):
        return (F(0), {}) if return_bounds else F(0)
    root_si = state_tuples.index(m_state)
    bundle = _eval_scope_lattice(
        compiled, visit_rows, visit_menu, wide_frac, price, comparison,
        mode='exact', eff_h=eff_h, max_visits=depth, p_match=p_match,
        revoke_after_use=revoke_after_use, allow_fold=allow_fold,
        allow_kernel_merge=allow_kernel_merge, meter=meter,
        return_dp_bundle=True, root_state_idx=root_si,
    )
    env_cache = {}
    if memo is not None:
        memo[m_key] = (
            bundle['layers'], bundle['values'], bundle['ub_params'],
            bundle['state_meta'], root_si, state_tuples, env_cache,
        )
    val_d = bundle['value']
    if not return_bounds:
        return val_d
    bound_lim = max_visits if max_bound_visits is None else max(depth, int(max_bound_visits))
    c_key = (int(depth), int(bound_lim))
    if len(bundle['values']) >= 2 and bundle['values'][-1] == bundle['values'][-2]:
        env_cache[c_key] = {
            int(k): {state_tuples[int(si)]: curve[-1] for si, curve in bundle['layer_d'].items()}
            for k in range(depth, bound_lim + 1)
        }
    else:
        env_cache[c_key] = _named_bounds(bundle['layer_d'], bundle['ub_params'], state_tuples)
    return val_d, env_cache[c_key]


def enumerate_public_renewal_dp(m_state, horizon, max_visits, p_match, visit_rows, visit_menu,
                                wide_frac, price, comparison, visit_wallet, emp_by_src,
                                *, revoke_after_use=False):
    """Construct an explicit finite Markov graph `(rows, labels)` via the unified
    `_compile_scope_structure` + `_build_exact_lattice_options` engine and compute
    exact finite-horizon Bellman values (`gamma=1`) as a folding equivalence oracle.
    """
    eff_h = int(horizon)
    if eff_h <= 0 or not m_state or max_visits <= 0:
        return [], [], F(0)
    goal_support = [[s, n] for s, n, _ in visit_rows]
    active_caps = [cap for cap, p_c in ((1, F(1) - F(wide_frac)), (3, F(wide_frac))) if p_c > 0]
    compiled, state_tuples = _compile_scope_structure(
        m_state, goal_support, active_caps, visit_menu, comparison, visit_wallet, emp_by_src,
        revoke_after_use=revoke_after_use, meter=None, return_states=True,
    )
    if compiled.get('empty') or not compiled.get('roots'):
        return [], [], F(0)
    canonical, _rents, _subsets = _build_exact_lattice_options(
        compiled, visit_rows, visit_menu, wide_frac, price, comparison,
        revoke_after_use=revoke_after_use, allow_kernel_merge=True, meter=None,
    )
    st_to_idx = {st: si for si, st in enumerate(state_tuples)}

    def _subsets(st):
        return _nonempty_subsets(st)

    def _with_empty(ps):
        lst = [(p_m, state_tuples[d_i]) for p_m, d_i in ps]
        rem = F(1) - sum((p_m for p_m, _ in lst), F(0))
        if rem > 0:
            lst.append((rem, ()))
        return lst

    def _opts_as_state_tuples(st):
        out = []
        for ch in canonical[st_to_idx[st]]:
            if ch[0] == 'verify_branches':
                _, src_r, base_g, brs = ch
                out.append((
                    'verify_branches', src_r, base_g,
                    tuple(
                        (px, tuple((im, _with_empty(ps)) for im, ps in opts_x))
                        for px, opts_x in brs
                    ),
                ))
            else:
                lbl, gain, ps = ch
                out.append((lbl, gain, _with_empty(ps)))
        return out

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
            opts = _opts_as_state_tuples(st)
            flat_opts = []
            for ch in opts:
                if ch[0] == 'verify_branches':
                    _, src_r, base_g, branches = ch
                    # Expand finite branch policies when tractable; otherwise keep non-myopic branch union.
                    total_prod = 1
                    for _px, opts_x in branches:
                        total_prod *= max(1, len(opts_x))
                    if total_prod <= 64:
                        for c_pos, combo in enumerate(cart_product(*[opts_x for _px, opts_x in branches])):
                            agg_g = base_g + sum(px * im for (px, _), (im, _) in zip(branches, combo))
                            agg_p = {}
                            for (px, _), (_, posts_x) in zip(branches, combo):
                                for p_post, st_post in posts_x:
                                    agg_p[st_post] = agg_p.get(st_post, F(0)) + px * p_post
                            flat_opts.append((f'verify:{src_r}:c{c_pos}', agg_g, [(p, s) for s, p in agg_p.items() if p > 0]))
                    else:
                        # Factored conservative Stage-2 representation when branch cardinality > 64.
                        flat_opts.append(ch)
                else:
                    flat_opts.append(ch)
            for ch in flat_opts:
                if ch[0] == 'verify_branches':
                    continue
                lbl, imm, posts = ch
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
            # If any large verify_branches option could not be flattened into `row`, fall back on factored update tag.
            large_ver = [ch for ch in flat_opts if ch[0] == 'verify_branches']
            if large_ver:
                for ch in large_ver:
                    _, _src_r, _bg, brs = ch
                    for _px, opts_x in brs:
                        for _im, posts_x in opts_x:
                            for p_post, st_post in posts_x:
                                if st_post and k > 1:
                                    for sub in _subsets(st_post):
                                        nxt = (sub, k - 1)
                                        if nxt not in ids:
                                            ids[nxt] = len(states)
                                            states.append(nxt)
                row['_factored_verify'] = tuple(large_ver)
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
                if act == '_factored_verify':
                    cr = F(len(st))
                    for _, _src_r, base_g, branches in es:
                        exp_v = base_g
                        for px, opts_x in branches:
                            best_x = None
                            for im, posts_x in opts_x:
                                tail_x = F(0)
                                for p_post, st_post in posts_x:
                                    if st_post and k > 1:
                                        tail_x += p_post * max(v_cur[ids[(sub, k - 1)]] for sub in _subsets(st_post))
                                if best_x is None or (im + tail_x) > best_x:
                                    best_x = im + tail_x
                            exp_v += px * best_x
                        q_val = max(F(0), q_miss * (-cr + v_cur[i]) + p_match * (-cr + exp_v))
                        if q_val > best_q:
                            best_q = q_val
                    continue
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


def native_single_birth_upper(rows, pred_rows, feasible, p0, birth_inputs,
                              p_match, horizon, price, edit_fee, unit, meter, *, stop_at=None,
                              birth_material=None):
    """Paid first-use upper bound on producing a continuation from an empty case set.

    Preconditions: native paired hold/edit public_programs; no retained cases
    or useful method-only continuation; one future visit. The two formation
    modes share the actual public completion kernel p.suffixes.
    The hold counterpart of any feasible edited program costs EDIT less and
    has the same public base payoff, without score effects. Thus improvement
    over the best feasible baseline is at most positive exposure minus EDIT,
    even when verification has reduced the available menu.
    A verified newborn uses calibrated scores; a recipe uses raw scores and
    pays its actual suffix replay fee *before* its expected best response.
    The nonnegative stationary first-visit value is folded only after these
    respective conditional expectations, not after an optimistic max sample.
    No future receipt, hidden outcome, or new evidence is consulted.
    When the only consumer is an economic-stop certificate, return None
    once a partial maximum already reaches stop_at. This is failure to
    prove the required bound, NOT a value or an upper bound on the full menu.
    """
    if horizon <= 0 or p_match <= 0:
        return F(0)
    denom = sum(w for _, _, w in pred_rows)
    geom = (F(1) - (F(1)-p_match)**int(horizon)) / p_match
    def wait(gain):
        return geom * max(F(0), p_match * gain - 1)
    # V20.8 semantic prefix sharing: one paid sample scan of a source
    # emits ALL legal prefix gains. Calibrate only once per sample, and
    # reuse the current predicted demand prefix in both formation modes.
    born = {}
    by_src = {}
    for i,(src,span,_) in enumerate(rows):
        by_src.setdefault(src,[]).append((span,i))
    for src,targets in by_src.items():
        dist,sup=birth_inputs.get(src,((),0))
        if not dist:
            continue
        targets.sort()
        exposure=sorted((n,F(w,denom)) for s,n,w in pred_rows if s==src)
        for _span,i in targets:
            born[i]=(F(0),F(0))
        calibrated = []
        sample_gain_upper = {}
        for prob,scores,_sp in dist:
            meter.spend(1,'birth_upper_sample')
            cal=_calibrated_scores_for_record(scores,dist,sup)
            if birth_material is not None:
                calibrated.append(cal)
            j=0
            acc_cal,acc_raw=F(0),F(0)
            for span,i in targets:
                while j<len(exposure) and exposure[j][0]<=span:
                    n,w=exposure[j]
                    acc_cal+=w*max(F(0),_score_from_tuple(cal,n))
                    acc_raw+=w*max(F(0),_score_from_tuple(scores,n))
                    j+=1
                g_cal=max(F(0),acc_cal/price-edit_fee)
                g_raw=max(F(0),acc_raw/price-edit_fee)
                if birth_material is not None:
                    sample_gain_upper[(span, scores, cal)] = g_cal
                now,raw=born[i]
                born[i]=(now+prob*wait(g_cal), raw+prob*g_raw)
        if birth_material is not None:
            # Publish only complete source projections, even if the bound fails.
            birth_material[src] = (
                dist, sup, tuple(calibrated), sample_gain_upper,
                {span: born[i][1] for span,i in targets},
                (tuple(map(tuple,pred_rows)), F(price), F(edit_fee)),
            )
    if not born:
        return F(0)
    best=F(0)
    # The existing incumbent is a legal producer candidate. If its
    # relaxed gain alone defeats the requested stop proof, further bound
    # work has no value for this consumer. Do not discard P0 or P1.
    candidates=[p for p in feasible if not p.edit]
    if p0 in candidates:
        candidates=[p0]+[p for p in candidates if p!=p0]
    for p in candidates:
        meter.spend(1,'birth_upper_program')
        immediate=(p.base-p0.base)/price
        now,later=F(0),F(0)
        for i,mass,work in p.suffixes:
            if i not in born:
                continue
            fee=(work+unit-1)//unit
            v,g=born[i]
            now += mass*(v-fee)
            later += mass*wait(max(F(0),g-fee))
        best=max(best,immediate+max(now,later)-1)
        if stop_at is not None and best>=stop_at:
            return None
    return best


def _birth_terminal_zero(joint, dist, sup, pred_rows, price, edit_fee, p_match, material):
    """Read an exact zero from the paid relaxed birth projection, or decline.

    Caller must use the same native paired hold/edit menu, a nonempty feasible
    baseline, and the fixed singleton root at visit depth one. No positive
    value is substituted for an exact Bellman result. A hold counterpart is
    affordable whenever its edit is, including after paying a recipe fee.
    """
    if len(joint) != 1:
        return False
    src, kind, span, scores, cal, fee = joint[0]
    item = material.get(src)
    if item is None:
        return False
    old_dist, old_sup, _, cal_bounds, raw_bounds, signature = item
    if (old_dist != dist.get(src, ()) or old_sup != sup.get(src, 0)
            or signature != (tuple(map(tuple, pred_rows)), F(price), F(edit_fee))):
        return False
    if kind == 'quotient':
        gain = cal_bounds.get((span, scores, cal))
    elif kind == 'recipe' and fee >= 0 and span in raw_bounds:
        gain = max(F(0), raw_bounds[span] - fee)
    else:
        return False
    # D_h = 0 for every h if the one-visit gain cannot pay stationary rent.
    return gain is not None and p_match * gain <= 1


def native_exposure_direct_dominates(rows, unit):
    """Same public_programs support: one vector scan versus a rented proof.

    A native menu has at most 1+sum(max_span/N_BLOCK) editable programs.
    A hit must pay lookup, one check per source, at least one exposure
    per goal, and one cash rent. Across every starting meter residue,
    ceil((m+E)/u)-ceil((m+L)/u) <= ceil((E-L)/u).
    A newly compiled witness costs at least one complete menu scan + birth.
    Only applies to the scalar exposure consumer in solve_renewal_cut, not
    coverage witnesses used by other consumers or arbitrary synthetic menus.
    """
    spans = {}
    for src, n, _ in rows:
        spans[src] = max(spans.get(src, 0), n)
    emax = 1 + sum(n // N_BLOCK for n in spans.values())
    hit_min = 1 + len(spans) + len(rows)
    return emax <= hit_min + unit


def direct_exposure_max(programs, rows, price, edit_fee, meter):
    """Exact common scalar, with one charged full effects-vector scan per program.

    distribution() canonicalizes rows by (source,length), so each prefix
    is emitted exactly once. The original per-goal filtered full scans
    are unnecessary. Works even for signed effects at canonical support.
    """
    best = F(0)
    for p in programs:
        if not p.edit:
            continue
        meter.spend(1, 'direct_exposure_vector')
        src0 = None
        accum = F(0)
        for (src, _n, _w), e in zip(rows, p.effects, strict=True):
            if src != src0:
                accum = F(0)
                src0 = src
            accum += e
            best = max(best, (accum - price * edit_fee) / price)
    return best


def _eval_method_witness(
    menu, feasible, rows, floor, affordable_cutoff, tariff, dim, shadow, wide_frac,
    edit_prob, active_method_org, budget_clocks, horizon, unit, meter,
    *, use_method=True, allow_fold=True, editable=True,
):
    """Evaluate keeping, compiling, or dropping the coverage witness under the SAME
    finite-horizon residual solver `folded_wait_value` over `horizon - 1` clocks.
    """
    if not use_method or not allow_fold:
        return dict(action='direct', keep_org=None, new_payload=None, verified=None,
                    rent=0, birth=0, cash_outlay=0, res_value=F(0))
    if active_method_org is None and not editable:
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


@dataclass(frozen=True)
class NativeAction:
    """A paid word and public (mass, next menu) replies, in cash units."""
    name: str
    steps: tuple = ()
    utility: F = F(0)
    replies: tuple = ()


def compose_native_word(name, *words):
    """Sequential composition in the existing NativeAction carrier.

    A suffix follows every public branch, not just the representative
    branch. Utilities and debits occur exactly where the operands put
    them. Empty composition is the identity. No new semantic or
    persistent object is introduced.
    """
    def then(left,right,label):
        if not left.replies:
            return NativeAction(label,left.steps+right.steps,
                                left.utility+right.utility,right.replies)
        return NativeAction(label,left.steps,left.utility,tuple(
            (mass,tuple(then(child,right,child.name) for child in choices))
            for mass,choices in left.replies))
    result=NativeAction(name)
    for word in words:
        result=then(result,word,name)
    return result


def native_word_space(factors, *, label, order=None, stock=None, tail=None):
    """Lazily generate the closure of finite local choices.

    Factors are existing NativeAction alternatives, not role-specific
    menus. Each factor is expanded only when a consumer requests a word.
    Physical ordering can differ from the legacy public label order;
    preserve the latter for tie-breaking. A deterministic word may be
    excluded by the exact whole-tail pull, never by unknown value.
    Conditional words retain every branch for the native solver.
    """
    # A dependent factor receives the already generated local prefix.
    # It is evaluated only for a reachable prefix; it is not an eagerly
    # enumerated cross-role menu. Its result must be a pure local offer.
    factors=tuple(factor if callable(factor) else tuple(factor) for factor in factors)
    order=tuple(range(len(factors))) if order is None else tuple(order)
    if sorted(order)!=list(range(len(factors))):
        raise ValueError('invalid native factor order')
    if stock is not None and tail is None:
        raise ValueError('stock projection requires actual tail')
    monotone=all(not callable(factor) for factor in factors) and all(
        not w.replies and all(p.phase.debit>=0 for p in w.steps)
        for factor in factors for w in factor)
    def expand(prefix):
        if len(prefix)==len(factors):
            word=compose_native_word(label(tuple(w.name for w in prefix)),
                                     *(prefix[i] for i in order))
            if stock is not None and not word.replies:
                need=tail
                for step in reversed(word.steps):
                    need=step.pull(need)
                if not stock.covers(need):
                    return
            yield word
            return
        factor=factors[len(prefix)]
        local=factor(prefix) if callable(factor) else factor
        for term in local:
            chosen=prefix+(term,)
            # Inserting nonnegative-debit fixed steps cannot lower the
            # cash demand of the already selected subsequence. Do NOT
            # prune missing rights here: a still unknown prefix may make
            # them. Conditional terms stay with the public branch solver.
            if stock is not None and monotone:
                need=tail
                for i in reversed(order):
                    if i<len(chosen):
                        for step in reversed(chosen[i].steps):
                            need=step.pull(need)
                if need.cash>stock.cash:
                    continue
            yield from expand(chosen)
    yield from expand(())


def native_public_word(name, tree, value_per_cash, *, successors=()):
    """Embed an existing fixed public word in the same paid NativeCut.

    Tree rewards are already net of their physical debits. Convert once to
    cash units and restore the debit only because NativeAction subtracts it.
    Outcome-dependent guards belong to the actual edge, and every positive
    probability branch must be funded. A caller may attach the SAME legal
    successor menu at each terminal cut, not an independently added value.
    This is an exact reference projection, not a new planner or free runtime
    comparison. Unknown scores must be bound by the caller before projection.
    """
    from ..v_gob.production import Step
    from ..v_gob.requirements import Phase

    price = F(value_per_cash)
    if price <= 0:
        raise ValueError('positive value per cash required')
    successors = tuple(successors)

    def bind(label, node, steps=(), utility=F(0)):
        if node is None:
            replies = ((F(1), successors),) if successors else ()
            return NativeAction(label, steps, utility, replies)
        act, edges = node
        if not edges or any(F(e[1]) <= 0 for e in edges):
            raise ValueError('empty or nonpositive public branch')
        if sum(F(e[1]) for e in edges) != 1:
            raise ValueError('public branch mass must sum to one')
        replies = []
        for i, (_, mass, reward, guard, debit, child) in enumerate(edges):
            step = Step(str(act), 0, Phase(int(guard), int(debit)), 0, None)
            edge = bind('edge:'+str(i), child, (step,), F(reward)/price+int(debit))
            replies.append((F(mass), (edge,)))
        return NativeAction(label, steps, utility, tuple(replies))

    return bind(name, tree)


def observation_formation_words(routes, samples, *, edit_fee, birth_fee, proof_fee, maintenance_fee,
                                price=F(1,256), birth_right=0):
    """Joint legal route/formation words on a matched empirical support.

    Samples are (origin, single gain, attributed gain, observed later use),
    at the SAME historical observation and completed lease interval. Never
    multiply two unrelated marginal distributions. Formation is chosen
    before the observation, the optional future edit sees only its mark,
    and the later use is not revealed to that edit. The edit is a modeled
    subsequent consumer, not permission to modify the current receipt.
    """
    from ..v_gob.production import Step
    from ..v_gob.requirements import Phase

    price=F(price)
    if price<=0:
        raise ValueError('positive cash exchange required')
    # Rows ordered newest first; a repeated reader is not another edit.
    by_origin={}
    for origin,single,attributed,hit in samples:
        if hit not in (0,1):
            raise ValueError('unclosed lease outcome')
        by_origin.setdefault(origin,(F(single),F(attributed),int(hit)))
    if not by_origin:
        return ()
    total=len(by_origin)
    def pay(name,n,makes=0):
        return Step(name,0,Phase(int(n),int(n)),makes,None)
    out=[]
    for route,step,idx in routes:
        groups={}
        for single,attributed,hit in by_origin.values():
            mark=(single if idx==0 else attributed)>0
            groups.setdefault(mark,[]).append((attributed,hit))
        # Prefer the existing release alternative on an exact tie.
        for publish in (False,True):
            replies=[]
            for marks in groups.values():
                n=len(marks)
                gain=sum((g for g,_ in marks),F(0))/n
                hit_count=sum(hit for _,hit in marks)
                use_fee=maintenance_fee if publish else proof_fee
                # Contract deterministic terminal tails into the same
                # word; keep uncertainty only where the public use can differ.
                if hit_count in (0,n):
                    tail_steps=(pay('next-observation',use_fee),) if hit_count else ()
                    later=()
                else:
                    tail_steps=()
                    later=tuple((F(count,n),(NativeAction('visit',(pay('next-observation',fee),)),))
                                for count,fee in ((hit_count,use_fee),(n-hit_count,0)) if count)
                # The future edit observes the historical sign mark, not
                # the later use. Both choices share the same supported tail.
                choices=(NativeAction('skip',tail_steps,replies=later),
                         NativeAction('apply',(pay('edit',edit_fee),)+tail_steps,gain/price,later))
                replies.append((F(n,total),choices))
            steps=(step,)+receipt_resource_steps(None,False,
                birth_fee=birth_fee if publish else 0,birth_right=birth_right)
            out.append(compose_native_word(route+(':publish' if publish else ':release'),
                        NativeAction(route,steps),NativeAction('public-mark',replies=tuple(replies))))
    return tuple(out)


@dataclass(frozen=True)
class ReceiptSettlement:
    """The actual receipt's already-computed refund and legal edit gate.

    No speculative grant. Work before settlement cannot spend this refund.
    The debit projection conservatively leaves any excess refund in the
    inherited ledger, rather than advertising it as spendable before issue.
    """
    refund: int
    edit_fee: int
    editable: bool

    def __post_init__(self):
        if self.refund < 0 or self.edit_fee < 0:
            raise ValueError('invalid receipt settlement')

    def post_refund_cash(self, cash):
        return int(cash)+self.refund

    def cash_debit(self, edit):
        if edit and not self.editable:
            raise ValueError('edit outside receipt gate')
        return max(0,self.edit_fee-self.refund) if edit else 0

    def admits(self, stock, tail, edit):
        if edit and not self.editable:
            return False
        for step in reversed(receipt_resource_steps(self,edit)):
            tail=step.pull(tail)
        return stock.covers(tail)


def receipt_formation_words(settlement, samples, *, birth_fee, price=F(1,256),
                            birth_right=0, minimum=2, whole_outcomes=False):
    """Actual current revision x actual optional publication, in one cut.

    A sample is (origin, actual_edit, actual_birth, later_edit_gain,
    later_paid_cost). Each arm needs its own closed, matched receipts.
    This is conditional historical-policy prediction, NOT an identified
    intervention effect across arms. Missing arms are unsupported.
    Birth occurs before refund; the edit debits only at settlement.
    The common tail is protected without using excess refund in advance.
    """
    from ..v_gob.production import Step
    from ..v_gob.requirements import Phase
    price=F(price)
    if price<=0 or not settlement.editable:
        return ()
    arms={(edit,birth):{} for edit in (False,True) for birth in (False,True)}
    seen={}
    for origin,edit,birth,gain,cost in samples:
        arm=(bool(edit),bool(birth))
        value=(arm,F(gain),int(cost))
        if cost<0 or (origin in seen and seen[origin]!=value):
            raise ValueError('conflicting receipt outcome')
        seen[origin]=value
        arms[arm].setdefault(origin,(F(gain),int(cost)))
    if any(len(rows)<minimum for rows in arms.values()):
        return ()
    words=[]
    # The original four effects are the complete receipt space with
    # its optional factor restricted to the identity. Only the empirical
    # valuation changes; the physical generator is not reimplemented.
    for name,(term,_) in complete_receipt_generators(settlement,{'none':0},
                                      birth_fee=birth_fee,birth_right=birth_right):
        main=name.split('|',1)[0]
        edit,birth=(main.startswith('apply:'),main.endswith(':publish'))
        rows=arms[(edit,birth)]
        steps=list(term.steps)
        debit=settlement.cash_debit(edit)
        # EDIT is charged exactly once in utility, even when the confirmed
        # refund covers some/all of its physical post-settlement debit.
        gain=(sum((g for g,_ in rows.values()),F(0))/len(rows)
              if edit or whole_outcomes else F(0))
        utility=gain/price-(settlement.edit_fee if edit else 0)+debit
        if whole_outcomes:
            # This is a historical conditional future policy, NOT a
            # current promise to execute its discretionary work. Current
            # mandatory obligations are already in NativeCut.tail. Charge
            # the complete future cost in expected value, but do not
            # require its entire historical expense as today's stock.
            # No future grant is assumed or added to current resources.
            utility-=sum((F(fee) for _,fee in rows.values()),F(0))/len(rows)
            replies=()
        else:
            counts={}
            for _,fee in rows.values():
                counts[fee]=counts.get(fee,0)+1
            replies=tuple((F(n,len(rows)),(NativeAction('later_observed_work',
                           (Step('later_observed_work',0,Phase(fee,fee),0,None),) if fee else ()),))
                          for fee,n in sorted(counts.items()))
            if len(counts)==1:
                fee=next(iter(counts))
                if fee:
                    steps.append(Step('later_observed_work',0,Phase(fee,fee),0,None))
                replies=()
        words.append(NativeAction(main,tuple(steps),utility,replies))
    return tuple(words)


def receipt_observation_words(settlement,routes,samples,*,birth_fee,price=F(1,256),
                              birth_right=0,minimum=2,whole_outcomes=False):
    """Current observation x current revision x actual material successor.

    Each route must have matched closed support for all four receipt
    effects. This is one menu, not a sum of independently optimized
    observation, edit and publication values.
    """
    groups={name:[] for name,_,_ in routes}
    for route,*sample in samples:
        if route in groups:
            groups[route].append(tuple(sample))
    words=[]
    for name,step,_ in routes:
        sub=receipt_formation_words(settlement,groups[name],birth_fee=birth_fee,
                   price=price,birth_right=birth_right,minimum=minimum,whole_outcomes=whole_outcomes)
        if not sub:
            return ()
        prefix=NativeAction(name,(step,))
        words.extend(compose_native_word(name+':'+word.name,prefix,word) for word in sub)
    return tuple(words)


def matched_whole_receipt_samples(samples, outcomes, *, with_route=False, minimum=2):
    """Project a common exact historical workload, never pool unlike tasks.

    Outcomes contain the complete closed ledger cost and factual loss of
    the SAME historical origin. All legal arms need independent origins
    for one identical workload; choose the first supported workload in
    causal-newest input order, not the one maximizing an arm's benefit.
    The common loss reference cancels in comparisons, including skip.
    This is a historical conditional forecast, not a randomized treatment
    effect or a prediction that the next workload must be identical.
    """
    required={(route,e,b) for route in (('single','joint') if with_route else (None,))
              for e in (False,True) for b in (False,True)}
    groups={}
    seen=set()
    for row in samples:
        route=row[0] if with_route else None
        origin,edit,birth,_,_=row[1:] if with_route else row
        if origin in seen:
            continue
        seen.add(origin)
        outcome=outcomes.get(origin)
        if outcome is None:
            continue
        arm=(route,bool(edit),bool(birth))
        if arm not in required:
            raise ValueError('unknown whole receipt arm')
        groups.setdefault(outcome['workload'],{}).setdefault(arm,[]).append((origin,outcome))
    for workload,arms in groups.items():
        if set(arms)!=required or any(len(v)<minimum for v in arms.values()):
            continue
        reference=max(F(o['loss']) for rows in arms.values() for _,o in rows)
        result=[]
        # Balance sample counts across arms, without selecting by outcome.
        count=min(len(rows) for rows in arms.values())
        for (route,e,b),rows in arms.items():
            for origin,o in rows[:count]:
                record=(origin,e,b,reference-F(o['loss']),int(o['cost']))
                result.append((route,)+record if with_route else record)
        return result,dict(workload=workload,loss_reference=str(reference),per_arm=count,
                           origins=[row[1] if with_route else row[0] for row in result])
    return [],None


def funded_native_generators(generators,stock,tail):
    """Exact GOB backward pull on each generated word, before evidence work."""
    legal={}
    excluded=[]
    for name,(word,quote) in generators.items():
        if word.name!=name or word.replies or quote<0:
            raise ValueError('invalid fixed whole-word projection')
        if stock is not None:
            if tail is None:
                raise ValueError('stock projection requires actual tail')
            need=tail
            for step in reversed(word.steps):
                need=step.pull(need)
            if not stock.covers(need):
                excluded.append(name)
                continue
        legal[name]=(word,quote)
    return legal,excluded


def balanced_word_addresses(groups,required,available,per_origin,*,incumbent=None,minimum=2):
    """Select equally sized independent factual prefixes BEFORE outcomes.

    All-arm claims require all generated names. Residual claims require
    a real incumbent and at least one rival. Neither outcome values nor
    a role label may influence selection of addresses.
    Each row is (origin, caller-specific binding data).
    """
    if per_origin<=0 or minimum<1:
        raise ValueError('invalid closed evidence budget')
    required=set(required)
    supported={}
    seen={}
    for name,rows in groups.items():
        if name not in required:
            continue
        unique={}
        for origin,data in rows:
            if origin in seen and seen[origin]!=name:
                raise ValueError('one closed origin assigned to different words')
            seen[origin]=name
            if origin not in unique:
                unique[origin]=data
        if len(unique)>=minimum:
            supported[name]=list(unique.items())
    if incumbent is None:
        if set(supported)!=required:
            return {}
    elif incumbent not in supported:
        return {}
    if len(supported)<2:
        return {}
    per=min(min(map(len,supported.values())),
            max(0,available)//(per_origin*len(supported)))
    if per<minimum:
        return {}
    return {name:rows[:per] for name,rows in supported.items()}


def matched_native_words(generators, observations, *, price=F(1,256), minimum=2,
                         stock=None, tail=None, incumbent=None):
    """GOB whole-tail pullback and V-GOB residual on actual supported words.

    generators: name -> (NativeAction physical word, max additional actual
    current fee). The generator's utility is a NET known economic term
    not included in the closed outcome. Restore physical debits only for
    NativeAction's accounting. Historical cost is never a present guard.

    No Cartesian expansion of historical observations. Unfunded words
    are excluded by Step.pull, not presumed bad. With an explicit
    incumbent we may refine a supported sub-menu containing it: record
    unknown competitors, never certify their dominance or global optimum.
    """
    if price<=0 or not generators:
        return (),None
    legal,excluded=funded_native_generators(generators,stock,tail)
    if not legal or (incumbent is not None and incumbent not in legal):
        return (),None
    groups={}
    seen={}
    for name,origin,o,fee in observations:
        if name not in legal or not 0<=fee<=legal[name][1] or int(o['cost'])<0:
            continue
        key=(name,o['workload'],str(o['loss']),int(o['cost']),int(fee))
        if origin in seen:
            if seen[origin]!=key:
                raise ValueError('conflicting closed successor origin')
            continue
        seen[origin]=key
        groups.setdefault(o['workload'],{}).setdefault(name,[]).append((origin,o,fee))
    for workload,arms in groups.items():
        supported={name:rows for name,rows in arms.items() if len(rows)>=minimum}
        if incumbent is None:
            if set(supported)!=set(legal):
                continue
        elif incumbent not in supported or len(supported)<2:
            continue
        count=min(map(len,supported.values()))
        reference=max(F(o['loss']) for rows in supported.values() for _,o,_ in rows[:count])
        words=[]
        for name,(word,_) in legal.items():
            if name not in supported:
                continue
            rows=supported[name][:count]
            value=sum(((reference-F(o['loss']))/price-fee-F(o['cost'])
                       for _,o,fee in rows),F(0))/count
            debit=sum(step.phase.debit for step in word.steps)
            words.append(NativeAction(name,word.steps,value+F(word.utility)+debit))
        unknown=[name for name in legal if name not in supported]
        return tuple(words),dict(workload=workload,per_arm=count,
            origins={name:[origin for origin,_,_ in rows[:count]] for name,rows in supported.items()},
            unfunded=excluded,unknown=unknown,
            scope='supported_residual' if unknown else 'all_funded_words',incumbent=incumbent)
    return (),None


def paired_native_residual(words, contrasts, price):
    """Replace only an identified within-family contrast, never add it twice.

    Each disjoint pair differs in one intervention on a common prefix.
    Balanced sampling gives the two historical arms equal mass. Keep
    the empirical between-family level (an association, not a causal
    effect), replace the within-pair slope with the shared replay.
    Resource pullbacks and exact physical debit are unchanged.
    """
    if price <= 0:
        raise ValueError('invalid paired price')
    by_name = {w.name: w for w in words}
    if len(by_name) != len(words):
        raise ValueError('ambiguous word')
    updates = {}
    for hold, change, gain, cost in contrasts:
        if (hold == change or hold in updates or change in updates or
                cost < 0 or hold not in by_name or change not in by_name):
            raise ValueError('invalid intervention pair')
        a, b = by_name[hold], by_name[change]
        if a.replies or b.replies:
            raise ValueError('do not split conditional programs')
        def debit(w):
            return sum(s.phase.debit for s in w.steps)
        center = (F(a.utility) + b.utility - debit(a) - debit(b))/2
        slope = F(gain)/price - cost
        for w, sign in ((a,-1),(b,1)):
            updates[w.name] = NativeAction(w.name, w.steps, center + sign*slope/2 + debit(w))
    return tuple(updates.get(w.name, w) for w in words)


def native_producer_quotes(*,policy_fee=None,relation_fee=None):
    """Local producer opportunities generate their schedules, not a list
    of special cases. Identity precedes production in each factor.
    The public ordering is stable: none, policy, relation, both.
    """
    policy=(NativeAction('none'),)
    relation=(NativeAction('none'),)
    if policy_fee is not None:
        policy+=(NativeAction('policy',receipt_resource_steps(None,False,
                                  optional_quote=policy_fee)),)
    if relation_fee is not None:
        relation+=(NativeAction('relation',receipt_resource_steps(None,False,
                                  optional_quote=relation_fee)),)
    def label(names):
        return ':'.join(n for n in reversed(names) if n!='none') or 'none'
    return {word.name:sum(p.phase.debit for p in word.steps)
            for word in native_word_space((relation,policy),label=label,order=(1,0))}


def receipt_program_at(plan, menu, index):
    """Bind one deterministic public program to an already funded prefix.

    A verification policy is indivisible. A local optimum certificate
    does not certify another edit, even with identical reserved cash.
    """
    if (plan['branch_policy']['mode']!='deterministic' or plan['verify_sources']
            or index not in plan['avail_idx']):
        raise ValueError('not a free deterministic receipt choice')
    program=menu[index]
    work=plan['work_by_idx'][str(index)]
    return dict(plan, chosen_program=program, predicted_program=program,
                branch_policy=dict(mode='deterministic', chosen_idx=index, work_reserve=work),
                branch_actions=[['1', list(program.action()), index]], work_reserve=work,
                reason='direct_receipt', stop_kind='closed_word',
                stop_detail=dict(certificate_scope='supported_history'),
                total_value=None, current_value=None, other_surplus=None, irrev_cash=None,
                value_bounds=None, method_competition=None, first_offer=None, explore=None)


def direct_receipt_plans(menu, cases, pinned, wallet, *, meter):
    """The public menu before maximization, on the ordinary no-birth suffix.

    Every Program already includes the receipt edit and the complete
    contact tree. Pay for retained dependencies and leave all other
    use cases to lapse, as in the funded direct fallback. No estimates
    or verification policies are inherited from a different program.
    """
    retained = [o for o in cases if o.key in pinned]
    released = [o for o in cases if o.key not in pinned]
    rent = len(retained)
    for index, program in enumerate(menu):
        meter.spend(1, 'direct_receipt_bind')
        if rent + program.need > wallet:
            continue
        prefix=dict(
            method=dict(action='direct', keep_org=None, new_payload=None,
                        verified=None, rent=0, birth=0, cash_outlay=0),
            kept_orgs=retained, released_orgs=released, other_decisions=[],
            verify_sources=[], form_choice='skip', new_surv_certs={},
            branch_policy=dict(mode='deterministic'),
            avail_idx=[index], work_by_idx={str(index): 0}, plan_need=rent+program.need,
            pruned_forms=0, surv_cert_hits=0, dormant_cert_hits=0,
        )
        yield receipt_program_at(prefix, menu, index)


def native_active_population(plan,completion_credit):
    """Local population demand of an already generated active word.

    A promised formation is not a free slot. Only a certified completion
    contraction may offset that demand. Selection and actual material
    projection consume this same declaration.
    """
    m=plan['method']
    method=int(m['keep_org'] is not None or bool(m['birth'] and m['new_payload'] is not None))
    kept=len(plan['kept_orgs'])
    formed=int(plan['form_choice']!='skip')
    pending=max(0,formed-completion_credit)
    return dict(method=method,kept=kept,formed=formed,pending=pending,
                needed=method+kept+pending)


def native_producer_terms(candidates,room=None):
    """The same producer term is available after any admitted prefix.
    Policy work is an attempted, bounded compilation, not a guaranteed
    birth. Relation needs one protected population slot.
    """
    return tuple(word for name,(word,_) in optional_native_generators(candidates).items()
                 if room is None or 'relation' not in name.split(':') or room>=1)


def optional_native_generators(candidates):
    """The optional producers are ordinary suffixes of the same receipt."""
    return {name:(NativeAction(name,receipt_resource_steps(None,False,optional_quote=quote)),quote)
            for name,quote in candidates.items()}


def matched_successor_words(candidates, observations, *, price=F(1,256), minimum=2,
                            stock=None,tail=None,incumbent=None):
    """Existing optional producers are a special case of the same word law."""
    return matched_native_words(optional_native_generators(candidates),observations,
                                price=price,minimum=minimum,stock=stock,tail=tail,incumbent=incumbent)


def receipt_resource_steps(settlement,edit,*,birth_fee=0,birth_right=0,optional_quote=0):
    """One physical GOB suffix, shared by proposal and every execution cut.

    Chronological order is birth, optional producers, inherited edit.
    A zero-debit edit has no physical pre-refund resource effect.
    """
    from ..v_gob.production import Step
    from ..v_gob.requirements import Phase
    if min(birth_fee,birth_right,optional_quote)<0:
        raise ValueError('negative receipt resource quote')
    steps=[]
    if birth_fee:
        steps.append(Step('birth_alt_state',0,Phase(birth_fee,birth_fee),birth_right,None))
    if optional_quote:
        steps.append(Step('optional_word',0,Phase(optional_quote,optional_quote),0,None))
    debit=settlement.cash_debit(bool(edit)) if settlement is not None else 0
    if debit:
        steps.append(Step('receipt_edit',0,Phase(debit,debit),0,None))
    return tuple(steps)


def receipt_resource_signature(steps):
    return [[p.name,p.uses,p.phase.guard,p.phase.debit,p.makes] for p in steps]


def bind_receipt_resource_offers(propose,offers):
    """Retain the exact physical suffix of each offered action in this solve.

    The observation prefix and modeled later work are not the current
    receipt suffix. No state or proof is retained outside this call.
    """
    def project(meter,detail):
        words=tuple(propose(meter,detail))
        for word in words:
            signature=receipt_resource_signature(p for p in word.steps if p.name in (
                'birth_alt_state','optional_word','receipt_edit'))
            if word.name in offers and offers[word.name]!=signature:
                raise ValueError('ambiguous receipt resource offer')
            offers[word.name]=signature
        return words
    return project


def receipt_resource_tail(signature,tail,*,after=()):
    """Pull a remaining suffix of the actual selected word, not a new quote."""
    from ..v_gob.production import Step
    from ..v_gob.requirements import Phase
    order=('birth_alt_state','optional_word','receipt_edit')
    names=[x[0] for x in signature]
    if names!=[name for name in order if name in names] or not set(after)<=set(order):
        raise ValueError('invalid receipt resource word')
    for name,uses,guard,debit,makes in reversed(signature):
        if name not in after:
            tail=Step(name,uses,Phase(guard,debit),makes,None).pull(tail)
    return tail


def inquiry_successors(history, target, prior, meter, detail, *, price):
    """Price conditional recovery from earlier purchased public experiments.

    An outcome is a missed-effect proxy net of observed reconstruction
    work, never earned cash. One edit, one vote. On a split without
    replication keep the exploratory quote. No fabricated label for stop.
    """
    from .strict_budget_partition import WORK_UNITS_PER_CASH as unit
    if len({o for o,_,_ in history}) != len(history) or price < 0:
        raise ValueError('invalid inquiry support')
    menu = [NativeAction('stop')]
    option = F(detail['option'])
    if history:
        meter.spend(len(history), 'audit_price')
        group = history
        program = {}
        if len(history)>=2:
            reserved = meter.reserve_fallback
            meter.reserve_fallback += min(meter.remaining_active, 6+int(price*unit))
            try:
                # Learn when the *cheap decision* is trustworthy. Two
                # profitable edits can expose opposing errors of that rule.
                residual = [(o,x,u if x[-1] else -u) for o,x,u in history]
                labels = {}
                candidate,_ = refine_read_program(residual,prior,meter,labels=labels)
                label = read_label(candidate,target,meter)
                peers = [r for r in history if labels[r[0]]==label]
                group = peers
                if candidate:
                    meter.spend(len(candidate),'audit_publish')
                    program = candidate
            except BudgetExhausted:
                group = []
                detail['audit_partial'] = True
            finally:
                meter.reserve_fallback = reserved
        if program:
            detail['audit_program'] = program
        detail['peers'] = [o for o,_,_ in group]
        if group:
            # A single receipt cannot certify a homogeneous population.
            # Retain the original exploratory quote until replicated.
            mean = sum((u for _,_,u in group), F(0))/len(group)
            upside = sum((max(u,0) for _,_,u in group), F(0))/len(group)
            detail.update(expected=str(mean),
                          conditional=str(upside))
            if len(group)>=2:
                option = upside
                menu.append(NativeAction('recover',(),mean))
    if meter.remaining_active >= 2*(len(menu)+1)+int(price*unit):
        menu.append(NativeAction('inspect',(),option-price))
    return tuple(menu)


def read_successors(samples, target, prior, incumbent, settlement, meter, detail, *, repeats):
    """Price the current edit and empirical repeats of this public cut.

    Every method predicts a change relative to the same incumbent. A leaf
    with insufficient or contradictory evidence leaves that decision alone.
    The repeat is a forecast, never a grant or a second settlement.
    """
    from .strict_budget_partition import WORK_UNITS_PER_CASH as unit

    terms = {t.name: t for t in native_edit_terms(settlement)}
    original = 'apply' if incumbent else 'skip'
    menu = [NativeAction('direct', terms[original].steps,
                         sum(s.phase.debit for s in terms[original].steps))]
    plans = {}
    detail['offers'] = {}
    if not isinstance(repeats,int) or repeats < 0:
        raise ValueError('invalid use count')
    detail['repeats'] = repeats
    seen = []
    n = len(samples)
    if len({o for o,_,_ in samples}) != len(samples) or not n:
        raise ValueError('expected independent origins')
    # Relax the unknown partition: the target may land in the best
    # supported pair, and every favourable origin may flip on repeat.
    # The upper bound is relative to the incumbent on BOTH occasions.
    meter.spend(n, 'condition_bound')
    gains = sorted((1-2*int(incumbent))*256*u for _,_,u in samples)
    positive = [v for v in gains if v >= 0]
    ceiling = (sum(positive[-2:], F(0))/2 + repeats*sum(positive, F(0))/n
               if len(positive) >= 2 else F(0))
    detail['ceiling'] = str(ceiling)
    best = F(0)
    # At most one native pull (+ one physical step), one fold per
    # alternative, and one publication. A failed search cannot consume
    # the retained comparison or erase an already affordable method.
    for name, seed in [('inherit', prior), ('revise', prior), ('regenerate', {})]:
        if not seed and name != 'regenerate':
            continue
        # Lower bound for a *distinct usable* offer. Read n+1 labels,
        # score n origins, pull/fold one more word. A change must also
        # partition a clash and write at least one instruction. Count
        # only prospective work, never bill the search a second time.
        lower = 2*n+3
        if name == 'regenerate':
            lower += n*(n-1)//2 + n + 4
        elif name == 'revise':
            lower += n+2+4
        reserve_write = max((p['write'] for p in plans.values()), default=0)
        hold = 3*len(menu) + reserve_write
        if ceiling - best <= F(lower,unit):
            detail.setdefault('dominated', []).append(name)
            continue
        reserved = meter.reserve_fallback
        meter.reserve_fallback += hold
        start = meter.spent
        try:
            if name == 'inherit':
                program, conflicts = seed, []
            else:
                program, conflicts = refine_read_program(samples, seed, meter)
            if not program or program in seen:
                continue
            groups = {}
            for origin, x, gain in samples:
                label = read_label(program, x, meter)
                groups.setdefault(label, []).append((origin, 256*gain))
            target_label = read_label(program, target, meter)
            meter.spend(n, 'condition_effect')
            change = {}
            for label, group in groups.items():
                gains = [v for _,v in group]
                if len(group) >= 2 and not min(gains) < 0 < max(gains):
                    change[label] = max(F(0), (1-2*int(incumbent))*sum(gains,F(0))/len(group))
            now = change.get(target_label, F(0))
            action = ('skip' if incumbent else 'apply') if now else original
            # The same lawful edit on the next matching use, priced by
            # observed origin mass. Include traversal even on abstentions.
            repeat = sum((len(g)*(change.get(l,F(0))-F(len(l),unit))
                          for l,g in groups.items()), F(0))/n
            write = 0 if name == 'inherit' and detail.get('challenge') not in ('confirmed','forecast_candidate') else len(program)
            if meter.remaining_active < 3 + max(0,write-reserve_write):
                detail.setdefault('unpriced', []).append(name)
                continue
            steps = terms[action].steps
            # Reopen and validate on every projected use. No repeated
            # credit for learning the same fact, only expected edit effects.
            repeat -= F(1+len(program)+n+sum(len(l)*len(g) for l,g in groups.items()), unit)
            # A later use is optional. A bad repeat cannot veto an
            # immediate edit whose value covers its publication.
            value = now + repeats*max(F(0),repeat) - F(write,unit)
            menu.append(NativeAction(name, steps, value+sum(s.phase.debit for s in steps)))
            if action == original:
                best = max(best, value)
            plans[name] = dict(program=program, action=action, write=write,
                               matched=[o for o,_ in groups.get(target_label,())],
                               conflicts=conflicts, label=target_label)
            detail['offers'][name] = dict(now=str(now), repeat=str(repeat),
                                          write=write, action=action)
            seen.append(program)
        except BudgetExhausted:
            detail.setdefault('unpriced', []).append(name)
        finally:
            meter.reserve_fallback = reserved
            detail.setdefault('search_units', {})[name] = meter.spent-start
    return tuple(menu), plans


def native_edit_terms(settlement):
    """Local edit generator shared by actual and quoted future receipts.

    The term carries known NET economic cost for history projection.
    Only confirmed physical debit enters its steps; a zero refund
    future quote and an actual refund use the same law.
    """
    terms=(NativeAction('skip'),)
    if settlement.editable:
        terms+=(NativeAction('apply',receipt_resource_steps(settlement,True),
                             -settlement.edit_fee),)
    return terms


def complete_receipt_generators(settlement,optional_quotes,*,birth_fee,birth_right=0,
                                routes=None,stock=None,tail=None,room=None):
    """A receipt is the ordinary closure of its available local terms."""
    if not settlement.editable:
        return
    edit=native_edit_terms(settlement)
    birth=tuple(NativeAction(name,receipt_resource_steps(None,False,
                             birth_fee=birth_fee if publish else 0,birth_right=birth_right),
                             -birth_fee if publish else F(0))
                for name,publish in (('release',False),('publish',True)))
    if room is not None and room<1:
        birth=birth[:1]
    # The relation slot is a local condition on the actual preceding
    # birth effect, not a global requirement that BOTH births fit before
    # any complete word can even be generated.
    optional=(native_producer_terms(optional_quotes) if room is None else
              lambda prefix:native_producer_terms(optional_quotes,
                         room-int(prefix[1].name=='publish')))
    factors=(edit,birth,optional)
    order=(1,2,0)
    def label(names):
        return names[0]+':'+names[1]+'|'+names[2]
    if routes is not None:
        factors+=(tuple(NativeAction(name,(step,),-step.phase.debit)
                        for name,step,_ in routes),)
        order=(3,1,2,0)
        def label(names):
            return names[3]+':'+names[0]+':'+names[1]+'|'+names[2]
    for word in native_word_space(factors,label=label,order=order,stock=stock,tail=tail):
        yield word.name,(word,optional_quotes[word.name.split('|',1)[1]])

def complete_receipt_words(settlement,optional_quotes,observations,*,birth_fee,
                           birth_right=0,price=F(1,256),minimum=2,stock=None,tail=None):
    return matched_native_words(dict(complete_receipt_generators(settlement,optional_quotes,
            birth_fee=birth_fee,birth_right=birth_right)),observations,
            price=price,minimum=minimum,stock=stock,tail=tail)


@dataclass(frozen=True)
class NativeCut:
    menu: tuple
    stock: object
    tail: object


def _native_scope(cut, meter, *, contract_terminal=False):
    # Compile the reachable stock tree to standard visit choices. A common
    # potential per state cancels at every edge: the optional zero in the
    # visit lattice cannot erase a mandatory suffix with negative payoff.
    from ..v_gob.requirements import Stock
    options, offsets, roots = {}, {}, []

    def visit(menu, stock, root=False):
        choices = []
        for a in menu:
            meter.spend(1 + len(a.steps), 'native_action_pull')
            need = Stock() if a.replies else cut.tail
            for step in reversed(a.steps):
                need = step.pull(need)
            if stock.covers(need):
                after = stock
                for step in a.steps:
                    after = Stock(after.tools | step.makes, after.cash - step.phase.debit)
                posts = []
                terminal = []
                mass = sum(w for w, _ in a.replies)
                for w, successors in a.replies:
                    if w <= 0:
                        raise ValueError('nonpositive public mass')
                    if contract_terminal and len(successors)==1 and not successors[0].replies:
                        # A mandatory terminal word has no remaining choice.
                        # Pull the actual word, then contract its value directly.
                        leaf = successors[0]
                        meter.spend(1+len(leaf.steps), 'native_action_pull')
                        leaf_need = cut.tail
                        for step in reversed(leaf.steps):
                            leaf_need = step.pull(leaf_need)
                        if not after.covers(leaf_need):
                            break
                        terminal.append((F(w,mass), leaf.utility-sum(step.phase.debit for step in leaf.steps)))
                    else:
                        child = visit(successors, after)
                        if child is None:
                            break  # every public outcome must be funded
                        posts.append((F(w, mass), child))
                else:
                    base = contract_expected(a.utility - (stock.cash - after.cash), terminal, lambda x:x)
                    choices.append((a.name, base - sum(p * offsets[i] for p, i in posts), posts))
        if not choices:
            return None
        offset = max(F(0), -min(g for _, g, _ in choices))
        entries = [(name, g + offset, posts) for name, g, posts in choices]
        for group in ([[entry] for entry in entries] if root else [entries]):
            i = len(options)
            options[i], offsets[i] = group, offset
            if root:
                roots.append((i, offset, group[0][0]))
        return i

    visit(cut.menu, cut.stock, True)
    depth = {}
    for i, choices in options.items():
        depth[i] = 1 + max((depth[k] for _, _, posts in choices for _, k in posts), default=0)
    return dict(native_options=options, roots=roots, depth=max(depth.values(), default=1))


def _compile_scope_structure(
    m_full, goal_support, active_caps, pred_visit_menu, comparison,
    est_visit_wallet, emp_sc, *, revoke_after_use=False, meter=None, return_states=False,
    terminal_root_only=False,
):
    """Compile the finite transition/outcome lattice of `m_full`'s subsets once.

    Depends ONLY on topological goal support (`[[src, span], ...]`), active
    delivery caps (`[1]` / `[1, 3]`), menu action/need skeleton, and empirical
    post-use transitions — NEVER on mutable demand weights `rows`, `wide`,
    `p_match`, or `horizon/budget_clocks`. Returns a JSON-pure dict usable for
    both cold eval and exact/interval compiled-structure certificate evaluation.
    """
    if isinstance(m_full, NativeCut):
        return _native_scope(m_full, meter)
    if terminal_root_only and not revoke_after_use:
        raise ValueError('terminal root contraction requires once evaluation')
    feas0_indices = [i for i, p in enumerate(pred_visit_menu) if p.need <= est_visit_wallet - comparison]
    if not feas0_indices:
        empty_res = dict(empty=True, roots=[])
        return (empty_res, []) if return_states else empty_res

    states = []
    idx_map = {}

    def _intern(st):
        if st not in idx_map:
            idx_map[st] = len(states)
            states.append(st)
        return idx_map[st]

    def _compile_post_for_action(m_cur, act_prog):
        if terminal_root_only:
            return -1  # no subsequent visit in this particular value query
        if revoke_after_use:
            s_d, n_d = goal_support[0]
            plist, _, _ = _post_reveal_step(
                m_cur, act_prog, s_d, n_d, active_caps[0],
                revoke_after_use=True, form_mode='skip',
            )
            kept_after = plist[0][1]
            return -1 if not kept_after else _intern(kept_after)
        mat = []
        for cap in active_caps:
            row_posts = []
            for s_rev, n_rev in goal_support:
                plist, _, _ = _post_reveal_step(
                    m_cur, act_prog, s_rev, n_rev, cap,
                    revoke_after_use=False, form_mode='skip',
                )
                kept_after = plist[0][1]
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

    roots = [m_full] if terminal_root_only else _nonempty_subsets(m_full)
    queue = list(roots)
    seen = set()
    state_specs = {}
    subsets_by_idx = {}

    while queue:
        st = queue.pop(0)
        if not st or st in seen:
            continue
        seen.add(st)
        if meter is not None:
            meter.spend(1, 'compile_scope_state')
        si = _intern(st)
        subs = [st] if terminal_root_only else _nonempty_subsets(st)
        subsets_by_idx[str(si)] = [_intern(c) for c in subs]
        for sub in subs:
            if sub not in seen:
                queue.append(sub)

        known_base, cal_base, recipes = _known_and_cal_from_state(
            st, [(s, n, 1) for s, n in goal_support],
        )
        post_no = {}
        for a_idx in feas0_indices:
            p_no_cand = pred_visit_menu[a_idx]
            post_no[str(a_idx)] = _compile_post_for_action(st, p_no_cand)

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
                post_yes = {}
                for a_idx in feas_after_idx:
                    post_yes[str(a_idx)] = _compile_post_for_action(m_ver, pred_visit_menu[a_idx])
                branches.append([str(prob_x), _enc_score_map(known_x), _enc_score_map(cal_x), post_yes])
            recipe_specs.append(dict(
                src=src_r,
                vfee=int(vfee_r),
                feas_after_indices=feas_after_idx,
                unres_indices=unres_set,
                branches=branches,
            ))

        if meter is not None and recipe_specs:
            meter.spend(len(recipe_specs), 'compile_scope_recipes')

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
    compiled = dict(
        empty=False,
        num_states=len(states),
        state_rents=[len(st) for st in states],
        feas0_indices=feas0_indices,
        active_caps=[int(c) for c in active_caps],
        roots=root_specs,
        subsets=subsets_by_idx,
        state_specs=state_specs,
    )
    return (compiled, states) if return_states else compiled


def _build_exact_lattice_options(
    compiled, pred_rows, pred_visit_menu, pred_wide, price, comparison,
    *, revoke_after_use=False, allow_kernel_merge=True, meter=None,
):
    """Build canonical `(options_by_state, rents, subsets)` from ONE compiled lattice.

    Shared by `scope_residual_value`, `_eval_compiled_structure`, and
    `enumerate_public_renewal_dp`. Contains NO myopic immediate-regret gating so
    zero-immediate-regret / positive-future-value bridges remain eligible.
    """
    rents = {si: int(r) for si, r in enumerate(compiled['state_rents'])}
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

    canonical = {}
    for k_str, spec in compiled['state_specs'].items():
        si = int(k_str)
        cal_base = _dec_score_map(spec['cal_base'])
        opts = []

        act_entries = []
        for no_idx in feas0_indices:
            p_no = pred_visit_menu[no_idx]
            imm_no = F(0) if no_idx == base_p0_idx else (p_no.value(cal_base) - base_p0.value(cal_base)) / price
            posts_no = tuple(sorted(_agg_post(spec['post_no'][str(no_idx)]).items()))
            act_entries.append(((imm_no, -no_idx), (f'act_cached:{no_idx}', imm_no, list(posts_no)), posts_no))
        kept_acts, _ = _aggregate_same_kernel_choices(
            act_entries, lambda x: x[2], allow_merge=allow_kernel_merge, meter=None,
        )
        opts.extend(kept_acts)

        # Every compiled recipe with non-empty branches and affordable post-actions is eligible (NO myopic regret gate).
        for rspec in spec['recipe_specs']:
            vfee_r = int(rspec['vfee'])
            feas_after_idx = [int(i) for i in rspec['feas_after_indices']]
            feas_after = [pred_visit_menu[i] for i in feas_after_idx]
            if not feas_after:
                continue
            p0_after = max(feas_after, key=lambda p: p.value({}))
            p0_after_idx = pred_visit_menu.index(p0_after)

            merged_br = []
            by_br_sig = {}
            for prob_s, _kn_s, cal_s, post_yes in rspec['branches']:
                prob_x = F(prob_s)
                cal_x = _dec_score_map(cal_s)
                agg_yes = {a_i: tuple(sorted(_agg_post(post_yes[str(a_i)]).items())) for a_i in feas_after_idx}
                sig_yes = tuple((a_i, agg_yes[a_i]) for a_i in feas_after_idx)
                b_key = (tuple(sorted(cal_x.items())), sig_yes)
                if allow_kernel_merge and b_key in by_br_sig:
                    by_br_sig[b_key][0] += prob_x
                else:
                    it = [prob_x, cal_x, agg_yes]
                    by_br_sig[b_key] = it
                    merged_br.append(it)

            branches_spec = []
            for prob_x, cal_x, agg_yes in merged_br:
                br_entries = []
                for yes_idx in feas_after_idx:
                    p_yes = pred_visit_menu[yes_idx]
                    diff_x = F(0) if yes_idx == p0_after_idx else (p_yes.value(cal_x) - p0_after.value(cal_x)) / price
                    posts_y = agg_yes[yes_idx]
                    br_entries.append(((diff_x, -yes_idx), (diff_x, list(posts_y)), posts_y))
                kept_br, _ = _aggregate_same_kernel_choices(
                    br_entries, lambda x: x[2], allow_merge=allow_kernel_merge, meter=None,
                )
                branches_spec.append((prob_x, tuple(kept_br)))

            if len(branches_spec) == 1:
                prob_0, opts_0 = branches_spec[0]
                assert prob_0 == F(1)
                for b_pos, (diff_0, posts_0) in enumerate(opts_0):
                    opts.append((f"verify:{rspec['src']}:{b_pos}", -F(vfee_r) + diff_0, posts_0))
            else:
                opts.append(('verify_branches', rspec['src'], -F(vfee_r), tuple(branches_spec)))

        canon_opts = []
        for ch in opts:
            if ch[0] == 'verify_branches':
                _, src_r, base_g, branches = ch
                canon_br = tuple(
                    (px, tuple((im, [(m, dst) for dst, m in ps]) for im, ps in opts_x))
                    for px, opts_x in branches
                )
                canon_opts.append(('verify_branches', src_r, base_g, canon_br))
            else:
                label, gain, posts = ch
                canon_opts.append((label, gain, [(m, dst) for dst, m in posts]))
        canonical[si] = canon_opts

    return canonical, rents, subsets


def _eval_scope_lattice(
    compiled, pred_rows, pred_visit_menu, pred_wide, price, comparison,
    *, mode='exact', eff_h=0, max_visits=1, p_match=F(0),
    P=None, dim=2, shadow=True, reward=F(4),
    wide_min=F(0), wide_max=F(0), rw_min=(), rw_max=(),
    h_min=0, h_max=0, p_min=F(0), p_max=F(0),
    revoke_after_use=False, allow_fold=True, allow_kernel_merge=True,
    meter=None, return_dp_bundle=False, root_state_idx=0, rent_frontier=None,
):
    """Unified scope-lattice evaluator supporting both `mode='exact'` and `mode='interval'`.

    Evaluates the SAME compiled lattice (`state_specs`, `subsets`, `state_rents`, `roots`)
    across cold (`scope_residual_value`), compiled (`_eval_compiled_structure`), and
    dormant interval (`_interval_eval_compiled_structure`) callers without myopic regret gates.
    """
    if mode == 'interval':
        if compiled.get('empty') or h_max <= 0 or h_min <= 0 or max_visits <= 0 or not compiled.get('roots'):
            return dict(root_bounds={}, base_p0_idx=-1, p0_after_by_src={})
        rents = compiled['state_rents']
        feas0_indices = [int(i) for i in compiled['feas0_indices']]
        visit_feas0 = [pred_visit_menu[i] for i in feas0_indices]
        base_p0 = max(visit_feas0, key=lambda p: p.value({}))
        base_p0_idx = pred_visit_menu.index(base_p0)
        subsets = {int(k): [int(x) for x in v] for k, v in compiled['subsets'].items()}
        active_caps = [int(c) for c in compiled['active_caps']]
        num_rows = len(pred_rows)

        cp_bounds = []
        for c in active_caps:
            if c == 1:
                cp_bounds.append((max(F(0), F(1) - F(wide_max)), min(F(1), F(1) - F(wide_min))))
            else:
                cp_bounds.append((max(F(0), F(wide_min)), min(F(1), F(wide_max))))
        q_min = [[cp_bounds[ci][0] * F(rw_min[ri]) for ri in range(num_rows)] for ci in range(len(active_caps))]
        q_max = [[cp_bounds[ci][1] * F(rw_max[ri]) for ri in range(num_rows)] for ci in range(len(active_caps))]
        fee_cache = {}

        def _event_payoff(prog, cap_val, r_idx, cal_map):
            s_r, n_r, _ = pred_rows[r_idx]
            got = min(prog.width, N_BLOCK * cap_val)
            fk1 = (prog.width, got)
            if fk1 not in fee_cache:
                fee_cache[fk1] = contact_fees(P, dim, prog.width, got, shadow=shadow)[1]
            late, _ = contact_outcome(prog.source, prog.width, got, s_r, n_r)
            succ = late is not None
            l_len = late or 0
            fk2 = (l_len, l_len)
            if fk2 not in fee_cache:
                fee_cache[fk2] = contact_fees(P, dim, l_len, l_len, shadow=shadow)[1]
            sc = (cal_map.get(r_idx, F(0)) / price) if (succ and prog.edit) else F(0)
            return (reward / price) * int(succ) - F(fee_cache[fk1] + fee_cache[fk2]) - F(P.EDIT * int(prog.edit)) + sc

        def _diff_interval(p_cand, cand_idx, p_ref, ref_idx, cal_map):
            if cand_idx == ref_idx:
                return F(0), F(0)
            lo, hi = F(0), F(0)
            for ci, cap_val in enumerate(active_caps):
                for ri in range(num_rows):
                    delta = _event_payoff(p_cand, cap_val, ri, cal_map) - _event_payoff(p_ref, cap_val, ri, cal_map)
                    if delta >= 0:
                        lo += q_min[ci][ri] * delta
                        hi += q_max[ci][ri] * delta
                    else:
                        lo += q_max[ci][ri] * delta
                        hi += q_min[ci][ri] * delta
            return lo, hi

        def _post_mass_bounds(post_obj):
            agg_lo, agg_hi = {}, {}
            if revoke_after_use:
                pi = int(post_obj)
                if pi >= 0:
                    agg_lo[pi] = F(1)
                    agg_hi[pi] = F(1)
                return tuple(sorted(agg_lo.items())), tuple(sorted(agg_hi.items()))
            for ci in range(len(active_caps)):
                row_posts = post_obj[ci]
                for ri in range(num_rows):
                    pi = int(row_posts[ri])
                    if pi >= 0:
                        agg_lo[pi] = agg_lo.get(pi, F(0)) + q_min[ci][ri]
                        agg_hi[pi] = agg_hi.get(pi, F(0)) + q_max[ci][ri]
            return tuple(sorted(agg_lo.items())), tuple(sorted(agg_hi.items()))

        def _dec_score_map(d):
            return {int(k): F(v) for k, v in d.items()}

        p0_after_by_src = {}
        state_opts = {}
        for k_str, spec in compiled['state_specs'].items():
            si = int(k_str)
            cal_base = _dec_score_map(spec['cal_base'])
            opts = []
            for no_idx in feas0_indices:
                p_no = pred_visit_menu[no_idx]
                im_lo, im_hi = _diff_interval(p_no, no_idx, base_p0, base_p0_idx, cal_base)
                ps_lo, ps_hi = _post_mass_bounds(spec['post_no'][str(no_idx)])
                opts.append(('act', im_lo, im_hi, ps_lo, ps_hi))

            # No myopic regret gate: all compiled reachable recipes are unconditionally legal (`guar_gate=True`).
            for rspec in spec['recipe_specs']:
                vfee_r = int(rspec['vfee'])
                feas_after_idx = [int(i) for i in rspec['feas_after_indices']]
                feas_after = [pred_visit_menu[i] for i in feas_after_idx]
                if not feas_after:
                    continue
                p0_after = max(feas_after, key=lambda p: p.value({}))
                p0_after_idx = pred_visit_menu.index(p0_after)
                p0_after_by_src[rspec['src']] = int(p0_after_idx)
                br_specs = []
                for prob_s, _kn_s, cal_s, post_yes in rspec['branches']:
                    prob_x = F(prob_s)
                    cal_x = _dec_score_map(cal_s)
                    ch_x = []
                    for yes_idx in feas_after_idx:
                        p_yes = pred_visit_menu[yes_idx]
                        d_lo, d_hi = _diff_interval(p_yes, yes_idx, p0_after, p0_after_idx, cal_x)
                        py_lo, py_hi = _post_mass_bounds(post_yes[str(yes_idx)])
                        ch_x.append((d_lo, d_hi, py_lo, py_hi))
                    br_specs.append((prob_x, tuple(ch_x)))
                opts.append(('ver', -F(vfee_r), tuple(br_specs)))
            state_opts[si] = opts
            if meter is not None:
                meter.spend(max(1, len(opts)), 'interval_opt_setup')

        depth = 1 if revoke_after_use else int(max_visits)
        num_states = int(compiled['num_states'])
        p_lo, p_hi = F(p_min), F(p_max)

        # k = 1 exact stationary affine-endpoint backup across t = 1..h_max
        prev_L = {si: [F(0)] * (h_max + 1) for si in range(num_states)}
        prev_U = {si: [F(0)] * (h_max + 1) for si in range(num_states)}
        for si in range(num_states):
            if meter is not None:
                meter.spend(1, 'interval_visit_first')
            r_s = F(rents[si])
            opts_s = state_opts.get(si, ())
            m_L, m_U = F(0), F(0)
            first_set = False
            for opt in opts_s:
                if opt[0] == 'act':
                    _, im_lo, im_hi, _ps_lo, _ps_hi = opt
                    v_lo, v_hi = im_lo, im_hi
                else:
                    _, base_g, br_specs = opt
                    v_lo = base_g + sum((px * max(d_lo for d_lo, _, _, _ in ch_x) for px, ch_x in br_specs), F(0))
                    v_hi = base_g + sum((px * max(d_hi for _, d_hi, _, _ in ch_x) for px, ch_x in br_specs), F(0))
                if not first_set or v_lo > m_L:
                    m_L = v_lo
                if not first_set or v_hi > m_U:
                    m_U = v_hi
                first_set = True
            for t in range(1, h_max + 1):
                v_prev_L, v_prev_U = prev_L[si][t - 1], prev_U[si][t - 1]
                gL_lo = p_lo * m_L - r_s + (F(1) - p_lo) * v_prev_L
                gL_hi = p_hi * m_L - r_s + (F(1) - p_hi) * v_prev_L
                prev_L[si][t] = max(F(0), min(gL_lo, gL_hi))
                gU_lo = p_lo * m_U - r_s + (F(1) - p_lo) * v_prev_U
                gU_hi = p_hi * m_U - r_s + (F(1) - p_hi) * v_prev_U
                prev_U[si][t] = max(F(0), max(gU_lo, gU_hi))

        changed_u = {si for si in range(num_states) if any(x != 0 for x in prev_U[si])}
        changed_l = {si for si in range(num_states) if any(x != 0 for x in prev_L[si])}
        changed_any = changed_u | changed_l
        if depth >= 2 and changed_any:
            parents = {si: set() for si in range(num_states)}
            for si in range(num_states):
                if meter is not None:
                    meter.spend(1, 'interval_dependencies')
                for opt in state_opts.get(si, ()):
                    if opt[0] == 'act':
                        for dst, m_hi in opt[4]:
                            if m_hi > 0:
                                for sub in subsets[dst]:
                                    parents[sub].add(si)
                    else:
                        for _px, ch_x in opt[2]:
                            for _d_lo, _d_hi, _py_lo, py_hi in ch_x:
                                for dst, m_hi in py_hi:
                                    if m_hi > 0:
                                        for sub in subsets[dst]:
                                            parents[sub].add(si)
            for _k in range(2, depth + 1):
                dirty = {si for u in changed_any for si in parents[u]}
                if not dirty:
                    break
                cur_L = {si: list(prev_L[si]) for si in range(num_states)}
                cur_U = {si: list(prev_U[si]) for si in range(num_states)}
                changed_any = set()
                for si in sorted(dirty):
                    if meter is not None:
                        meter.spend(h_max, 'interval_step_clock')
                    r_s = F(rents[si])
                    opts_s = state_opts.get(si, ())
                    for t in range(1, h_max + 1):
                        m_L, m_U = None, None
                        for opt in opts_s:
                            if opt[0] == 'act':
                                _, im_lo, im_hi, ps_lo, ps_hi = opt
                                v_lo = im_lo + sum(
                                    (m * max((prev_L[sub][t - 1] for sub in subsets[dst]), default=F(0)) for dst, m in ps_lo),
                                    F(0),
                                )
                                v_hi = im_hi + sum(
                                    (m * max((prev_U[sub][t - 1] for sub in subsets[dst]), default=F(0)) for dst, m in ps_hi),
                                    F(0),
                                )
                            else:
                                _, base_g, br_specs = opt
                                v_lo = base_g + sum(
                                    (px * max(
                                        d_lo + sum(
                                            (m * max((prev_L[sub][t - 1] for sub in subsets[dst]), default=F(0)) for dst, m in py_lo),
                                            F(0),
                                        )
                                        for d_lo, _d_hi, py_lo, _py_hi in ch_x
                                    ) for px, ch_x in br_specs),
                                    F(0),
                                )
                                v_hi = base_g + sum(
                                    (px * max(
                                        d_hi + sum(
                                            (m * max((prev_U[sub][t - 1] for sub in subsets[dst]), default=F(0)) for dst, m in py_hi),
                                            F(0),
                                        )
                                        for _d_lo, d_hi, _py_lo, py_hi in ch_x
                                    ) for px, ch_x in br_specs),
                                    F(0),
                                )
                            if m_L is None or v_lo > m_L:
                                m_L = v_lo
                            if m_U is None or v_hi > m_U:
                                m_U = v_hi
                        if m_L is None:
                            m_L = F(0)
                        if m_U is None:
                            m_U = F(0)
                        v_prev_L, v_prev_U = cur_L[si][t - 1], cur_U[si][t - 1]
                        gL_lo = p_lo * m_L - r_s + (F(1) - p_lo) * v_prev_L
                        gL_hi = p_hi * m_L - r_s + (F(1) - p_hi) * v_prev_L
                        cur_L[si][t] = max(F(0), min(gL_lo, gL_hi))
                        gU_lo = p_lo * m_U - r_s + (F(1) - p_lo) * v_prev_U
                        gU_hi = p_hi * m_U - r_s + (F(1) - p_hi) * v_prev_U
                        cur_U[si][t] = max(F(0), max(gU_lo, gU_hi))
                    if cur_L[si] != prev_L[si] or cur_U[si] != prev_U[si]:
                        changed_any.add(si)
                prev_L, prev_U = cur_L, cur_U

        root_bounds = {}
        for root_idx, root_rent, root_srcs in compiled['roots']:
            ri = int(root_idx)
            rr = F(int(root_rent))
            root_bounds[tuple(root_srcs)] = (-rr + prev_L[ri][h_min], -rr + prev_U[ri][h_max])
        return dict(
            root_bounds=root_bounds,
            base_p0_idx=int(base_p0_idx),
            p0_after_by_src=p0_after_by_src,
        )

    # Exact mode
    if 'native_options' in compiled:
        opts = compiled['native_options']
        h = compiled['depth']
        if allow_fold:
            # Exact projection of the SAME visit recurrence for a finite
            # native reply tree: p=1, rent=0, singleton subsets. Children
            # were compiled before parents and h is at least every path
            # depth. No waiting or recurrent transition can contribute.
            # The compiler's potential retains mandatory negative suffixes.
            top = {}
            for i, choices in opts.items():
                meter.spend(1, 'visit_native_fold')
                def child(post):
                    if post not in top:
                        raise ValueError('native reply tree is not topologically ordered')
                    return top[post]
                top[i] = max(F(0), max(_choice_with_continuation(ch, child)
                                       for ch in choices))
            values = {name: top[i] - shift for i, shift, name in compiled['roots']}
        else:
            # Keep the original full layered calculation as an exact
            # independent reduction control; do not change the live menu.
            layers = _visit_layers(opts, dict.fromkeys(opts, 0), {i: (i,) for i in opts},
                                   h, F(1), meter, compress=True)
            top = _advance_visit(layers, h, [])
            values = {name: top[i][-1] - shift for i, shift, name in compiled['roots']}
        return dict(values=values, action=max(values, key=values.get, default=None))
    if compiled.get('empty') or eff_h <= 0 or max_visits <= 0 or not compiled.get('roots'):
        empty_exact = dict(value=F(0), best_surplus=F(0), best_srcs=())
        return empty_exact if return_dp_bundle else (F(0), ())
    canonical, rents, subsets = _build_exact_lattice_options(
        compiled, pred_rows, pred_visit_menu, pred_wide, price, comparison,
        revoke_after_use=revoke_after_use, allow_kernel_merge=allow_kernel_merge, meter=meter,
    )
    ub_params = _choice_upper_bound_params(canonical, rents, subsets) if return_dp_bundle else None
    state_meta = {} if return_dp_bundle else None
    layers = _visit_layers(
        canonical, rents, subsets, eff_h, F(p_match), meter,
        compress=allow_fold, state_meta=state_meta, ub_params=ub_params,
    )
    values = []
    depth = 1 if revoke_after_use else int(max_visits)
    top = _advance_visit(layers, depth, values)
    best_surplus = F(0)
    best_srcs = ()
    for root_idx, root_rent, root_srcs in compiled['roots']:
        val = top[int(root_idx)][-1]
        net = -F(int(root_rent)) + val
        if rent_frontier is not None and net > rent_frontier.get(int(root_rent),(0,()))[0]:
            rent_frontier[int(root_rent)] = net,tuple(root_srcs)
        if net > best_surplus:
            best_surplus = net
            best_srcs = tuple(root_srcs)
    if return_dp_bundle:
        return dict(
            value=top[int(root_state_idx)][-1],
            best_surplus=best_surplus,
            best_srcs=best_srcs,
            layers=layers,
            values=values,
            ub_params=ub_params,
            state_meta=state_meta,
            layer_d=top,
        )
    return best_surplus, best_srcs


def _verify_bellman_monotonicity_premises(
    pred_visit_menu, est_visit_wallet, comparison, price,
    emp_cur, sup_cur, st_sample, avail_p_cur, p0_cur,
):
    """Verify the exact mathematical premises under which `bellman_continuation_monotone_in_scores`
    and `regime_b_bellman_box_sound` hold for the true Python fixed-menu continuation solver:
      1. `price > 0`;
      2. Every feasible base action and post-verify action has nonnegative effects `e >= 0`;
      3. Every reference baseline (`pred_base_p0`, `pred_p0_after`, `p0_cur`) has identically zero effects `e == 0`;
      4. Calibration slope `1 / (1 + support)` is strictly positive for all source records;
      5. Action menu is fixed (no score-dependent regret gating exists in the unified kernel).
    """
    if F(price) <= 0:
        return False
    if any(e < 0 for p in avail_p_cur for e in p.effects) or any(e != 0 for e in p0_cur.effects):
        return False
    pred_feas0 = [p for p in pred_visit_menu if p.need <= est_visit_wallet - comparison]
    if not pred_feas0:
        return False
    pred_base_p0 = max(pred_feas0, key=lambda p: p.value({}))
    if any(e < 0 for p in pred_feas0 for e in p.effects) or any(e != 0 for e in pred_base_p0.effects):
        return False
    for entry in st_sample:
        src_e, kind_e, _sp_e, _sc_e, _cal_e, vfee_e = entry
        sup_e = int(sup_cur.get(src_e, 0))
        dist_e = emp_cur.get(src_e, ())
        cal_slope = F(1, 1 + sup_e) if (sup_e >= 2 and dist_e) else F(1)
        if cal_slope <= 0:
            return False
        if kind_e == 'recipe':
            feas_a = [p for p in pred_visit_menu if p.need <= est_visit_wallet - vfee_e - comparison]
            if feas_a:
                p0_a = max(feas_a, key=lambda p: p.value({}))
                if any(e < 0 for p in feas_a for e in p.effects) or any(e != 0 for e in p0_a.effects):
                    return False
    return True


def _eval_compiled_structure(
    compiled, pred_rows, pred_visit_menu, pred_wide, price, comparison,
    eff_h, max_visits, p_match, meter, *,
    revoke_after_use=False, allow_fold=True, allow_kernel_merge=True,
):
    """Thin wrapper delegating exact compiled evaluation to unified `_eval_scope_lattice`."""
    return _eval_scope_lattice(
        compiled, pred_rows, pred_visit_menu, pred_wide, price, comparison,
        mode='exact', eff_h=eff_h, max_visits=max_visits, p_match=p_match,
        revoke_after_use=revoke_after_use, allow_fold=allow_fold,
        allow_kernel_merge=allow_kernel_merge, meter=meter,
    )


def verify_partition_cells(branch_policy: dict, scores_list, meter=None):
    """V21.9 / V21.1 / GOB metered action-quotient cell lookup over continuous realized scores.

    Checks `scores_list` against pre-certified `affine_halfspace` (Regime A) or
    `monotone_box` (Regime B) cells without re-solving the continuation DP.
    """
    cells = branch_policy.get('partition_cells') or ()
    if not cells:
        return None, 0
    s_vec = [F(x) for x in scores_list]
    checked = 0
    for cell in cells:
        checked += 1
        if meter is not None:
            meter.spend(1, 'verify_partition_guard')
        kind = cell.get('kind')
        if kind == 'affine_halfspace':
            if len(s_vec) < len(cell.get('weights', ())):
                continue
            ok = True
            for g in cell.get('guards', ()):
                lhs = F(g['dc']) + sum(
                    (F(dw) * s_vec[k] for k, dw in enumerate(g['dw'])),
                    F(0),
                )
                if lhs < F(0) or (lhs == F(0) and not g.get('allow_tie', False)):
                    ok = False
                    break
            if ok:
                val = F(cell['c_tot']) + sum(
                    (F(w) * s_vec[k] for k, w in enumerate(cell['weights'])),
                    F(0),
                )
                return dict(
                    cell=cell,
                    action_idx=int(cell['action_idx']),
                    action=list(cell['action']),
                    regime='affine_halfspace',
                    exact_value=str(val),
                    value_bounds=[str(val), str(val)],
                ), checked
        elif kind == 'monotone_box':
            lo = cell.get('lower', ())
            hi = cell.get('upper', ())
            if len(s_vec) != len(lo):
                continue
            if all(F(lo[k]) <= s_vec[k] <= F(hi[k]) for k in range(len(lo))):
                qb = cell.get('q_bounds', ['0', '0'])
                return dict(
                    cell=cell,
                    action_idx=int(cell['action_idx']),
                    action=list(cell['action']),
                    regime='monotone_box',
                    exact_value=None,
                    value_bounds=[str(qb[0]), str(qb[1])],
                ), checked
    return None, checked


def evaluate_verified_branch_point(
    *, P, dim, shadow, unit, price, reward, floor, comparison, wallet,
    recent_grant_headroom, rows, wide_permille, prior_model, goals,
    current_proposal, current_direction, editable, scope_counts,
    settled_samples, explore_spent, censor_streaks, public_seed_tag,
    menu, branch_policy, scores_list, revoke_after_use=False,
    allow_fold=True, allow_kernel_merge=True, max_visits=RENEWAL_MAX_VISITS,
    meter=None,
):
    """Evaluate exact conditional `Q_j(s) = imm_j(s) + fut_j(s)` at ONE realized `scores_list` point `s`.

    Used both for paid local recertification on a Regime B boundary cell miss (`meter` provided)
    and for post-commit 5-axis equivalence auditing (`meter` isolated).
    """
    ctx = branch_policy.get('recertify_context')
    if not ctx:
        return None
    price = F(price)
    reward = F(reward)
    wide_frac = F(int(wide_permille), 1000)
    alphabet_sources = sorted({s for s, _, _ in rows})
    alphabet = sorted({pack([s, d]) for s in alphabet_sources for d in ('d0_neg', 'd0_pos')})
    uneditable_prior = int(scope_counts.get('uneditable', 0))
    edit_prior_sum = sum(int(scope_counts.get(a, 0)) for a in alphabet)
    total_prior = edit_prior_sum + uneditable_prior
    p_match0 = F(
        1 + int(scope_counts.get(pack([current_proposal, current_direction]), 0)),
        max(1, len(alphabet)) + total_prior,
    )
    pred_rows, pred_wide = transport_public_step(prior_model, goals, wide_permille, rows)
    pred_visit_menu = public_programs(P, pred_rows, pred_wide, dim, True, price, reward, floor,
                                      effect_prefix=menu[0].effect_prefix)
    est_visit_wallet = min(int(P.CAP), max(int(wallet), int(wallet) + max(0, int(recent_grant_headroom or 0))))
    m_work = meter if meter is not None else ComputeMeter(10**7)

    src_v = str(ctx['src_v'])
    span_v = int(ctx['span_v'])
    form_mode = str(ctx['form_mode'])
    coupled_h_cur = int(ctx['coupled_h_cur'])
    v_depth = max(1, int(ctx.get('visit_depth', 1)))
    cur_rent = int(ctx['cur_rent'])
    ver_fee = int(ctx['ver_fee'])
    form_rent = int(ctx['form_rent'])
    irrev_base = F(ctx['irrev_base'])
    avail_idx = [int(i) for i in ctx['avail_idx']]
    p0_base_val = menu[int(ctx['p0_base_idx'])]

    emp_cur,sup_cur,births,_ = _birth_support(
        settled_samples,current_proposal,current_direction,alphabet_sources,editable,
        explore_spent,censor_streaks,public_seed_tag,open_support=ctx.get('open_support',False))

    def _birth_dist(s_rev):
        return births.get(s_rev,())

    other_entries = []
    for item in ctx.get('sub_cur_other', ()):
        other_entries.append((
            str(item[0]), str(item[1]), int(item[2]),
            tuple(F(x) for x in item[3]), tuple(F(x) for x in item[4]), int(item[5]),
        ))
    s_tup = tuple(F(x) for x in scores_list)
    cal_v = _calibrated_scores_for_record(s_tup, emp_cur.get(src_v, ()), sup_cur.get(src_v, 0))
    ver_entry = (src_v, 'quotient', span_v, s_tup, cal_v, 0)
    st_pt = tuple(sorted([*other_entries, ver_entry], key=lambda x: x[0]))
    _kn_pt, cal_map_pt, _ = _known_and_cal_from_state(st_pt, rows)
    # Match `solve_renewal_cut` line 3556: verified current-scope immediate action uses RAW realized
    # measurement `s_tup`, while `cal_v` in `ver_entry` governs post-reveal continuation.
    for r_i, (sr, nr, _) in enumerate(rows):
        if sr == src_v and nr <= span_v:
            cal_map_pt[r_i] = _score_from_tuple(s_tup, nr)

    dp_memo_pt = {}
    tail_cache_pt = {}

    def _eval_action_tail(act_prog):
        terms, exp_now_fee = build_post_reveal_terms(
            st_pt, act_prog, rows, wide_frac,
            revoke_after_use=revoke_after_use, form_mode=form_mode,
            birth_dist_fn=_birth_dist, sup_map=sup_cur, emp_cur=emp_cur,
            max_visits=max_visits, coupled_h_cur=coupled_h_cur, unit=unit,
        )
        fut_v = -exp_now_fee
        post_sig_items = []
        for key, mass in sorted(terms.items(), key=lambda kv: str(kv[0])):
            if key not in tail_cache_pt:
                joint, time, limit, cold_src = key
                dist_arg = emp_cur if cold_src is None else {**emp_cur, cold_src: _birth_dist(cold_src)}
                tail_cache_pt[key] = scope_residual_value(
                    joint, time, min(v_depth, limit), p_match0, pred_rows, pred_visit_menu, pred_wide,
                    price, comparison, est_visit_wallet, dist_arg, time, m_work,
                    revoke_after_use=revoke_after_use, allow_fold=allow_fold, memo=dp_memo_pt,
                    allow_kernel_merge=allow_kernel_merge,
                )
            fut_v += mass * tail_cache_pt[key]
            post_sig_items.append((
                tuple((e[0], e[1], int(e[2])) for e in key[0]),
                int(key[1]), int(key[2]), str(mass),
            ))
        return fut_v, exp_now_fee, pack(post_sig_items)

    sw_pt_cache = {}
    best_item = None
    q_by_idx = {}
    post_sig_by_idx = {}
    for idx_j in avail_idx:
        p_j = menu[idx_j]
        imm_j = (p_j.current_value(cal_map_pt) - p0_base_val.current_value(cal_map_pt)) / price - F(cur_rent + ver_fee + form_rent)
        sw_k = (p_j.source, p_j.width)
        if allow_kernel_merge and sw_k in sw_pt_cache:
            fut_j, exp_now_j, psig_j = sw_pt_cache[sw_k]
        else:
            fut_j, exp_now_j, psig_j = _eval_action_tail(p_j)
            if allow_kernel_merge:
                sw_pt_cache[sw_k] = (fut_j, exp_now_j, psig_j)
        q_j = imm_j + fut_j
        irrev_j = irrev_base + exp_now_j
        q_by_idx[int(idx_j)] = q_j
        post_sig_by_idx[int(idx_j)] = psig_j
        rk = (q_j, -irrev_j, -int(idx_j))
        if best_item is None or rk > best_item[0]:
            best_item = (rk, int(idx_j), q_j, psig_j)

    _, best_idx, best_q, best_psig = best_item
    return dict(
        action_idx=best_idx,
        action=list(menu[best_idx].action()),
        q_value=str(best_q),
        post_sig=best_psig,
        q_by_idx={str(k): str(v) for k, v in q_by_idx.items()},
        post_sig_by_idx={str(k): v for k, v in post_sig_by_idx.items()},
    )


def _interval_eval_compiled_structure(
    compiled, P, dim, shadow, reward, pred_rows, pred_visit_menu,
    wide_min, wide_max, rw_min, rw_max, price, comparison,
    h_min, h_max, max_visits, p_min, p_max, meter, *,
    revoke_after_use=False, allow_kernel_merge=True,
):
    """Thin wrapper delegating interval Bellman evaluation to unified `_eval_scope_lattice`."""
    return _eval_scope_lattice(
        compiled, pred_rows, pred_visit_menu, pred_wide=wide_min, price=price, comparison=comparison,
        mode='interval', P=P, dim=dim, shadow=shadow, reward=reward,
        wide_min=wide_min, wide_max=wide_max, rw_min=rw_min, rw_max=rw_max,
        h_min=h_min, h_max=h_max, max_visits=max_visits, p_min=p_min, p_max=p_max,
        revoke_after_use=revoke_after_use, allow_kernel_merge=allow_kernel_merge, meter=meter,
    )


def _certify_dormant_lease(
    compiled, kept_srcs, P, dim, shadow, reward, pred_rows, pred_visit_menu, pred_wide,
    price, comparison, eff_h_sc, max_visits, count_sc, alpha_len, total_prior, lease_len,
    meter, *, revoke_after_use=False, allow_kernel_merge=True,
):
    """Build V21.32 dormant survival lease certificate distinguishing `dormant_exact_dominant`
    from `dormant_positive_acceptable` (honestly gated by remaining `meter` work budget).
    """
    if compiled.get('empty') or not compiled.get('roots'):
        return None
    kept_key = tuple(kept_srcs)
    eff_lease = max(1, int(lease_len))
    p_max = F(1 + int(count_sc), max(1, int(alpha_len)) + int(total_prior))
    p_min = F(1 + int(count_sc), max(1, int(alpha_len)) + int(total_prior) + eff_lease)
    h_max = max(1, int(eff_h_sc))
    h_min = max(1, int(eff_h_sc) - eff_lease)
    tot_w = sum(r[2] for r in pred_rows)
    cur_rw = [F(r[2], tot_w) for r in pred_rows]
    w_cur = F(pred_wide)

    num_states = int(compiled['num_states'])
    depth = 1 if revoke_after_use else int(max_visits)
    est_opts = sum(
        max(1, len(compiled['feas0_indices']) + len(sp['recipe_specs']))
        for sp in compiled['state_specs'].values()
    )
    est_box_w = est_opts + num_states * (2 + max(0, depth - 1) * h_max)
    rem_w = int(getattr(meter, 'remaining_active', 10**7))
    if rem_w < est_box_w + 24:
        return None

    eps = F(35, 1000)
    box_adapt = (
        max(F(1, 1000), w_cur - eps) if F(0) < w_cur < F(1) else w_cur,
        min(F(999, 1000), w_cur + eps) if F(0) < w_cur < F(1) else w_cur,
        [max(F(0), rw - eps) for rw in cur_rw],
        [min(F(1), rw + eps) for rw in cur_rw],
    )
    box_exact = (w_cur, w_cur, list(cur_rw), list(cur_rw))
    boxes = [box_adapt, box_exact] if rem_w >= 2 * est_box_w + 24 else [box_exact]

    chosen = None
    for w_lo, w_hi, rw_lo, rw_hi in boxes:
        if int(getattr(meter, 'remaining_active', 10**7)) < est_box_w + 24:
            break
        iev = _interval_eval_compiled_structure(
            compiled, P, dim, shadow, reward, pred_rows, pred_visit_menu,
            w_lo, w_hi, rw_lo, rw_hi, price, comparison,
            h_min, h_max, max_visits, p_min, p_max, meter,
            revoke_after_use=revoke_after_use, allow_kernel_merge=allow_kernel_merge,
        )
        rb = iev['root_bounds']
        l_kept, u_kept = rb.get(kept_key, (F(0), F(0)))
        rival_u = max([F(0)] + [u_v for k_r, (_l_v, u_v) in rb.items() if k_r != kept_key])
        if l_kept > rival_u and l_kept > F(0):
            grade = 'dormant_exact_dominant'
        elif l_kept > F(0):
            grade = 'dormant_positive_acceptable'
        else:
            grade = 'dormant_ambiguous'
        chosen = dict(
            dormant_grade=grade,
            p_min=str(p_min),
            p_max=str(p_max),
            h_min=int(h_min),
            h_max=int(h_max),
            wide_min=str(w_lo),
            wide_max=str(w_hi),
            rw_min=[str(x) for x in rw_lo],
            rw_max=[str(x) for x in rw_hi],
            base_p0_idx=int(iev['base_p0_idx']),
            p0_after_by_src={k: int(v) for k, v in iev['p0_after_by_src'].items()},
            surplus_lb=str(l_kept),
            surplus_ub=str(u_kept),
            rival_ub=str(rival_u),
            root_bounds={pack(list(k_r)): [str(lv), str(uv)] for k_r, (lv, uv) in rb.items()},
        )
        if grade == 'dormant_exact_dominant':
            break
    return chosen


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
                public_programs(P, list(r_rows), F(int(w_pm), 1000), dim, bool(ed_flag), price, reward, floor,
                                effect_prefix=menu[0].effect_prefix)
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
        # The actual first receipt may have a known settlement refund.
        # Later hypothetical clocks use their own full-tariff menu.
        c_menu = tuple(menu) if h_rem==horizon else _menu_for(c_rows,c_wide,ed_s)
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
                            ed_cash = (P.EDIT if p.receipt_debit is None else p.receipt_debit)*int(ed_req)
                            imm_val = p.current_value(cal_br) / price - F(f_rent)
                            fut_val = F(0)
                            by_k_br = {o[0]: o for o in st_br}
                            for cap, p_cap in cap_w:
                                got = min(w_req, N_BLOCK * cap)
                                _, e_deb = contact_fees(P, dim, w_req, got, shadow=shadow)
                                for s_rev, n_rev, w_rev in c_rows:
                                    b_mass = p_cap * F(w_rev, total_w)
                                    late, replay_work = contact_outcome(src_req, w_req, got, s_rev, n_rev,
                                                                        effect_prefix=p.effect_prefix)
                                    comp_here = late is not None
                                    _, l_deb = contact_fees(P, dim, late or 0, late or 0, shadow=shadow)
                                    rfee = (replay_work + unit - 1) // unit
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


def solve_renewal_cut(*args, **kwargs):
    if args and isinstance(args[0], NativeCut):
        cut, = args
        meter = kwargs['meter']
        folded = kwargs.get('allow_fold', True)
        compiled = _native_scope(cut, meter, contract_terminal=folded and kwargs.get('contract_terminal',True))
        return _eval_scope_lattice(compiled, (), (), 0, F(1), 0, meter=meter, allow_fold=folded)
    joint_method_choice = kwargs.pop('joint_method_choice', False)
    offer_sink=kwargs.pop('offer_sink',None)
    if not joint_method_choice:
        plan=_solve_proposal_cut(*args, **kwargs)
        if offer_sink is not None:
            offer_sink.append(plan)
        return plan
    # Each offer is a COMPLETE downstream plan on the same public
    # initial cut. Never grant the method a separate wallet or escrow.
    meter=kwargs['meter']
    incumbent=_solve_proposal_cut(*args, **kwargs)
    if offer_sink is not None:
        offer_sink.append(incumbent)
    method=incumbent['method']
    if not (method['cash_outlay'] or method['keep_org'] is not None or method['birth']):
        incumbent['method_competition']=dict(status='no_optional_method_offer',evaluated=1)
        return incumbent
    if not meter.remaining_active:
        incumbent['method_competition']=dict(status='budget_unresolved',evaluated=1,
                                            joint_upper=None)
        incumbent['stop_detail']=dict(incumbent.get('stop_detail',{}),
            whole_method_status='budget_unresolved',certificate_scope='conditional_method_plan')
        return incumbent
    try:
        meter.spend(1,'whole_method_rival')
        rival=_solve_proposal_cut(*args, **dict(kwargs,coverage_method_disabled=True))
    except BudgetExhausted:
        incumbent['method_competition']=dict(status='budget_unresolved',evaluated=1,
                                            joint_upper=None)
        incumbent['stop_detail']=dict(incumbent.get('stop_detail',{}),
            whole_method_status='budget_unresolved',certificate_scope='conditional_method_plan')
        incumbent['work_by_op']=dict(meter.by_op)
        return incumbent
    # The two whole plans must come from the same physical cut. A
    # protected in-flight origin kept by the first plan is not an
    # optional resource for its rival to destroy.
    pins=set(kwargs.get('pinned_case_keys') or ())
    protected={o.key for o in incumbent['kept_orgs']} & pins
    if not protected <= {o.key for o in rival['kept_orgs']}:
        incumbent['method_competition']=dict(status='rival_lost_protected_dependency',evaluated=2)
        incumbent['work_by_op']=dict(meter.by_op)
        return incumbent
    if offer_sink is not None:
        offer_sink.append(rival)
    answer=select_whole_method_successor(incumbent,rival)
    answer['work_by_op']=dict(meter.by_op)
    return answer


def select_whole_method_successor(method_plan,direct_plan):
    """Compare complete downstream plans, not independently ranked roles.

    Both totals are in the existing active residual cash units relative
    to the same P0; the current method debit is not in that residual.
    Future method savings have no joint lower witness here. Keep their
    modeled optimistic allowance separate from the conservative ranking.
    These are surrogate intervals, not bounds on realized world utility.
    """
    def interval(plan):
        method=plan['method']
        debit=F(method['cash_outlay'])
        lo=F(plan['total_value'])-debit
        bounds=plan.get('value_bounds') or (None,None)
        hi=(max(F(bounds[1]),F(plan['total_value']))
            +max(F(0),F(method.get('res_value',0)))) if bounds[1] is not None else None
        return lo,hi
    ml,mu=interval(method_plan)
    dl,du=interval(direct_plan)
    choose_direct=dl>=ml
    selected=direct_plan if choose_direct else method_plan
    separated=(dl>mu if choose_direct and mu is not None else
               ml>du if not choose_direct and du is not None else False)
    selected=dict(selected)
    selected['method_competition']=dict(
        status='separated_surrogate_intervals' if separated else 'conservative_overlap',
        evaluated=2, selected='direct' if choose_direct else 'method',
        method_lower=str(ml), method_optimistic=None if mu is None else str(mu),
        direct_lower=str(dl), direct_upper=None if du is None else str(du),
        method_action=method_plan['method']['action'],
        method_need=int(method_plan['plan_need']),direct_need=int(direct_plan['plan_need']),
        joint_lower=str(max(ml,dl)),
        joint_optimistic_upper=str(max(mu,du)) if mu is not None and du is not None else None)
    # The underlying solver certificate remains CONDITIONAL on one
    # method choice. Do not reinterpret it as a proof of global optimum.
    selected['stop_detail']=dict(selected.get('stop_detail',{}),
        whole_method_status=selected['method_competition']['status'],
        certificate_scope='conditional_selected_method')
    return selected


def _solve_proposal_cut(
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
    allow_kernel_merge=True, allow_economic_stop=True, pinned_case_keys=None,
    native_public_menu=False, material_slot_limit=None, material_completion_credit=0,
    coverage_method_disabled=False, joint_displacement=False, open_support=False,
):
    """Unified finite-horizon residual continuation solver at a proposal cut.

    Stage A contract: `wallet` is the guaranteed post-solver-fee cash lower bound
    (`wallet_now - escrow` when invoked from `_select_renewal`), `prefix=0` P0
    baseline is initialized before search, and every returned plan includes the
    full public conditional branch policy (`avail_idx`, `work_by_idx`, `branch_policy`,
    `branch_actions`) and worst-case post-solve cash demand `plan_need <= wallet`.

    Stage B/C contract: evaluates ALL legal actions jointly (`imm + future`),
    merges surviving and newborn `use_case` organizations into a joint post-state,
    uses compiled-structure vs exact-value certificates, tracks 4-way pruning,
    and dispatches `horizon <= 3` joint problems to exact multi-scope Bellman DP.

    Historical Confluence Stage 1 (Level 4/5):
      - Non-myopic visit-outcome action preservation (`_visit_step_outcomes` / `_eval_compiled_structure`);
      - GOB-12 temporary same-kernel mass aggregation (`allow_kernel_merge`);
      - V21.7/GOB-8 3-way stopping (`certified_exact`, `certified_economic`, `budget_exhausted`)
        starting from `depth=0` over true marginal cash increment `ceil((spent+w)/unit) - ceil(spent/unit)`,
        including incumbent self-improvement `U(best) - L(best)` and intra-branch alternatives.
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

    # V20.9 compares generating methods to their legal direct alternative.
    # GOB-8: the proof of dominance is itself paid, before lookup/formation.
    direct_exposure = False
    if native_public_menu and allow_fold:
        meter.spend(1, 'exposure_method_bound')
        if native_exposure_direct_dominates(rows, unit):
            direct_exposure = True
    # This is a local generation alternative. Do not disable other
    # residual, dormant-survival, or recertification consumers of use_method.
    use_coverage_method = use_method and not direct_exposure and not coverage_method_disabled

    # Forecast next public menu (0.065 hazard on demand & wide capacity) for future visit values.
    pred_rows, pred_wide = transport_public_step(prior_model, goals, wide_permille, rows)
    pred_visit_menu = public_programs(P, pred_rows, pred_wide, dim, True, price, reward, floor,
                                      effect_prefix=menu[0].effect_prefix)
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
        if material_slot_limit is not None:
            raise ValueError('physical material cap is supported by the native online cut, not this offline oracle')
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
            stop_kind='exact_joint_dp',
            completed_depth=int(horizon),
            dormant_cert_hits=0,
            dormant_wake_counts={},
            value_bounds=[str(exact_res['v_rel']), str(exact_res['v_rel'])],
            stop_detail=dict(certificate_scope='exact_joint_dp', depth_stopped=int(horizon)),
            kernel_merge_stats=dict(enabled=bool(allow_kernel_merge), merged_ver_branches=0, merged_post_terms=0),
            reason='exact_joint_short',
        )

    dp_memo = {}
    p0_idx = menu.index(p0_base)
    prune_counts = dict(infeasible=0, dominated=0, upper_bound=0, budget_unexplored=0)
    truncated_mid_search = False
    kernel_merge_stats = dict(enabled=bool(allow_kernel_merge), merged_ver_branches=0, merged_post_terms=0)

    pinned_keys_set = set(pinned_case_keys or ())
    pinned_orgs_all = [o for o in active_cases if getattr(o, 'key', None) in pinned_keys_set]
    if material_completion_credit not in (0,1) or (material_slot_limit is None and material_completion_credit):
        raise ValueError('invalid material completion credit')
    if material_slot_limit is not None:
        if material_slot_limit < len(active_cases):
            raise ValueError('slot budget must admit the existing candidate population')
        # Do not buy a new method at the expense of an in-flight pinned
        # case. It may still compete with unpinned cases in the same cut.
        use_coverage_method = use_coverage_method and material_slot_limit > len(pinned_orgs_all)

    # Group active `use_case` organizations by (proposal, direction) -> {source: org}.
    by_scope = {}
    for org in active_cases:
        p = org.payload
        dom = org.domain
        sc = (dom['proposal']['eq'], dom['direction']['eq'])
        by_scope.setdefault(sc, {})[p['source']] = org

    # Transaction-local shared material, not a persistent organization.
    empirical,support,births,explore_sources = _birth_support(
        settled_samples,current_proposal,current_direction,alphabet_sources,editable,
        explore_spent,censor_streaks,public_seed_tag,open_support=open_support)
    current_empirical = {s:(empirical[s],support[s]) for s in alphabet_sources}
    birth_material = {}

    # Depth=0 pre-search upper bound over all enhancements over funded P0 (`L(P0) = 0`).
    # Must run BEFORE `_eval_method_witness` and other-scope DP so provably non-paying
    # clocks stop immediately at depth=0 without wasting solver cash.
    if wallet - comparison >= p0_base.need and not pinned_orgs_all:
        meter.spend(1, 'd0_upper_bound')

        def _const_k_wait_ub(eff_h_val, p_val, g_per_visit, r_min, k_max):
            if eff_h_val <= 0 or k_max <= 0 or p_val <= 0:
                return F(0)
            miss_v = F(1) - p_val
            geom = (F(1) - miss_v ** eff_h_val) / p_val
            u_k = F(0)
            for _ in range(int(k_max)):
                if p_val * (g_per_visit + u_k) <= r_min:
                    u_k = F(0)
                else:
                    u_k = geom * (p_val * (g_per_visit + u_k) - r_min)
            return u_k

        # 1. Other scopes upper bound (pre-competition optimistic envelope)
        pred_visit_feas0 = [p for p in pred_visit_menu if p.need <= est_visit_wallet - comparison]
        pred_p0_feas = max(pred_visit_feas0, key=lambda p: p.value({})) if pred_visit_feas0 else None
        eff_h_other_max = min(max(0, int(horizon) - 1), max(0, int(budget_clocks) - 1))
        other_ub_total = F(0)
        for sc_d, orgs_map_d in by_scope.items():
            if sc_d == sigma0:
                continue
            if not pred_visit_feas0:
                continue
            p_m_d = _scope_prob(sc_d[0], sc_d[1])
            m_d, emp_d, _ = _build_use_state_for_orgs(orgs_map_d, sc_d[0], sc_d[1], settled_samples, unit)
            edit_thr_d = price * P.EDIT
            if all(e[1] == 'quotient' for e in m_d) and all(max(e[3]) <= edit_thr_d and max(e[4]) <= edit_thr_d for e in m_d):
                continue
            u_sc_src = {}
            span_sc_src = {}
            for e in m_d:
                src_e, kind_e, sp_e, _raw_e, cal_e, _vf_e = e
                span_sc_src[src_e] = sp_e
                if kind_e == 'quotient':
                    u_sc_src[src_e] = max(F(0), max(cal_e))
                else:
                    dist_e = emp_d.get(src_e, ())
                    u_sc_src[src_e] = max((max(F(0), max(sc_t)) for _, sc_t, _ in dist_e), default=F(1))
            g_sc_ub = F(0)
            for p_m in pred_visit_feas0:
                if not p_m.edit:
                    continue
                val_m = (p_m.base - pred_p0_feas.base) / price + sum(
                    ((p_m.effects[idx] / price) * u_sc_src[s]
                     for idx, (s, n, _) in enumerate(pred_rows)
                     if s in u_sc_src and n <= span_sc_src[s]),
                    F(0),
                )
                if val_m > g_sc_ub:
                    g_sc_ub = val_m
            v_sc_ub = _const_k_wait_ub(eff_h_other_max, p_m_d, g_sc_ub, F(1), 1 if revoke_after_use else max_visits)
            other_ub_total += max(F(0), v_sc_ub - F(1))

        # 2. Current scope sigma0 immediate + future upper bound
        orgs_cur_d0 = by_scope.get(sigma0, {})
        m_cur_d0, emp_cur_d0, sup_cur_d0 = _build_use_state_for_orgs(
            orgs_cur_d0, current_proposal, current_direction, settled_samples, unit,
        )
        u_imm_src = {}
        span_imm_src = {}
        for e in m_cur_d0:
            src_e, kind_e, sp_e, _raw_e, cal_e, _vf_e = e
            span_imm_src[src_e] = sp_e
            if kind_e == 'quotient':
                u_imm_src[src_e] = max(F(0), max(cal_e))
            else:
                dist_e = emp_cur_d0.get(src_e, ())
                u_imm_src[src_e] = max((max(F(0), max(sc_t)) for _, sc_t, _ in dist_e), default=F(0))
        imm_ub_cur = F(0)
        if u_imm_src:
            for p_b in feasible_base:
                if not p_b.edit:
                    continue
                g_b = (p_b.base - p0_base.base) / price + sum(
                    ((p_b.effects[idx] / price) * u_imm_src[s]
                     for idx, (s, n, _) in enumerate(rows)
                     if s in u_imm_src and n <= span_imm_src[s]),
                    F(0),
                )
                if g_b > imm_ub_cur:
                    imm_ub_cur = g_b

        # A verified reading can replace a projected effect. Sum of the
        # two positive upper envelopes is safe under every such replacement.
        imm_ub_cur += max((sum(p.effects[i]*max(F(0),v) for i,v in p.exposure_prior)/price
                           for p in feasible_base if p.exposure_prior),default=F(0))
        fut_ub_cur = F(0)
        birth_bound_used = False
        if (orgs_cur_d0 or editable) and pred_visit_feas0:
            u_fut_src = dict(u_imm_src)
            birth_inputs_d0 = {}
            if editable:
                for src_a,d_a in births.items():
                    if d_a:
                        birth_inputs_d0[src_a] = (d_a,support[src_a])
                    cand_sc = max((max(F(0), max(sc_t)) for _, sc_t, _ in d_a), default=F(0))
                    u_fut_src[src_a] = max(u_fut_src.get(src_a, F(0)), cand_sc)
            g_fut_cur = F(0)
            for p_m in pred_visit_feas0:
                if not p_m.edit:
                    continue
                val_m = (p_m.base - pred_p0_feas.base) / price + sum(
                    ((p_m.effects[idx] / price) * u_fut_src.get(s, F(0))
                     for idx, (s, n, _) in enumerate(pred_rows)
                     if (s in u_fut_src and (editable or n <= span_imm_src.get(s, 0)))),
                    F(0),
                )
                if val_m > g_fut_cur:
                    g_fut_cur = val_m
            h_cur_d0 = max(0, min(
                int(horizon) - 1,
                int(wallet) - int(min_need) - 1 + max(0, int(recent_grant_headroom or 0)),
            ))
            v_fut_raw = _const_k_wait_ub(
                h_cur_d0, p_match0, g_fut_cur, F(1), 1 if revoke_after_use else max_visits,
            )
            # Without active cases in sigma0, any positive future newborn requires paying form_rent >= 1.
            if not orgs_cur_d0:
                fut_ub_cur = max(F(0), v_fut_raw - F(1))
            else:
                fut_ub_cur = v_fut_raw
            # A local higher-order alternative: quote formation using the
            # actual conditional birth distribution before materializing its
            # future lattice. Preserve joint/recursive and pinned consumers.
            if (native_public_menu and revoke_after_use and allow_fold
                    and not active_cases and not use_coverage_method and editable
                    and price > 0 and P.EDIT >= 0 and fut_ub_cur > 0):
                # In this empty-case scope the next unconditional work
                # minimum is one unit, hence marginal cash <=1. A partial
                # upper maximum >=1 cannot certify the existing economic
                # stop; keep the original D0 envelope and stop proving.
                tighter = native_single_birth_upper(
                    rows, pred_rows, feasible_base, p0_base, birth_inputs_d0,
                    p_match0, h_cur_d0, price, P.EDIT, unit, meter,
                    stop_at=F(1), birth_material=birth_material,
                )
                if tighter is not None:
                    fut_ub_cur = tighter
                    birth_bound_used = True

        other_scopes_d0 = [sc_d for sc_d in by_scope if sc_d != sigma0]
        editable_progs_d0 = [p for p in feasible_base if p.edit]
        editable_count_d0 = len(editable_progs_d0)
        distinct_goals_d0 = len(rows)
        check_units_d0 = 1 + len(alphabet_sources)
        base_units_d0 = 1 + 1 + 3 + 2 * max(0, editable_count_d0)
        suffix_units_d0 = sum(max(1, len(p.suffixes)) for p in feasible_base[:1])
        direct_cash_d0 = (base_units_d0 + suffix_units_d0 + distinct_goals_d0 * editable_count_d0 + unit - 1) // unit
        hit_k_d0 = 0 if active_method_org is not None else 1
        hit_cash_d0 = (base_units_d0 + suffix_units_d0 + check_units_d0 + distinct_goals_d0 * hit_k_d0 + unit - 1) // unit
        max_w_save_d0 = F(max(0, direct_cash_d0 - hit_cash_d0))
        method_ub_d0 = F(0)
        if use_coverage_method and allow_fold and max_w_save_d0 > 0 and (
            active_method_org is not None
            or (editable and editable_count_d0 >= 2
                and meta_check_worthwhile(distinct_goals_d0, editable_count_d0, check_units_d0))
        ):
            v_m_ub = _const_k_wait_ub(
                min(max(0, int(horizon) - 1), max(0, int(budget_clocks) - 1)),
                edit_prob, max_w_save_d0, F(1), 1,
            )
            if active_method_org is not None:
                method_ub_d0 = max(F(0), -F(1) + v_m_ub)
            else:
                marg_c_d0 = len(menu) + len(alphabet_sources) * max(1, editable_count_d0)
                comp_cash_d0 = (base_units_d0 + check_units_d0 + marg_c_d0 + suffix_units_d0 + distinct_goals_d0 + unit - 1) // unit
                build_cash_d0 = F(max(0, comp_cash_d0 - direct_cash_d0) + 1)
                method_ub_d0 = max(F(0), -build_cash_d0 + v_m_ub)

        u_d0 = other_ub_total + imm_ub_cur + fut_ub_cur + method_ub_d0
        # Sound lower bound on unconditional work units required before ANY positive-UB path resolves.
        w_other_min = len(other_scopes_d0) if pred_visit_feas0 else 0
        w_method_min = 1 if (
            use_coverage_method and allow_fold and (active_method_org is not None or method_ub_d0 > F(0))
        ) else 0
        w_tail_min = 1 if (
            imm_ub_cur == F(0) and other_ub_total == F(0) and method_ub_d0 == F(0) and fut_ub_cur > F(0)
        ) else 0
        w_min_d1 = w_other_min + w_method_min + w_tail_min
        if (imm_ub_cur > F(0) and w_other_min == 0
                and not (use_coverage_method and allow_fold and active_method_org is not None)
                and not editable):
            w_min_d1 = 0
        m_unit = int(getattr(meter, 'unit', unit) or unit)
        cur_cash_d0 = (meter.spent + m_unit - 1) // m_unit
        delta_cash_d0 = ((meter.spent + w_min_d1 + m_unit - 1) // m_unit) - cur_cash_d0 if w_min_d1 > 0 else 0
        d0_stop_kind = None
        if u_d0 == F(0):
            d0_stop_kind = 'certified_exact'
        elif allow_economic_stop and delta_cash_d0 > 0 and u_d0 < F(delta_cash_d0):
            d0_stop_kind = 'certified_economic'

        if d0_stop_kind is not None:
            method_skip = dict(
                action='skipped_d0', keep_org=None, new_payload=None, verified=None,
                rent=0, birth=0, cash_outlay=0, res_value=F(0),
            )
            released_d0 = [o for o in active_cases]
            emp_d0_sup = {}
            emp_d0_means = {}
            for src_a in alphabet_sources:
                if src_a in current_empirical:
                    d_a, sp_a = current_empirical[src_a]
                else:
                    d_a, sp_a = empirical_postuse_distribution(settled_samples, current_proposal, current_direction, src_a)
                emp_d0_sup[src_a] = sp_a
                emp_d0_means[src_a] = (
                    [str(sum((w * _score_from_tuple(es, l) for w, es, _ in d_a), F(0)))
                     for l in (N_BLOCK, 2 * N_BLOCK, 3 * N_BLOCK)]
                    if d_a else None
                )
            return dict(
                method=method_skip,
                kept_orgs=[],
                released_orgs=released_d0,
                other_decisions=[],
                new_surv_certs={},
                surv_cert_hits=0,
                dormant_cert_hits=0,
                dormant_wake_counts={},
                horizon=int(horizon),
                max_visits=int(max_visits),
                budget_clocks=int(budget_clocks),
                truncated_by_budget=False,
                scope_prob=str(p_match0),
                edit_prob=str(edit_prob),
                emp_support=emp_d0_sup,
                emp_means=emp_d0_means,
                total_value='0',
                current_value='0',
                other_surplus='0',
                irrev_cash='0',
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
                pruned_forms=0,
                prune_counts=prune_counts,
                first_offer=dict(value='0', action=list(p0_base.action()), choice='skip', work=meter.spent),
                completed_depth=0,
                visit_depth=0,
                work_by_op=dict(meter.by_op),
                stop_kind=d0_stop_kind,
                value_bounds=['0', str(u_d0)],
                stop_detail=dict(
                    certificate_scope='online_h16_public_surrogate',
                    upper_bound_known=True,
                    depth_stopped=0,
                    g_upper=str(u_d0),
                    other_ub=str(other_ub_total),
                    imm_ub=str(imm_ub_cur),
                    fut_ub=str(fut_ub_cur),
                    single_birth_bound=birth_bound_used,
                    method_ub=str(method_ub_d0),
                    delta_cash=int(delta_cash_d0),
                    w_min_next=int(w_min_d1),
                    other_subset_enumerated_all=True,
                    cross_scope_additive_certified=True,
                    cross_scope_additive_safe=True,
                ),
                kernel_merge_stats=kernel_merge_stats,
                reason='skip',
            )

    method_res = _eval_method_witness(
        menu, feasible_base, rows, floor, wallet - comparison, tariff, dim, shadow, wide_frac,
        edit_prob, active_method_org, budget_clocks, horizon, unit, meter,
        use_method=use_coverage_method, allow_fold=allow_fold, editable=editable,
    )
    method_cash = method_res['cash_outlay']
    method_slot = int(method_res['keep_org'] is not None or bool(method_res['birth'] and method_res['new_payload'] is not None))
    case_slot_limit = None if material_slot_limit is None else material_slot_limit - method_slot
    avail_after_method = wallet - comparison - method_cash

    # Pre-initialize certified P0 baseline plan BEFORE searching enhancements so B5
    # mid-search budget exhaustion cleanly stops exploration while returning `best_plan >= P0`.
    best_plan = None
    if avail_after_method >= p0_base.need:
        best_plan = dict(
            rank=(F(0), -F(method_cash), -p0_idx, 0),
            pinned_placeholder=bool(pinned_orgs_all and avail_after_method >= p0_base.need + len(pinned_orgs_all)),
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
    dormant_cert_hits = 0
    dormant_wake_counts = dict(
        purpose_triggered=0,
        belief_or_structure_changed=0,
        horizon_below_hmin=0,
        prob_outside_lease=0,
        wallet_competition=0,
        pinned_set_changed=0,
        cross_scope_coupling=0,
        not_dominant_grade=0,
        lease_expired=0,
    )
    compiled_cache_by_sc = {}
    coupled_other_cache = {}
    if use_method and allow_fold and pack(list(sigma0)) in active_surv_certs:
        dormant_wake_counts['purpose_triggered'] += 1

    # Exact zero-competition guard for V21.32 dormant fast-path: checks that keeping all resident
    # other-scope organizations never crowds out any feasible `sigma0` action/verification/formation
    # and never reduces `eff_h_other` below `base_h_other`.
    orgs_cur_pre = by_scope.get(sigma0, {})
    m_cur_pre, _, _ = _build_use_state_for_orgs(
        orgs_cur_pre, current_proposal, current_direction, settled_samples, unit,
    )
    max_menu_need_cur = max((int(p.need) for p in feasible_base), default=int(p0_base.need))
    max_cur_rent_est = len(orgs_cur_pre) + (1 if editable else 0)
    max_cur_ver_est = sum(int(e[5]) for e in m_cur_pre if e[1] == 'recipe')
    max_cur_form_work_est = (
        max(((w + unit - 1) // unit for p in feasible_base if p.edit for _, _, w in p.suffixes), default=0)
        if editable else 0
    )
    other_scopes_sorted = sorted(k for k in by_scope if k != sigma0)
    max_other_rents_est = sum(len(by_scope[k]) for k in other_scopes_sorted)
    max_spent_pre_act_est = int(comparison + method_cash + max_other_rents_est + max_cur_rent_est + max_cur_ver_est)
    max_plan_need_est = max_spent_pre_act_est + (1 if editable else 0) + max_menu_need_cur + max_cur_form_work_est
    base_h_other = min(max(0, int(horizon) - 1), max(0, int(budget_clocks) - 1))
    no_wallet_competition = (
        int(wallet) >= max_plan_need_est
        and (int(wallet) - max_spent_pre_act_est - int(min_need) - 1 + max(0, int(recent_grant_headroom or 0))) >= base_h_other
    )
    cross_scope_additive_certified = (
        len(other_scopes_sorted) <= 1
        or (
            no_wallet_competition
            and active_method_org is None
            and method_res['new_payload'] is None
            and not pinned_orgs_all
        )
    )

    # Evaluate other scopes (sigma != sigma0) separating topological structure validity from belief/horizon value validity (Stage C + Stage 2 V21.32 dormant leases).
    menu_sig_v = [[list(p.action()), int(p.need), str(p.base), list(map(str, p.effects)), list(p.mask)]
                  for p in pred_visit_menu]
    goal_support = [[str(s), int(n)] for s, n, _ in pred_rows]
    active_caps = [cap for cap, p in ((1, F(1) - pred_wide), (3, pred_wide)) if p > 0]
    menu_skeleton = [[list(p.action()), int(p.need)] for p in pred_visit_menu]
    feas0_mask = [int(p.need <= est_visit_wallet - comparison) for p in pred_visit_menu]
    pred_tot_w = sum(r[2] for r in pred_rows)
    pred_rw_cur = [F(r[2], pred_tot_w) for r in pred_rows]
    pred_feas0_progs = [p for p in pred_visit_menu if p.need <= est_visit_wallet - comparison]
    cur_base_p0_idx = (
        pred_visit_menu.index(max(pred_feas0_progs, key=lambda p: p.value({})))
        if pred_feas0_progs else -1
    )
    dormant_lease_len = 4
    # V19.11: compare displaced maintenance against a real alternative.
    # Only pool equal-rent roots when their future wallet horizon is fixed.
    displacement = (joint_displacement and case_slot_limit is not None and no_wallet_competition
                    and cross_scope_additive_certified and len(other_scopes_sorted)<=3
                    and len(active_cases)+max(0,int(editable)-material_completion_credit)>case_slot_limit)
    rent_options = {}
    for sc in other_scopes_sorted:
        orgs_map = by_scope[sc]
        sources_sc = sorted(orgs_map)
        pinned_srcs_sc = {s for s, o in orgs_map.items() if getattr(o, 'key', None) in pinned_keys_set}
        p_match_sc = _scope_prob(sc[0], sc[1])
        sc_key = pack(list(sc))
        count_sc = int(scope_counts.get(sc_key, 0))
        m_full, emp_sc, _sup_sc = _build_use_state_for_orgs(orgs_map, sc[0], sc[1], settled_samples, unit)

        # Proven dominated: ALL entries are quotients with prefix scores & cal scores <= price * P.EDIT (unless pinned in-flight).
        all_quot = all(e[1] == 'quotient' for e in m_full)
        edit_thr = price * P.EDIT
        if not pinned_srcs_sc and all_quot and all(max(e[3]) <= edit_thr and max(e[4]) <= edit_thr for e in m_full):
            meter.spend(1, 'prune_nonpositive_quotient')
            prune_counts['dominated'] += 1
            other_decisions.append(dict(
                scope=sc, surplus=F(0), surplus_upper=F(0), kept=(), released=list(orgs_map.values()),
                reason='prune_nonpositive_quotient', cert_hit=False, hit_kind=None, wake_reason=None,
            ))
            continue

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
            'visit-v2', ver_feas_masks, int(comparison), str(price), int(revoke_after_use),
        ]))
        val_digest = digest(pack([
            struct_digest, pred_rows, str(pred_wide), menu_sig_v,
            str(p_match_sc), int(eff_h_sc), int(max_visits),
        ]))
        frontier={} if displacement and len(orgs_map)>1 and not pinned_srcs_sc else None
        # A winner-only lease cannot certify a smaller resident set.
        cert = active_surv_certs.get(sc_key) if (use_method and allow_fold and frontier is None) else None
        wake_reason = None

        if cert is not None and cut >= cert.get('valid_until_cut', -1):
            wake_reason = 'lease_expired'
            dormant_wake_counts['lease_expired'] += 1
        elif cert is not None and cut < cert.get('valid_until_cut', -1):
            if set(cert.get('pinned_sources', ())) != pinned_srcs_sc:
                wake_reason = 'pinned_set_changed'
                dormant_wake_counts['pinned_set_changed'] += 1
            elif cert.get('value_digest') == val_digest and pinned_srcs_sc.issubset(set(cert.get('kept_sources', ()))):
                meter.spend(1, 'verify_value_cert')
                surv_cert_hits += 1
                kept_srcs = tuple(cert['kept_sources'])
                surplus_val = F(cert['surplus'])
                kept_orgs = tuple(orgs_map[s] for s in kept_srcs if s in orgs_map)
                rel_orgs = [orgs_map[s] for s in sources_sc if s not in kept_srcs]
                if cert.get('compiled_subsets'):
                    compiled_cache_by_sc[sc] = (cert['compiled_subsets'], p_match_sc)
                coupled_other_cache[(sc, eff_h_sc)] = surplus_val
                if surplus_val > 0 and kept_orgs:
                    new_surv_certs[sc_key] = cert
                    other_decisions.append(dict(
                        scope=sc, surplus=surplus_val, surplus_upper=surplus_val, kept=kept_orgs,
                        released=rel_orgs, reason='surv_cert_hit', cert_hit=True,
                        hit_kind='exact_value', wake_reason=None,
                    ))
                    continue
            if wake_reason is not None:
                pass
            elif cert.get('structure_digest') != struct_digest or not cert.get('compiled_subsets'):
                wake_reason = 'belief_or_structure_changed'
                dormant_wake_counts['belief_or_structure_changed'] += 1
            else:
                # Structure matches while `(p_match_sc, eff_h_sc, pred_rows, pred_wide)` drifted:
                # check V21.32 dormant interval lease before paying for full scope Bellman DP.
                d_info = cert.get('dormant_lease')
                if d_info is not None:
                    w_ok = F(d_info['wide_min']) <= F(pred_wide) <= F(d_info['wide_max'])
                    rw_ok = (
                        len(d_info['rw_min']) == len(pred_rw_cur)
                        and all(F(d_info['rw_min'][ri]) <= pred_rw_cur[ri] <= F(d_info['rw_max'][ri])
                                for ri in range(len(pred_rw_cur)))
                    )
                    p0_ok = (int(d_info.get('base_p0_idx', -2)) == cur_base_p0_idx)
                    if p0_ok and d_info.get('p0_after_by_src'):
                        for e_r in m_full:
                            if e_r[1] == 'recipe' and e_r[0] in d_info['p0_after_by_src']:
                                fa_r = [p for p in pred_visit_menu if p.need <= est_visit_wallet - comparison - e_r[5]]
                                p0_r_idx = pred_visit_menu.index(max(fa_r, key=lambda p: p.value({}))) if fa_r else -1
                                if p0_r_idx != int(d_info['p0_after_by_src'][e_r[0]]):
                                    p0_ok = False
                                    break
                    if not (w_ok and rw_ok and p0_ok):
                        wake_reason = 'belief_or_structure_changed'
                    elif not (int(d_info['h_min']) <= eff_h_sc <= int(d_info['h_max'])):
                        wake_reason = 'horizon_below_hmin'
                    elif not (F(d_info['p_min']) <= p_match_sc <= F(d_info['p_max'])):
                        wake_reason = 'prob_outside_lease'
                    elif (d_info.get('dormant_grade') != 'dormant_exact_dominant'
                          or not pinned_srcs_sc.issubset(set(cert.get('kept_sources', ())))):
                        wake_reason = 'not_dominant_grade'
                    elif set(cert.get('pinned_sources', ())) != pinned_srcs_sc:
                        wake_reason = 'pinned_set_changed'
                    elif not no_wallet_competition:
                        wake_reason = 'wallet_competition'
                    elif len(other_scopes_sorted) >= 2 and not cross_scope_additive_certified:
                        wake_reason = 'cross_scope_coupling'
                    else:
                        meter.spend(1, 'verify_dormant_cert')
                        dormant_cert_hits += 1
                        kept_srcs = tuple(cert['kept_sources'])
                        kept_orgs = tuple(orgs_map[s] for s in kept_srcs if s in orgs_map)
                        rel_orgs = [orgs_map[s] for s in sources_sc if s not in kept_srcs]
                        l_net = F(d_info['surplus_lb'])
                        u_net = F(d_info['surplus_ub'])
                        coupled_other_cache[(sc, eff_h_sc)] = l_net
                        new_surv_certs[sc_key] = cert
                        other_decisions.append(dict(
                            scope=sc, surplus=l_net, surplus_upper=u_net, kept=kept_orgs,
                            released=rel_orgs, reason='dormant_lease_hit', cert_hit=True,
                            hit_kind='dormant_exact_dominant', wake_reason=None,
                            certificate_grade='dormant_exact_dominant',
                            surplus_bounds=[str(l_net), str(u_net)],
                        ))
                        continue
                    dormant_wake_counts[wake_reason] += 1

                # Wake-up path: structure is valid, re-evaluate exact current Bellman value!
                meter.spend(1, 'verify_structure_cert')
                surv_cert_hits += 1
                comp_struct = cert['compiled_subsets']
                compiled_cache_by_sc[sc] = (comp_struct, p_match_sc)
                best_surplus, kept_srcs = _eval_compiled_structure(
                    comp_struct, pred_rows, pred_visit_menu, pred_wide, price, comparison,
                    eff_h_sc, max_visits, p_match_sc, meter,
                    revoke_after_use=revoke_after_use, allow_fold=allow_fold,
                    allow_kernel_merge=allow_kernel_merge,
                )
                if pinned_srcs_sc and not pinned_srcs_sc.issubset(set(kept_srcs)):
                    # Protect pinned in-flight dependencies when wallet covers p0 + pinned rents.
                    kept_srcs = tuple(sorted(set(kept_srcs) | pinned_srcs_sc))
                coupled_other_cache[(sc, eff_h_sc)] = best_surplus
                kept_orgs = tuple(orgs_map[s] for s in kept_srcs if s in orgs_map)
                rel_orgs = [orgs_map[s] for s in sources_sc if s not in kept_srcs]
                if (best_surplus > 0 or pinned_srcs_sc) and kept_orgs:
                    d_lease = _certify_dormant_lease(
                        comp_struct, kept_srcs, P, dim, shadow, reward, pred_rows, pred_visit_menu,
                        pred_wide, price, comparison, eff_h_sc, max_visits, count_sc, len(alphabet),
                        total_prior, dormant_lease_len, meter,
                        revoke_after_use=revoke_after_use, allow_kernel_merge=allow_kernel_merge,
                    ) if (best_surplus > 0 and not pinned_srcs_sc) else None
                    new_surv_certs[sc_key] = dict(
                        structure_digest=struct_digest,
                        value_digest=val_digest,
                        valid_until_cut=int(cut) + dormant_lease_len,
                        compiled_subsets=comp_struct,
                        kept_sources=list(kept_srcs),
                        pinned_sources=sorted(pinned_srcs_sc),
                        surplus=str(best_surplus),
                        dormant_lease=d_lease,
                    )
                    other_decisions.append(dict(
                        scope=sc, surplus=best_surplus, surplus_upper=best_surplus, kept=kept_orgs,
                        released=rel_orgs, reason='surv_cert_struct_hit', cert_hit=True,
                        hit_kind='compiled_structure', wake_reason=wake_reason,
                        certificate_grade=(d_lease['dormant_grade'] if d_lease else None),
                    ))
                    continue
                other_decisions.append(dict(
                    scope=sc, surplus=F(0), surplus_upper=F(0), kept=(), released=list(orgs_map.values()),
                    reason='nonviable_released', cert_hit=True, hit_kind='compiled_structure',
                    wake_reason=wake_reason,
                ))
                continue

        meter.spend(1, 'compile_scope_structure')
        comp_struct = _compile_scope_structure(
            m_full, goal_support, active_caps, pred_visit_menu, comparison,
            est_visit_wallet, emp_sc, revoke_after_use=revoke_after_use, meter=meter,
        )
        compiled_cache_by_sc[sc] = (comp_struct, p_match_sc)
        best_surplus, kept_srcs = _eval_scope_lattice(
            comp_struct, pred_rows, pred_visit_menu, pred_wide, price, comparison,
            eff_h=eff_h_sc, max_visits=max_visits, p_match=p_match_sc, meter=meter,
            revoke_after_use=revoke_after_use, allow_fold=allow_fold,
            allow_kernel_merge=allow_kernel_merge, rent_frontier=frontier,
        )
        if frontier:
            for rent,(net,sources) in sorted(frontier.items()):
                if rent<len(kept_srcs) and meter.remaining_active:
                    meter.spend(1,'displacement_root')
                    rent_options.setdefault(sc,[]).append(dict(scope=sc,surplus=net,surplus_upper=net,
                        kept=tuple(orgs_map[s] for s in sources),
                        released=[o for s,o in orgs_map.items() if s not in sources],
                        reason='displacement_root'))
        if pinned_srcs_sc and not pinned_srcs_sc.issubset(set(kept_srcs)):
            kept_srcs = tuple(sorted(set(kept_srcs) | pinned_srcs_sc))
        coupled_other_cache[(sc, eff_h_sc)] = best_surplus
        kept_orgs = tuple(orgs_map[s] for s in kept_srcs)
        rel_orgs = [orgs_map[s] for s in sources_sc if s not in kept_srcs]
        d_lease = None
        if best_surplus > 0 and kept_orgs and use_method and allow_fold and not pinned_srcs_sc:
            d_lease = _certify_dormant_lease(
                comp_struct, kept_srcs, P, dim, shadow, reward, pred_rows, pred_visit_menu,
                pred_wide, price, comparison, eff_h_sc, max_visits, count_sc, len(alphabet),
                total_prior, dormant_lease_len, meter,
                revoke_after_use=revoke_after_use, allow_kernel_merge=allow_kernel_merge,
            )
            new_surv_certs[sc_key] = dict(
                structure_digest=struct_digest,
                value_digest=val_digest,
                valid_until_cut=int(cut) + dormant_lease_len,
                compiled_subsets=comp_struct,
                kept_sources=list(kept_srcs),
                pinned_sources=sorted(pinned_srcs_sc),
                surplus=str(best_surplus),
                dormant_lease=d_lease,
            )
        other_decisions.append(dict(
            scope=sc, surplus=best_surplus if kept_orgs else F(0),
            surplus_upper=best_surplus if kept_orgs else F(0),
            kept=kept_orgs, released=rel_orgs,
            reason='solved' if kept_orgs else 'nonviable_released',
            cert_hit=False, hit_kind=None, wake_reason=wake_reason,
            certificate_grade=(d_lease['dormant_grade'] if d_lease else None),
            pinned_protected=bool(pinned_srcs_sc),
        ))

    # Determine empirical / exploration distributions for sigma0 (current scope).
    orgs_cur = by_scope.get(sigma0, {})
    m_cur_full, emp_cur, sup_cur = _build_use_state_for_orgs(
        orgs_cur, current_proposal, current_direction, settled_samples, unit,
    )
    emp_cur.update(empirical)
    sup_cur.update(support)

    def _birth_dist(s_rev):
        return births.get(s_rev,())

    # Current-scope subsets M_keep <= m_cur_full (ALL 2^|m_cur_full| subsets, protecting pinned in-flight keys when affordable).
    pinned_srcs_cur = {s for s, o in orgs_cur.items() if getattr(o, 'key', None) in pinned_keys_set}
    all_cur_subsets = [()] + _nonempty_subsets(m_cur_full)
    if pinned_srcs_cur and avail_after_method >= p0_base.need + len(pinned_orgs_all):
        cur_subsets = [sub for sub in all_cur_subsets if pinned_srcs_cur.issubset({e[0] for e in sub})] or all_cur_subsets
    else:
        cur_subsets = all_cur_subsets

    # Cross-scope retention combinations (B3): enumerate subsets when <= 3 viable scopes, else prefix slices.
    positive_others = sorted((d for d in other_decisions if d['kept']), key=lambda d: d['surplus'], reverse=True)
    pinned_other_scopes = {
        sc for sc in other_scopes_sorted
        if any(getattr(o, 'key', None) in pinned_keys_set for o in by_scope[sc].values())
    }
    can_pin_all = avail_after_method >= p0_base.need + len(pinned_orgs_all)
    if 0 < len(positive_others) <= 3:
        other_combos = []
        choices = [(d,*rent_options.get(d['scope'],()),None) for d in positive_others]
        for mask in cart_product(*choices):
            comb = [d for d in mask if d is not None]
            if can_pin_all and not pinned_other_scopes.issubset({d['scope'] for d in comb}):
                continue
            other_combos.append(comb)
        if not other_combos:
            other_combos = [positive_others, []]
    else:
        other_combos = [positive_others]
        if positive_others and not (can_pin_all and pinned_other_scopes):
            other_combos.append([])

    total_w = sum(r[2] for r in rows)
    cap_weights = [(cap, prob) for cap, prob in ((1, F(1) - wide_frac), (3, wide_frac)) if prob > 0]
    est_now_work = lambda p: max(((w + unit - 1) // unit for _, _, w in p.suffixes), default=0)

    pruned_forms = 0
    joint_post_cache = {}
    total_combo_est = max(1, len(other_combos) * len(cur_subsets))
    explored_combos = 0

    w_dict = method_res['verified']
    editable_base = [p for p in feasible_base if p.edit]
    max_eff_upper = F(0)
    if direct_exposure:
        max_eff_upper = direct_exposure_max(editable_base, rows, price, P.EDIT, meter)
    elif editable_base:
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
                    coupled_other_cache[ck] = _eval_compiled_structure(
                        comp_s, pred_rows, pred_visit_menu, pred_wide, price, comparison,
                        eff_h_other, max_visits, pm_s, meter,
                        revoke_after_use=revoke_after_use, allow_fold=allow_fold,
                        allow_kernel_merge=allow_kernel_merge,
                    )[0]
                else:
                    coupled_other_cache[ck] = d['surplus']
            tot += coupled_other_cache[ck]
        return tot

    def _post_terms(st_br_arg, form_mode_arg, act_prog, coupled_h_cur):
        """Cached call into the single canonical `build_post_reveal_terms` physical law."""
        act_src, act_w, _act_ed = act_prog.action()
        c_key = (st_br_arg, form_mode_arg, act_src, act_w, coupled_h_cur)
        if c_key not in joint_post_cache:
            joint_post_cache[c_key] = build_post_reveal_terms(
                st_br_arg, act_prog, rows, wide_frac,
                revoke_after_use=revoke_after_use, form_mode=form_mode_arg,
                birth_dist_fn=_birth_dist, sup_map=sup_cur, emp_cur=emp_cur,
                max_visits=max_visits, coupled_h_cur=coupled_h_cur, unit=unit,
                birth_material=birth_material,
            )
        return joint_post_cache[c_key]

    # A surviving use and a newborn compete inside the same state. Compile
    # each public suffix once, then refine its remaining visits by difference.
    tail_values = {}
    tail_upper = {}
    dependents = {}
    order_lower = {}
    order_branch_masses = {}
    other_subset_enumerated_all = (len(positive_others) <= 3)

    def refine_tail(key, depth):
        joint, time, limit, cold_src = key
        dist = emp_cur if cold_src is None else {**emp_cur, cold_src: _birth_dist(cold_src)}
        zero_material = ((birth_material, sup_cur, P.EDIT)
                         if birth_material and native_public_menu else None)
        val, bounds = scope_residual_value(
            joint, time, min(depth, limit), p_match0, pred_rows, pred_visit_menu, pred_wide,
            price, comparison, est_visit_wallet, dist, time, meter,
            revoke_after_use=revoke_after_use, allow_fold=allow_fold, memo=dp_memo,
            allow_kernel_merge=allow_kernel_merge, return_bounds=True, max_bound_visits=limit,
            birth_zero_material=zero_material,
        )
        assert int(limit) in bounds and joint in bounds[int(limit)], (limit, bounds.keys())
        return val, bounds[int(limit)][joint]

    def _joint_post_reveal_value(st, mode, action, h, order, mass_scale):
        terms, fee = _post_terms(st, mode, action, h)
        val = -fee
        for key, mass in terms.items():
            if key not in tail_values:
                v1, u1 = refine_tail(key, 1)
                tail_values[key] = v1
                tail_upper[key] = u1
            dependents.setdefault(key, set()).add(order)
            k_mass = order_branch_masses.setdefault(order, {})
            k_mass[key] = max(k_mass.get(key, F(0)), mass_scale * mass)
            val += mass * tail_values[key]
        return val, fee

    def offer(order, depth,
              kept_others, dropped_others, other_rent, sub_cur, cur_rent, ver_fee,
              ver_tuple, ver_branches, coupled_other_val, form_mode, form_rent,
              coupled_h_cur, room_final, avail_p, avail_idx, work_by_idx, plan_need,
              ):
        nonlocal best_plan
        branch_q_sum = F(0)
        branch_irrev_sum = F(0)
        branch_actions = []
        rep_p_br = None
        by_scores_policy = {}

        irrev_base = F(method_cash + other_rent + cur_rent + ver_fee + form_rent)

        for prob_x, sc_keys_x, kn_br, cal_br, st_br in ver_branches:
            p0_base_val = p0_base if feasible_base else avail_p[0]
            best_br_cand = None
            bonuses = {}
            sw_cache = {}
            for p_cand in avail_p:
                imm_c = (p_cand.current_value(cal_br) - p0_base_val.current_value(cal_br)) / price - F(
                    cur_rent + ver_fee + form_rent
                )
                sw_key = (p_cand.source, p_cand.width)
                if allow_kernel_merge and sw_key in sw_cache:
                    fut_c, exp_now_c = sw_cache[sw_key]
                else:
                    fut_c, exp_now_c = _joint_post_reveal_value(st_br, form_mode, p_cand, coupled_h_cur, order, prob_x)
                    if allow_kernel_merge:
                        sw_cache[sw_key] = (fut_c, exp_now_c)
                if ver_tuple:
                    bonuses[str(menu.index(p_cand))] = str(fut_c)
                q_c = imm_c + fut_c
                irrev_c = irrev_base + exp_now_c
                p_idx_c = menu.index(p_cand)
                br_rank = (q_c, -irrev_c, -p_idx_c)
                if best_br_cand is None or br_rank > best_br_cand[0]:
                    best_br_cand = (br_rank, p_cand, q_c, irrev_c)

            _, p_star, q_star, irrev_star = best_br_cand
            p_star_idx = menu.index(p_star)
            branch_actions.append([str(prob_x), list(p_star.action()), int(p_star_idx)])
            for sk_x in sc_keys_x:
                if sk_x is not None:
                    by_scores_policy[sk_x] = dict(
                        action_idx=int(p_star_idx),
                        action=list(p_star.action()),
                        work_reserve=work_by_idx[str(p_star_idx)], bonuses=bonuses,
                    )
            if rep_p_br is None:
                rep_p_br = p_star
            branch_q_sum += prob_x * q_star
            branch_irrev_sum += prob_x * irrev_star

        total_q = coupled_other_val + branch_q_sum
        order_lower[order] = total_q
        menu_idx = menu.index(rep_p_br)
        form_prio = ('skip', 'later', 'now').index(form_mode)
        cand_score = (total_q, -branch_irrev_sum, -menu_idx, -form_prio)
        if (best_plan is None or best_plan.get('pinned_placeholder') or cand_score > best_plan['rank']
                or (cand_score == best_plan['rank'] and order <= best_plan.get('order', -1))):
            explore_used = None
            if form_mode != 'skip' and not ver_tuple:
                cand_srcs = sorted({s for s, _, _ in rows if s in explore_sources})
                if any(explore_sources[s]['mode']=='open_support' for s in cand_srcs):
                    explore_used = dict(mode='open_support',prob='1',sources=cand_srcs)
                elif cand_srcs and all(sup_cur.get(s, 0) == 0 for s in cand_srcs):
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
                    # Once revoked, the verified source disappears in every
                    # post-state. Otherwise unsupported marks get an explicitly
                    # myopic fallback, never an averaged conditional forecast.
                    fallback='independent_tail' if revoke_after_use else 'immediate',
                    future_bonus_by_idx=bonuses if revoke_after_use else {},
                )
            best_plan = dict(
                rank=cand_score, order=order, visit_depth=depth,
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

    def _proposal_upper_value(order):
        (
            _kept_o, _drop_o, _o_rent, _sub_c, cur_rent, ver_fee,
            _ver_t, ver_branches, coupled_other_val, form_mode, form_rent,
            coupled_h_cur, _rf, avail_p, _aidx, _wbi, _pneed,
        ) = proposals[order]
        p0_base_val = p0_base if feasible_base else avail_p[0]
        br_u_sum = F(0)
        for prob_x, _sc_keys_x, _kn_br, cal_br, st_br in ver_branches:
            best_u = None
            sw_u_cache = {}
            for p_cand in avail_p:
                imm_c = (p_cand.current_value(cal_br) - p0_base_val.current_value(cal_br)) / price - F(
                    cur_rent + ver_fee + form_rent
                )
                sw_key = (p_cand.source, p_cand.width)
                if allow_kernel_merge and sw_key in sw_u_cache:
                    fut_u = sw_u_cache[sw_key]
                else:
                    terms, exp_now_c = _post_terms(st_br, form_mode, p_cand, coupled_h_cur)
                    fut_u = -exp_now_c + sum((mass * tail_upper[key] for key, mass in terms.items()), F(0))
                    if allow_kernel_merge:
                        sw_u_cache[sw_key] = fut_u
                q_u = imm_c + fut_u
                if best_u is None or q_u > best_u:
                    best_u = q_u
            br_u_sum += prob_x * best_u
        return coupled_other_val + br_u_sum

    proposals = []
    depth_limit = 1 if revoke_after_use else max(1, max_visits)
    completed_depth = 0
    first_offer = None
    stop_kind = 'no_candidate'
    u_by_order = {}
    u_global = None
    upper_bound_known = False
    cert_scope_label = (
        'online_h16_public_surrogate' if cross_scope_additive_certified
        else 'single_scope_surrogate_nonadditive_coupling'
    )
    stop_detail = dict(
        certificate_scope=cert_scope_label,
        other_subset_enumerated_all=other_subset_enumerated_all,
        cross_scope_additive_certified=cross_scope_additive_certified,
        cross_scope_additive_safe=cross_scope_additive_certified,
    )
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
                if case_slot_limit is not None and other_rent + cur_rent > case_slot_limit:
                    prune_counts['infeasible'] += 1
                    continue
                room_cur = room_after_others - cur_rent
                if room_cur < min_need:
                    prune_counts['infeasible'] += 1
                    continue
                feas_cur = [p for p in menu if p.need <= room_cur]
                if not feas_cur:
                    prune_counts['infeasible'] += 1
                    continue

                known_sub, cal_sub, recipes_sub = _known_and_cal_from_state(sub_cur, rows)
                # No myopic immediate-regret gate: any affordable recipe with empirical/probe
                # distribution remains eligible so 0-regret / negative-bridge verifications survive.
                verify_choices = [()]
                if recipes_sub:
                    aff_vers = []
                    for s_r, sp_r, vfee_r in recipes_sub:
                        if room_cur - vfee_r >= min_need and emp_cur.get(s_r):
                            aff_vers.append((s_r, sp_r, vfee_r))
                    if aff_vers:
                        verify_choices.extend((candidate,) for candidate in aff_vers)

                for ver_tuple in verify_choices:
                    plan_ver_cash = sum(int(x[2]) for x in ver_tuple)
                    ver_fee = plan_ver_cash  # comparison already reserved in avail_after_method
                    spent_pre_action = method_cash + other_rent + cur_rent + plan_ver_cash
                    room_action = room_cur - ver_fee
                    feas_act = [p for p in menu if p.need <= room_action]
                    if not feas_act:
                        prune_counts['infeasible'] += 1
                        continue

                    if not ver_tuple:
                        ver_branches = [(F(1), [None], known_sub, cal_sub, sub_cur)]
                    else:
                        s_r, sp_r, vfee_r = ver_tuple[0]
                        dist_r = emp_cur.get(s_r, ())
                        if not dist_r:
                            continue
                        ver_branches = []
                        ver_by_proj = {}
                        for prob_x, sc_tup, _sp in dist_r:
                            kn_x, cal_x = dict(known_sub), dict(cal_sub)
                            for i, (s, n, _) in enumerate(rows):
                                if s == s_r and n <= sp_r:
                                    val_i = _score_from_tuple(sc_tup, n)
                                    kn_x[i] = val_i
                                    cal_x[i] = val_i
                            cal_sc = _calibrated_scores_for_record(sc_tup, dist_r, sup_cur.get(s_r, 0))
                            n_blocks_sp = max(1, int(sp_r) // N_BLOCK)
                            proj_sc = tuple(sc_tup[:n_blocks_sp])
                            proj_cal = tuple(cal_sc[:n_blocks_sp])
                            new_entry = (s_r, 'quotient', sp_r, proj_sc, proj_cal, 0)
                            st_ver = tuple(sorted((new_entry if e[0] == s_r else e for e in sub_cur), key=lambda x: x[0]))
                            sc_key_s = pack([str(F(x)) for x in sc_tup])
                            proj_k = (tuple(sorted(kn_x.items())), tuple(sorted(cal_x.items())), st_ver)
                            if allow_kernel_merge and proj_k in ver_by_proj:
                                br_slot = ver_by_proj[proj_k]
                                br_slot[0] += prob_x
                                br_slot[1].append(sc_key_s)
                                kernel_merge_stats['merged_ver_branches'] += 1
                            else:
                                br_slot = [prob_x, [sc_key_s], kn_x, cal_x, st_ver]
                                ver_by_proj[proj_k] = br_slot
                                ver_branches.append(br_slot)
                        ver_branches = [tuple(b) for b in ver_branches]

                    coupled_other_val = _coupled_other_surplus(kept_others, spent_pre_action)

                    for form_mode in ('skip', 'later', 'now'):
                        if form_mode != 'skip' and not editable:
                            continue
                        form_rent = int(form_mode != 'skip')
                        # Reserve one physical slot before choosing formation;
                        # a later same-key replacement may use less, never more.
                        if case_slot_limit is not None and other_rent + cur_rent + max(0,form_rent-material_completion_credit) > case_slot_limit:
                            prune_counts['infeasible'] += 1
                            continue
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

                        candidate = (
                            kept_others, dropped_others, other_rent, sub_cur, cur_rent, ver_fee,
                            ver_tuple, ver_branches, coupled_other_val, form_mode, form_rent,
                            coupled_h_cur, room_final, avail_p, avail_idx, work_by_idx, plan_need,
                        )
                        offer(len(proposals), 1, *candidate)
                        proposals.append(candidate)

        # The whole first-visit frontier is executable before any optional
        # visit starts. Never discard a funded incumbent on interruption.
        completed_depth = 1
        if best_plan is not None:
            first_offer = dict(value=best_plan['total_value'], action=list(best_plan['chosen_program'].action()),
                               choice=best_plan['form_choice'], work=meter.spent)
        if not proposals or best_plan is None:
            stop_kind = 'certified_exact' if best_plan is not None else 'no_candidate'
            u_global = F(best_plan['total_value']) if best_plan is not None else F(0)
            upper_bound_known = True
            stop_detail.update(depth_stopped=1, g_upper='0', delta_cash=0, upper_bound_known=True)
        else:
            u_by_order = {o: _proposal_upper_value(o) for o in range(len(proposals))}
            upper_bound_known = True
            stopped_early = False
            stop_kind = 'certified_exact'
            m_unit = int(getattr(meter, 'unit', unit) or unit)

            def _key_min_work(k_item, d_target):
                joint, time, limit, cold_src = k_item
                dist = emp_cur if cold_src is None else {**emp_cur, cold_src: _birth_dist(cold_src)}
                m_key = (
                    joint, time, p_match0, int(est_visit_wallet), tuple(map(tuple, pred_rows)),
                    tuple(pred_visit_menu), pred_wide, price, comparison, tuple(sorted(dist.items())),
                    bool(revoke_after_use), bool(allow_fold), bool(allow_kernel_merge),
                )
                entry = dp_memo.get(m_key)
                if entry is None:
                    return 1
                _layers, values, ub_params, state_meta, _root_si, _st_tups, _env_c = entry
                need_d = min(int(d_target), int(limit))
                if len(values) >= need_d or state_meta.get('closed'):
                    return 0
                if not allow_fold:
                    return len(ub_params) * int(time)
                if len(values) == 1:
                    changed_k1 = state_meta.get('changed_k1') or set()
                    dirty_k2 = sum(
                        1 for _s, (_g, reach_s, _r) in ub_params.items()
                        if any(u in changed_k1 for u in reach_s)
                    )
                    return len(ub_params) + dirty_k2
                return max(1, int(state_meta.get('next_dirty', 1)))

            for depth in range(2, depth_limit + 1):
                L_best = F(best_plan['total_value'])
                best_ord = best_plan.get('order', -1)
                U_max = max(u_by_order.values()) if u_by_order else L_best
                g_upper = max(F(0), U_max - L_best)
                live_orders = {
                    o for o, u_v in u_by_order.items()
                    if u_v > L_best or (u_v == L_best and o != best_ord)
                }
                live_keys = [
                    key for key, users in dependents.items()
                    if key[2] >= depth and tail_upper[key] > tail_values[key]
                    and any(u in live_orders for u in users)
                ]
                has_rival_tie = any(u_by_order[o] == L_best and o != best_ord for o in live_orders)
                if (g_upper == F(0) and not has_rival_tie) or not live_keys:
                    stop_kind = 'certified_exact'
                    stop_detail.update(
                        depth_stopped=completed_depth, g_upper=str(g_upper), delta_cash=0, upper_bound_known=True,
                    )
                    stopped_early = True
                    break

                # Always evaluate zero-cost keys first, then order by GOB-8 mass/work ratio.
                def _key_sort_rank(k_item):
                    w_est = _key_min_work(k_item, depth)
                    rel_mass = sum(
                        (order_branch_masses.get(o, {}).get(k_item, F(0)) for o in dependents[k_item] if o in live_orders),
                        F(0),
                    )
                    return (
                        1 if w_est == 0 else 0,
                        rel_mass / F(max(1, w_est)),
                        tail_upper[k_item] - tail_values[k_item],
                    )

                live_keys.sort(key=_key_sort_rank, reverse=True)
                for key_pos, key in enumerate(live_keys):
                    L_best = F(best_plan['total_value'])
                    best_ord = best_plan.get('order', -1)
                    U_max = max(u_by_order.values())
                    g_upper = max(F(0), U_max - L_best)
                    live_orders = {
                        o for o, u_v in u_by_order.items()
                        if u_v > L_best or (u_v == L_best and o != best_ord)
                    }
                    has_rival_tie = any(u_by_order[o] == L_best and o != best_ord for o in live_orders)
                    if g_upper == F(0) and not has_rival_tie:
                        stop_kind = 'certified_exact'
                        stop_detail.update(
                            depth_stopped=completed_depth, g_upper='0', delta_cash=0, upper_bound_known=True,
                        )
                        stopped_early = True
                        break
                    if not any(u in live_orders for u in dependents[key]):
                        continue

                    rem_live = [
                        k2 for k2 in live_keys[key_pos:]
                        if tail_upper[k2] > tail_values[k2] and any(u in live_orders for u in dependents[k2])
                    ]
                    if not rem_live:
                        continue
                    w_min_cur = _key_min_work(key, depth)
                    if w_min_cur > 0 and allow_economic_stop:
                        w_min_all = min(_key_min_work(k2, depth) for k2 in rem_live)
                        cur_cash_k = (meter.spent + m_unit - 1) // m_unit
                        delta_cash_min = ((meter.spent + w_min_all + m_unit - 1) // m_unit) - cur_cash_k
                        if delta_cash_min > 0 and g_upper < F(delta_cash_min):
                            stop_kind = 'certified_economic'
                            stop_detail.update(
                                depth_stopped=completed_depth,
                                g_upper=str(g_upper),
                                delta_cash=int(delta_cash_min),
                                w_min_next=int(w_min_all),
                                upper_bound_known=True,
                            )
                            stopped_early = True
                            break

                    value, ub_lim = refine_tail(key, depth)
                    changed_any = False
                    if value != tail_values[key]:
                        assert value > tail_values[key]  # zero-cost exit remains available
                        tail_values[key] = value
                        changed_any = True
                    if ub_lim != tail_upper[key]:
                        tail_upper[key] = ub_lim
                        changed_any = True
                    if changed_any:
                        for order in sorted(dependents[key]):
                            offer(order, depth, *proposals[order])
                            u_by_order[order] = _proposal_upper_value(order)
                if stopped_early:
                    break
                completed_depth = depth
            if not stopped_early:
                L_best = F(best_plan['total_value'])
                U_max = max(u_by_order.values()) if u_by_order else L_best
                stop_kind = 'certified_exact'
                stop_detail.update(
                    depth_stopped=completed_depth,
                    g_upper=str(max(F(0), U_max - L_best)),
                    delta_cash=0,
                    upper_bound_known=True,
                )
            u_global = max(u_by_order.values()) if u_by_order else F(best_plan['total_value'])
    except BudgetExhausted:
        if best_plan is None:
            raise
        truncated_mid_search = True
        stop_kind = 'budget_exhausted'
        prune_counts['budget_unexplored'] += max(1, total_combo_est - explored_combos)
        upper_bound_known = bool(completed_depth >= 1 and len(u_by_order) == len(proposals) and proposals)
        u_global = max(u_by_order.values()) if upper_bound_known else None
        stop_detail.update(
            depth_stopped=completed_depth,
            budget_exhausted=True,
            upper_bound_known=upper_bound_known,
        )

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

    # Stage 3 (V21.9 Theorem D / V21.1 / GOB): compile ex-ante verifiable action-quotient
    # `partition_cells` on the winning `verified_branches` plan (`Regime A: affine_halfspace`
    # when post-reveal tail is score-invariant; `Regime B: monotone_box` when score-dependent).
    best_ord_final = best_plan.get('order')
    if (best_ord_final is not None and 0 <= int(best_ord_final) < len(proposals)
            and (best_plan.get('branch_policy') or {}).get('mode') == 'verified_branches'):
        (
            _ko_b, _do_b, _or_b, sub_cur_b, cur_rent_b, ver_fee_b,
            ver_tuple_b, ver_branches_b, _cov_b, form_mode_b, form_rent_b,
            coupled_h_b, _rf_b, avail_p_b, avail_idx_b, work_by_idx_b, _pn_b,
        ) = proposals[int(best_ord_final)]
        if len(ver_tuple_b) == 1:
            src_vb = ver_tuple_b[0][0]
            rec_vb = next((e for e in sub_cur_b if e[0] == src_vb), None)
            if rec_vb is not None:
                span_vb = int(rec_vb[2])
                m_dim_b = max(1, span_vb // N_BLOCK)
                p0_val_b = p0_base if feasible_base else avail_p_b[0]
                p0_idx_b = menu.index(p0_val_b)
                irrev_base_b = F(method_cash + _or_b + cur_rent_b + ver_fee_b + form_rent_b)
                other_cur_b = tuple(e for e in sub_cur_b if e[0] != src_vb)
                _, cal_other_b, _ = _known_and_cal_from_state(other_cur_b, rows)
                dist_vb = emp_cur.get(src_vb, ())
                sup_vb = int(sup_cur.get(src_vb, 0))
                # Match `solve_renewal_cut` line 3556: immediate branch payoff depends linearly with
                # unit weight on realized raw scores `s_tup` (while `_st_for_vec` uses calibrated `cal_sc` for future tails).
                cal_alpha_b = F(1)
                cal_betas_b = [F(0)] * m_dim_b
                cal_zero_b = dict(cal_other_b)
                for r_i, (sr, nr, _) in enumerate(rows):
                    if sr == src_vb and nr <= span_vb:
                        cal_zero_b[r_i] = cal_betas_b[nr // N_BLOCK - 1]
                c_imm_by_idx = {}
                w_imm_by_idx = {}
                for p_j in avail_p_b:
                    idx_j = menu.index(p_j)
                    c_imm_by_idx[idx_j] = (
                        (p_j.current_value(cal_zero_b) - p0_val_b.current_value(cal_zero_b)) / price
                        - F(cur_rent_b + ver_fee_b + form_rent_b)
                    )
                    w_imm_by_idx[idx_j] = [
                        cal_alpha_b * sum(
                            ((p_j.effects[r_i] - p0_val_b.effects[r_i]) / price
                             for r_i, (sr, nr, _) in enumerate(rows)
                             if sr == src_vb and nr == (k + 1) * N_BLOCK),
                            F(0),
                        )
                        for k in range(m_dim_b)
                    ]

                def _st_for_vec(s_vec_arg):
                    s_t = tuple(F(x) for x in s_vec_arg)
                    c_t = _calibrated_scores_for_record(s_t, dist_vb, sup_vb)
                    ve = (src_vb, 'quotient', span_vb, s_t, c_t, 0)
                    return tuple(sorted([*other_cur_b, ve], key=lambda x: x[0]))

                s_sentinel = (F(777, 13),) * m_dim_b
                st_sentinel = _st_for_vec(s_sentinel)
                is_regime_a = all(
                    all(
                        not any(e[0] == src_vb and e[3] == s_sentinel for e in key_t[0])
                        for key_t in _post_terms(st_sentinel, form_mode_b, p_j, coupled_h_b)[0]
                    )
                    for p_j in avail_p_b
                )

                v_depth_b = max(1, int(completed_depth))
                corner_fut_cache = {}

                def _fut_for_vec_and_sw(s_vec_arg, p_j):
                    s_t = tuple(F(x) for x in s_vec_arg)
                    ck_f = (s_t, p_j.source, p_j.width) if allow_kernel_merge else (s_t, menu.index(p_j))
                    if ck_f in corner_fut_cache:
                        return corner_fut_cache[ck_f]
                    st_v = _st_for_vec(s_t)
                    terms_v, fee_v = _post_terms(st_v, form_mode_b, p_j, coupled_h_b)
                    val_v = -fee_v
                    for key_t, mass_t in terms_v.items():
                        if key_t in tail_values and int(completed_depth) >= min(int(v_depth_b), int(key_t[2])):
                            tv = tail_values[key_t]
                        else:
                            tv, _ = refine_tail(key_t, v_depth_b)
                        val_v += mass_t * tv
                    corner_fut_cache[ck_f] = (val_v, fee_v)
                    return val_v, fee_v

                part_cells = []
                part_regime = 'affine_halfspace' if is_regime_a else 'monotone_box'
                mono_ok = True if is_regime_a else _verify_bellman_monotonicity_premises(
                    pred_visit_menu, est_visit_wallet, comparison, price,
                    emp_cur, sup_cur, st_sentinel, avail_p_b, p0_val_b,
                )
                try:
                    if is_regime_a:
                        meter.spend(max(1, len(avail_p_b)), 'compile_affine_partition')
                        c_tot_map = {}
                        irrev_map = {}
                        s_ref = (-F(1),) * m_dim_b
                        for p_j in avail_p_b:
                            idx_j = menu.index(p_j)
                            fj, efj = _fut_for_vec_and_sw(s_ref, p_j)
                            c_tot_map[idx_j] = c_imm_by_idx[idx_j] + fj
                            irrev_map[idx_j] = irrev_base_b + efj
                        observed_winners = []
                        for ba in best_plan.get('branch_actions', ()):
                            if int(ba[2]) not in observed_winners:
                                observed_winners.append(int(ba[2]))
                        ordered_stars = observed_winners + [i for i in avail_idx_b if i not in observed_winners]
                        for idx_star in ordered_stars:
                            guards = []
                            for idx_j in avail_idx_b:
                                if idx_j == idx_star:
                                    continue
                                dc = c_tot_map[idx_star] - c_tot_map[idx_j]
                                dw = [w_imm_by_idx[idx_star][k] - w_imm_by_idx[idx_j][k] for k in range(m_dim_b)]
                                allow_tie = (-irrev_map[idx_star], -idx_star) > (-irrev_map[idx_j], -idx_j)
                                guards.append(dict(
                                    rival_idx=int(idx_j),
                                    dc=str(dc),
                                    dw=[str(x) for x in dw],
                                    allow_tie=bool(allow_tie),
                                ))
                            part_cells.append(dict(
                                kind='affine_halfspace',
                                action_idx=int(idx_star),
                                action=list(menu[idx_star].action()),
                                work_reserve=int(work_by_idx_b[str(idx_star)]),
                                c_tot=str(c_tot_map[idx_star]),
                                weights=[str(x) for x in w_imm_by_idx[idx_star]],
                                irrev=str(irrev_map[idx_star]),
                                guards=guards,
                            ))
                    elif mono_ok:
                        thr_e = min(F(1), price * P.EDIT)
                        cand_boxes = []
                        if m_dim_b == 1:
                            pts = sorted({
                                F(-1), F(0), thr_e, F(1),
                                *(_score_from_tuple(es, N_BLOCK) for _, es, _ in dist_vb),
                            })
                            if len(pts) > 7:
                                pts = [pts[0], F(0), thr_e, pts[len(pts) // 2], pts[-1]]
                                pts = sorted(set(pts))
                            for bi in range(len(pts) - 1):
                                cand_boxes.append(((pts[bi],), (pts[bi + 1],)))
                        else:
                            cand_boxes.append(((F(-1),) * m_dim_b, (F(0),) * m_dim_b))
                            cand_boxes.append(((thr_e,) * m_dim_b, (F(1),) * m_dim_b))
                            for _, es, _ in dist_vb[:3]:
                                ev = [
                                    _score_from_tuple(es, (k + 1) * N_BLOCK)
                                    for k in range(m_dim_b)
                                ]
                                rad = F(1, 8)
                                lo_v = tuple(max(F(-1), x - rad) for x in ev)
                                hi_v = tuple(min(F(1), x + rad) for x in ev)
                                if (lo_v, hi_v) not in cand_boxes:
                                    cand_boxes.append((lo_v, hi_v))
                        meter.spend(max(1, len(cand_boxes)), 'compile_monotone_box_partition')
                        for l_vec, u_vec in cand_boxes:
                            fut_l_map = {}
                            fut_u_map = {}
                            irrev_map_b = {}
                            for p_j in avail_p_b:
                                idx_j = menu.index(p_j)
                                fl, efl = _fut_for_vec_and_sw(l_vec, p_j)
                                fu_v, _ = _fut_for_vec_and_sw(u_vec, p_j)
                                fut_l_map[idx_j] = fl
                                fut_u_map[idx_j] = fu_v
                                irrev_map_b[idx_j] = irrev_base_b + efl
                            mid_vec = tuple((l_vec[k] + u_vec[k]) / F(2) for k in range(m_dim_b))
                            idx_star = max(
                                avail_idx_b,
                                key=lambda ij: (
                                    c_imm_by_idx[ij]
                                    + sum((w_imm_by_idx[ij][k] * mid_vec[k] for k in range(m_dim_b)), F(0))
                                    + (fut_l_map[ij] + fut_u_map[ij]) / F(2),
                                    -irrev_map_b[ij],
                                    -ij,
                                ),
                            )
                            certified = True
                            for idx_j in avail_idx_b:
                                if idx_j == idx_star:
                                    continue
                                min_imm_d = (c_imm_by_idx[idx_star] - c_imm_by_idx[idx_j]) + sum(
                                    ((w_imm_by_idx[idx_star][k] - w_imm_by_idx[idx_j][k])
                                     * (l_vec[k] if w_imm_by_idx[idx_star][k] >= w_imm_by_idx[idx_j][k] else u_vec[k])
                                     for k in range(m_dim_b)),
                                    F(0),
                                )
                                margin_lb = min_imm_d + fut_l_map[idx_star] - fut_u_map[idx_j]
                                allow_tie = (-irrev_map_b[idx_star], -idx_star) > (-irrev_map_b[idx_j], -idx_j)
                                if margin_lb < F(0) or (margin_lb == F(0) and not allow_tie):
                                    certified = False
                                    break
                            if certified:
                                q_lo = (
                                    c_imm_by_idx[idx_star]
                                    + sum((w_imm_by_idx[idx_star][k] * (l_vec[k] if w_imm_by_idx[idx_star][k] >= 0 else u_vec[k])
                                           for k in range(m_dim_b)), F(0))
                                    + fut_l_map[idx_star]
                                )
                                q_hi = (
                                    c_imm_by_idx[idx_star]
                                    + sum((w_imm_by_idx[idx_star][k] * (u_vec[k] if w_imm_by_idx[idx_star][k] >= 0 else l_vec[k])
                                           for k in range(m_dim_b)), F(0))
                                    + fut_u_map[idx_star]
                                )
                                part_cells.append(dict(
                                    kind='monotone_box',
                                    action_idx=int(idx_star),
                                    action=list(menu[idx_star].action()),
                                    work_reserve=int(work_by_idx_b[str(idx_star)]),
                                    lower=[str(x) for x in l_vec],
                                    upper=[str(x) for x in u_vec],
                                    q_bounds=[str(q_lo), str(q_hi)],
                                ))
                except BudgetExhausted:
                    part_cells = []
                    truncated_mid_search = True
                    stop_kind = 'budget_exhausted'
                    stop_detail.update(budget_exhausted=True)

                best_plan['branch_policy'] = dict(
                    **best_plan['branch_policy'],
                    partition_regime=part_regime,
                    monotonicity_premises_verified=bool(mono_ok),
                    partition_cells=part_cells,
                    recertify_context=dict(
                        **({'open_support':True} if open_support else {}),
                        src_v=str(src_vb),
                        span_v=int(span_vb),
                        form_mode=str(form_mode_b),
                        coupled_h_cur=int(coupled_h_b),
                        visit_depth=int(v_depth_b),
                        cur_rent=int(cur_rent_b),
                        ver_fee=int(ver_fee_b),
                        form_rent=int(form_rent_b),
                        irrev_base=str(irrev_base_b),
                        sub_cur_other=[
                            [e[0], e[1], int(e[2]), list(map(str, e[3])), list(map(str, e[4])), int(e[5])]
                            for e in other_cur_b
                        ],
                        avail_idx=[int(i) for i in avail_idx_b],
                        p0_base_idx=int(p0_idx_b),
                    ),
                )

    best_plan.pop('order', None)
    best_plan.pop('pinned_placeholder', None)
    best_plan.setdefault('visit_depth', 0)
    best_plan['first_offer'] = first_offer
    best_plan['completed_depth'] = completed_depth
    best_plan['work_by_op'] = dict(meter.by_op)
    best_plan['prune_counts'] = dict(prune_counts)
    best_plan['truncated_by_budget'] = bool(truncated_mid_search or (budget_clocks < horizon))
    dormant_ub_slack = sum(
        (d.get('surplus_upper', d['surplus']) - d['surplus'] for d in best_plan['kept_others']),
        F(0),
    )
    best_plan['stop_kind'] = stop_kind
    best_plan['value_bounds'] = (
        [str(best_plan['total_value']), str(u_global + dormant_ub_slack)]
        if (upper_bound_known and u_global is not None)
        else [str(best_plan['total_value']), None]
    )
    best_plan['stop_detail'] = stop_detail
    best_plan['kernel_merge_stats'] = kernel_merge_stats

    kept_orgs = []
    released_orgs = []
    kept_other_scopes = {d['scope']:d for d in best_plan['kept_others']}
    for d in other_decisions:
        if d['scope'] in kept_other_scopes:
            chosen=kept_other_scopes[d['scope']]
            kept_orgs.extend(chosen['kept'])
            released_orgs.extend(chosen['released'])
            if chosen['reason']=='displacement_root':
                new_surv_certs.pop(pack(list(d['scope'])),None)
                d.update(chosen)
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
            dict(
                scope=list(d['scope']), surplus=str(d['surplus']),
                surplus_upper=str(d.get('surplus_upper', d['surplus'])),
                kept=[o.origin for o in d['kept']], released=[o.origin for o in d['released']],
                reason=d['reason'], hit_kind=d.get('hit_kind'),
                wake_reason=d.get('wake_reason'),
                certificate_grade=d.get('certificate_grade'),
                surplus_bounds=d.get('surplus_bounds'),
                pinned_protected=bool(d.get('pinned_protected', False)),
            )
            for d in other_decisions
        ],
        new_surv_certs=new_surv_certs,
        surv_cert_hits=surv_cert_hits,
        dormant_cert_hits=dormant_cert_hits,
        dormant_wake_counts=dormant_wake_counts,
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

