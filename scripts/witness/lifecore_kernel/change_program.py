"""Exact residual programs for the existing certified Jet consumer.

An entry (i,j,k,u,v) -> c denotes c*a**i*b**j*n**k*Da**u*Db**v.
The derivatives act on the argument, NOT on the coefficient to their left.
n is a shared parameter multiplicity, never a count of independent evidence.
No source text, callbacks or new derivative templates are deserialized.
"""
from collections import defaultdict
from fractions import Fraction
from math import ceil

from .future_use import NativeAction, NativeCut, solve_renewal_cut
from ..v_gob.requirements import Stock
from .metered_material import certify_symbolic_identity
from .unified_material import Organization, digest, pack

ID = {(0, 0, 0, 0, 0): 1}
ABI = 'logit-product-v1'
ROLE = 'change_method'


def encode(op):
    return [[*key, value] for key, value in sorted(op.items()) if value]


def bind(op, n):
    out = defaultdict(int)
    for (i, j, k, u, v), value in op.items():
        out[i, j, 0, u, v] += value * n**k
    return {key: value for key, value in out.items() if value}


def lift(argument, direction, coefficient, n, meter):
    """Compose (D + n*c) with an arbitrary residual function, by Leibniz.

    n=None leaves a free input. Both the value and the action on an unknown
    downstream argument are generated. A closed polynomial is the special
    case without derivative instructions.
    """
    meter.spend(1 + len(argument), 'derive_terms')
    out = defaultdict(int)
    for key, value in argument.items():
        # Transport the derivative to the argument.
        tail = list(key)
        tail[3 + direction] += 1
        out[tuple(tail)] += value
        # Differentiate the coefficient in the logit coordinate.
        rise = list(key)
        rise[direction] += 1
        out[key] += key[direction] * value
        out[tuple(rise)] -= key[direction] * value
        for slot, c in enumerate(coefficient):
            if c:
                shifted = list(key)
                if slot:
                    shifted[slot - 1] += 1
                if n is None:
                    shifted[2] += 1
                out[tuple(shifted)] += c * value * (1 if n is None else n)
    return {key: value for key, value in out.items() if value}


def apply(op, argument, meter, substitution=None):
    """Op(argument), including when the argument is itself an open method."""
    result = defaultdict(int)
    jets = {(0, 0): argument}
    for (i, j, k, u, v), c in sorted(op.items()):
        for x in range(u + 1):
            for y in range(v + 1):
                if (x, y) not in jets:
                    prev = jets[x, y-1] if y else jets[x-1, y]
                    d = int(y > 0)
                    jets[x, y] = (lift(prev, d, (), 0, meter) if substitution is None
                                  else apply(substitution[d], prev, meter))
        meter.spend(len(jets[u, v]), 'substitute')
        for (p, q, r, l, m), w in jets[u, v].items():
            result[i+p, j+q, k+r, l, m] += c*w
    return {key: value for key, value in result.items() if value}


def reopen(program, rules, fixed, meter):
    """Transport an already compiled method, without replaying its syntax.

    Conjugating by a product of (n-fixed) factors maps D to D+(n-fixed)c
    and fixes coefficient multiplication. Realization uses only polynomial
    operations, including at zeros. Never invert a matrix or a gate.
    """
    substitution = {}
    for d in {d for key in program for d in range(2) if key[d+3]}:
        free = lift(ID, d, rules[d], None, meter)
        # Subtract fixed*c, retaining exactly one copy of D.
        for key, value in lift(ID, d, rules[d], fixed, meter).items():
            if not any(key[3:]):
                free[key] = free.get(key, 0) - value
        substitution[d] = free
    return apply(program, ID, meter, substitution)


def compile_word(word, rules, n, meter, argument=None):
    op = ID if argument is None else argument
    for d in word:
        op = lift(op, d, rules[d], n, meter)
    return op


def recover_generator(op, word, meter):
    """Reconstruct the *operator that built this operator* from its symbol.

    For commuting certified log derivatives the coefficient one order
    below the leading term in direction d is count(d) times the multiplier
    for that direction. No derivative order template or replay is needed.
    """
    counts = (word.count(0), word.count(1))
    meter.spend(len(op), 'recover_builder')
    if op.get((0, 0, 0, *counts)) != 1:
        raise ValueError('missing principal symbol')
    result = {}
    for d, count in enumerate(counts):
        if not count:
            continue
        target = list(counts)
        target[d] -= 1
        unit = (1, 0) if d == 0 else (0, 1)
        builder = {(0, 0, 0, *unit): 1}
        for (i, j, k, u, v), c in op.items():
            if (u, v) == tuple(target):
                if c % count:
                    raise ValueError('nonintegral symbol')
                builder[i, j, k, 0, 0] = c // count
        result[str(d)] = encode(builder)
    return result


def projected_rule(op, word, size, rule):
    """Lower a generated operator back into the ordinary Jet.

    In (D + n*c)^r the coefficient of D^(r-1) is r*n*c. All
    differentiations of a coefficient have lower order. Verify the whole
    polynomial before exporting its per-factor action, without division at
    gate singularities. Mixed words can still be used as higher methods.
    """
    if len(set(word)) != 1:
        return None
    d = word[0]
    target = [0, 0]
    target[d] = len(word) - 1
    row = {(i, j): v for (i, j, k, u, w), v in op.items() if [u,w] == target}
    scale = size * len(word)
    basis = ((0, 0), (1, 0), (0, 1))
    expected = {p: c*scale for p,c in zip(basis, rule, strict=True) if c}
    if row != expected:
        raise ValueError('unproved lowering')
    return [row.get(p, 0)//scale for p in basis]


def packet_binding(body, size, rules):
    """Read an optional, already paid lowering. Strictly local to one packet."""
    methods = body.material.rows('continuation', key='change:0')
    if not methods or 0 not in rules:
        return None
    obj, = methods
    roots = body.continuations('relation_rule')
    if (obj.model != ABI or len(roots) != 1 or
            not obj.matches(ABI, dict(role=ROLE, seed=digest(roots[0].content()))) or
            obj.payload['n'] not in (None, size) or
            obj.payload['lowered'] != list(rules[0])):
        return None
    return obj


def choose_binding(meter, detail, old, size, mode):
    """Quote a second use on the TWO observed spans, not an oracle horizon.

    Cost proxy in metered work units. Duplicate formation costs the work
    already observed on the previous successful prefix. Opening a binder
    is quoted at one work unit per previous normal-form term.
    This empirical bid is separate from the charge for actual execution.
    """
    prior = old.payload
    if mode == 'fixed':
        return size
    replay_units = prior['formation']
    meter.spend(1, 'compare')
    # A guarded program can be used on the current span. It would need a
    # fresh prefix at the previous span. The open program covers both.
    from fractions import Fraction
    quotes = {'ground': Fraction(replay_units, 2), 'abstract': len(prior['op'])}
    menu = tuple(NativeAction(name, utility=-cost) for name, cost in quotes.items())
    outcome = solve_renewal_cut(NativeCut(menu, Stock(), Stock()), meter=meter)
    detail.update(binding=outcome['action'], bids={k: str(v) for k,v in quotes.items()})
    return None if outcome['action'] == 'abstract' else size


def derive(body, root, ticket, version, block, word, size, meter, detail, mode, capacity):
    """A grounded use can leave an open compiler. A later failed guard
    generalizes the *compiler's binding* by replay with a formal input.
    No generalization on agreement of numerical outputs alone.
    """
    meter.spend(2, 'bind')
    rules = body.certified_rules()[block]
    for d in set(word):
        meter.spend(2, 'certify')
        if d not in rules or not certify_symbolic_identity(block, d, rules[d]):
            detail['reject'] = 'unproved direction'
            return None
    seed = digest(root.content())
    key = f'change:{block}'
    domain = {'role': {'eq': ROLE}, 'seed': {'eq': seed}}
    if mode in ECONOMIC:
        if block or set(word) != {0} or tuple(rules[0]) != (1,-1,0):
            detail['reject'] = 'unsupported factorization'
            return None
        return factored_use(body,ticket,version,word,size,meter,detail,mode,capacity,domain,rules[0])
    old = body.material.rows('continuation', key=key)
    parent = old[0] if old else None
    n = size
    inherited = {}
    start = 0
    if parent:
        meter.spend(1 + ceil(len(parent.content())/256), 'read_method')
        if parent.model != ABI or parent.domain != domain:
            detail['expired'] = True
        elif parent.last >= version:
            detail['reject'] = 'nonfresh'
            return None
        else:
            p = parent.payload
            prefix = p['word']
            if p.get('form') and word[:len(prefix)] == prefix:
                # The general caller can consume either realization, including
                # a previously generated length-free regeneration program.
                if p['form'] == 'recipe':
                    op = expand_rows(p['rows'],size,meter)
                    p = dict(p,n=size,op=encode(op))
                else:
                    op = {tuple(r[:-1]):r[-1] for r in p['op']}
                p = dict(p,builders=recover_generator(op,prefix,meter))
            if word[:len(prefix)] == prefix:
                # The previous prefix is a function, not a table of its values.
                # Withholding preserves all input receipts and read charges.
                if p['n'] is None or p['n'] == size:
                    n = p['n']
                    if mode != 'cut':
                        inherited = {tuple(row[:-1]): row[-1] for row in p['op']}
                        start = len(prefix)
                        detail['consume'] = digest(parent.content())
                else:
                    detail['refuted_binding'] = p['n']
                    n = choose_binding(meter, detail, parent, size, mode)
                    if n is None:
                        detail['revision_of'] = digest(parent.content())
                        if mode != 'cut':
                            inherited = reopen({tuple(r[:-1]): r[-1] for r in p['op']},
                                               rules, p['n'], meter)
                            meter.spend(len(inherited), 'old_domain')
                            if encode(bind(inherited, p['n'])) != p['op']:
                                raise ValueError('lost old domain')
                            start = len(prefix)
                            detail['transported'] = start
    before = meter.spent
    # The method cut preserves the product, withholding only its builder.
    # Its validity is tied to the same root, binder and consumed prefix.
    builders = (p['builders'] if start and 'consume' in detail else {})
    result = inherited or ID
    for d in word[start:]:
        # Lower each acquired rule to a function on arbitrary methods; the
        # same substitution executes a learned function or builds a new one.
        if str(d) in builders and mode != 'cut_builder':
            meter.spend(1, 'invoke_builder')
            outer = {tuple(r[:-1]): r[-1] for r in builders[str(d)]}
            detail['builder_from'] = detail['consume']
        else:
            outer = lift(ID, d, rules[d], n, meter)
        result = apply(outer, result, meter)
    formation = meter.spent - before + (parent.payload['formation'] if start else 0)
    meter.spend(len(result), 'instantiate')
    actual = bind(result, size)
    # Apply to constant 1. Keep all higher terms in the method for the next
    # caller, including calls with nonconstant functional arguments.
    value = {k: c for k, c in actual.items() if k[3:] == (0, 0)}
    detail.update(span=size, free=n is None, prefix=start, built=len(word)-start,
                  output=digest(pack(encode(actual))))
    if mode != 'cold' and (start != len(word) or 'transported' in detail):
        meter.spend(len(actual), 'lower')
        lowered = projected_rule(actual, word, size, rules[word[0]])
        builders = recover_generator(result, word, meter)
        payload = dict(builders=builders, role=ROLE, word=word, n=n, op=encode(result), formation=formation,
                       lowered=lowered,
                       parent=detail.get('consume') or detail.get('revision_of'))
        obj = Organization('continuation', key, ABI, domain, 0, 0, payload, ticket, version)
        meter.spend(1 + ceil(len(obj.content())/256), 'emit_method')
        if body.material.replace_group('continuation', (), (obj,), capacity):
            detail['publish'] = digest(obj.content())
    return dict(op=actual, value=value)


ECONOMIC = ('joint','frozen','discard','always','open_only','lock_support','successor','cut_successor')


# Factor the same lift in z=1-a. D z=z²-z, so (D+n*z) z^k
# = (n+k) z^(k+1)-k z^k. Factoring out the rising factorial (n)_k
# leaves a length-independent program, including on a nonconstant client.
def factored_rows(order, rows, meter):
    rows = list(rows[:order+1]) or [[1]]
    for j in range(len(rows), order+1):
        meter.spend(j+1, 'generate_row')
        prev = rows[-1]
        rows.append([0]+[prev[k-1]-k*prev[k] for k in range(1, j)]+[prev[-1]])
    return rows


def expand_rows(rows, n, meter, prior=None):
    """The coefficient of D^(r-j) is binom(r,j) times T^j(1).
    Project the already expanded triangle onto any other requested order.
    Only missing rows need a change of basis.
    """
    from math import comb
    # Convert the open z basis to the original a basis at the public boundary.
    r = len(rows)-1
    rising = [1]
    for k in range(r):
        rising.append(rising[-1]*(n+k))
    out = {}
    if prior:
        previous = len(prior['word'])
        for i, _, _, u, _, c in prior['op']:
            j = previous-u
            if j <= r:
                meter.spend(1, 'read_result')
                value, remainder = divmod(c,comb(previous,j))
                if remainder:
                    raise ValueError('invalid divided derivative')
                out[i,0,0,r-j,0] = value*comb(r,j)
    for j, row in enumerate(rows):
        if prior and j <= previous:
            continue
        meter.spend(len(row), 'bind_row')
        scale = comb(r, j)
        for k, v in enumerate(row):
            if v:
                meter.spend(k+1, 'expand_row')
                for i in range(k+1):
                    key = (i, 0, 0, r-j, 0)
                    out[key] = out.get(key, 0)+scale*v*rising[k]*comb(k, i)*(-1)**i
    return {k:v for k,v in out.items() if v}


def edit_radius(body, ticket, meter, detail, rate):
    """Local response on the radius of the actual first-coordinate proposal."""
    import json
    from math import ulp
    meter.spend(2, 'read_credit')
    row = body.c.execute('SELECT grad,theta_before,theta_after FROM credit WHERE ticket=?',
                         (ticket,)).fetchone()
    if not row:
        return None
    g = json.loads(row['grad'])
    delta = json.loads(row['theta_after'])[0]-json.loads(row['theta_before'])[0]
    radius = max(abs(delta), rate*min(1., abs(g[0]))) if g else abs(delta)
    if not 0 <= radius < 1:
        return None
    # |sigmoid(t+h)^n| <= 1 for real t and |h|<=1 (cos(Im h)>0).
    # The Cauchy tail bound concerns the scalar factor only.
    order = 1
    while radius**(order+1)/(1-radius) > ulp(1.0):
        meter.spend(1, 'precision')
        order += 1
        if order > 32:
            return None
    detail.update(radius=radius, tail_bound=radius**(order+1)/(1-radius),
                  edit=delta if delta else (-rate*max(-1.,min(1.,g[0])) if g else 0.),
                  theta=json.loads(row['theta_before'])[0])
    return order


def work_pair(r):
    # Exact work for factored_rows and expand_rows. All nonzero k>=1.
    gen = r*(r+3)//2
    bind = gen+2 + r*(r+1)*(r+5)//6
    return gen, bind


def learned_support(trace, history, meter):
    """Regenerate a minimal applicability condition from paid successor pairs.

    A repeat of the current use favors the bound result. A counterexample
    must differ on a retained public coordinate. Conflicting observations
    for the *same* input remain in the same empirical distribution.
    """
    from ..v_gob.condition_discovery import least
    pairs = list(zip(history[1:], history[:-1]))
    clashes = []
    for before, after in pairs:
        meter.spend(1, 'test_condition')
        if before[0] != after[0]:
            diff = tuple(i for i, (a,b) in enumerate(zip(trace,before)) if a != b)
            if diff:
                clashes.append(diff)
    guard = least(clashes)
    matches = [(before[0]==after[0],after[1]) for before,after in pairs
               if all(trace[i] == before[i] for i in guard)]
    return guard, matches


def validate_forecast(old, hit, meter, detail):
    """Score two forecasts made before this use, with identical targets."""
    if not old.get('forecast') or not old.get('prior'):
        return False
    meter.spend(2, 'verify_forecast')
    errors = [(Fraction(*old[k])-int(hit))**2 for k in ('forecast','prior')]
    detail['forecast_loss'] = [str(x) for x in errors]
    return errors[0] < errors[1]


def revise_use_rule(old, effects, meter, detail, *, cut=False):
    """Right residual of the history under the current product's use.

    Extend an empirical suffix only while its receipts have the same
    effect on reuse. Store the forecast before seeing any new outcome.
    A held-out win can license the same predicate after a restart. Its
    original fitted observations are not reused as the test sample.
    """
    hit = effects[0][0]
    accepted = False
    if old.get('suffix') is not None:
        accepted = validate_forecast(old, hit, meter, detail)
        detail['tested'] = old['ticket']
    support = []
    for effect in effects:
        meter.spend(1, 'extend_residual')
        if effect[0] != hit:
            break
        support.append(effect)
    if len(support) == len(effects):
        return (), effects
    detail.update(suffix=len(support), forecast=[int(hit),1],
                  prior=[sum(int(e[0]) for e in effects),len(effects)])
    if accepted and old['forecast'][0] == hit and not cut:
        # The guard restricts only empirical applicability. The certificate
        # for the operator is required afresh, regardless of this score.
        return (('same_span',int(hit)),), support
    return (), effects


def formation(body, detail, meter, size, order, held, mode, capacity):
    """One public successor under the empirical conditional distribution, with no future reads."""
    import json
    from ..v_gob.production import Step
    from ..v_gob.requirements import Phase
    from .metered_material import WORK_UNITS_PER_CASH as unit
    if mode == 'discard':
        return 'discard'
    if mode == 'always':
        return 'bound'
    if mode == 'open_only':
        return 'recipe'
    meter.spend(1, 'lookback')
    hist = []
    for row in body.c.execute("SELECT detail FROM lease WHERE kind='change-use' ORDER BY seq DESC LIMIT 4"):
        meter.spend(1, 'read_use')
        e = json.loads(row[0])
        if (e.get('seed') == detail['seed'] and e.get('factored') and
                e.get('version', detail['version']) < detail['version'] and
                not e.get('aborted') and e.get('output') and
                e['ticket'] not in {x['ticket'] for x in hist}):
            hist.append(e)
    if not hist:
        return 'discard'
    old = hist[0]
    trace = (size,order)
    past = [(h['span'],len(h['directions'])) for h in hist]
    detail['after_use'] = dict(ticket=old['ticket'], bound=int(past[0][0]==size),
                               recipe=min(order,past[0][1]))
    gen, _ = work_pair(order)

    def bound_saving(same_span, r):
        if not same_span:
            return 0
        g, b = work_pair(min(r,order))
        return b-1 if r <= order else b-1-g

    # Any empirical conditional mean lies below its largest observed payoff.
    # Before buying a separator or a lattice, upper-bound each form on the
    # whole support. A nontrivial funded buy vs drop costs at least two
    # pulls, one debit and two folds, in addition to material and reading.
    # GOB-12 quotient by the effect on the product. A transition 8->16
    # is a miss even when pricing a new organization of span 16.
    effects = [(before[0]==after[0],after[1]) for before,after in zip(past,[trace]+past)]
    # Causal ablation: freeze only the distribution used to value the
    # next call after its first full window. Continue observing and paying.
    if mode == 'lock_support':
        locked = old.get('locked_support')
        if locked or len(effects) == 4:
            detail['locked_support'] = locked or effects
            effects = detail['locked_support']
    if not held:
        upper = max([work_pair(min(r,order))[0] for _,r in effects] +
                    [bound_saving(s,r) for s,r in effects])
        lower = 5 + order+1 + 2*(2+ceil((gen+1)/32))
        if upper <= lower:
            detail['screen'] = [upper,lower]
            return 'discard'
    # The newest transition may refute a forecast, never train its own
    # guard. Compare inherited public forecasts on this disjoint use.
    guard, matches = (), effects
    if len({s for s,r in effects}) == 1:
        # All the observed effects agree on applicability. No proper
        # same-effect suffix exists. The last forecast still settles.
        if mode in ('successor','cut_successor') and old.get('suffix'):
            validate_forecast(old, effects[0][0], meter, detail)
            detail['tested'] = old['ticket']
    elif mode in ('successor','cut_successor'):
        guard, matches = revise_use_rule(old, effects, meter, detail, cut=mode=='cut_successor')
    else:
        proposal, fit = learned_support(trace,past,meter)
        if proposal and fit:
            detail['proposal'] = [[i,trace[i]] for i in proposal]
            detail['forecast'] = [sum(hit for hit,_ in fit),len(fit)]
            detail['prior'] = [sum(hit for hit,_ in effects[1:]),len(effects)-1]
        approved = validate_forecast(old,effects[0][0],meter,detail)
        if mode not in ('frozen','lock_support') and approved and proposal and fit:
            # Validate the transported rule on the same coordinates.
            if old['proposal'] == [[i,trace[i]] for i in proposal]:
                guard, matches = proposal,fit
    detail['guard'] = ([list(g) for g in guard] if mode in ('successor','cut_successor')
                       else [[i,trace[i]] for i in guard])
    detail['revised'] = old.get('guard',[]) != detail['guard']
    samples = matches or effects
    # A bound triangle supplies lower orders at exactly its own span.
    same = sum(hit for hit,r in samples)
    reusable = sum(work_pair(min(r,order))[0] for s,r in samples)
    detail['support'] = [len(samples),same,reusable]
    room = held is not None or len(body.material.population('continuation')) < capacity
    choices = []
    payload = held.payload if held and held.domain.get('seed',{}).get('eq')==detail['seed'] else {}
    for name in ('discard','recipe','bound'):
        if name != 'discard' and not room:
            continue
        keep = (name == payload.get('form') and len(payload['word'])>=order and
                (detail.get('bound_hit') or name == 'recipe'))
        # One quoted maintenance/read charge per observed successor. Use
        # actual debits at execution, never credit these estimates as income.
        rent = 2 + ceil((gen+1)*(1 if name=='recipe' else 3)/32)
        if name == 'discard':
            work, gain = int(bool(held)), 0
        else:
            work = 0 if keep else order+1+rent
            if name=='recipe' and detail.get('bound_hit') and detail['shared_order']==order:
                work += gen
            saving = reusable if name=='recipe' else sum(bound_saving(s,r) for s,r in samples)
            gain = Fraction(saving,len(samples)) - rent
        fee = ceil(work/unit)
        steps = (Step(name,0,Phase(fee,fee),0,None),) if fee else ()
        choices.append(NativeAction(name,steps,Fraction(gain,unit)))
    # A retained method can carry the earlier maximizing action forward.
    # Validate its dominance against every current rival before reusing
    # that proof. All other cases (including replacement) use the full cut.
    # The previous action is a proposal, never a license. A different
    # statistical guard need not invalidate an implementation freshly
    # certified on this seed. Reprice all feasible rivals even when the
    # old guard matches. Keep the historical control's original charges.
    current_proposal = (held and held.model == ABI and
                        held.domain == {'role': {'eq': ROLE}, 'seed': {'eq': detail['seed']}} and
                        old.get('choice') == payload.get('form') and 'choice' in old)
    if (current_proposal and (old.get('guard') == detail['guard'] or
                              mode in ('successor','cut_successor'))):
        meter.spend(len(choices), 'verify_decision')
        winner = next((a for a in choices if a.name==old['choice'] and not a.steps),None)
        if winner and all(winner.utility > a.utility-sum(s.phase.debit for s in a.steps)
                          for a in choices if a != winner):
            detail['proof_from'] = old['ticket']
            return winner.name
    # Subtract common governance before promising a production.
    cash = max(0, (meter.active_limit-meter.spent-sum(2+len(a.steps) for a in choices))//unit)
    outcome = solve_renewal_cut(NativeCut(tuple(choices),Stock(cash=cash),Stock()),meter=meter)
    detail['bids'] = {k:str(v) for k,v in outcome['values'].items()}
    return outcome['action'] or 'discard'


def factored_use(body, ticket, version, word, n, meter, detail, mode, capacity, domain, rule):
    key = 'change:0'
    order = len(word)
    meter.spend(1, 'read_header')
    existing = body.material.rows('continuation', key=key)
    held = existing[0] if existing else None
    if (held and held.last >= version) or body.c.execute(
            "SELECT 1 FROM lease WHERE kind='change-use' AND json_extract(detail,'$.ticket')=? "
            "AND json_extract(detail,'$.factored')=1 AND json_extract(detail,'$.aborted')=0 LIMIT 1",
            (ticket,)).fetchone():
        detail['reject'] = 'nonfresh'
        return None
    payload = {}
    if held and held.domain == domain and held.model == ABI:
        payload = held.payload
        meter.spend(1+ceil(len(held.content())/256), 'read_method')
    detail.update(factored=True, span=n)
    rows = payload.get('rows', [])
    prior = payload if payload.get('form') == 'bound' and payload['n']==n else None
    if prior:
        detail['bound_hit'] = True
        detail['shared_order'] = min(len(prior['word']),order)
    if prior and order <= len(prior['word']):
        actual = expand_rows([None]*(order+1),n,meter,prior)
    else:
        rows = factored_rows(order, rows, meter)
        actual = expand_rows(rows,n,meter,prior)
    if payload.get('rows') or detail.get('bound_hit'):
        detail['consume'] = digest(held.content())
    detail['output'] = digest(pack(encode(actual)))
    if 'radius' in detail:
        # Read every lower Jet out of the same open operator. This checks
        # the proposed edit; no second model or extra debit-free evidence.
        from math import comb, exp, factorial, fsum
        meter.spend(len(actual), 'effect')
        a = 1/(1+exp(-detail['logit']))
        h = detail['edit']
        approx = a**n * fsum(c*a**i*h**(order-u)/(comb(order,u)*factorial(order-u))
                            for (i,_,_,u,_),c in actual.items())
        detail['response'] = approx
    form = formation(body,detail,meter,n,order,held,mode,capacity)
    detail['choice'] = form
    if form == 'discard':
        if held:
            meter.spend(1,'release')
            body.material.release('continuation',key)
    elif not (form == payload.get('form') and len(payload['word'])>=order and
              (detail.get('bound_hit') or form == 'recipe')):
        if form == 'recipe' and not rows:
            rows = factored_rows(order, [], meter)
        meter.spend(order+1, 'lower')
        lower = projected_rule(actual,word,n,rule)
        p = dict(role=ROLE, form=form, word=word, lowered=lower,
                 formation=sum(work_pair(order)),
                 n=n if form=='bound' else None,
                 parent=detail.get('consume'))
        if form == 'recipe':
            p['rows'] = rows
        else:
            p['op'] = encode(actual)
        obj = Organization('continuation',key,ABI,domain,0,0,p,ticket,version)
        meter.spend(1+ceil(len(obj.content())/256),'emit_method')
        if body.material.replace_group('continuation',(),(obj,),capacity):
            detail['publish'] = digest(obj.content())
    return dict(op=actual,value={k:v for k,v in actual.items() if k[3:]==(0,0)})
