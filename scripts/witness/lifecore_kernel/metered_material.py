"""LC02 / LC04 / LC06 / LC09 / LC10 / LC13 / LC14 / LC15 / LC16 / LC17 / LC19 / LC20:
Phase 5 Runtime Contract Closure:
1. Pre-execution `ComputeMeter` INSIDE `Material.produce` (`MeteredMaterial`), eliminating
   all free pre-admission planning (`preview_cert`) and free guard discovery (`discover`);
   partial work executed before `BudgetExhausted` is ALWAYS billed (`0 < spent => 1 <= fee`).
2. Value-function & evidence-version bound `LC14` validity regions (`menu_sig`,
   `evidence_version`, `value_vector`), blocking cross-value-function merges and
   enforcing metered endpoint revalidation when empirical value updates.
3. `LC17 + LC20` symbolic polynomial relational certification (`sympy`) inside
   `Material(kind='continuation', role='relation_rule')`: true compute inheritance
   reducing actual matrix products (`compose`: `10 -> 7`, `apply`: `5 -> 4`) and
   serialized bytes (`1+6N -> 1+5N+8`), plus `rejected_clashes` hot-start reducing
   actual `discover` `ComputeMeter` steps—with ZERO hand-coded price discounts.
4. `LC16` variable read granularity (`blocks in {1, 2, 3}`), changing short-read
   interface (`AdaptivePort`, `cap in {1, 3}`), public hazard-operator posterior
   transport (`HAZARD=0.065`), and real world-shift recovery (`cap: 3 -> 1 -> 3`).
"""
from fractions import Fraction
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path

import numpy as np
import sympy as sp

from ..v_gob.condition_discovery import discover, least
from ..v_gob.production import Step
from ..v_gob.requirements import Phase, Stock, one
from .generative_closure import (
    ALT_BIRTH_FEE,
    ALT_MAINT_FEE,
    BELIEF_SCALE,
    EDIT_DIRS,
    PHYS_MAX_CONTINUATIONS,
    PREV_CLASSES,
    QUANT_SCALE,
    RIGHT_DUTY_PLAN,
    RIGHT_POLICY_SCOPE,
    RIGHT_PREFIX_STATE,
    SOURCES,
    dyadic_anchor,
    edit_dir_label,
    eval_tree,
    instantiate_shape,
    pull_tree,
    project_public_word,
    shapley_four_mask,
    solve_public_menu,
    solve_projected_public_menu,
    tree_nodes,
    tree_shape,
)
from .paid_program import ROWS, body_type as base_body_type, common_prefix, contract, quotient, row_data
from .strict_budget_partition import BudgetExhausted, ComputeMeter
from .unified_material import Material, Organization, digest, pack, prefix_digest, prev_class

CLOSURE_V5_MODEL = 'lifecore_metered_closure_v5'
REL_MODEL = 'lifecore_symbolic_rel_v5'
RIGHT_REL_RULE = 8
RIGHT_IFACE_PLAN = 16

WORK_UNITS_PER_CASH = 8
MAX_STEP_ESCROW = 16
MIN_CERT_RESERVE = 2

# LC16 public hazard model matching V21.35 `changing.py` (`cap in {1, 3}`, `HAZARD = 0.065`).
HAZARD = 0.065
N_BLOCK = 8

# LC17 symbolic polynomial ring over independent symbols `(a, b, I, K, V)`.
_A_SYM, _B_SYM, _I_SYM, _K_SYM, _V_SYM = sp.symbols('a b I K V')
_GATES_SYM = (_A_SYM, _B_SYM)
_BASE_SYM = (_A_SYM * (_I_SYM - _B_SYM * _K_SYM), _B_SYM * _V_SYM)
_DERIV_SYM = tuple(tuple(sp.diff(e, g) * g * (1 - g) for g in _GATES_SYM) for e in _BASE_SYM)
REL_GRAMMAR = tuple(
    sorted(itertools.product((-1, 0, 1), repeat=3), key=lambda c: (sum(abs(x) for x in c), c))
)


def rel_coeff(c, a_val, b_val):
    return c[0] + c[1] * a_val + c[2] * b_val


def certify_symbolic_identity(block: int, direction: int, c) -> bool:
    """Formal polynomial ring check (`DERIV[block][dir] - coeff(c, a, b) * BASE[block] == 0`)."""
    if block not in (0, 1) or direction not in (0, 1) or tuple(c) not in REL_GRAMMAR:
        return False
    return bool(sp.Poly(_DERIV_SYM[block][direction] - rel_coeff(c, _A_SYM, _B_SYM) * _BASE_SYM[block],
                        _A_SYM, _B_SYM, _I_SYM, _K_SYM, _V_SYM).is_zero)


def transport_interface_belief(p: np.ndarray) -> np.ndarray:
    """V21.35 `changing.py` hazard operator posterior prediction across one step."""
    p_arr = np.asarray(p, dtype=float)
    q = (1.0 - HAZARD) * p_arr + HAZARD * np.array([p_arr[1], p_arr[0]], dtype=float)
    b = int(round(BELIEF_SCALE * float(q[1])))
    return np.array([BELIEF_SCALE - b, b], dtype=float) / BELIEF_SCALE


def condition_interface_belief(p: np.ndarray, seen_cap_blocks: int | None) -> np.ndarray:
    """Update belief only from settled actual receipt block count (`seen_cap_blocks in {1, 3}`)."""
    if seen_cap_blocks is None:
        return np.asarray(p, dtype=float)
    like = np.array([seen_cap_blocks == 1, seen_cap_blocks == 3], dtype=float)
    w = np.asarray(p, dtype=float) * like
    s = float(w.sum())
    if s <= 0.0:
        return np.array([float(seen_cap_blocks == 1), float(seen_cap_blocks == 3)], dtype=float)
    return w / s


class MeteredMaterial(Material):
    """Unified `Material` whose `produce_metered` executes ALL computation INSIDE the meter!

    Eliminates free pre-admission solving (`preview_cert`) and free guard compilation (`discover`).
    On `BudgetExhausted` mid-flight, already-spent units are ALWAYS billed (`0 < spent => fee >= 1`).
    """

    def produce_metered(
        self,
        step_name: str,
        ledger_kind: str,
        uses_rights: int,
        makes_rights: int,
        rights_now: int,
        wallet_now: int,
        tail_stock: Stock,
        max_escrow_cash: int,
        work_units_per_cash: int,
        charge_fn,
        emit_fn,
        detail: dict | None = None,
    ):
        avail_cash = max(0, int(wallet_now) - int(tail_stock.cash))
        escrow = min(int(max_escrow_cash), avail_cash)
        has_rights = (int(rights_now) & int(uses_rights)) == int(uses_rights)
        if not has_rights or escrow <= 0:
            return False, None, ComputeMeter(0, reserve_fallback=0), 0

        meter = ComputeMeter(quota=escrow * int(work_units_per_cash), reserve_fallback=0)
        aborted = False
        result = None
        try:
            result = emit_fn(meter)
        except BudgetExhausted:
            aborted = True
        fee = math.ceil(meter.spent / work_units_per_cash) if meter.spent > 0 else 0
        assert fee <= escrow, (fee, escrow, meter.spent)
        if fee > 0:
            meta = dict(detail or {})
            meta.update(
                step=step_name,
                spent_units=meter.spent,
                quota=meter.quota,
                aborted=aborted,
                by_op=dict(meter.by_op),
                makes_rights=int(makes_rights),
            )
            charge_fn(ledger_kind, int(fee), meta)
        if aborted:
            return False, None, meter, int(fee)
        return True, result, meter, int(fee)


def _canonical_menu_signature(menu_b: dict, action_order: tuple[str, ...], evidence_version: str) -> tuple[str, list]:
    """Bind EVERY legal action, edge mark, rational reward, guard, debit, and child signature."""
    vec = []
    for act in action_order:
        if act not in menu_b:
            continue
        act_edges = []
        for mark, _p_frac, r_frac, guard, debit, child_fn in menu_b[act]:
            child_sig = None if child_fn is None else _canonical_menu_signature(child_fn(), action_order, evidence_version)[0]
            act_edges.append([str(mark), str(r_frac), int(guard), int(debit), child_sig])
        vec.append([act, act_edges])
    sig = digest(pack(dict(ev=str(evidence_version), menu=vec)))
    return sig, vec


def certify_public_tree_metered(
    menu_fn,
    action_order: tuple[str, ...],
    b: int,
    safe_floor: int,
    evidence_version: str,
    context_tag: str,
    meter: ComputeMeter | None = None,
    extra_anchor: bool = True,
    *, required_action: str | None = None,
):
    """Compile and certify an `LC13/14` continuation certificate INSIDE `meter`,
    strictly binding `evidence_version`, full rational `value_vector`, and `menu_sig`!
    """
    assert 0 <= b <= BELIEF_SCALE
    if meter is not None:
        meter.spend(1, 'plan_menu_eval')
    menu_b = menu_fn(b)
    menu_sig, value_vector = _canonical_menu_signature(menu_b, action_order, evidence_version)
    if meter is not None:
        meter.spend(max(1, len(menu_b)), 'plan_bellman')
    t_b, val_b, need_b = solve_projected_public_menu(menu_b, action_order, safe_floor)
    # A consumer needing only a particular optimal action can project the
    # already paid point solve. A nonmatching action has no certificate
    # consumer here; do not produce its unused anchor or continuation proof.
    # Default retains the entire historical certificate contract.
    if required_action is not None and t_b[0] != required_action:
        return None
    sh_b = tree_shape(t_b)
    anchors = [dict(b=int(b), value=str(val_b))]
    lo = hi = int(b)

    if extra_anchor and 0 < b < BELIEF_SCALE:
        a = dyadic_anchor(b)
        if a != b and 0 < a < BELIEF_SCALE:
            if meter is not None:
                meter.spend(1, 'plan_anchor_eval')
            menu_a = menu_fn(a)
            menu_sig_a, _ = _canonical_menu_signature(menu_a, action_order, evidence_version)
            if menu_sig_a == menu_sig and set(menu_a) == set(menu_b):
                if meter is not None:
                    meter.spend(max(1, len(menu_a)), 'plan_anchor_bellman')
                t_a, val_a, _ = solve_projected_public_menu(menu_a, action_order, safe_floor)
                inst_a = instantiate_shape(sh_b, menu_a)
                if inst_a is not None:
                    inst_value, need_inst = project_public_word(inst_a, safe_floor)
                    if inst_value == val_a and tree_shape(t_a) == sh_b and need_inst == need_b:
                        lo, hi = sorted((int(b), int(a)))
                        anchors = [
                            dict(b=lo, value=str(val_b if lo == b else val_a)),
                            dict(b=hi, value=str(val_a if hi == a else val_b)),
                        ]

    return dict(
        context_tag=str(context_tag),
        evidence_version=str(evidence_version),
        menu_sig=menu_sig,
        value_vector=value_vector,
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


def terminal_edit_proof_key(menu):
    """Exact value/guard/debit identity of a public terminal edit menu.

    This key proposes an old proof, never confers a right. The actual
    rebinder still validates all endpoints, probabilities and the floor.
    """
    return pack(_canonical_menu_signature(menu, ('apply', 'skip'), '')[1])


def terminal_edit_regeneration_key(cert):
    """Identity of a terminal proof as regeneration material, not authority.

    Exactly the fields overwritten or removed by a successful rebind are
    quotiented. The old signature must itself bind the original vector;
    a malformed witness is not eligible for contraction.
    """
    vector = cert.get('value_vector')
    if (cert.get('action') != 'skip' or not vector
            or cert.get('menu_sig') != digest(pack(dict(
                ev=str(cert.get('evidence_version')), menu=vector)))):
        return None
    if any(edge[-1] is not None for _, edges in vector for edge in edges):
        return None
    overwritten = {'context_tag', 'evidence_version', 'menu_sig', 'tree',
                   'lo', 'hi', 'value', 'anchors', 'covered_cells'}
    material = {k:v for k,v in cert.items() if k not in overwritten}
    # Requested endpoints and anchor values are part of the production
    # capability: do not equate a narrow witness with a wider witness.
    material.update(lo=cert['lo'], hi=cert['hi'],
                    anchors=sorted(cert['anchors'], key=lambda a:int(a['b'])))
    return pack(material)


def terminal_edit_parent(candidates, b, *, extra_anchor, local=None, meter=None):
    """Select one compatible paid witness; preserve a local donor tie-break."""
    points = {int(b)}
    if extra_anchor and 0 < b < BELIEF_SCALE:
        a = dyadic_anchor(b)
        if a != b and 0 < a < BELIEF_SCALE:
            points.add(a)
    ordered = tuple(c for c in candidates if c == local) + tuple(c for c in candidates if c != local)
    for candidate in ordered:
        if meter is not None:
            meter.spend(1, 'policy_donor_check')
        cert = candidate[0].payload.get('cert', {})
        anchors = {int(a['b']) for a in cert.get('anchors', ())}
        if (cert.get('action') == 'skip' and points <= anchors
                and all(cert['lo'] <= pt <= cert['hi'] for pt in points)):
            return candidate
    return None


def rebind_terminal_edit_certificate(old, menu_fn, b, safe_floor, evidence_version,
                                     context_tag, meter, *, extra_anchor):
    """Exact reuse of an already paid singleton edit-cell endpoint proof.

    Only the native two-action terminal affine menu is supported. At every
    requested endpoint the complete old value/guard/debit vector, support,
    and belief-induced probabilities must agree. No reuse under changed
    values, a new endpoint, a different floor, or a nonterminal menu.
    A new evidence version is issued only after paid binding; this is not
    a merge across evidence versions or an authorization of a stale policy.
    """
    order = ('apply', 'skip')
    if old.get('action') != 'skip':
        return None
    points = [int(b)]
    if extra_anchor and 0 < b < BELIEF_SCALE:
        a = dyadic_anchor(b)
        if a != b and 0 < a < BELIEF_SCALE:
            points.append(a)
    anchors = {int(a['b']): a['value'] for a in old.get('anchors', ())}
    if any(pt not in anchors or not old['lo'] <= pt <= old['hi'] for pt in points):
        return None
    trees, vector = {}, None
    for pt in points:
        meter.spend(1, 'policy_endpoint_bind')
        menu = menu_fn(pt)
        if tuple(menu) != order:
            return None
        # This is the old native terminal menu with a single common
        # source-law per action. Its only probability parameter is pt.
        law = [Fraction(pt, BELIEF_SCALE), Fraction(BELIEF_SCALE-pt, BELIEF_SCALE)]
        law = [p for p in law if p]
        if (any([edge[1] for edge in menu[act]] != law
                or any(edge[5] is not None or edge[3] != safe_floor + edge[4]
                       or edge[4] < 0 for edge in menu[act]) for act in order)
                or any(edge[2] != 0 or edge[4] != 0 for edge in menu['skip'])
                or [edge[0] for edge in menu['apply']] != [edge[0] for edge in menu['skip']]):
            return None
        sig, vec = _canonical_menu_signature(menu, order, old['evidence_version'])
        if sig != old.get('menu_sig') or vec != old.get('value_vector'):
            return None
        tree = instantiate_shape(old['shape'], menu)
        if (tree is None or pull_tree(tree, safe_floor) != old['need']
                or str(eval_tree(tree)) != anchors[pt]):
            return None
        trees[pt], vector = tree, vec
    sig = digest(pack(dict(ev=str(evidence_version), menu=vector)))
    tree = trees[int(b)]
    # The endpoint proof transfers the law, not the donor's cell scope.
    # A receiver may belong to a different context or a smaller guard.
    out = dict(old, context_tag=str(context_tag), evidence_version=str(evidence_version),
               menu_sig=sig, value_vector=vector, tree=tree,
               lo=min(points), hi=max(points), value=str(eval_tree(tree)),
               anchors=[dict(b=pt, value=anchors[pt]) for pt in sorted(points)])
    out.pop('covered_cells', None)
    return out


def merge_value_safe_region(cert_new: dict, cert_old: dict) -> tuple[dict, bool]:
    """Value-version-safe `LC14` merge: rejects merging across ANY change in `menu_sig`,
    `evidence_version`, `value_vector`, `shape`, `need`, or boundary supports `{0, 1000}`.
    """
    if (
        cert_new.get('context_tag') != cert_old.get('context_tag')
        or cert_new.get('menu_sig') != cert_old.get('menu_sig')
        or cert_new.get('evidence_version') != cert_old.get('evidence_version')
        or cert_new.get('shape') != cert_old.get('shape')
        or cert_new.get('need') != cert_old.get('need')
    ):
        return cert_new, False
    if not (
        0 < cert_new['lo'] <= cert_new['hi'] < BELIEF_SCALE
        and 0 < cert_old['lo'] <= cert_old['hi'] < BELIEF_SCALE
    ):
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
    did_expand = lo != cert_new['lo'] or hi != cert_new['hi'] or lo != cert_old['lo'] or hi != cert_old['hi']
    return merged, did_expand


def revalidate_region_under_new_value(
    old_cert: dict,
    new_menu_fn,
    action_order: tuple[str, ...],
    safe_floor: int,
    new_evidence_version: str,
    meter: ComputeMeter | None = None,
):
    """Metered `LC14` region revalidation when underlying value estimates change (`Q_old -> Q_new`).

    Re-checks BOTH endpoints `(old_cert['lo'], old_cert['hi'])` under `new_menu_fn`:
    - If both endpoints preserve the EXACT same optimal `shape` and `need` (and `menu_sig` matches
      across them), migrates the interval cleanly to `new_evidence_version`;
    - Otherwise returns `revalidated=False` and identifies the exact refuted endpoint(s).
    """
    refuted_points = []
    endpoint_actions = {}
    new_sigs = set()
    for pt in sorted({int(old_cert['lo']), int(old_cert['hi'])}):
        if meter is not None:
            meter.spend(1, 'revalidate_endpoint')
        m_pt = new_menu_fn(pt)
        sig_pt, _ = _canonical_menu_signature(m_pt, action_order, new_evidence_version)
        new_sigs.add(sig_pt)
        if meter is not None:
            meter.spend(max(1, len(m_pt)), 'revalidate_bellman')
        t_pt, _, need_pt = solve_projected_public_menu(m_pt, action_order, safe_floor)
        sh_pt = tree_shape(t_pt)
        endpoint_actions[pt] = sh_pt[0]
        if sh_pt != old_cert['shape'] or need_pt != old_cert['need']:
            refuted_points.append(pt)

    if not refuted_points and len(new_sigs) == 1:
        sig_final = next(iter(new_sigs))
        migrated = dict(
            old_cert,
            evidence_version=str(new_evidence_version),
            menu_sig=sig_final,
        )
        return True, migrated, []
    return False, None, refuted_points


def certify_gate_relation_metered(source: str, prev: int, data: bytes, theta: np.ndarray, P, meter: ComputeMeter | None = None):
    """LC17 metered symbolic polynomial relational certification on an actual settled packet."""
    basis = P.torch.from_numpy(np.vstack([np.zeros((2 * P.D, 2)), np.eye(2)]))
    av, bv = 1.0 / (1.0 + np.exp(-(P.BASE_RAW + theta + np.array([4.0, 0.0]))))
    observations = []
    cur_prev = int(prev)
    for b_val in data:
        if meter is not None:
            meter.spend(1, 'rel_obs_jet')
        raw = P.raw(source, cur_prev, b_val, theta)
        op = P.local_jet(raw, basis)
        observations.append(tuple(x.numpy()[0] for x in op))
        cur_prev = int(b_val)

    rules = {}
    checks = 0
    proofs = 0
    for block in range(2):
        for direction in range(2):
            proved = []
            for c in REL_GRAMMAR:
                if meter is not None and checks % 4 == 0:
                    meter.spend(1, 'rel_grammar_scan')
                checks += 1
                scalar = rel_coeff(c, av, bv)
                if all(float(np.max(np.abs(x[block + 2][:, direction] - scalar * x[block]))) <= 1e-12 for x in observations):
                    if meter is not None:
                        meter.spend(2, 'rel_poly_proof')
                    proofs += 1
                    if certify_symbolic_identity(block, direction, c):
                        proved.append(c)
            if block == 0 and proved:
                rules[str(direction)] = list(proved[0])
    return rules, dict(model=REL_MODEL, observed_bytes=len(data), checks=checks, proofs=proofs)


def relational_factors(source: str, prev: int, byte: int, theta: np.ndarray, P):
    """Exact factors matching `v2129_living_boundary` + `v2130` parameterization."""
    k = P.key(source, prev)
    v = 2.0 * P.bits(byte) - 1.0
    av, bv = 1.0 / (1.0 + np.exp(-(P.BASE_RAW + theta + np.array([4.0, 0.0]))))
    return k, v, float(av), float(bv)


def relational_local(source: str, prev: int, byte: int, theta: np.ndarray, rules: dict[int, tuple[int, int, int]], P):
    """Build local Jet operator using certified `rules` to turn proved dA directions into scalars!"""
    k, v, av, bv = relational_factors(source, prev, byte, theta, P)
    kk = k[:, :, None] * k[:, None, :]
    vk = v[None, :, None] * k[:, None, :]
    I0 = np.eye(P.D)
    Q = I0 - bv * kk
    A = av * Q
    B = bv * vk
    da = (av * (1.0 - av), 0.0)
    db = (0.0, bv * (1.0 - bv))
    dA = tuple(
        float(rel_coeff(rules[d], av, bv)) if d in rules else (da[d] * Q - av * db[d] * kk)
        for d in range(2)
    )
    dB = tuple(db[d] * vk for d in range(2))
    return A, B, dA, dB


def relational_ident(rules: dict, H: int, D: int):
    A = np.broadcast_to(np.eye(D), (H, D, D)).copy()
    z = np.zeros_like(A)
    return A, z, tuple(0.0 if d in rules else z.copy() for d in range(2)), (z.copy(), z.copy())


def _is_scalar(x) -> bool:
    return np.ndim(x) == 0


def _to_matrix(x, A: np.ndarray) -> np.ndarray:
    return x * A if _is_scalar(x) else x


def relational_compose(x, y):
    """Exact matrix-product-counted Jet composition (`10` products cold vs `7` with `{0: c}`)!"""
    A, B, DA, DB = x
    C, E, DC, DE = y
    bc = B @ C
    products = 2  # A@C and B@C
    dA, dB = [], []
    for u, v, w, z in zip(DA, DC, DB, DE):
        if _is_scalar(u) and _is_scalar(v):
            dA.append(float(u + v))
        else:
            dA.append(_to_matrix(u, A) @ C + A @ _to_matrix(v, C))
            products += 2
        if _is_scalar(v):
            dB.append(w @ C + v * bc + z)
            products += 1
        else:
            dB.append(w @ C + B @ v + z)
            products += 2
    return (A @ C, bc + E, tuple(dA), tuple(dB)), products


def relational_apply(S: np.ndarray, J: np.ndarray, x):
    """Exact matrix-product-counted state + 2-direction Jet application (`5` products cold vs `4` with rule)."""
    A, B, DA, DB = x
    sa = S @ A
    products = 1
    out = []
    for d, (u, v) in enumerate(zip(DA, DB)):
        out.append(J[:, d] @ A + (u * sa if _is_scalar(u) else S @ u) + v)
        products += 1 + int(not _is_scalar(u))
    return sa + B, np.stack(out, axis=1), products


def relational_compile_packet(source: str, prev: int, data: bytes, theta: np.ndarray, rules: dict, P):
    """Compile one settled packet and return `(op, matrix_products, serialized_bytes)`."""
    op = relational_ident(rules, P.H, P.D)
    products = 0
    cur_prev = int(prev)
    for byte_val in data:
        loc = relational_local(source, cur_prev, byte_val, theta, rules, P)
        op, comp_prod = relational_compose(op, loc)
        products += comp_prod
        cur_prev = int(byte_val)
    n_bytes = 1 + 2 * P.H * P.D * P.D * 8 + sum(
        8 if _is_scalar(v) else P.H * P.D * P.D * 8 for v in op[2]
    ) + 2 * P.H * P.D * P.D * 8
    return op, products, n_bytes


def discover_metered_with_clash_hotstart(
    refuted_cells: set[tuple[int, int, int]],
    admitted_cells: set[tuple[int, int, int]],
    unknown_cells: set[tuple[int, int, int]],
    meter: ComputeMeter,
    prior_clashes: list[list[int]] | None = None,
):
    """Unknown-protected `discover` INSIDE `meter`, reusing prior verified clashes (`LC15+LC20`)
    so genuine compute inheritance reduces `meter.spent` without fake price discounts!
    """
    protected = set(admitted_cells) | set(unknown_cells)
    assert refuted_cells.isdisjoint(protected)
    if not refuted_cells:
        return [], list(prior_clashes or [])
    if not protected:
        meter.spend(len(refuted_cells), 'discover_trivial')
        return [(tuple((i, c[i]) for i in range(3)), c) for c in sorted(refuted_cells)], []

    bad_regions = [{0: {c[0]}, 1: {c[1]}, 2: {c[2]}} for c in sorted(protected)]
    known_clashes = [tuple(c) for c in (prior_clashes or ())]
    out = []
    seen_guards = set()
    all_clashes = set(known_clashes)

    for cell in sorted(refuted_cells):
        trace = {0: cell[0], 1: cell[1], 2: cell[2]}
        # Filter inherited clashes that still genuinely falsify `cell` against `protected`.
        reusable = [cl for cl in known_clashes if all(k in (0, 1, 2) for k in cl)]

        keys = (0, 1, 2)
        trials = {}
        for r_cell in bad_regions:
            diff = tuple(i for i in keys if trace[i] not in r_cell[i])
            if not diff:
                raise ValueError('compatible completion falsifies refuted cell')
            trials.setdefault(diff, r_cell)
        order = sorted(trials, key=lambda x: (len(x), x))

        # Check which inherited clashes still yield a valid `protected` witness on THIS `cell`.
        rejected = []
        for cl in reusable:
            meter.spend(1, 'discover_reuse_verify')
            # Pick a concrete witness matching `cl` if present in `trials` or verify directly.
            t_cell = trials.get(cl)
            if t_cell is not None:
                edited = dict(trace)
                for qk, vals in t_cell.items():
                    if trace[qk] not in vals:
                        edited[qk] = next(v for v in vals)
                if (edited[0], edited[1], edited[2]) in protected:
                    rejected.append(cl)

        while True:
            guard_idx = least(rejected)
            change = next((d for d in order if set(guard_idx).isdisjoint(d)), None)
            if change is None:
                break
            meter.spend(2, 'discover_cold_probe')
            edited = dict(trace)
            for qk, vals in trials[change].items():
                if trace[qk] not in vals:
                    edited[qk] = next(v for v in vals)
            assert (edited[0], edited[1], edited[2]) in protected
            cl_new = tuple(i for i in keys if edited[i] != trace[i])
            rejected.append(cl_new)
            all_clashes.add(cl_new)

        guard = tuple((i, trace[i]) for i in least(rejected))
        for u in unknown_cells:
            assert not all(u[idx] == val for idx, val in guard)
        if guard not in seen_guards:
            seen_guards.add(guard)
            out.append((guard, cell))

    return out, [list(c) for c in sorted(all_clashes)]


def metered_body_type(root):
    """Build `MeteredContinuationBody` + `AdaptivePort` unifying `LC13–17`, `LC19/20`, & `LC22`."""
    PaidProgram, U, A = base_body_type(root)
    T, P = A.T, U.P

    class AdaptivePort(P.Port):
        """V21.35 `changing.py` short-read port: world caps each reply to `min(req['n'], cap * 8)`."""

        def __init__(self, path):
            super().__init__(path)
            self.c.execute('CREATE TABLE IF NOT EXISTS interface(id INTEGER PRIMARY KEY CHECK(id=1), cap INTEGER)')
            self.c.execute('INSERT OR IGNORE INTO interface VALUES(1, 3)')

        def world_cap(self, cap: int):
            if cap not in (1, 3):
                raise ValueError(cap)
            self.c.execute('INSERT INTO interface VALUES(1, ?) ON CONFLICT(id) DO UPDATE SET cap=excluded.cap', (int(cap),))

        def get_cap(self) -> int:
            return int(self.c.execute('SELECT cap FROM interface WHERE id=1').fetchone()[0])

        def execute(self, request, crash=None):
            assert crash is None
            r = json.loads(request)
            t = r['id']
            self.c.execute('BEGIN IMMEDIATE')
            try:
                old = self.c.execute('SELECT * FROM receipt WHERE ticket=?', (t,)).fetchone()
                if old:
                    if old['request'] != request:
                        raise ValueError('ticket collision')
                    self.c.commit()
                    return old['reply']
                src = self.c.execute('SELECT * FROM source WHERE name=?', (r['source'],)).fetchone()
                data = b''
                status = 'error'
                if src:
                    try:
                        content = Path(src['path']).read_bytes()
                        if P.sha(content) == src['digest']:
                            cap = self.get_cap()
                            take = min(int(r['n']), cap * N_BLOCK)
                            off = int(r['offset'])
                            data = content[off:off + take]
                            if not data and content:
                                # Deterministic ring wrap on finite corpus so long continuous streams never stall.
                                w_off = off % len(content)
                                data = content[w_off:w_off + take]
                            status = 'ok' if data else 'eof'
                        else:
                            status = 'changed'
                    except OSError:
                        status = 'unavailable'
                reply = P.pack(dict(id=t, request_hash=P.sha(request.encode()), status=status, data=data.hex()))
                self.c.execute('INSERT INTO receipt VALUES(?,?,?)', (t, request, reply))
                self.c.commit()
                return reply
            except BaseException:
                self.c.rollback()
                raise

    class MeteredContinuationBody(PaidProgram):
        """Single-table `Organization(kind='continuation')` body with metered `Material.produce`,
        value-versioned `LC14` merging, `LC16` variable reads + world-shift recovery, and
        `LC17 + LC20` symbolic relational certification reducing actual matrix products.
        """

        def __init__(self, path):
            super().__init__(path)
            self.material = MeteredMaterial(self.c)
            self._current_commit_ctx = None
            self.c.executescript("""
                CREATE TABLE IF NOT EXISTS interface_state(
                    step INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket TEXT NOT NULL,
                    prior_p TEXT NOT NULL,
                    posterior_p TEXT NOT NULL,
                    seen_blocks INTEGER,
                    req_blocks INTEGER NOT NULL,
                    chosen_blocks INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS rel_metrics(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket TEXT NOT NULL,
                    rule_active INTEGER NOT NULL,
                    compose_products INTEGER NOT NULL,
                    apply_products INTEGER NOT NULL,
                    total_products INTEGER NOT NULL,
                    encoded_bytes INTEGER NOT NULL
                );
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

        def init(self, arm='adaptive_unified', carrier='factored', wallet=None):
            allowed = ('fixed_8b', 'fixed_belief_950', 'adaptive_cut', 'adaptive_unified')
            if arm not in allowed or carrier not in ('dense', 'factored'):
                raise ValueError(('unsupported v5 arm/carrier', arm, carrier))
            w_init = P.CAP if wallet is None else int(wallet)
            U.Use.init(self, wallet=w_init, policy='checkpoint')
            self.c.execute('INSERT INTO continuation VALUES(1,?,?)', (arm, carrier))

        def continuations(self, role: str | None = None) -> list[Organization]:
            rows = self.material.rows('continuation')
            if role is None:
                return rows
            return [o for o in rows if o.domain.get('role', {}).get('eq') == role]

        def active_rights(self, cut: int) -> int:
            arm, _ = self.config()
            rights = 0
            if self.archive_row(cut) is not None or (arm == 'adaptive_unified' and bool(self.continuations('alt_state'))):
                rights |= RIGHT_PREFIX_STATE
            if bool(self.continuations('edit_policy')):
                rights |= RIGHT_POLICY_SCOPE
            if arm == 'adaptive_unified' and bool(self.continuations('duty_plan')):
                rights |= RIGHT_DUTY_PLAN
            if arm in ('adaptive_unified', 'adaptive_cut') and bool(self.certified_rules()):
                rights |= RIGHT_REL_RULE
            if arm == 'adaptive_unified' and bool(self.continuations('interface_plan')):
                rights |= RIGHT_IFACE_PLAN
            return rights

        def certified_rules(self) -> dict[int, tuple[int, int, int]]:
            arm, _ = self.config()
            if arm in ('fixed_8b', 'adaptive_cut'):
                return {}
            for o in self.continuations('relation_rule'):
                if o.model == REL_MODEL and o.domain.get('generator', {}).get('eq') == REL_MODEL:
                    return {int(k): tuple(v) for k, v in o.payload.get('rules', {}).items()}
            return {}

        def _evidence_version_digest(self) -> str:
            row = self.c.execute(
                "SELECT COALESCE(MAX(seq), 0) AS mseq, COUNT(*) AS cnt FROM evidence WHERE status='observed'"
            ).fetchone()
            return f"ev:{int(row['mseq'])}:{int(row['cnt'])}"

        def causal_source_belief(self, current_source: str | None = None) -> int:
            rows = self.c.execute(
                'SELECT source FROM ticket WHERE settled_version IS NOT NULL ORDER BY settled_version DESC LIMIT 15'
            ).fetchall()
            srcs = [r['source'] for r in rows]
            if current_source in SOURCES:
                srcs.append(current_source)
            valid = [s for s in srcs if s in SOURCES]
            if not valid:
                return 500
            return int(round(BELIEF_SCALE * sum(1 for s in valid if s == 'contract') / len(valid)))

        def current_interface_belief(self) -> tuple[np.ndarray, int]:
            arm, _ = self.config()
            if arm == 'fixed_belief_950':
                p = np.array([0.05, 0.95], dtype=float)
                return p, 950
            row = self.c.execute(
                'SELECT posterior_p FROM interface_state ORDER BY step DESC LIMIT 1'
            ).fetchone()
            old = np.array(json.loads(row['posterior_p']), dtype=float) if row else np.array([0.5, 0.5], dtype=float)
            p_next = transport_interface_belief(old)
            b_permille = int(round(BELIEF_SCALE * float(p_next[1])))
            return p_next, b_permille

        def choose_read_blocks(self, source: str, wallet_now: int, tail_cash: int) -> tuple[int, int]:
            """LC16 variable read granularity (`blocks in {1, 2, 3}`), coordinated through
            `interface_plan` in `Material` and cross-org `relation_rule` cost (`LC17 + LC15`)!
            """
            arm, _ = self.config()
            _p_vec, b_iface = self.current_interface_belief()
            if arm == 'fixed_8b':
                return 1, b_iface

            rules = self.certified_rules()
            has_rule = bool(rules)
            # True cross-org economic inheritance: `relation_rule` reduces matrix products (`10->7`, `5->4`)
            # which lowers per-block tangent compilation cost inside `interface_plan` menu (`no arbitrary discount`)!
            op_per_block = 7 if has_rule else 10
            avail = max(0, int(wallet_now) - int(tail_cash))

            # Build metered `interface_plan` over `{read:1, read:2, read:3}` using `LC14` belief intervals!
            def iface_menu(b_val: int):
                p_wide = Fraction(b_val, BELIEF_SCALE)
                p_short = Fraction(BELIEF_SCALE - b_val, BELIEF_SCALE)
                out = {}
                for blk in (1, 2, 3):
                    n_bytes = blk * N_BLOCK
                    est_fee = P.BASE + P.BYTE * n_bytes + 2 * (1 + op_per_block // 5)
                    # Real expected useful bytes gained minus read & compile cost:
                    # Short (`cap=1`): max useful blocks is 1 (wasting reserve on blk > 1 until refunded);
                    # Wide (`cap=3`): `blk` full useful blocks arrive at lower overhead per byte!
                    r_wide = Fraction(blk * 120 - est_fee, 1000)
                    r_short = Fraction(120 - est_fee - (blk - 1) * 18, 1000)
                    edges = []
                    if p_wide > 0:
                        edges.append(['cap3', p_wide, r_wide, P.SAFE + est_fee, est_fee, None])
                    if p_short > 0:
                        edges.append(['cap1', p_short, r_short, P.SAFE + est_fee, est_fee, None])
                    out[f'read:{blk}'] = edges
                return out

            ev_ver = f'iface:{int(has_rule)}'
            act_order = ('read:1', 'read:2', 'read:3')

            # Check reusable `interface_plan` in `Material` first (`adaptive_unified`)!
            if arm == 'adaptive_unified':
                ctx = {'role': 'interface_plan', 'rule_ready': has_rule, 'belief': int(b_iface)}
                matches = self.material.find('continuation', CLOSURE_V5_MODEL, ctx, Stock(self.active_rights(0), avail + P.SAFE))
                if matches:
                    org_hit, admitted = matches[0]
                    c_hit = org_hit.payload.get('cert')
                    if c_hit is not None and c_hit.get('evidence_version') == ev_ver:
                        chosen_blk = int(c_hit['action'].split(':')[1])
                        if avail >= P.BASE + P.BYTE * chosen_blk * N_BLOCK:
                            return chosen_blk, b_iface

            # Otherwise meter inside an active `BEGIN IMMEDIATE` transaction!
            owns_txn = not self.c.in_transaction
            if owns_txn:
                self.c.execute('BEGIN IMMEDIATE')
            try:
                def _emit_iface(meter: ComputeMeter):
                    cert = certify_public_tree_metered(
                        iface_menu, act_order, b_iface, P.SAFE, ev_ver, f'iface:{int(has_rule)}',
                        meter=meter, extra_anchor=(arm == 'adaptive_unified'),
                    )
                    if arm == 'adaptive_unified':
                        old_rows = self.continuations('interface_plan')
                        for old_o in old_rows:
                            old_c = old_o.payload.get('cert')
                            if old_c is not None and old_c.get('evidence_version') != ev_ver:
                                self.material.release('continuation', old_o.key)
                            elif old_c is not None:
                                cand_c, did_m = merge_value_safe_region(cert, old_c)
                                if did_m or (cand_c['menu_sig'] == old_c.get('menu_sig') and cand_c['lo'] == old_c['lo'] and cand_c['hi'] == old_c['hi']):
                                    self.material.release('continuation', old_o.key)
                                    cert = cand_c
                        dom = {
                            'role': {'eq': 'interface_plan'},
                            'rule_ready': {'eq': has_rule},
                            'belief': {'interval': [int(cert['lo']), int(cert['hi'])]},
                        }
                        org = Organization(
                            'continuation',
                            f'iface:{int(has_rule)}:{cert["lo"]}:{cert["hi"]}:{cert["action"]}',
                            CLOSURE_V5_MODEL, dom, 0, int(cert['need']),
                            dict(role='interface_plan', makes=RIGHT_IFACE_PLAN, cert=cert),
                            f'iface:{b_iface}', int(self.state()[0]['version']),
                        )
                        self.material.publish(org)
                    return int(cert['action'].split(':')[1])

                ok, chosen_blk, _meter, _fee = self.material.produce_metered(
                    'plan_interface_read', 'iface-plan', 0, RIGHT_IFACE_PLAN,
                    self.active_rights(int(self.state()[0]['version'])),
                    wallet_now, Stock(0, tail_cash),
                    4, WORK_UNITS_PER_CASH,
                    lambda k, f, d: self.charge(k, f, d),
                    _emit_iface,
                    detail=dict(source=source, belief=b_iface, rule=has_rule),
                )
                if owns_txn:
                    self.c.commit()
                if ok and chosen_blk is not None:
                    req_cost = P.BASE + P.BYTE * chosen_blk * N_BLOCK + 2
                    if avail >= req_cost:
                        return chosen_blk, b_iface
            except BaseException:
                if owns_txn and self.c.in_transaction:
                    self.c.rollback()
                raise

            # Safe conservative fallback (`O(1)`): smallest affordable block!
            for blk in (1,):
                if avail >= P.BASE + P.BYTE * blk * N_BLOCK + 2:
                    return blk, b_iface
            return 1, b_iface

        def _observed_grant_and_ticket_cost(self, max_req_n: int) -> tuple[int, int]:
            g_row = self.c.execute("SELECT delta FROM ledger WHERE kind='grant' ORDER BY seq DESC LIMIT 1").fetchone()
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

        def _resolve_duty_tail_stock_metered(self, t: str | None, cut: int, belief_b: int,
                                             allow_charge: bool = True) -> tuple[Stock, dict]:
            """All `duty_plan` tree compilation executes INSIDE `Material.produce_metered`!"""
            pending_req = self.c.execute(
                "SELECT * FROM obligation WHERE status='pending' ORDER BY rowid LIMIT 1"
            ).fetchone()
            if pending_req is not None:
                work, _, _ = self.plan_use(pending_req)
                exact_need = P.SAFE + 2 * int(work) + U.READOUT + U.ARCHIVE
                return Stock(0, exact_need), dict(mode='pending_obligation', need=exact_need, hit=False)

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
            n_sources = max(1, int(self.c.execute('SELECT COUNT(*) FROM cursor').fetchone()[0] or 2))
            rem_tickets = max(1, n_sources - (1 if t is None else 0))

            # Conservative upper bound before entering `produce_metered` when `allow_charge=False` (`enough()` read-only).
            exact_need_bound = P.SAFE + 2 * (work_settled + rem_tickets * one_ticket_work) + U.READOUT + U.ARCHIVE + P.EDIT
            arm, _ = self.config()
            if not allow_charge or arm not in ('adaptive_unified', 'adaptive_cut'):
                return Stock(0, exact_need_bound), dict(mode='direct_bound', need=exact_need_bound, hit=False)

            has_pol = bool(self.continuations('edit_policy'))
            work_bucket = int(math.ceil(work_settled / one_ticket_work) * one_ticket_work) if work_settled > 0 else 0
            ev_ver = f'duty:{int(has_arch)}:{int(has_pol)}:{work_bucket}:{rem_tickets}'

            if arm == 'adaptive_unified':
                ctx = {
                    'role': 'duty_plan',
                    'archive_ready': bool(has_arch),
                    'policy_ready': bool(has_pol),
                    'work_bucket': int(work_bucket),
                    'rem_tickets': int(rem_tickets),
                    'belief': int(belief_b),
                }
                wallet_now = int(self.state()[0]['wallet'])
                matches = self.material.find('continuation', CLOSURE_V5_MODEL, ctx, Stock(self.active_rights(cut), wallet_now))
                if matches and matches[0][1]:
                    org_hit = matches[0][0]
                    if org_hit.payload.get('cert', {}).get('evidence_version') == ev_ver:
                        return Stock(0, int(org_hit.cash)), dict(mode='duty_plan_hit', need=int(org_hit.cash), hit=True)

            # Build menu ONLY inside `produce_metered`'s `emit_fn(meter)`!
            def _duty_menu(b_val: int):
                p_c = Fraction(b_val, BELIEF_SCALE)
                p_h = Fraction(BELIEF_SCALE - b_val, BELIEF_SCALE)
                edges = []
                for src, prob in (('contract', p_c), ('history', p_h)):
                    if prob == 0:
                        continue
                    debit = 2 * (work_bucket + rem_tickets * one_ticket_work) + U.READOUT + U.ARCHIVE
                    guard = P.SAFE + debit + rem_tickets * P.EDIT
                    edges.append([src, prob, Fraction(1), guard, debit, None])
                return {'protect_duty': edges}

            wallet_now = int(self.state()[0]['wallet'])
            req_rights = (RIGHT_PREFIX_STATE if has_arch else 0) | (RIGHT_POLICY_SCOPE if has_pol else 0)

            def _emit_duty(meter: ComputeMeter):
                cert = certify_public_tree_metered(
                    _duty_menu, ('protect_duty',), belief_b, P.SAFE, ev_ver, ev_ver,
                    meter=meter, extra_anchor=(arm == 'adaptive_unified'),
                )
                need_cash = int(cert['need'])
                if arm == 'adaptive_unified':
                    for old_o in self.continuations('duty_plan'):
                        old_c = old_o.payload.get('cert')
                        if old_o.domain.get('work_bucket', {}).get('eq') != int(work_bucket):
                            self.material.release('continuation', old_o.key)
                        elif old_c is not None:
                            cand_c, did_m = merge_value_safe_region(cert, old_c)
                            if did_m or (cand_c['menu_sig'] == old_c.get('menu_sig') and cand_c['lo'] == old_c['lo'] and cand_c['hi'] == old_c['hi']):
                                self.material.release('continuation', old_o.key)
                                cert = cand_c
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
                        'continuation', key, CLOSURE_V5_MODEL, dom,
                        req_rights, need_cash,
                        dict(role='duty_plan', makes=RIGHT_DUTY_PLAN, cert=cert),
                        str(t), cut,
                    )
                    self.material.publish(org)
                return need_cash

            ok, need_res, _meter, _fee = self.material.produce_metered(
                'certify_duty_plan', 'plan-cert', req_rights, RIGHT_DUTY_PLAN,
                self.active_rights(cut), wallet_now, Stock(0, exact_need_bound),
                2, WORK_UNITS_PER_CASH,
                lambda k, f, d: self.charge(k, f, d),
                _emit_duty,
                detail=dict(ticket=t, belief=belief_b),
            )
            final_need = int(need_res) if (ok and need_res is not None) else exact_need_bound
            return Stock(0, final_need), dict(mode='duty_plan_metered' if ok else 'duty_unfunded_fallback', need=final_need, hit=False)

        def _maybe_certify_relation(self, t: str, q: dict, data: bytes, theta_frozen: np.ndarray, cut: int, tail: Stock):
            """Metered `LC17` symbolic relational certification inside `commit`."""
            arm, _ = self.config()
            if arm in ('fixed_8b', 'adaptive_cut') or not data:
                return
            if self.certified_rules():
                return
            wallet_now = int(self.state()[0]['wallet'])

            def _emit_rel(meter: ComputeMeter):
                rules, cert_info = certify_gate_relation_metered(
                    q['source'], q['prev'], data, theta_frozen, P, meter=meter,
                )
                org = Organization(
                    'continuation', 'rel:native', REL_MODEL,
                    {'role': {'eq': 'relation_rule'}, 'generator': {'eq': REL_MODEL}},
                    0, 0,
                    dict(role='relation_rule', makes=RIGHT_REL_RULE, rules=rules, certificate=cert_info),
                    t, cut,
                )
                self.material.publish(org)
                return rules

            self.material.produce_metered(
                'certify_relation', 'rel-cert', 0, RIGHT_REL_RULE,
                self.active_rights(cut), wallet_now, tail,
                MAX_STEP_ESCROW, WORK_UNITS_PER_CASH,
                lambda k, f, d: self.charge(k, f, d),
                _emit_rel,
                detail=dict(ticket=t, cut=cut),
            )

        def _record_relational_work(self, t: str, q: dict, data: bytes, theta_frozen: np.ndarray, S_now: np.ndarray, J_now: np.ndarray):
            """Compute & log exact actual matrix products (`10->7` compose, `5->4` apply) and encoded bytes."""
            rules = self.certified_rules()
            op, comp_prod, enc_bytes = relational_compile_packet(q['source'], q['prev'], data, theta_frozen, rules, P)
            # Measure equivalent 2-direction `(alpha, beta)` Jet apply cost.
            j_full = np.concatenate([J_now, J_now], axis=1) if J_now.shape[1] == 1 else J_now
            _, _, app_prod = relational_apply(S_now, j_full, op)
            self.c.execute(
                'INSERT INTO rel_metrics(ticket, rule_active, compose_products, apply_products, total_products, encoded_bytes) '
                'VALUES(?,?,?,?,?,?)',
                (t, int(bool(rules)), int(comp_prod), int(app_prod), int(comp_prod + app_prod), int(enc_bytes)),
            )

        def _update_edit_policies_metered(self, t: str, cut: int, belief_b: int, tail: Stock):
            """Value-version-safe, unknown-protected `edit_policy` discovery executed INSIDE `produce_metered`!"""
            arm, _ = self.config()
            if arm not in ('adaptive_unified', 'adaptive_cut'):
                return

            ev_ver = self._evidence_version_digest()
            wallet_now = int(self.state()[0]['wallet'])

            # Inherit previously discovered联合反例 `rejected_clashes` so incremental discovery reduces actual `meter` work!
            prior_clashes = []
            for o in self.continuations('edit_policy'):
                prior_clashes.extend(o.payload.get('rejected_clashes', []))
            uses_rights = RIGHT_POLICY_SCOPE if prior_clashes else 0

            def _emit_compile(meter: ComputeMeter):
                rows = self.c.execute(
                    "SELECT edit_source, edit_prev_cls, edit_dir, reader_source, "
                    "COUNT(*) AS cnt, COALESCE(AVG(shapley_gain), 0.0) AS gmean "
                    "FROM evidence WHERE status='observed' "
                    "GROUP BY edit_source, edit_prev_cls, edit_dir, reader_source"
                ).fetchall()
                distinct_rows = self.c.execute(
                    "SELECT edit_source, edit_prev_cls, edit_dir, COUNT(DISTINCT edit) AS total_edits "
                    "FROM evidence WHERE status='observed' "
                    "GROUP BY edit_source, edit_prev_cls, edit_dir"
                ).fetchall()
                cell_d_edits = {
                    (r['edit_source'], r['edit_prev_cls'], r['edit_dir']): int(r['total_edits'])
                    for r in distinct_rows
                }
                stats = {}
                for r in rows:
                    meter.spend(1, 'ev_cell_agg')
                    stats.setdefault((r['edit_source'], r['edit_prev_cls'], r['edit_dir']), {})[r['reader_source']] = (
                        int(r['cnt']), float(r['gmean'])
                    )

                src_to_id = {'contract': 0, 'history': 1}
                pcls_to_id = {'init': 0, 'ascii': 1, 'utf8': 2}
                dir_to_id = {'d0_pos': 0, 'd0_neg': 1}
                refuted_certs, admitted_ids, unknown_ids = {}, set(), set()
                need_contract, need_history = (belief_b > 0), (belief_b < BELIEF_SCALE)

                def _menu_factory(rc_val: Fraction, rh_val: Fraction):
                    def _menu_at(bv: int):
                        pc_w = Fraction(bv, BELIEF_SCALE)
                        ph_w = Fraction(BELIEF_SCALE - bv, BELIEF_SCALE)
                        app_e, skp_e = [], []
                        for rs, w, rw in (('contract', pc_w, rc_val), ('history', ph_w, rh_val)):
                            if w == 0:
                                continue
                            app_e.append([rs, w, rw, P.SAFE + P.EDIT, P.EDIT, None])
                            skp_e.append([rs, w, Fraction(0), P.SAFE, 0, None])
                        return {'apply': app_e, 'skip': skp_e}
                    return _menu_at

                for s in SOURCES:
                    for pc in PREV_CLASSES:
                        for ed in EDIT_DIRS:
                            cid = (src_to_id[s], pcls_to_id[pc], dir_to_id[ed])
                            by_r = stats.get((s, pc, ed), {})
                            c_cnt, c_mean = by_r.get('contract', (0, 0.0))
                            h_cnt, h_mean = by_r.get('history', (0, 0.0))
                            n_ed = cell_d_edits.get((s, pc, ed), 0)
                            if (need_contract and c_cnt == 0) or (need_history and h_cnt == 0) or n_ed < 2 or (c_cnt + h_cnt < 3):
                                unknown_ids.add(cid)
                                continue
                            r_c = Fraction(int(round(c_mean * QUANT_SCALE)), QUANT_SCALE)
                            r_h = Fraction(int(round(h_mean * QUANT_SCALE)), QUANT_SCALE)
                            ctx_tag = f'edit_pol:{s}:{pc}:{ed}'
                            cert = certify_public_tree_metered(
                                _menu_factory(r_c, r_h), ('apply', 'skip'), belief_b, P.SAFE,
                                ev_ver, ctx_tag, meter=meter, extra_anchor=(c_cnt >= 1 and h_cnt >= 1),
                            )
                            credible = (belief_b in (0, BELIEF_SCALE)) or (cert['lo'] < cert['hi'])
                            if cert['action'] == 'skip' and credible:
                                refuted_certs[cid] = dict(cert=cert, cnt=c_cnt + h_cnt, c_mean=c_mean, h_mean=h_mean)
                            else:
                                admitted_ids.add(cid)

                guards, clashes_used = discover_metered_with_clash_hotstart(
                    set(refuted_certs.keys()), admitted_ids, unknown_ids,
                    meter=meter, prior_clashes=prior_clashes,
                )

                old_policies = {o.key: o for o in self.continuations('edit_policy')}
                for ok_key in list(old_policies):
                    self.material.release('continuation', ok_key)

                id_to_src = {0: 'contract', 1: 'history'}
                id_to_pcls = {0: 'init', 1: 'ascii', 2: 'utf8'}
                id_to_dir = {0: 'd0_pos', 1: 'd0_neg'}
                for guard, rep_cid in guards:
                    info = refuted_certs[rep_cid]
                    cert = info['cert']
                    g_list = [[int(idx), int(val)] for idx, val in guard]
                    g_tag = '_'.join(f'{idx}={val}' for idx, val in guard)
                    cert_for_merge = dict(cert, context_tag=f'guard:{g_tag}')
                    # Strictly value-version-safe `LC14` merge: never merges across changed `menu_sig` / `ev_ver`!
                    for old_o in old_policies.values():
                        old_c = old_o.payload.get('cert')
                        if old_c is not None and old_c.get('context_tag') == cert_for_merge['context_tag']:
                            cert_for_merge, _ = merge_value_safe_region(cert_for_merge, old_c)

                    dom = {'role': {'eq': 'edit_policy'}}
                    for idx, val in guard:
                        if idx == 0:
                            dom['source'] = {'eq': id_to_src[val]}
                        elif idx == 1:
                            dom['prev_cls'] = {'eq': id_to_pcls[val]}
                        elif idx == 2:
                            dom['edit_dir'] = {'eq': id_to_dir[val]}
                    dom.setdefault('source', {'in': list(SOURCES)})
                    dom.setdefault('prev_cls', {'in': list(PREV_CLASSES)})
                    dom.setdefault('edit_dir', {'in': list(EDIT_DIRS)})
                    dom['belief'] = {'interval': [int(cert_for_merge['lo']), int(cert_for_merge['hi'])]}
                    org = Organization(
                        'continuation',
                        f'policy:{g_tag}:{cert_for_merge["lo"]}:{cert_for_merge["hi"]}',
                        CLOSURE_V5_MODEL, dom, 0, int(cert_for_merge['need']),
                        dict(
                            role='edit_policy', makes=RIGHT_POLICY_SCOPE,
                            action=cert_for_merge['action'], guard=g_list,
                            cert=cert_for_merge, rejected_clashes=clashes_used, cut=cut,
                        ),
                        t, cut,
                    )
                    self.material.publish(org)
                return len(guards)

            self.material.produce_metered(
                'compile_edit_policy', 'cond-compile', uses_rights, RIGHT_POLICY_SCOPE,
                self.active_rights(cut), wallet_now, tail,
                8, WORK_UNITS_PER_CASH,
                lambda k, f, d: self.charge(k, f, d),
                _emit_compile,
                detail=dict(ticket=t, cut=cut, ev_ver=ev_ver),
            )

        def postuse_credit(self, t, q, data, p):
            arm, _carrier = self.config()
            cut = int(q['version'])
            req_blocks = max(1, int(q['n']) // N_BLOCK)
            seen_blocks = max(1, min(3, len(data) // N_BLOCK)) if data else None
            prior_p, b_iface = self.current_interface_belief()
            post_p = condition_interface_belief(prior_p, seen_blocks if (req_blocks >= 2 and data) else None)
            self.c.execute(
                'INSERT INTO interface_state(ticket, prior_p, posterior_p, seen_blocks, req_blocks, chosen_blocks) '
                'VALUES(?,?,?,?,?,?)',
                (t, pack(prior_p.tolist()), pack(post_p.tolist()), seen_blocks, req_blocks, seen_blocks or 0),
            )

            reader_src = q['source'] if q['source'] in SOURCES else ('contract' if len(data) % 2 == 0 else 'history')
            reader_pcls = prev_class(q['prev'])
            belief_b = self.causal_source_belief(reader_src)

            f_row = self.c.execute('SELECT theta, dlogit FROM frozen WHERE ticket=?', (t,)).fetchone()
            r_state, S_now = self.state()
            _, theta_now, J_now, Q = self.medium()
            theta_frozen = np.array(json.loads(f_row['theta'])) if f_row is not None else theta_now

            if Q.shape[1] and f_row is not None and data:
                dl = np.array(json.loads(f_row['dlogit'])).reshape(Q.shape[1], T.D)
                grad_now = Q @ (dl @ (np.asarray(p) - T.bits(data[0])))
                cand_now = np.clip(theta_now - P.RATE * np.clip(grad_now, -1, 1), -P.BOUND, P.BOUND)
                edir_now = edit_dir_label(cand_now - theta_now)
            else:
                edir_now = 'd0_pos'
            self._current_commit_ctx = (t, reader_src, reader_pcls, edir_now, belief_b, cut)

            # Record `LC17` relational matrix products & byte cost on actual packet!
            if data:
                self._record_relational_work(t, q, data, theta_frozen, S_now, J_now)

            if arm == 'fixed_8b':
                return

            tail, _duty_info = self._resolve_duty_tail_stock_metered(t, cut, belief_b, allow_charge=True)
            if data and arm in ('adaptive_unified',):
                self._maybe_certify_relation(t, q, data, theta_frozen, cut, tail)

            if cut < 2 or not data:
                return

            # Metered scan & lightweight post-use counterfactual + shadow verification
            wallet_now = int(self.state()[0]['wallet'])
            scan_need = 1 + 2 * cut

            def _emit_postuse(meter: ComputeMeter):
                meter.spend(min(8, max(1, cut // 4)), 'post_scan_rows')
                rows = [row_data(x) for x in self.c.execute(
                    ROWS + 'ticket.settled_version<=? ORDER BY ticket.rowid', (cut,)
                )]
                if len(rows) != cut:
                    raise ValueError('missing settled history')
                return rows

            ok_scan, rows, _m_scan, _fee_scan = self.material.produce_metered(
                'post_scan', 'post-scan', 0, 0,
                self.active_rights(cut), wallet_now, tail,
                max(2, math.ceil(scan_need / WORK_UNITS_PER_CASH)), 1,
                lambda k, f, d: self.charge(k, f, d),
                _emit_postuse,
                detail=dict(reader=t, cut=cut),
            )
            if not ok_scan or not rows:
                return

            exposed = max((T.issued(x) for x in rows if T.data(x)), default=-1)
            obs_by_edit = {
                int(r['edit']): int(r['cnt']) for r in self.c.execute(
                    "SELECT edit, COUNT(*) AS cnt FROM evidence WHERE status='observed' GROUP BY edit"
                )
            }
            cands = []
            for x in self.c.execute(
                "SELECT c.settle_version, c.reason, c.grad, c.theta_before, c.theta_after, t.request AS req_json "
                "FROM credit c JOIN ticket t ON t.id=c.ticket "
                "WHERE c.reason IN ('edit', 'postgate') AND c.settle_version<=? ORDER BY c.settle_version",
                (cut,),
            ):
                ev_id = int(x['settle_version'])
                if ev_id > exposed:
                    continue
                eq = json.loads(x['req_json'])
                esrc = eq['source'] if eq['source'] in SOURCES else 'history'
                epcls = prev_class(eq['prev'])
                if x['reason'] == 'edit':
                    vec = np.array(json.loads(x['theta_after'])) - np.array(json.loads(x['theta_before']))
                    cands.append((ev_id, vec, esrc, epcls, edit_dir_label(vec), 1))
                elif x['reason'] == 'postgate' and x['grad'] is not None:
                    tb = np.array(json.loads(x['theta_before']))
                    gr = np.array(json.loads(x['grad']))
                    cand = np.clip(tb - P.RATE * np.clip(gr, -1, 1), -P.BOUND, P.BOUND)
                    dprop = cand - tb
                    if not np.array_equal(cand, tb):
                        cands.append((ev_id, -dprop, esrc, epcls, edit_dir_label(dprop), 0))

            target = next((e for e in cands if obs_by_edit.get(e[0], 0) < 2), None)
            if target is None:
                return

            v, signed_vec, edit_src, edit_pcls, edit_dir, is_applied = target
            obs_index = obs_by_edit.get(v, 0) + 1
            build_work = sum(2 * len(T.data(x)) + 1 for x in rows)
            rules = self.certified_rules()

            def _emit_cf(meter: ComputeMeter):
                meter.spend(max(1, len(rows) // 4), 'cf_replay')
                th_vec = [
                    np.array(json.loads(x['frozen']['theta'])) - (signed_vec if T.issued(x) >= v else 0.0)
                    for x in rows
                ]
                s_alt = np.zeros(U.SHAPE)
                for r_row, th_r in zip(rows, th_vec, strict=True):
                    rq, rd = r_row['request'], T.data(r_row)
                    op_r, _, _ = relational_compile_packet(rq['source'], rq['prev'], rd, th_r, rules, P)
                    s_alt = s_alt @ op_r[0] + op_r[1]
                return s_alt

            wallet_now = int(self.state()[0]['wallet'])
            ok_cf, s_alt, _m_cf, fee_cf = self.material.produce_metered(
                'cf_build', 'post-build', 0, 0,
                self.active_rights(cut), wallet_now, tail,
                max(2, math.ceil(build_work / WORK_UNITS_PER_CASH)), 1,
                lambda k, f, d: self.charge(k, f, d),
                _emit_cf,
                detail=dict(reader=t, edit=v, applied=is_applied),
            )
            if not ok_cf or s_alt is None:
                return

            l00 = float(P.loss(p, data[0]))
            l10 = float(T.loss(T.logit(s_alt, q), data[0]))
            gain = (l10 - l00) if is_applied else (l00 - l10)
            val_sc = float(np.clip(gain / max(float(np.linalg.norm(signed_vec)), 0.001), -1, 1))
            self.c.execute(
                'INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,'
                'joint_partner,joint_gamma,value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,'
                'belief_permille,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (t, v, is_applied, cut, obs_index, 'rel_cf' if rules else 'cf', 'observed', gain, gain,
                 None, None, val_sc, edit_src, edit_pcls, edit_dir, reader_src, reader_pcls, belief_b,
                 P.pack(dict(cut=cut, fee=fee_cf, applied=is_applied, b_iface=b_iface))),
            )
            if arm == 'adaptive_unified':
                self._update_edit_policies_metered(t, cut, belief_b, tail)

        def admit_edit(self, t, eligible):
            arm, _ = self.config()
            if arm == 'fixed_8b':
                return True
            if self._current_commit_ctx is not None and self._current_commit_ctx[0] == t:
                _, esrc, epcls, edir, belief_b, cut = self._current_commit_ctx
            else:
                row = self.c.execute('SELECT request FROM ticket WHERE id=?', (t,)).fetchone()
                q = json.loads(row['request'])
                esrc = q['source'] if q['source'] in SOURCES else 'history'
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
                'continuation', CLOSURE_V5_MODEL, ctx, Stock(self.active_rights(cut), wallet_now + P.EDIT),
            )
            if not matches:
                return True
            org, admitted = matches[0]
            if not admitted:
                return True
            return org.payload.get('action', 'skip') != 'skip'

    return MeteredContinuationBody, AdaptivePort, U, A
