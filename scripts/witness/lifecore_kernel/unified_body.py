"""LC01–LC22 Single Canonical Runtime Body (`UnifiedLifecoreBody`).

Unifies Phase 4 (`GenerativeClosureBody`) and Phase 5 (`MeteredContinuationBody`)
into ONE running body substrate where ALL historical and new contracts hold
simultaneously:

1. **Phase 4 + Phase 5 Confluence**:
   - The deterministic multi-round `U.LEASE` duty reserve is a direct
     `Step.pull` result, not a persisted policy tree. Genuine choice remains metered.
   - Phase 4 `alt_state` continuation reuse (`first_common` + `prefix_digest` + guards),
     `postgate` shadow counterfactuals, and V20.6/9 4-mask joint variation (`Gamma_12` +
     `shapley_four_mask`) executed inside step-by-step `ComputeMeter`.
   - `LC14` value-version-safe region merging (`menu_sig`, `evidence_version`) +
     call-time certificate invalidation in `admit_edit` (no stale reuse when unfunded) +
     multi-cell guard common-interval intersection (`intersect_guard_certificates`).
2. **Native `LC17` Replacement**:
   - `refine()` (`rank1` beta & `full` alpha+beta) and `recover_alpha()` (`alpha`)
     natively compile, compose, serialize (`encode_rel_op` with `b'R6'` compact binary
     header), and apply certified scalar rules (`dA_alpha = (1 - a) A`), logging REAL
     executed `compose_products`, `apply_products`, and `slot.op` bytes in
     `native_compute_log` (zero discarded `_record_relational_work` shadow calls).
   - Full-byte online causal prequential losses recorded directly inside `refine()` into
     `byte_losses` (supporting both full-byte NLL and same-byte-offset comparisons).
3. **Real `LC19` Step-by-Step Metering & `IrreversibleBurnJournal`**:
   - Step-by-step `ComputeMeter` gates replay bytes, `A.domain`, `discover`, planning,
     and certification BEFORE computation happens.
   - Irreversible physical compute burn persists in an autocommit companion SQLite DB
     (`*.burn.sqlite`) across main-DB rollbacks, exceptions, crashes, and reopens, and
     reconciles back into `body.wallet` + `ledger` + `lease`.
4. **`LC16` Action-Compatible Observation Model**:
   - `condition_interface_belief_v6` models `n_received = min(n_requested, n_available)`,
     prevents zero-sum posteriors, separates EOF / `changed` / `unavailable`, and runs
     with zero artificial source parity remapping (`len(data) % 2`).
"""
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
import struct
from uuid import uuid4

import numpy as np

from ..v_gob.condition_discovery import discover, least
from ..v_gob.production import Step
from ..v_gob.requirements import Phase, Stock
from .continuation import first_common, contract_expected
from .future_use import (
    NativeAction, NativeCut, ReceiptSettlement, receipt_formation_words, receipt_observation_words, matched_whole_receipt_samples, matched_successor_words, matched_native_words, funded_native_generators, complete_receipt_generators, receipt_resource_steps, receipt_resource_signature, receipt_resource_tail, bind_receipt_resource_offers, optional_native_generators, native_word_space, native_producer_quotes, native_producer_terms, native_edit_terms, native_active_population, balanced_word_addresses, empirical_postuse_distribution, settled_edit_distribution, MAX_EMPIRICAL_SAMPLES,
    FORMATION, RENEWAL_CLOCK_HORIZON, RENEWAL_MAX_VISITS, case_score,
    compile_coverage_witness, contact_fees, contact_outcome, contact_successor_geometry, coverage_signature, distribution,
    envelope, evaluate_verified_branch_point, exposure_slices, formation_choice,
    formation_region, formation_terms, meta_check_worthwhile, meta_should_condense,
    observation_formation_words, omission_bound, prefix_scores, public_programs, region_accepts, remaining,
    direct_receipt_plans, receipt_program_at, replay_fee, score_curve, signed_score, solve_renewal_cut,
    paired_native_residual,
    verify_coverage_witness, verify_partition_cells,
)
from .generative_closure import (
    ALT_BIRTH_FEE,
    ALT_MAINT_FEE,
    BELIEF_SCALE,
    EDIT_DIRS,
    PHYS_MAX_CONTINUATIONS,
    PREV_CLASSES,
    QUANT_SCALE,
    RIGHT_POLICY_SCOPE,
    RIGHT_PREFIX_STATE,
    dyadic_anchor,
    edit_dir_label,
    instantiate_shape,
    pull_tree,
    shapley_four_mask,
    solve_public_menu,
    tree_shape,
)
from .metered_material import (
    HAZARD,
    MAX_STEP_ESCROW,
    N_BLOCK,
    REL_GRAMMAR,
    REL_MODEL,
    RIGHT_IFACE_PLAN,
    RIGHT_REL_RULE,
    WORK_UNITS_PER_CASH,
    MeteredMaterial,
    certify_gate_relation_metered,
    certify_public_tree_metered,
    certify_symbolic_identity,
    merge_value_safe_region,
    rel_coeff,
    relational_factors,
    revalidate_region_under_new_value,
    rebind_terminal_edit_certificate,
    terminal_edit_proof_key,
    terminal_edit_regeneration_key,
    terminal_edit_parent,
    transport_interface_belief,
)
from .paid_program import ROWS, body_type as base_body_type, common_prefix, contract, quotient, row_data, certified_quotient_replay, prefix_surplus
from .strict_budget_partition import BudgetExhausted, ComputeMeter
from .unified_material import Organization, digest, pack, prefix_digest, prev_class

UNIFIED_BODY_MODEL = 'lifecore_unified_body_v6'
FORMATION_MODEL = digest(pack([UNIFIED_BODY_MODEL, 'first-return-1', list(FORMATION.items())]))
COVERAGE_MODEL = digest(pack([UNIFIED_BODY_MODEL, 'common-coverage-1', list(FORMATION.items())]))
RENEWAL_MODEL = digest(pack([UNIFIED_BODY_MODEL, 'residual-renewal-1', RENEWAL_CLOCK_HORIZON, RENEWAL_MAX_VISITS]))
GROW_MODES = ('grow', 'grow_cut', 'grow_direct')
COVER_MODES = ('cover', 'cover_cut', 'cover_direct')
RENEWAL_MODES = ('renewal', 'renewal_once', 'renewal_direct')
FORMATION_ALL_MODES = (*GROW_MODES, *COVER_MODES)
LEGACY_SOURCES = ('contract', 'history')


class IrreversibleBurnJournal:
    """Dedicated autocommit SQLite journal tracking irreversible compute burn.

    Separated from the main DB connection so computing burn NEVER deadlocks with
    `BEGIN IMMEDIATE` and NEVER vanishes when state/organization transactions roll back.
    """

    def __init__(self, main_db_path):
        s = str(main_db_path)
        self.path = ':memory:' if s == ':memory:' else f'{s}.burn.sqlite'
        self.c = sqlite3.connect(self.path, isolation_level=None)
        self.c.row_factory = sqlite3.Row
        self.c.execute("""
            CREATE TABLE IF NOT EXISTS compute_burn(
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                step_id TEXT UNIQUE NOT NULL,
                step_name TEXT NOT NULL,
                ledger_kind TEXT NOT NULL,
                spent_units INTEGER NOT NULL,
                fee INTEGER NOT NULL,
                aborted INTEGER NOT NULL,
                reconciled INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'final',
                escrow INTEGER NOT NULL DEFAULT 0,
                detail TEXT NOT NULL
            )
        """)
        cols = {row['name'] for row in self.c.execute('PRAGMA table_info(compute_burn)').fetchall()}
        if 'status' not in cols:
            self.c.execute("ALTER TABLE compute_burn ADD COLUMN status TEXT NOT NULL DEFAULT 'final'")
        if 'escrow' not in cols:
            self.c.execute("ALTER TABLE compute_burn ADD COLUMN escrow INTEGER NOT NULL DEFAULT 0")

    def authorize_burn(
        self,
        step_id: str,
        step_name: str,
        ledger_kind: str,
        escrow: int,
        detail: dict,
    ):
        """Persist pre-execution conservative burn liability before `emit_fn` runs."""
        self.c.execute(
            'INSERT INTO compute_burn(step_id, step_name, ledger_kind, spent_units, fee, aborted, reconciled, status, escrow, detail) '
            "VALUES(?,?,?,0,?,1,0,'authorized',?,?)",
            (str(step_id), str(step_name), str(ledger_kind), int(escrow), int(escrow), pack(detail)),
        )

    def finalize_burn(
        self,
        step_id: str,
        step_name: str,
        ledger_kind: str,
        spent_units: int,
        fee: int,
        aborted: bool,
        reconciled: bool,
        escrow: int,
        detail: dict,
    ):
        """Atomically update a pre-authorized burn row to its final metered fee."""
        self.c.execute(
            'INSERT INTO compute_burn(step_id, step_name, ledger_kind, spent_units, fee, aborted, reconciled, status, escrow, detail) '
            "VALUES(?,?,?,?,?,?,?,'final',?,?) "
            'ON CONFLICT(step_id) DO UPDATE SET '
            'spent_units=excluded.spent_units, fee=excluded.fee, aborted=excluded.aborted, '
            'reconciled=CASE WHEN compute_burn.reconciled=1 THEN 1 ELSE excluded.reconciled END, '
            "status='final', escrow=excluded.escrow, detail=excluded.detail",
            (str(step_id), str(step_name), str(ledger_kind), int(spent_units), int(fee),
             int(bool(aborted)), int(bool(reconciled)), int(escrow), pack(detail)),
        )

    def record_burn(
        self,
        step_id: str,
        step_name: str,
        ledger_kind: str,
        spent_units: int,
        fee: int,
        aborted: bool,
        detail: dict,
    ):
        self.c.execute(
            'INSERT OR IGNORE INTO compute_burn(step_id, step_name, ledger_kind, spent_units, fee, aborted, reconciled, status, escrow, detail) '
            "VALUES(?,?,?,?,?,?,0,'final',?,?)",
            (str(step_id), str(step_name), str(ledger_kind), int(spent_units), int(fee),
             int(bool(aborted)), int(fee), pack(detail)),
        )

    def mark_reconciled(self, step_ids):
        for sid in step_ids:
            self.c.execute('UPDATE compute_burn SET reconciled=1 WHERE step_id=?', (str(sid),))

    def unreconciled_rows(self):
        return self.c.execute('SELECT * FROM compute_burn WHERE reconciled=0 ORDER BY seq').fetchall()

    def totals(self) -> dict:
        row = self.c.execute(
            'SELECT COUNT(*) AS cnt, COALESCE(SUM(spent_units),0) AS units, '
            'COALESCE(SUM(fee),0) AS fees, COALESCE(SUM(aborted),0) AS aborts, '
            'COALESCE(SUM(CASE WHEN reconciled=0 THEN fee ELSE 0 END),0) AS unreconciled_fee '
            'FROM compute_burn'
        ).fetchone()
        return {
            'burn_records': int(row['cnt']),
            'spent_units': int(row['units']),
            'total_fee': int(row['fees']),
            'aborted_burns': int(row['aborts']),
            'unreconciled_fee': int(row['unreconciled_fee']),
        }

    def close(self):
        self.c.close()


class UnifiedArtifactMaterial(MeteredMaterial):
    """Single `Material` with irreversible burn journaling & `LC20` artifact consumption."""

    def __init__(self, c, burn_journal: IrreversibleBurnJournal):
        super().__init__(c)
        self.burn_journal = burn_journal
        self._pending_reconcile_ids: list[str] = []
        self._emitting = False

    def consume_artifacts(
        self,
        role: str,
        model: str,
        context: dict,
        stock: Stock,
        expected_evidence_version: str | None = None,
    ) -> dict:
        """Higher-order `LC20` artifact consumer checking context match, stock rights, and version validity."""
        valid = []
        stale = []
        consumes = []
        for o in self.rows('continuation'):
            if o.domain.get('role', {}).get('eq') != role:
                continue
            if not o.matches(model, context):
                continue
            if expected_evidence_version is not None:
                cert_ev = o.payload.get('cert', {}).get('evidence_version')
                if cert_ev != expected_evidence_version:
                    stale.append(o)
                    continue
            admitted = o.admits(stock)
            if admitted:
                valid.append((o, admitted))
                consumes.append(dict(role=role, key=o.key, digest=digest(o.content())))
        return dict(valid=valid, stale=stale, consumes=consumes)

    def produce_metered_irreversible(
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
        step_id: str | None = None,
    ):
        avail_cash = max(0, int(wallet_now) - int(tail_stock.cash))
        escrow = min(int(max_escrow_cash), avail_cash)
        has_rights = (int(rights_now) & int(uses_rights)) == int(uses_rights)
        if not has_rights or escrow <= 0:
            return False, None, ComputeMeter(0, reserve_fallback=0), 0

        if not self.c.in_transaction:
            raise RuntimeError('paid generation must share a settlement transaction')
        if self._emitting:
            raise RuntimeError('compose paid words at settlement cuts, not nested escrows')
        sid = step_id or f'{step_name}:{uuid4().hex[:12]}'
        if step_id is not None and self.burn_journal.c.execute(
            'SELECT 1 FROM compute_burn WHERE step_id=?', (sid,)
        ).fetchone():
            raise ValueError('compute step already burned')
        meter = ComputeMeter(quota=escrow * int(work_units_per_cash), reserve_fallback=0)
        pre_detail = dict(detail or {})
        pre_detail.update(
            step=step_name,
            quota=meter.quota,
            escrow=int(escrow),
            makes_rights=int(makes_rights),
            preauthorized=True,
        )
        self.burn_journal.authorize_burn(sid, step_name, ledger_kind, int(escrow), pre_detail)
        aborted = False
        unexpected = False
        result = None
        # GOB's generation cut: irreversible work, conditional state effect.
        # Explicit certified partial products return normally as smaller words.
        self.c.execute('SAVEPOINT paid_generation')
        self._emitting = True
        try:
            try:
                result = emit_fn(meter)
            except BudgetExhausted:
                aborted = True
            except BaseException:
                unexpected = True
                raise
            finally:
                if aborted or unexpected:
                    self.c.execute('ROLLBACK TO paid_generation')
                fee = math.ceil(meter.spent / work_units_per_cash) if meter.spent > 0 else 0
                assert fee <= escrow, (fee, escrow, meter.spent)
                meta = dict(detail or {})
                meta.update(step=step_name, spent_units=meter.spent, quota=meter.quota,
                            escrow=int(escrow), aborted=bool(aborted or unexpected),
                            effects_retained=not (aborted or unexpected),
                            by_op=dict(meter.by_op), makes_rights=int(makes_rights))
                self.burn_journal.finalize_burn(
                    sid, step_name, ledger_kind, meter.spent, fee,
                    bool(aborted or unexpected), fee == 0, int(escrow), meta,
                )
            # The ledger debit and successful state effect belong to the
            # same cut. If settlement itself fails neither can escape.
            if fee > 0:
                charge_fn(ledger_kind, int(fee), dict(meta,step_id=sid))
            self.c.execute('RELEASE paid_generation')
        except BaseException:
            self.c.execute('ROLLBACK TO paid_generation')
            self.c.execute('RELEASE paid_generation')
            raise
        finally:
            self._emitting = False
        if fee > 0:
            self._pending_reconcile_ids.append(sid)
        if aborted:
            return False, None, meter, int(fee)
        return True, result, meter, int(fee)

    def mark_committed_burns(self):
        if self._pending_reconcile_ids:
            self.burn_journal.mark_reconciled(self._pending_reconcile_ids)
            self._pending_reconcile_ids.clear()

    def clear_pending_burns(self):
        self._pending_reconcile_ids.clear()


# ---------------------------------------------------------------------------
# Native LC17 Relational Jet Compilation, Composition, Serialization & Apply
# ---------------------------------------------------------------------------

def _is_scalar(x) -> bool:
    return np.ndim(x) == 0


def _to_matrix(x, A: np.ndarray) -> np.ndarray:
    return float(x) * A if _is_scalar(x) else x


def relational_local_q(
    source: str,
    prev: int,
    byte_val: int,
    theta: np.ndarray,
    active_dirs: tuple[int, ...],
    rules: dict[int, tuple[int, int, int]],
    P,
    block1_rules: dict[int, tuple[int, int, int]] | None = None,
    *, binding=None,
):
    """Build single-byte affine Jet operator matching `P.local_jet` for `active_dirs`."""
    k, v, av, bv = relational_factors(source, prev, byte_val, theta, P)
    kk = k[:, :, None] * k[:, None, :]
    vk = v[None, :, None] * k[:, None, :]
    I0 = np.eye(P.D)
    Q = I0 - bv * kk
    A = av * Q
    B = bv * vk
    da = (av * (1.0 - av), 0.0)
    db = (0.0, bv * (1.0 - bv))
    b1r = block1_rules or {}
    dA = []
    dB = []
    for d in active_dirs:
        if d in rules:
            if binding is not None and d == 0:
                if not binding:
                    binding.append(float(rel_coeff(rules[d], av, bv)))
                dA.append(binding[0])
            else:
                dA.append(float(rel_coeff(rules[d], av, bv)))
        else:
            dA.append(da[d] * Q - av * db[d] * kk)
        if d in b1r:
            dB.append(float(rel_coeff(b1r[d], av, bv)) * B)
        else:
            dB.append(db[d] * vk)
    return A, B, tuple(dA), tuple(dB)


def relational_ident_q(active_dirs: tuple[int, ...], rules: dict[int, tuple[int, int, int]], H: int, D: int):
    A = np.broadcast_to(np.eye(D, dtype=np.float64), (H, D, D)).copy()
    z = np.zeros_like(A)
    dA = tuple(0.0 if d in rules else z.copy() for d in active_dirs)
    dB = tuple(z.copy() for _ in active_dirs)
    return A, z, dA, dB


def relational_compose_q(x, y):
    """Exact matrix-product-counted Jet composition (`10->7` full, `6->3` rank1 alpha, `6->6` beta)."""
    A, B, DA, DB = x
    C, E, DC, DE = y
    bc = B @ C
    products = 2  # A@C and B@C
    dA, dB = [], []
    for u, v, w, z in zip(DA, DC, DB, DE, strict=True):
        if _is_scalar(u) and _is_scalar(v):
            dA.append(float(u) + float(v))
        else:
            dA.append(_to_matrix(u, A) @ C + A @ _to_matrix(v, C))
            products += 2
        if _is_scalar(v):
            dB.append(w @ C + float(v) * bc + z)
            products += 1
        else:
            dB.append(w @ C + B @ v + z)
            products += 2
    return (A @ C, bc + E, tuple(dA), tuple(dB)), products


def relational_apply_q(S: np.ndarray, J: np.ndarray, x):
    """Exact matrix-product-counted apply (`5->4` full, `3->2` alpha)."""
    A, B, DA, DB = x
    sa = S @ A
    products = 1
    out = []
    for k_idx, (u, v) in enumerate(zip(DA, DB, strict=True)):
        out.append(J[:, k_idx] @ A + (float(u) * sa if _is_scalar(u) else S @ u) + v)
        products += 1 + int(not _is_scalar(u))
    if not out:
        j_out = J.copy()
    else:
        j_out = np.stack(out, axis=1)
    return sa + B, j_out, products


def encode_rel_op(op) -> bytes:
    """Serialize affine Jet operator storing certified scalar `dA` as 8-byte float64."""
    A, B, DA, DB = op
    k_dirs = len(DA)
    mask = 0
    for idx, val in enumerate(DA):
        if _is_scalar(val):
            mask |= (1 << idx)
    parts = [b'R6', struct.pack('<BB', k_dirs, mask), A.astype('<f8').tobytes(), B.astype('<f8').tobytes()]
    for val in DA:
        if _is_scalar(val):
            parts.append(struct.pack('<d', float(val)))
        else:
            parts.append(np.asarray(val, dtype='<f8').tobytes())
    for val in DB:
        parts.append(np.asarray(val, dtype='<f8').tobytes())
    return b''.join(parts)


def decode_rel_op(blob: bytes, k_dirs: int, H: int, D: int):
    """Deserialize compact `b'R6'` operator OR fallback to legacy cold raw tensor layout."""
    mat_bytes = H * D * D * 8
    if blob.startswith(b'R6'):
        k_enc, mask = struct.unpack('<BB', blob[2:4])
        assert k_enc == k_dirs, (k_enc, k_dirs)
        pos = 4
        A = np.frombuffer(blob[pos:pos + mat_bytes], dtype='<f8').reshape(H, D, D).copy()
        pos += mat_bytes
        B = np.frombuffer(blob[pos:pos + mat_bytes], dtype='<f8').reshape(H, D, D).copy()
        pos += mat_bytes
        DA = []
        for idx in range(k_dirs):
            if mask & (1 << idx):
                DA.append(struct.unpack('<d', blob[pos:pos + 8])[0])
                pos += 8
            else:
                DA.append(np.frombuffer(blob[pos:pos + mat_bytes], dtype='<f8').reshape(H, D, D).copy())
                pos += mat_bytes
        DB = []
        for _ in range(k_dirs):
            DB.append(np.frombuffer(blob[pos:pos + mat_bytes], dtype='<f8').reshape(H, D, D).copy())
            pos += mat_bytes
        assert pos == len(blob)
        return A, B, tuple(DA), tuple(DB)

    expected = 2 * mat_bytes * (1 + k_dirs)
    assert len(blob) == expected, (len(blob), expected)
    pos = 0
    A = np.frombuffer(blob[pos:pos + mat_bytes], dtype='<f8').reshape(H, D, D).copy()
    pos += mat_bytes
    B = np.frombuffer(blob[pos:pos + mat_bytes], dtype='<f8').reshape(H, D, D).copy()
    pos += mat_bytes
    DA_arr = np.frombuffer(blob[pos:pos + k_dirs * mat_bytes], dtype='<f8').reshape(k_dirs, H, D, D).copy()
    pos += k_dirs * mat_bytes
    DB_arr = np.frombuffer(blob[pos:pos + k_dirs * mat_bytes], dtype='<f8').reshape(k_dirs, H, D, D).copy()
    return A, B, tuple(DA_arr[i] for i in range(k_dirs)), tuple(DB_arr[i] for i in range(k_dirs))


def relational_compile_packet_for_q(
    source: str,
    prev: int,
    data: bytes,
    theta: np.ndarray,
    active_dirs: tuple[int, ...],
    rules: dict[int, tuple[int, int, int]],
    P,
    block1_rules: dict[int, tuple[int, int, int]] | None = None,
    meter: ComputeMeter | None = None,
    per_row_units: int = 0,
    per_byte_units: int = 2,
    *,
    observe_local=None, method=None,
):
    """Compile one packet natively; optionally read the same local operator.

    The observer does not alter the generated operator or compose state.
    Native refine uses it for its existing settlement-local byte scoring.
    The optional meter still prices compilation, not arbitrary observer work.
    """
    if meter is not None and per_row_units > 0:
        meter.spend(per_row_units, 'rel_pkt_hdr')
    op = relational_ident_q(active_dirs, rules, P.H, P.D)
    products = 0
    cur_prev = int(prev)
    binding = None
    if method is not None:
        if (0 not in rules or list(rules[0]) != method.payload['lowered']
                or method.payload['n'] not in (None, len(data))):
            raise ValueError('incompatible packet binding')
        rules = {**rules, 0: tuple(method.payload['lowered'])}
        binding = []
    for byte_val in data:
        if meter is not None and per_byte_units > 0:
            meter.spend(per_byte_units, 'rel_pkt_byte')
        loc = relational_local_q(source, cur_prev, byte_val, theta, active_dirs, rules, P, block1_rules, binding=binding)
        if observe_local is not None:
            observe_local(cur_prev, byte_val, loc)
        op, comp_prod = relational_compose_q(op, loc)
        products += comp_prod
        cur_prev = int(byte_val)
    enc = encode_rel_op(op)
    return op, products, len(enc)


def certify_gate_relation_v6(source: str, prev: int, data: bytes, theta: np.ndarray, P, meter: ComputeMeter | None = None):
    """Certify BOTH block 0 (`dA_alpha = (1-a)A`) and local block 1 (`dB_beta = (1-b)B`) via `sympy`."""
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
    b1_rules = {}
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
            elif block == 1 and proved:
                b1_rules[str(direction)] = list(proved[0])
    return rules, b1_rules, dict(model=REL_MODEL, observed_bytes=len(data), checks=checks, proofs=proofs)


# ---------------------------------------------------------------------------
# Step-by-Step Metered Domain / Quotient / Discover & Guard Intersection
# ---------------------------------------------------------------------------

def domain_proof_quote(issued_versions, edit_versions, *, share_rows):
    """Exact physical work of the existing domain emitter, from public shape.

    For a row with k exposed edit bits, there are 2**k new atoms and
    2**m - 2**k bindings, not 2**m new atoms. No theta is evaluated here.
    """
    edits = tuple(edit_versions)
    variants = 2 ** len(edits)
    return 32 + 16*variants + sum(
        variants + (2 ** sum(v <= issued for v in edits) if share_rows else variants)
        for issued in issued_versions)


def metered_domain_and_quotient(A, rows_slice: list, chosen: list, meter: ComputeMeter, *, share_rows=False):
    """Meter domain enumeration, boundedness checks, and quotient `discover` BEFORE work."""
    meter.spend(32, 'proof_init')
    n_masks = 2 ** len(chosen)
    if share_rows:
        from itertools import product
        # The frozen packet law reads only edit bits already exposed at
        # its issue version. Generate that local atom once; subsequent
        # masks pay a real binding unit, not another full row proof.
        # This table exists only inside the current paid proof.
        masks = list(product((0,1), repeat=len(chosen)))
        arena = A.Arena()
        programs, words, paths, invalid = {}, {}, {}, []
        atoms = {}
        for mask in masks:
            meter.spend(16, 'proof_variant_hdr')
            keys, theta, valid = [], [], True
            for j, row in enumerate(rows_slice):
                issued = A.T.issued(row)
                effective = tuple(bit if issued >= v else 0
                                  for bit, (v, _) in zip(mask, chosen, strict=True))
                key = (j, effective)
                if key not in atoms:
                    meter.spend(2, 'proof_variant_row')
                    th = A.theta_for(row, chosen, effective)
                    atoms[key] = [th, not (np.max(abs(th)) > 2+1e-12), None]
                else:
                    meter.spend(1, 'proof_variant_bind')
                th, admissible, _ = atoms[key]
                keys.append(key)
                theta.append(th)
                valid = valid and admissible
            if not valid:
                invalid.append(mask)
                continue
            for key in keys:
                entry = atoms[key]
                if entry[2] is None:
                    entry[2] = arena.atom_key(rows_slice[key[0]], entry[0])
            word = tuple(atoms[key][2] for key in keys)
            pid = words.setdefault(word, len(words))
            programs[pid] = (word, theta)
            paths[mask] = pid
        K = A.Kernel(masks, programs, {m:{paths[m]:1} if m in paths else {} for m in masks})
        selected, kept = quotient(K, paths)
        return K, programs, paths, invalid, selected, kept
    # Pre-check each variant cost step-by-step matching `proof = variants * (2*(cut-inert) + 16) + 32`
    for _ in range(n_masks):
        meter.spend(16, 'proof_variant_hdr')
        for _row in rows_slice:
            meter.spend(2, 'proof_variant_row')

    K, recipes, paths, invalid = A.domain(rows_slice, chosen, A.Arena())
    selected, kept = quotient(K, paths)
    return K, recipes, paths, invalid, selected, kept


def discover_metered_with_clash_hotstart_v6(
    refuted_cells: set[tuple[int, int, int]],
    admitted_cells: set[tuple[int, int, int]],
    unknown_cells: set[tuple[int, int, int]],
    meter: ComputeMeter,
    prior_clashes: list[list[int]] | None = None,
    dims: tuple[int, int, int] = (2, 3, 2),
):
    """Unknown-protected `discover` inside `meter`, supporting dynamic source cardinality."""
    protected = set(admitted_cells) | set(unknown_cells)
    assert refuted_cells.isdisjoint(protected)
    if not refuted_cells:
        return [], list(prior_clashes or [])
    if not protected:
        meter.spend(len(refuted_cells), 'discover_trivial')
        return [(tuple((i, c[i]) for i in range(3)), c) for c in sorted(refuted_cells)], []

    bad_regions = [{0: {c[0]}, 1: {c[1]}, 2: {c[2]}} for c in sorted(protected)]
    # A rejected clash is a condition on the current cell, not independent
    # evidence from each policy that carries it. The producer already
    # publishes the set of clashes. Consume their common identity once per
    # current cell, revalidating every distinct witness against the current
    # protected support. Preserve first occurrence and all other rights.
    known_clashes = list(dict.fromkeys(tuple(c) for c in (prior_clashes or ())))
    out = []
    seen_guards = set()
    all_clashes = set(known_clashes)

    for cell in sorted(refuted_cells):
        trace = {0: cell[0], 1: cell[1], 2: cell[2]}
        reusable = [cl for cl in known_clashes if all(k in (0, 1, 2) for k in cl)]
        keys = (0, 1, 2)
        trials = {}
        for r_cell in bad_regions:
            diff = tuple(i for i in keys if trace[i] not in r_cell[i])
            if not diff:
                raise ValueError('compatible completion falsifies refuted cell')
            trials.setdefault(diff, r_cell)
        order = sorted(trials, key=lambda x: (len(x), x))

        rejected = []
        for cl in reusable:
            meter.spend(1, 'discover_reuse_verify')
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


def intersect_guard_certificates(
    guard: tuple[tuple[int, int], ...],
    refuted_certs: dict,
    admitted_ids: set[tuple[int, int, int]],
    unknown_ids: set[tuple[int, int, int]],
    belief_b: int,
    safe_floor: int,
    ev_ver: str,
    meter: ComputeMeter | None = None,
    dims: tuple[int, int, int] = (2, 3, 2),
    *,
    _fresh_cells: dict | None = None,
):
    """LC14 multi-cell guard common validity interval: intersect `[lo, hi]` over ALL cells matching `guard`!

    Rejects guard-level merge if covered cells have disjoint intervals (`lo_common > hi_common`)
    or if any covered cell fails optimality at either endpoint `(lo_common, hi_common)`.
    """
    n_s, n_p, n_d = dims
    all_universe = [(i, j, k) for i in range(n_s) for j in range(n_p) for k in range(n_d)]
    covered = [c for c in all_universe if all(c[idx] == val for idx, val in guard)]
    assert covered, ('empty_guard_coverage', guard)
    protected = set(admitted_ids) | set(unknown_ids)
    assert all(c not in protected and c in refuted_certs for c in covered), (guard, covered)

    lo_common = max(int(refuted_certs[c]['cert']['lo']) for c in covered)
    hi_common = min(int(refuted_certs[c]['cert']['hi']) for c in covered)
    if lo_common > hi_common or not (lo_common <= int(belief_b) <= hi_common):
        return False, None, 'disjoint_or_out_of_range', covered

    rep_cert = refuted_certs[covered[0]]['cert']
    common_cert = dict(
        rep_cert,
        lo=lo_common,
        hi=hi_common,
        covered_cells=[list(c) for c in covered],
    )
    for c in covered:
        if meter is not None:
            meter.spend(1, 'guard_cell_intersect_check')
        info = refuted_certs[c]
        menu_fn = info.get('menu_fn')
        c_cert = info['cert']
        if c_cert['shape'] != rep_cert['shape'] or c_cert['need'] != rep_cert['need']:
            return False, None, 'shape_or_need_mismatch', covered
        if menu_fn is not None:
            # The native compiler just produced these exact cell certificates
            # in this same transaction, from this exact menu closure and floor.
            # A certified endpoint is already a solved terminal value. Consume
            # the fresh proof once under the existing cell-binding charge.
            # Imported, stale, changed, or non-anchor inputs still take the
            # original full endpoint verification path.
            fresh = None if _fresh_cells is None else _fresh_cells.get(c)
            points = set()
            if (fresh is not None and fresh[0] is c_cert and fresh[1] is menu_fn
                    and fresh[2] == safe_floor and fresh[3] == str(ev_ver)
                    and c_cert.get('evidence_version') == str(ev_ver)):
                points = {int(a['b']) for a in c_cert.get('anchors', ())}
            for pt in sorted({lo_common, hi_common}):
                if pt in points:
                    continue
                if meter is not None:
                    meter.spend(1, 'guard_endpoint_verify')
                m_pt = menu_fn(pt)
                t_pt, _ = solve_public_menu(m_pt, ('apply', 'skip'))
                if tree_shape(t_pt) != rep_cert['shape'] or pull_tree(t_pt, safe_floor) != rep_cert['need']:
                    return False, None, f'cell_refuted_at_{pt}', covered

    # Re-anchor endpoints accurately across covered hull
    common_cert['evidence_version'] = str(ev_ver)
    return True, common_cert, 'ok', covered


# ---------------------------------------------------------------------------
# LC16 Action-Compatible Observation Model
# ---------------------------------------------------------------------------

def condition_interface_belief_v6(
    prior_p: np.ndarray,
    req_blocks: int,
    seen_bytes: int,
    status: str = 'ok',
    eof_truncated: bool = False,
) -> tuple[np.ndarray, str]:
    """Action-compatible likelihood: `n_received = min(n_requested, n_available)` for `cap in {1, 3}`.

    - Separates `eof` / `changed` / `unavailable` / EOF tail truncation from world capacity shift.
    - `req=1, seen=1` -> likelihood `(1, 1)` (uninformative, preserves prior).
    - `req=2, seen=2` -> likelihood `(0, 1)` (`cap=3` confirmed, NEVER returns zero-sum!).
    - `req=2, seen=1` -> likelihood `(1, 0)` (`cap=1` confirmed).
    - Impossible observation (e.g., `req=2, seen=3` or zero-support contradiction) raises `ValueError`.
    """
    p_arr = np.asarray(prior_p, dtype=float)
    if status != 'ok' or eof_truncated:
        return p_arr.copy(), f'non_capacity_{status}'
    if seen_bytes <= 0 or (seen_bytes % N_BLOCK) != 0:
        return p_arr.copy(), 'partial_block_non_capacity'
    seen_blocks = int(seen_bytes // N_BLOCK)
    like = np.array(
        [float(min(int(req_blocks), 1) == seen_blocks), float(min(int(req_blocks), 3) == seen_blocks)],
        dtype=float,
    )
    w = p_arr * like
    s = float(w.sum())
    if s <= 0.0:
        raise ValueError(('impossible_action_compatible_observation', req_blocks, seen_blocks, p_arr.tolist()))
    post = w / s
    tag = 'uninformative' if (like[0] == 1.0 and like[1] == 1.0) else 'updated'
    return post, tag


# ---------------------------------------------------------------------------
# Single Canonical Runtime Factory: `UnifiedLifecoreBody` + `ActionCompatibleAdaptivePort`
# ---------------------------------------------------------------------------

def bind_shared_policy_clashes(organizations):
    """One already-read carrier per distinct common counterexample witness.

    These witnesses are proposals for discover, never current edit rights.
    Preserve the historical first-occurrence order, but do not manufacture
    multiple production parents from repeated copies of one witness.
    """
    witnesses, parents = {}, {}
    for o in organizations:
        ref = dict(role='edit_policy', key=o.key, digest=digest(o.content()))
        for clash in o.payload.get('rejected_clashes', ()):
            key = tuple(clash)
            if key not in witnesses:
                witnesses[key] = list(clash)
                parents[key] = ref
    return list(witnesses.values()), parents


def compact_stale_policy_parents(retained, material_keys):
    """Release duplicate stale material only; the caller excludes live rights."""
    representatives, kept, released = {}, {}, []
    for key, (o, receipt) in retained.items():
        signature = material_keys.get(key)
        if signature is None:
            kept[key] = (o, receipt)
            continue
        # The same endpoint law need not carry the same common clash
        # witnesses. Do not lose a unique hot-start production material.
        clashes = {tuple(c) for c in o.payload.get('rejected_clashes',())}
        parents = representatives.setdefault(signature,[])
        match = next(((p,r) for p,r in parents
                      if clashes <= {tuple(c) for c in p.payload.get('rejected_clashes',())}),None)
        if match is None:
            parents.append((o,receipt))
            kept[key] = (o, receipt)
        else:
            survivor, parent_receipt = match
            released.append(dict(released=digest(o.content()), receipt=receipt,
                                 regenerable_from=digest(survivor.content()),
                                 parent_receipt=parent_receipt))
    return kept, released


def shared_policy_clash_payload(clashes, index):
    """One existing product carries the common regeneration material.

    All products are replaced in the same compiler transaction. If the
    carrier is later absent, discover can regenerate its witnesses from
    current protected support. Never transfer another product's authority.
    """
    return clashes if index == 0 else []


def complete_policy_units(refuted, admitted, unknown, belief, floor, ev_ver, meter,
                          prior_clashes, fresh, *, partial=False, allow_partial=False):
    """Retain already paid exact cells if wider guard production exhausts.

    A singleton is its own fully certified guard. The caller has paid its
    product binding before admitting it into refuted. Unfinished cells never
    acquire a policy, and no partially generated broad guard is published.
    """
    def singletons():
        return [(tuple(enumerate(c)), c, refuted[c]['cert']) for c in sorted(refuted)]

    if partial:
        return singletons(), [], True
    try:
        guards, clashes = discover_metered_with_clash_hotstart_v6(
            set(refuted), admitted, unknown, meter=meter, prior_clashes=prior_clashes)
        units = []
        for guard, rep in guards:
            ok, cert, _, covered = intersect_guard_certificates(
                guard, refuted, admitted, unknown, belief, floor, ev_ver,
                meter=meter, _fresh_cells=fresh)
            if ok and cert is not None:
                units.append((guard, rep, cert))
            else:
                units.extend((tuple(enumerate(c)), c, refuted[c]['cert']) for c in covered)
        return units, clashes, False
    except BudgetExhausted:
        if not allow_partial or not refuted:
            raise
        return singletons(), [], True


def net_edit_policy_gain(attributed_gain, edit_fee):
    """The existing native edit exchange rate, expressed in certificate units.

    The public tree stores reward net of debit; Step.pull still proves the
    full physical debit and guard. Do not deduct it a second time in eval_tree.
    """
    return Fraction(attributed_gain) - Fraction(edit_fee, 256)


def edit_policy_menu(src_pair, values, belief, safe_floor, edit_fee):
    """A conditional terminal certificate; values are already in net units."""
    weights = (Fraction(belief, BELIEF_SCALE), Fraction(BELIEF_SCALE-belief, BELIEF_SCALE))
    apply, skip = [], []
    for src, weight, value in zip(src_pair, weights, values, strict=True):
        if weight:
            apply.append([src, weight, value, safe_floor+edit_fee, edit_fee, None])
            skip.append([src, weight, Fraction(0), safe_floor, 0, None])
    return {'apply': apply, 'skip': skip}


def payload_rent(size):
    """The actual resident scan tariff; no role-dependent rebate."""
    if size < 0:
        raise ValueError('negative resident payload')
    return (int(size) + 4095) // 4096


def first_use_material_menu(dist, old_fee, new_fee, birth_fee, before_bytes, after_bytes,
                            *, existing=False, tail=None):
    """One paid first-use comparison with observed scan exposure.

    The background payload is held fixed in the public scenario. Historical
    exposure is not a prediction of exact future resident population.
    Both branches include their corresponding physical rent.
    """
    def pay(n):
        return Step('material_first_use',0,Phase(n,n),0,None)
    def replies(use, rent):
        # Equal terminal words have identical requirements and value.
        # Add their masses, never their work or number of uses.
        masses = {}
        for mass,(hit,scans),_ in dist:
            if mass:
                fee = int(hit)*use+int(scans)*rent
                masses[fee] = masses.get(fee,Fraction(0))+mass
        return tuple((mass,(NativeAction('visit',(pay(fee),)),))
                     for fee,mass in masses.items())
    old=replies(old_fee,payload_rent(before_bytes))
    new=replies(new_fee,payload_rent(after_bytes))
    old_name='keep' if existing else 'release'
    if tail is None:
        return (NativeAction(old_name,replies=old),
                NativeAction('publish',(pay(birth_fee),),replies=new))
    # Both outcomes are mandatory cash-only terminal words. Their complete
    # residual requirement is the intersection of positive-mass preimages;
    # their value is the exact expected debit. This is a quote, not an
    # executable or charged synthetic production step.
    def project(name, immediate, branches):
        requirement=tail
        mass=sum(w for w,_ in branches)
        if mass<=0:
            raise ValueError('empty paid first-use support')
        for _,(leaf,) in branches:
            requirement=requirement.both_tests(leaf.steps[0].pull(tail))
        expected=contract_expected(Fraction(0),
            ((w/mass,leaf.steps[0].phase.debit) for w,(leaf,) in branches),lambda n:-n)
        guard=Step('terminal_quote',0,Phase(requirement.cash,0),0,None)
        return NativeAction(name,immediate+(guard,),utility=expected)
    return (project(old_name,(),old),project('publish',(pay(birth_fee),),new))


def common_route_fallback(stock, tail, routes):
    """Cheapest currently funded equivalent single observation, not role rank."""
    feasible = [(step.phase.debit, i, name, step) for i,(name,step) in enumerate(routes)
                if stock.covers(step.pull(tail))]
    return min(feasible, default=None)


def overlap_refinement_tail(stock, tail, routes, quote, lower, best_single, *, paired_possible,
                            compare_escrow=0):
    """Buy an optional prefix binding without spending a known feasible route.

    All single routes have the same declared observation effect. Without a
    paired alternative the best possible saving must exceed the minimum
    binding cost. With no funded fallback, allow a search that may open a
    previously unreachable route. The lower bound is not an authorization
    to spend the full quote: Material still meters the actual lookup.
    """
    if not 0 < lower <= quote or best_single < 0:
        raise ValueError('invalid overlap refinement bound')
    fallback = common_route_fallback(stock, tail, routes)
    if fallback is None:
        protected = tail
    else:
        debit, _, _, step = fallback
        if not paired_possible and debit <= lower + best_single:
            return None
        protected = step.pull(tail)
        if compare_escrow:
            compare = Step('native_renewal', 0, Phase(compare_escrow, compare_escrow), 0, None)
            protected = compare.pull(protected)
    binding = Step('post_overlap_bind', 0, Phase(lower, lower), 0, None)
    return protected if stock.covers(binding.pull(protected)) else None


def resident_refinement_tail(stock, tail, proof, reuse, *, paired_possible, proof_lower, escrow=8):
    """Reserve the certified observation while purchasing an unresolved domain.

    None means stop refining: either proof alone cannot beat the known
    single-observation price (no paired alternative), or the proof and
    comparison cannot be funded while preserving the certified route.
    This is a local observation bound, not a forecast of publication value.
    """
    if not 0 <= proof_lower <= proof.phase.debit:
        raise ValueError('invalid proof cost bound')
    if not paired_possible and reuse.phase.debit <= proof_lower:
        return None
    compare = Step('native_renewal', 0, Phase(escrow, escrow), 0, None)
    protected = compare.pull(reuse.pull(tail))
    return protected if stock.covers(proof.pull(protected)) else None


def unified_body_type(root, *, share_joint_words=False, overlap_checkpoint_leases=False,
                      native_renewal=False):
    """Build ONE canonical body (`UnifiedLifecoreBody`) + `ActionCompatibleAdaptivePort`."""
    from . import checkpoint_material as checkpoint
    PaidProgram, U, A = base_body_type(root)
    T, P = A.T, U.P

    class ActionCompatibleAdaptivePort(P.Port):
        """Short-read interface (`cap in {1, 3}`) separating EOF truncation from capacity shift."""

        def __init__(self, path):
            super().__init__(path)
            self.c.execute('CREATE TABLE IF NOT EXISTS interface(id INTEGER PRIMARY KEY CHECK(id=1), cap INTEGER, wrap_eof INTEGER)')
            self.c.execute('INSERT OR IGNORE INTO interface VALUES(1, 3, 1)')

        def world_cap(self, cap: int):
            if cap not in (1, 3):
                raise ValueError(cap)
            self.c.execute('UPDATE interface SET cap=? WHERE id=1', (int(cap),))

        def set_wrap_eof(self, wrap_eof: bool):
            self.c.execute('UPDATE interface SET wrap_eof=? WHERE id=1', (int(bool(wrap_eof)),))

        def get_cap(self) -> int:
            return int(self.c.execute('SELECT cap FROM interface WHERE id=1').fetchone()[0])

        def get_wrap_eof(self) -> bool:
            return bool(self.c.execute('SELECT wrap_eof FROM interface WHERE id=1').fetchone()[0])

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
                eof_truncated = False
                if src:
                    try:
                        content = Path(src['path']).read_bytes()
                        if P.sha(content) == src['digest']:
                            cap = self.get_cap()
                            wrap = self.get_wrap_eof()
                            take = min(int(r['n']), cap * N_BLOCK)
                            off = int(r['offset'])
                            data = content[off:off + take]
                            if len(data) < take and content:
                                if wrap:
                                    w_off = off % len(content)
                                    data = content[w_off:w_off + take]
                                    if len(data) < take:
                                        data = (content[w_off:] + content)[:take]
                                else:
                                    eof_truncated = True
                            status = 'ok' if data else 'eof'
                        else:
                            status = 'changed'
                    except OSError:
                        status = 'unavailable'
                reply = P.pack(dict(
                    id=t, request_hash=P.sha(request.encode()), status=status,
                    data=data.hex(), eof_truncated=eof_truncated,
                ))
                self.c.execute('INSERT INTO receipt VALUES(?,?,?)', (t, request, reply))
                self.c.commit()
                return reply
            except BaseException:
                self.c.rollback()
                raise

    initial_overlap_checkpoint_leases = bool(overlap_checkpoint_leases)
    shared_replay = bool(share_joint_words)

    class UnifiedLifecoreBody(PaidProgram):
        # Experimental reuse of still-paid earlier domains, not a new store.
        _overlap_checkpoint_leases = initial_overlap_checkpoint_leases
        share_joint_words = shared_replay
        refine_word_prefixes = True  # lesion only the intermediate quotient
        renewal = native_renewal
        common_refinement = True  # historical comparison arm may disable only this reserve
        common_material_admission = True
        # Keep the verified structural convergence; the historical rent
        # predictor remains an explicit experimental arm until whole-life
        # matched-quality economy supports adoption.
        rent_aware_formation = False
        completion_slot_contraction = True
        common_receipt_evidence = True
        common_observation_formation = True
        common_receipt_choice = True
        common_method_competition = True
        # Unknown-value optional production may use spare resources but
        # must not silently preempt an already reachable receipt word.
        common_receipt_optional_tail = True
        common_optional_words = True
        common_complete_receipt_words = True
        common_active_complete_words = True
        common_receipt_frontier = True
        common_paired_postuse = True
        common_paired_arm_transport = False
        # Exact shared prefix only. Repricing, novel-support estimates and
        # historical projections can change policy and stay paired trials.
        common_effect_continuation = True
        price_effect_prefix = False
        joint_displacement = False
        open_birth_support = False
        shared_reader_demand = False
        common_contact_forecast = False
        price_contact_forecast = False
        # A paid joint-span request is a controlled exploration arm until
        # its effect on actual future decisions earns its additional cost.
        joint_span_exploration = False

        def _renew(self, role, ticket, cut, tail, propose, *, escrow=8, fallback=None, comparison_tail=None, commit_choice=None):
            """Buy one public comparison; do not consume the known fallback to compare it."""
            wallet = int(self.state()[0]['wallet'])
            rights = self.active_rights(cut)
            protected = tail if comparison_tail is None else comparison_tail
            reserved = min(escrow, max(0, wallet-protected.cash))
            detail = dict(role=role, ticket=ticket, cut=cut, comparison_tail=protected.cash)
            def choose(meter):
                with self.material.projecting():
                    menu = propose(meter, detail)
                    if not menu:
                        detail['unsupported'] = True
                        return fallback
                    stock = Stock(rights, wallet - reserved)
                    answer = solve_renewal_cut(NativeCut(menu, stock, tail), meter=meter)
                    detail.update(action=answer['action'], values={k: str(v) for k, v in answer['values'].items()})
                    if commit_choice and answer['action'] is not None:
                        return commit_choice(answer['action'], meter, detail)
                    return answer['action']
            ok, result, _, _ = self.material.produce_metered_irreversible(
                'native_renewal', 'post-proof', 0, 0, rights, wallet, protected, escrow,
                WORK_UNITS_PER_CASH, self.charge, choose, detail=detail)
            return result if ok else None

        def _matched_observation_formation(self, ticket, cut, cell, applied, obs, meter):
            """Same-origin paired gain AND a closed later verification interval."""
            meter.spend(1,'joint_formation_support')
            pending=self.c.execute(
                "SELECT MIN(CAST(json_extract(request,'$.version') AS INTEGER)) "
                "FROM ticket WHERE status='pending' AND id<>?",(ticket,)).fetchone()[0]
            closed=min(cut-1,int(pending)-1) if pending is not None else cut-1
            rows=self.c.execute(
                """SELECT e.edit,e.gain,e.shapley_gain,
                      EXISTS(SELECT 1 FROM evidence x WHERE x.status='observed'
                          AND x.edit=e.edit AND x.edit_applied=e.edit_applied
                          AND x.seq>e.seq AND x.obs_index>e.obs_index
                          AND x.cut>e.cut AND x.cut<=e.cut+?)
                   FROM evidence e JOIN credit c ON c.settle_version=e.edit
                     JOIN credit j ON j.settle_version=e.joint_partner
                   WHERE e.status='observed' AND e.edit_source=? AND e.edit_prev_cls=?
                     AND e.edit_dir=? AND e.reader_source=? AND e.edit_applied=?
                     AND e.obs_index=? AND e.cut+?<=?
                     AND ((e.edit_applied=1 AND c.reason='edit') OR
                          (e.edit_applied=0 AND c.reason='postgate'))
                     AND j.reason='edit' AND j.settle_version<=e.cut
                   ORDER BY e.cut DESC,e.seq DESC LIMIT ?""",
                (U.LEASE,*cell,int(applied),int(obs),U.LEASE,closed,MAX_EMPIRICAL_SAMPLES)).fetchall()
            meter.spend(len(rows),'joint_formation_bind')
            return [tuple(row) for row in rows]

        def _choose_observation_route(self, ticket, cut, tail, cell, routes, fallback, *, formation=None):
            """One actual stock menu over bound single and paired routes."""
            quotes=(self._complete_receipt_quotes(ticket,cut)
                    if formation is not None and formation.get('receipt_eligible') else None)
            escrow=96 if quotes is not None else 8
            def propose(meter, detail):
                # The current route and optional organization birth are
                # actual coexisting candidates. The future gain/use model
                # must come from matched, closed intervals, not two marginals.
                if formation is not None:
                    receipt=getattr(self,'_receipt_settlement',None)
                    if (formation.get('receipt_eligible') and receipt is not None and receipt[0]==ticket):
                        _,src,pcls,direction,belief,_=self._current_commit_ctx
                        if quotes is not None:
                            generators=dict(complete_receipt_generators(receipt[1],quotes,
                                birth_fee=ALT_BIRTH_FEE,birth_right=RIGHT_PREFIX_STATE,routes=routes,
                                room=self.material.replacement_room('continuation',(),PHYS_MAX_CONTINUATIONS)))
                            funded,unfunded=funded_native_generators(generators,comparison_stock,tail)
                            audit={}
                            support=self._complete_receipt_support(ticket,cut,(),quotes,meter,
                                eligible_names=tuple(funded),cell=cell,applied=formation['applied'],
                                obs=formation['obs'],with_route=True,audit=audit)
                            if audit:
                                detail['closed_word_evidence']=audit
                            words,meta=self._receipt_words(funded,support,meter,audit)
                            if words:
                                meta['unfunded']=unfunded
                                detail.update(complete_receipt_word=meta,refund=receipt[1].refund,
                                    complete_receipt_context=pack(dict(source=src,prev=pcls,direction=direction,
                                        belief=belief,active=False,candidates=sorted(quotes))))
                                return words
                        samples=self._matched_receipt_formation(ticket,cut,cell,formation['applied'],
                            formation['obs'],(src,pcls,direction),meter,with_route=True)
                        whole,whole_meta=self._whole_receipt_support(samples,cut,meter,with_route=True)
                        words=receipt_observation_words(receipt[1],routes,whole or samples,
                            birth_fee=ALT_BIRTH_FEE,birth_right=RIGHT_PREFIX_STATE,
                            whole_outcomes=bool(whole))
                        if whole_meta is not None:
                            detail['whole_receipt_outcome']=whole_meta
                        if words:
                            detail.update(receipt_observation_joint=True,refund=receipt[1].refund,
                                          samples=[list(x) for x in samples])
                            return words
                    samples=self._matched_observation_formation(
                        ticket,cut,cell,formation['applied'],formation['obs'],meter)
                    if samples:
                        words=observation_formation_words(routes,samples,edit_fee=P.EDIT,
                            birth_fee=ALT_BIRTH_FEE,proof_fee=formation['proof'],
                            maintenance_fee=ALT_MAINT_FEE,birth_right=RIGHT_PREFIX_STATE)
                        detail.update(joint_formation=True,matched_origins=list(dict.fromkeys(
                            row[0] for row in samples)))
                        return words
                # Only previous, settled, paired observations in the same cell.
                # A correction is useful here only if it changes an edit decision.
                meter.spend(1, 'native_support')
                rows = self._settled_edit_samples(cell[:3], cell[3], paired=True, cut=cut)
                meter.spend(len(rows), 'native_paired')
                dist, count = settled_edit_distribution(
                    [(r[2], r[-2], r[-1]) for r in rows], cell[:3], cell[3])
                detail.update(support=count,
                              routes={name: step.phase.debit for name, step, _ in routes})
                if not count:
                    # Equal single-mask effects can be compared exactly
                    # without pretending to know the utility of a new mark.
                    singles = tuple(NativeAction(name, (step,)) for name, step, idx in routes if idx == 0)
                    return singles if len(singles) > 1 else ()
                # Same empirical outcomes on both sides; only the visible mark differs.
                def replies(index):
                    groups = {}
                    for mass, scores, _ in dist:
                        key = scores[index] > 0
                        w, g = groups.get(key, (0, 0))
                        groups[key] = w + mass, g + mass * scores[1]
                    # This later edit is a modeled consumer: quote the
                    # full fee, never a refund not yet settled. The common
                    # local term supplies the physical operator.
                    terms=native_edit_terms(ReceiptSettlement(0,P.EDIT,True))
                    return tuple((w,tuple(NativeAction(term.name,term.steps,
                        g/w/Fraction('1/256') if term.name=='apply' else term.utility)
                        for term in terms)) for w,g in groups.values())
                return tuple(NativeAction(name, (step,), replies=replies(idx))
                             for name, step, idx in routes)
            stock = Stock(self.active_rights(cut), int(self.state()[0]['wallet']))
            singles = tuple((name, step) for name,step,index in routes if index == 0)
            funded = common_route_fallback(stock, tail, singles)
            comparison_tail = funded[3].pull(tail) if funded is not None and self.common_refinement else tail
            comparison_stock=Stock(stock.tools,stock.cash-min(escrow,max(0,stock.cash-comparison_tail.cash)))
            offers={}
            choice = self._renew('checkpoint', ticket, cut, tail, bind_receipt_resource_offers(propose,offers),
                                 fallback=fallback,comparison_tail=comparison_tail,escrow=escrow)
            if choice is None and funded is not None and self.common_refinement:
                return funded[2]
            if formation is not None and isinstance(choice,str) and ':' in choice:
                main,sep,optional=choice.partition('|')
                if sep and (quotes is None or optional not in quotes):
                    raise ValueError('unknown complete observation suffix')
                parts=main.split(':')
                if len(parts)==3:
                    route,edit,birth=parts
                    receipt=getattr(self,'_receipt_settlement',None)
                    if receipt is None or receipt[0]!=ticket:
                        raise ValueError('joint route has no actual receipt')
                    settlement=receipt[1]
                else:
                    route,birth=parts
                    edit=None
                    settlement=None
                step=next(step for name,step,_ in routes if name==route)
                quote=quotes[optional] if sep else 0
                resource_word=offers.get(choice)
                expected=receipt_resource_signature(receipt_resource_steps(settlement,edit=='apply',
                    birth_fee=ALT_BIRTH_FEE if birth=='publish' else 0,
                    birth_right=RIGHT_PREFIX_STATE,optional_quote=quote))
                if resource_word!=expected:
                    raise ValueError('selected observation resource word differs from actual offer')
                need=receipt_resource_tail(resource_word,tail)
                if Stock(self.active_rights(cut),int(self.state()[0]['wallet'])).covers(step.pull(need)):
                    formation['selected']=birth
                    formation['route']=route
                    formation['resource_word']=resource_word
                    if edit is not None:
                        formation['receipt_selected']=dict(ticket=ticket,cut=cut,edit=edit=='apply',
                            birth=birth=='publish',refund=receipt[1].refund,material=None,
                            conditional_birth=True,protected_cash=tail.cash,protected_tools=tail.tools,
                            action=choice,retiring=[],route=route,resource_word=resource_word)
                        if sep:
                            formation['receipt_selected'].update(complete_optional=optional,optional_quote=quote)
                    return route
                return funded[2] if funded is not None else fallback
            return choice

        def _choose_joint(self, ticket, cut, tail, cell, single, joint, *, formation=None):
            if not self.renewal:
                return True
            choice = self._choose_observation_route(ticket, cut, tail, cell,
                                                    (('single', single, 0), ('joint', joint, 1)),
                                                    'joint', formation=formation)
            return choice == 'joint' and Stock(self.active_rights(cut), int(self.state()[0]['wallet'])).covers(joint.pull(tail))

        def _complete_receipt_quotes(self,t,cut,*,minimum_origins=32):
            # The local producer vocabulary comes from the same generator
            # as active plans and residual receipt execution. Population
            # compatibility is decided for EACH actual prefix, not here.
            optional=getattr(self,'_receipt_optional',None)
            if not (self.common_complete_receipt_words and self.common_optional_words
                    and self.common_receipt_optional_tail and optional is not None
                    and optional[0]==t and optional[4]==cut
                    and self._policy_producer_eligible()
                    and self._relation_producer_eligible(optional[2])
                    and (minimum_origins is None or cut>=minimum_origins+int(U.LEASE))
                    and self.material.replacement_room('continuation',(),PHYS_MAX_CONTINUATIONS)>=1):
                return None
            return native_producer_quotes(policy_fee=8,relation_fee=MAX_STEP_ESCROW)

        def _complete_receipt_support(self,t,cut,samples,quotes,meter,*,eligible_names,cell,applied,obs,with_route=False,audit=None):
            """Directly bind actual complete words, not a later local credit.

            GOB sufficient condition: the current actual gate, birth and
            producer attempts plus the closed quality/cost interval are
            enough. Requiring a later counterfactual read of this same
            edit is an unnecessary restriction and buys the wrong fact.
            """
            required=set(eligible_names)
            if len(required)<2:
                return []
            _,src,pcls,direction,belief,_=self._current_commit_ctx
            pending=self.c.execute("""SELECT MIN(CAST(json_extract(request,'$.version') AS INTEGER))
                              FROM ticket WHERE status='pending' AND id<>?""",(t,)).fetchone()[0]
            closed=min(cut-1,int(pending)-1) if pending is not None else cut-1
            horizon=int(U.LEASE)
            # Address only actual settled gate/birth receipts in the same
            # causal cell. SQL scope is not a physical FLOP claim.
            if meter.remaining_active<2*len(required)*(horizon+4)+80:
                return []
            meter.spend(1,'complete_word_history')
            rows=self.c.execute("""SELECT c.settle_version,c.reason,c.ticket,e.edit,e.detail,l.detail,e.joint_partner
                     FROM evidence e JOIN credit c ON c.ticket=e.reader
                     JOIN lease l ON json_extract(l.detail,'$.ticket')=c.ticket
                     WHERE e.status='observed' AND e.edit_source=? AND e.edit_prev_cls=?
                       AND e.edit_dir=? AND e.reader_source=? AND e.edit_applied=? AND e.obs_index=?
                       AND c.settle_version=e.cut+1 AND c.settle_version+?<=?
                       AND c.reason IN ('edit','postgate') AND l.fee>0
                       AND json_extract(l.detail,'$.role') IN ('optional_word','alt_state','checkpoint')
                       AND COALESCE(json_extract(l.detail,'$.aborted'),0)=0
                       AND (json_extract(l.detail,'$.optional_context') IS NOT NULL
                         OR json_extract(l.detail,'$.complete_receipt_context') IS NOT NULL)
                       AND json_extract(COALESCE(json_extract(l.detail,'$.complete_receipt_context'),
                            json_extract(l.detail,'$.optional_context')),'$.source')=?
                       AND json_extract(COALESCE(json_extract(l.detail,'$.complete_receipt_context'),
                            json_extract(l.detail,'$.optional_context')),'$.prev')=?
                       AND json_extract(COALESCE(json_extract(l.detail,'$.complete_receipt_context'),
                            json_extract(l.detail,'$.optional_context')),'$.direction')=?
                       AND json_extract(COALESCE(json_extract(l.detail,'$.complete_receipt_context'),
                            json_extract(l.detail,'$.optional_context')),'$.belief')=?
                     ORDER BY c.settle_version DESC,l.seq DESC LIMIT ?""",
                     (*cell,int(applied),int(obs),horizon,closed,src,pcls,direction,belief,
                      MAX_EMPIRICAL_SAMPLES*len(required))).fetchall()
            groups={}
            seen=set()
            for origin,reason,reader,old,raw_e,raw,partner in rows:
                if origin in seen:
                    continue
                seen.add(origin)
                if meter.remaining_active<=80:
                    return []
                meter.spend(1,'complete_word_address')
                d=json.loads(raw)
                context=json.loads(d.get('complete_receipt_context',d.get('optional_context')))
                if bool(context.get('active')) or context.get('candidates')!=sorted(quotes):
                    continue
                e=json.loads(raw_e)
                if 'born_org' not in e:
                    continue
                birth=bool(e['born_org'])
                main=('apply' if reason=='edit' else 'skip')+(':publish' if birth else ':release')
                name=d.get('action') or d.get('fallback')
                if not isinstance(name,str):
                    continue
                route='joint' if partner is not None else 'single'
                if '|' in name:
                    prior_main,name=name.split('|',1)
                    if prior_main not in (main,route+':'+main):
                        continue
                word=(route+':' if with_route else '')+main+'|'+name
                if word not in required:
                    continue
                meter.spend(1,'complete_word_attempt')
                birth_paid=self.c.execute("""SELECT COALESCE(SUM(fee),0) FROM lease
                         WHERE kind='cond-birth' AND json_extract(detail,'$.reader')=?
                           AND json_extract(detail,'$.edit')=?""",(reader,old)).fetchone()[0]
                if int(birth_paid)!=(ALT_BIRTH_FEE if birth else 0):
                    continue
                actual,fee=self._actual_producers(reader)
                if actual!=name or fee>quotes[name]:
                    continue
                groups.setdefault(word,[]).append((int(origin),fee))
            return self._closed_word_evidence(groups,required,horizon,closed,meter,
                                               allowance=80,audit=audit)

        def _alt_choice(self, t, cut, tail, proof, v, applied, obs, resident=None, suffix=0,
                        candidate_factory=None, resident_suffix=None, retirement_box=None, receipt_offer=None,
                        demand=None):
            if not self.renewal:
                return True
            capacity_enabled=self.common_material_admission and candidate_factory is not None and resident is None
            priced = capacity_enabled and self.rent_aware_formation
            prior = None
            missing=0
            edges=[]
            if capacity_enabled:
                key=f'alt:{v}:{applied}'
                missing=max(0,1-self.material.replacement_room('continuation',(key,),PHYS_MAX_CONTINUATIONS))
            if priced:
                prior = next(iter(self.material.rows('continuation',key=key)),None)
                # Do not replace an existing product by assuming a cold
                # baseline when its own admissible route is unresolved.
                if prior is not None and resident_suffix is None:
                    return False
            complete_quotes=(self._complete_receipt_quotes(t,cut)
                             if receipt_offer is not None and capacity_enabled and not priced and not missing else None)
            compare_escrow=96 if complete_quotes is not None else 8
            wallet=int(self.state()[0]['wallet'])
            comparison_stock=Stock(self.active_rights(cut),wallet-min(compare_escrow,max(0,wallet-tail.cash)))
            def propose(meter, detail):
                detail.update(edit=v, applied=applied, observation=obs)
                if missing:
                    edges.extend(self._regenerable_capacity((key,),meter,missing))
                    detail['capacity_candidates']=list(edges)
                    if len(edges)<missing:
                        if (missing==1 and demand and retirement_box is not None
                                and not self.c.execute("SELECT 1 FROM ticket WHERE status='pending' AND id<>? LIMIT 1",(t,)).fetchone()):
                            sources,eligible=demand['project'](meter)
                            readers=eligible.get((v,applied),[])
                            for old in self.continuations('alt_state') if readers else ():
                                meter.spend(1,'displaced_reader_bind')
                                identity=(old.payload['edit'],old.payload['applied'])
                                if old.key==key or eligible.get(identity)!=[]:
                                    continue
                                candidate=candidate_factory()
                                before,after=self.material.replacement_payload_bytes(
                                    'continuation',(old.key,),(candidate,),meter=meter)
                                # Only a one-contact estimate; unseen sources can
                                # still reopen the old edit through cold replay.
                                dist=tuple((Fraction(1,len(sources)),(int(s in readers),1),1) for s in sources)
                                edge=dict(key=old.key,released=digest(old.content()),readers=readers,
                                          support=sources,replacement=digest(candidate.content()))
                                detail['reader_exchange']=edge
                                edges.append(edge)
                                return first_use_material_menu(dist,proof,ALT_MAINT_FEE,ALT_BIRTH_FEE,
                                                               before,after,existing=True,tail=tail)
                        return (NativeAction('capacity_denied'),)
                if resident is not None:
                    detail['product'] = digest(resident.content())
                # Same suffix on either route. The alternate saves at least the
                # domain proof if the next verification actually occurs.
                def pay(n):
                    return Step('replay', 0, Phase(n, n), 0, None)
                if resident is not None:
                    return (NativeAction('reuse', (pay(ALT_MAINT_FEE + suffix),)),
                            NativeAction('rebuild', (pay(proof + suffix),)))
                if (receipt_offer is not None and capacity_enabled and not priced
                        and not self.material.rows('continuation',key=key)):
                    settlement=receipt_offer['settlement']
                    _,src,pcls,direction,_,_=self._current_commit_ctx
                    if complete_quotes is not None:
                        generators=dict(complete_receipt_generators(settlement,complete_quotes,
                                    birth_fee=ALT_BIRTH_FEE,birth_right=RIGHT_PREFIX_STATE,
                                    room=self.material.replacement_room('continuation',(),PHYS_MAX_CONTINUATIONS)))
                        funded,unfunded=funded_native_generators(generators,comparison_stock,tail)
                        audit={}
                        complete_samples=self._complete_receipt_support(t,cut,(),complete_quotes,meter,
                            eligible_names=tuple(funded),cell=receipt_offer['cell'],applied=applied,obs=obs,
                            audit=audit)
                        if audit:
                            detail['closed_word_evidence']=audit
                        complete,meta=self._receipt_words(funded,complete_samples,meter,audit)
                        if complete:
                            meter.spend(1,'complete_word_material_bind')
                            candidate=candidate_factory()
                            if self.material.replacement_fits('continuation',(),(candidate,),PHYS_MAX_CONTINUATIONS):
                                receipt_offer['material']=digest(candidate.content())
                                meta['unfunded']=unfunded
                                detail.update(complete_receipt_word=meta,refund=settlement.refund,
                                    complete_receipt_context=pack(dict(source=src,prev=pcls,direction=direction,
                                        belief=self._current_commit_ctx[4],active=False,candidates=sorted(complete_quotes))))
                                return complete
                    samples=self._matched_receipt_formation(t,cut,receipt_offer['cell'],applied,obs,
                                                            (src,pcls,direction),meter)
                    whole,whole_meta=self._whole_receipt_support(samples,cut,meter)
                    menu=receipt_formation_words(settlement,whole or samples,birth_fee=ALT_BIRTH_FEE,
                                                 birth_right=RIGHT_PREFIX_STATE,
                                                 whole_outcomes=bool(whole))
                    if whole_meta is not None:
                        detail['whole_receipt_outcome']=whole_meta
                    if menu:
                        # Bind exact material identity INSIDE the paid cut;
                        # the same proven retirement candidates serve all
                        # publish branches, never the no-birth alternatives.
                        meter.spend(1,'receipt_material_bind')
                        candidate=candidate_factory()
                        if self.material.replacement_fits('continuation',tuple(e['key'] for e in edges),
                                                         (candidate,),PHYS_MAX_CONTINUATIONS):
                            receipt_offer['material']=digest(candidate.content())
                            detail.update(receipt_joint=True,refund=settlement.refund,
                                          samples=[list(x) for x in samples])
                            return menu
                meter.spend(1, 'alt_support')
                # A known next observation after expiry is not a use of
                # this lease. Pending earlier frontiers censor the interval.
                pending = self.c.execute(
                    "SELECT MIN(CAST(json_extract(request,'$.version') AS INTEGER)) "
                    "FROM ticket WHERE status='pending' AND id<>?", (t,)).fetchone()[0]
                closed_before = min(cut - 1, int(pending) - 1) if pending is not None else cut - 1
                rows = self.c.execute(
                    """SELECT e.edit, e.cut, e.reader,
                              (SELECT x.reader FROM evidence x WHERE x.status='observed'
                                  AND x.edit=e.edit AND x.edit_applied=e.edit_applied
                                  AND x.seq>e.seq AND x.obs_index>e.obs_index
                                  AND x.cut>e.cut AND x.cut<=e.cut+?
                                  ORDER BY x.seq LIMIT 1)
                       FROM evidence e JOIN credit c ON c.settle_version=e.edit
                       WHERE e.status='observed' AND e.edit_applied=? AND e.obs_index=?
                       AND ((e.edit_applied=1 AND c.reason='edit') OR (e.edit_applied=0 AND c.reason='postgate'))
                       AND e.cut+?<=?
                       ORDER BY e.seq DESC LIMIT ?""",
                    (U.LEASE, applied, obs, U.LEASE, closed_before, MAX_EMPIRICAL_SAMPLES)).fetchall()
                meter.spend(len(rows), 'alt_samples')
                samples = []
                for origin, front, reader, successor in rows:
                    hit = int(successor is not None)
                    scans = hit
                    if priced:
                        meter.spend(1,'material_rent_interval')
                        begin = self.c.execute(
                            "SELECT MAX(seq) FROM lease WHERE kind='post-scan' AND json_extract(detail,'$.reader')=?",
                            (reader,)).fetchone()[0]
                        end = self.c.execute(
                            "SELECT MAX(seq) FROM lease WHERE kind='post-scan' AND json_extract(detail,'$.reader')=?",
                            (successor,)).fetchone()[0] if hit else None
                        if begin is None or (hit and end is None):
                            continue  # no paid exposure certificate
                        scans = int(self.c.execute(
                            """SELECT COUNT(*) FROM lease WHERE kind='post-scan' AND fee>0
                               AND seq>? AND (? IS NULL OR seq<=?)
                               AND CAST(json_extract(detail,'$.cut') AS INTEGER)>?
                               AND CAST(json_extract(detail,'$.cut') AS INTEGER)<=?
                               AND COALESCE(json_extract(detail,'$.by_op.post_scan_hdr'),0)>0""",
                            (begin,end,end,front,front+U.LEASE)).fetchone()[0])
                        if hit and not scans:
                            continue
                    samples.append((origin,hit,scans))
                dist, count = settled_edit_distribution(
                    samples, ('alt_state', str(applied), str(obs)), 'closed_lease')
                detail.update(support=count, closed_before=closed_before,
                              settled_intervals=[list(r) for r in rows])
                if not count:
                    return ()
                if priced:
                    meter.spend(1,'material_candidate_bind')
                    candidate = candidate_factory()
                    before, after = self.material.replacement_payload_bytes(
                        'continuation',tuple(e['key'] for e in edges),(candidate,),meter=meter)
                    old_fee = proof if prior is None else ALT_MAINT_FEE+resident_suffix
                    detail.update(material_rent=dict(before_bytes=before,after_bytes=after,
                                  samples=[list(x) for x in samples],old_fee=old_fee,
                                  new_fee=ALT_MAINT_FEE,existing=prior is not None))
                    return first_use_material_menu(dist,old_fee,ALT_MAINT_FEE,ALT_BIRTH_FEE,
                                                   before,after,existing=prior is not None,tail=tail)
                hit_mass = sum((m*scores[0] for m,scores,_ in dist), Fraction(0))
                detail['hit_mass'] = str(hit_mass)
                def continuation(n):
                    return tuple((w, (NativeAction('visit', (pay(f),)),)) for w, f in
                                 ((hit_mass, n), (1 - hit_mass, 0)) if w)
                return (NativeAction('release', replies=continuation(proof)),
                        NativeAction('publish', (pay(ALT_BIRTH_FEE),), replies=continuation(ALT_MAINT_FEE)))
            # Unknown continuation is not a terminal fact. Preserve a
            # prior product; do not repeat unsupported cold formation
            # indefinitely beyond the historical initial exploration.
            fallback = ('keep' if prior is not None else 'release' if obs >= 3 else 'publish') if priced else 'publish'
            offers={}
            action = self._renew('alt_state', t, cut, tail, bind_receipt_resource_offers(propose,offers),
                                 fallback=fallback,escrow=compare_escrow)
            optional_action=None
            full_action=action
            if complete_quotes is not None and isinstance(action,str) and '|' in action:
                action,optional_action=action.split('|',1)
                if optional_action not in complete_quotes:
                    raise ValueError('unknown complete receipt producer word')
            if receipt_offer is not None and action in (
                    'apply:publish','apply:release','skip:publish','skip:release'):
                edit,birth=action.split(':')
                edit=edit=='apply'
                birth=birth=='publish'
                settlement=receipt_offer['settlement']
                # Same current cut, exact physical pre-refund birth debit
                # plus the uncovered part of the already quoted edit fee.
                quote=complete_quotes[optional_action] if optional_action is not None else 0
                resource_word=offers.get(full_action)
                expected=receipt_resource_signature(receipt_resource_steps(settlement,edit,
                    birth_fee=ALT_BIRTH_FEE if birth else 0,birth_right=RIGHT_PREFIX_STATE,
                    optional_quote=quote))
                if resource_word!=expected:
                    raise ValueError('selected receipt resource word differs from actual offer')
                need=receipt_resource_tail(resource_word,tail)
                if Stock(self.active_rights(cut),int(self.state()[0]['wallet'])).covers(need):
                    if birth and edges and retirement_box is None:
                        return False
                    if birth and retirement_box is not None:
                        retirement_box.extend(edges)
                    receipt_offer['selected']=dict(ticket=t,cut=cut,edit=edit,birth=birth,
                        refund=settlement.refund,material=receipt_offer.get('material') if birth else None,
                        protected_cash=tail.cash,protected_tools=tail.tools,action=action,
                        retiring=[e['key'] for e in edges] if birth else [],resource_word=resource_word)
                    if optional_action is not None:
                        receipt_offer['selected'].update(action=full_action,
                            complete_optional=optional_action,optional_quote=complete_quotes[optional_action])
                    return birth
                return False
            if action in ('reuse','publish') and len(edges)>=missing:
                if retirement_box is not None:
                    retirement_box.extend(edges)
                return not edges or retirement_box is not None
            return False

        def _policy_gain(self, ticket, gain, shapley_gain):
            return shapley_gain

        def _method_sample(self, cell, src):
            # Historical single-sample diagnostic only. Both paths now bind
            # the same settled-credit source rather than duplicate queries.
            return next(iter(self._method_samples(cell, src)), None)

        def _settled_edit_samples(self, cell, src, *, paired=False, cut=None):
            # Both consumers bind the same actual committed edit and its
            # newest applicable observation, not the number of readers.
            return self.c.execute(
                """SELECT e.seq,e.reader,e.edit,c.ticket,c.reason,e.gain,e.shapley_gain
                   FROM evidence e JOIN credit c ON c.settle_version=e.edit
                   WHERE e.status='observed' AND e.edit_source=? AND e.edit_prev_cls=?
                   AND e.edit_dir=? AND e.reader_source=?
                   AND (? IS NULL OR (e.cut<=? AND c.settle_version<=?))
                   AND ((e.edit_applied=1 AND c.reason='edit') OR (e.edit_applied=0 AND c.reason='postgate'))
                   AND (NOT ? OR e.joint_partner IS NOT NULL)
                   AND e.seq=(SELECT x.seq FROM evidence x
                              WHERE x.edit=e.edit AND x.status='observed'
                              AND x.edit_source=e.edit_source AND x.edit_prev_cls=e.edit_prev_cls
                              AND x.edit_dir=e.edit_dir AND x.reader_source=e.reader_source
                              AND (? IS NULL OR x.cut<=?)
                              AND ((x.edit_applied=1 AND c.reason='edit') OR (x.edit_applied=0 AND c.reason='postgate'))
                              AND (NOT ? OR x.joint_partner IS NOT NULL)
                              ORDER BY x.cut DESC,x.seq DESC LIMIT 1)
                   ORDER BY e.seq DESC LIMIT ?""",
                (*cell, src, cut, cut, cut, int(paired), cut, cut, int(paired), MAX_EMPIRICAL_SAMPLES)).fetchall()

        def _method_samples(self, cell, src, *, cut=None):
            # Keep the existing method receipt layout; common binder above
            # also exposes the paired single gain to the other consumer.
            return [tuple(r[:5]) + (r[-1],) for r in self._settled_edit_samples(cell, src, cut=cut)]

        def _method_distribution(self, rows, cell, src):
            return settled_edit_distribution(
                [(r[2], r[-1], r[-1]) for r in rows], cell, src)

        @property
        def overlap_checkpoint_leases(self):
            return self._overlap_checkpoint_leases

        """Canonical cumulative runtime body passing Phase 4, Phase 5, and Phase 6 contracts together."""

        def __init__(self, path):
            self.db_path = path
            super().__init__(path, material_checkpoint=True)
            self.burn_journal = IrreversibleBurnJournal(path)
            self.material = UnifiedArtifactMaterial(self.c, self.burn_journal)
            try:
                checkpoint.migrate(self, U)
            except BaseException:
                self.burn_journal.close()
                self.c.close()
                raise
            self._current_commit_ctx = None
            self._future_admission = None
            self._reply = None
            self._use_state = None
            self.c.executescript("""
                CREATE INDEX IF NOT EXISTS lease_step ON lease(json_extract(detail, '$.step_id'));
                CREATE INDEX IF NOT EXISTS lease_read_domain
                  ON lease(json_extract(detail,'$.read_domain'),seq)
                  WHERE kind='post-proof' AND json_extract(detail,'$.program') IS NOT NULL;
                CREATE TABLE IF NOT EXISTS future_receipt(
                    seed TEXT PRIMARY KEY, detail TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS interface_state(
                    step INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket TEXT NOT NULL,
                    prior_p TEXT NOT NULL,
                    posterior_p TEXT NOT NULL,
                    obs_tag TEXT NOT NULL,
                    seen_bytes INTEGER NOT NULL,
                    req_blocks INTEGER NOT NULL,
                    chosen_blocks INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS native_compute_log(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    q_dirs TEXT NOT NULL,
                    rule_active INTEGER NOT NULL,
                    compose_products INTEGER NOT NULL,
                    apply_products INTEGER NOT NULL,
                    total_products INTEGER NOT NULL,
                    slot_bytes INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS byte_losses(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket TEXT NOT NULL,
                    source TEXT NOT NULL,
                    byte_offset INTEGER NOT NULL,
                    pos_in_packet INTEGER NOT NULL,
                    byte_val INTEGER NOT NULL,
                    loss REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS byte_losses_order ON byte_losses(ticket, pos_in_packet);
                CREATE TABLE IF NOT EXISTS stale_policy_audit(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket TEXT NOT NULL,
                    policy_key TEXT NOT NULL,
                    policy_ev TEXT NOT NULL,
                    current_ev TEXT NOT NULL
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
            # Reconcile any unreconciled burn left by a prior rollback or crash!
            has_body = self.c.execute("SELECT 1 FROM body WHERE id=1").fetchone()
            if has_body is not None:
                self.reconcile_unsettled_burns()

        def close(self):
            self.burn_journal.close()
            self.c.close()

        def charge(self, kind, fee, detail):
            # The lease row IS the proof of payment. It commits alongside the wallet.
            # This also covers existing, pre-upgrade leases after a lost acknowledgement.
            own = not self.c.in_transaction
            if own:
                self.c.execute('BEGIN IMMEDIATE')
            try:
                if isinstance(detail, dict) and 'step_id' in detail:
                    sid = detail['step_id']
                    burn = self.burn_journal.c.execute(
                        'SELECT ledger_kind,fee FROM compute_burn WHERE step_id=?', (sid,)
                    ).fetchone()
                    paid = self.c.execute(
                        "SELECT coalesce(sum(fee),0) FROM lease WHERE json_extract(detail,'$.step_id')=?",
                        (sid,)
                    ).fetchone()[0]
                    if not burn or burn[0] != kind or paid + fee > burn[1]:
                        raise ValueError(('unbacked or duplicate debit', sid))
                super().charge(kind, fee, detail)
                if own:
                    self.c.commit()
            except BaseException:
                if own:
                    self.c.rollback()
                raise

        def grant(self, n):
            super().grant(n)
            self.reconcile_unsettled_burns()

        def reconcile_unsettled_burns(self) -> int:
            """Pay only outstanding work. Acknowledgement is dispensable and post-commit."""
            if self.c.in_transaction:
                raise RuntimeError('reconcile only at a durable boundary')
            pending = self.burn_journal.unreconciled_rows()
            if not pending:
                return 0
            settled, total = [], 0
            self.c.execute('BEGIN IMMEDIATE')
            try:
                for row in pending:
                    sid, kind = row['step_id'], row['ledger_kind']
                    detail = json.loads(row['detail'])
                    if row['status'] == 'authorized':
                        # Process died before `finally`; conservatively bill full pre-authorized escrow.
                        effective_fee = int(row['escrow'] if row['escrow'] else row['fee'])
                        detail.update(crash_conservative=True)
                        self.burn_journal.finalize_burn(
                            sid, row['step_name'], kind, int(row['spent_units']), effective_fee,
                            True, effective_fee == 0, effective_fee, detail,
                        )
                    else:
                        effective_fee = int(row['fee'])
                    paid, mismatch = self.c.execute(
                        "SELECT coalesce(sum(fee),0), max(kind<>?) FROM lease "
                        "WHERE json_extract(detail,'$.step_id')=?", (kind, sid)
                    ).fetchone()
                    if mismatch or paid > effective_fee:
                        raise ValueError(('inconsistent payment', sid))
                    due = effective_fee - paid
                    debit = min(due, max(0, int(self.state()[0]['wallet']) - P.SAFE))
                    if debit:
                        charge_detail = dict(detail)
                        charge_detail.update(step_id=sid, burn_reconciled=True)
                        self.charge(kind, debit, charge_detail)
                        total += debit
                    if debit == due:
                        settled.append(sid)
                self.c.commit()
            except BaseException:
                self.c.rollback()
                raise
            self.burn_journal.mark_reconciled(settled)
            return total

        def init(self, arm='unified_full', carrier='factored', wallet=None, policy='checkpoint'):
            allowed_arms = ('base', 'old_feedback', 'unified_cut', 'unified_full', 'fixed_8b', 'fixed_belief_950')
            if arm not in allowed_arms or carrier not in ('dense', 'factored') or policy not in ('checkpoint', 'retain'):
                raise ValueError(('unsupported unified config', arm, carrier, policy))
            w_init = P.CAP if wallet is None else int(wallet)
            U.Use.init(self, wallet=w_init, policy=policy)
            self.c.execute('INSERT INTO continuation VALUES(1,?,?)', (arm, carrier))

        def continuations(self, role: str | None = None) -> list[Organization]:
            rows = self.material.rows('continuation')
            if role is None:
                return rows
            return [o for o in rows if o.domain.get('role', {}).get('eq') == role]

        def source_alphabet(self, current_source: str | None = None) -> tuple[str, ...]:
            """Dynamic natural source alphabet (never maps corpora via `len(data) % 2`!)."""
            found = set()
            for r in self.c.execute('SELECT source FROM cursor'):
                found.add(r['source'])
            for r in self.c.execute('SELECT DISTINCT source FROM ticket'):
                found.add(r['source'])
            if current_source:
                found.add(current_source)
            if not found or found.issubset(LEGACY_SOURCES):
                return LEGACY_SOURCES
            ordered = tuple(sorted(found))
            if len(ordered) == 1:
                return (ordered[0], '_other')
            return ordered

        def _current_policies(self):
            version = self._evidence_version_digest()
            cash = self.state()[0]['wallet']
            return [o for o in self.continuations('edit_policy')
                    if o.model == UNIFIED_BODY_MODEL and o.admits(Stock(0, cash))
                    and o.payload.get('cert', {}).get('evidence_version') == version]

        def active_rights(self, cut: int) -> int:
            arm, _ = self.config()
            is_full = arm in ('unified_full',)
            rights = 0
            if self.archive_row(cut) is not None or (is_full and bool(self.continuations('alt_state'))):
                rights |= RIGHT_PREFIX_STATE
            if self._current_policies():
                rights |= RIGHT_POLICY_SCOPE
            if arm in ('unified_full', 'fixed_belief_950') and any(self.certified_rules()):
                rights |= RIGHT_REL_RULE
            if is_full and bool(self.continuations('interface_plan')):
                rights |= RIGHT_IFACE_PLAN
            return rights

        def change_use(self, ticket, directions=None, *, block=0, mode='learn', budget=64):
            """Paid, optional public use of an already settled word. No new evidence.

            block 0 = packet A product, block 1 = one local B factor.
            The same gate parameters are frozen through this ticket only.
            """
            from .change_program import derive, ECONOMIC, edit_radius
            word = [] if directions is None else list(directions)
            if ((directions is not None and not word) or len(word) > 32 or any(type(d) is not int or d not in (0, 1) for d in word)
                    or type(block) is not int or block not in (0, 1) or mode not in ('learn', 'cut', 'cut_builder', 'cold', 'fixed') + ECONOMIC
                    or type(budget) is not int or not 0 <= budget <= 128):
                raise ValueError('invalid change demand')
            if self.c.in_transaction:
                raise RuntimeError('settled boundary required')
            self.material.clear_pending_burns()
            self.reconcile_unsettled_burns()
            detail = dict(ticket=ticket, directions=word, block=block, mode=mode)
            with self.c:
                self.c.execute('BEGIN IMMEDIATE')
                cut = int(self.state()[0]['version'])
                if self.future() or self.c.execute('SELECT 1 FROM ticket WHERE settled_version IS NULL').fetchone():
                    return None
                tail, _ = self.resolve_duty_tail_stock_metered(None, cut, 0, allow_charge=False)

                def execute(meter):
                    meter.spend(2, 'lookup')
                    row = self.c.execute(ROWS + 'ticket.id=? AND ticket.settled_version=?',
                                         (ticket, cut)).fetchone()
                    roots = self.continuations('relation_rule')
                    if row is None or len(roots) != 1 or not any(self.certified_rules()):
                        detail['reject'] = 'missing live proof or stale ticket'
                        return None
                    root, = roots
                    size = len(T.data(row_data(row)))
                    if not size:
                        detail['reject'] = 'empty'
                        return None
                    if directions is None:
                        meter.spend(1, 'read_actual_direction')
                        actual = self.c.execute(
                            "SELECT q_dirs FROM native_compute_log WHERE ticket=? AND stage='refine'",
                            (ticket,)).fetchone()
                        if not actual or block not in json.loads(actual[0]):
                            detail['reject'] = 'no live use'
                            return None
                        order = edit_radius(self,ticket,meter,detail,P.RATE) if mode in ECONOMIC else 1
                        if not order:
                            detail['reject'] = 'no supported radius'
                            return None
                        if 'theta' in detail:
                            detail['logit'] = float(P.BASE_RAW[0]+4+detail['theta'])
                        word.extend([block]*order)
                    detail.update(seed=digest(root.content()), version=cut)
                    return derive(self, root, ticket, cut, block, word, size if block == 0 else 1,
                                  meter, detail, mode, PHYS_MAX_CONTINUATIONS)

                funded, value, _, _ = self.material.produce_metered_irreversible(
                    'change_use', 'change-use', 0, 0, self.active_rights(cut),
                    int(self.state()[0]['wallet']), tail, budget, WORK_UNITS_PER_CASH,
                    self.charge, execute, detail=detail)
            self.material.mark_committed_burns()
            return value if funded else None

        def certified_rules(self) -> tuple[dict[int, tuple[int, int, int]], dict[int, tuple[int, int, int]]]:
            arm, _ = self.config()
            if arm in ('base', 'old_feedback', 'fixed_8b', 'unified_cut'):
                return {}, {}
            for o in self.continuations('relation_rule'):
                if (o.matches(REL_MODEL, dict(role='relation_rule', generator=REL_MODEL))
                        and o.admits(Stock(0, self.state()[0]['wallet']))):
                    r0 = {int(k): tuple(v) for k, v in o.payload.get('rules', {}).items()}
                    r1 = {int(k): tuple(v) for k, v in o.payload.get('b1_rules', {}).items()}
                    return r0, r1
            return {}, {}

        def _evidence_version_digest(self) -> str:
            row = self.c.execute(
                "SELECT COALESCE(MAX(seq), 0) AS mseq, COUNT(*) AS cnt FROM evidence WHERE status='observed'"
            ).fetchone()
            return f"ev:{int(row['mseq'])}:{int(row['cnt'])}"

        def causal_source_belief(self, current_source: str | None = None, *, cut=None) -> int:
            if cut is None:
                alpha = self.source_alphabet(current_source)
                rows = self.c.execute(
                    'SELECT source FROM ticket WHERE settled_version IS NOT NULL ORDER BY settled_version DESC LIMIT 15'
                ).fetchall()
            else:
                # A delayed replay does not move the observation's context
                # forward in time. Its serial reader saw this prefix only.
                found={r[0] for r in self.c.execute(
                    'SELECT DISTINCT source FROM ticket WHERE settled_version<=?',(cut,))}
                if current_source:
                    found.add(current_source)
                alpha=LEGACY_SOURCES if not found or found.issubset(LEGACY_SOURCES) else tuple(sorted(found))
                if len(alpha)==1:
                    alpha=(*alpha,'_other')
                rows=self.c.execute(
                    'SELECT source FROM ticket WHERE settled_version<=? ORDER BY settled_version DESC LIMIT 15',(cut,)).fetchall()
            s0, s1 = alpha[0], alpha[1]
            srcs = [r['source'] for r in rows]
            if current_source in (s0, s1):
                srcs.append(current_source)
            valid = [s for s in srcs if s in (s0, s1)]
            if not valid:
                return 500
            return int(round(BELIEF_SCALE * sum(1 for s in valid if s == s0) / len(valid)))

        def current_interface_belief(self) -> tuple[np.ndarray, int]:
            arm, _ = self.config()
            if arm == 'fixed_belief_950':
                return np.array([0.05, 0.95], dtype=float), 950
            row = self.c.execute(
                'SELECT posterior_p FROM interface_state ORDER BY step DESC LIMIT 1'
            ).fetchone()
            old = np.array(json.loads(row['posterior_p']), dtype=float) if row else np.array([0.5, 0.5], dtype=float)
            p_next = transport_interface_belief(old)
            b_permille = int(round(BELIEF_SCALE * float(p_next[1])))
            return p_next, b_permille

        # --- Native LC17 Relational Compilation in `refine` & `recover_alpha` ---

        def refine(self, t, q, data, theta, Q):
            """Native `LC17` refine: certified rules directly eliminate matrix products & `slot.op` bytes,
            while recording causal full-byte online prequential losses into `byte_losses`!
            """
            _, carrier = self.config()
            c = self.c.execute('SELECT * FROM chain WHERE id=1').fetchone()
            S = P.read(c['S'], (P.H, P.D, P.D))
            J = P.read(c['J'], (P.H, Q.shape[1], P.D, P.D))
            front = c['front']

            # Preserve the existing settlement-local scoring origin. It is
            # not the issue-frozen first-byte prediction for a delayed ticket.
            # The state projection of a Jet atom is the same affine (A, B).
            score_local = None
            live = self.future()
            # Borrow this transaction's affine factors only until settlement.
            factors=[] if (live and live.get('effect_prefix') and live['stage']=='late'
                           and live['keep'] and live['formation']['choice']=='now') else None
            if factors is not None:
                self._effect_packet=(t,theta,factors)
            if data:
                s_pre = self.state()[1].copy()
                j_dummy = np.zeros((P.H, 0, P.D, P.D))
                base_off = int(q['offset'])
                idx_b = 0

                def score_local(prev_b, b_val, loc_b):
                    nonlocal s_pre, idx_b
                    if factors is not None:
                        factors.append(loc_b[:2])
                    pred_b = P.predict(s_pre, q['source'], prev_b)
                    self.c.execute(
                        'INSERT INTO byte_losses(ticket, source, byte_offset, pos_in_packet, byte_val, loss) '
                        'VALUES(?,?,?,?,?,?)',
                        (t, q['source'], base_off + idx_b, idx_b, int(b_val), float(P.loss(pred_b, int(b_val)))),
                    )
                    s_pre, _, _ = relational_apply_q(s_pre, j_dummy, (loc_b[0], loc_b[1], (), ()))
                    idx_b += 1

                if carrier == 'dense':
                    prev_b = int(q['prev'])
                    for b_val in data:
                        score_local(prev_b, b_val,
                                    relational_local_q(q['source'], prev_b, int(b_val), theta, (), {}, P))
                        prev_b = int(b_val)

            if live and not data:
                self._advance_future(live, t, q, data, theta, theta)
            if carrier == 'dense':
                result = super().refine(t, q, data, theta, Q)
                if live or self.renewal:
                    self._use_state = result[0]
                return result

            active_dirs = (0, 1) if Q.shape[1] == 2 else (1,)
            rules, b1_rules = self.certified_rules()
            from .change_program import packet_binding
            method = packet_binding(self, len(data), rules) if 0 in active_dirs else None
            op, comp_prods, enc_len = relational_compile_packet_for_q(
                q['source'], q['prev'], data, theta, active_dirs, rules, P, b1_rules,
                observe_local=score_local, method=method,
            )
            if method is not None and data:
                self.c.execute(
                    'INSERT INTO native_compute_log(ticket, stage, q_dirs, rule_active, compose_products, apply_products, total_products, slot_bytes) '
                    'VALUES(?,?,?,?,?,?,?,?)',
                    (t, 'method:'+digest(method.content()), pack([0]), 1, 0, 0, 0, 0))
            legacy_work = 2 * len(data)
            app_prods = 0

            slot = self.c.execute('SELECT * FROM slot WHERE ticket=?', (t,)).fetchone()
            assert slot is not None and slot['op'] is None
            seq = slot['seq']
            late = int(self.c.execute('SELECT COUNT(*) FROM slot WHERE seq>? AND op IS NOT NULL', (seq,)).fetchone()[0] > 0)
            self.c.execute('UPDATE slot SET op=? WHERE ticket=?', (encode_rel_op(op), t))
            rows = list(self.c.execute('SELECT * FROM slot ORDER BY seq'))

            if c['compact']:
                merged = []
                for row in rows:
                    row = dict(row)
                    if merged and row['op'] is not None and merged[-1]['op'] is not None:
                        left = merged[-1]
                        assert left['endseq'] + 1 == row['seq']
                        c_op, mp = relational_compose_q(
                            decode_rel_op(left['op'], len(active_dirs), P.H, P.D),
                            decode_rel_op(row['op'], len(active_dirs), P.H, P.D),
                        )
                        comp_prods += mp
                        left['op'] = encode_rel_op(c_op)
                        left['endseq'] = row['endseq']
                        legacy_work += 1
                        self.c.execute(
                            'UPDATE slot SET op=?, endseq=? WHERE seq=?', (left['op'], left['endseq'], left['seq']),
                        )
                        self.c.execute('DELETE FROM slot WHERE seq=?', (row['seq'],))
                    else:
                        merged.append(row)
                rows = merged

            for row in rows:
                if row['op'] is None:
                    break
                assert row['seq'] == front + 1
                S, J, ap = relational_apply_q(S, J, decode_rel_op(row['op'], len(active_dirs), P.H, P.D))
                app_prods += ap
                legacy_work += 1
                front = row['endseq']

            self.c.execute('UPDATE chain SET front=?, S=?, J=? WHERE id=1', (front, P.array(S), P.array(J)))
            self.c.execute('DELETE FROM slot WHERE seq<=?', (front,))
            tail = [row for row in rows if row['seq'] > front]
            for row in tail:
                if row['op'] is not None:
                    S, J, ap = relational_apply_q(S, J, decode_rel_op(row['op'], len(active_dirs), P.H, P.D))
                    app_prods += ap
                    legacy_work += 1

            assert legacy_work <= P.reserve(q['n'])
            size = sum(len(row['op'] or b'') for row in tail)
            self.c.execute(
                'INSERT INTO refine VALUES(?,?,?,?,?,?,?)',
                (t, legacy_work, legacy_work * P.WORK, late, len(tail), front, size),
            )
            rule_used = int(any(d in rules for d in active_dirs))
            self.c.execute(
                'INSERT INTO native_compute_log(ticket, stage, q_dirs, rule_active, compose_products, apply_products, total_products, slot_bytes) '
                'VALUES(?,?,?,?,?,?,?,?)',
                (t, 'refine', pack(list(active_dirs)), rule_used, comp_prods, app_prods, comp_prods + app_prods, enc_len),
            )
            if live or self.renewal:
                self._use_state = S
            return S, J, legacy_work

        def archive_row(self, cut):
            return checkpoint.archive_row(self, cut, U)

        def archive_info(self):
            return checkpoint.archive_info(self, U)

        def fulfill(self, uid, keep=0, crash=None, cut=False, *, first_use=None):
            if self.renewal and first_use is None and not cut and self.policy() == 'checkpoint' and self.medium()[3].shape[1] == 1:
                first_use = 'settled'
            return checkpoint.fulfill(self, uid, keep, crash, cut, U, first_use=first_use)

        def regenerate_checkpoint(self, keep=0, cut=False, *, first_use=None):
            if self.renewal and first_use is None and not cut:
                first_use = 'settled'
            return checkpoint.regenerate(self, keep, cut, U, first_use=first_use)

        def _recover_alpha_from(self, start, front, seed):
            """Native LC17 recovery consumes the already-bound seed in either carrier."""
            _, carrier = self.config()
            if carrier == 'dense':
                return super()._recover_alpha_from(start, front, seed)

            state, alpha = np.zeros(U.SHAPE), np.zeros(U.JSHAPE)
            if start:
                if seed is None or seed['front'] != start:
                    raise ValueError('lost checkpoint during transaction')
                state, alpha = P.read(seed['S'], U.SHAPE), P.read(seed['J'], U.JSHAPE)
            rows = [row_data(x) for x in self.c.execute(
                ROWS + 'ticket.rowid>? AND ticket.rowid<=? ORDER BY ticket.rowid', (start, front),
            )]
            rules, b1_rules = self.certified_rules()
            op = relational_ident_q((0,), rules, P.H, P.D)
            comp_prods = 0
            enc_bytes = 0
            for r_row in rows:
                th = np.array(json.loads(r_row['frozen']['theta']))
                rq = r_row['request']
                pkt_op, cp, eb = relational_compile_packet_for_q(
                    rq['source'], rq['prev'], T.data(r_row), th, (0,), rules, P, b1_rules,
                )
                op, mc = relational_compose_q(op, pkt_op)
                comp_prods += cp + mc
                enc_bytes += eb
            s_out, j_out, app_prods = relational_apply_q(state, alpha, op) if rows else (state, alpha, 0)
            legacy_work = sum(2 * len(T.data(x)) + 1 for x in rows)
            self.c.execute(
                'INSERT INTO native_compute_log(ticket, stage, q_dirs, rule_active, compose_products, apply_products, total_products, slot_bytes) '
                'VALUES(?,?,?,?,?,?,?,?)',
                (f'recover:{start}:{front}', 'recover_alpha', pack([0]), int(0 in rules), comp_prods, app_prods, comp_prods + app_prods, enc_bytes),
            )
            return s_out, j_out, legacy_work

        def commit(self, port, t, crash=None):
            """Commit settled receipt and immediately reconcile any newly recorded burn IDs."""
            self.material.clear_pending_burns()
            self.reconcile_unsettled_burns()
            self._future_admission = None
            self._settlement_choice = None
            self._receipt_settlement = None
            self._receipt_optional = self._receipt_policy = None
            live_reply = port.receipt(t)
            self._reply = json.loads(live_reply['reply']) if live_reply is not None else {}
            try:
                ok = super().commit(port, t, crash=crash)
            except BaseException:
                self.material.clear_pending_burns()
                self.reconcile_unsettled_burns()
                raise
            finally:
                self._use_state = self._reply = self._future_admission = None
                self._settlement_choice = self._receipt_settlement = self._receipt_optional = self._receipt_policy = None
                self._effect_packet = None
                self._receipt_pair = None
            if ok:
                self.material.mark_committed_burns()
                if self.change_policy is not None:
                    self.change_use(t, mode=self.change_policy, budget=128)
            return ok

        # Only callers requesting the local edit-response contract pay for it.
        change_policy = None

        # A receipt can close a decision over an announced set of future uses.
        # Pending work and solved evidence use the existing Material transaction.
        def future(self):
            live = self.continuations('future')
            if not live:
                return None
            o = live[0]
            if (len(live) != 1 or o.key != 'future:active' or
                    not o.matches(UNIFIED_BODY_MODEL, dict(role='future')) or
                    o.last != o.payload['cut'] or o.origin != o.payload['seed']):
                raise ValueError('invalid public continuation')
            return o.payload

        def _publish_future(self, f):
            self.material.publish(Organization(
                'continuation', 'future:active', UNIFIED_BODY_MODEL,
                {'role': {'eq': 'future'}}, 0, f.get('need', 0), f, f['seed'], f['cut'],
            ))

        def open_future(self, ticket, prior=None, *, sources=None, price='1/256', reward=4, reuse='project'):
            """Bind before settling. Project keeps every legal readout. Retain
            stores the entire curve as a reference. Select also prices renewal.
            Grow/Cover decide formation before funding a new witness.
            """
            if reuse not in ('retain', 'cut', 'cold', 'exhaustive', 'never',
                             'project', 'select', 'select_cut', *FORMATION_ALL_MODES, *RENEWAL_MODES):
                raise ValueError('unknown retention contract')
            price, reward = Fraction(price), Fraction(reward)
            if price <= 0 or reward <= 0:
                raise ValueError('nonpositive price or payoff')
            self.c.execute('BEGIN IMMEDIATE')
            try:
                pending = self.c.execute("SELECT id,request FROM ticket WHERE status='pending'").fetchall()
                if len(pending) != 1 or pending[0]['id'] != ticket or self.future():
                    raise ValueError('one pending proposal required')
                q = json.loads(pending[0]['request'])
                cut = int(self.state()[0]['version'])
                dim = self.medium()[3].shape[1]
                if (cut != q['version'] or self.config()[0] != 'unified_full' or not dim
                        or self.c.execute('SELECT count(*) FROM slot').fetchone()[0] != 1):
                    raise ValueError('requires a current, serial, editable body')
                # Reject an invalid last-slot utility before reserving this continuation.
                if reward <= 1 + price*contact_fees(P, dim, N_BLOCK, N_BLOCK)[1]:
                    raise ValueError('completion does not cover the final slot')
                if prior is not None and sources is not None:
                    raise ValueError('use one forecast')
                model = {}
                last = self.c.execute(
                    'SELECT detail FROM future_receipt ORDER BY rowid DESC LIMIT 1'
                ).fetchone()
                seen = json.loads(last[0]) if last else {}
                if prior is None:
                    # V21.35 adaptive_life. Only the last *revealed* goal updates demand.
                    a, b = sources
                    if a == b:
                        raise ValueError('distinct public sources required')
                    goals = [[a, 3*N_BLOCK], [b, 3*N_BLOCK], [a, N_BLOCK], [b, N_BLOCK]]
                    likelihood = np.array([[6,1,2,1], [1,6,1,2], [0,0,5,5]], dtype=float) / 10
                    post = np.ones(3)/3
                    if seen.get('goals') == goals:
                        post = np.array(seen['prior_model'])*likelihood[:, goals.index(seen['goal'])]
                        post /= post.sum()
                    pred = .935*post + .065/3
                    prior = [[*g, max(1,round(float(p)*1000))] for g,p in zip(goals, pred@likelihood)]
                    model.update(goals=goals, prior_model=pred.tolist())
                rows = distribution(prior)
                if reuse in (*FORMATION_ALL_MODES, *RENEWAL_MODES):
                    if self.state()[0]['wallet'] <= P.SAFE:
                        raise ValueError('scope forecast unaffordable')
                    self.charge('future-filter', 1, dict(ticket=ticket, scope=True))
                    model['scope_counts'] = seen.get('scope_counts', {})
                    if reuse in RENEWAL_MODES:
                        model['settled_postuse'] = seen.get('settled_postuse', [])
                        model['explore_spent'] = int(seen.get('explore_spent', 0))
                        model['censor_streaks'] = seen.get('censor_streaks', {})
                        model['origin_use_proposals'] = seen.get('origin_use_proposals', {})
                        model['surv_certs'] = seen.get('surv_certs', {})
                if 'prior_model' in model:
                    if self.state()[0]['wallet'] <= P.SAFE:
                        raise ValueError('forecast unaffordable')
                    self.charge('future-filter', 1, dict(ticket=ticket))
                self._publish_future(dict(**model, role='future', stage='proposal', seed=ticket, cut=cut,
                                          rows=rows, price=str(price), reward=str(reward), reuse=reuse))
                self.c.commit()
            except BaseException:
                self.c.rollback()
                raise

        def issue(self, source, n, crash=None):
            self.reconcile_unsettled_burns()
            f = self.future()
            if self.c.execute("SELECT 1 FROM obligation WHERE status='pending'").fetchone():
                raise ValueError('settle outstanding readout before moving its front')
            if f:
                if (f['stage'] not in ('early', 'late') or [source, n] != f['request']
                        or self.c.execute('SELECT 1 FROM slot').fetchone()
                        or f['cut'] != self.state()[0]['version']):
                    raise ValueError('request outside the public continuation')
            return super().issue(source, n, crash=crash)

        def submit(self, uid, source):
            if self.future() and not self.c.execute('SELECT 1 FROM obligation WHERE id=?', (uid,)).fetchone():
                return 'busy'
            return super().submit(uid, source)

        def _use_key(self, f, src):
            scope = dict(role='use_case', proposal=f['proposal'], direction=f['direction'],
                         source=src)
            return 'use:'+digest(pack(scope)), scope

        def _use_case(self, f, src, span, tickets):
            """A single intervened history with two labelled parameter schedules."""
            key, scope = self._use_key(f, src)
            size=sum(x[1] for x in tickets)
            if f.get('effect_prefix') and f['early']==src:
                size=min(size,span)
            return Organization(
                'continuation', key, UNIFIED_BODY_MODEL,
                {k: {'eq': v} for k, v in scope.items()}, 0, P.SAFE,
                dict(role='use_case', span=span, source=src, offset=f['starts'][src],
                     tickets=tickets, state=f['state'], theta=f['theta'], edit=f['edit'],
                     size=size), f['seed'], f['cut'],
            )

        def _credit_intervention(self, row):
            """Decode one settled credit into its actual two schedules.

            The same physical identity is consumed by historical mask
            construction and by paid serial span projection. A proposed
            edit is not an applied edit. The signed displacement always
            deletes the actual choice; the direction labels the proposal.
            """
            v, reason, raw_before, raw_after, raw_grad, raw_request = row
            request = json.loads(raw_request)
            before = np.asarray(json.loads(raw_before))
            after = np.asarray(json.loads(raw_after))
            if reason == 'edit':
                candidate = after
                applied = 1
            elif reason == 'postgate' and raw_grad is not None:
                if not np.array_equal(before, after):
                    return None
                candidate = np.clip(before-P.RATE*np.clip(
                    np.asarray(json.loads(raw_grad)),-1,1),-P.BOUND,P.BOUND)
                applied = 0
            else:
                return None
            if not np.all(np.isfinite(candidate)) or not np.all(np.isfinite(before)):
                return None
            proposed = candidate-before
            if not np.any(proposed):
                return None
            edit = (int(v), proposed if applied else -proposed,
                    request['source'], prev_class(request['prev']),
                    edit_dir_label(proposed), applied)
            return edit, before, candidate, after

        def _record_edit_observation(self, reader, cut, edit, reader_src, reader_prev,
                                     belief, route, gain, attributed, detail,
                                     *, joint_partner=None, joint_gamma=None):
            """One observation of one actual committed intervention.
            A packet curve and a first-byte contrast are different projections;
            neither creates another independent edit origin.
            """
            v, delta, esrc, epcls, edir, applied = edit
            if not math.isfinite(gain) or not math.isfinite(attributed):
                raise ValueError('nonfinite intervention observation')
            if self.c.execute(
                "SELECT 1 FROM evidence WHERE status='observed' AND edit=? AND reader=? AND edit_applied=?",
                (v,reader,applied)).fetchone():
                return False
            obs=int(self.c.execute(
                "SELECT COALESCE(MAX(obs_index),0) FROM evidence WHERE edit=? AND status='observed'",
                (v,)).fetchone()[0])+1
            value=float(np.clip(attributed/max(float(np.linalg.norm(delta)),0.001),-1,1))
            self.c.execute(
                'INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,'
                'joint_partner,joint_gamma,value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,'
                'belief_permille,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (reader,v,applied,cut,obs,route,'observed',gain,attributed,joint_partner,joint_gamma,value,
                 esrc,epcls,edir,reader_src,prev_class(reader_prev),belief,pack(detail)))
            return True

        def _bind_paid_replay_observations(self, case, marks, meter):
            """Project an already paid serial replay into the common evidence.
            No new replay, no forecast-as-fact, no synthetic credit. A mismatch
            in actual origin, schedule or settlement rejects the whole bridge.
            """
            p=case.payload
            if case.model!=UNIFIED_BODY_MODEL or not marks or meter.remaining_active < 1+len(marks):
                return
            meter.spend(1,'receipt_origin_bind')
            row=self.c.execute(
                'SELECT c.settle_version,c.reason,c.theta_before,c.theta_after,c.grad,t.request '
                'FROM credit c JOIN ticket t ON t.id=c.ticket WHERE c.ticket=?',
                (case.origin,)).fetchone()
            if row is None:
                return
            bound=self._credit_intervention(row)
            if bound is None:
                return
            edit,before,candidate,after=bound
            v,_,source,_,edir,applied=edit
            if (applied!=int(p['edit'])
                    or not np.array_equal(before,np.asarray(p['theta'][0]))
                    or not np.array_equal(candidate,np.asarray(p['theta'][1]))):
                return
            expected=after
            if case.domain.get('proposal',{}).get('eq')!=source or case.domain.get('direction',{}).get('eq')!=edir:
                return
            # Every packet, including an empty contact, belongs to this
            # exact constant-schedule continuation. Never bridge a hole,
            # a changed schedule or a different issue/settlement order.
            for i,(tid,q,settled,gain) in enumerate(marks):
                meter.spend(1,'receipt_schedule_bind')
                frozen=self.c.execute('SELECT theta FROM frozen WHERE ticket=?',(tid,)).fetchone()
                if (frozen is None or int(q['version'])!=v+i or settled!=v+i+1
                        or not np.array_equal(np.array(json.loads(frozen[0])),expected)):
                    return
            exposed=False
            published=[]
            for tid,q,_,gain in marks:
                # The first byte before any intervened transition is not
                # evidence of a parameter revision's effect on state. This
                # is the same causal exposure test as ordinary observation.
                if gain is not None and exposed:
                    if self._record_edit_observation(tid,int(q['version']),edit,q['source'],q['prev'],
                        self.causal_source_belief(q['source'],cut=int(q['version'])),'paid_use',gain,gain,
                        dict(origin_ticket=case.origin,material_digest=digest(case.content()),
                             applied=applied,projection='first_byte',paired=False)):
                        published.append(tid)
                exposed=exposed or gain is not None
            # A reference to the actual paid word, not a new observation
            # or a separate independent sample for each prefix.
            return dict(origin=case.origin, edit=v, applied=applied,
                        source=p['source'], offset=int(p['offset']), span=int(p['span']),
                        readers=[m[0] for m in marks], first_byte_published=published,
                        projection='serial_span', paired=False)

        def _replay_mask_packet(self, tid, q, data, s, theta, applied, meter, factual=None):
            """The single physical changed-packet word for ordinary and active readers.

            Prepay actual byte work before accessing the factual loss vector.
            A multi-mask reader supplies the same factual vector to each
            changed path. Neither the number of views nor a prefix makes
            another independent intervention.
            """
            meter.spend(2*len(data),'paired_byte')
            if factual is None:
                factual=self.c.execute(
                    'SELECT loss FROM byte_losses WHERE ticket=? ORDER BY pos_in_packet LIMIT ?',
                    (tid,len(data))).fetchall()
            shared=getattr(self,'_effect_packet',None)
            if shared and shared[0]==tid and data:
                # A=a(I-bkkᵀ), B=bvkᵀ. Change only the two gates of the
                # actual transition. No second construction of the byte Jet.
                _,_,a,b=relational_factors(q['source'],q['prev'],data[0],shared[1],P)
                _,_,aa,bb=relational_factors(q['source'],q['prev'],data[0],theta,P)
                scale=bb/b
                shift=aa*(1-scale)*np.eye(P.D)
                losses=[]
                prev=q['prev']
                for val,(A,B) in zip(data,shared[2][:len(data)],strict=True):
                    losses.append(float(P.loss(P.predict(s,q['source'],prev),val)))
                    s=s@((aa/a*scale)*A+shift)+scale*B
                    prev=val
            else:
                losses,s=self._packet_losses(q,data,s,theta)
            delta=[(alt-loss) if applied else (loss-alt)
                   for alt,(loss,) in zip(losses,factual,strict=True)]
            return delta,s,factual

        def _packet_losses(self,q,data,s,theta):
            """One already metered mask, shared by reactivation and actual replay."""
            dummy=np.zeros((P.H,0,P.D,P.D))
            losses,prev=[],q['prev']
            for val in data:
                losses.append(float(P.loss(P.predict(s,q['source'],prev),val)))
                loc=relational_local_q(q['source'],prev,val,theta,(),{},P)
                s,_,_=relational_apply_q(s,dummy,loc)
                prev=val
            return losses,s

        def _inquiry_menu(self, meter, detail, fee, q):
            """Read closed trials in this scope, including paid negative results."""
            meter.spend(1,'audit_address')
            past=self.c.execute("""
                SELECT a.seq,a.detail,t.request,h.detail FROM lease a
                JOIN credit r ON r.ticket=json_extract(a.detail,'$.ticket')
                JOIN ticket t ON t.id=r.ticket
                LEFT JOIN lease h ON h.seq=(
                    SELECT l.seq FROM lease l JOIN credit u ON u.ticket=json_extract(l.detail,'$.ticket')
                    WHERE l.kind='post-proof' AND json_extract(l.detail,'$.audit_seq')=a.seq
                      AND json_extract(l.detail,'$.effects_retained')=1
                      AND u.settle_version>r.settle_version AND u.settle_version<=?
                    ORDER BY l.seq LIMIT 1)
                WHERE a.kind='post-proof' AND json_extract(a.detail,'$.role')='read_audit'
                  AND json_extract(a.detail,'$.read_scope')=? AND json_extract(a.detail,'$.span')=?
                  AND json_extract(a.detail,'$.effects_retained')=1
                  AND r.settle_version<=? AND r.settle_version>json_extract(a.detail,'$.origin')
                ORDER BY a.seq DESC LIMIT ?""",
                (detail['cut'],detail['read_scope'],detail['span'],detail['cut'],MAX_EMPIRICAL_SAMPLES))
            history={}
            prior={}
            def features(req,first):
                return (int(req['n']),int(req['prev'])+1,int(256*first>P.EDIT))
            for seq,raw,request,later in past:
                meter.spend(1,'audit_bind')
                d=json.loads(raw)
                if not prior and d.get('audit_program'):
                    prior=d['audit_program']
                    meter.spend(len(prior),'audit_reopen')
                    detail['audit_parent']=seq
                if d.get('action')!='inspect' or d['origin']==detail['origin']:
                    continue
                gain=256*net_edit_policy_gain(str(d['packet_gain']),P.EDIT)
                # An observed failure to reconstruct consumes work with no
                # usable result. Pending/unpriced cases remain censored.
                if later:
                    use=json.loads(later)
                    if use.get('challenge') in ('unpriced','stale'):
                        continue
                    if use.get('challenge')=='no_disagreement':
                        gain=Fraction(0)
                    gain-=Fraction(use.get('rebuild_units',0),WORK_UNITS_PER_CASH)
                history.setdefault(d['origin'],(d['origin'],features(json.loads(request),d['first']),gain))
            return self._price_inquiry(list(history.values()),features(q,detail['first']),
                                       prior,meter,detail,fee)

        def _price_inquiry(self,history,target,prior,meter,detail,fee):
            from .future_use import inquiry_successors
            return inquiry_successors(history,target,prior,meter,detail,price=fee)

        def _audit_abstention(self, t, q, data, theta, state, active, gain, tail):
            """Buy a longer mask only after a declined edit surprises on a later reader."""
            v, delta, src, pc, direction, applied = active
            cut = int(q['version'])
            if (applied or not self.condition_cut or cut < v or len(data)<2
                    or self._settlement_choice is not None):
                return
            alt = theta-delta
            if not np.all(np.isfinite(alt) & (np.abs(alt)<=P.BOUND+1e-12)):
                return
            key = pack((src,pc,direction,q['source']))
            span = min(len(data),N_BLOCK)
            fee = Fraction(2*span,WORK_UNITS_PER_CASH)
            def propose(meter, detail):
                meter.spend(1,'audit_origin')
                row = self.c.execute("""
                    SELECT l.seq FROM lease l JOIN credit c ON c.ticket=json_extract(l.detail,'$.ticket')
                    WHERE c.settle_version=? AND c.reason='postgate' AND l.kind='post-proof'
                      AND json_extract(l.detail,'$.cut')=? AND json_extract(l.detail,'$.read_domain')=?
                      AND json_extract(l.detail,'$.effects_retained')=1
                      AND json_extract(l.detail,'$.action')='direct'
                      AND json_extract(l.detail,'$.incumbent')=0 LIMIT 1""",(v,v-1,key)).fetchone()
                if not row:
                    return ()
                rows = self._method_samples((src,pc,direction),q['source'],cut=cut)
                meter.spend(len(rows),'audit_support')
                # Empirical perfect-sign relaxation over one recurrence of
                # the observed cohort. A prefix need not reveal that sign.
                values = [256*net_edit_policy_gain(str(r[-1]),P.EDIT)
                          for r in rows if r[2]!=v and r[4]=='postgate']
                values.append(256*net_edit_policy_gain(str(gain),P.EDIT))
                upside = sum((max(x,0) for x in values),Fraction())
                option = upside-max(0,sum(values))
                detail.update(origin=v,parent=row[0],span=span,first=gain,
                              option=str(option),price=str(fee),read_scope=key)
                return self._inquiry_menu(meter,detail,fee,q)

            def inspect(name,meter,detail):
                if name=='inspect':
                    curve,_,_=self._replay_mask_packet(t,q,data[:span],state,alt,False,meter)
                    if len(curve)!=span or abs(curve[0]-gain)>1e-9:
                        raise ValueError('audit changed its intervention')
                    detail['packet_gain']=math.fsum(curve)
                return name

            self._renew('read_audit',t,cut,tail,propose,escrow=math.ceil(fee)+2+MAX_EMPIRICAL_SAMPLES,
                        commit_choice=inspect)

        def _paid_joint_packet_projection(self,t,q,data,theta_frozen,states,active,partner,tail):
            """Buy the other three masks of THIS observed packet.

            The paid historical prefix has already yielded the mask states.
            This extension has no permission to re-use them at another
            origin, other interval or schedule. It retains raw prefix
            Shapley/interaction effects, not active-goal forecast scores.
            """
            if not (self.joint_span_exploration and self.renewal and partner is not None
                    and active[-1] and partner[-1] and len(data)>1):
                return None
            v,delta,*_=active
            vp,dp,*_=partner
            if min(int(q['version'])-v,int(q['version'])-vp)<0:
                return None
            thetas=(theta_frozen-delta,theta_frozen-dp,theta_frozen-delta-dp)
            if not all(np.all(np.isfinite(th)) and np.all(np.abs(th)<=P.BOUND+1e-12)
                       for th in thetas):
                return None
            work=1+6*len(data)
            fee=(work+WORK_UNITS_PER_CASH-1)//WORK_UNITS_PER_CASH
            if not Stock(self.active_rights(int(q['version'])),int(self.state()[0]['wallet'])).covers(
                    Step('joint_packet_projection',0,Phase(fee,fee),0,None).pull(tail)):
                return None
            detail=dict(reader=t,edit=v,partner=vp,cut=int(q['version']),
                        source=q['source'],offset=int(q['offset']),span=len(data),
                        projection='joint_packet_prefix',paired=True)
            def emit(meter):
                meter.spend(1,'joint_packet_address')
                curves=[]
                factual=None
                for state,theta in zip(states,thetas,strict=True):
                    curve,_,factual=self._replay_mask_packet(
                        t,q,data,state,theta,True,meter,factual=factual)
                    curves.append(curve)
                prefixes=[]
                for n in sorted({1,len(data),*range(N_BLOCK,len(data)+1,N_BLOCK)}):
                    d1,d2,d12=(math.fsum(curve[:n]) for curve in curves)
                    prefixes.append(dict(span=n,**shapley_four_mask(0,d1,d2,d12)))
                return prefixes
            ok,result,_,paid=self.material.produce_metered_irreversible(
                'joint_packet_projection','post-proof',0,0,self.active_rights(int(q['version'])),
                int(self.state()[0]['wallet']),tail,fee,WORK_UNITS_PER_CASH,
                self.charge,emit,detail=detail)
            return dict(**detail,prefixes=result,fee=paid) if ok else None

        def _use_replay(self, case, meter, current=None, *, return_terminal=False, publish_observations=False, projection_detail=None):
            """Recompute only the changed path. The factual prefix was scored in refine.

            A caller that has paid for this exact path may also read its generated
            terminal state. This is not itself a persistent organization or
            permission to substitute a different intervention. An explicitly
            authorized paid caller may also project causally exposed first
            bytes through the shared actual-credit binder.
            """
            p = case.payload
            s = np.asarray(p['state'])
            theta = np.asarray(p['theta'][1-int(p['edit'])])
            pieces = []
            marks=[]
            bridge=publish_observations and self.renewal and self.common_receipt_evidence
            for tid, size in p['tickets']:
                meter.spend(1, 'suffix_address')
                if current is not None and tid == current[0]:
                    # Paid.commit validated this exact last receipt. Its
                    # settled_version becomes visible only after this hook.
                    _, q, data = current
                    settled=int(q['version'])+1
                else:
                    row = self.c.execute(
                        'SELECT request,reply,settled_version FROM ticket WHERE id=? AND settled_version IS NOT NULL', (tid,)
                    ).fetchone()
                    q, reply = json.loads(row['request']), json.loads(row['reply'])
                    data = bytes.fromhex(reply['data'])
                    settled=int(row['settled_version'])
                if len(data) != size:
                    raise ValueError('changed suffix length')
                factual=None
                if not return_terminal and p['size']<size and len(p['tickets'])==1:
                    if (q['source'],q['offset'],p['size'])!=(p['source'],p['offset'],p['span']):
                        raise ValueError('invalid terminal exposure')
                    data=data[:p['span']]
                if projection_detail is not None and self.common_effect_continuation:
                    shared=getattr(self,'_effect_packet',None)
                    projection_detail.setdefault('effects',[]).append(dict(reader=tid,received=size,
                        used=len(data),live=bool(shared and shared[0]==tid)))
                delta,s,_=self._replay_mask_packet(
                    tid,q,data,s,theta,bool(p['edit']),meter,factual)
                pieces.append((q['source'], q['offset'], delta))
                if bridge:
                    marks.append((tid,q,settled,delta[0] if delta else None))
            curve = score_curve(pieces, p['source'], p['offset'], p['span'])
            if bridge and meter.remaining_active>=1+len(marks):
                # The same paid address/schedule binding is used for the
                # first-byte readout. Historical fixed replay fee stays
                # intact: only unused work in its prepaid final unit is used.
                bound=self._bind_paid_replay_observations(case,marks,meter)
                if bound is not None and projection_detail is not None:
                    projection_detail['intervention']=bound
            return (curve, s) if return_terminal else curve

        def _formation(self, f, menu, best, feasible, known, comparison, pay, affordable_cutoff):
            """Choose *before* acquiring the new witness, with the externally
            feasible menu protected. No current goal or future bytes here."""
            unit = WORK_UNITS_PER_CASH
            reserve = max(p.need for p in feasible)
            room = int(self.state()[0]['wallet']) - reserve
            trace = f['formation'] = dict(choice='skip', room=room, hit=False, fee=0,
                                          reserve=reserve, reason='no-opportunity')
            cover_mode = f['reuse'] in COVER_MODES
            key = 'future:coverage' if cover_mode else 'future:formation'
            self.material.release('continuation', 'future:formation' if cover_mode else 'future:coverage')
            use_rule = f['reuse'] not in ('grow_direct', 'cover_direct')
            # Record every clock in scope_counts (including uneditable and budget
            # skips) so non-selected clocks never create sampling bias.
            prior_hist = dict(f.get('scope_counts', {}))
            alphabet = sorted({pack([s, d]) for s in f['starts'] for d in ('d0_neg', 'd0_pos')})
            uneditable_prior = int(prior_hist.get('uneditable', 0))
            edit_prior_sum = sum(int(prior_hist.get(a, 0)) for a in alphabet)
            total_prior = edit_prior_sum + uneditable_prior
            editable_progs = [p for p in feasible if p.edit]
            editable_any = bool(editable_progs)
            name = pack([f['proposal'], f['direction']])
            next_hist = {a: int(prior_hist.get(a, 0)) for a in alphabet}
            if editable_any:
                next_hist[name] = next_hist.get(name, 0) + 1
                if uneditable_prior:
                    next_hist['uneditable'] = uneditable_prior
            else:
                next_hist['uneditable'] = uneditable_prior + 1
            f['scope_counts'] = next_hist
            prob = Fraction(1 + int(prior_hist.get(name, 0)), len(alphabet) + total_prior)
            edit_prob = Fraction(1 + edit_prior_sum + int(editable_any), 2 + total_prior + 1)

            if not best.suffixes or not editable_any or room <= 1:
                if room <= 1:
                    trace['reason'] = 'budget'
                self.material.release('continuation', key)
                return False
            # Bind only the fixed law and funded menu. The past numerical
            # thresholds, estimates and actions do NOT replace today's inputs.
            peak = max((w+unit-1)//unit for _,_,w in best.suffixes)
            # Reserve planning work before comparing. Release unused cash after
            # settlement. Work, including unsuccessful lookups, is irreversible.
            if cover_mode:
                old_present = any(o.key == key for o in self.continuations('coverage_rule')) if use_rule else False
                overhead = (1 + int(old_present)) if use_rule else 0
            else:
                overhead = 2 if use_rule else 0  # one active rule, at most one birth
            free = room - 1 - overhead
            if free < 1:
                self.material.release('continuation', key)
                trace['reason'] = 'budget'
                return False
            choices = tuple(FORMATION) if free >= MAX_STEP_ESCROW+peak else ('skip','later')
            escrow = min(MAX_STEP_ESCROW, free)
            trace.update(menu=list(choices), peak=peak)

            if not cover_mode:
                ctx = dict(role='formation_rule', menu=list(choices))
                def solve(meter):
                    meter.spend(1, 'proposal_history')
                    trace['frequency'] = str(prob)
                    def quote(bound):
                        values, _ = formation_terms(best, f['rows'], feasible, known, prob,
                                                    Fraction(str(HAZARD)), Fraction(f['price']),
                                                    comparison, unit, meter, bound=bound)
                        return values
                    if use_rule:
                        meter.spend(1, 'formation_lookup')
                        old = next((o for o in self.continuations('formation_rule') if o.key == key), None)
                        trace['resident'] = old is not None
                        if (old is not None and old.matches(FORMATION_MODEL, ctx)
                                and old.admits(Stock(0, reserve)) and f['reuse'] != 'grow_cut'):
                            rule = old.payload
                            bound = 'upper' if rule['winner'] == 'skip' else 'lower'
                            values = quote(bound)
                            if region_accepts(rule, values, meter):
                                return rule['winner'], values, bound, old
                    values = quote('exact')
                    winner = formation_choice(values, choices, meter)
                    if use_rule:
                        meter.spend(len(choices)-1, 'derive_formation_region')
                    return winner, values, 'exact', None

                ok, solution, _, cost = pay('form', solve, reserve, escrow, {})
                trace['fee'] = cost
                rent = int(trace.get('resident', False))
                birth = int(ok and use_rule and solution[3] is None)
                if rent+birth:
                    self.charge('future-rule', rent+birth, dict(ticket=f['seed'], rent=rent, birth=birth))
                trace.update(rule_rent=rent, rule_birth=birth)
                if not ok:
                    self.material.release('continuation', key)
                    trace['reason'] = 'budget'
                    return False
                winner, values, bound, hit = solution
                trace.update(choice=winner, terms=list(map(str, values)), reason=bound, hit=hit is not None)
                if not use_rule:
                    self.material.release('continuation', key)
                elif hit is None:
                    self.material.publish(Organization(
                        'continuation', key, FORMATION_MODEL, {k:{'eq':v} for k,v in ctx.items()},
                        0, P.SAFE, formation_region(winner, choices), f['seed'], f['cut']))
                else:
                    trace['origin'] = hit.origin
            else:
                distinct_goals = len({i for i, _, _ in best.suffixes})
                suffix_count = len(best.suffixes)
                editable_count = len(editable_progs)
                sources_set = sorted({s for s, _, _ in f['rows']})
                check_units = 1 + len(sources_set)
                base_units = 1 + 1 + 3 + 2 * (len(choices) - 1)
                tariff = (P.BASE, P.TRACE, P.EVAL, P.BYTE, P.WORK, P.EDIT, U.LEASE, unit, f['price'], f['reward'])
                dim = self.medium()[3].shape[1]
                shadow = self.medium()[0]['shadow'] is not None
                sig = coverage_signature(
                    tariff, dim, shadow, True, Fraction(f['wide'], 1000), f['rows'], menu
                )
                cov_ctx = dict(role='coverage_rule')
                trace['resident'] = old_present

                def solve_cover(meter):
                    meter.spend(1, 'proposal_history')
                    trace['frequency'] = str(prob)
                    trace['edit_probability'] = str(edit_prob)
                    if use_rule and not meta_check_worthwhile(distinct_goals, editable_count, check_units):
                        trace['meta'] = 'bound_below_check'
                        values, _ = formation_terms(best, f['rows'], feasible, known, prob,
                                                    Fraction(str(HAZARD)), Fraction(f['price']),
                                                    comparison, unit, meter, bound='editable')
                        winner = formation_choice(values, choices, meter)
                        return winner, values, 'editable', None, None
                    old = None
                    if use_rule:
                        meter.spend(1, 'coverage_lookup')
                        old = next((o for o in self.continuations('coverage_rule') if o.key == key), None)
                        trace['resident'] = old is not None
                        if (old is not None and old.matches(COVERAGE_MODEL, cov_ctx)
                                and old.admits(Stock(0, reserve)) and f['reuse'] != 'cover_cut'):
                            verified = verify_coverage_witness(
                                old.payload, menu, f['rows'], f['reserve'], affordable_cutoff, sig, meter
                            )
                            if verified is not None:
                                values, _ = formation_terms(
                                    best, f['rows'], feasible, known, prob,
                                    Fraction(str(HAZARD)), Fraction(f['price']),
                                    comparison, unit, meter, bound='witness', witness=verified
                                )
                                winner = formation_choice(values, choices, meter)
                                trace['meta'] = 'hit'
                                trace['witness_sources'] = {
                                    s: [list(p.action()) for p in ps] for s, ps in verified.items()
                                }
                                return winner, values, 'witness', old, None
                    marginal_compile = len(menu) + len(sources_set) * max(1, editable_count)
                    want_condense = use_rule and meta_should_condense(
                        base_units, suffix_count, distinct_goals, editable_count, 1,
                        check_units, marginal_compile, edit_prob, Fraction(str(HAZARD)), unit,
                    )
                    if want_condense:
                        compiled = compile_coverage_witness(menu, feasible, f['rows'], f['reserve'], sig, meter)
                        w_progs = {
                            src: tuple(menu[idx] for idx in entry['indices'])
                            for src, entry in compiled['sources'].items()
                        }
                        values, _ = formation_terms(
                            best, f['rows'], feasible, known, prob,
                            Fraction(str(HAZARD)), Fraction(f['price']),
                            comparison, unit, meter, bound='witness', witness=w_progs
                        )
                        winner = formation_choice(values, choices, meter)
                        trace['witness_sources'] = {
                            s: [list(p.action()) for p in ps] for s, ps in w_progs.items()
                        }
                        keep_rule = (
                            compiled['all_single'] or meta_should_condense(
                                base_units, suffix_count, distinct_goals, editable_count, compiled['max_k'],
                                check_units, 0, edit_prob, Fraction(str(HAZARD)), unit,
                            )
                        )
                        trace['meta'] = 'compile' if keep_rule else 'incomparable_no_persist'
                        return winner, values, 'witness', None, (compiled if keep_rule else None)
                    trace['meta'] = 'direct' if not use_rule else 'decline_condense'
                    values, _ = formation_terms(best, f['rows'], feasible, known, prob,
                                                Fraction(str(HAZARD)), Fraction(f['price']),
                                                comparison, unit, meter, bound='editable')
                    winner = formation_choice(values, choices, meter)
                    return winner, values, 'editable', None, None

                ok, solution, _, cost = pay('form', solve_cover, reserve, escrow, {})
                trace['fee'] = cost
                rent = int(use_rule and trace.get('resident', False))
                new_rule = solution[4] if ok else None
                birth = int(ok and use_rule and new_rule is not None)
                if rent+birth:
                    self.charge('future-rule', rent+birth, dict(ticket=f['seed'], rent=rent, birth=birth))
                trace.update(rule_rent=rent, rule_birth=birth)
                if not ok:
                    self.material.release('continuation', key)
                    trace['reason'] = 'budget'
                    return False
                winner, values, bound, hit, new_rule = solution
                trace.update(choice=winner, terms=list(map(str, values)), reason=bound, hit=hit is not None)
                if not use_rule:
                    self.material.release('continuation', key)
                elif new_rule is not None:
                    self.material.publish(Organization(
                        'continuation', key, COVERAGE_MODEL, {k:{'eq':v} for k,v in cov_ctx.items()},
                        0, P.SAFE, new_rule, f['seed'], f['cut']))
                elif hit is None:
                    self.material.release('continuation', key)
                if hit is not None:
                    trace['origin'] = hit.origin
            if winner == 'skip':
                return False
            self.charge('future-rent', 1, dict(ticket=f['seed'], formation=winner))
            trace['work_reserve'] = peak if winner == 'now' else 0
            if self.state()[0]['wallet'] < reserve + trace['work_reserve']:
                raise AssertionError('formation consumed a funded continuation')
            return True

        def _sign_program(self, f, p, *, origin, refine, verify_policy=None):
            """Record the signed public conditional program contract on `f['program']`.

            `f['reason']` remains a pure diagnostic tag; execution and `reveal_future`
            rely strictly on this signed contract and live wallet solvency.
            """
            dim = self.medium()[3].shape[1]
            shadow = self.medium()[0]['shadow'] is not None
            wide_frac = Fraction(int(f.get('wide', 0)), 1000)
            floor = int(f.get('reserve', P.SAFE))
            work_reserve = int(f.get('formation', {}).get('work_reserve', 0))
            wallet_at_sign = int(self.state()[0]['wallet'])
            funded = bool(p is not None and int(p.need) + work_reserve <= wallet_at_sign)
            branches = []
            if p is not None:
                # Use the selected paid candidate's own public reply geometry.
                # Legacy manually constructed Programs have no geometry; they
                # use the very same generator, never a second branch law.
                geometry = p.geometry or contact_successor_geometry(
                    f['rows'], p.source, p.width, wide_frac)
                for got, prob, goals in geometry:
                    rows_out = []
                    for row_i, late, _work in goals:
                        if late is not None:
                            # Live medium may have fewer rights/charges than
                            # the conservative candidate quote. Sign the
                            # actual leaf guard, not an invented new outcome.
                            lg, _ = contact_fees(P, dim, late, late, shadow=shadow)
                            rows_out.append([row_i, int(late), floor + int(lg)])
                        else:
                            rows_out.append([row_i, None, None])
                    branches.append([int(got), str(prob), rows_out])
            prog = dict(
                action=list(p.action()) if p is not None else ['', 0, False],
                need=int(p.need) if p is not None else floor,
                cut=int(f['cut']),
                wallet_at_sign=wallet_at_sign,
                work_reserve=work_reserve,
                funded=funded,
                origin=str(origin),
                refine=dict(status=str(refine['status']), fee=int(refine['fee'])),
                branches=branches,
            )
            if verify_policy is not None:
                prog['verify_policy'] = dict(verify_policy)
            record=f.get('formation',{}).get('active_complete')
            if funded and record:
                # A lack of whole-word evidence leaves the funded incumbent
                # in force, not a second right to choose after the edit.
                word=record.get('selected',record['baseline'])
                if word.partition('|')[0]!=record['shape'] or not self._active_execution_matches(record,prog):
                    raise ValueError('active word and signed policy diverged')
                prog['continuation_word']=word
            f['program'] = prog
            return prog

        def inflight_pinned_use_keys(self, cases=None, active_future=None):
            """GOB-8 residency protection: identify `use_case` organizations pinned by unsettled
            tickets, open slots, or active unsettled continuation references."""
            unsettled_tickets = {
                str(r[0]) for r in self.c.execute(
                    "SELECT id FROM ticket WHERE status='pending' "
                    "UNION SELECT ticket FROM slot WHERE op IS NULL"
                ).fetchall()
            }
            f_cur = active_future if active_future is not None else self.future()
            explicit_origins = set((f_cur or {}).get('pinned_origins', ()))
            if f_cur and f_cur.get('stage') not in (None, 'proposal'):
                for x in f_cur.get('checked', ()):
                    explicit_origins.add(x[0])
                for _, ori in f_cur.get('hits', ()):
                    explicit_origins.add(ori)
            org_list = self.continuations('use_case') if cases is None else list(cases)
            pinned_keys = set()
            pinned_origins = set()
            for o in org_list:
                t_refs = {str(tid) for tid, _sz in o.payload.get('tickets', ())}
                if o.origin in explicit_origins or bool(t_refs & unsettled_tickets):
                    pinned_keys.add(o.key)
                    pinned_origins.add(o.origin)
            return pinned_keys, pinned_origins, unsettled_tickets

        def compute_five_role_costs(self, seed_ticket: str) -> dict:
            """Exact disjoint 5-role `(cash, work)` partition across `future-*` leases & burns:
            1. `residency`: `future-rent` + `future-rule(rent)` (work=0)
            2. `invocation`: `future-filter` + `public_menu` + `contract`
            3. `judgment`: `renew_solve` (including `verify_dormant_cert`, `d0_upper_bound`, Bellman)
            4. `recertification`: `verify_partition_guard` + `recertify_branch`
            5. `regeneration`: `future-rule(birth)` + `verify_use` + `form_now`
            """
            roles = {
                k: dict(cash=0, work=0)
                for k in ('residency', 'invocation', 'judgment', 'recertification', 'regeneration')
            }
            burn_rows = self.burn_journal.c.execute(
                "SELECT step_id, step_name, ledger_kind, spent_units, fee "
                "FROM compute_burn WHERE ledger_kind='future-use' "
                "AND json_extract(detail, '$.ticket')=?",
                (str(seed_ticket),),
            ).fetchall()
            step_map = {}
            total_burn_work = 0
            for r in burn_rows:
                sid, sname, _lk, su = str(r['step_id']), str(r['step_name']), r['ledger_kind'], int(r['spent_units'])
                step_map[sid] = sname
                total_burn_work += su
                if sname in ('public_menu', 'contract'):
                    roles['invocation']['work'] += su
                elif sname == 'renew_solve':
                    roles['judgment']['work'] += su
                elif sname in ('verify_partition_guard', 'recertify_branch'):
                    roles['recertification']['work'] += su
                else:
                    roles['regeneration']['work'] += su

            lease_rows = self.c.execute(
                "SELECT kind, fee, detail FROM lease "
                "WHERE kind IN ('future-rent', 'future-rule', 'future-filter', 'future-use') "
                "AND json_extract(detail, '$.ticket')=?",
                (str(seed_ticket),),
            ).fetchall()
            total_lease_cash = 0
            for lr in lease_rows:
                k, fee = str(lr['kind']), int(lr['fee'])
                det = json.loads(lr['detail']) if lr['detail'] else {}
                total_lease_cash += fee
                if k == 'future-rent':
                    roles['residency']['cash'] += fee
                elif k == 'future-rule':
                    r_fee = int(det.get('rent', 0))
                    b_fee = int(det.get('birth', 0))
                    rem = fee - (r_fee + b_fee)
                    roles['residency']['cash'] += r_fee + max(0, rem)
                    roles['regeneration']['cash'] += b_fee
                elif k == 'future-filter':
                    roles['invocation']['cash'] += fee
                elif k == 'future-use':
                    sid = str(det.get('step_id', ''))
                    sname = step_map.get(sid, str(det.get('step_name', '')))
                    if sname in ('public_menu', 'contract'):
                        roles['invocation']['cash'] += fee
                    elif sname == 'renew_solve':
                        roles['judgment']['cash'] += fee
                    elif sname in ('verify_partition_guard', 'recertify_branch'):
                        roles['recertification']['cash'] += fee
                    else:
                        roles['regeneration']['cash'] += fee
            assert sum(v['cash'] for v in roles.values()) == total_lease_cash, (roles, total_lease_cash)
            assert sum(v['work'] for v in roles.values()) == total_burn_work, (roles, total_burn_work)
            return dict(
                roles=roles,
                total_cash=total_lease_cash,
                total_work=total_burn_work,
            )

        def _active_word_shape(self,plan):
            # V21.9: the entire paid conditional policy is the word,
            # including its verification schedule and fallback branches.
            if plan.get('branch_policy',{}).get('mode') not in ('deterministic','verified_branches'):
                return None
            m=plan['method']
            p=plan['chosen_program']
            # Exact product identities and all funded branch guards, not
            # a role label or an independently predicted method reward.
            return digest(pack(dict(action=list(p.action()),need=int(p.need),
                form=plan['form_choice'],kept=[digest(o.content()) for o in plan['kept_orgs']],
                released=[digest(o.content()) for o in plan['released_orgs']],
                method=[m['action'],int(m['rent']),int(m['birth']),int(m['cash_outlay']),
                        None if m['keep_org'] is None else digest(m['keep_org'].content()),
                        m['new_payload']],
                work=plan['work_by_idx'],branch=plan['branch_policy'],
                verify=plan['verify_sources'],avail=plan['avail_idx'],branches=plan['branch_actions'],
                survival=plan['new_surv_certs'])))

        def _receipt_prefixes(self, f, q, offers, menu, meter, wallet):
            """Lift ordinary evidence into complete, already funded contact trees.

            A historical edit can propose a term, never supply the value
            of an active task. Keep verification branches intact.
            """
            cut=int(q['version'])
            cell=(q['source'],prev_class(q['prev']),f['direction'])
            meter.spend(1,'receipt_policy_address')
            belief=self.causal_source_belief(q['source'],cut=cut)
            settlement=self._receipt_settlement[1]
            stock=Stock(self.active_rights(cut),settlement.post_refund_cash(wallet))
            policies=self._policy_artifacts(cell,belief,stock)
            terms={}
            for org,_ in policies['valid']:
                meter.spend(1,'receipt_policy_bind')
                edit=org.payload.get('action','skip')!='skip'
                terms.setdefault(edit,dict(policy=digest(org.content())))
            for src in sorted({s for s,_,_ in f['rows']}):
                if len(terms)==2:
                    break
                meter.spend(1,'receipt_history_address')
                for row in self._settled_edit_samples(cell,src,cut=cut):
                    meter.spend(1,'receipt_history_bind')
                    terms.setdefault(row[4]=='edit',dict(origin=int(row[2]),reader=row[1]))
                    if len(terms)==2:
                        break
            if not terms:
                return
            for plan in offers:
                if plan['branch_policy']['mode']!='deterministic' or plan['verify_sources']:
                    continue
                for index in plan['avail_idx']:
                    meter.spend(1,'receipt_prefix_bind')
                    p=menu[index]
                    if p.edit in terms and p!=plan['chosen_program']:
                        candidate=receipt_program_at(plan,menu,index)
                        candidate['receipt_origin']=terms[p.edit]
                        yield candidate

        def _receipt_arm_parent(self,seed,word,theta,state,meter):
            meter.spend(1,'paired_arm_address')
            row=self.c.execute("""SELECT l.seq,
                json_extract(l.detail,'$.closed_word_evidence.paired_projection.arm.theta'),
                CASE WHEN json_extract(l.detail,'$.closed_word_evidence.paired_projection.arm.theta')=?
                     THEN json_extract(l.detail,'$.closed_word_evidence.paired_projection.arm') END AS payload
                FROM lease l JOIN future_receipt f ON f.seed=json_extract(l.detail,'$.ticket')
                WHERE l.kind='future-use' AND l.fee>0
                AND json_extract(l.detail,'$.step')='renew_solve'
                AND COALESCE(json_extract(l.detail,'$.aborted'),0)=0
                AND COALESCE(json_extract(l.detail,'$.burn_reconciled'),0)=0
                AND json_extract(f.detail,'$.formation.active_complete.postuse.status')='confirmed'
                AND json_extract(f.detail,'$.edit')=1
                AND json_extract(l.detail,'$.closed_word_evidence.paired_projection.arm.word')=?
                AND f.seed<>? ORDER BY payload IS NULL,l.seq DESC LIMIT 1""",(theta,word,seed)).fetchone()
            if row is None:
                return None,None
            meter.spend(1,'paired_arm_bind')
            if row[1]!=theta:
                return None,dict(parent=int(row[0]),reason='changed_schedule')
            arm=json.loads(row[2])
            delta=state-np.asarray(arm['state'])
            center=arm['loss']+float(np.sum(delta*np.asarray(arm['slope'])))
            width=arm['curvature']*float(np.sum(delta**2))
            eps=1e-10*(1+abs(center)+width)
            return (int(row[0]),center-eps,center+width+eps),None

        def _receipt_arm(self,state,theta,packets,meter,*,tape=None):
            total=[]
            for q,data in packets:
                meter.spend(2*len(data),'paired_successor_projection')
                if tape is None:
                    losses,state=self._packet_losses(q,data,state,theta)
                    total.extend(losses)
                    continue
                prev=q['prev']
                for val in data:
                    pred=P.predict(state,q['source'],prev)
                    total.append(float(P.loss(pred,val)))
                    A,B,_,_=relational_local_q(q['source'],prev,val,theta,(),{},P)
                    tape.append((q['source'],prev,val,pred,A))
                    state=state@A+B
                    prev=val
            return total,state

        def _receipt_words(self,generators,samples,meter,audit,*,owners=None,
                           price=Fraction(1,256),**kw):
            """Reprice the same edit under a single already closed workload.

            The conditional level still describes historical spending. Only
            a pair with identical non-edit commitments gets a new contrast.
            No historical operating expense is attributed to this edit.
            """
            words,meta=matched_native_words(generators,samples,price=price,**kw)
            if not meta:
                return words,meta
            meta['basis']='historical_workload'
            pair=getattr(self,'_receipt_pair',None)
            if not (self.common_paired_postuse and pair and self._use_state is not None
                    and self._receipt_settlement and self._receipt_settlement[0]==pair[0]
                    and self._receipt_settlement[1].editable
                    and audit.get('projector')=='closed_consumers_v2'):
                return words,meta
            # Quotient by the unchanged obligations, never just by action name.
            # Branch policies and method formation are not free edit variants.
            families={}
            for w in words:
                if owners is None:
                    main,sep,producer=w.name.partition('|')
                    parts=main.split(':')
                    if not sep or len(parts)<2 or parts[-2] not in ('apply','skip'):
                        continue
                    edit=parts[-2]=='apply'
                    key=(*parts[:-2],parts[-1],producer)
                else:
                    p=owners[w.name]
                    if (p['reason']!='direct_receipt' or p['method']['action']!='direct'
                            or p['form_choice']!='skip' or p['verify_sources']
                            or p['branch_policy']['mode']!='deterministic'
                            or len(p['avail_idx'])!=1):
                        continue
                    program=p['chosen_program']
                    edit=bool(program.edit)
                    key=(program.source,program.width,w.name.partition('|')[2],
                         tuple(digest(x.content()) for x in p['kept_orgs']),
                         tuple(digest(x.content()) for x in p['released_orgs']))
                families.setdefault(key,{}).setdefault(edit,[]).append(w.name)
            twins=[(arms[False][0],arms[True][0]) for arms in families.values()
                   if len(arms.get(False,()))==len(arms.get(True,()))==1]
            if not twins:
                return words,meta
            # Equal workload hashes certify the exact same successor sequence.
            # One address is enough however many pairs/parents share it.
            old=max(i for ids in meta['origins'].values() for i in ids)
            if not any(r['origin']==old and r['workload']==meta['workload']
                       and r['horizon']>1 for r in audit.get('receipts',())):
                return words,meta
            reserve=sum(2+len(w.steps) for w in words)
            offset=int(owners is not None)
            horizon=next(r['horizon'] for r in audit['receipts'] if r['origin']==old)
            count=horizon-offset
            if meter.remaining_active<reserve+count:
                meta['paired_unavailable']='address_budget'
                return words,meta
            meter.spend(count,'paired_successor_address')
            rows=self.c.execute("""SELECT settled_version,request,reply FROM ticket
                WHERE settled_version>? AND settled_version<=? ORDER BY settled_version""",
                (old+offset,old+horizon)).fetchall()
            if len(rows)!=count:
                return words,meta
            packets=[]
            for index,(version,raw,reply) in enumerate(rows,old+offset+1):
                q=json.loads(raw)
                data=bytes.fromhex(json.loads(reply)['data'])
                if (version!=index or int(q['version'])!=index-1 or not data
                        or len(data)>int(q['n'])):
                    return words,meta
                packets.append((q,data))
            q,data=packets[0]
            n=len(data)
            if owners is not None:
                def matches(name):
                    action=owners[name]['chosen_program']
                    return not action.width or (action.source,action.width)==(q['source'],q['n'])
                twins=[(a,b) for a,b in twins if matches(a)]
                if not twins:
                    return words,meta
            fee=int(self._receipt_settlement[1].edit_fee)
            size=sum(len(d) for _,d in packets)
            full=4*size+len(twins)
            if meter.remaining_active<reserve+full:
                meta['paired_unavailable']='replay_budget'
                return words,meta
            start=meter.by_op.get('paired_successor_projection',0)
            theta=[digest(P.array(x).hex()) for x in pair[1:]]
            transport=(owners is not None and len(words)==2 and len(twins)==1
                       and self.common_paired_arm_transport)
            parent,reopened=None,None
            word=None
            if transport and meter.remaining_active>=reserve+full+2:
                word=digest(pack([(r['source'],r['prev'],r['n'],d.hex()) for r,d in packets]))
                parent,reopened=self._receipt_arm_parent(pair[0],word,theta[0],self._use_state,meter)
            # The first receipt is recomputed for both arms, even on reuse.
            # Its exact loss and scores remain independently confirmable.
            meter.spend(len(twins),'paired_successor_projection')
            a,hold_state=self._receipt_arm(self._use_state,pair[1],packets[:1],meter)
            tape=[] if word and not parent and meter.remaining_active>=reserve+2*(size-n)+2*size+size else None
            edited,_=self._receipt_arm(self._use_state,pair[2],packets,meter,tape=tape)
            b=edited[:n]
            scores=prefix_scores([x-y for x,y in zip(a,b,strict=True)]) if n in (N_BLOCK,2*N_BLOCK,3*N_BLOCK) else []
            edit_loss=math.fsum(edited)
            bounds=None
            if parent:
                seq,lower,upper=parent
                lo,hi=(Fraction(str(x-edit_loss))/price-fee for x in (lower,upper))
                if lo>0 or hi<0:
                    bounds=dict(parent=seq,net=[str(lo),str(hi)])
                else:
                    reopened=dict(parent=seq,reason='interval_overlap')
            if bounds:
                # This family has exactly two competitors. Use the end of
                # the certified interval closest to indifference.
                gain=(lo+fee)*price if lo>0 else (hi+fee)*price
            else:
                tail,_=self._receipt_arm(hold_state,pair[1],packets[1:],meter)
                gain=Fraction(str(math.fsum(x-y for x,y in zip(a+tail,edited,strict=True))))
            work=meter.by_op['paired_successor_projection']-start
            proof=dict(seed=pair[0],origin=old,source=q['source'],span=n,
                       packet=digest(pack([q['source'],q['prev'],data.hex()])),
                       start=digest(P.array(self._use_state).hex()),theta=theta,
                       losses=[math.fsum(a),math.fsum(b)],scores=scores,work=work+count,
                       horizon=count,workload=meta['workload'],twins=twins,price=str(price),edit_fee=fee)
            if bounds:
                proof['transport']=bounds
            else:
                if reopened:
                    proof['reopened']=reopened
                proof['frozen_gain']=str(gain)
                if tape is not None and gain/price>fee:
                    meter.spend(size,'paired_arm_pullback')
                    slope=np.zeros_like(self._use_state)
                    for src,prev,val,pred,A in reversed(tape):
                        local=(2/P.H)*(pred-P.bits(val))[None,:,None]*P.key(src,prev)[:,None,:]
                        slope=local+slope@np.swapaxes(A,-1,-2)
                    alpha=1/(1+math.exp(-float(P.BASE_RAW[0]+4+pair[2][0])))
                    curvature=math.fsum(alpha**(2*j) for j in range(size))/(2*P.H)
                    proof['arm']=dict(word=word,theta=theta[1],state=self._use_state.tolist(),
                                      loss=edit_loss,slope=slope.tolist(),curvature=curvature)
            audit['paired_projection']=proof
            meta.update(basis='paired_transport_bound' if bounds else 'paired_frozen_suffix',
                        paired=dict(key=digest(pack(proof)),origin=old,net=str(gain/price-fee),twins=twins))
            return paired_native_residual(words,[(a,b,gain,fee) for a,b in twins],price),meta

        def _reader_menu(self,f,q,menu,meter,detail):
            """A settled reader supplies a scenario, not a transferable score.

            Rebind its first block to today's state, cursor and legal edit.
            Only public programs exposing that source first can use the
            projection. No goal, later byte or past expense enters the prior.
            """
            from dataclasses import replace
            pair=self._receipt_pair
            if (not pair or pair[0]!=f['seed'] or not self._receipt_settlement
                    or self._receipt_settlement[0]!=f['seed'] or not self._receipt_settlement[1].editable):
                return {}
            cell=(q['source'],prev_class(q['prev']),f['direction'])
            proposals={}
            for i,(src,n,_) in enumerate(f['rows']):
                if n!=N_BLOCK:
                    continue
                meter.spend(1,'receipt_history_address')
                parents=self._settled_edit_samples(cell,src,cut=q['version'])
                if not parents:
                    continue
                meter.spend(2,'receipt_history_bind')
                ev,reader,edit,origin,*_=parents[0]
                row=self.c.execute("""SELECT request,reply,settled_version FROM ticket
                    WHERE id=? AND settled_version<=?""",(reader,q['version'])).fetchone()
                if not row or not edit<row[2]:
                    continue
                req=json.loads(row[0])
                block=bytes.fromhex(json.loads(row[1])['data'])[:n]
                if (req['id']!=reader or req['source']!=src or len(block)!=n
                        or not edit<=req['version']<row[2]):
                    continue
                key=digest(pack([cell,src,n,f['price']]))
                meter.spend(1,'contact_schedule')
                prior=self.c.execute("""SELECT seed,json_extract(detail,'$.formation.active_complete.contact')
                    FROM future_receipt WHERE json_extract(detail,'$.formation.active_complete.contact.key')=?
                    ORDER BY rowid DESC LIMIT 1""",(key,)).fetchone()
                last=json.loads(prior[1]) if prior else {}
                issue=dict(key=key,origin=origin,reader=reader,edit=int(edit),evidence=int(ev),
                           source=src,span=n,index=i,prior=prior[0] if prior else None)
                proposals[src]=issue
                if last.get('check')=='refuted' and last.get('reader_origin')==reader:
                    issue['status']='withdrawn'
                    continue
                meter.spend(1,'contact_cursor')
                cur=self.c.execute('SELECT prev FROM cursor WHERE source=?',(src,)).fetchone()
                current=dict(source=src,prev=cur[0] if cur else -1)
                losses=[math.fsum(self._receipt_arm(self._use_state,x,[(current,block)],meter)[0])
                        for x in pair[1:]]
                score=signed_score(losses[0]-losses[1])
                issue.update(status='reopen' if last.get('check')=='refuted' else 'projected',
                             score=str(score),prev=current['prev'])
            detail['reader_terms']=list(proposals.values())
            for j,p in enumerate(menu):
                effects=tuple((d['index'],Fraction(d['score'])) for src,d in proposals.items()
                        if 'score' in d and p.edit and p.width and p.source==src
                        and p.effects[d['index']])
                if effects:
                    meter.spend(1,'reader_effect')
                    menu[j]=replace(p,exposure_prior=effects)
            return proposals

        def _audit_contact_forecast(self,f,q,plan,menu,meter):
            """Rebind two old early replies to today's funded edit pair.

            Address by the public contact, before reveal. Never filter on goal,
            completion, historical edit or loss. A prediction is not a closed
            word: only the next, previously unseen reply can test its sign.
            """
            rec=plan.get('active_complete') or {}
            p=plan['chosen_program']
            pair=self._receipt_pair
            if (rec.get('status')!='unresolved' or not p.width or plan['verify_sources']
                    or rec['conditional'] or not pair or pair[0]!=f['seed']
                    or not self._receipt_settlement[1].editable):
                return
            meter.spend(1,'contact_address')
            key=digest(pack([p.source,p.width,f['rows'],f['price'],f['reward'],f['reuse']]))
            probe=rec['contact']=dict(key=key,incumbent=bool(p.edit),status='cold')
            rows=self.c.execute("""SELECT f.seed,t.id,t.settled_version,
                    json_extract(f.detail,'$.early_bytes'),json_extract(f.detail,'$.formation.active_complete.contact')
                FROM future_receipt f JOIN credit c ON c.ticket=f.seed
                JOIN ticket t ON t.id=json_extract(f.detail,'$.tickets[0][0]')
                WHERE json_extract(f.detail,'$.formation.active_complete.contact.key')=?
                  AND t.settled_version=c.settle_version+1 AND t.settled_version<=?
                ORDER BY t.settled_version DESC LIMIT 2""",(key,q['version'])).fetchall()
            if len(rows)<2:
                return
            meter.spend(len(plan['avail_idx']),'contact_program_bind')
            indices={bool(menu[i].edit):i for i in plan['avail_idx']
                     if menu[i].geometry==p.geometry and (menu[i].source,menu[i].width)==(p.source,p.width)
                     and plan['work_by_idx'][str(i)]==plan['work_reserve']}
            if len(indices)!=2:
                probe['status']='no_twin'
                return
            if self.price_contact_forecast:
                # A historical perfect-information opportunity, not a bound
                # on unseen bytes. Expire it with the two addressed contacts.
                meter.spend(len(rows),'contact_price')
                opportunities=[]
                for seed,_,_,_,raw in rows:
                    sample=json.loads(raw)
                    if 'actual' in sample:
                        delta=Fraction(sample['actual'])*(-1 if sample['incumbent'] else 1)
                        opportunities.append([seed,str(max(0,delta))])
                units=1+sum(2+4*r[3] for r in rows)
                unit=WORK_UNITS_PER_CASH
                quote=math.ceil((meter.spent+units)/unit)-math.ceil(meter.spent/unit)
                probe.update(quote=quote,opportunities=opportunities)
                if opportunities and max(Fraction(v) for _,v in opportunities)<=quote:
                    probe['status']='declined'
                    return
            meter.spend(1,'contact_cursor')
            cursor=self.c.execute('SELECT prev FROM cursor WHERE source=?',(p.source,)).fetchone()
            current=dict(source=p.source,prev=cursor[0] if cursor else -1)
            settlement=self._receipt_settlement[1]
            price=Fraction(f['price'])
            nets=[]
            parents=[]
            for seed,tid,version,span,_ in rows:
                meter.spend(2,'contact_receipt_bind')
                raw,request,reply=self.c.execute('''SELECT f.detail,t.request,t.reply
                    FROM future_receipt f JOIN ticket t ON t.id=? WHERE f.seed=?''',(tid,seed)).fetchone()
                old=json.loads(raw)
                signed=old['program']
                record=old['formation']['active_complete']
                r=json.loads(request)
                data=bytes.fromhex(json.loads(reply)['data'])
                if (not signed['funded'] or not self._active_execution_matches(record,signed)
                        or signed['action'][:2]!=[p.source,p.width] or not record.get('actual_word')
                        or [r['source'],r['n']]!=[p.source,p.width] or r['version']!=version-1
                        or not data or len(data)>p.width or span!=len(data)):
                    probe['status']='unbound'
                    return
                if not parents:
                    prior=record['contact']
                parents.append([seed,tid,version])
                losses=[math.fsum(self._receipt_arm(self._use_state,x,[(current,data)],meter)[0])
                        for x in pair[1:]]
                nets.append(Fraction(str(losses[0]-losses[1]))/price-settlement.edit_fee)
            probe.update(parents=parents,net=list(map(str,nets)),status='disagree')
            if min(nets)<=0<=max(nets):
                return
            edit=min(nets)>0
            probe.update(prediction=edit,status='calibrate',prev=current['prev'],
                         start=digest(P.array(self._use_state).hex()),fee=settlement.edit_fee,
                         theta=[digest(P.array(x).hex()) for x in pair[1:]])
            if prior.get('check')=='refuted':
                probe['status']='reopen'
            if prior.get('check')!='confirmed' or prior['prediction']!=edit:
                return
            # Historical two-reply comparison is diagnostic only. Even two
            # confirmations do not confer the right to rewrite a chosen word.
            probe.update(status='shadow',validation=parents[0][0])

        def _check_contact(self,f,t,q,data,theta):
            rec=f.get('formation',{}).get('active_complete') or {}
            probe=rec.get('contact') or {}
            if 'prediction' not in probe or not data:
                return
            def check(meter):
                meter.spend(3,'contact_schedule')
                row=self.c.execute('''SELECT c.settle_version,c.reason,c.theta_before,c.theta_after,
                    c.grad,t.request FROM credit c JOIN ticket t ON t.id=c.ticket WHERE c.ticket=?''',
                    (f['seed'],)).fetchone()
                bound=self._credit_intervention(row) if row else None
                if not bound:
                    return
                edit,before,proposal,after=bound
                state=self.state()[1]
                if (edit[0]!=q['version'] or edit[-1]!=int(f['edit']) or not np.array_equal(theta,after)
                        or not rec.get('actual_word') or q['prev']!=probe['prev']
                        or probe['start']!=digest(P.array(state).hex())
                        or probe['theta']!=[digest(P.array(x).hex()) for x in (before,proposal)]):
                    return
                meter.spend(1,'contact_factual')
                actual=self.c.execute('SELECT byte_val,loss FROM byte_losses WHERE ticket=? ORDER BY pos_in_packet',
                                      (t,)).fetchall()
                if bytes(x[0] for x in actual)!=data:
                    return
                rival=before if f['edit'] else proposal
                n=probe.get('span',len(data))
                if n>len(data) or probe.get('source',q['source'])!=q['source']:
                    return
                other,_=self._receipt_arm(state,rival,[(q,data[:n])],meter)
                delta=math.fsum(x[1] for x in actual[:n])-math.fsum(other)
                if 'span' in probe:
                    delta=signed_score(delta)
                return Fraction(str(-delta if f['edit'] else delta))/Fraction(f['price'])-probe['fee']
            ok,net,_,fee=self.material.produce_metered_irreversible(
                'contact_check','future-use',0,0,0,int(self.state()[0]['wallet']),
                Stock(0,max(P.SAFE,int(f['reserve']))),math.ceil((4+2*len(data))/WORK_UNITS_PER_CASH),
                WORK_UNITS_PER_CASH,self.charge,check,detail=dict(ticket=f['seed'],reader=t))
            probe.update(reader=t,check_fee=fee,check='unresolved')
            if ok and net is not None:
                probe.update(actual=str(net),check='confirmed' if net and (net>0)==probe['prediction'] else 'refuted')

        def _active_context(self,f,q):
            optional=self._receipt_optional
            return pack(dict(source=q['source'],prev=q['prev'],n=q['n'],
                packet=optional[2].hex(),direction=f['direction'],rows=f['rows'],
                wide=f['wide'],price=f['price'],reward=f['reward'],reuse=f['reuse'],
                floor=int(optional[5].cash)))

        def _active_comparison_work(self,f,q,meter):
            """Price a cold comparison only when two distinct actual words recur.

            This is a necessary address test. The incumbent, legality,
            consumer alignment and closed outcomes still need actual binding.
            """
            cut=int(q['version'])
            if (not self.common_receipt_frontier or not self.common_active_complete_words
                    or not self.common_optional_words or not self.common_material_admission
                    or self._receipt_optional is None or cut<=U.LEASE+4
                    or not meter.remaining_active):
                return 0
            meter.spend(1,'active_support_address')
            pairs=self.c.execute("""SELECT json_extract(f.detail,'$.formation.active_complete.actual_word') word
                FROM future_receipt f JOIN credit c ON c.ticket=f.seed
                WHERE json_extract(f.detail,'$.formation.active_complete.context')=?
                  AND json_extract(f.detail,'$.complete')=1
                  AND c.settle_version-1+? < ?
                GROUP BY word HAVING word IS NOT NULL AND COUNT(DISTINCT c.settle_version)>=2
                LIMIT 2""",(self._active_context(f,q),int(U.LEASE),cut)).fetchall()
            # History address, four receipt/producer binds, one active
            # consumer per interval, and two terminal pulls + visits.
            if len(pairs)!=2:
                return 0
            # One shared replay of the already observed public workload.
            # Protect the incumbent first. A quote does not authorize new
            # grants. A longer workload must still fit the actual meter.
            work=1+4*(U.LEASE+7)+8
            if self.common_paired_postuse:
                work+=(U.LEASE-1)*(1+4*int(q['n']))+1
                if self.common_paired_arm_transport:
                    work+=(U.LEASE-1)*int(q['n'])+2
            return work

        def _active_complete_support(self,context,names,cut,meter,*,incumbent=None,audit=None):
            """Actual closed active intervals, beginning BEFORE seed costs.

            The same closed-task projector checks completed goals and
            exact byte/readout quality. No additive relation value, no
            marginal method forecast, no duplicate current fee.
            """
            horizon=int(U.LEASE)
            # Two independent origins per side. Each terminal word has
            # one guard and at most one producer step, one pull and one
            # folded visit. Reserve the solver before reading any loss.
            if meter.remaining_active<1+4*(horizon+6)+8:
                return []
            meter.spend(1,'active_word_history')
            rows=self.c.execute("""SELECT c.settle_version-1,f.detail FROM future_receipt f
                    JOIN credit c ON c.ticket=f.seed
                    WHERE json_extract(f.detail,'$.formation.active_complete.context')=?
                      AND json_extract(f.detail,'$.formation.active_complete.actual_word') IS NOT NULL
                      AND c.settle_version-1+? < ?
                    ORDER BY c.settle_version DESC LIMIT ?""",
                    (context,horizon,cut,MAX_EMPIRICAL_SAMPLES*len(names))).fetchall()
            groups={}
            for origin,raw in rows:
                if meter.remaining_active<2:
                    return []
                meter.spend(1,'active_word_bind')
                f=json.loads(raw)
                record=f['formation']['active_complete']
                name=record['actual_word']
                if not f.get('complete') or name not in names:
                    continue
                signed=f['program']
                if (not signed['funded'] or not self._active_execution_matches(record,signed)
                        or record['actual_action']!=signed['action']
                        or name.split('|')[0]!=record['shape']):
                    continue
                meter.spend(1,'active_producer_bind')
                producer,fee=self._actual_producers(f['seed'])
                if name==record['shape']+'|'+producer and fee==record['actual_fee']:
                    # This interval starts BEFORE the seed. The producer's
                    # actual fee is already in the ledger difference.
                    groups.setdefault(name,[]).append((int(origin),0))
            supported=sum(len({i for i,_ in rows})>=2 for rows in groups.values())
            return self._closed_word_evidence(groups,names,horizon,cut-1,meter,
                                               allowance=4*supported,incumbent=incumbent,audit=audit)

        def _active_complete_choice(self,f,q,plan,offers,meter,wallet,slots,completion_credit,*,menu,population_projection=None):
            optional=getattr(self,'_receipt_optional',None)
            if not (self.common_active_complete_words and self.common_optional_words
                    and self.common_receipt_optional_tail and optional is not None
                    and optional[0]==f['seed'] and slots is not None):
                return plan
            shape=self._active_word_shape(plan)
            if shape is None:
                return plan
            # A shared public contract, not the identity of the old ticket.
            context=self._active_context(f,q)
            generators={}
            owners={}
            plans={}
            room={}
            terms=[]
            stock=Stock(0,int(wallet))
            for candidate in [plan]+list(offers):
                key=self._active_word_shape(candidate)
                if key is None or key in plans:
                    continue
                demand=native_active_population(candidate,completion_credit)
                plans[key]=candidate
                room[key]=slots-demand['needed']
                if population_projection is not None:
                    # Use the same actual Material.word which a winner
                    # will emit. No optimistic capacity from a role count.
                    effect=population_projection(candidate)
                    room[key]=effect[3]['producer_room']
                terms.append(NativeAction(key,(Step('active_plan_guard',0,
                                       Phase(int(candidate['plan_need']),0),0,None),)))
            relation = self._relation_producer_eligible(optional[2])
            policy=False
            if self.common_receipt_frontier and self._policy_producer_eligible() and meter.remaining_active:
                meter.spend(1,'receipt_policy_support')
                policy=self.c.execute(
                    "SELECT 1 FROM evidence WHERE status='observed' AND cut<=? LIMIT 1",
                    (int(q['version']),)).fetchone() is not None
            quotes=native_producer_quotes(policy_fee=8 if policy else None,
                                         relation_fee=MAX_STEP_ESCROW if relation else None)
            # The very same dependent producer factor as ordinary birth.
            # Different prefixes can leave different physical slot rights.
            def producer(prefix):
                return native_producer_terms(quotes,room[prefix[0].name])
            for word in native_word_space((terms,producer),
                    label=lambda names:'|'.join(names),order=(1,0),stock=stock,tail=Stock()):
                generators[word.name]=(word,0)
                owners[word.name]=plans[word.name.split('|',1)[0]]
            baseline=shape+'|relation' if shape+'|relation' in owners else shape+'|none'
            def execution_contract(p):
                return dict(expected_action=list(p['chosen_program'].action()),
                            conditional=p['branch_policy']['mode']=='verified_branches',
                            allowed_actions=[list(menu[i].action()) for i in p['avail_idx']],
                            expected_policy=digest(pack(p['branch_policy'])),
                            expected_avail=list(p['avail_idx']))
            record=dict(context=context,shape=shape,baseline=baseline,
                        funded_words=len(owners), prefixes=len(plans),
                        direct_prefixes=sum(p['reason']=='direct_receipt' for p in plans.values()),
                        historical_prefixes=sum('receipt_origin' in p for p in plans.values()),
                        status='unresolved',**execution_contract(plan))
            if baseline in owners and len(owners)>1:
                try:
                    audit={}
                    samples=self._active_complete_support(context,tuple(owners),int(q['version']),meter,
                                                         incumbent=baseline,audit=audit)
                    if audit:
                        record['closed_word_evidence']=audit
                    words,meta=self._receipt_words(generators,samples,meter,audit,owners=owners,
                                                    price=Fraction(f['price']),stock=stock,
                                                    tail=Stock(),incumbent=baseline)
                    if words and meter.remaining_active>=sum(2+len(w.steps) for w in words):
                        result=solve_renewal_cut(NativeCut(words,stock,Stock()),meter=meter)
                        name=result['action']
                        if name in owners:
                            selected=owners[name]
                            if selected['reason']=='direct_receipt':
                                # These describe the common search, never
                                # transfer another plan's value or proof.
                                selected.update({field:plan[field] for field in (
                                    'horizon','max_visits','budget_clocks','truncated_by_budget',
                                    'scope_prob','edit_prob','emp_support','emp_means')})
                            if 'receipt_origin' in selected:
                                record['receipt_origin']=selected['receipt_origin']
                            plan=selected
                            record.update(shape=name.split('|')[0],selected=name,status='selected',
                                          evidence=meta,values={k:str(v) for k,v in result['values'].items()},
                                          **execution_contract(plan))
                except BudgetExhausted:
                    record['status']='budget_unresolved'
            plan=dict(plan)
            plan['active_complete']=record
            plan['work_by_op']=dict(meter.by_op)
            return plan

        def _select_renewal(self, f, q, s_after, theta, candidate, floor):
            """Unified residual continuation solver for RENEWAL_MODES."""
            terminal=(self._terminal_continuation_word(int(f['cut']))
                      if self.renewal and self.common_material_admission else {})
            rows = f['rows']
            price, reward = Fraction(f['price']), Fraction(f['reward'])
            editable = not np.array_equal(candidate, theta)
            f.update(proposal=q['source'], direction=edit_dir_label(candidate - theta),
                     starts={}, tickets=[], early_bytes=0, checked=[], hits=[], estimates={},
                     released=[], revoked_after_use=[])
            for src, _, _ in rows:
                r = self.c.execute('SELECT offset FROM cursor WHERE source=?', (src,)).fetchone()
                f['starts'][src] = int(r[0]) if r else 0
            _, wide = self.current_interface_belief()
            f['wide'] = wide
            unit = WORK_UNITS_PER_CASH
            dim = self.medium()[3].shape[1]
            # These old-mode certificates have no calling right in this
            # renewal contract. Carry their lapse in the actual successor,
            # rather than changing Material before evaluating candidates.
            fixed_retiring=list(terminal)+['future:formation','future:coverage']

            comparison_work=0
            def generate(meter):
                nonlocal comparison_work
                meter.spend(len(rows) * (1 + sum(max(n for a, n, _ in rows if a == src) // N_BLOCK
                                                for src in f['starts'])) * 2, 'public_effect')
                comparison_work=self._active_comparison_work(f,q,meter)
                receipt=getattr(self,'_receipt_settlement',None)
                debit=(receipt[1].cash_debit(True) if editable and receipt is not None
                       and receipt[0]==f['seed'] else None)
                return public_programs(P, rows, Fraction(wide, 1000), dim, editable, price, reward, floor,
                                       receipt_debit=debit,
                                       effect_prefix=self.common_effect_continuation and self.price_effect_prefix)

            def pay(name, emit, tail, bound, info):
                info.setdefault('ticket',f['seed'])
                return self.material.produce_metered_irreversible(
                    name, 'future-use', 0, 0, 0, self.state()[0]['wallet'], Stock(0, tail),
                    bound, WORK_UNITS_PER_CASH, self.charge, emit,detail=info)

            ok, menu, _, _ = pay('public_menu', generate, floor, MAX_STEP_ESCROW, {})
            comparison = math.ceil(len(menu) / unit) if ok else 0
            ok = ok and min(p.need for p in menu) + comparison <= self.state()[0]['wallet']

            # Unbiased clock count across all clocks (including uneditable and budget skips).
            prior_hist = dict(f.get('scope_counts', {}))
            alphabet = sorted({pack([s, d]) for s in f['starts'] for d in ('d0_neg', 'd0_pos')})
            uneditable_prior = int(prior_hist.get('uneditable', 0))
            edit_prior_sum = sum(int(prior_hist.get(a, 0)) for a in alphabet)
            name = pack([f['proposal'], f['direction']])
            next_hist = {a: int(prior_hist.get(a, 0)) for a in alphabet}
            if editable:
                next_hist[name] = next_hist.get(name, 0) + 1
                if uneditable_prior:
                    next_hist['uneditable'] = uneditable_prior
            else:
                next_hist['uneditable'] = uneditable_prior + 1
            f['scope_counts'] = next_hist

            all_cases = self.continuations('use_case')
            pinned_keys, pinned_origins, unsettled_tickets = self.inflight_pinned_use_keys(all_cases, f)
            cases = []
            for o in all_cases:
                if o.model == UNIFIED_BODY_MODEL and o.admits(Stock(0, floor)):
                    cases.append(o)
                else:
                    # Admission is a predicate on a use at this cut. The
                    # old renewal lease will lapse if not renewed; that
                    # lapse belongs to the emitted successor, not to search.
                    fixed_retiring.append(o.key)
                    f['released'].append(o.origin)

            def settle_fallback_population(case_list, mandatory_reserve):
                pinned_c = [o for o in case_list if o.key in pinned_keys]
                w_cur = int(self.state()[0]['wallet'])
                keep_c = pinned_c if (pinned_c and w_cur - len(pinned_c) >= mandatory_reserve) else []
                keep_keys = {o.key for o in keep_c}
                retiring=list(fixed_retiring)+['future:renewal_method']
                for o in case_list:
                    if o.key not in keep_keys:
                        retiring.append(o.key)
                        f['released'].append(o.origin)
                # Existing mandatory funded fallback, expressed by the
                # SAME material word as the successful solver successor.
                word=self.material.word('continuation',retiring)
                if not self.material.apply_word('continuation',word):
                    raise ValueError('fallback population word rejected')
                if keep_c:
                    self.charge('future-rent', len(keep_c), dict(ticket=f['seed'], cases=len(keep_c), formation='skip', pinned_only=True))
                return keep_c

            use_method = f['reuse'] != 'renewal_direct'
            revoke_after_use = f['reuse'] == 'renewal_once'
            allow_fold = True
            active_method_org = next((o for o in self.continuations('renewal_method')
                                      if o.key == 'future:renewal_method'), None)
            if active_method_org is not None and (not use_method or not active_method_org.admits(Stock(0, floor))):
                fixed_retiring.append('future:renewal_method')
                active_method_org = None

            if not ok:
                kept_pin = settle_fallback_population(cases, floor)
                f['keep'] = False
                f['reserve'] = floor
                f['formation'] = dict(
                    choice='skip', room=0, hit=False, fee=0, reserve=floor,
                    work_reserve=0, p0_action=['', 0, False],
                    meta='budget', reason='budget', truncated_by_budget=True,
                    resident_org_count=len(kept_pin),
                    inflight_pinned_org_count=len(pinned_origins),
                    unsettled_ticket_count=len(unsettled_tickets),
                    gob8_extended_inflight_resident_clocks=len(kept_pin) + len(unsettled_tickets),
                    role_costs=self.compute_five_role_costs(f['seed']),
                )
                f.update(stage='reveal', edit=False, early='', width=0, reason='budget',
                         need=floor, common=False, regret=None, pending={})
                self._sign_program(f, None, origin='none', refine=dict(status='none', fee=0))
                return

            wallet_now = int(self.state()[0]['wallet'])
            baseline_feasible = [p for p in menu if p.need <= wallet_now - comparison]
            p0 = max(baseline_feasible, key=lambda p: p.value({}))
            p0_reserve = int(p0.need)
            free_room = wallet_now - p0_reserve - comparison

            if free_room <= 0:
                kept_pin = settle_fallback_population(cases, p0_reserve + comparison)
                pay('contract', lambda m: m.spend(len(menu), 'contract_score_vectors'),
                    min(p.need for p in menu), comparison, {})
                w_fb = int(self.state()[0]['wallet'])
                feas_fb = [p for p in menu if p.need <= w_fb] or baseline_feasible
                best = max(feas_fb, key=lambda p: p.value({}))
                aff_cut = w_fb
                f['keep'] = False
                f['reserve'] = floor
                f['affordable'] = aff_cut
                f['formation'] = dict(
                    choice='skip', room=free_room, hit=False, fee=0,
                    work_reserve=0, p0_action=list(p0.action()),
                    reserve=p0_reserve, meta='budget', reason='budget', truncated_by_budget=True,
                    resident_org_count=len(kept_pin),
                    inflight_pinned_org_count=len(pinned_origins),
                    unsettled_ticket_count=len(unsettled_tickets),
                    gob8_extended_inflight_resident_clocks=len(kept_pin) + len(unsettled_tickets),
                    role_costs=self.compute_five_role_costs(f['seed']),
                )
                f.update(pending={}, estimates={}, common=True, reason='budget', regret='0',
                         edit=best.edit, need=best.need, early=best.source, width=best.width,
                         request=[best.source, best.width], stage='early' if best.width else 'reveal',
                         before=list(best.action()), initial_common=True)
                self._sign_program(f, best, origin='P0', refine=dict(status='none', fee=0))
                return

            tariff = (P.BASE, P.TRACE, P.EVAL, P.BYTE, P.WORK, P.EDIT, U.LEASE, unit, f['price'], f['reward'])
            shadow = self.medium()[0]['shadow'] is not None
            grant_rows = [int(r[0]) for r in self.c.execute(
                "SELECT delta FROM ledger WHERE kind='grant' ORDER BY seq DESC LIMIT 4"
            ).fetchall()]
            recent_headroom = (sum(grant_rows) // len(grant_rows) - max(p.need for p in menu)) if grant_rows else None
            # P0 is already protected. Use only the remaining wallet and
            # the same burn journal for both searches. A reserve is not a
            # grant: it reduces the stock available to every candidate.
            frontier_work = comparison_work + len(menu) if comparison_work else 0
            contact_work=0
            if (self.common_contact_forecast and not frontier_work and editable and self._receipt_optional
                    and self.common_receipt_frontier and self.common_active_complete_words):
                # Protect the entire baseline solver and its fallback. Charge
                # only actual work on top of that reserved amount.
                allowance=(sum(5+4*n for _,n,_ in rows if n==N_BLOCK)+len(menu)
                           if self.shared_reader_demand else 8*max(p.width for p in menu)+len(menu)+16)
                if free_room>=24+math.ceil(allowance/unit):
                    contact_work=allowance
            escrow = min(free_room, 24 + (frontier_work+contact_work+unit-1)//unit)
            if escrow*unit < 24*unit+frontier_work:
                escrow=min(free_room,24)
                frontier_work=0
            wallet_post_bound = wallet_now - escrow
            settled_samples = list(f.get('settled_postuse', []))
            explore_spent = int(f.get('explore_spent', 0))
            censor_streaks = dict(f.get('censor_streaks', {}))
            active_surv_certs = dict(f.get('surv_certs', {}))

            material_slots = None
            completion_credit = 0
            capacity_edges=[]
            if self.renewal and self.common_material_admission:
                managed = list(dict.fromkeys(fixed_retiring+[o.key for o in cases]))
                if active_method_org is not None:
                    managed.append(active_method_org.key)
                # GOB resource pullback over the projected material
                # successor, without actually emitting its prefix. Preserve
                # the old grandfathered-capacity semantics AFTER lapse.
                live=self.material.population('continuation')
                projected=self.material.successor(live,self.material.word('continuation',fixed_retiring))
                material_slots=self.material.room_at_cut(projected,managed,PHYS_MAX_CONTINUATIONS)
                if self.completion_slot_contraction:
                    if 'future:active' not in projected or 'future:active' in managed:
                        raise ValueError('invalid material successor cut')
                    after=self.material.successor(projected,self.material.word(
                        'continuation',('future:active',)))
                    final_slots=self.material.room_at_cut(after,managed,PHYS_MAX_CONTINUATIONS)
                    completion_credit=final_slots-material_slots

            def selected_population(plan):
                # Derive the actual effect from the winning word while Material
                # is still read-only. Emission consumes this same object.
                retiring, products = list(fixed_retiring), []
                cap_cut=None
                use_edges=[]
                if material_slots is not None:
                    demand=native_active_population(plan,completion_credit)
                    needed=demand['needed']
                    cap_cut=dict(coexisting=material_slots,terminal=material_slots+completion_credit,
                        method=demand['method'],kept=demand['kept'],formed=demand['formed'])
                    use_edges=capacity_edges[:max(0,needed-material_slots)]
                    if needed>material_slots+len(use_edges):
                        raise ValueError('active plan exceeded paid material slots')
                    retiring.extend(edge['key'] for edge in use_edges)
                # Retire only the existing solver's selected products before
                # settling the new population, in the same transaction.
                released_orgs = list(plan['released_orgs'])
                for o in released_orgs:
                    retiring.append(o.key)
    
                # Settle method witness rule charges directly from certified plan.
                m_res = plan['method']
                m_rent = int(bool(m_res['rent'] and active_method_org is not None))
                m_birth = int(bool(m_res['birth'] and m_res['new_payload'] is not None))
                if m_birth:
                    method = Organization(
                        'continuation', 'future:renewal_method', RENEWAL_MODEL,
                        {'role': {'eq': 'renewal_method'}}, 0, P.SAFE, m_res['new_payload'], f['seed'], f['cut'],
                    )
                    products.append(method)
                elif m_res['keep_org'] is None:
                    retiring.append('future:renewal_method')
                word=self.material.word('continuation',retiring,products)
                if cap_cut is not None:
                    after=self.material.successor(projected,word)
                    # Existing capacity contraction rules apply to the
                    # real projected successor, including any certified
                    # released products. Do not borrow the pending
                    # completion's slot before its actual contraction.
                    actual_room=self.material.room_at_cut(after,(),PHYS_MAX_CONTINUATIONS)
                    cap_cut['producer_room']=min(material_slots-needed,
                                                actual_room-demand['pending'])
                return word,m_rent,m_birth,cap_cut,use_edges

            solver_detail=dict(cut=int(q['version']),frontier_reserve=frontier_work)
            def solve_plans(meter,offers):
                meter.reserve_fallback+=frontier_work
                try:
                    return solve_renewal_cut(
                        P, dim, shadow, tariff, menu, wallet_post_bound, floor, comparison, price, reward, unit,
                        f['proposal'], f['direction'], editable, rows, wide,
                        f.get('prior_model'), f.get('goals'), f['cut'],
                        cases, active_method_org, active_surv_certs,
                        prior_hist, settled_samples, explore_spent, censor_streaks, f['seed'],
                        use_method=use_method, revoke_after_use=revoke_after_use, allow_fold=allow_fold,
                        recent_grant_headroom=recent_headroom, meter=meter,
                        pinned_case_keys=pinned_keys, native_public_menu=True,
                        joint_method_choice=self.common_method_competition,
                        material_slot_limit=None if material_slots is None else material_slots+len(capacity_edges),
                        material_completion_credit=completion_credit,offer_sink=offers,
                        joint_displacement=self.joint_displacement,open_support=self.open_birth_support)
                finally:
                    meter.reserve_fallback-=frontier_work

            def _run_solver(meter):
                if contact_work and self.shared_reader_demand:
                    before=meter.spent
                    terms=self._reader_menu(f,q,menu,meter,solver_detail)
                    saved=meter.reserve_fallback
                    used=meter.spent-before
                    if used>contact_work:
                        raise ValueError('unfunded reader projection')
                    meter.reserve_fallback+=contact_work-used
                    try:
                        chosen,population=solve_frontier(meter)
                    finally:
                        meter.reserve_fallback=saved
                    rec=chosen.get('active_complete')
                    if rec is not None:
                        rec['reader_terms']=list(terms.values())
                    return chosen,population
                meter.reserve_fallback+=contact_work
                try:
                    chosen,population=solve_frontier(meter)
                finally:
                    meter.reserve_fallback-=contact_work
                if contact_work:
                    self._audit_contact_forecast(f,q,chosen,menu,meter)
                    chosen['work_by_op']=dict(meter.by_op)
                return chosen,population

            def solve_frontier(meter):
                with self.material.projecting():
                    offers=[]
                    if material_slots is not None:
                        # At most one new method and one formed use; retirement
                        # candidates are optional, not yet removed from Material.
                        missing=max(0,len(cases)+2-completion_credit-material_slots)
                        capacity_edges.extend(self._regenerable_capacity(managed,meter,missing))
                    # Keep the unranked public menu across the proposal
                    # reduction. Only bind the direct terms after paying
                    # for the protected incumbent and its conditional plan.
                    direct = direct_receipt_plans(menu, cases, pinned_keys,
                        wallet_post_bound - comparison, meter=meter)
                    plan=solve_plans(meter,offers)
                    if (self.common_receipt_frontier and self.common_active_complete_words
                            and material_slots is not None and self._receipt_optional is not None
                            and len(pinned_keys) <= material_slots+len(capacity_edges)
                            # A projected prefix cannot retire a historical
                            # whole-word candidate or decide its suffix.
                            and meter.remaining_active >= len(menu)+2):
                        # Discovery needs only its binds. The four-interval cold
                        # floor belongs to _active_complete_support, not here.
                        base_offers=tuple(offers)
                        offers.extend(direct)
                        reserve=comparison_work if frontier_work else 2
                        if self._receipt_settlement is not None and q['version']>=2 and meter.remaining_active>reserve:
                            meter.reserve_fallback+=reserve
                            try:
                                offers.extend(self._receipt_prefixes(f,q,base_offers,menu,
                                                                   meter,wallet_post_bound))
                            except BudgetExhausted:
                                solver_detail['receipt_search']='budget_unresolved'
                            finally:
                                meter.reserve_fallback-=reserve
                    effects={}
                    def project_population(candidate):
                        key=self._active_word_shape(candidate)
                        if key is None:
                            return selected_population(candidate)
                        if key not in effects:
                            effects[key]=selected_population(candidate)
                        return effects[key]
                    chosen=self._active_complete_choice(f,q,plan,offers,meter,wallet_post_bound,
                                                        material_slots,completion_credit,menu=menu,
                                                        population_projection=project_population)
                    evidence=(chosen.get('active_complete') or {}).pop('closed_word_evidence',None)
                    if evidence:
                        # Same existing paid lease provenance, not a new
                        # resident proof store or a duplicated future payload.
                        solver_detail['closed_word_evidence']=evidence
                    return chosen,project_population(chosen)

            ok_plan, solved, _, plan_cost = pay('renew_solve', _run_solver, p0_reserve + comparison, escrow, solver_detail)
            if not ok_plan:
                kept_pin = settle_fallback_population(cases, p0_reserve)
                best = p0
                w_after = int(self.state()[0]['wallet'])
                f['keep'] = False
                f['reserve'] = floor
                f['affordable'] = w_after
                f['formation'] = dict(
                    choice='skip', room=free_room, hit=False, fee=plan_cost,
                    work_reserve=0, p0_action=list(p0.action()),
                    reserve=p0_reserve, meta='budget_meter', reason='budget_meter', truncated_by_budget=True,
                    resident_org_count=len(kept_pin),
                    inflight_pinned_org_count=len(pinned_origins),
                    unsettled_ticket_count=len(unsettled_tickets),
                    gob8_extended_inflight_resident_clocks=len(kept_pin) + len(unsettled_tickets),
                    role_costs=self.compute_five_role_costs(f['seed']),
                )
                f['use_events'] = dict(
                    matched=sorted({
                        o.origin for o in cases
                        if o.domain['proposal']['eq'] == f['proposal']
                        and o.domain['direction']['eq'] == f['direction']
                        and any(s == o.payload['source'] and ln <= o.payload['span'] for s, ln, _ in rows)
                    }),
                    participated_in_solve=sorted({o.origin for o in cases}),
                    read=[], changed_choice=[], revoked_after_use=[], regeneration_eligible=True,
                )
                f.update(pending={}, estimates={}, common=True, reason='budget', regret='0',
                         edit=best.edit, need=best.need, early=best.source, width=best.width,
                         request=[best.source, best.width], stage='early' if best.width else 'reveal',
                         before=list(p0.action()), initial_common=True)
                self._sign_program(f, best, origin='P0', refine=dict(status='exhausted', fee=int(plan_cost)))
                return

            plan,population_effect=solved
            w_post = int(self.state()[0]['wallet'])
            if int(plan['plan_need']) > w_post:
                kept_pin = settle_fallback_population(cases, p0_reserve)
                best = p0
                f['keep'] = False
                f['reserve'] = floor
                f['affordable'] = w_post
                f['formation'] = dict(
                    choice='skip', room=free_room, hit=False, fee=plan_cost,
                    work_reserve=0, p0_action=list(p0.action()),
                    plan_need=int(plan['plan_need']),
                    reserve=p0_reserve, meta=plan['method']['action'],
                    reason='p1_rejected_after_fee', truncated_by_budget=True,
                    resident_org_count=len(kept_pin),
                    inflight_pinned_org_count=len(pinned_origins),
                    unsettled_ticket_count=len(unsettled_tickets),
                    gob8_extended_inflight_resident_clocks=len(kept_pin) + len(unsettled_tickets),
                    role_costs=self.compute_five_role_costs(f['seed']),
                )
                f['use_events'] = dict(
                    matched=sorted({
                        o.origin for o in cases
                        if o.domain['proposal']['eq'] == f['proposal']
                        and o.domain['direction']['eq'] == f['direction']
                        and any(s == o.payload['source'] and ln <= o.payload['span'] for s, ln, _ in rows)
                    }),
                    participated_in_solve=sorted({o.origin for o in cases}),
                    read=[], changed_choice=[], revoked_after_use=[], regeneration_eligible=True,
                )
                f.update(pending={}, estimates={}, common=True,
                         reason='renewal' if use_method else 'renewal_direct', regret='0',
                         edit=best.edit, need=best.need, early=best.source, width=best.width,
                         request=[best.source, best.width], stage='early' if best.width else 'reveal',
                         before=list(p0.action()), initial_common=True)
                self._sign_program(f, best, origin='P0', refine=dict(status='p1_rejected_after_fee', fee=int(plan_cost)))
                return

            # Consume the EXACT effect derived within the paid projection.
            word,m_rent,m_birth,cap_cut,use_edges=population_effect
            if cap_cut is not None:
                f['capacity_cut']=cap_cut
                f['capacity_regeneration_releases']=use_edges
            kept_orgs=list(plan['kept_orgs'])
            m_res=plan['method']
            f['released'].extend(o.origin for o in plan['released_orgs'])
            if m_rent+m_birth:
                self.charge('future-rule',m_rent+m_birth,
                            dict(ticket=f['seed'],rent=m_rent,birth=m_birth))
            capacity=PHYS_MAX_CONTINUATIONS if material_slots is not None else None
            if not self.material.apply_word('continuation',word,capacity):
                raise ValueError('selected generation outside certified material population')

            # Commit exact certified organization set, form choice, and rents without post-solve squeezing.
            form_choice = plan['form_choice']
            ver_sources = set(plan['verify_sources'])
            avail_exec = [menu[i] for i in plan['avail_idx']]
            work_by_idx = dict(plan['work_by_idx'])
            max_exec_need = max(int(p.need) + int(work_by_idx[str(menu.index(p))]) for p in avail_exec)
            complete=plan.get('active_complete') or {}
            # Retain the chosen producer's escrow through paid verification
            # and any branch recertification. The live public fallback
            # may choose only an action in the same funded conditional word.
            if complete.get('status')=='selected':
                producer = complete['selected'].split('|')[1]
                max_exec_need += native_producer_quotes(policy_fee=8,relation_fee=MAX_STEP_ESCROW)[producer]

            form_rent = int(form_choice != 'skip')
            total_rent = len(kept_orgs) + form_rent
            if total_rent:
                self.charge('future-rent', total_rent, dict(ticket=f['seed'], cases=len(kept_orgs), formation=form_choice))

            # Execute paid verification replay ONLY for retained current-scope recipes selected by solver.
            known = {}
            orgs_cur_kept = {
                o.payload['source']: o for o in kept_orgs
                if o.domain['proposal']['eq'] == f['proposal'] and o.domain['direction']['eq'] == f['direction']
            }
            verify_skipped = 0
            verified_score_keys = {}
            verified_raw_scores = {}
            pre_verify_settled = list(settled_samples)
            pre_verify_streaks = dict(censor_streaks)
            pending_ver = [
                s for s in sorted(ver_sources)
                if s in orgs_cur_kept and 'scores' not in orgs_cur_kept[s].payload
            ]
            for v_pos, src_v in enumerate(pending_ver):
                o = orgs_cur_kept[src_v]
                fee = replay_fee(o.payload, unit)
                rem_ver = sum(replay_fee(orgs_cur_kept[s2].payload, unit) for s2 in pending_ver[v_pos + 1:])
                need_tail = max_exec_need + rem_ver
                if int(self.state()[0]['wallet']) - fee < need_tail:
                    verify_skipped += 1
                    continue
                projection={}
                ok_v, curve, _, debit = pay('verify_use', lambda m, obj=o: self._use_replay(obj, m,
                                            publish_observations=True,projection_detail=projection),
                                            need_tail, fee, dict(origin=o.origin,projection=projection))
                if not ok_v or debit != fee:
                    verify_skipped += 1
                    continue
                indexes = [i for i, (s, n, _) in enumerate(rows) if s == src_v and n <= o.payload['span']]
                f['checked'].append([o.origin, indexes, fee, curve[0], math.fsum(curve)])
                scores_list = prefix_scores(curve)
                verified_raw_scores[src_v] = list(scores_list)
                verified_score_keys[src_v] = pack([str(Fraction(sc_v)) for sc_v in scores_list])
                o.payload = dict(role='use_case', source=src_v, span=o.payload['span'], scores=scores_list)
                self.material.publish(o)
                if all(item.get('origin') != o.origin for item in settled_samples):
                    settled_samples.append(dict(
                        origin=o.origin, proposal=f['proposal'], direction=f['direction'],
                        source=src_v, span=int(o.payload['span']), scores=scores_list, prob='1',
                        **projection,
                    ))
                censor_streaks[pack([f['proposal'], f['direction'], src_v])] = 0

            read_origins = set()
            for o in orgs_cur_kept.values():
                if 'scores' not in o.payload:
                    continue
                src_o = o.payload['source']
                for i, (s, length, _) in enumerate(rows):
                    if s == src_o and length <= o.payload['span']:
                        known[i] = case_score(o.payload, length)
                        f['hits'].append([i, o.origin])
                        read_origins.add(o.origin)

            origin_uses = {k: list(v) for k, v in f.get('origin_use_proposals', {}).items()}
            for ori in sorted(read_origins):
                lst = origin_uses.setdefault(ori, [])
                if f['seed'] not in lst:
                    lst.append(f['seed'])
            f['origin_use_proposals'] = origin_uses

            # In `renewal_once`, perform the full first use above, then immediately revoke ongoing calling rights!
            if revoke_after_use and read_origins:
                # A public outcome of the chosen once-use word, not an
                # independent second lifetime decision.
                used=[o for o in kept_orgs if o.origin in read_origins]
                lapse=self.material.word('continuation',(o.key for o in used))
                if not self.material.apply_word('continuation',lapse):
                    raise ValueError('selected once-use lapse rejected')
                f['revoked_after_use'].extend(o.origin for o in used)
                kept_orgs=[o for o in kept_orgs if o.origin not in read_origins]

            # Execute solved joint public branch policy (`branch_policy`) via Stage 3 V21.9/GOB `partition_cells`
            # with METERED `verify_partition_guard` lookup and paid local recertification on boundary misses.
            # Unmetered shadow exact-point evaluation is NEVER called inside formal body execution.
            branch_recertified = False
            branch_key = None
            partition_audit = None
            bp = plan.get('branch_policy') or {}
            if bp.get('mode') == 'verified_branches' and len(pending_ver) == 1 and verify_skipped == 0:
                src_v0 = pending_ver[0]
                v_key = verified_score_keys.get(src_v0)
                raw_sc0 = verified_raw_scores.get(src_v0, [])
                entry = bp.get('by_scores', {}).get(v_key) if v_key is not None else None
                hit_res, guard_checks = None, 0
                if bp.get('partition_cells'):
                    guard_room = int(self.state()[0]['wallet']) - max_exec_need
                    if guard_room >= 1:
                        ok_g, g_out, _, _g_fee = pay(
                            'verify_partition_guard',
                            lambda m: verify_partition_cells(bp, raw_sc0, meter=m),
                            max_exec_need, min(2, guard_room), dict(source=src_v0),
                        )
                        if ok_g and g_out is not None:
                            hit_res, guard_checks = g_out
                recert_paid = False
                recert_pt = None
                recert_budget_exhausted = False
                safe_fallback = False
                if hit_res is not None and int(hit_res['action_idx']) in plan['avail_idx']:
                    if entry is not None and int(entry['action_idx']) == int(hit_res['action_idx']):
                        branch_key = v_key
                    best = menu[int(hit_res['action_idx'])]
                elif entry is not None and int(entry['action_idx']) in plan['avail_idx']:
                    branch_key = v_key
                    best = menu[int(entry['action_idx'])]
                else:
                    branch_recertified = True
                    recert_room = int(self.state()[0]['wallet']) - max_exec_need
                    if recert_room >= 1 and bp.get('recertify_context'):
                        ok_rc, rc_out, _, _rc_fee = pay(
                            'recertify_branch',
                            lambda m: evaluate_verified_branch_point(
                                P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
                                floor=floor, comparison=comparison, wallet=wallet_post_bound,
                                recent_grant_headroom=recent_headroom, rows=rows, wide_permille=wide,
                                prior_model=f.get('prior_model'), goals=f.get('goals'),
                                current_proposal=f['proposal'], current_direction=f['direction'],
                                editable=editable, scope_counts=prior_hist,
                                settled_samples=pre_verify_settled, explore_spent=explore_spent,
                                censor_streaks=pre_verify_streaks, public_seed_tag=f['seed'],
                                menu=menu, branch_policy=bp, scores_list=raw_sc0,
                                revoke_after_use=revoke_after_use, allow_fold=allow_fold,
                                max_visits=int(plan.get('max_visits', RENEWAL_MAX_VISITS)), meter=m,
                            ),
                            max_exec_need, min(4, recert_room), dict(source=src_v0),
                        )
                        if ok_rc and rc_out is not None and int(rc_out['action_idx']) in plan['avail_idx']:
                            recert_paid = True
                            recert_pt = rc_out
                            best = menu[int(rc_out['action_idx'])]
                        else:
                            recert_budget_exhausted = True
                    else:
                        recert_budget_exhausted = True
                    if not recert_paid:
                        safe_fallback = True
                        f_bonus = bp.get('future_bonus_by_idx', {})
                        best = max(
                            avail_exec,
                            key=lambda p: (p.current_value(known) / price) + Fraction(f_bonus.get(str(menu.index(p)), '0')),
                        )

                idx_exec_p = menu.index(best)
                partition_audit = dict(
                    regime=bp.get('partition_regime'),
                    on_support=(entry is not None),
                    partition_hit=(hit_res is not None),
                    partition_cell_idx=(int(hit_res['action_idx']) if hit_res is not None else None),
                    guard_checks=int(guard_checks),
                    recertified_paid=bool(recert_paid),
                    recert_budget_exhausted=bool(recert_budget_exhausted),
                    safe_fallback=bool(safe_fallback),
                    recertified_action_idx=(int(recert_pt['action_idx']) if recert_pt is not None else None),
                    executed_action_idx=int(idx_exec_p),
                    hit_value_bounds=(list(hit_res['value_bounds']) if hit_res is not None else None),
                    hit_exact_value=(hit_res['exact_value'] if hit_res is not None else None),
                )
                if not hasattr(self, '_shadow_audit_inputs') or self._shadow_audit_inputs is None:
                    self._shadow_audit_inputs = {}
                self._shadow_audit_inputs[f['seed']] = dict(
                    raw_scores=list(raw_sc0),
                    price=f['price'],
                    reward=f['reward'],
                    floor=floor,
                    comparison=comparison,
                    wallet_post_bound=wallet_post_bound,
                    recent_headroom=recent_headroom,
                    rows=rows,
                    wide_permille=wide,
                    prior_model=f.get('prior_model'),
                    goals=f.get('goals'),
                    proposal=f['proposal'],
                    direction=f['direction'],
                    editable=editable,
                    scope_counts=dict(prior_hist),
                    settled_samples=pre_verify_settled,
                    explore_spent=explore_spent,
                    censor_streaks=pre_verify_streaks,
                    branch_policy=bp,
                    revoke_after_use=revoke_after_use,
                    allow_fold=allow_fold,
                    max_visits=int(plan.get('max_visits', RENEWAL_MAX_VISITS)),
                    work_by_idx=dict(work_by_idx),
                    wallet_at_choice=int(self.state()[0]['wallet']),
                    recert_pt=recert_pt,
                    executed_action_idx=int(idx_exec_p),
                    hit_res=hit_res,
                    recert_paid=bool(recert_paid),
                )
            elif bp.get('mode') == 'deterministic' and bp.get('chosen_idx') in plan['avail_idx']:
                best = menu[int(bp['chosen_idx'])]
            else:
                best = max(avail_exec, key=lambda p: p.current_value(known))
            best_idx = menu.index(best)
            for term in complete.get('reader_terms',()):
                # Evaluate only an actually offered edit contrast. A single
                # protected fallback does not exercise a choice. The paid
                # lesion keeps this same audit, even with the coefficient cut.
                twin=any(p.source==best.source and p.width==best.width and p.edit!=best.edit
                         for p in avail_exec)
                if (twin and term['source']==best.source and 'score' in term and best.width
                        and term['index'] not in known and complete['status']=='unresolved'):
                    complete['contact']=dict(term,reader_origin=term['reader'],incumbent=bool(best.edit),
                        prediction=Fraction(term['score'])/price>P.EDIT,fee=P.EDIT,
                        start=digest(P.array(s_after).hex()),
                        theta=[digest(P.array(x).hex()) for x in (theta,candidate)])
            work_reserve = int(work_by_idx[str(best_idx)])
            assert best.need + work_reserve <= int(self.state()[0]['wallet'])
            is_p0_exec = (
                best.action() == p0.action() and not kept_orgs
                and form_choice == 'skip' and m_rent == 0 and m_birth == 0
            )
            prog_origin = 'P0' if is_p0_exec else 'P1'
            refine_status = 'kept_p0' if is_p0_exec else 'adopted'

            # Stage D: record fine-grained 5-class organization interaction events without altering execution semantics.
            matched_origins = sorted({
                o.origin for o in cases
                if o.domain['proposal']['eq'] == f['proposal']
                and o.domain['direction']['eq'] == f['direction']
                and any(s == o.payload['source'] and ln <= o.payload['span'] for s, ln, _ in rows)
            })
            participated_origins = sorted({o.origin for o in cases})
            changed_choice_origins = []
            for ori in sorted(read_origins):
                kn_without = {
                    i: val for i, val in known.items()
                    if not any(idx == i and h_ori == ori for idx, h_ori in f['hits'])
                }
                if bp.get('mode') == 'verified_branches':
                    f_bonus = (bp['by_scores'][branch_key]['bonuses'] if branch_key is not None
                               else bp.get('future_bonus_by_idx', {}))
                    alt_best = max(
                        avail_exec,
                        key=lambda p: (p.current_value(kn_without) / price) + Fraction(f_bonus.get(str(menu.index(p)), '0')),
                    )
                else:
                    alt_best = max(avail_exec, key=lambda p: p.current_value(kn_without))
                if alt_best.action() != best.action():
                    changed_choice_origins.append(ori)
            f['use_events'] = dict(
                matched=matched_origins,
                participated_in_solve=participated_origins,
                read=sorted(read_origins),
                changed_choice=changed_choice_origins,
                revoked_after_use=list(f['revoked_after_use']),
                regeneration_eligible=True,
            )

            f['keep'] = editable and (form_choice != 'skip')
            if self.common_effect_continuation:
                f['effect_prefix']=True
            f['reserve'] = floor
            f['affordable'] = int(self.state()[0]['wallet']) - work_reserve
            f['settled_postuse'] = settled_samples
            f['censor_streaks'] = censor_streaks
            f['surv_certs'] = plan['new_surv_certs']
            if f['keep']:
                f.update(state=s_after.tolist(), theta=[theta.tolist(), candidate.tolist()])
            f['formation'] = dict(
                choice=form_choice,
                room=free_room,
                fee=plan_cost,
                reserve=p0_reserve,
                p0_action=list(p0.action()),
                plan_need=int(plan['plan_need']),
                verify_skipped=verify_skipped,
                predicted_action=list(plan['predicted_program'].action()),
                rule_rent=m_rent,
                rule_birth=m_birth,
                work_reserve=work_reserve,
                meta=m_res['action'],
                hit=(m_res['action'] == 'hit'),
                origin=(m_res['keep_org'].origin if m_res['keep_org'] is not None else None),
                reason=plan['reason'],
                horizon=plan['horizon'],
                max_visits=plan['max_visits'],
                budget_clocks=plan['budget_clocks'],
                truncated_by_budget=plan['truncated_by_budget'],
                frequency=plan['scope_prob'],
                edit_probability=plan['edit_prob'],
                total_value=plan['total_value'],
                current_value=plan['current_value'],
                other_surplus=plan['other_surplus'],
                irrev_cash=plan['irrev_cash'],
                kept_count=len(kept_orgs),
                released_count=len(f['released']),
                revoked_after_use_count=len(f['revoked_after_use']),
                surv_cert_hits=plan['surv_cert_hits'],
                dormant_cert_hits=plan.get('dormant_cert_hits', 0),
                dormant_wake_counts=plan.get('dormant_wake_counts', {}),
                resident_org_count=len(kept_orgs) + int(m_res['keep_org'] is not None or m_birth > 0) + int(f['keep']),
                inflight_pinned_org_count=len(pinned_origins),
                unsettled_ticket_count=len(unsettled_tickets),
                gob8_extended_inflight_resident_clocks=(
                    len(kept_orgs) + int(m_res['keep_org'] is not None or m_birth > 0) + int(f['keep']) + len(unsettled_tickets)
                ),
                role_costs=self.compute_five_role_costs(f['seed']),
                pruned_forms=plan['pruned_forms'],
                prune_counts=plan.get('prune_counts', {}),
                branch_recertified=branch_recertified,
                branch_key=branch_key,
                partition_audit=partition_audit,
                first_offer=plan.get('first_offer'),
                completed_depth=plan.get('completed_depth'),
                visit_depth=plan.get('visit_depth'),
                work_by_op=plan.get('work_by_op', {}),
                stop_kind=plan.get('stop_kind'),
                value_bounds=plan.get('value_bounds'),
                stop_detail=plan.get('stop_detail'),
                kernel_merge_stats=plan.get('kernel_merge_stats'),
                method_competition=plan.get('method_competition'),
                active_complete=plan.get('active_complete'),
                emp_support=plan['emp_support'],
                emp_means=plan['emp_means'],
                explore=plan['explore'],
                witness_sources=({s: [list(p.action()) for p in ps] for s, ps in m_res['verified'].items()}
                                 if m_res['verified'] else {}),
                other_decisions=plan['other_decisions'],
            )
            f.update(
                pending={},
                estimates={str(i): str(v) for i, v in known.items()},
                common=True,
                reason='renewal' if use_method else 'renewal_direct',
                regret='0',
                edit=best.edit,
                need=best.need,
                early=best.source,
                width=best.width,
                request=[best.source, best.width],
                stage='early' if best.width else 'reveal',
                before=list(p0.action()),
                initial_common=True,
            )
            self._sign_program(
                f, best, origin=prog_origin, refine=dict(status=refine_status, fee=int(plan_cost)),
                verify_policy=dict(
                    avail_idx=list(plan['avail_idx']),
                    work_by_idx=dict(work_by_idx),
                    branch_actions=list(plan['branch_actions']),
                    branch_policy=dict(bp),
                ),
            )

        def _select_future(self, f, q, s_after, theta, candidate, floor):
            if f['reuse'] in RENEWAL_MODES:
                return self._select_renewal(f, q, s_after, theta, candidate, floor)
            rows = f['rows']
            price, reward = Fraction(f['price']), Fraction(f['reward'])
            editable = not np.array_equal(candidate, theta)
            f.update(proposal=q['source'], direction=edit_dir_label(candidate-theta),
                     starts={}, tickets=[], early_bytes=0, checked=[], hits=[], estimates={})
            for src, _, _ in rows:
                r = self.c.execute('SELECT offset FROM cursor WHERE source=?', (src,)).fetchone()
                f['starts'][src] = int(r[0]) if r else 0
            _, wide = self.current_interface_belief()
            f['wide'] = wide
            # Quote the complete worst branch before any verification. The ongoing
            # duty reserve is carried through every branch, including losing ones.
            dim = self.medium()[3].shape[1]
            def generate(meter):
                meter.spend(len(rows)*(1+sum(max(n for a,n,_ in rows if a==src)//N_BLOCK
                                            for src in f['starts']))*2, 'public_effect')
                return public_programs(P, rows, Fraction(wide, 1000), dim,
                                       editable, price, reward, floor)
            def pay(name, emit, tail, bound, info):
                return self.material.produce_metered_irreversible(
                    name, 'future-use', 0, 0, 0, self.state()[0]['wallet'], Stock(0, tail),
                    bound, WORK_UNITS_PER_CASH, self.charge, emit,
                    detail=dict(ticket=f['seed'], **info))
            ok, menu, _, _ = pay('public_menu', generate, floor, MAX_STEP_ESCROW, {})
            known, unresolved = {}, {}
            # Each contraction prices a program-score vector before touching it.
            comparison = math.ceil(len(menu)/WORK_UNITS_PER_CASH) if ok else 0
            ok = ok and min(p.need for p in menu)+comparison <= self.state()[0]['wallet']
            keep = f['reuse'] != 'never'
            # A lease buys the right to use a record for one proposal. Inspecting
            # its possible effects consumes work even when every lease is refused.
            cases = self.continuations('use_case')
            selective = f['reuse'] in ('select', 'select_cut')
            form_mode = f['reuse'] in FORMATION_ALL_MODES
            birth = int(not form_mode)
            if not form_mode or not ok:
                self.material.release('continuation','future:formation')
                self.material.release('continuation','future:coverage')
            if form_mode and ok:
                # Renew existing cases only if this leaves every public option.
                cash = self.state()[0]['wallet'] - comparison
                keep = len(cases) <= cash - max(p.need for p in menu if p.need <= cash)
            if selective and ok:
                cash = self.state()[0]['wallet'] - comparison
                protected = [p for p in menu if p.need <= cash]
                reserve = max(p.need for p in protected) + comparison
                def renew(meter):
                    meter.spend(len(menu), 'project_effects')
                    profiles = exposure_slices(protected, rows)
                    offers = []
                    for o in cases:
                        u = o.payload
                        src = u['source']
                        profile = profiles.get(src, ())
                        meter.spend(1+len(profile), 'contrast_by_source')
                        ctx = dict(role='use_case', proposal=f['proposal'],
                                   direction=f['direction'], source=src)
                        now = o.matches(UNIFIED_BODY_MODEL, ctx)
                        # One current request, otherwise a one-clock option under
                        # a uniform source/direction forecast. No hidden schedule.
                        prob = Fraction(1) if now else Fraction(1, 2*len(f['starts']))
                        bound = omission_bound(profile, u)
                        fee = (replay_fee(u, WORK_UNITS_PER_CASH)+comparison
                               if case_score(u, N_BLOCK) is None else 0)
                        bid = prob*(bound-price*fee)-price
                        if o.model == UNIFIED_BODY_MODEL and o.admits(Stock(0, floor)) and bid > 0:
                            offers.append((bid, o.key))
                    return sorted(offers, reverse=True)
                offers = []
                if cases:
                    paid, result, _, charge = pay('renew', renew, reserve, MAX_STEP_ESCROW, {})
                    f['renewal_fee'] = charge
                    if paid:
                        offers = result
                room = self.state()[0]['wallet'] - reserve
                chosen = {k for _, k in offers[:room]}
                for o in cases:
                    if o.key not in chosen:
                        self.material.release('continuation', o.key)
                f['released'] = [o.origin for o in cases if o.key not in chosen]
                cases = [o for o in cases if o.key in chosen]
                birth = int(editable and room > len(cases))
            rent = birth + len(cases)
            if not ok or self.state()[0]['wallet'] < min(p.need for p in menu)+comparison+rent:
                keep = False
            for o in cases:
                if not keep:
                    self.material.release('continuation', o.key)
                    continue
                ctx = dict(role='use_case', proposal=f['proposal'], direction=f['direction'],
                           source=o.payload['source'])
                if not o.matches(UNIFIED_BODY_MODEL, ctx) or not o.admits(Stock(0, floor)):
                    continue
                for i, (src, length, _) in enumerate(rows):
                    if src != ctx['source'] or length > o.payload['span']:
                        continue
                    score = case_score(o.payload, length)
                    cut = f['reuse'] in ('cut', 'select_cut')
                    if score is not None and cut and 'state' not in o.payload:
                        raise ValueError('paired cut must preserve the original raw witness from birth')
                    if score is not None and not cut:
                        known[i] = score
                        f['hits'].append([i, o.origin])
                    else:
                        unresolved[i] = o
            if keep and rent:
                self.charge('future-rent', rent, dict(ticket=f['seed'], cases=len(cases)))
            keep = keep and editable and bool(birth)
            f['keep'] = keep
            f['reserve'] = floor
            if keep:
                f.update(state=s_after.tolist(), theta=[theta.tolist(), candidate.tolist()])
            if not ok:
                f.update(stage='reveal', edit=False, early='', width=0, reason='budget',
                         need=floor, common=False, regret=None)
                self._sign_program(f, None, origin='none', refine=dict(status='none', fee=0))
                return
            feasible_cutoff = self.state()[0]['wallet']
            while True:
                def evaluate(meter):
                    meter.spend(len(menu), 'contract_score_vectors')
                    after = self.state()[0]['wallet']-comparison
                    feasible = [p for p in menu if p.need <= after]
                    return feasible, after, envelope(feasible, known, unresolved)

                ok, result, _, _ = pay('contract', evaluate, min(p.need for p in menu), comparison, {})
                if not ok:
                    raise AssertionError('lost comparison reserve')
                cash = self.state()[0]['wallet']
                feasible, feasible_cutoff, (best, common, regret, weights) = result
                f['affordable'] = feasible_cutoff
                f.setdefault('before', list(best.action()))
                f.setdefault('initial_common', common)
                if not unresolved or (common and f['reuse'] != 'exhaustive'):
                    reason = 'resolved' if not unresolved else 'shared'
                    break
                # One replay answers every requested prefix of this exposed window.
                group = {}
                for i, o in unresolved.items():
                    group.setdefault(o.origin, []).append(i)
                bids = []
                for origin, indexes in group.items():
                    o = unresolved[indexes[0]]
                    fee = replay_fee(o.payload, WORK_UNITS_PER_CASH)
                    scale = sum(weights.get(i, 0) for i in indexes)
                    if f['reuse'] != 'exhaustive' and (not scale or regret <= price*(fee+comparison)):
                        continue
                    # The verification may not buy an answer by destroying an option.
                    if cash-fee-comparison >= max(p.need for p in feasible):
                        bids.append((scale/fee, origin, indexes, fee))
                if not bids:
                    reason = 'price_or_reserve'
                    break
                _, origin, indexes, fee = max(bids)
                o = unresolved[indexes[0]]
                ok, curve, _, debit = pay('verify_use', lambda m: self._use_replay(o, m),
                                           max(p.need for p in feasible)+comparison, fee, dict(origin=origin))
                if not ok or debit != fee:
                    raise AssertionError('quoted replay was not executable')
                f['checked'].append([origin, indexes, fee, curve[0], math.fsum(curve)])
                for i in indexes:
                    known[i] = signed_score(math.fsum(curve[:rows[i][1]]))
                    del unresolved[i]
                if f['reuse'] != 'cold':
                    if selective or form_mode or f['reuse'] == 'project':
                        o.payload['scores'] = prefix_scores(curve)
                        o.payload.pop('curve', None)
                    else:
                        o.payload['curve'] = curve
                        o.payload.pop('scores', None)
                    # Preserve the immutable origin, not a duplicate warm state.
                    # Only the cut control still needs the cold path.
                    if f['reuse'] not in ('cut', 'select_cut'):
                        if 'scores' in o.payload:
                            o.payload = {k: o.payload[k] for k in ('role', 'source', 'span', 'scores')}
                        else:
                            del o.payload['state'], o.payload['theta']
                    self.material.publish(o)
            if form_mode:
                f['keep'] = self._formation(f, menu, best, feasible, known, comparison, pay, feasible_cutoff)
                if f['keep']:
                    f.update(state=s_after.tolist(), theta=[theta.tolist(), candidate.tolist()])
            f.update(pending={str(i): o.origin for i, o in unresolved.items()},
                     estimates={str(i): str(v) for i,v in known.items()}, common=common,
                     reason=reason, regret=str(regret), edit=best.edit, need=best.need,
                     early=best.source, width=best.width,
                     request=[best.source, best.width], stage='early' if best.width else 'reveal')
            refine_fee = int(f.get('renewal_fee', 0)) + int(f.get('formation', {}).get('fee', 0))
            self._sign_program(f, best, origin='P0', refine=dict(status='complete', fee=refine_fee))

        def _settle_paired_projection(self,f,current):
            """A previously purchased conditional computation is usable only
            when that exact successor has arrived. No imaginary visits, no
            newly minted case and no duplicate of an ordinary paid replay.
            """
            rec=f['formation'].get('active_complete') or {}
            claim=(rec.get('evidence') or {}).get('paired')
            if (not claim or current is None or not f['complete'] or len(f['tickets'])!=1
                    or rec.get('selected')!=rec.get('actual_word')
                    or not any(rec.get('selected') in twins for twins in claim['twins'])):
                return
            tid,q,data=current
            if f['tickets'][0]!=[tid,len(data)] and tuple(f['tickets'][0])!=(tid,len(data)):
                return
            if [q['source'],len(data)]!=list(f['goal']):
                return
            detail=dict(ticket=f['seed'],reader=tid,proof=claim['key'])
            def bind(meter):
                meter.spend(1,'projection_parent')
                row=self.c.execute("""SELECT seq,json_extract(detail,'$.closed_word_evidence.paired_projection')
                    FROM lease WHERE kind='future-use' AND fee>0
                    AND json_extract(detail,'$.step')='renew_solve'
                    AND json_extract(detail,'$.ticket')=?
                    AND COALESCE(json_extract(detail,'$.aborted'),0)=0
                    AND COALESCE(json_extract(detail,'$.burn_reconciled'),0)=0
                    ORDER BY seq DESC LIMIT 1""",(f['seed'],)).fetchone()
                if not row or not row[1]:
                    return
                proof=json.loads(row[1])
                if digest(pack(proof))!=claim['key'] or proof['seed']!=f['seed']:
                    return
                detail.update(parent=int(row[0]))
                meter.spend(2,'projection_schedule')
                identity=self.c.execute("""SELECT c.settle_version,c.reason,c.theta_before,
                    c.theta_after,c.grad,t.request FROM credit c JOIN ticket t ON t.id=c.ticket
                    WHERE c.ticket=?""",(f['seed'],)).fetchone()
                bound=self._credit_intervention(identity) if identity else None
                if not bound:
                    return
                edit,before,proposal,after=bound
                applied=int(edit[-1])
                frozen=self.c.execute('SELECT theta FROM frozen WHERE ticket=?',(tid,)).fetchone()
                if (edit[0]!=q['version'] or int(f['edit'])!=applied
                        or int(self.state()[0]['version'])!=q['version']
                        or not frozen or not np.array_equal(json.loads(frozen[0]),after)
                        or proof['theta']!=[digest(P.array(x).hex()) for x in (before,proposal)]
                        or proof['start']!=digest(P.array(self.state()[1]).hex())):
                    return
                meter.spend(1,'projection_contact')
                if proof['packet']!=digest(pack([q['source'],q['prev'],data.hex()])):
                    detail['status']='different_contact'
                    return
                meter.spend(1,'projection_factual_loss')
                actual=self.c.execute("""SELECT byte_val,loss FROM byte_losses
                    WHERE ticket=? ORDER BY pos_in_packet""",(tid,)).fetchall()
                if (bytes(x[0] for x in actual)!=data or not math.isclose(
                        math.fsum(x[1] for x in actual),proof['losses'][applied],
                        rel_tol=1e-12,abs_tol=1e-12)):
                    return
                detail['status']='confirmed'
                return proof['scores']
            ok,scores,_,fee=self.material.produce_metered_irreversible(
                'confirm_projection','future-use',0,0,0,int(self.state()[0]['wallet']),
                Stock(0,max(P.SAFE,int(f['reserve']))),1,WORK_UNITS_PER_CASH,self.charge,
                bind,detail=detail)
            rec['postuse']=dict(status=detail.get('status','unresolved'),fee=fee)
            if not ok or not scores:
                return
            # Same empirical distribution and duplicate key as form_now.
            settled=f.setdefault('settled_postuse',[])
            if not any(x['origin']==f['seed'] for x in settled):
                settled.append(dict(origin=f['seed'],proposal=f['proposal'],direction=f['direction'],
                    source=q['source'],span=len(data),scores=scores,prob='1',
                    projection_parent=detail['parent'],reader=tid))
            sk=pack([f['proposal'],f['direction'],q['source']])
            f.setdefault('censor_streaks',{})[sk]=0

        def _finish_future(self, f, current=None):
            src, n = f['goal']
            got = self.c.execute('SELECT offset FROM cursor WHERE source=?', (src,)).fetchone()
            f['covered'] = min(n, (int(got[0]) if got else 0)-f['starts'][src])
            f['complete'] = f['covered'] == n
            if f['complete']:
                # The cursor alone is not evidence. The exact settled positions must
                # belong to this execution (the last receipt is still in transaction).
                counted = sum(self.c.execute(
                    'SELECT COUNT(*) FROM byte_losses WHERE ticket=? AND source=? '
                    'AND byte_offset>=? AND byte_offset<?',
                    (ticket, src, f['starts'][src], f['starts'][src]+n)
                ).fetchone()[0] for ticket, _ in f['tickets'])
                if counted != n:
                    raise ValueError('unbacked use')
            if f['complete'] and f['keep']:
                o = self._use_case(f, src, n, f['tickets'])
                if f.get('formation',{}).get('choice') == 'now':
                    fee = replay_fee(o.payload, WORK_UNITS_PER_CASH)
                    if fee > f['formation']['work_reserve']:
                        raise ValueError('suffix outside reserved work')
                    projection={}
                    ok, curve, _, debit = self.material.produce_metered_irreversible(
                        'form_now', 'future-use', 0, 0, 0, self.state()[0]['wallet'],
                        Stock(0, f['reserve']), fee, WORK_UNITS_PER_CASH, self.charge,
                        lambda m: self._use_replay(o, m, current, publish_observations=True,
                                                  projection_detail=projection),
                        detail=dict(ticket=f['seed'],projection=projection))
                    if not ok or debit != fee:
                        raise AssertionError('missing prepaid suffix')
                    o.payload = dict(role='use_case', source=src, span=n, scores=prefix_scores(curve))
                    f['formation']['settled_fee'] = debit
                    if f.get('reuse') in RENEWAL_MODES:
                        settled = list(f.get('settled_postuse', []))
                        if all(item.get('origin') != f['seed'] for item in settled):
                            exp_info = f['formation'].get('explore')
                            sel_prob = exp_info['prob'] if (exp_info and src in exp_info.get('sources', ())) else '1'
                            settled.append(dict(
                                origin=f['seed'], proposal=f['proposal'], direction=f['direction'],
                                source=src, span=int(n), scores=o.payload['scores'], prob=sel_prob,
                                **projection,
                            ))
                            if exp_info and src in exp_info.get('sources', ()):
                                f['explore_spent'] = int(f.get('explore_spent', 0)) + 1 + debit
                        f['settled_postuse'] = settled
                        streaks = dict(f.get('censor_streaks', {}))
                        streaks[pack([f['proposal'], f['direction'], src])] = 0
                        f['censor_streaks'] = streaks
                        emp_means = f['formation'].get('emp_means', {}).get(src)
                        if emp_means:
                            idx_len = min(len(emp_means), max(1, n // N_BLOCK)) - 1
                            pred_sc = Fraction(emp_means[idx_len])
                            real_sc = Fraction(o.payload['scores'][idx_len])
                            f['formation']['forecast_error'] = str(abs(real_sc - pred_sc))
                if self.renewal and self.common_material_admission and f.get('reuse') in RENEWAL_MODES:
                    # The fulfilled in-flight continuation gives up its own
                    # slot to the generated product, not a second allocation.
                    if not self._replace_optional(('future:active',), (o,)):
                        raise ValueError('completed future product outside reserved material population')
                else:
                    self.material.publish(o)
            elif f['complete'] and f.get('formation'):
                # No older estimate may masquerade as the latest observation.
                self.material.release('continuation', self._use_key(f, src)[0])
                if f.get('reuse') in RENEWAL_MODES:
                    streaks = dict(f.get('censor_streaks', {}))
                    sk = pack([f['proposal'], f['direction'], src])
                    streaks[sk] = int(streaks.get(sk, 0)) + 1
                    f['censor_streaks'] = streaks
                    self._settle_paired_projection(f,current)
            if f.get('formation') and f.get('reuse') in RENEWAL_MODES:
                f['formation']['role_costs'] = self.compute_five_role_costs(f['seed'])
            self.material.release('continuation', 'future:active')
            for k in ('state', 'theta'):
                f.pop(k, None)
            f['stage'] = 'done'
            self.c.execute('INSERT INTO future_receipt VALUES(?,?)', (f['seed'], pack(f)))

        def reveal_future(self, seed, source, length):
            """A later public mark restricts the same program. Repeating a mark is idempotent."""
            self.reconcile_unsettled_burns()
            self.material.clear_pending_burns()
            self.c.execute('BEGIN IMMEDIATE')
            try:
                f = self.future()
                if f is None or f['seed'] != seed:
                    row = self.c.execute('SELECT detail FROM future_receipt WHERE seed=?', (seed,)).fetchone()
                    if not row:
                        raise ValueError('unmatched use')
                    f = json.loads(row[0])
                if f['stage'] in ('late', 'done'):
                    if f['goal'] != [source, length]:
                        raise ValueError('conflicting use')
                else:
                    if f['stage'] != 'reveal' or [source, length] not in [r[:2] for r in f['rows']]:
                        raise ValueError('use not yet public or outside announced support')
                    f['goal'] = [source, length]
                    late, _ = contact_outcome(f['early'], int(f['width']), int(f['early_bytes']), source, length)
                    prog = f.get('program')
                    if prog is None:
                        allow_late = bool(late and f['reason'] != 'budget')
                    elif not late:
                        allow_late = False
                    else:
                        dim = self.medium()[3].shape[1]
                        shadow = self.medium()[0]['shadow'] is not None
                        leaf_guard, _ = contact_fees(P, dim, late, late, shadow=shadow)
                        leaf_need = int(f['reserve']) + int(leaf_guard)
                        wallet_now = int(self.state()[0]['wallet'])
                        if not prog.get('funded'):
                            prog['late_refused'] = 'unfunded'
                            allow_late = False
                        elif wallet_now < leaf_need:
                            prog['late_refused'] = 'wallet_below_leaf_need'
                            allow_late = False
                        else:
                            allow_late = True
                            branch_row = next((b for b in prog.get('branches', ()) if b[0] == f['early_bytes']), None)
                            goal_idx = next((idx for idx, r in enumerate(f['rows']) if r[:2] == [source, length]), None)
                            in_branch = (
                                branch_row is not None and goal_idx is not None
                                and any(item[0] == goal_idx and item[1] == late for item in branch_row[2])
                            )
                            if not in_branch:
                                prog['recertified'] = True
                    if allow_late:
                        f.update(stage='late', request=[source, late])
                        self._publish_future(f)
                    else:
                        self._finish_future(f)
                self.c.commit()
                self.material.mark_committed_burns()
                return f['stage']
            except BaseException:
                self.c.rollback()
                self.material.clear_pending_burns()
                self.reconcile_unsettled_burns()
                raise

        def _advance_future(self, f, t, q, data, theta, cand):
            if f['cut'] != q['version'] or f['cut'] != self.state()[0]['version']:
                raise ValueError('stale use')
            f['cut'] += 1
            self._future_admission = (t, False)
            if f['stage'] == 'proposal':
                if t != f['seed']:
                    raise ValueError('wrong proposal')
                if not data:
                    self.material.release('continuation', 'future:active')
                    return
                tail, _ = self.resolve_duty_tail_stock_metered(
                    t, q['version'], self.causal_source_belief(q['source']), allow_charge=False)
                if self.medium()[3].shape[1] == 1:
                    # The inherited plan charges two units per historical operation.
                    # At most two further contacts before this use terminates.
                    front = q['version']
                    arch = self.archive_row(front)
                    expires = arch is not None and front+3-arch['front'] > U.LEASE
                    work, _, _ = self.plan_use(dict(front=front), cut=expires)
                    promised = work + sum(2*n+1 for n in (len(data), max(r[1] for r in f['rows']), N_BLOCK))
                    tail = Stock(0, P.SAFE + U.READOUT + U.ARCHIVE + 2*promised)
                self._receipt_relation_candidate(t,q,data,theta,q['version'],tail)
                self._select_future(f, q, self._use_state, theta, cand, max(P.SAFE, tail.cash))
                signed = f['program']
                # Admission is execution of the already selected public
                # word, not another role-specific decision. Reject a
                # mismatch before the inherited commit can edit theta.
                if (signed['action'] != [f['early'], f['width'], f['edit']]
                        or signed['cut'] != f['cut']):
                    raise ValueError('future edit differs from signed successor')
                self._future_admission = (t, bool(signed['action'][2]))
                receipt=getattr(self,'_receipt_settlement',None)
                if receipt is not None and receipt[0]==t:
                    # Active plan already owns its material word, future
                    # contact branches and edit. Bind that same final edit
                    # to the common actual settlement authority.
                    self._settlement_choice=dict(ticket=t,cut=int(q['version']),
                        edit=bool(signed['action'][2]),refund=receipt[1].refund,
                        protected_cash=int(f['reserve']),action=list(signed['action']),
                        program_need=int(signed['need']),active=True,
                        resource_word=receipt_resource_signature(next(term.steps for term in
                            native_edit_terms(receipt[1]) if term.name==('apply' if signed['action'][2] else 'skip'))))
                    signed['receipt_settlement']=dict(refund=receipt[1].refund,
                        editable=receipt[1].editable,edit=bool(signed['action'][2]),
                        physical_edit_debit=receipt[1].cash_debit(bool(signed['action'][2])),
                        economic_edit_fee=P.EDIT*int(bool(signed['action'][2])))
            else:
                if (f['stage'] not in ('early', 'late') or
                        [q['source'], q['n']] != f['request']):
                    raise ValueError('unplanned receipt')
                if f['keep'] and theta.tolist() != f['theta'][int(f['edit'])]:
                    raise ValueError('wrong schedule')
                f['tickets'].append([t, len(data)])
                if f['stage'] == 'late':
                    self._finish_future(f, current=(t,q,data))
                    return
                self._check_contact(f,t,q,data,theta)
                f.update(stage='reveal', early_bytes=len(data))
            self._publish_future(f)

        # --- LC16 Variable Read Planning (`interface_plan`) ---

        def choose_read_blocks(self, source: str, wallet_now: int, tail_cash: int) -> tuple[int, int]:
            arm, _ = self.config()
            _p_vec, b_iface = self.current_interface_belief()
            if arm in ('fixed_8b', 'base', 'old_feedback'):
                return 1, b_iface

            rules, _ = self.certified_rules()
            has_rule = bool(rules)
            op_per_block = 7 if has_rule else 10
            avail = max(0, int(wallet_now) - int(tail_cash))
            medium, _, _, basis = self.medium()

            def reserve(blk):
                n = blk*N_BLOCK
                return contact_fees(P, basis.shape[1], n, n, shadow=medium['shadow'] is not None)[0]

            def iface_menu(b_val: int):
                p_wide = Fraction(b_val, BELIEF_SCALE)
                p_short = Fraction(BELIEF_SCALE - b_val, BELIEF_SCALE)
                out = {}
                for blk in (1, 2, 3):
                    n_bytes = blk * N_BLOCK
                    est_fee = P.BASE + P.BYTE * n_bytes + 2 * (1 + op_per_block // 5)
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
            ctx = {'role': 'interface_plan', 'rule_ready': has_rule, 'belief': int(b_iface)}
            if arm == 'unified_full':
                art = self.material.consume_artifacts(
                    'interface_plan', UNIFIED_BODY_MODEL, ctx, Stock(self.active_rights(0), avail + P.SAFE),
                    expected_evidence_version=ev_ver,
                )
                if art['valid']:
                    c_hit = art['valid'][0][0].payload.get('cert')
                    if c_hit is not None:
                        chosen_blk = int(c_hit['action'].split(':')[1])
                        if avail >= reserve(chosen_blk):
                            return chosen_blk, b_iface

            owns_txn = not self.c.in_transaction
            if owns_txn:
                self.c.execute('BEGIN IMMEDIATE')
            try:
                consumes_rel = []
                if arm == 'unified_full' and has_rule:
                    rel_art = self.material.consume_artifacts(
                        'relation_rule', REL_MODEL, {'role': 'relation_rule', 'generator': REL_MODEL},
                        Stock(self.active_rights(0), wallet_now),
                    )
                    consumes_rel = rel_art['consumes']

                iface_detail=dict(source=source,belief=b_iface,rule=has_rule)
                def _emit_iface(meter: ComputeMeter):
                    cert = certify_public_tree_metered(
                        iface_menu, act_order, b_iface, P.SAFE, ev_ver, f'iface:{int(has_rule)}',
                        meter=meter, extra_anchor=(arm == 'unified_full'),
                    )
                    if arm == 'unified_full':
                        retiring = []
                        for old_o in self.continuations('interface_plan'):
                            old_c = old_o.payload.get('cert')
                            if old_c is not None and old_c.get('evidence_version') != ev_ver:
                                retiring.append(old_o.key)
                            elif old_c is not None:
                                cand_c, did_m = merge_value_safe_region(cert, old_c)
                                if did_m or (cand_c['menu_sig'] == old_c.get('menu_sig') and cand_c['lo'] == old_c['lo'] and cand_c['hi'] == old_c['hi']):
                                    retiring.append(old_o.key)
                                    cert = cand_c
                        dom = {
                            'role': {'eq': 'interface_plan'},
                            'rule_ready': {'eq': has_rule},
                            'belief': {'interval': [int(cert['lo']), int(cert['hi'])]},
                        }
                        org = Organization(
                            'continuation',
                            f'iface:{int(has_rule)}:{cert["lo"]}:{cert["hi"]}:{cert["action"]}',
                            UNIFIED_BODY_MODEL, dom, 0, int(cert['need']),
                            dict(role='interface_plan', makes=RIGHT_IFACE_PLAN, cert=cert, consumes=consumes_rel),
                            f'iface:{b_iface}', int(self.state()[0]['version']),
                        )
                        # The paid current read decision remains usable even
                        # if the optional durable copy cannot be admitted.
                        self._replace_optional(retiring, (org,),meter=meter,detail=iface_detail)
                    return int(cert['action'].split(':')[1])

                ok, chosen_blk, _meter, _fee = self.material.produce_metered_irreversible(
                    'plan_interface_read', 'iface-plan', 0, RIGHT_IFACE_PLAN,
                    self.active_rights(int(self.state()[0]['version'])),
                    wallet_now, Stock(0, max(tail_cash, P.SAFE+reserve(1))), 4, WORK_UNITS_PER_CASH,
                    lambda k, f, d: self.charge(k, f, d), _emit_iface,
                    detail=iface_detail,
                )
                if owns_txn:
                    self.c.commit()
                    self.material.mark_committed_burns()
                if ok and chosen_blk is not None:
                    if int(self.state()[0]['wallet']) >= max(P.SAFE, tail_cash)+reserve(chosen_blk):
                        return chosen_blk, b_iface
            except BaseException:
                self.material.clear_pending_burns()
                if owns_txn and self.c.in_transaction:
                    self.c.rollback()
                self.reconcile_unsettled_burns()
                raise

            return 1, b_iface

        # --- LC13 deterministic duty pull (no policy organization) ---

        def _paid_terminal_policy_receipt(self,o,meter):
            # Same paid material binding used by both regeneration and
            # capacity pressure; a retained certificate is not its receipt.
            cert=o.payload.get('cert',{})
            if (o.model != UNIFIED_BODY_MODEL or cert.get('action')!='skip'
                    or 'value_vector' not in cert):
                return None
            meter.spend(1,'policy_proof_receipt')
            paid=self.c.execute(
                "SELECT l.seq FROM lease l WHERE l.kind='cond-compile' "
                "AND l.fee>0 AND json_extract(l.detail,'$.ticket')=? "
                "AND COALESCE(json_extract(l.detail,'$.aborted'),0)=0 "
                "AND COALESCE(json_extract(l.detail,'$.burn_reconciled'),0)=0 "
                "AND EXISTS(SELECT 1 FROM json_each(l.detail,'$.published') "
                "WHERE value=?) ORDER BY l.seq DESC LIMIT 1",
                (o.origin,digest(o.content()))).fetchone()
            return None if paid is None else paid[0]

        def _regenerable_capacity(self, managed, meter, limit):
            # Only already paid, stale, exact regeneration equivalents.
            # This is a sufficient release witness, not a role ranking.
            ev=self._evidence_version_digest()
            managed=set(managed)
            candidates=[o for o in self.continuations('edit_policy') if o.key not in managed
                        and o.payload.get('cert',{}).get('evidence_version')!=ev]
            if not limit or len(candidates)<2 or meter.remaining_active < 2*len(candidates):
                return ()
            retained,keys={},{}
            for o in candidates:
                meter.spend(1,'policy_proof_candidate')
                cert=o.payload.get('cert',{})
                signature=terminal_edit_regeneration_key(cert)
                if signature is None:
                    continue
                receipt=self._paid_terminal_policy_receipt(o,meter)
                if receipt is not None:
                    retained[o.key]=(o,receipt)
                    keys[o.key]=signature
            kept,edges=compact_stale_policy_parents(retained,keys)
            by_digest={digest(o.content()):k for k,(o,_) in retained.items() if k not in kept}
            return tuple(dict(edge,key=by_digest[edge['released']]) for edge in edges[:limit])

        def _replace_optional(self, retiring, products, *, meter=None, detail=None, reserved_slots=0):
            # Same capacity admission for a proof, interface law, relation
            # law or counterfactual state. No role has a reserved quota.
            if self.renewal and self.common_material_admission:
                retiring,products=tuple(retiring),tuple(products)
                incoming={o.key for o in products}
                managed=set(retiring)|incoming
                limit=PHYS_MAX_CONTINUATIONS-int(reserved_slots)
                if limit<0:
                    return False
                shortage=max(0,len(incoming)-self.material.replacement_room(
                    'continuation',managed,limit))
                # A signed whole receipt has already selected its population
                # effect. A subsequent producer may replace its own declared
                # products, but must not discover extra cross-role retirements
                # after that selection. Failed admission consumes paid work,
                # not an unselected release of an unrelated organization.
                chosen=getattr(self,'_settlement_choice',None)
                sealed=chosen is not None and ('complete_optional' in chosen or chosen.get('active'))
                edges=self._regenerable_capacity(managed,meter,shortage) if (shortage and not sealed
                        and meter is not None and detail is not None) else ()
                if shortage>len(edges):
                    return False
                ok=self.material.replace_group('continuation',retiring+tuple(e['key'] for e in edges),products,
                                               limit)
                if ok and edges:
                    detail['capacity_regeneration_releases']=list(edges)
                return ok
            for key in retiring:
                self.material.release('continuation', key)
            for o in products:
                self.material.publish(o)
            return True

        def _byte_rent(self) -> int:
            arm, _ = self.config()
            if arm != 'unified_full':
                return 0
            return payload_rent(self.material.payload_bytes('continuation'))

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

        def _duty_menu_builder(
            self, work_bucket: int, max_ticket_work: int, rem_tickets: int,
            future_grants: int, horizon_work: int, grant_obs: int,
            round_base_cost: int, in_round_hold: int, has_policy: bool,
            src_pair: tuple[str, str],
        ):
            # Historical tree oracle retained for regression only. The live
            # reserve below is its exact single-action resource projection.
            def _multi_round_tail_menu(rounds_left: int, terminal_debit: int, r_cost: int):
                if rounds_left <= 0:
                    return {
                        'protect_duty': [
                            ['fulfill', Fraction(1), Fraction(1), P.SAFE + terminal_debit, terminal_debit, None]
                        ]
                    }

                # Every recursive child is a single deterministic action:
                # x_{k+1} = max(0, x_k + r_cost - grant_obs), x_0 = terminal_debit.
                # The nonnegative terminal and constant increment imply its
                # exact closed form; retain the original menu/guard/debit.
                eff_debit = max(0, terminal_debit + rounds_left * (r_cost - grant_obs))
                return {
                    'protect_duty': [
                        ['round', Fraction(1), Fraction(0), P.SAFE + eff_debit, eff_debit, None]
                    ]
                }

            s0, s1 = src_pair

            def menu_at(b: int):
                p_0 = Fraction(b, BELIEF_SCALE)
                p_1 = Fraction(BELIEF_SCALE - b, BELIEF_SCALE)
                edges = []
                terminal_debit = min(P.CAP - P.SAFE, 2 * horizon_work + U.READOUT + U.ARCHIVE + in_round_hold)
                for src, prob in ((s0, p_0), (s1, p_1)):
                    if prob == 0:
                        continue
                    edit_allowance = max(1, rem_tickets) * P.EDIT
                    r_cost = max(0, round_base_cost)
                    current_work = work_bucket + rem_tickets * max_ticket_work
                    current_debit = 2 * current_work + U.READOUT + U.ARCHIVE
                    current_guard = P.SAFE + current_debit + edit_allowance
                    child_fn = (lambda fl=future_grants, td=terminal_debit, rc=r_cost:
                                _multi_round_tail_menu(fl, td, rc))
                    edges.append([src, prob, Fraction(1), current_guard, 0, child_fn])
                return {'protect_duty': edges}

            return menu_at

        def resolve_duty_tail_stock_metered(
            self, t: str | None, cut: int, belief_b: int, allow_charge: bool = True,
        ) -> tuple[Stock, dict]:
            arm, _ = self.config()
            if arm in ('base', 'old_feedback', 'fixed_8b'):
                return Stock(0, P.SAFE + 200), dict(mode='legacy_200', need=P.SAFE + 200, hit=False)

            pending_req = self.c.execute(
                "SELECT * FROM obligation WHERE status='pending' ORDER BY rowid LIMIT 1"
            ).fetchone()
            if pending_req is not None:
                work, _, _ = self.plan_use(pending_req)
                exact_need = P.SAFE + 2 * int(work) + U.READOUT + U.ARCHIVE
                return Stock(0, exact_need), dict(mode='pending_obligation', need=exact_need, hit=False)

            # Use the same work identity as U.Use.fulfill. A live full Jet
            # discharges the historical replay obligation for every later span.
            if self.medium()[3].shape[1] == 2:
                return Stock(0, P.SAFE + U.READOUT), dict(mode='resident_trace', hit=False)

            # Bind the actual derivative readout contract, including policy='cut'.
            # Do not give the duty a discount from an archive it cannot use.
            work_settled, start, _ = self.plan_use(dict(front=cut))
            has_arch = start > 0
            max_req_n = int(self.c.execute('SELECT COALESCE(MAX(n), 8) FROM events').fetchone()[0] or 8)
            one_ticket_work = 2 * max_req_n + 1

            inflight_rows = self.c.execute(
                'SELECT ticket.request FROM slot JOIN ticket ON slot.ticket=ticket.id'
            ).fetchall()
            inflight_other = max(0, len(inflight_rows) - (1 if t is not None else 0))
            n_sources = max(1, int(self.c.execute('SELECT COUNT(*) FROM cursor').fetchone()[0] or 2))
            last_grant_seq = self.c.execute("SELECT COALESCE(MAX(seq), 0) FROM ledger WHERE kind='grant'").fetchone()[0]
            settled_since_grant = int(self.c.execute(
                "SELECT COUNT(*) FROM ledger WHERE seq>? AND kind='refund'", (last_grant_seq,),
            ).fetchone()[0])
            rem_unissued = max(0, n_sources - settled_since_grant - len(inflight_rows))
            rem_tickets = inflight_other + rem_unissued + (1 if t is not None else 0)

            tickets_since_start = max(0, cut - start)
            half_lease_tickets = U.LEASE // 2
            if has_arch:
                expiry_tickets = start + U.LEASE + n_sources
                rem_lease_rounds = max(0, (U.LEASE - tickets_since_start) // n_sources)
                horizon_tickets = expiry_tickets
                future_grants = rem_lease_rounds
            else:
                horizon_tickets = max(tickets_since_start + rem_tickets, half_lease_tickets)
                future_grants = max(0, (horizon_tickets - tickets_since_start - rem_tickets) // n_sources)
            horizon_work = horizon_tickets * one_ticket_work
            grant_obs, per_ticket_cost = self._observed_grant_and_ticket_cost(max_req_n)
            in_round_hold = int(P.reserve(max_req_n) * 2)
            round_base_cost = n_sources * per_ticket_cost

            # This exact resource projection has no action choice or posterior
            # dependence. It is not a free planning oracle. Both callers use
            # the same rule, even without funds for the former certificate.
            # Preserve the fully solved MODEL floor; no CAP clamp on its result.
            work_bucket = ((work_settled + one_ticket_work - 1) // one_ticket_work) * one_ticket_work
            terminal_debit = min(P.CAP - P.SAFE, 2 * horizon_work + U.READOUT + U.ARCHIVE + in_round_hold)
            future_debit = max(0, terminal_debit + max(0, future_grants) * (max(0, round_base_cost) - grant_obs))
            current_guard = P.SAFE + 2 * (work_bucket + rem_tickets * one_ticket_work) + U.READOUT + U.ARCHIVE + max(1, rem_tickets) * P.EDIT
            tail = Step('duty_tail', 0, Phase(P.SAFE + future_debit, future_debit), 0, lambda: None).pull(Stock(0, P.SAFE))
            need_cash = Step('protect_duty', 0, Phase(current_guard, 0), 0, lambda: None).pull(tail).cash
            return Stock(0, need_cash), dict(mode='duty_direct_pull', need=need_cash, hit=False)

        def enough(self, fee, cut=None):
            v_cut = int(cut if cut is not None else self.state()[0]['version'])
            tail, _ = self.resolve_duty_tail_stock_metered(None, v_cut, 0, allow_charge=False)
            req = Step('check', 0, Phase(int(fee), int(fee)), 0, lambda: None).pull(tail)
            return Stock(0, int(self.state()[0]['wallet'])).covers(req)

        @staticmethod
        def _verification_can_continue(is_applied: int, observed_count: int) -> bool:
            """The existing shadow observation contract has a terminal count.
            Applied edits may still be queried by a new source. Never infer
            their termination from the currently known source alphabet.
            """
            return bool(is_applied) or int(observed_count) < 2

        def _terminal_continuation_word(self,cut: int):
            # A proved terminal calling right is not an economic bid.
            # Return a pure material effect at the actual causal cut;
            # no mutation is needed to derive its successor.
            retiring=[]
            # Shared terminal release; preserve earlier pending frontiers.
            expiry_cut = cut
            if self.renewal and self.common_material_admission:
                pending = self.c.execute(
                    "SELECT MIN(CAST(json_extract(request,'$.version') AS INTEGER)) FROM ticket WHERE status='pending'"
                ).fetchone()[0]
                if pending is not None:
                    expiry_cut = min(cut,int(pending))
            # Generated operators share the lifetime of their proof. Already
            # compiled ticket slots are immutable and do not read this link.
            seeds = {digest(o.content()) for o in self.continuations('relation_rule')}
            for o in self.continuations('change_method'):
                if o.domain.get('seed', {}).get('eq') not in seeds:
                    retiring.append(o.key)
            # Old duty certificates are no longer executable dependencies.
            # Retire them in the existing normal-settlement transaction, not
            # by deleting historical leases, receipts or in-flight future work.
            for o in self.continuations('duty_plan'):
                retiring.append(o.key)
            for o in self.continuations('alt_state'):
                front = int(o.payload['front'])
                v_edit = int(o.payload['edit'])
                seen_readers = int(self.c.execute(
                    "SELECT COUNT(DISTINCT reader_source) FROM evidence WHERE status='observed' AND edit=?",
                    (v_edit,),
                ).fetchone()[0])
                cnt_edit = int(self.c.execute(
                    "SELECT COUNT(*) FROM evidence WHERE status='observed' AND edit=?",
                    (v_edit,),
                ).fetchone()[0])
                # V21.33 actual-use retention / V20 terminal production:
                # do not retain a shadow that no legal future verification
                # can select. Existing historical receipts remain untouched.
                legacy_terminal = (seen_readers >= 2 and cnt_edit >= 3
                                   and not (self.renewal and self.common_material_admission))
                if (not self._verification_can_continue(o.payload['applied'], cnt_edit)
                        or legacy_terminal or (expiry_cut - front > U.LEASE)):
                    retiring.append(o.key)

            if self.renewal and self.common_material_admission:
                # A full population is not evidence that its oldest
                # non-policy product has no reachable use. Admission is
                # checked by each real replacement, not this age trim.
                return self.material.word('continuation',retiring)
            protected_roles = ('edit_policy', 'relation_rule')
            non_policy = [
                o for o in self.material.rows('continuation')
                if o.key not in retiring and o.domain.get('role', {}).get('eq') not in protected_roles
            ]
            n_prot = sum(
                1 for o in self.material.rows('continuation')
                if o.key not in retiring and o.domain.get('role', {}).get('eq') in protected_roles
            )
            keep_non_pol = max(4, PHYS_MAX_CONTINUATIONS - n_prot)
            for o in non_policy[keep_non_pol:]:
                retiring.append(o.key)
            return self.material.word('continuation',retiring)

        def _prune_uneconomical_continuations(self, cut: int):
            # Mandatory normalization only. Optional economic retirement
            # remains in the selected generation word. One atomic emission.
            word=self._terminal_continuation_word(cut)
            if word and not self.material.apply_word('continuation',word):
                raise ValueError('terminal continuation word rejected')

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

        def _relation_producer_eligible(self,data):
            arm,_=self.config()
            return (arm in ('unified_full','fixed_belief_950') and bool(data)
                    and not self.certified_rules()[0])

        def _policy_producer_eligible(self):
            arm,_=self.config()
            return arm in ('unified_full','unified_cut')

        def _maybe_certify_relation(self, t: str, q: dict, data: bytes, theta_frozen: np.ndarray, cut: int, tail: Stock):
            if not self._relation_producer_eligible(data):
                return
            wallet_now = int(self.state()[0]['wallet'])

            rel_detail=dict(ticket=t,cut=cut)
            def _emit_rel(meter: ComputeMeter):
                rules, b1_rules, cert_info = certify_gate_relation_v6(
                    q['source'], q['prev'], data, theta_frozen, P, meter=meter,
                )
                org = Organization(
                    'continuation', 'rel:native', REL_MODEL,
                    {'role': {'eq': 'relation_rule'}, 'generator': {'eq': REL_MODEL}},
                    0, 0,
                    dict(role='relation_rule', makes=RIGHT_REL_RULE, rules=rules, b1_rules=b1_rules, certificate=cert_info),
                    t, cut,
                )
                return rules if self._replace_optional((), (org,),meter=meter,detail=rel_detail) else None

            self.material.produce_metered_irreversible(
                'certify_relation', 'rel-cert', 0, RIGHT_REL_RULE,
                self.active_rights(cut), wallet_now, tail,
                MAX_STEP_ESCROW, WORK_UNITS_PER_CASH,
                lambda k, f, d: self.charge(k, f, d), _emit_rel,
                detail=rel_detail,
            )

        def _update_edit_policies_metered(self, t: str, cut: int, belief_b: int, tail: Stock, *, reserved_slots=0):
            if not self._policy_producer_eligible():
                return

            ev_ver = self._evidence_version_digest()
            wallet_now = int(self.state()[0]['wallet'])
            src_pair = self.source_alphabet()[:2]
            src_to_id = {src_pair[0]: 0, src_pair[1]: 1}
            id_to_src = {0: src_pair[0], 1: src_pair[1]}
            pcls_to_id = {'init': 0, 'ascii': 1, 'utf8': 2}
            id_to_pcls = {0: 'init', 1: 'ascii', 2: 'utf8'}
            dir_to_id = {'d0_pos': 0, 'd0_neg': 1}
            id_to_dir = {0: 'd0_pos', 1: 'd0_neg'}

            prior_clashes = []
            consumes_refs = []
            # Legacy compiler preserves the old replicated material.
            if not self.renewal:
                for o in self.continuations('edit_policy'):
                    prior_clashes.extend(o.payload.get('rejected_clashes', []))
                if prior_clashes:
                    for o in self.continuations('edit_policy'):
                        consumes_refs.append(dict(role='edit_policy', key=o.key, digest=digest(o.content())))
            # Old counterexamples are data for a fresh proof, never live policy rights.
            uses_rights = 0

            compile_detail = dict(ticket=t, cut=cut, ev_ver=ev_ver)
            demands = []

            def bind_policy_cell(meter, s, pc, ed):
                # The same settled-credit origin law used by observation
                # selection, now also the actual certificate's value vector.
                evidence, supports, means, origins = [], {}, {}, set()
                for src in src_pair:
                    meter.spend(1, 'method_use')
                    rows = self._method_samples((s, pc, ed), src, cut=cut)
                    meter.spend(len(rows), 'method_bind')
                    dist, count = self._method_distribution(rows, (s, pc, ed), src)
                    evidence.extend(list(r) for r in rows)
                    ctx = self._current_commit_ctx
                    if (self.condition_cut and ctx and ctx[:4]==(t,s,pc,ed)
                            and belief_b in (0,BELIEF_SCALE)
                            and src==src_pair[int(belief_b==0)] and count>=2):
                        # The terminal comparison already has the paid
                        # outcomes. Preserve the two opposing witnesses.
                        meter.spend(1, 'condition_conflict')
                        nets = [net_edit_policy_gain(str(r[-1]),P.EDIT) for r in rows]
                        if min(nets)<0<max(nets):
                            demands.append((t,cut,(s,pc,ed,src),rows,tail))
                    origins.update(r[2] for r in rows)
                    supports[src] = count
                    means[src] = sum((mass * scores[1] for mass, scores, _ in dist), Fraction(0))
                detail = dict(cell=[s, pc, ed], evidence=evidence, support=supports)
                return means, supports, len(origins), detail

            def _emit_compile(meter: ComputeMeter):
                nonlocal prior_clashes, consumes_refs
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

                refuted_certs, admitted_ids, unknown_ids = {}, set(), set()
                fresh_cells = {}
                # Within this single paid generation, quotient the exact
                # menu inputs, not observations or statistical identities.
                # No proof from another evidence version or transaction enters.
                proof_products = {}
                proof_refs = {}
                old_policies = {o.key: o for o in self.continuations('edit_policy')}
                prior_cells = {}
                proof_donors = {}
                regeneration_keys = {}
                if self.renewal:
                    # This is the same paid resident candidate read used
                    # by the proof donor index, not a second population scan.
                    clash_carriers = []
                    for o in old_policies.values():
                        meter.spend(1, 'policy_proof_candidate')
                        if o.payload.get('rejected_clashes'):
                            clash_carriers.append(o)
                        guard = o.payload.get('guard', ())
                        cert = o.payload.get('cert', {})
                        if (o.model != UNIFIED_BODY_MODEL or cert.get('action') != 'skip'
                                or 'value_vector' not in cert):
                            continue
                        # Only actual successfully paid compiler products.
                        paid = self._paid_terminal_policy_receipt(o,meter)
                        if paid is not None:
                            donor = (o, paid)
                            proof_donors.setdefault(pack(cert['value_vector']), []).append(donor)
                            if len(guard) == 3 and sorted(i for i, _ in guard) == [0, 1, 2]:
                                cell = tuple(v for _, v in sorted(guard))
                                if cert.get('covered_cells', [list(cell)]) == [list(cell)]:
                                    prior_cells.setdefault(cell, donor)
                                    # The paid candidate binding already reads
                                    # this exact certificate. Keep its material
                                    # identity for the partial-publication cut.
                                    regeneration_keys[o.key] = terminal_edit_regeneration_key(cert)
                    prior_clashes, clash_parents = bind_shared_policy_clashes(clash_carriers)
                    # Candidate read is already paid above; the actual
                    # per-cell witness revalidation is still metered by discover.
                    for ref in clash_parents.values():
                        if ref not in consumes_refs:
                            consumes_refs.append(ref)
                need_s0, need_s1 = (belief_b > 0), (belief_b < BELIEF_SCALE)

                def _menu_factory(r0_val: Fraction, r1_val: Fraction):
                    def _menu_at(bv: int):
                        return edit_policy_menu(src_pair, (r0_val, r1_val), bv, P.SAFE, P.EDIT)
                    return _menu_at

                partial = False
                try:
                    for s in src_pair:
                        for pc in PREV_CLASSES:
                            for ed in EDIT_DIRS:
                                cid = (src_to_id[s], pcls_to_id[pc], dir_to_id[ed])
                                by_r = stats.get((s, pc, ed), {})
                                c0, m0 = by_r.get(src_pair[0], (0, 0.0))
                                c1, m1 = by_r.get(src_pair[1], (0, 0.0))
                                n_ed = cell_d_edits.get((s, pc, ed), 0)
                                if (need_s0 and c0 == 0) or (need_s1 and c1 == 0) or n_ed < 2 or (c0 + c1 < 3):
                                    unknown_ids.add(cid)
                                    continue
                                policy_detail = None
                                if self.renewal:
                                    means, counts, n_ed, policy_detail = bind_policy_cell(meter, s, pc, ed)
                                    c0, c1 = (counts[src] for src in src_pair)
                                    if ((need_s0 and not c0) or (need_s1 and not c1)
                                            or n_ed < 2 or c0 + c1 < 3):
                                        unknown_ids.add(cid)
                                        policy_detail.update(action='unknown', values={}, unsupported=True)
                                        compile_detail.setdefault('renewal', []).append(policy_detail)
                                        continue
                                    m0, m1 = (means[src] for src in src_pair)
                                    r_0 = net_edit_policy_gain(m0, P.EDIT)
                                    r_1 = net_edit_policy_gain(m1, P.EDIT)
                                else:
                                    r_0 = Fraction(int(round(m0 * QUANT_SCALE)), QUANT_SCALE)
                                    r_1 = Fraction(int(round(m1 * QUANT_SCALE)), QUANT_SCALE)
                                ctx_tag = f'edit_pol:{s}:{pc}:{ed}'
                                extra_anchor = (c0 >= 1 and c1 >= 1)
                                # Source alphabet, belief, safe floor, edit fee,
                                # action order and evidence version are invariant
                                # for this emitter. The remaining full menu inputs
                                # are the two exact rational values and anchor rule.
                                proof_key = (r_0, r_1, extra_anchor)
                                if proof_key in proof_products:
                                    meter.spend(1, 'plan_menu_eval')
                                    m_fn, proof, inherited = proof_products[proof_key]
                                    cert = None if proof is None else dict(proof, context_tag=ctx_tag)
                                    if inherited is not None:
                                        proof_refs[cid] = inherited
                                else:
                                    m_fn = _menu_factory(r_0, r_1)
                                    cert = None
                                    if proof_donors:
                                        meter.spend(1, 'policy_law_lookup')
                                        donors = proof_donors.get(terminal_edit_proof_key(m_fn(belief_b)), ())
                                        # Prefer a local donor if its law and endpoints match.
                                        local = prior_cells.get(cid)
                                        donor = terminal_edit_parent(donors, belief_b, extra_anchor=extra_anchor,
                                                                     local=local, meter=meter)
                                        if donor is not None:
                                            old_o, receipt = donor
                                            cert = rebind_terminal_edit_certificate(
                                                old_o.payload['cert'], m_fn, belief_b, P.SAFE,
                                                ev_ver, ctx_tag, meter, extra_anchor=extra_anchor)
                                            if cert is not None:
                                                ref = dict(role='edit_policy', key=old_o.key,
                                                           digest=digest(old_o.content()))
                                                proof_refs[cid] = ref
                                                compile_detail.setdefault('proof_reuse', []).append(
                                                    dict(cell=list(cid), receipt=receipt,
                                                         transferred=donor != local, **ref))
                                    if cert is None:
                                        cert = certify_public_tree_metered(
                                            m_fn, ('apply', 'skip'), belief_b, P.SAFE,
                                            ev_ver, ctx_tag, meter=meter, extra_anchor=extra_anchor,
                                            required_action='skip',
                                        )
                                    proof_products[proof_key] = (m_fn, cert, proof_refs.get(cid))
                                credible = cert is not None and ((belief_b in (0, BELIEF_SCALE)) or (cert['lo'] < cert['hi']))
                                if policy_detail is not None:
                                    # One value law, one certificate. No second
                                    # independent withdraw/retain menu or wallet
                                    # snapshot for a mutually exclusive future cell.
                                    net = Fraction(belief_b, BELIEF_SCALE)*r_0 + Fraction(BELIEF_SCALE-belief_b, BELIEF_SCALE)*r_1
                                    action = ('retain' if credible and cert['action']=='skip'
                                              else 'withdraw' if net >= 0 else 'unknown')
                                    policy_detail.update(action=action,
                                                         values={'withdraw': str(256*net), 'retain': '0'},
                                                         net_certificate=True)
                                    compile_detail.setdefault('renewal', []).append(policy_detail)
                                if credible and cert['action'] == 'skip':
                                    if self.renewal:
                                        # Pay the exact singleton binding now, so
                                        # this completed product survives a later
                                        # failed attempt at broader condensation.
                                        meter.spend(1, 'policy_singleton_product')
                                    refuted_certs[cid] = dict(cert=cert, menu_fn=m_fn, cnt=c0 + c1, c0=c0, c1=c1, m0=float(m0), m1=float(m1))
                                    fresh_cells[cid] = (cert, m_fn, P.SAFE, str(ev_ver))
                                else:
                                    admitted_ids.add(cid)
                except BudgetExhausted:
                    if not self.renewal or not refuted_certs:
                        raise
                    partial = True
                    # Every not-yet-certified cell remains unknown.
                    unknown_ids.update(
                        (i,j,k) for i in range(2) for j in range(3) for k in range(2)
                        if (i,j,k) not in refuted_certs and (i,j,k) not in admitted_ids)
                publish_units, clashes_used, partial = complete_policy_units(
                    refuted_certs, admitted_ids, unknown_ids, belief_b, P.SAFE, ev_ver,
                    meter, prior_clashes, fresh_cells, partial=partial, allow_partial=self.renewal)
                if self.renewal:
                    compile_detail.update(partial=partial, unknown_cells=[list(c) for c in sorted(unknown_ids)])
                products = []
                for g_item, cell_id, cert_to_use in publish_units:
                    g_list = [[int(idx), int(val)] for idx, val in g_item]
                    g_tag = '_'.join(f'{idx}={val}' for idx, val in g_item)
                    cert_for_merge = dict(cert_to_use, context_tag=f'guard:{g_tag}')
                    for old_o in old_policies.values():
                        old_c = old_o.payload.get('cert')
                        if old_c is not None and old_c.get('context_tag') == cert_for_merge['context_tag']:
                            cert_for_merge, _ = merge_value_safe_region(cert_for_merge, old_c)

                    dom = {'role': {'eq': 'edit_policy'}}
                    for idx, val in g_item:
                        if idx == 0:
                            dom['source'] = {'eq': id_to_src[val]}
                        elif idx == 1:
                            dom['prev_cls'] = {'eq': id_to_pcls[val]}
                        elif idx == 2:
                            dom['edit_dir'] = {'eq': id_to_dir[val]}
                    dom.setdefault('source', {'in': list(src_pair)})
                    dom.setdefault('prev_cls', {'in': list(PREV_CLASSES)})
                    dom.setdefault('edit_dir', {'in': list(EDIT_DIRS)})
                    dom['belief'] = {'interval': [int(cert_for_merge['lo']), int(cert_for_merge['hi'])]}
                    dependencies = [] if partial else list(consumes_refs)
                    inherited_proofs, proof_bindings = [], []
                    for cell in cert_for_merge.get('covered_cells', [list(cell_id)]):
                        ref = proof_refs.get(tuple(cell))
                        if ref is not None:
                            if ref not in dependencies:
                                dependencies.append(ref)
                            if ref not in inherited_proofs:
                                inherited_proofs.append(ref)
                            local = prior_cells.get(tuple(cell))
                            proof_bindings.append(dict(cell=list(cell), parent=ref['digest'],
                                                       transferred=local is None or digest(local[0].content()) != ref['digest']))
                    org = Organization(
                        'continuation',
                        f'policy:{g_tag}:{cert_for_merge["lo"]}:{cert_for_merge["hi"]}',
                        UNIFIED_BODY_MODEL, dom, 0, int(cert_for_merge['need']),
                        dict(
                            role='edit_policy', makes=RIGHT_POLICY_SCOPE,
                            action=cert_for_merge['action'], guard=g_list,
                            cert=cert_for_merge,
                            rejected_clashes=(shared_policy_clash_payload(clashes_used, len(products))
                                              if self.renewal else clashes_used),
                            cut=cut, consumes=dependencies,
                        ),
                        t, cut,
                    )
                    products.append(org)
                    if self.renewal and inherited_proofs:
                        compile_detail.setdefault('proof_parent_edges', []).append(
                            dict(child=digest(org.content()), parents=inherited_proofs, bindings=proof_bindings))
                retained = {}
                if self.renewal and partial:
                    # A stale exact proof is not a live right. Keep at most
                    # one paid parent per uncompleted cell, for later rebinding.
                    # Never retain a contradicted or currently usable policy
                    # through this fallback.
                    retained = {o.key: (o, receipt) for cell, (o, receipt) in prior_cells.items()
                                if cell in unknown_ids
                                and o.payload['cert']['evidence_version'] != ev_ver}
                    retained, released_duplicates = compact_stale_policy_parents(retained, regeneration_keys)
                    if released_duplicates:
                        compile_detail['regenerable_release'] = released_duplicates
                    for item in compile_detail.get('renewal', []):
                        s0, pc0, ed0 = item['cell']
                        if (src_to_id[s0], pcls_to_id[pc0], dir_to_id[ed0]) in unknown_ids:
                            item.update(action='unknown', unfinished=True)
                if self.renewal:
                    # Count actual serialized payloads, not a tariff rebate.
                    actual_bytes = sum(len(pack(o.payload).encode('utf-8')) for o in products)
                    repeated_bytes = sum(len(pack(dict(o.payload, rejected_clashes=clashes_used)).encode('utf-8'))
                                         for o in products)
                    compile_detail.update(
                        clash_material=dict(witnesses=len(clashes_used),
                                            carriers=sum(bool(o.payload.get('rejected_clashes')) for o in products),
                                            bytes=actual_bytes, replicated_bytes=repeated_bytes),
                        retired=[digest(o.content()) for o in old_policies.values() if o.key not in retained],
                        published=[digest(o.content()) for o in products],
                        retained_stale=[dict(key=o.key, digest=digest(o.content()), receipt=receipt)
                                        for o, receipt in retained.values()])
                retiring = [key for key in old_policies if key not in retained]
                if not self._replace_optional(retiring, products,meter=meter,detail=compile_detail,
                                              reserved_slots=reserved_slots):
                    # Already spent work is real; neither old products nor
                    # fictional new products are retired/published on denial.
                    compile_detail.update(capacity_denied=True, retired=[], published=[],
                                          retained_stale=[], proof_parent_edges=[],
                                          regenerable_release=[])
                    compile_detail.pop('clash_material', None)
                    return 0
                if self.renewal:
                    capacity_edges=compile_detail.get('capacity_regeneration_releases',[])
                    if capacity_edges:
                        released={e['released'] for e in capacity_edges}
                        compile_detail['retired'].extend(sorted(released-set(compile_detail['retired'])))
                        compile_detail['retained_stale']=[r for r in compile_detail['retained_stale']
                                                          if r['digest'] not in released]
                return len(products)

            ok,_,_,_ = self.material.produce_metered_irreversible(
                'compile_edit_policy', 'cond-compile', uses_rights, RIGHT_POLICY_SCOPE,
                self.active_rights(cut), wallet_now, tail,
                8, WORK_UNITS_PER_CASH,
                lambda k, f, d: self.charge(k, f, d), _emit_compile,
                detail=compile_detail,
            )
            if ok and demands:
                self._condition_offer = demands[0]

        def _candidate_edits(self, cut: int):
            applied_edits = []
            shadow_probes = []
            for x in self.c.execute(
                "SELECT c.ticket, c.settle_version, c.grad, c.theta_before, c.theta_after, c.reason, t.request AS req_json "
                "FROM credit c JOIN ticket t ON t.id=c.ticket "
                "WHERE c.reason IN ('edit', 'postgate') AND c.settle_version<=? ORDER BY c.settle_version",
                (cut,),
            ):
                bound=self._credit_intervention((x['settle_version'],x['reason'],
                    x['theta_before'],x['theta_after'],x['grad'],x['req_json']))
                if bound is not None:
                    edit=bound[0]
                    (applied_edits if edit[-1] else shadow_probes).append(edit)
            return applied_edits, shadow_probes

        def _select_verification_target(self, arm: str, applied_edits: list, shadow_probes: list,
                                        exposed: int, reader_src: str, *, demand=None):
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

            def needs_more_evidence(e, source=reader_src, observed=None):
                v, _vec, esrc, epcls, edir, is_app = e
                if v > exposed:
                    return False
                added = observed is not None and observed[0]==v
                cnt = obs_by_edit.get(v, 0)+int(added)
                seen = source in sources_by_edit.get(v, ()) or (added and source==reader_src)
                cell_here = cell_branch_cnt.get((esrc, epcls, edir, source), 0)
                if observed is not None and observed[2:5]==e[2:5] and source==reader_src:
                    cell_here+=1
                return self._verification_can_continue(is_app,cnt) and (
                    not seen or (bool(is_app) and cell_here<2 and cnt<3))

            active = next((e for e in all_chronological if (e[0], e[5]) in persisted_edits and needs_more_evidence(e)), None)
            if active is None:
                active = next((e for e in all_chronological if needs_more_evidence(e)), None)
            if demand is not None and active is not None:
                # A forecast over observed readers, never proof of termination.
                def project(meter):
                    meter.spend(1,'reader_support')
                    sources=sorted({reader_src}|{k[3] for k in cell_branch_cnt})
                    eligible={}
                    for e in all_chronological:
                        if e is active or (e[0],e[5]) in persisted_edits:
                            meter.spend(len(sources),'reader_demand')
                            eligible[(e[0],e[5])]=[s for s in sources if needs_more_evidence(e,s,active)]
                    return sources,eligible
                demand['project']=project
            return active, obs_by_edit

        def _quote_receipt_settlement(self,t,q,data,p,m,Q,frozen,theta,candidate):
            """Exact same settled receipt refund and gate as the pinned Paid.commit.

            Called only after refine.actual is written and before any optional
            computation. The refund cannot fund a pre-settlement production.
            No paid work is performed from admit_edit: the inherited commit
            has already read the wallet by that point.
            """
            actual=self.c.execute('SELECT actual FROM refine WHERE ticket=?',(t,)).fetchone()
            if actual is None or actual[0] is None:
                raise ValueError('missing actual receipt refinement')
            rank=int(Q.shape[1])
            refund=P.BYTE*(int(q['n'])-len(data))+P.reserve(int(q['n']))*(1+rank)-P.WORK*int(actual[0])
            score=float(m['score'])
            if data and frozen is not None and frozen['shadow_pred'] is not None:
                benefit=P.loss(np.array(json.loads(frozen['shadow_pred'])),data[0])-P.loss(p,data[0])
                score=.9*score+.1*benefit
            eligible=(bool(data) and rank>0 and int(q['version'])==int(self.state()[0]['version'])
                      and not (m['mode']=='gated' and ((int(m['eligible'])+1)%P.LAG!=0 or score<=0))
                      and not np.array_equal(theta,candidate))
            return ReceiptSettlement(int(refund),int(P.EDIT),bool(eligible))

        def _closed_receipt_consumers(self,origin,end,rows,meter,*,reserve_units=1):
            """Exact equality contract for additional external consumers.

            A byte-only score cannot compensate for an unmatched readout or
            a failed goal. Compare like tasks and like realized obligations;
            for readouts require exact public prob/dlogit, not a rounded
            proxy or an invented conversion to byte loss. Conservative:
            an active word touching either boundary is not a closed suffix.
            """
            by_ticket={r[1]:int(r[0]) for r in rows}
            readouts=[]
            for uid,src,prev,front,status,reply in self.c.execute(
                    """SELECT id,source,prev,front,status,reply FROM obligation
                       WHERE version>=? AND version<? ORDER BY version,rowid""",(origin,end)):
                if meter.remaining_active<=reserve_units:
                    return None
                meter.spend(1,'whole_readout_bind')
                if status!='done' or reply is None:
                    return None
                out=json.loads(reply)
                if (out.get('id')!=uid or out.get('source')!=src or out.get('prev')!=prev
                        or out.get('version')!=front or 'prob' not in out or 'dlogit' not in out):
                    return None
                paid=self.c.execute("""SELECT COUNT(*) FROM lease WHERE kind='use' AND version=?
                    AND json_extract(detail,'$.id')=? AND fee>0""",(front,uid)).fetchone()[0]
                if paid!=1:
                    return None
                readouts.append((int(front)-origin,src,prev,digest(pack([out['prob'],out['dlogit']]))))
            futures=[]
            for seed,detail in self.c.execute("""SELECT f.seed,f.detail FROM future_receipt f
                    JOIN ticket t ON t.id=f.seed
                    WHERE t.settled_version BETWEEN ? AND ?
                      OR EXISTS(SELECT 1 FROM json_each(f.detail,'$.tickets') x
                          JOIN ticket u ON u.id=json_extract(x.value,'$[0]')
                          WHERE u.settled_version BETWEEN ? AND ?)
                    ORDER BY t.settled_version""",(origin,end,origin,end)):
                if meter.remaining_active<=reserve_units:
                    return None
                meter.spend(1,'whole_future_bind')
                f=json.loads(detail)
                ids=[seed]+[x[0] for x in f.get('tickets',())]
                if (f.get('stage')!='done' or f.get('goal') is None
                        or any(t not in by_ticket or not origin<by_ticket[t]<end for t in ids)):
                    return None
                if not f.get('complete') or int(f.get('covered',-1))!=int(f['goal'][1]):
                    return None
                futures.append((by_ticket[seed]-origin,tuple(f['goal']),int(f['covered']),str(f['reward']),str(f['price'])))
            live=self.future()
            if live is not None:
                seeds={live['seed']}|{x[0] for x in live.get('tickets',())}
                if any(r[1] in seeds for r in rows):
                    return None
            return dict(readouts=readouts,futures=futures)

        def _closed_receipt_outcome(self,origin,horizon,closed,meter,*,include_consumers=False,solver_reserve=0):
            """Factual whole ordinary suffix between two settled receipt cuts.

            Charge logical receipt/packet bindings, not an invented FLOP
            measurement. Exclude overlapping reservations, external uses
            and active goals: their complete endpoint quality contract is
            not the ordinary byte-loss contract. No future grant is credited
            as production revenue. Missing/partial support is not zero.
            """
            end=int(origin)+int(horizon)
            if horizon<1 or end>closed:
                return None
            meter.spend(1+horizon,'whole_receipt_bind')
            rows=self.c.execute(
                """SELECT c.settle_version,t.id,t.request,t.reply
                   FROM credit c JOIN ticket t ON t.id=c.ticket
                   WHERE c.settle_version>=? AND c.settle_version<=?
                   ORDER BY c.settle_version""",(origin,end)).fetchall()
            if [int(r[0]) for r in rows]!=list(range(origin,end+1)):
                return None
            def boundary(ticket):
                return self.c.execute(
                    "SELECT MAX(seq) FROM ledger WHERE ticket=? AND kind IN ('refund','edit')",
                    (ticket,)).fetchone()[0]
            lo,hi=boundary(rows[0][1]),boundary(rows[-1][1])
            if lo is None or hi is None or lo>=hi:
                return None
            meter.spend(2,'whole_receipt_seal')
            for seq in (lo,hi):
                if self.c.execute("""SELECT 1 FROM ledger a WHERE a.kind='reserve' AND a.seq<=?
                         AND NOT EXISTS(SELECT 1 FROM ledger b WHERE b.ticket=a.ticket
                                      AND b.kind='refund' AND b.seq<=?) LIMIT 1""",(seq,seq)).fetchone():
                    return None
            # The whole ordinary word must not silently omit the quality of
            # a readout or the still open future of an active proposal.
            consumers=self._closed_receipt_consumers(origin,end,rows,meter,reserve_units=1+solver_reserve)
            if consumers is None:
                return None
            if not include_consumers and (consumers['readouts'] or consumers['futures']):
                return None
            meter.spend(1,'whole_receipt_ledger')
            cost,reserves,refunds,uses=self.c.execute(
                """SELECT COALESCE(-SUM(CASE WHEN kind='grant' THEN 0 ELSE delta END),0),
                          SUM(kind='reserve'),SUM(kind='refund'),SUM(kind='use')
                   FROM ledger WHERE seq>? AND seq<=?""",(lo,hi)).fetchone()
            if cost<0 or reserves!=horizon or refunds!=horizon or int(uses or 0)!=len(consumers['readouts']):
                return None
            word=[]
            loss=Fraction(0)
            for _,ticket,request,reply in rows[1:]:
                q=json.loads(request)
                data=bytes.fromhex(json.loads(reply)['data'])
                facts=self.c.execute(
                    "SELECT byte_val,loss FROM byte_losses WHERE ticket=? ORDER BY pos_in_packet",
                    (ticket,)).fetchall()
                if not data or bytes(x[0] for x in facts)!=data:
                    return None
                word.append((q['source'],int(q['prev']),int(q['n']),data.hex()))
                loss+=sum((Fraction(str(x[1])) for x in facts),Fraction(0))
            return dict(workload=digest(pack([word,consumers])),cost=int(cost),loss=str(loss),
                        ledger=[int(lo),int(hi)],horizon=horizon,
                        readouts=len(consumers['readouts']),futures=len(consumers['futures']))

        def _paid_closed_outcome_parents(self,origins,horizon,closed,meter,*,reserve_units=0):
            """Address a set of exact immutable prior outcome proofs once.
            Charge one logical address and each actual endpoint binding;
            never charge a separate miss for every unrelated origin.
            """
            origins=sorted({int(i) for i in origins if i+horizon<=closed})
            if not origins or meter.remaining_active<=reserve_units:
                return {}
            meter.spend(1,'whole_outcome_parent_address')
            marks=','.join('?' for _ in origins)
            rows=self.c.execute("""SELECT l.seq,j.value FROM lease l,
                    json_each(json_array(json_extract(l.detail,'$.whole_receipt_outcome'),
                                         json_extract(l.detail,'$.closed_word_evidence'))) p,
                    json_each(p.value,'$.receipts') j
                WHERE l.fee>0
                  AND ((l.kind='post-proof' AND json_extract(l.detail,'$.step')='native_renewal')
                    OR (l.kind='future-use' AND json_extract(l.detail,'$.step')='renew_solve'))
                  AND json_extract(p.value,'$.projector')='closed_consumers_v2'
                  AND COALESCE(json_extract(l.detail,'$.aborted'),0)=0
                  AND json_extract(j.value,'$.origin') IN ("""+marks+""")
                  AND json_extract(j.value,'$.horizon')=?
                  AND json_extract(l.detail,'$.cut')<=?
                ORDER BY l.seq DESC""",(*origins,horizon,closed))
            found={}
            seen=set()
            for seq,raw in rows:
                o=json.loads(raw)
                origin=int(o['origin'])
                if origin in seen:
                    continue
                seen.add(origin)
                if meter.remaining_active<=reserve_units:
                    break
                meter.spend(1,'whole_outcome_parent_bind')
                lo,hi=o['ledger']
                endpoints=self.c.execute("""SELECT c.settle_version,MAX(l.seq)
                    FROM credit c JOIN ledger l ON l.ticket=c.ticket
                    WHERE c.settle_version IN (?,?) AND l.kind IN ('refund','edit')
                    GROUP BY c.settle_version ORDER BY c.settle_version""",
                    (origin,origin+horizon)).fetchall()
                if [tuple(x) for x in endpoints]!=[(origin,lo),(origin+horizon,hi)]:
                    continue
                found[origin]=({k:o[k] for k in ('workload','cost','loss','ledger','horizon','readouts','futures')},int(seq))
            return found

        def _paid_closed_outcome_parent(self,origin,horizon,closed,meter):
            return self._paid_closed_outcome_parents((origin,),horizon,closed,meter).get(origin)

        def _bind_closed_word_origins(self,origins,horizon,closed,meter,*,allowance,
                                      extra=0,audit=None):
            """One paid factual projection for all generated words.

            Existing paid outcome facts can serve any word whose actual
            endpoint/task contract matches. Cold bindings get priority:
            parent lookup is funded only outside that reserved work.
            """
            origins=list(dict.fromkeys(origins))
            reserve=allowance+extra
            bound=self._paid_closed_outcome_parents(origins,horizon,closed,meter,
                reserve_units=reserve+(horizon+4)*len(origins))
            outcomes={}
            parents={}
            for origin in origins:
                parent=bound.get(origin)
                if parent is not None:
                    outcome,parents[origin]=parent
                else:
                    if meter.remaining_active<horizon+4+reserve:
                        return None,{}
                    outcome=self._closed_receipt_outcome(origin,horizon,closed,meter,
                        include_consumers=True,solver_reserve=reserve)
                if outcome is not None:
                    outcomes[origin]=outcome
            if audit is not None and outcomes:
                audit.update(projector='closed_consumers_v2',
                    receipts=[dict(origin=i,**outcomes[i]) for i in outcomes],
                    paid_parents=[dict(origin=i,receipt=parents[i]) for i in parents])
            return outcomes,parents

        def _closed_word_evidence(self,groups,required,horizon,closed,meter,*,
                                  allowance,incumbent=None,fee_for=None,audit=None):
            # Select factual addresses before any loss or cost is read.
            extra=int(fee_for is not None)
            selected=balanced_word_addresses(groups,required,meter.remaining_active-allowance,
                                             horizon+4+extra,incumbent=incumbent)
            if not selected:
                return []
            origins=[i for rows in selected.values() for i,_ in rows]
            outcomes,_=self._bind_closed_word_origins(origins,horizon,closed,meter,
                allowance=allowance,extra=extra*len(origins),audit=audit)
            if outcomes is None:
                return []
            out=[]
            for name,rows in selected.items():
                for origin,data in rows:
                    if origin not in outcomes:
                        continue
                    fee=data if fee_for is None else fee_for(name,data,meter)
                    if fee is not None:
                        out.append((name,origin,outcomes[origin],fee))
            return out

        def _whole_receipt_support(self,samples,cut,meter,*,with_route=False):
            # First establish support for the same real arms. Do not buy
            # a more expensive projection if it cannot possibly compete.
            groups={}
            for row in samples:
                route=row[0] if with_route else None
                origin,e,b,*_=row[1:] if with_route else row
                groups.setdefault((route,bool(e),bool(b)),set()).add(origin)
            if len(groups)!=(8 if with_route else 4) or any(len(g)<2 for g in groups.values()):
                return [],None
            horizon=int(U.LEASE)
            # Leave a conservative allowance for the existing menu solve.
            # If a full scan is too expensive, buy the same bounded newest
            # prefix per arm, never select records by realized gain.
            allowance=40 if with_route else 24
            per_arm=min(len(v) for v in groups.values())
            per_arm=min(per_arm,max(0,meter.remaining_active-allowance)//((horizon+4)*len(groups)))
            if per_arm<2:
                return [],None
            selected=[]
            counted={}
            seen=set()
            for row in samples:
                route=row[0] if with_route else None
                origin,e,b,*_=row[1:] if with_route else row
                arm=(route,bool(e),bool(b))
                if origin in seen or counted.get(arm,0)>=per_arm:
                    continue
                seen.add(origin)
                counted[arm]=counted.get(arm,0)+1
                selected.append(row)
            origins=[row[1] if with_route else row[0] for row in selected]
            outcomes,parents=self._bind_closed_word_origins(origins,horizon,cut-1,meter,
                                                            allowance=allowance)
            if outcomes is None:
                return [],None
            result,meta=matched_whole_receipt_samples(selected,outcomes,with_route=with_route)
            if meta is not None:
                meta['projector']='closed_consumers_v2'
                meta['receipts']=[dict(origin=i,**outcomes[i]) for i in meta['origins']]
                meta['paid_parents']=[dict(origin=i,receipt=parents[i]) for i in meta['origins'] if i in parents]
            return result,meta

        def _matched_receipt_formation(self,t,cut,old_cell,applied,obs,new_cell,meter,*,with_route=False):
            """Closed joint history, indexed by actual current edit AND old organization birth.

            Only realized edit/postgate credit and its later first-byte observation,
            with the old intervention's actual future verification costs. Each
            record has one origin. No joining independent marginal estimates.
            """
            meter.spend(1,'receipt_joint_support')
            pending=self.c.execute(
                "SELECT MIN(CAST(json_extract(request,'$.version') AS INTEGER)) "
                "FROM ticket WHERE status='pending' AND id<>?",(t,)).fetchone()[0]
            closed=min(cut-1,int(pending)-1) if pending is not None else cut-1
            rows=self.c.execute(
                """SELECT e.edit,e.reader,e.cut,e.detail,c.settle_version,c.reason,f.shapley_gain,e.joint_partner
                   FROM evidence e JOIN credit c ON c.ticket=e.reader
                     JOIN evidence f ON f.edit=c.settle_version
                   WHERE e.status='observed' AND e.edit_source=? AND e.edit_prev_cls=?
                     AND e.edit_dir=? AND e.reader_source=? AND e.edit_applied=? AND e.obs_index=?
                     AND e.cut+?<=? AND c.settle_version=e.cut+1 AND c.reason IN ('edit','postgate')
                     AND f.status='observed' AND f.edit_source=? AND f.edit_prev_cls=? AND f.edit_dir=?
                     AND f.obs_index=1 AND f.cut>e.cut AND f.cut<=e.cut+?
                     AND ((c.reason='edit' AND f.edit_applied=1) OR
                          (c.reason='postgate' AND f.edit_applied=0))
                   ORDER BY e.cut DESC,e.seq DESC,f.seq DESC LIMIT ?""",
                (*old_cell,int(applied),int(obs),U.LEASE,closed,*new_cell,U.LEASE,
                 (8 if with_route else 4)*MAX_EMPIRICAL_SAMPLES)).fetchall()
            out=[]
            seen=set()
            for old,reader,front,raw_detail,origin,reason,gain,partner in rows:
                meter.spend(1,'receipt_joint_bind')
                if origin in seen:
                    continue
                seen.add(origin)
                detail=json.loads(raw_detail)
                if 'born_org' not in detail:
                    continue
                born=bool(detail['born_org'])
                birth_paid=self.c.execute(
                    """SELECT coalesce(sum(fee),0) FROM lease WHERE kind='cond-birth'
                         AND json_extract(detail,'$.reader')=? AND json_extract(detail,'$.edit')=?""",
                    (reader,old)).fetchone()[0]
                # Only a successful actual birth or a clean no-birth; do
                # not train the release action on an aborted publication.
                if int(birth_paid)!=(ALT_BIRTH_FEE if born else 0):
                    continue
                costs=self.c.execute(
                    """SELECT coalesce(sum(l.fee),0) FROM lease l
                       WHERE l.kind IN ('post-proof','post-build','cond-maint','cond-birth')
                         AND json_extract(l.detail,'$.edit')=?
                         AND EXISTS(SELECT 1 FROM ticket x WHERE x.id=json_extract(l.detail,'$.reader')
                            AND x.settled_version IS NOT NULL
                            AND CAST(json_extract(x.request,'$.version') AS INTEGER)>?
                            AND CAST(json_extract(x.request,'$.version') AS INTEGER)<=?)""",
                    (old,front,front+U.LEASE)).fetchone()[0]
                sample=(int(origin),reason=='edit',born,str(gain),int(costs))
                out.append((('joint' if partner is not None else 'single'),)+sample if with_route else sample)
            return out

        def _receipt_relation_candidate(self,t,q,data,theta,cut,tail):
            if not (self.renewal and self.common_receipt_choice and self.common_receipt_optional_tail):
                return self._maybe_certify_relation(t,q,data,theta,cut,tail)
            # The physical packet is already known; its optional
            # certificate has no identified common-horizon value yet.
            # Do not spend its cash or population before choosing the
            # actual ordinary/active generation word.
            if self._relation_producer_eligible(data) or (
                    self.common_receipt_frontier and self.common_active_complete_words
                    and self._future_admission == (t, False) and data):
                self._receipt_optional=(t,q,data,theta.copy(),cut,tail)

        def _actual_producers(self,ticket):
            fees=dict(self.c.execute("""SELECT kind,SUM(fee) FROM lease
                WHERE kind IN ('cond-compile','rel-cert') AND fee>0
                  AND COALESCE(json_extract(detail,'$.burn_reconciled'),0)=0
                  AND json_extract(detail,'$.ticket')=? GROUP BY kind""",(ticket,)))
            names=[name for kind,name in (('cond-compile','policy'),('rel-cert','relation'))
                   if kind in fees]
            return ':'.join(names) or 'none',sum(map(int,fees.values()))

        def _optional_word_support(self,t,cut,context,candidates,meter,*,incumbent=None,audit=None):
            """Read only closed, actually authorized optional schedules.

            The current schedule's paid producer attempts are part of its
            cost, even if they returned no product. The shared comparison
            itself is sunk at the current cut, never credited as a gain.
            """
            meter.spend(1,'optional_word_history')
            horizon=int(U.LEASE)
            rows=self.c.execute("""SELECT c.settle_version,l.detail,c.ticket
                FROM lease l JOIN credit c ON c.ticket=json_extract(l.detail,'$.ticket')
                WHERE json_extract(l.detail,'$.role')='optional_word'
                  AND json_extract(l.detail,'$.optional_context')=?
                  AND c.settle_version+? < ?
                  AND COALESCE(json_extract(l.detail,'$.aborted'),0)=0
                ORDER BY c.settle_version DESC LIMIT ?""",
                (context,horizon,cut,4*MAX_EMPIRICAL_SAMPLES)).fetchall()
            groups={}
            seen=set()
            for origin,raw,reader in rows:
                if meter.remaining_active<=32:
                    return []
                meter.spend(1,'optional_word_bind')
                d=json.loads(raw)
                name=d.get('action',d.get('fallback'))
                if name not in candidates or origin in seen:
                    continue
                seen.add(origin)
                groups.setdefault(name,[]).append((origin,reader))
            def actual_fee(name,reader,meter):
                meter.spend(1,'optional_word_actual_fee')
                actual,fee=self._actual_producers(reader)
                return fee if actual==name else None
            return self._closed_word_evidence(groups,candidates,horizon,cut-1,meter,
                allowance=32,incumbent=incumbent,fee_for=actual_fee,audit=audit)

        def _choose_optional_word(self,t,cut,tail,context,candidates):
            # The old attempt sequence supplies a feasible incumbent, not
            # a ranking of unknown values. The entire protected suffix is
            # pulled before buying any comparison or historical support.
            wallet=int(self.state()[0]['wallet'])
            stock=Stock(self.active_rights(cut),wallet)
            generators=optional_native_generators(candidates)
            legal,unfunded=funded_native_generators(generators,stock,tail)
            fallback=next((name for name in ('policy:relation','policy','relation','none')
                           if name in legal),None)
            if fallback is None:
                return 'none'
            incumbent_word=legal[fallback][0]
            protected=tail
            for step in reversed(incumbent_word.steps):
                protected=step.pull(protected)
            reserved=min(48,max(0,wallet-protected.cash))
            if not reserved:
                return fallback
            compare_stock=Stock(stock.tools,wallet-reserved)
            funded,excluded=funded_native_generators(generators,compare_stock,tail)
            def propose(meter,detail):
                detail.update(optional_context=context,fallback=fallback,
                              candidates=dict(candidates),unfunded=list(dict.fromkeys(unfunded+excluded)),
                              residual_incumbent=fallback)
                if len(funded)<2:
                    return ()
                quotes={name:quote for name,(_,quote) in funded.items()}
                audit={}
                samples=self._optional_word_support(t,cut,context,quotes,meter,
                                                    incumbent=fallback,audit=audit)
                if audit:
                    detail['closed_word_evidence']=audit
                menu,meta=self._receipt_words(funded,samples,meter,audit,incumbent=fallback)
                if meta is not None:
                    meta['unfunded']=list(dict.fromkeys(unfunded+excluded))
                    detail['whole_optional_word']=meta
                return menu
            # Preserve the incumbent's whole resource word even if
            # the paid comparison has no answer or runs out of budget.
            action=self._renew('optional_word',t,cut,tail,propose,escrow=48,
                               fallback=fallback,comparison_tail=protected)
            return action if action in funded else fallback

        def _active_execution_matches(self,record,signed):
            if 'continuation_word' in signed:
                word=signed['continuation_word']
                if word!=record.get('selected',record['baseline']) or word.partition('|')[0]!=record['shape']:
                    return False
            if not record.get('conditional'):
                return signed['action']==record['expected_action']
            verify=signed.get('verify_policy') or {}
            return (signed['action'] in record['allowed_actions']
                    and verify.get('avail_idx')==record['expected_avail']
                    and digest(pack(verify.get('branch_policy')))==record['expected_policy'])

        def _finish_receipt_optional(self,t):
            optional=getattr(self,'_receipt_optional',None)
            policy=getattr(self,'_receipt_policy',None)
            self._receipt_optional=self._receipt_policy=None
            selected=getattr(self,'_settlement_choice',None)
            if selected is not None and 'complete_optional' in selected and (optional is None or policy is None):
                raise ValueError('complete receipt lost its producer opportunity')
            if optional is None:
                if policy is not None:
                    pt,pc,pb,ps=policy
                    self._update_edit_policies_metered(pt,pc,pb,ps)
                return
            ot,q,data,theta,cut,tail=optional
            if ot!=t:
                raise ValueError('optional work belongs to another receipt')
            chosen=getattr(self,'_settlement_choice',None)
            receipt=getattr(self,'_receipt_settlement',None)
            active_producer=None
            reserved_slots=0
            if chosen is not None and chosen.get('active'):
                f=self.future()
                if f is None or f['seed']!=t or not f['program']['funded']:
                    return
                # Includes ALL public branches, optional formation work
                # and the current edit, not just the immediate contact.
                signed=f['program']
                complete=f.get('formation',{}).get('active_complete')
                if complete:
                    if 'continuation_word' not in signed or not self._active_execution_matches(complete,signed):
                        raise ValueError('active complete word changed after selection')
                    active_producer=signed['continuation_word'].split('|')[1]
                    if active_producer=='none':
                        return
                    if 'policy' in active_producer:
                        policy=(t,cut,self.causal_source_belief(q['source'],cut=cut),tail)
                        capacity=f['capacity_cut']
                        reserved_slots=max(0,capacity['formed']-
                            (capacity['terminal']-capacity['coexisting']))
                protected=Stock(tail.tools,max(tail.cash,int(signed['need'])+int(signed['work_reserve'])))
            else:
                edit=bool(chosen['edit']) if chosen is not None else bool(
                    receipt is not None and receipt[0]==t and receipt[1].editable)
                if chosen is not None and 'resource_word' in chosen:
                    protected=receipt_resource_tail(chosen['resource_word'],tail,
                                                   after=('birth_alt_state','optional_word'))
                else:
                    steps=receipt_resource_steps(receipt[1] if receipt is not None and receipt[0]==t else None,edit)
                    protected=receipt_resource_tail(receipt_resource_signature(steps),tail)
            # This unknown-valued exploration may not evict even an
            # exact regenerable parent that the chosen word did not release.
            # The in-flight future already occupies its completion slot.
            relation_room=self.material.replacement_room('continuation',('rel:native',),PHYS_MAX_CONTINUATIONS)>=1
            if policy is not None:
                pt,pc,pb,ps=policy
                if (pt,pc)!=(t,cut):
                    raise ValueError('optional policy belongs to another cut')
                protected=protected.both_tests(ps)
                # The optional suffix has one protected resource cut.
                # Quotes are conservative whole producer escrows; actual
                # compilation may produce zero or multiple organizations.
                candidates=native_producer_quotes(policy_fee=8,
                    relation_fee=MAX_STEP_ESCROW if relation_room else None)
                context=pack(dict(source=q['source'],prev=prev_class(q['prev']),
                    direction=self._current_commit_ctx[3] if self._current_commit_ctx else None,
                    active=bool(chosen and chosen.get('active')),
                    main=None if chosen is None else chosen.get('action'),
                    candidates=sorted(candidates),belief=pb))
                if active_producer is not None:
                    if active_producer not in candidates:
                        raise ValueError('active producer lost its funded population')
                    action=active_producer
                elif chosen is not None and 'complete_optional' in chosen:
                    action=chosen['complete_optional']
                    if action not in candidates or candidates[action]!=chosen['optional_quote']:
                        raise ValueError('complete receipt producer word no longer legal')
                    quote=candidates[action]
                    # Check precisely the optional step of the previously
                    # signed resource word against the current protected cut.
                    required=receipt_resource_tail(chosen['resource_word'],protected,
                                                   after=('birth_alt_state','receipt_edit'))
                    if not Stock(self.active_rights(cut),int(self.state()[0]['wallet'])).covers(required):
                        raise ValueError('complete receipt lost protected production funds')
                else:
                    action=self._choose_optional_word(t,cut,protected,context,candidates)
                if 'policy' in action:
                    # When BOTH was chosen, preserve the full relation
                    # quote through policy work if initially affordable.
                    next_tail=protected
                    if 'relation' in action and Stock(self.active_rights(cut),int(self.state()[0]['wallet'])).covers(
                            Step('both',0,Phase(8+MAX_STEP_ESCROW,8+MAX_STEP_ESCROW),0,None).pull(protected)):
                        next_tail=Step('relation',0,Phase(MAX_STEP_ESCROW,MAX_STEP_ESCROW),0,None).pull(protected)
                    self._update_edit_policies_metered(t,cut,pb,next_tail,
                        reserved_slots=reserved_slots+int('relation' in action))
                if 'relation' not in action:
                    return
                relation_room=self.material.replacement_room('continuation',('rel:native',),PHYS_MAX_CONTINUATIONS)>=1
            if not relation_room:
                return
            self._maybe_certify_relation(t,q,data,theta,cut,protected)

        def postuse_credit(self,t,q,data,p):
            # A successful common choice binds the actual post-use suffix.
            # If an earlier paid word fails, the inherited commit rolls back
            # and no deferred side effect is allowed to escape it.
            self._condition_offer = None
            self._postuse_credit_word(t,q,data,p)
            self._finish_receipt_optional(t)
            f=self.future()
            if f is not None and f['seed']==t:
                record=f.get('formation',{}).get('active_complete')
                if record:
                    producer,fee=self._actual_producers(t)
                    if self._active_execution_matches(record,f['program']) and f['program']['funded']:
                        actual=record['shape']+'|'+producer
                        if actual!=f['program']['continuation_word']:
                            raise ValueError('active complete word lost its actual producer attempt')
                        record['actual_word']=actual
                        record['actual_fee']=fee
                        record['actual_action']=list(f['program']['action'])
                    self._publish_future(f)
            self._seal_receipt_edit(t)

        # Research cuts share the ordinary producer and receipt settlement.
        # No state change is authorized by a stored read program.
        @property
        def condition_cut(self):
            return self.renewal

        def _read_menu(self, samples, target, prior, incumbent, settlement, meter, detail):
            from .future_use import read_successors
            # Project demand over the same lease as the whole-word market.
            # Count distinct settled uses, including abstentions, never
            # successful purchases alone. Missing history promises no reuse.
            meter.spend(1, 'condition_history')
            count = self.c.execute("""
                SELECT COUNT(DISTINCT c.ticket)
                FROM credit c JOIN lease l ON json_extract(l.detail,'$.ticket')=c.ticket
                WHERE c.settle_version>? AND c.settle_version<=?
                  AND l.kind='post-proof' AND json_extract(l.detail,'$.read_domain')=?
                  AND json_extract(l.detail,'$.effects_retained')=1
                  AND c.settle_version=json_extract(l.detail,'$.cut')+1""",
                (detail['cut']-int(U.LEASE), detail['cut'], detail['read_domain'])).fetchone()[0]
            return read_successors(samples, target(), prior, incumbent, settlement, meter, detail,
                                   repeats=count)

        def _recover_declined(self, key, cut, rows, read, meter, detail):
            """Rebuild from the actual pre-decision support. Use the later
            packet only to pay for a test and challenge its prediction."""
            from .future_use import refine_read_program, read_label
            meter.spend(1,'audit_lookup')
            hits = self.c.execute("""
                SELECT a.seq,a.detail,p.detail,c.ticket FROM lease a
                JOIN lease p ON p.seq=json_extract(a.detail,'$.parent')
                JOIN credit c ON c.ticket=json_extract(p.detail,'$.ticket')
                JOIN credit r ON r.ticket=json_extract(a.detail,'$.ticket')
                WHERE a.kind='post-proof' AND json_extract(a.detail,'$.role')='read_audit'
                  AND json_extract(a.detail,'$.read_scope')=?
                  AND json_extract(a.detail,'$.effects_retained')=1
                  AND json_extract(a.detail,'$.action') IN ('inspect','recover')
                  AND c.settle_version=json_extract(a.detail,'$.origin')
                  AND r.settle_version>c.settle_version AND r.settle_version<=?
                  AND NOT EXISTS (SELECT 1 FROM lease h WHERE h.seq>a.seq
                      AND h.kind='post-proof' AND json_extract(h.detail,'$.audit_seq')=a.seq
                      AND json_extract(h.detail,'$.effects_retained')=1)
                ORDER BY a.seq DESC LIMIT ?""",(key,cut,MAX_EMPIRICAL_SAMPLES))
            options = {}
            menu = [NativeAction('stop')]
            for seq,raw,parent,ticket in hits:
                meter.spend(1,'audit_rebind')
                proof,original = json.loads(raw),json.loads(parent)
                v = proof['origin']
                if not any(r[2]==v and r[1]==proof['ticket'] for r in rows):
                    continue
                observed = proof['action']=='inspect'
                amount = (256*net_edit_policy_gain(str(proof['packet_gain']),P.EDIT)
                          if observed else Fraction(proof['expected']))
                # At least two bindings per old origin and the target and
                # history addresses. Actual work still burns as executed.
                floor = Fraction(2+2*len(original['origins']),WORK_UNITS_PER_CASH)
                options[str(seq)]=(seq,proof,original,ticket,amount)
                menu.append(NativeAction(str(seq),(),amount-floor))
            if not options:
                return {}
            # Zero physical steps here. The enclosing transaction has
            # already escrowed the only resource used, the work meter.
            answer=solve_renewal_cut(NativeCut(tuple(menu),Stock(),Stock()),meter=meter)
            detail['challenges']={str(p['origin']):str(answer['values'][name])
                                  for name,(_,p,_,_,_) in options.items()}
            if answer['action'] not in options:
                return {}
            seq,proof,original,ticket,amount=options[answer['action']]
            v=proof['origin']
            detail.update(audit_seq=seq,audit_origin=v,
                          basis='forecast' if proof['action']=='recover' else 'observed_mask')
            # Bound retrospective work by the measured missed effect.
            # No refund, utility or synthetic training row for that effect.
            limit = min(int(amount*WORK_UNITS_PER_CASH),meter.remaining_active-3*len(rows)-8)
            if limit<=0:
                detail['challenge']='decline'
                return {}
            start=meter.spent
            reserve=meter.reserve_fallback
            meter.reserve_fallback += meter.remaining_active-limit
            try:
                s,pc,ed,src=json.loads(key)
                meter.spend(1,'audit_history')
                old=self._method_samples((s,pc,ed),src,cut=v-1)
                meter.spend(len(old),'audit_history')
                if [r[2] for r in old]!=original['origins'] or any(r[2]>=v for r in old):
                    detail['challenge']='stale'
                    return {}
                training=[(r[2],read(r[3]),net_edit_policy_gain(str(r[-1]),P.EDIT)) for r in old]
                labels={}
                method,_=refine_read_program(training,original.get('parent_program',{}),meter,
                                             labels=labels)
                label=read_label(method,read(ticket),meter)
                group=[u for o,_,u in training if labels[o]==label]
                if method and len(group)>=2 and min(group)>=0 and max(group)>0:
                    detail['challenge']='confirmed' if proof['action']=='inspect' else 'forecast_candidate'
                    detail['training']=original['origins']
                    return method
                detail['challenge']='no_disagreement'
            except BudgetExhausted:
                detail['challenge']='unpriced'
            finally:
                meter.reserve_fallback=reserve
                detail['rebuild_units']=meter.spent-start
            return {}

        def _reopen_read(self):
            return True

        def _conditioned_receipt(self, t, cut, settlement, incumbent):
            proposal = getattr(self, '_condition_offer', None)
            if proposal is None or proposal[:2] != (t,cut):
                return incumbent
            _,_,domain,rows,protected = proposal
            key = pack(domain)
            plans = {}
            def commit_choice(name, meter, detail):
                if name in ('apply','skip'):
                    return name
                if name == 'direct':
                    return 'apply' if incumbent else 'skip'
                plan = plans[name]
                meter.spend(plan['write'], 'condition_publish')
                detail.update(matched=plan['matched'], label=plan['label'],
                              conflicts=plan['conflicts'], decision=plan['action'])
                if plan['write']:
                    detail['program'] = plan['program']
                return plan['action']

            def propose(meter, detail):
                meter.spend(1, 'condition_parent')
                parent = self.c.execute(
                    """SELECT seq,detail FROM lease WHERE kind='post-proof'
                       AND json_extract(detail,'$.read_domain')=?
                       AND json_extract(detail,'$.effects_retained')=1
                       AND json_extract(detail,'$.program') IS NOT NULL
                       AND json_extract(detail,'$.cut')<? ORDER BY seq DESC LIMIT 1""",
                    (key,cut)).fetchone()
                prior = {}
                if parent and self._reopen_read():
                    prev = json.loads(parent[1])
                    meter.spend(1+len(prev['program']), 'condition_reopen')
                    prior = prev['program']
                    detail.update(parent=parent[0], parent_program=prior)
                def read(ticket):
                    meter.spend(1, 'condition_bind')
                    q = json.loads(self.c.execute('SELECT request FROM ticket WHERE id=?',
                                                  (ticket,)).fetchone()[0])
                    return (int(q['n']),int(q['prev'])+1)
                samples = [(r[2],read(r[3]),net_edit_policy_gain(str(r[-1]), P.EDIT))
                           for r in rows]
                detail.update(read_domain=key, origins=[o for o,_,_ in samples],
                              incumbent=incumbent)
                if not prior and self._reopen_read() and not incumbent:
                    prior=self._recover_declined(key,cut,rows,read,meter,detail)
                menu, candidates = self._read_menu(
                    samples, lambda: read(t), prior, incumbent, settlement, meter, detail)
                plans.update(candidates)
                return menu

            choice = self._renew('edit', t, cut, Stock(0,P.SAFE), propose,
                                 comparison_tail=protected, escrow=16,
                                 commit_choice=commit_choice)
            return incumbent if choice is None else choice=='apply'

        def _seal_receipt_edit(self,t):
            """Close the same actual receipt authority on every editable path.

            A missing matched joint forecast still permits the inherited
            certificate/unknown-policy fallback. Read it once, after its
            paid producers have settled, not again in the inherited edit
            gate. Distinguish a policy rejection from a physical budget
            rejection: Paid.commit tests those in that exact order.
            """
            if getattr(self,'_settlement_choice',None) is not None:
                return
            receipt=getattr(self,'_receipt_settlement',None)
            if receipt is None or receipt[0]!=t or not receipt[1].editable:
                return
            # Historical control arms may deliberately override the
            # final gate. They are not evidence of native sealing.
            if getattr(self.admit_edit,'__func__',None) is not UnifiedLifecoreBody.admit_edit:
                return
            settlement=receipt[1]
            wallet=int(self.state()[0]['wallet'])
            cut=int(self.state()[0]['version'])
            active=self._future_admission is not None
            if active:
                if self._future_admission!=(t,False):
                    raise ValueError('unsigned active proposal edit')
                admission=False
            else:
                eligible=int(self.medium()[0]['eligible'])+1
                admission=bool(self._policy_admission(t,eligible))
                if self.condition_cut:
                    admission=self._conditioned_receipt(t,cut,settlement,admission)
                    wallet=int(self.state()[0]['wallet'])
            edit=bool(admission and settlement.admits(Stock(0,wallet),Stock(0,P.SAFE),True))
            # The certificate policy is an incumbent witness, not an
            # independent physical generator. Select its legal local term
            # and carry that exact term to the inherited settlement.
            term=next(term for term in native_edit_terms(settlement)
                      if term.name==('apply' if edit else 'skip'))
            self._settlement_choice=dict(ticket=t,cut=cut,refund=settlement.refund,
                edit=edit,admission=admission,cash_at_sign=wallet,
                active=active,protected_cash=P.SAFE,
                resource_word=receipt_resource_signature(term.steps),
                action='active_suffix' if active else 'policy_fallback')

        def _postuse_credit_word(self, t, q, data, p):
            arm, carrier = self.config()
            cut = int(q['version'])
            # Read receipt status & `eof_truncated` cleanly without parity hacking!
            rep = self._reply or {}
            e_status = rep.get('status', 'ok' if data else 'eof')
            eof_trunc = bool(rep.get('eof_truncated', False))
            req_blocks = max(1, int(q['n']) // N_BLOCK)
            prior_p, _ = self.current_interface_belief()
            post_p, obs_tag = condition_interface_belief_v6(
                prior_p, req_blocks, len(data), status=e_status, eof_truncated=eof_trunc,
            )
            self.c.execute(
                'INSERT INTO interface_state(ticket, prior_p, posterior_p, obs_tag, seen_bytes, req_blocks, chosen_blocks) '
                'VALUES(?,?,?,?,?,?,?)',
                (t, pack(prior_p.tolist()), pack(post_p.tolist()), obs_tag, len(data), req_blocks, len(data) // N_BLOCK),
            )

            reader_src = q['source']
            reader_pcls = prev_class(q['prev'])
            belief_b = self.causal_source_belief(reader_src)

            f_row = self.c.execute('SELECT theta, dlogit, shadow_pred FROM frozen WHERE ticket=?', (t,)).fetchone()
            m_now, theta_now, _, Q = self.medium()
            theta_frozen = np.array(json.loads(f_row['theta'])) if f_row is not None else theta_now
            if Q.shape[1] and f_row is not None and data:
                dl = np.array(json.loads(f_row['dlogit'])).reshape(Q.shape[1], T.D)
                grad_now = Q @ (dl @ (np.asarray(p) - T.bits(data[0])))
                cand_now = np.clip(theta_now - P.RATE * np.clip(grad_now, -1, 1), -P.BOUND, P.BOUND)
                edir_now = edit_dir_label(cand_now - theta_now)
            else:
                edir_now = 'd0_pos'
                cand_now = theta_now
            if self.renewal and self.common_receipt_choice:
                self._receipt_settlement = (t, self._quote_receipt_settlement(t,q,data,p,m_now,Q,f_row,theta_now,cand_now))
                self._receipt_pair = (t,theta_now,cand_now)
            future = self.future()
            if future:
                legal = self._receipt_settlement is None or self._receipt_settlement[1].editable
                self._advance_future(future, t, q, data, theta_now, cand_now if legal else theta_now)
                return
            self._current_commit_ctx = (t, reader_src, reader_pcls, edir_now, belief_b, cut)

            if arm in ('base', 'fixed_8b'):
                return

            self._prune_uneconomical_continuations(cut)
            tail, duty_info = self.resolve_duty_tail_stock_metered(t, cut, belief_b, allow_charge=True)
            if data:
                self._receipt_relation_candidate(t,q,data,theta_frozen,cut,tail)

            if cut < 2 or not data:
                return

            # Metered `post_scan` (`work_units_per_cash = 1`, step-by-step per settled row!)
            rent = self._byte_rent()
            scan = 1 + 2 * cut + rent
            wallet_now = int(self.state()[0]['wallet'])

            def _emit_postscan(meter: ComputeMeter):
                meter.spend(1 + rent, 'post_scan_hdr')
                out_rows = []
                for x in self.c.execute(ROWS + 'ticket.settled_version<=? ORDER BY ticket.rowid', (cut,)):
                    meter.spend(2, 'post_scan_row')
                    out_rows.append(row_data(x))
                return out_rows

            ok_scan, rows, _, _ = self.material.produce_metered_irreversible(
                'post_scan', 'post-scan', 0, 0, self.active_rights(cut),
                wallet_now, tail, scan, 1,
                lambda k, f, d: self.charge(k, f, d), _emit_postscan,
                detail=dict(reader=t, cut=cut, rent=rent, duty_need=tail.cash),
            )
            if not ok_scan or rows is None:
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
            applied_edits, shadow_probes = self._candidate_edits(cut)
            demand={} if self.shared_reader_demand else None
            active, obs_counts = self._select_verification_target(arm, applied_edits, shadow_probes, exposed, reader_src,
                                                                  **({'demand':demand} if demand is not None else {}))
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
            joint_exposed_partner = None
            other = None
            if is_applied and arm in ('unified_full', 'unified_cut'):
                joint_exposed_partner = next((e for e in reversed(applied_edits) if e[0] <= exposed and e[0] != v), None)
            other = joint_exposed_partner if joint_exposed_partner is not None else next(
                (e for e in reversed(applied_edits) if e[0] > exposed), None,
            )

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
            if self.renewal:
                # Use the same public exposure quotient for admission,
                # dominance and emission; no fictitious worst-case reserve.
                proof = domain_proof_quote((T.issued(x) for x in rows[inert:]),
                                           (v0 for v0, _ in chosen), share_rows=share_joint_words)
            work = [2 * len(T.data(x)) + 1 for x in rows]
            alt_mask = (1,) + (0,) * (len(chosen) - 1)
            base_mask = (0,) * len(chosen)
            support = frozenset({base_mask, alt_mask})
            # Bind the quote inside the existing irreversible domain proof,
            # including unsuccessful bids. One visibility binding per mask/row.
            split_masks = (alt_mask, (0, 1), (1, 1))
            already_joint = int(self.c.execute(
                "SELECT COUNT(*) FROM evidence WHERE status='observed' AND edit=? AND joint_partner IS NOT NULL", (v,),
            ).fetchone()[0])
            price_split = (already_joint == 0 and self.share_joint_words and self.refine_word_prefixes
                           and carrier == 'factored' and joint_exposed_partner is not None
                           and inert < cut and T.issued(rows[inert]) < max(x[0] for x in chosen))
            split_work = len(split_masks) if price_split else 0
            proof += split_work

            # 1. Phase 4 `alt_state` continuation reuse via `first_common` + step-by-step metered suffix replay!
            candidates = []
            org_obj = None
            org_rejected_reason = None
            if arm == 'unified_full':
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
                        and org_obj.matches(UNIFIED_BODY_MODEL, {'role': 'alt_state', 'word_prefix': prefix_digest(rows[:front])})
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
                            s1_base = (0,) * len(rec_meta.get('mask_len_tuple', [0]))
                            s1_alt = (1,) + (0,) * (len(s1_base) - 1)
                            sup1 = frozenset({s1_base, s1_alt})
                            d_org = self._mask_supported_by_guards(sup1, guards, rec_meta, rows[front:cut], v, signed_vec)
                            if d_org != sup1:
                                org_rejected_reason = 'guard_mismatch'
                                candidates.append((('org', front, org_obj), frozenset()))
                            else:
                                candidates.append((('org', front, org_obj), support))

            # A certified resident route is an actual alternative, not
            # a second estimate of the archive's cost.
            resident_candidate = None
            resident_suffix = None
            proof_tail = tail

            def consume_resident(front, o):
                inc_work = sum(work[front:])
                wallet_now = int(self.state()[0]['wallet'])

                def _emit_maint(meter: ComputeMeter):
                    meter.spend(ALT_MAINT_FEE, 'alt_state_maint')
                    return True

                ok_maint, _, _, _ = self.material.produce_metered_irreversible(
                    'continue_alt_state', 'cond-maint', RIGHT_PREFIX_STATE, RIGHT_PREFIX_STATE,
                    self.active_rights(cut), wallet_now, tail,
                    ALT_MAINT_FEE, 1,
                    lambda k, f, d: self.charge(k, f, d), _emit_maint,
                    detail=dict(reader=t, edit=v, front=front, cut=cut),
                )
                if ok_maint:
                    rules, b1_rules = self.certified_rules()

                    def _emit_suffix_replay(meter: ComputeMeter):
                        s_alt = P.read(bytes.fromhex(o.payload['S_alt']), U.SHAPE)
                        th_suffix = [
                            np.array(json.loads(x['frozen']['theta'])) - (signed_vec if T.issued(x) >= v else 0.0)
                            for x in rows[front:cut]
                        ]
                        if carrier == 'dense':
                            for r_row in rows[front:cut]:
                                meter.spend(1 + 2 * len(T.data(r_row)), 'cf_dense_row')
                            s_out, _ = contract(A, carrier, rows[front:cut], th_suffix, s_alt)
                        else:
                            j_dum = np.zeros((P.H, 0, P.D, P.D))
                            s_out = s_alt
                            for r_row, th_r in zip(rows[front:cut], th_suffix, strict=True):
                                rq = r_row['request']
                                op_r, _, _ = relational_compile_packet_for_q(
                                    rq['source'], rq['prev'], T.data(r_row), th_r, (), rules, P, b1_rules,
                                    meter=meter, per_row_units=1, per_byte_units=2,
                                )
                                s_out, _, _ = relational_apply_q(s_out, j_dum, op_r)
                        new_hex = P.array(s_out).hex()
                        updated = Organization(
                            'continuation', o.key, UNIFIED_BODY_MODEL,
                            {'role': {'eq': 'alt_state'}, 'word_prefix': {'eq': prefix_digest(rows[:cut])}},
                            0, ALT_MAINT_FEE,
                            dict(
                                role='alt_state', makes=RIGHT_PREFIX_STATE, edit=v, applied=is_applied,
                                front=cut, inert=int(o.payload['inert']), guards=o.payload['guards'],
                                recipes_meta=o.payload['recipes_meta'], S_alt=new_hex, S_digest=digest(new_hex),
                                hits=o.payload.get('hits', 0) + 1,
                                consumes=[dict(role='alt_state', key=o.key, digest=digest(o.content()))],
                            ),
                            t, cut,
                        )
                        self.material.publish(updated)
                        return s_out

                    ok_build, s_alt, _, _ = self.material.produce_metered_irreversible(
                        'post_build_org', 'post-build', RIGHT_PREFIX_STATE, RIGHT_PREFIX_STATE,
                        self.active_rights(cut), int(self.state()[0]['wallet']), tail,
                        inc_work, 1,
                        lambda k, f, d: self.charge(k, f, d), _emit_suffix_replay,
                        detail=dict(reader=t, edit=v, start=front, route='org', applied=is_applied),
                    )
                    if ok_build and s_alt is not None:
                        loss_alt = float(T.loss(T.logit(s_alt, q), data[0]))
                        loss_fact = float(P.loss(p, data[0]))
                        gain = (loss_alt - loss_fact) if is_applied else (loss_fact - loss_alt)
                        val_sc = float(np.clip(gain / max(float(np.linalg.norm(signed_vec)), 0.001), -1, 1))
                        self._record_edit_observation(t,cut,active,reader_src,q['prev'],belief_b,'org',gain,gain,
                            dict(cut=cut,front=front,fee=ALT_MAINT_FEE+inc_work,tail=tail.cash,
                                 duty_mode=duty_info['mode'],applied=is_applied))
                        self._compile_policies_entry(t, cut, belief_b, tail)
                        return True
                return False

            if candidates:
                verdict_org = first_common(support, lambda u, w, _op: u - w, candidates)
                if verdict_org.accepted:
                    front, o = verdict_org.program[1:]
                    inc_work = sum(work[front:])
                    resident_suffix = inc_work
                    if not self.renewal:
                        if consume_resident(front, o):
                            return
                    else:
                        # Do not decide against an imaginary cold replay
                        # with the resident's suffix price. Either stop on a
                        # resource/dominance bound or bind the actual menu.
                        stock = Stock(self.active_rights(cut), int(self.state()[0]['wallet']))
                        fee = ALT_MAINT_FEE + inc_work
                        reuse = Step('post-build-org', RIGHT_PREFIX_STATE, Phase(fee, fee),
                                     RIGHT_PREFIX_STATE, None)
                        proof_step = Step('post-proof', 0, Phase(proof, proof), 0, None)
                        paired_possible = joint_exposed_partner is not None and not self.c.execute(
                            "SELECT 1 FROM evidence WHERE status='observed' AND edit=? "
                            "AND joint_partner IS NOT NULL LIMIT 1", (v,)).fetchone()
                        protected = resident_refinement_tail(
                            stock, tail, proof_step, reuse, paired_possible=paired_possible,
                            proof_lower=proof)
                        if protected is None:
                            if consume_resident(front, o):
                                return
                        else:
                            resident_candidate = (front, o)
                            proof_tail = protected

            # 2. Metered cold/archive domain proof + step-by-step replay (`{(1,0)}` or 4-mask Shapley)
            wallet_now = int(self.state()[0]['wallet'])

            split_bound = 0

            def _emit_proof(meter: ComputeMeter):
                nonlocal split_bound
                before = meter.spent
                if split_work:
                    meter.spend(split_work, 'prefix_visibility')
                    split_bound = prefix_surplus(work[inert], T.issued(rows[inert]),
                                                 split_masks, tuple(v0 for v0, _ in chosen))
                result = metered_domain_and_quotient(A, rows[inert:], chosen, meter,
                                                      share_rows=share_joint_words)
                if self.renewal and meter.spent-before != proof:
                    raise ValueError('public proof quote disagrees with physical generation')
                return result

            ok_proof, domain_pack, _, _ = self.material.produce_metered_irreversible(
                'post_proof', 'post-proof', 0, 0, self.active_rights(cut),
                wallet_now, proof_tail, proof, 1,
                lambda k, f, d: self.charge(k, f, d), _emit_proof,
                detail=dict(reader=t, edit=v, cut=cut, variants=variants, applied=is_applied,
                            resident_refinement=resident_candidate is not None),
            )
            if not ok_proof or domain_pack is None:
                # A failed purchase is not contrary evidence about the
                # already certified resident; the proof reserved this route.
                if resident_candidate is not None and consume_resident(*resident_candidate):
                    return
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

            K, recipes, _paths, _invalid, selected, _kept = domain_pack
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
            # Carry the actual certified publication from the prefix menu.
            # Historical study overrides can still supply a plain menu.
            archive = starts.archive if hasattr(starts, 'archive') else self.archive_row(cut)
            can_4mask = (
                joint_exposed_partner is not None
                and len(chosen) == 2
                and all(m in selected for m in ((0, 0), (1, 0), (0, 1), (1, 1)))
            )
            best = common_prefix(rows, recipes, selected, starts, inert)
            label, n = best.program
            # The latest product may be invalid for an earlier edit. An
            # older seed competes in the SAME continuation as the resident
            # alternate state, not through an independent spend authority.
            if (self.overlap_checkpoint_leases and n < inert
                    and archive is not None
                    and self.c.execute("SELECT 1 FROM organization WHERE kind=? AND key<>? AND last>? AND last<=? AND last>=? LIMIT 1",
                        (checkpoint.KIND,checkpoint.KEY,n,inert,cut-U.LEASE)).fetchone()):
                count = self.c.execute("SELECT COUNT(*) FROM organization WHERE kind=?", (checkpoint.KIND,)).fetchone()[0]
                quote = inert + int(count)
                overlap_tail = tail
                if self.renewal and self.common_refinement:
                    current_work = sum(work[n:])
                    current_right = RIGHT_PREFIX_STATE if label == 'archive' else 0
                    single = Step('post-build', current_right, Phase(current_work,current_work),0,None)
                    routes = [('single',single)]
                    if resident_candidate is not None:
                        rfront, _ = resident_candidate
                        fee = ALT_MAINT_FEE + sum(work[rfront:])
                        routes.append(('reuse',Step('post-build-org', RIGHT_PREFIX_STATE,
                                                    Phase(fee,fee),RIGHT_PREFIX_STATE,None)))
                    stock = Stock(self.active_rights(cut),int(self.state()[0]['wallet']))
                    overlap_tail = overlap_refinement_tail(
                        stock, tail, tuple(routes), quote, inert+1, sum(work[inert:]),
                        paired_possible=bool(can_4mask and already_joint==0),
                        compare_escrow=8 if resident_candidate is not None else 0)
                    # The original resident reserve remains inviolable.
                    if overlap_tail is not None and resident_candidate is not None:
                        overlap_tail = overlap_tail.both_tests(proof_tail)
                        if not stock.covers(Step('post_overlap_bind',0,Phase(inert+1,inert+1),0,None).pull(overlap_tail)):
                            overlap_tail = None
                if overlap_tail is not None:
                    def _emit_older(meter):
                        return checkpoint.older_inert_seed(self,cut,inert,n,rows,U,meter)
                    ok_old, old, _, _ = self.material.produce_metered_irreversible(
                        'post_overlap_bind', 'post-proof', 0, 0, self.active_rights(cut),
                        int(self.state()[0]['wallet']), overlap_tail, quote, 1,
                        self.charge, _emit_older, detail=dict(reader=t,edit=v,cut=cut,overlap=True,
                                                             protected=overlap_tail.cash))
                    if ok_old and old is not None:
                        label,n='archive',old['front']
                        starts[label,n]=old['S']
                        archive = old
            single_work = sum(work[n:])
            joint_fee = 3 * single_work
            rights_now = self.active_rights(cut)
            do_joint = False
            if can_4mask and already_joint == 0:
                req_j = checkpoint.checkpoint_effect(
                    'post-build', joint_fee, U, guard=2 * joint_fee
                ).pull(tail)
                do_joint = Stock(rights_now, int(self.state()[0]['wallet'])).covers(req_j)

            build_fee = joint_fee if do_joint else single_work
            use_arch_right = RIGHT_PREFIX_STATE if label == 'archive' else 0
            rules, b1_rules = self.certified_rules()

            # Existing paid domain proof already certifies program identity
            # and the invariant prefix. Consume that result directly rather
            # than buying another fork-word search. The original joint
            # admission/floor is deliberately unchanged for paired trials.
            ids = {}
            common = max(0, inert-n)
            shared_quote = None
            surplus = 0
            if self.share_joint_words and do_joint and carrier == 'factored':
                ids = {m: selected[m] for m in split_masks}
                common_work = sum(work[n:n+common])
                shared_quote = len(ids) + common_work + len(set(ids.values()))*(single_work-common_work)
                if n <= inert and len(set(ids.values())) == len(ids):
                    surplus = split_bound
                    shared_quote -= surplus
            build_quote, admission_guard = checkpoint.build_cash(single_work, do_joint, shared_quote)
            single_step = Step('post-build', use_arch_right, Phase(single_work, single_work), 0, None)
            joint_step = (Step('post-build', use_arch_right, Phase(req_j.cash, build_quote), 0, None)
                          if do_joint else None)
            cell = (edit_src, edit_pcls, edit_dir, reader_src)
            formation_cut=None
            # The joint menu is admitted only when both route choices can
            # legally produce the same new alternative state. No unproved
            # eviction, rent model or current reserved edit cash is borrowed.
            if (do_joint and resident_candidate is None and org_obj is None
                    and arm=='unified_full' and self.renewal and self.common_material_admission
                    and self.common_observation_formation
                    and not self.rent_aware_formation and proof>ALT_BIRTH_FEE
                    and self._verification_can_continue(is_applied,obs_index)
                    and self.material.replacement_room('continuation',(),PHYS_MAX_CONTINUATIONS)>=1):
                receipt=getattr(self,'_receipt_settlement',None)
                formation_cut=dict(applied=is_applied,obs=obs_index,proof=proof,
                    receipt_eligible=bool(self.common_receipt_choice and receipt is not None
                                         and receipt[0]==t and receipt[1].editable))
            if resident_candidate is not None:
                rfront, resident = resident_candidate
                fee = ALT_MAINT_FEE + sum(work[rfront:])
                reuse_step = Step('post-build-org', RIGHT_PREFIX_STATE, Phase(fee, fee), RIGHT_PREFIX_STATE, None)
                routes = [('single', single_step, 0), ('reuse', reuse_step, 0)]
                if joint_step is not None:
                    routes.append(('joint', joint_step, 1))
                chosen_route = self._choose_observation_route(
                    t, cut, tail, cell, tuple(routes), 'single')
                remaining = Stock(self.active_rights(cut), int(self.state()[0]['wallet']))
                joint_selected = chosen_route == 'joint' and joint_step is not None and remaining.covers(joint_step.pull(tail))
                if not self.common_refinement and chosen_route in ('reuse', None) and remaining.covers(reuse_step.pull(tail)):
                    if consume_resident(rfront, resident):
                        return
                if not joint_selected:
                    # Exact single effects are equal in the common menu.
                    # If refinement was exhausted, use the real funded
                    # fallback rather than losing an already paid route.
                    fallback = common_route_fallback(remaining, tail,
                                                    (('single',single_step),('reuse',reuse_step)))
                    if self.common_refinement and fallback is not None and fallback[2]=='reuse':
                        if consume_resident(rfront, resident):
                            return
                    do_joint = False
                    shared_quote = None
                    build_fee = build_quote = admission_guard = single_work
            elif do_joint and not self._choose_joint(t, cut, tail, cell, single_step, joint_step, formation=formation_cut):
                do_joint = False
                shared_quote = None
                build_fee = build_quote = admission_guard = single_work
            shared_build = build_quote < build_fee
            # Carry the entire signed suffix across the actual observation,
            # rather than letting later production rediscover its budget.
            build_tail=tail
            if formation_cut is not None and 'resource_word' in formation_cut:
                build_tail=receipt_resource_tail(formation_cut['resource_word'],tail)

            def _emit_build(meter: ComputeMeter):
                init_s = np.zeros(U.SHAPE) if not n else P.read(starts[label,n], U.SHAPE)
                th_pre = [np.array(json.loads(x['frozen']['theta'])) for x in rows[n:inert]]
                j_dum = np.zeros((P.H, 0, P.D, P.D))

                def _advance_packet(s_cur, r_row, th_r, meter):
                    rq = r_row['request']
                    op_r, _, _ = relational_compile_packet_for_q(
                        rq['source'], rq['prev'], T.data(r_row), th_r, (), rules, P, b1_rules,
                        meter=meter, per_row_units=1, per_byte_units=2,
                    )
                    return relational_apply_q(s_cur, j_dum, op_r)[0]

                if shared_build:
                    # No reconstructed word arrays: use the paid recipes'
                    # schedules directly after the certified common prefix.
                    def advance(state, mask, j, m):
                        th = (th_pre[j] if j < common else
                              recipes[ids[mask]][1][n+j-inert])
                        return _advance_packet(state, rows[n+j], th, m)
                    # Buy exact refinements only within proven savings.
                    suffixes = ({mask: recipes[pid][0] for mask, pid in ids.items()}
                                if surplus else None)
                    out = certified_quotient_replay(ids, cut-n, common,
                                                    init_s, advance, meter,
                                                    suffix_words=suffixes)
                    return tuple(out[m] for m in ids)

                def _run_mask(m_key):
                    _, suf = recipes[selected[m_key]]
                    th_full = list(th_pre) + list(suf[max(0, n - inert):])
                    if carrier == 'dense':
                        for r_row in rows[n:]:
                            meter.spend(1 + 2 * len(T.data(r_row)), 'cf_dense_row')
                        s_m, _ = contract(A, carrier, rows[n:], th_full, init_s)
                        return s_m
                    s_cur = init_s
                    for r_row, th_r in zip(rows[n:], th_full, strict=True):
                        s_cur = _advance_packet(s_cur, r_row, th_r, meter)
                    return s_cur

                s_10 = _run_mask(alt_mask)
                if not do_joint:
                    return s_10, None, None
                s_01 = _run_mask((0, 1))
                s_11 = _run_mask((1, 1))
                return s_10, s_01, s_11

            priced_build = checkpoint.checkpoint_effect('post-build', build_quote, U, emit=_emit_build)
            build_detail = dict(reader=t, edit=v, cut=cut, start=n, route=label, joint=do_joint, applied=is_applied)
            if (label == 'archive' and archive is not None
                    and (n, starts[label, n]) == (archive['front'], archive['S'])):
                build_detail['parent_product'] = checkpoint.parent_product(archive)
                build_detail.update(quoted_work=build_quote, single_work=single_work,
                                    shared_quote=shared_quote, inert=inert, carrier=carrier)
                build_detail['admission_guard'] = admission_guard
            ok_build, built_states, _, actual_build_fee = self.material.produce_metered_irreversible(
                'post_build', 'post-build', use_arch_right, 0, rights_now,
                int(self.state()[0]['wallet']), build_tail, priced_build.phase.debit, 1,
                lambda k, f, d: self.charge(k, f, d), priced_build.emit,
                detail=build_detail,
            )
            if not ok_build or built_states is None:
                self.c.execute(
                    'INSERT INTO evidence(reader,edit,edit_applied,cut,obs_index,route,status,gain,shapley_gain,'
                    'joint_partner,joint_gamma,value,edit_source,edit_prev_cls,edit_dir,reader_source,reader_prev_cls,'
                    'belief_permille,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (t, v, is_applied, cut, obs_index, label, 'build-budget', None, None, None, None, None,
                     edit_src, edit_pcls, edit_dir, reader_src, reader_pcls, belief_b,
                     P.pack(dict(cut=cut, quote=build_quote, tail=tail.cash, invalidated=org_rejected_reason))),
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
                # The observation and optional span proof precede the
                # same selected suffix. Neither may spend its resources.
                span_tail=build_tail
                span_projection=self._paid_joint_packet_projection(
                    t,q,data,theta_frozen,(s_10,s_01,s_11),active,joint_exposed_partner,span_tail)
                if span_projection is not None:
                    first=span_projection['prefixes'][0]
                    if any(not math.isclose(first[k],jf[k],rel_tol=1e-8,abs_tol=3e-10)
                           for k in ('d1','d2','d12','gamma','g_hat1','g_hat2')):
                        raise ValueError('joint span does not agree with first-byte projection')
                    joint_detail['span_projection']=span_projection

            shapley_g = self._policy_gain(t, gain, shapley_g)
            value = float(np.clip(shapley_g / max(float(np.linalg.norm(signed_vec)), 0.001), -1, 1))

            born_org = False
            candidate_box = []
            retirement_box=[]
            def make_candidate():
                if candidate_box:
                    return candidate_box[0]
                s_hex = P.array(s_10).hex()
                rec_meta = dict(
                    base=int(selected[base_mask]), alt=int(selected[alt_mask]),
                    mask_len_tuple=list(base_mask),
                    other_v=int(other[0]) if other is not None else -1,
                    other_delta=other[1].tolist() if other is not None else [],
                )
                org = Organization(
                    'continuation', f'alt:{v}:{is_applied}', UNIFIED_BODY_MODEL,
                    {'role': {'eq': 'alt_state'}, 'word_prefix': {'eq': prefix_digest(rows[:cut])}},
                    0, ALT_MAINT_FEE,
                    dict(
                        role='alt_state', makes=RIGHT_PREFIX_STATE, edit=v, applied=is_applied,
                        front=cut, inert=inert, guards=raw_guards, recipes_meta=rec_meta,
                        S_alt=s_hex, S_digest=digest(s_hex), hits=0,
                    ),
                    t, cut,
                )
                candidate_box.append(org)
                return org

            eligible_birth=(arm == 'unified_full' and proof > ALT_BIRTH_FEE
                    and (obs_index < 3 or (self.renewal and self.common_material_admission))
                    and self._verification_can_continue(is_applied, obs_index))
            receipt_choice=formation_cut.get('receipt_selected') if formation_cut is not None else None
            if receipt_choice is not None and receipt_choice['route']!=('joint' if do_joint else 'single'):
                raise ValueError('actual observation differs from selected receipt word')
            receipt=getattr(self,'_receipt_settlement',None)
            receipt_offer=None
            if (eligible_birth and self.renewal and self.common_receipt_choice
                    and self.common_material_admission and not self.rent_aware_formation
                    and receipt is not None and receipt[0]==t and receipt[1].editable
                    and (formation_cut is None or 'selected' not in formation_cut)):
                receipt_offer=dict(settlement=receipt[1],cell=cell)
            want_birth=False
            if eligible_birth:
                if formation_cut is not None and 'selected' in formation_cut:
                    want_birth=formation_cut['selected']=='publish'
                else:
                    want_birth=self._alt_choice(t,cut,tail,proof,v,is_applied,obs_index,
                        candidate_factory=make_candidate,resident_suffix=resident_suffix,
                        retirement_box=retirement_box,
                        **({'demand':demand} if demand else {}),
                        **({'receipt_offer':receipt_offer} if receipt_offer is not None else {}))
                    receipt_choice=receipt_offer.get('selected') if receipt_offer is not None else None
            birth_tail=tail
            if receipt_choice is not None:
                birth_tail=receipt_resource_tail(receipt_choice['resource_word'],tail,
                                                 after=('birth_alt_state','optional_word'))
            if want_birth:
                # Birth is now the actual next operator. Only its
                # remaining suffix is protected, never its own fee twice.
                production_tail=(receipt_resource_tail(receipt_choice['resource_word'],tail,
                                    after=('birth_alt_state',)) if receipt_choice is not None else birth_tail)
                birth_detail=dict(reader=t,edit=v,front=cut,applied=is_applied)
                def _emit_alt_birth(meter: ComputeMeter):
                    meter.spend(ALT_BIRTH_FEE, 'alt_state_birth')
                    candidate=make_candidate()
                    if receipt_choice is not None:
                        identity=digest(candidate.content())
                        if receipt_choice.get('conditional_birth'):
                            # This selected route produced the actual mask
                            # state; its material identity is resolved only now.
                            receipt_choice['material']=identity
                        if (identity!=receipt_choice['material']
                                or [e['key'] for e in retirement_box]!=receipt_choice['retiring']):
                            raise ValueError('material effect differs from selected receipt word')
                    ok=self._replace_optional(tuple(e['key'] for e in retirement_box),(candidate,))
                    if ok and retirement_box:
                        if 'readers' in retirement_box[0]:
                            birth_detail['reader_exchange']=retirement_box[0]
                        else:
                            birth_detail['capacity_regeneration_releases']=list(retirement_box)
                    return ok

                ok_birth, birth_result, _, _ = self.material.produce_metered_irreversible(
                    'birth_alt_state', 'cond-birth', 0, RIGHT_PREFIX_STATE,
                    self.active_rights(cut), int(self.state()[0]['wallet']), production_tail,
                    ALT_BIRTH_FEE, 1,
                    lambda k, f, d: self.charge(k, f, d), _emit_alt_birth,
                    detail=birth_detail,
                )
                born_org = bool(ok_birth and birth_result)
            if receipt_choice is not None and born_org==receipt_choice['birth']:
                # Exactly the selected material effect happened. Only now
                # hand the selected current edit to the actual inherited gate.
                self._settlement_choice=receipt_choice
                tail=birth_tail
            else:
                if receipt_choice is not None:
                    # A selected birth is a material effect, not permission
                    # to silently choose a different edit after it fails.
                    # The inherited transaction rolls back the failed word;
                    # irreversible metered work remains in the burn ledger.
                    raise ValueError('selected receipt material effect did not settle')
                receipt_choice=None

            if receipt_choice is None and not is_applied:
                self._audit_abstention(t,q,data,theta_frozen,s_10,active,gain,build_tail)
            self._record_edit_observation(t,cut,active,reader_src,q['prev'],belief_b,label,gain,shapley_g,
                dict(cut=cut,start=n,proof=proof,fee=actual_build_fee,tail=tail.cash,born_org=born_org,
                     invalidated=org_rejected_reason,applied=is_applied,duty_mode=duty_info['mode'],joint=joint_detail,
                     **({'joint_formation':formation_cut} if formation_cut is not None and 'selected' in formation_cut else {}),
                     **({'receipt_choice':receipt_choice} if receipt_choice is not None else {})),
                joint_partner=j_partner,joint_gamma=j_gamma)
            if arm == 'old_feedback' and obs_index == 1 and is_applied:
                self.mark(t, v, 'observed', gain=gain, value=value, route=label, cut=cut, fee=build_fee)
            self._compile_policies_entry(t, cut, belief_b, tail)

        def _compile_policies_entry(self, t: str, cut: int, belief_b: int, tail: Stock):
            receipt=getattr(self,'_receipt_settlement',None)
            chosen=getattr(self,'_settlement_choice',None)
            if receipt is not None and receipt[0]==t and self.common_receipt_optional_tail:
                # A selected receipt can no longer be displaced by optional
                # policy publication. If its edit is not yet selected,
                # keep the legal funded apply alternative available.
                edit=chosen['edit'] if chosen is not None else receipt[1].editable
                base=Stock(chosen.get('protected_tools',0),chosen['protected_cash']) if chosen is not None else tail
                word=(chosen['resource_word'] if chosen is not None and 'resource_word' in chosen else
                      receipt_resource_signature(receipt_resource_steps(receipt[1],edit)))
                tail=tail.both_tests(receipt_resource_tail(word,base,after=('birth_alt_state','optional_word')))
            if (self.common_optional_words and self.renewal and self.common_receipt_optional_tail
                    and self._policy_producer_eligible()
                    and receipt is not None and receipt[0]==t and getattr(self,'_receipt_optional',None) is not None):
                self._receipt_policy=(t,cut,belief_b,tail)
                return
            self._update_edit_policies_metered(t, cut, belief_b, tail)

        def admit_edit(self, t, eligible):
            """Strict call-time `evidence_version` check: stale certificates are REJECTED and audited!"""
            chosen=getattr(self,'_settlement_choice',None)
            if chosen is not None:
                receipt=getattr(self,'_receipt_settlement',None)
                if (chosen['ticket']!=t or receipt is None or receipt[0]!=t
                        or int(self.state()[0]['version'])!=chosen['cut']
                        or chosen['refund']!=receipt[1].refund
                        or (self._future_admission is not None and
                            self._future_admission!=(t,chosen['edit']))):
                    raise ValueError('edit differs from signed receipt cut')
                if 'resource_word' in chosen:
                    expected=receipt_resource_signature(receipt_resource_steps(receipt[1],chosen['edit'],
                        birth_fee=ALT_BIRTH_FEE if chosen.get('birth') else 0,
                        birth_right=RIGHT_PREFIX_STATE,optional_quote=chosen.get('optional_quote',0)))
                    if chosen['resource_word']!=expected:
                        raise ValueError('signed receipt resource word differs from actual settlement')
                stock=Stock(self.active_rights(chosen['cut']),int(self.state()[0]['wallet']))
                # A mandatory active budget fallback may have less than
                # the optional duty tail. It has no edit authority. Any
                # selected edit or ordinary joint word must preserve tail.
                if (chosen['edit'] or not chosen.get('active')) and not receipt[1].admits(
                        stock,Stock(chosen.get('protected_tools',0),chosen['protected_cash']),chosen['edit']):
                    raise ValueError('signed edit lost protected resources')
                if 'admission' in chosen:
                    if stock.cash!=chosen['cash_at_sign'] or (
                        bool(chosen['admission']) and receipt[1].admits(
                            stock,Stock(0,P.SAFE),True))!=chosen['edit']:
                        raise ValueError('sealed receipt fallback changed before settlement')
                    return bool(chosen['admission'])
                return chosen['edit']
            if self._future_admission is not None:
                if self._future_admission[0] != t:
                    raise ValueError('admission belongs to a different ticket')
                return self._future_admission[1]
            return self._policy_admission(t,eligible)

        def _policy_artifacts(self,cell,belief,stock):
            source,pcls,direction=cell
            ctx=dict(role='edit_policy',source=source,prev_cls=pcls,
                     edit_dir=direction,belief=int(belief))
            return self.material.consume_artifacts(
                'edit_policy',UNIFIED_BODY_MODEL,ctx,stock,
                expected_evidence_version=self._evidence_version_digest())

        def _policy_admission(self,t,eligible):
            """Existing certificate/unknown-policy projection; no new spend."""
            arm, _ = self.config()
            if arm in ('base', 'fixed_8b'):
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

            wallet_now = int(self.state()[0]['wallet'])
            receipt=getattr(self,'_receipt_settlement',None)
            post_cash=(receipt[1].post_refund_cash(wallet_now) if receipt is not None and receipt[0]==t
                       else wallet_now+P.EDIT)
            art=self._policy_artifacts((esrc,epcls,edir),belief_b,Stock(self.active_rights(cut),post_cash))
            if art['stale']:
                cur_ev=self._evidence_version_digest()
                for st_o in art['stale']:
                    old_ev = str(st_o.payload.get('cert', {}).get('evidence_version', ''))
                    self.c.execute(
                        'INSERT INTO stale_policy_audit(ticket, policy_key, policy_ev, current_ev) VALUES(?,?,?,?)',
                        (t, st_o.key, old_ev, cur_ev),
                    )
            if not art['valid']:
                return True
            org, admitted = art['valid'][0]
            if not admitted:
                return True
            return org.payload.get('action', 'skip') != 'skip'

    return UnifiedLifecoreBody, ActionCompatibleAdaptivePort, U, A
