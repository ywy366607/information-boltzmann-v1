"""Stage II: Hierarchical growable generative templates and unified causal masking.

Implements Stage II of `CGB_STAGE2_HIERARCHICAL_GENERATIVE_PROGRAMS_20261127.md`:
1. `ProgramTemplate`: typed, alpha-normalized, scope-bounded causal program templates
   stored via lightweight SQLite persistence (`generative_templates`) in `CausalArchive`
   without duplicating episode payloads or adding per-object neural heads.
2. Bounded Calm-window structural induction (`induce_templates_in_calm_window`):
   alpha-normalizes verified real trajectories, validates cross-context merges via
   exact conjugate NIG marginal/DL savings (`dl_gain_nats > 0`) AND first-order
   directional transfer-kernel alignment (`transfer_alignment >= 0`), and splits along
   distinguishing scope axes when negative transfer / counterexamples appear.
3. Six-direction unified causal masking solver (`infer_missing_role`):
   shared execution across forward prediction (`MOTHER`/`RESPONSE`/`DECISION`/`VALUE`),
   inverse condition/action/participant attribution (`CONDITION`/`ACTION`/`PARTICIPANT`),
   competing template identification (`'template'`), and novel composition (`compose_templates`),
   backed by a checkpoint-persistent `PausableInferenceFrame` stack (`inference_stack`).

Note on sign convention: `ProgramTemplate.dl_gain_nats` stores `-Delta DL` in nats, so a
positive value means strict description-length savings over isolated fitting.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import math
import time
from typing import Any
import uuid

import torch
from torch.nn import functional as F

from scripts.ib_local.causal_relation_program import (
    MOTHER,
    MOTHER_ACTION_ONLY,
    MOTHER_CONDITION_ONLY,
    TRANSITION,
    TRANSPORT,
    VALUE,
    Call,
    Evidence,
    Operation,
    Port,
    PortValue,
    RelationState,
    Variable,
    canonical_port,
    check_program,
    execute,
    is_response_port,
    log_score,
    mechanism,
    posterior,
    relation_features,
)

_KNOWN_OPERATIONS: dict[str, Operation] = {
    MOTHER.name: MOTHER,
    MOTHER_ACTION_ONLY.name: MOTHER_ACTION_ONLY,
    MOTHER_CONDITION_ONLY.name: MOTHER_CONDITION_ONLY,
    TRANSPORT.name: TRANSPORT,
    TRANSITION.name: TRANSITION,
    VALUE.name: VALUE,
}


def _template_feature_mask(template: ProgramTemplate) -> str | None:
    op_names = {c.operation.name for c in getattr(template, 'calls', ())}
    if op_names == {MOTHER_ACTION_ONLY.name}:
        return 'action_only'
    if op_names == {MOTHER_CONDITION_ONLY.name}:
        return 'condition_only'
    return None


def enabled(obj: Any) -> bool:
    return int(getattr(obj, 'stage2_generative_templates_schema', 0) or 0) >= 1


def _operation_from_record(rec: dict) -> Operation:
    name = str(rec['name'])
    if name in _KNOWN_OPERATIONS:
        return _KNOWN_OPERATIONS[name]
    inputs = tuple(canonical_port(p) for p in rec.get('inputs', ()))
    output = canonical_port(rec['output'])
    return Operation(name=name, inputs=inputs, output=output)


def _calls_to_records(calls: tuple[Call, ...]) -> list[dict]:
    out = []
    for c in calls:
        out.append(dict(
            operation=dict(
                name=c.operation.name,
                inputs=[p.value for p in c.operation.inputs],
                output=c.operation.output.value,
            ),
            arguments=[dict(identity=v.identity, port=v.port.value) for v in c.arguments],
            result=dict(identity=c.result.identity, port=c.result.port.value),
        ))
    return out


def _calls_from_records(records: list[dict]) -> tuple[Call, ...]:
    calls = []
    for r in records:
        op = _operation_from_record(r['operation'])
        args = tuple(Variable(str(v['identity']), canonical_port(v['port'])) for v in r['arguments'])
        res = Variable(str(r['result']['identity']), canonical_port(r['result']['port']))
        calls.append(Call(operation=op, arguments=args, result=res))
    return tuple(calls)


def alpha_normalize_calls(calls: tuple[Call, ...] | list[Call]) -> tuple[tuple[Port, ...], tuple[Call, ...], str]:
    """Rename variable identities canonically (`v:<port>:<idx>`) and compute graph signature."""
    seq = tuple(calls)
    if not seq:
        raise ValueError('ProgramTemplate requires at least one Call')
    mapping: dict[tuple[str, str], Variable] = {}
    counts: dict[str, int] = {}
    role_ports: list[Port] = []

    def _canon_var(v: Variable) -> Variable:
        key = (v.identity, v.port.value)
        if key not in mapping:
            idx = counts.get(v.port.value, 0)
            counts[v.port.value] = idx + 1
            mapping[key] = Variable(f'v:{v.port.value}:{idx}', v.port)
            if v.port not in role_ports:
                role_ports.append(v.port)
        return mapping[key]

    produced: set[Variable] = set()
    external_ports: list[Port] = []
    canon_calls: list[Call] = []
    for call in seq:
        if tuple(v.port for v in call.arguments) != call.operation.inputs or call.result.port != call.operation.output:
            raise ValueError(f'incompatible port signature in Call {call.operation.name}')
        c_args = tuple(_canon_var(v) for v in call.arguments)
        for v in c_args:
            if v not in produced and v.port not in external_ports:
                external_ports.append(v.port)
        c_res = _canon_var(call.result)
        produced.add(c_res)
        canon_calls.append(Call(operation=call.operation, arguments=c_args, result=c_res))

    check_program([c.operation for c in canon_calls], external_ports)
    sig_payload = json.dumps(_calls_to_records(tuple(canon_calls)), sort_keys=True, separators=(',', ':'))
    sig_hash = hashlib.sha256(sig_payload.encode('utf-8')).hexdigest()[:16]
    return tuple(role_ports), tuple(canon_calls), sig_hash


@dataclass(frozen=True)
class ProgramTemplate:
    template_id: str
    version: int
    parent_id: str | None
    role_ports: tuple[Port, ...]
    calls: tuple[Call, ...]
    scope_axes: tuple[tuple[float, ...], ...] = ()
    scope_bounds: tuple[float, ...] = ()
    scope_signs: tuple[float, ...] = ()
    shared_prior_ref: str = ''
    evidence_refs: tuple[str, ...] = ()
    dl_gain_nats: float = 0.0
    active: bool = True
    amortized_uses: int = 0
    negative_transfer_count: int = 0
    metadata: dict = field(default_factory=dict, compare=False)

    @property
    def structure_signature(self) -> str:
        _, _, sig = alpha_normalize_calls(self.calls)
        return sig

    def applicable(self, source: torch.Tensor) -> torch.Tensor:
        """Match `GenerativeBank.applicable` convention: `sign * (proj - bound) <= tol` is inside."""
        src = source.unsqueeze(0) if source.ndim == 1 else source
        if not self.scope_axes:
            return torch.ones(src.shape[0], dtype=torch.bool, device=src.device)
        axes = src.new_tensor(self.scope_axes)
        bounds = src.new_tensor(self.scope_bounds)
        signs = src.new_tensor(self.scope_signs)
        projection = src @ axes.T  # (B, S)
        residual = signs[None] * (projection - bounds[None])
        tolerance = torch.finfo(src.dtype).eps * (1.0 + projection.abs() + bounds[None].abs()) * 8.0
        return (residual <= tolerance).all(-1)

    def to_record(self) -> dict:
        return dict(
            template_id=str(self.template_id),
            version=int(self.version),
            parent_id=(None if self.parent_id is None else str(self.parent_id)),
            role_ports=[p.value for p in self.role_ports],
            calls=_calls_to_records(self.calls),
            scope_axes=[[float(x) for x in ax] for ax in self.scope_axes],
            scope_bounds=[float(b) for b in self.scope_bounds],
            scope_signs=[float(s) for s in self.scope_signs],
            shared_prior_ref=str(self.shared_prior_ref),
            evidence_refs=[str(r) for r in self.evidence_refs],
            dl_gain_nats=float(self.dl_gain_nats),
            active=bool(self.active),
            amortized_uses=int(self.amortized_uses),
            negative_transfer_count=int(self.negative_transfer_count),
            metadata=dict(self.metadata),
        )

    @classmethod
    def from_record(cls, rec: dict) -> ProgramTemplate:
        return cls(
            template_id=str(rec['template_id']),
            version=int(rec['version']),
            parent_id=(None if rec.get('parent_id') is None else str(rec['parent_id'])),
            role_ports=tuple(canonical_port(p) for p in rec.get('role_ports', ())),
            calls=_calls_from_records(rec['calls']),
            scope_axes=tuple(tuple(float(x) for x in ax) for ax in rec.get('scope_axes', ())),
            scope_bounds=tuple(float(b) for b in rec.get('scope_bounds', ())),
            scope_signs=tuple(float(s) for s in rec.get('scope_signs', ())),
            shared_prior_ref=str(rec.get('shared_prior_ref', '')),
            evidence_refs=tuple(str(r) for r in rec.get('evidence_refs', ())),
            dl_gain_nats=float(rec.get('dl_gain_nats', 0.0)),
            active=bool(rec.get('active', True)),
            amortized_uses=int(rec.get('amortized_uses', 0)),
            negative_transfer_count=int(rec.get('negative_transfer_count', 0)),
            metadata=dict(rec.get('metadata', {})),
        )


@dataclass(frozen=True)
class PausableInferenceFrame:
    frame_id: str
    unknown_id: str
    target_role: str
    candidate_ids: tuple[str, ...]
    log_weights: tuple[float, ...]
    open_roles: tuple[str, ...] = ()
    observed_event_ids: tuple[str, ...] = ()
    created_clock: int = 0
    updated_clock: int = 0
    status: str = 'suspended'
    payload: dict = field(default_factory=dict, compare=False)
    joint_candidates: tuple[dict, ...] = ()
    bindings_summary: dict = field(default_factory=dict, compare=False)

    def to_record(self) -> dict:
        return dict(
            frame_id=str(self.frame_id),
            unknown_id=str(self.unknown_id),
            target_role=str(self.target_role),
            candidate_ids=[str(c) for c in self.candidate_ids],
            log_weights=[float(w) for w in self.log_weights],
            open_roles=[str(r) for r in self.open_roles],
            observed_event_ids=[str(e) for e in self.observed_event_ids],
            created_clock=int(self.created_clock),
            updated_clock=int(self.updated_clock),
            status=str(self.status),
            payload=dict(self.payload),
            joint_candidates=[dict(j) for j in self.joint_candidates],
            bindings_summary=dict(self.bindings_summary),
        )

    @classmethod
    def from_record(cls, rec: dict) -> PausableInferenceFrame:
        return cls(
            frame_id=str(rec['frame_id']),
            unknown_id=str(rec['unknown_id']),
            target_role=str(rec['target_role']),
            candidate_ids=tuple(str(c) for c in rec.get('candidate_ids', ())),
            log_weights=tuple(float(w) for w in rec.get('log_weights', ())),
            open_roles=tuple(str(r) for r in rec.get('open_roles', ())),
            observed_event_ids=tuple(str(e) for e in rec.get('observed_event_ids', ())),
            created_clock=int(rec.get('created_clock', 0)),
            updated_clock=int(rec.get('updated_clock', 0)),
            status=str(rec.get('status', 'suspended')),
            payload=dict(rec.get('payload', {})),
            joint_candidates=tuple(dict(j) for j in rec.get('joint_candidates', ())),
            bindings_summary=dict(rec.get('bindings_summary', {})),
        )


def ensure_stage2_tables(archive) -> None:
    if archive is None:
        return
    archive.db.executescript('''
        CREATE TABLE IF NOT EXISTS generative_templates (
            template_id TEXT PRIMARY KEY,
            version INTEGER NOT NULL,
            parent_id TEXT,
            active INTEGER NOT NULL,
            dl_gain_nats REAL NOT NULL,
            amortized_uses INTEGER NOT NULL DEFAULT 0,
            negative_transfer_count INTEGER NOT NULL DEFAULT 0,
            updated_clock INTEGER NOT NULL,
            payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS generative_template_versions (
            template_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            updated_clock INTEGER NOT NULL,
            payload TEXT NOT NULL,
            PRIMARY KEY (template_id, version)
        );
        CREATE INDEX IF NOT EXISTS generative_templates_active_idx
            ON generative_templates(active, dl_gain_nats DESC);
        CREATE TABLE IF NOT EXISTS inference_stack (
            frame_id TEXT PRIMARY KEY,
            unknown_id TEXT NOT NULL,
            status TEXT NOT NULL,
            created_clock INTEGER NOT NULL,
            updated_clock INTEGER NOT NULL,
            payload TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS inference_stack_unknown_idx
            ON inference_stack(unknown_id, status);
        CREATE TABLE IF NOT EXISTS template_prequential_scores (
            template_id TEXT NOT NULL,
            template_version INTEGER NOT NULL,
            event_id TEXT NOT NULL,
            target_port TEXT NOT NULL,
            coordinate_version TEXT NOT NULL,
            log_score_per_dim REAL NOT NULL,
            clock INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (template_id, template_version, event_id, target_port, coordinate_version)
        );
        CREATE INDEX IF NOT EXISTS idx_prequential_port_coord_event
            ON template_prequential_scores(target_port, coordinate_version, event_id);
    ''')


def save_template(archive, template: ProgramTemplate, *, clock: int = 0) -> None:
    if archive is None:
        return
    ensure_stage2_tables(archive)
    eng = getattr(archive, 'engine', None)
    mdl = None if eng is None else getattr(eng, 'model', None)
    enc_dim = int(getattr(getattr(mdl, 'encoder', None), 'out_features', 0) or 0)
    if isinstance(template.metadata, dict):
        if enc_dim > 0 and 'enc_dim' not in template.metadata:
            template.metadata['enc_dim'] = enc_dim
        if not template.metadata.get('composed_from') and 'mdl_delta_total' not in template.metadata:
            template.metadata['mdl_delta_total'] = float(template.dl_gain_nats)
        template.metadata.setdefault('score_contract_version', 2)
    payload = json.dumps(template.to_record(), sort_keys=True, separators=(',', ':'), allow_nan=False)
    with archive.db:
        archive.db.execute(
            '''INSERT OR REPLACE INTO generative_templates VALUES (
                ?,?,?,?,?,?,?,?,?
            )''',
            (
                str(template.template_id),
                int(template.version),
                template.parent_id,
                1 if template.active else 0,
                float(template.dl_gain_nats),
                int(template.amortized_uses),
                int(template.negative_transfer_count),
                int(clock),
                payload,
            ),
        )
        archive.db.execute(
            '''INSERT OR REPLACE INTO generative_template_versions VALUES (?,?,?,?)''',
            (
                str(template.template_id),
                int(template.version),
                int(clock),
                payload,
            ),
        )


def load_template(archive, template_id: str, *, version: int | None = None) -> ProgramTemplate | None:
    if archive is None:
        return None
    ensure_stage2_tables(archive)
    col_uses = 0
    if version is not None:
        ver_i = int(version)
        row = archive.db.execute(
            'SELECT payload FROM generative_template_versions WHERE template_id=? AND version=?',
            (str(template_id), ver_i),
        ).fetchone()
        if row is None:
            row2 = archive.db.execute(
                'SELECT payload, amortized_uses FROM generative_templates WHERE template_id=? AND version=?',
                (str(template_id), ver_i),
            ).fetchone()
            if row2 is None:
                return None
            row = (row2[0],)
            col_uses = int(row2[1] or 0)
    else:
        row2 = archive.db.execute(
            'SELECT payload, amortized_uses FROM generative_templates WHERE template_id=?',
            (str(template_id),),
        ).fetchone()
        if row2 is None:
            return None
        row = (row2[0],)
        col_uses = int(row2[1] or 0)
    if row is None:
        return None
    rec = json.loads(row[0])
    if col_uses > int(rec.get('amortized_uses', 0) or 0):
        rec['amortized_uses'] = col_uses
    return ProgramTemplate.from_record(rec)


def list_templates(archive, *, active_only: bool = True) -> list[ProgramTemplate]:
    if archive is None:
        return []
    ensure_stage2_tables(archive)
    sql = 'SELECT payload, amortized_uses FROM generative_templates'
    if active_only:
        sql += ' WHERE active=1'
    sql += ' ORDER BY dl_gain_nats DESC, amortized_uses DESC, template_id ASC'
    rows = archive.db.execute(sql).fetchall()
    out: list[ProgramTemplate] = []
    for raw_p, col_u in rows:
        rec = json.loads(raw_p)
        cu = int(col_u or 0)
        if cu > int(rec.get('amortized_uses', 0) or 0):
            rec['amortized_uses'] = cu
        out.append(ProgramTemplate.from_record(rec))
    return out


def _default_seed_templates() -> tuple[ProgramTemplate, ProgramTemplate]:
    c_var = Variable('condition', Port.CONDITION)
    a_var = Variable('action', Port.ACTION)
    m_var = Variable('mother', Port.MOTHER)
    d_var = Variable('decision', Port.DECISION)
    v_var = Variable('value', Port.VALUE)

    med_calls = (
        Call(MOTHER, (c_var, a_var), m_var),
        Call(TRANSPORT, (c_var, a_var, m_var), d_var),
        Call(VALUE, (d_var,), v_var),
    )
    med_ports, med_canon, med_sig = alpha_normalize_calls(med_calls)
    med = ProgramTemplate(
        template_id='tmpl:mediated_v0',
        version=1,
        parent_id=None,
        role_ports=med_ports,
        calls=med_canon,
        shared_prior_ref='seed:mediated',
        dl_gain_nats=0.0,
        active=True,
        metadata={'seed': True, 'signature': med_sig},
    )

    dir_calls = (
        Call(TRANSITION, (c_var, a_var), d_var),
        Call(VALUE, (d_var,), v_var),
    )
    dir_ports, dir_canon, dir_sig = alpha_normalize_calls(dir_calls)
    direct = ProgramTemplate(
        template_id='tmpl:direct_v0',
        version=1,
        parent_id=None,
        role_ports=dir_ports,
        calls=dir_canon,
        shared_prior_ref='seed:direct',
        dl_gain_nats=0.0,
        active=True,
        metadata={'seed': True, 'signature': dir_sig},
    )
    return med, direct


def seed_default_templates(archive, *, clock: int = 0) -> list[ProgramTemplate]:
    seeds = _default_seed_templates()
    if archive is None:
        return list(seeds)
    ensure_stage2_tables(archive)
    out = []
    for tmpl in seeds:
        existing = load_template(archive, tmpl.template_id)
        if existing is None:
            save_template(archive, tmpl, clock=clock)
            out.append(tmpl)
        else:
            out.append(existing)
    return out


def configure(
    engine,
    *,
    max_templates: int = 32,
    calm_interval: int = 4,
    max_candidates: int = 8,
    max_replay_bytes: int = 262144,
    budget_ms: float = 250.0,
    min_dl_gain_nats: float = 0.5,
    prior_weight: float | None = None,
) -> dict:
    from scripts.ib_local import stage1_prior_and_ledger as st1

    if not st1.enabled(engine):
        st1.configure(engine, prior_weight=(0.5 if prior_weight is None else float(prior_weight)))
    elif prior_weight is not None:
        st1.configure(engine, prior_weight=float(prior_weight))

    cap = max(2, int(max_templates))
    interval = max(1, int(calm_interval))
    cands = max(1, int(max_candidates))
    rbytes = max(256, int(max_replay_bytes))
    bms = max(1.0, float(budget_ms))
    min_gain = float(min_dl_gain_nats)

    for target in (engine, engine.model):
        target.stage2_generative_templates_schema = 1
        target.stage2_max_templates = cap
        target.stage2_calm_interval = interval
        target.stage2_max_candidates = cands
        target.stage2_max_replay_bytes = rbytes
        target.stage2_budget_ms = bms
        target.stage2_min_dl_gain_nats = min_gain

    archive = getattr(engine.model, '_causal_archive', None)
    if archive is not None:
        ensure_stage2_tables(archive)
        seed_default_templates(archive, clock=int(getattr(engine.model.memory, 'clock', 0) or 0))
    return dict(
        schema=1,
        max_templates=cap,
        calm_interval=interval,
        max_candidates=cands,
        max_replay_bytes=rbytes,
        budget_ms=bms,
        min_dl_gain_nats=min_gain,
    )


def compose_templates(
    template_a: ProgramTemplate,
    template_b: ProgramTemplate,
    *,
    template_id: str | None = None,
) -> ProgramTemplate:
    """Direction 5 composition: chain `template_a` outputs into compatible ports of `template_b`."""
    shared_inputs: dict[Port, Variable] = {}
    produced_by_a: dict[Port, Variable] = {}
    composed: list[Call] = []

    for call in template_a.calls:
        new_args = []
        for arg in call.arguments:
            if arg.port in produced_by_a:
                new_args.append(produced_by_a[arg.port])
            else:
                v = shared_inputs.setdefault(arg.port, Variable(f'comp:{arg.port.value}:in', arg.port))
                new_args.append(v)
        out_v = Variable(f'comp:{call.result.port.value}:{len(composed)}', call.result.port)
        produced_by_a[out_v.port] = out_v
        composed.append(Call(call.operation, tuple(new_args), out_v))

    produced_all = dict(produced_by_a)
    for call in template_b.calls:
        new_args = []
        for arg in call.arguments:
            if arg.port in produced_all:
                new_args.append(produced_all[arg.port])
            else:
                v = shared_inputs.setdefault(arg.port, Variable(f'comp:{arg.port.value}:in', arg.port))
                new_args.append(v)
        out_v = Variable(f'comp:{call.result.port.value}:{len(composed)}', call.result.port)
        produced_all[out_v.port] = out_v
        composed.append(Call(call.operation, tuple(new_args), out_v))

    role_ports, canon_calls, sig = alpha_normalize_calls(tuple(composed))
    extra_ports = tuple(
        p for p in (*template_a.role_ports, *template_b.role_ports) if p not in role_ports
    )
    all_ports = role_ports + tuple(dict.fromkeys(extra_ports))
    refs = tuple(dict.fromkeys((*template_a.evidence_refs, *template_b.evidence_refs)))[:16]
    tid = template_id or f'tmpl:comp_{sig[:8]}_v1'
    return ProgramTemplate(
        template_id=tid,
        version=1,
        parent_id=template_a.template_id,
        role_ports=all_ports,
        calls=canon_calls,
        scope_axes=template_a.scope_axes + template_b.scope_axes,
        scope_bounds=template_a.scope_bounds + template_b.scope_bounds,
        scope_signs=template_a.scope_signs + template_b.scope_signs,
        shared_prior_ref=template_a.shared_prior_ref or template_b.shared_prior_ref,
        evidence_refs=refs,
        dl_gain_nats=float(template_a.dl_gain_nats + template_b.dl_gain_nats),
        active=True,
        metadata={'composed_from': [template_a.template_id, template_b.template_id], 'signature': sig},
    )


def _encode_facts(model, facts: tuple[Evidence, ...] | list[Evidence], *, feature_mask: str | None = None):
    enc = model.encoder
    raw_cond = torch.cat([e.source for e in facts])
    s = enc(raw_cond)
    a = enc(torch.cat([e.action for e in facts]))
    if feature_mask == 'action_only':
        s = torch.zeros_like(s)
    elif feature_mask == 'condition_only':
        a = torch.zeros_like(a)
    raw_outs = [e.outcome for e in facts if not e.encoded]
    enc_outs = [] if not raw_outs else list(enc(torch.cat(raw_outs)).split([len(v) for v in raw_outs]))
    cursor = 0
    outs = []
    for e in facts:
        if e.encoded:
            outs.append(e.outcome)
        else:
            outs.append(enc_outs[cursor])
            cursor += 1
    target = torch.cat(outs)
    prior = model.long_predictor(torch.cat((s, a), -1))
    prior = prior + model.mother_from_boundary(prior)
    legacy = getattr(model, 'joint_relation_update_schema', None) != 1
    x = relation_features(model, s, a, legacy=legacy)
    return x, target - prior, raw_cond


@torch.no_grad()
def check_target_collision_floor(
    model,
    facts_a: tuple[Evidence, ...] | list[Evidence],
    facts_b: tuple[Evidence, ...] | list[Evidence],
    *,
    feature_mask: str | None = None,
    cos_threshold: float = 0.85,
    collision_tol_per_dim: float = 0.25,
):
    """Compute the exact `merged_targets_error_floor` (`||y_1 - y_2||^2 / 4`) diagnostic across two groups."""
    from scripts.ib_local.compositional_contracts import CollisionBoundaryReceipt

    fa = tuple(facts_a or ())
    fb = tuple(facts_b or ())
    if not fa or not fb:
        return CollisionBoundaryReceipt(
            group_a_count=len(fa),
            group_b_count=len(fb),
            target_dim=0,
            cos_threshold=float(cos_threshold),
            near_input_pair_count=0,
            max_near_input_collision_floor=0.0,
            max_near_input_collision_floor_per_dim=0.0,
            mean_group_target_floor=0.0,
            mean_group_target_floor_per_dim=0.0,
            collision_tol_per_dim=float(collision_tol_per_dim),
            collision_exceeds_tol=False,
            action_recommendation='insufficient_groups',
        )

    xa, ya, _ = _encode_facts(model, fa, feature_mask=feature_mask)
    xb, yb, _ = _encode_facts(model, fb, feature_mask=feature_mask)
    xa64 = xa.detach().double()
    xb64 = xb.detach().double()
    ya64 = ya.detach().double()
    yb64 = yb.detach().double()
    d_out = max(1, int(ya64.shape[-1]))

    # Pairwise cosine similarity on encoded relation features (shared-code proximity).
    xa_n = xa64 / xa64.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    xb_n = xb64 / xb64.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cos_mat = xa_n @ xb_n.T  # (Na, Nb)
    # Pairwise exact collision risk floor: ||y_a[i] - y_b[j]||^2 / 4.
    diff_sq = (ya64.unsqueeze(1) - yb64.unsqueeze(0)).square().sum(dim=-1)  # (Na, Nb)
    floors = 0.25 * diff_sq

    near_mask = cos_mat >= float(cos_threshold)
    near_count = int(near_mask.sum().item())
    if near_count > 0:
        max_near_floor = float(floors[near_mask].max().item())
    else:
        max_near_floor = 0.0
    max_near_per_dim = max_near_floor / float(d_out)

    mean_diff = ya64.mean(dim=0) - yb64.mean(dim=0)
    mean_floor = 0.25 * float((mean_diff * mean_diff).sum().item())
    mean_floor_per_dim = mean_floor / float(d_out)

    # A cosine threshold describes proximity, not equality of effective codes.
    # Only EXACT equal features force the common residual readout in the theorem.
    exact_mask = (xa64.unsqueeze(1) == xb64.unsqueeze(0)).all(-1)
    exact_count = int(exact_mask.sum())
    forced_floor = float(floors[exact_mask].max()) if exact_count else 0.
    exceeds = bool(exact_count and forced_floor / d_out > float(collision_tol_per_dim))
    rec_act = ('split_domain_or_add_binding' if exceeds else
               'inspect_nearby_targets' if near_count and max_near_per_dim > float(collision_tol_per_dim)
               else 'no_forced_collision_detected')
    return CollisionBoundaryReceipt(
        group_a_count=len(fa),
        group_b_count=len(fb),
        target_dim=d_out,
        cos_threshold=float(cos_threshold),
        near_input_pair_count=near_count,
        max_near_input_collision_floor=max_near_floor,
        max_near_input_collision_floor_per_dim=max_near_per_dim,
        mean_group_target_floor=mean_floor,
        mean_group_target_floor_per_dim=mean_floor_per_dim,
        collision_tol_per_dim=float(collision_tol_per_dim),
        collision_exceeds_tol=exceeds,
        action_recommendation=rec_act,
        exact_collision_pairs=exact_count,
        proven_collision_floor=forced_floor,
        proximity_only=bool(near_count and not exact_count),
    )


@torch.no_grad()
def description_length_gain(
    model,
    facts_a: tuple[Evidence, ...] | list[Evidence],
    facts_b: tuple[Evidence, ...] | list[Evidence],
    *,
    ridge: float = 0.1,
    noise_prior=None,
    min_dl_gain_nats: float = 0.5,
    num_calls: int = 1,
    num_scope_axes: int = 0,
    calls=None,
    feature_mask: str | None = None,
    counterexample_tol: float = 0.5,
) -> dict:
    """Evaluate exact O(d^3) DL gain (`dl_gain_nats = -Delta DL`) and counterexample-guarded transfer."""
    from scripts.ib_local.primal_sufficient_stats import (
        PrimalSufficientStats,
        conjugate_relation_transfer,
        primal_description_length_gain,
    )

    fa = tuple(facts_a)
    fb_raw = tuple(facts_b)
    seen_fids = {e.fact_id for e in fa if e.fact_id}
    fb = tuple(e for e in fb_raw if not (e.fact_id and e.fact_id in seen_fids))
    if not fa or not fb:
        return dict(
            dl_gain_nats=-1e9,
            delta_dl_nats=1e9,
            transfer_alignment=0.0,
            cross_transfer_gain=-1e9,
            min_fact_delta=-1e9,
            counterexample_rejected=True,
            negative_transfer=False if (fa and fb_raw and not fb) else True,
            accepted=False,
            reason=('redundant_overlap' if (fa and fb_raw and not fb) else 'empty_group'),
        )
    if noise_prior is None and hasattr(model, 'relation_basis'):
        noise_prior = model.relation_basis.noise(mother=True, transport=False)

    xa, ya, _ = _encode_facts(model, fa, feature_mask=feature_mask)
    xb, yb, _ = _encode_facts(model, fb, feature_mask=feature_mask)
    st_a = PrimalSufficientStats.from_design(xa, ya)
    st_b = PrimalSufficientStats.from_design(xb, yb)
    pdiag = primal_description_length_gain(
        st_a,
        st_b,
        ridge=ridge,
        noise_prior=noise_prior,
        min_dl_gain_nats=min_dl_gain_nats,
        num_calls=num_calls,
        num_scope_axes=num_scope_axes,
        calls=calls,
    )
    ev_a = float(pdiag['ev_a'])
    ev_b = float(pdiag['ev_b'])
    ev_pool = float(pdiag['ev_pool'])
    code_overhead = float(pdiag['code_overhead'])
    dl_gain_nats = float(pdiag['dl_gain_nats'])
    transfer_alignment = float(pdiag['transfer_alignment'])

    xfer = conjugate_relation_transfer(
        model, fa, fb, ridge=ridge, counterexample_tol=counterexample_tol, feature_mask=feature_mask,
    )
    coll_receipt = check_target_collision_floor(model, fa, fb, feature_mask=feature_mask)
    gain_a_to_b = float(xfer['gain_a_to_b'])
    gain_b_to_a = float(xfer['gain_b_to_a'])
    cross_transfer_gain = float(xfer['mean_transfer_gain'])
    min_fact_delta = float(xfer['min_fact_delta'])
    counterexample_rejected = bool(xfer['counterexample_rejected'])
    negative_transfer = (transfer_alignment < 0.0) or (cross_transfer_gain < 0.0) or counterexample_rejected
    accepted = (not negative_transfer) and (dl_gain_nats >= float(min_dl_gain_nats))
    return dict(
        ev_a=ev_a,
        ev_b=ev_b,
        ev_pool=ev_pool,
        code_overhead=code_overhead,
        dl_gain_nats=dl_gain_nats,
        delta_dl_nats=-dl_gain_nats,
        transfer_alignment=transfer_alignment,
        gain_a_to_b=gain_a_to_b,
        gain_b_to_a=gain_b_to_a,
        cross_transfer_gain=cross_transfer_gain,
        min_fact_delta=min_fact_delta,
        counterexample_rejected=counterexample_rejected,
        negative_transfer=negative_transfer,
        accepted=accepted,
        collision_boundary=coll_receipt.to_record(),
    )


@torch.no_grad()
def split_template_on_negative_transfer(
    model,
    parent: ProgramTemplate,
    facts_a: tuple[Evidence, ...] | list[Evidence],
    facts_b: tuple[Evidence, ...] | list[Evidence],
    *,
    archive=None,
    clock: int = 0,
) -> tuple[ProgramTemplate, ProgramTemplate]:
    """Split a template along its distinguishing condition axis while retaining all evidence."""
    fa = tuple(facts_a)
    fb = tuple(facts_b)
    if not fa or not fb:
        raise ValueError('both contrast branches must contain at least one Evidence item')
    raw_a = torch.cat([e.source for e in fa], 0)
    raw_b = torch.cat([e.source for e in fb], 0)
    diff = raw_b.mean(0) - raw_a.mean(0)
    if float(diff.norm()) <= 1e-8:
        cat = torch.cat((raw_a, raw_b), 0)
        centered = cat - cat.mean(0)
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        axis = vh[0]
    else:
        axis = F.normalize(diff.unsqueeze(0), dim=-1)[0]

    proj_a = raw_a @ axis
    proj_b = raw_b @ axis
    mean_pa = float(proj_a.mean())
    mean_pb = float(proj_b.mean())
    bound = 0.5 * (mean_pa + mean_pb)
    # Match GenerativeBank.applicable: sign * (proj - bound) <= 0 means inside.
    sign_a = 1.0 if mean_pa <= bound else -1.0
    sign_b = -sign_a
    axis_tuple = tuple(float(v) for v in axis.detach().cpu().tolist())

    refs_a = tuple(dict.fromkeys(e.fact_id for e in fa if e.fact_id))
    refs_b = tuple(dict.fromkeys(e.fact_id for e in fb if e.fact_id))
    coll_split = check_target_collision_floor(model, fa, fb, feature_mask=_template_feature_mask(parent))
    next_v = int(parent.version) + 1
    meta_base = {
        k: v for k, v in parent.metadata.items() if k != 'seed'
    }
    meta_base['collision_floor_before_split'] = coll_split.to_record()
    child_a = ProgramTemplate(
        template_id=f'{parent.template_id}:a_v{next_v}',
        version=next_v,
        parent_id=parent.template_id,
        role_ports=parent.role_ports,
        calls=parent.calls,
        scope_axes=parent.scope_axes + (axis_tuple,),
        scope_bounds=parent.scope_bounds + (float(bound),),
        scope_signs=parent.scope_signs + (float(sign_a),),
        shared_prior_ref=parent.shared_prior_ref,
        evidence_refs=(refs_a or parent.evidence_refs),
        dl_gain_nats=max(0.0, float(parent.dl_gain_nats)),
        active=True,
        amortized_uses=0,
        negative_transfer_count=0,
        metadata={**meta_base, 'split_branch': 'a', 'split_from': parent.template_id},
    )
    child_b = ProgramTemplate(
        template_id=f'{parent.template_id}:b_v{next_v}',
        version=next_v,
        parent_id=parent.template_id,
        role_ports=parent.role_ports,
        calls=parent.calls,
        scope_axes=parent.scope_axes + (axis_tuple,),
        scope_bounds=parent.scope_bounds + (float(bound),),
        scope_signs=parent.scope_signs + (float(sign_b),),
        shared_prior_ref=parent.shared_prior_ref,
        evidence_refs=(refs_b or parent.evidence_refs),
        dl_gain_nats=max(0.0, float(parent.dl_gain_nats)),
        active=True,
        amortized_uses=0,
        negative_transfer_count=0,
        metadata={**meta_base, 'split_branch': 'b', 'split_from': parent.template_id},
    )
    if archive is not None:
        retired = replace(
            parent,
            active=False,
            negative_transfer_count=int(parent.negative_transfer_count) + 1,
        )
        save_template(archive, retired, clock=clock)
        save_template(archive, child_a, clock=clock)
        save_template(archive, child_b, clock=clock)
    return child_a, child_b


def _facts_byte_size(facts: tuple[Evidence, ...] | list[Evidence]) -> int:
    total = 0
    for e in facts:
        for t in (e.source, e.action, e.outcome):
            total += int(t.element_size() * t.nelement())
    return total


def _load_fact_group(archive, episode_ids: list[int], max_facts: int = 8) -> tuple[Evidence, ...]:
    from scripts.ib_local.shared_unknown_bindings import _evidence

    loaded: list[Evidence] = []
    seen: set[int] = set()
    for eid in episode_ids:
        eid_i = int(eid)
        if eid_i <= 0 or eid_i in seen:
            continue
        seen.add(eid_i)
        try:
            evs = _evidence(archive, eid_i)
        except (KeyError, ValueError):
            continue
        for ev in evs:
            if is_response_port(ev.kind) and ev.observed:
                loaded.append(ev)
                break
        if len(loaded) >= max_facts:
            break
    return tuple(loaded)


@torch.no_grad()
def _fit_empirical_scope(
    facts: tuple[Evidence, ...] | list[Evidence],
    *,
    max_axes: int = 2,
    margin_frac: float = 0.5,
) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...], tuple[float, ...]]:
    """Construct bounded empirical halfspace applicability constraints around observed condition support."""
    if len(facts) < 2:
        return (), (), ()
    raw = torch.cat([e.source for e in facts], 0).float()
    centered = raw - raw.mean(0, keepdim=True)
    axes_list: list[tuple[float, ...]] = []
    bounds_list: list[float] = []
    signs_list: list[float] = []

    candidate_dirs: list[torch.Tensor] = []
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    for k in range(min(int(max_axes), len(vh))):
        u = vh[k]
        if float((raw @ u).std(unbiased=False)) > 1e-6:
            candidate_dirs.append(u)
    if not candidate_dirs:
        mean_dir = raw.mean(0)
        if float(mean_dir.norm()) > 1e-8:
            candidate_dirs.append(F.normalize(mean_dir.unsqueeze(0), dim=-1)[0])

    for u in candidate_dirs[:max(1, int(max_axes))]:
        proj = raw @ u
        lo = float(proj.min())
        hi = float(proj.max())
        std = float(proj.std(unbiased=False))
        span = max(hi - lo, std, 0.5)
        margin = float(margin_frac) * span + 0.25
        u_tup = tuple(float(v) for v in u.detach().cpu().tolist())
        # Upper bound: +1 * (proj - (hi + margin)) <= 0 => proj <= hi + margin
        axes_list.append(u_tup)
        bounds_list.append(float(hi + margin))
        signs_list.append(1.0)
        # Lower bound: -1 * (proj - (lo - margin)) <= 0 => proj >= lo - margin
        axes_list.append(u_tup)
        bounds_list.append(float(lo - margin))
        signs_list.append(-1.0)

    return tuple(axes_list), tuple(bounds_list), tuple(signs_list)


def update_template_lifecycle_from_use(
    archive,
    template_id: str,
    realized_gain: float,
    *,
    clock: int = 0,
) -> dict:
    """Update probation/active template lifecycle strictly from downstream realized use."""
    if archive is None:
        return dict(updated=False, reason='no_archive')
    tmpl = load_template(archive, template_id)
    if tmpl is None or tmpl.metadata.get('seed'):
        return dict(updated=False, reason='missing_or_seed')

    g_val = float(realized_gain)
    meta = dict(tmpl.metadata or {})
    lifecycle = str(meta.get('lifecycle_status', 'active'))
    new_active = bool(tmpl.active)
    new_dl = float(tmpl.dl_gain_nats)
    new_neg = int(tmpl.negative_transfer_count)

    if lifecycle == 'probation':
        uses = int(meta.get('probation_uses', 0)) + 1
        net = float(meta.get('probation_net_gain', 0.0)) + g_val
        meta['probation_uses'] = uses
        meta['probation_net_gain'] = net
        if uses >= 2 and net > 0.0:
            lifecycle = 'active'
            new_dl = net / float(uses)
            meta['counterfactual_gain'] = new_dl
            meta['counterfactual_uses'] = uses
            meta['score_contract_version'] = 3
        elif uses >= 3 and net <= 0.0:
            lifecycle = 'retired'
            new_active = False
            new_dl = net / float(uses)
            meta['counterfactual_gain'] = new_dl
            meta['counterfactual_uses'] = uses
            meta['score_contract_version'] = 3
        meta['lifecycle_status'] = lifecycle
    elif g_val < -1e-4:
        new_neg += 1
        meta['lifecycle_status'] = lifecycle

    was_probation = str((tmpl.metadata or {}).get('lifecycle_status', 'active')) == 'probation'
    promoted = bool(was_probation and lifecycle == 'active')
    updated = replace(
        tmpl,
        active=new_active,
        dl_gain_nats=new_dl,
        negative_transfer_count=new_neg,
        metadata=meta,
    )
    save_template(archive, updated, clock=clock)
    return dict(
        updated=True,
        template_id=str(template_id),
        lifecycle_status=lifecycle,
        promoted=promoted,
        active=new_active,
        dl_gain_nats=new_dl,
        negative_transfer_count=new_neg,
    )


@torch.no_grad()
def induce_templates_in_calm_window(
    engine,
    *,
    max_candidates: int | None = None,
    max_replay_bytes: int | None = None,
    budget_ms: float | None = None,
    proposal_weights: dict[str, dict] | None = None,
    learning_action: str | None = None,
    origin_op_id: str | None = None,
) -> dict:
    """Bounded Calm-window structural discovery: induce scoped templates, compose structures, split negative transfer."""
    t0 = time.perf_counter()
    model = engine.model
    archive = getattr(model, '_causal_archive', None)
    clock = int(getattr(getattr(model, 'memory', None), 'clock', 0) or 0)
    c_limit = int(max_candidates if max_candidates is not None else getattr(engine, 'stage2_max_candidates', 8))
    b_limit = int(max_replay_bytes if max_replay_bytes is not None else getattr(engine, 'stage2_max_replay_bytes', 262144))
    ms_limit = float(budget_ms if budget_ms is not None else getattr(engine, 'stage2_budget_ms', 250.0))
    min_gain = float(getattr(engine, 'stage2_min_dl_gain_nats', 0.5))
    max_templates = int(getattr(engine, 'stage2_max_templates', 32))
    ridge = float(getattr(engine, 'relation_ridge', 0.1))

    if archive is None:
        return dict(
            ran=False,
            reason='no_archive',
            candidates_evaluated=0,
            induced=0,
            composed_count=0,
            split_count=0,
            rejected_negative_transfer=0,
            replay_bytes=0,
            elapsed_ms=0.0,
            evaluated_outcomes=[],
        )

    ensure_stage2_tables(archive)
    seeds = seed_default_templates(archive, clock=clock)
    base_template = seeds[0]
    c_atom = Variable('condition', Port.CONDITION)
    a_atom = Variable('action', Port.ACTION)
    m_atom = Variable('mother', Port.MOTHER)
    atom_ports, atom_calls, atom_sig = alpha_normalize_calls((Call(MOTHER, (c_atom, a_atom), m_atom),))
    act_ports, act_calls, act_sig = alpha_normalize_calls((Call(MOTHER_ACTION_ONLY, (a_atom,), m_atom),))
    cond_ports, cond_calls, cond_sig = alpha_normalize_calls((Call(MOTHER_CONDITION_ONLY, (c_atom,), m_atom),))
    cand_specs = (
        ('atomic_mother', atom_ports, atom_calls, atom_sig, None),
        ('atomic_action_invariant', act_ports, act_calls, act_sig, 'action_only'),
        ('atomic_condition_invariant', cond_ports, cond_calls, cond_sig, 'condition_only'),
    )

    replay_bytes = 0
    split_count = 0
    induced = 0
    composed_count = 0
    rejected_neg = 0
    rejected_dl = 0
    evaluated = 0
    stopped_budget = False
    evaluated_outcomes: list[dict] = []
    produced_template_ids: list[str] = []

    def _eval_over_budget() -> bool:
        if evaluated >= c_limit:
            return True
        return (time.perf_counter() - t0) * 1000.0 >= ms_limit

    def _load_over_budget() -> bool:
        if replay_bytes >= b_limit:
            return True
        return (time.perf_counter() - t0) * 1000.0 >= ms_limit

    # 1. Check active induced templates (prioritized by negative_transfer_count then q_chi) for internal negative transfer.
    active = list_templates(archive, active_only=True)
    if proposal_weights or any(t.negative_transfer_count > 0 for t in active):
        active.sort(
            key=lambda t: (
                int(t.negative_transfer_count) > 0,
                int(t.negative_transfer_count),
                float(((proposal_weights or {}).get(t.template_id) or {}).get('prob', 0.0)),
            ),
            reverse=True,
        )
    for tmpl in active:
        if _eval_over_budget() or replay_bytes >= b_limit:
            stopped_budget = True
            break
        if tmpl.metadata.get('seed') or len(tmpl.evidence_refs) < 4:
            continue
        eids = []
        for ref in tmpl.evidence_refs:
            if ref.startswith('episode:'):
                try:
                    eids.append(int(ref.split(':', 1)[1]))
                except ValueError:
                    pass
        facts = _load_fact_group(archive, eids, max_facts=128)
        replay_bytes += _facts_byte_size(facts)
        if len(facts) < 4:
            continue
        from scripts.ib_local.primal_sufficient_stats import (
            get_or_rebuild_template_stats,
            primal_partition_evidence,
        )
        get_or_rebuild_template_stats(model, archive, tmpl, clock=clock)
        raw = torch.cat([e.source for e in facts], 0)
        centered = raw - raw.mean(0)
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        order_t = (centered @ vh[0]).argsort()
        if len(facts) >= 6:
            x_f, y_f, _ = _encode_facts(model, facts)
            np_split = model.relation_basis.noise(mother=True, transport=False) if hasattr(model, 'relation_basis') else None
            split_scores = primal_partition_evidence(x_f, y_f, order_t, ridge, noise_prior=np_split)
            best_pos = int(split_scores.argmax())
            mid = 2 + best_pos
        else:
            mid = len(order_t) // 2
        order = order_t.tolist()
        fa = [facts[i] for i in order[:mid]]
        fb = [facts[i] for i in order[mid:]]
        evaluated += 1
        t_ev0 = time.perf_counter()
        diag = description_length_gain(model, fa, fb, ridge=ridge, min_dl_gain_nats=min_gain)
        ev_ms = (time.perf_counter() - t_ev0) * 1000.0
        did_split = bool(diag['negative_transfer'] and diag['dl_gain_nats'] < 0.0)
        if did_split:
            ca, cb = split_template_on_negative_transfer(model, tmpl, fa, fb, archive=archive, clock=clock)
            if origin_op_id is not None:
                for child in (ca, cb):
                    cm = dict(child.metadata or {})
                    cm['origin_op_id'] = str(origin_op_id)
                    save_template(archive, replace(child, metadata=cm), clock=clock)
            produced_template_ids.extend([ca.template_id, cb.template_id])
            split_count += 1
        evaluated_outcomes.append(dict(
            template_id=tmpl.template_id,
            version=int(tmpl.version),
            accepted=(not did_split),
            reason=('split_negative_transfer' if did_split else 'retained_in_check'),
            dl_gain_nats=float(diag['dl_gain_nats']),
            elapsed_ms=float(ev_ms),
        ))

    # 2. Gather uncovered frontier groups (A_C^c) ranked by unexplained residual energy.
    current_templates = list_templates(archive, active_only=True)
    covered_refs = {ref for t in current_templates if not t.metadata.get('seed') for ref in t.evidence_refs}
    existing_induced = [t for t in current_templates if not t.metadata.get('seed')]

    scan_limit = 128 if learning_action in ('frontier_induce', 'compose_or_split') else 32
    has_stag = archive.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='stage3_stagnation_state'"
    ).fetchone()
    if has_stag is not None:
        from scripts.ib_local import stage3_autocatalytic_loop as _st3
        if str(_st3.load_stagnation_state(archive).get('regime', 'local_refine')) != 'local_refine':
            scan_limit = 128

    raw_groups: list[tuple[float, str, tuple[Evidence, ...]]] = []
    seen_ref_sets: set[tuple[str, ...]] = set()
    max_frontier_groups = 10

    has_use_ledger = archive.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='use_ledger'"
    ).fetchone()
    verified_uids: list[str] = []
    if has_use_ledger is not None:
        rows = archive.db.execute(
            "SELECT DISTINCT unknown_id FROM use_ledger WHERE measurement_status='settled_pos' "
            'ORDER BY created_clock DESC LIMIT 8'
        ).fetchall()
        verified_uids = [str(r[0]) for r in rows]

    def _admit_frontier_group(group_name: str, eids_cand: list[int]) -> None:
        nonlocal replay_bytes, stopped_budget
        if len(eids_cand) < 2 or len(raw_groups) >= max_frontier_groups:
            return
        if covered_refs and all(f'episode:{int(e)}' in covered_refs for e in eids_cand):
            return
        if _load_over_budget():
            stopped_budget = True
            return
        facts = _load_fact_group(archive, eids_cand, max_facts=128)
        if len(facts) < 2:
            return
        ref_key = tuple(sorted(f.fact_id for f in facts))
        if ref_key in seen_ref_sets:
            return
        if covered_refs and all(r in covered_refs for r in ref_key):
            return
        seen_ref_sets.add(ref_key)
        replay_bytes += _facts_byte_size(facts)
        _, y_res, _ = _encode_facts(model, facts)
        res_energy = float(y_res.square().mean())
        raw_groups.append((res_energy, group_name, facts))

    has_unknown_ev = archive.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='unknown_evidence'"
    ).fetchone()
    if has_unknown_ev is not None:
        recent_uids = [
            str(r[0])
            for r in archive.db.execute(
                'SELECT id FROM unknown_bindings ORDER BY rowid DESC LIMIT ?',
                (int(scan_limit),),
            ).fetchall()
        ]
        ordered_uids = list(dict.fromkeys([*verified_uids, *recent_uids]))
        for uid in ordered_uids:
            if len(raw_groups) >= max_frontier_groups or stopped_budget:
                break
            eids_u = [
                int(r[0])
                for r in archive.db.execute(
                    'SELECT episode_id FROM unknown_evidence WHERE unknown_id=? ORDER BY ordinal',
                    (uid,),
                ).fetchall()
            ]
            _admit_frontier_group(uid, eids_u)

    rel_rows = archive.db.execute(
        'SELECT id FROM relations ORDER BY id DESC LIMIT ?',
        (int(scan_limit),),
    ).fetchall()
    for (rid,) in rel_rows:
        if len(raw_groups) >= max_frontier_groups or stopped_budget:
            break
        eids = [
            int(r[0])
            for r in archive.db.execute(
                'SELECT episode_id FROM evidence WHERE relation_id=? ORDER BY ordinal',
                (int(rid),),
            ).fetchall()
        ]
        _admit_frontier_group(f'relation:{int(rid)}', eids)

    raw_groups.sort(key=lambda item: item[0], reverse=True)
    groups: list[tuple[str, tuple[Evidence, ...]]] = [(name, facts) for _, name, facts in raw_groups]

    # 3. Evaluate cross-group merges under bounded budgets & negative-transfer guardrails.

    for i in range(len(groups)):
        if _eval_over_budget():
            stopped_budget = True
            break
        name_i, facts_i = groups[i]
        for j in range(i + 1, len(groups)):
            if _eval_over_budget():
                stopped_budget = True
                break
            name_j, facts_j = groups[j]
            refs_ij = tuple(dict.fromkeys(e.fact_id for e in (*facts_i, *facts_j) if e.fact_id))
            if refs_ij and all(r in covered_refs for r in refs_ij):
                continue
            evaluated += 1
            t_ev0 = time.perf_counter()
            # Strictly separate discovery evidence (dev) from held-out validation evidence (val)
            # BEFORE fitting scope axes, scoring MDL, or choosing discrete structure.
            if len(facts_i) >= 3 and len(facts_j) >= 3:
                dev_i, val_i = facts_i[:-1], (facts_i[-1],)
                dev_j, val_j = facts_j[:-1], (facts_j[-1],)
                has_val_split = True
            else:
                dev_i, val_i = facts_i, ()
                dev_j, val_j = facts_j, ()
                has_val_split = False
            s_axes, s_bounds, s_signs = _fit_empirical_scope((*dev_i, *dev_j))
            best_cand = None
            last_fail_diag = None
            for win_stype, c_ports, c_calls, c_sig, fmask in cand_specs:
                d_cand = description_length_gain(
                    model,
                    dev_i,
                    dev_j,
                    ridge=ridge,
                    min_dl_gain_nats=min_gain,
                    num_calls=len(c_calls),
                    num_scope_axes=len(s_axes),
                    calls=c_calls,
                    feature_mask=fmask,
                )
                if d_cand['accepted']:
                    if best_cand is None or float(d_cand['dl_gain_nats']) > float(best_cand[5]['dl_gain_nats']):
                        best_cand = (win_stype, c_ports, c_calls, c_sig, fmask, d_cand)
                else:
                    last_fail_diag = d_cand

            ev_ms = (time.perf_counter() - t_ev0) * 1000.0
            if best_cand is None:
                diag = last_fail_diag or dict(negative_transfer=False, dl_gain_nats=-1e9, reason='rejected')
                pair_tag = hashlib.sha256(f'{name_i}|{name_j}|{atom_sig}'.encode('utf-8')).hexdigest()[:8]
                tid = f'tmpl:induced_{pair_tag}_v1'
                if diag.get('negative_transfer'):
                    rejected_neg += 1
                    reason_s = 'counterexample_negative_transfer' if diag.get('counterexample_rejected') else 'negative_transfer'
                else:
                    rejected_dl += 1
                    reason_s = str(diag.get('reason') or 'low_dl_gain')
                evaluated_outcomes.append(dict(
                    template_id=tid,
                    version=1,
                    accepted=False,
                    proposed=True,
                    verified=False,
                    reason=reason_s,
                    dl_gain_nats=float(diag['dl_gain_nats']),
                    elapsed_ms=float(ev_ms),
                ))
                continue

            win_stype, win_ports, win_calls, win_sig, win_fmask, diag = best_cand
            pair_tag = hashlib.sha256(f'{name_i}|{name_j}|{win_sig}'.encode('utf-8')).hexdigest()[:8]
            tid = f'tmpl:induced_{pair_tag}_v1'

            # Validate strictly on untouched val_i / val_j against independent group models.
            heldout_gain = 0.0
            if has_val_split:
                dev_t = model.encoder.weight.device
                empty_t = torch.empty(0, dtype=torch.long, device=dev_t)
                empty_b = torch.empty(0, dtype=torch.bool, device=dev_t)
                st_pool_dev = RelationState(
                    identity=0, generation=0, version=0, index=0,
                    slots=empty_t, stamps=empty_t, valid=empty_b,
                    constraints=(*dev_i, *dev_j), evidence_bound=True,
                )
                st_i_dev = replace(st_pool_dev, constraints=dev_i)
                st_j_dev = replace(st_pool_dev, constraints=dev_j)
                cand_probe = ProgramTemplate(
                    template_id=tid,
                    version=1,
                    parent_id=base_template.template_id,
                    role_ports=win_ports,
                    calls=win_calls,
                    scope_axes=s_axes,
                    scope_bounds=s_bounds,
                    scope_signs=s_signs,
                )
                val_i_s = torch.cat([e.source for e in val_i], 0)
                val_i_a = torch.cat([e.action for e in val_i], 0)
                val_i_y = _encode_observed(model, val_i)
                val_j_s = torch.cat([e.source for e in val_j], 0)
                val_j_a = torch.cat([e.action for e in val_j], 0)
                val_j_y = _encode_observed(model, val_j)
                ll_pi, _ = program_joint_log_likelihood(
                    model, cand_probe, {Port.CONDITION: val_i_s, Port.ACTION: val_i_a}, {Port.MOTHER: val_i_y},
                    state=st_pool_dev, ridge=ridge,
                )
                ll_ii, _ = program_joint_log_likelihood(
                    model, cand_probe, {Port.CONDITION: val_i_s, Port.ACTION: val_i_a}, {Port.MOTHER: val_i_y},
                    state=st_i_dev, ridge=ridge,
                )
                ll_pj, _ = program_joint_log_likelihood(
                    model, cand_probe, {Port.CONDITION: val_j_s, Port.ACTION: val_j_a}, {Port.MOTHER: val_j_y},
                    state=st_pool_dev, ridge=ridge,
                )
                ll_jj, _ = program_joint_log_likelihood(
                    model, cand_probe, {Port.CONDITION: val_j_s, Port.ACTION: val_j_a}, {Port.MOTHER: val_j_y},
                    state=st_j_dev, ridge=ridge,
                )
                heldout_gain = 0.5 * (float((ll_pi - ll_ii).mean()) + float((ll_pj - ll_jj).mean()))
                if heldout_gain <= 0.0:
                    rejected_dl += 1
                    evaluated_outcomes.append(dict(
                        template_id=tid,
                        version=1,
                        accepted=False,
                        proposed=True,
                        verified=False,
                        reason='heldout_rejected',
                        dl_gain_nats=float(heldout_gain),
                        elapsed_ms=float(ev_ms),
                    ))
                    continue

            if len(existing_induced) >= max_templates:
                break
            prev = load_template(archive, tid)
            ver = 1 if prev is None else int(prev.version) + 1
            uses = 0 if prev is None else int(prev.amortized_uses)
            dev_refs = tuple(dict.fromkeys(e.fact_id for e in (*dev_i, *dev_j) if e.fact_id))
            val_refs = tuple(dict.fromkeys(e.fact_id for e in (*val_i, *val_j) if e.fact_id))
            new_tmpl = ProgramTemplate(
                template_id=tid,
                version=ver,
                parent_id=base_template.template_id,
                role_ports=win_ports,
                calls=win_calls,
                scope_axes=s_axes,
                scope_bounds=s_bounds,
                scope_signs=s_signs,
                shared_prior_ref=f'{name_i}+{name_j}',
                evidence_refs=refs_ij[:128],
                dl_gain_nats=float(diag['dl_gain_nats']),
                active=True,
                amortized_uses=uses,
                negative_transfer_count=0,
                metadata={
                    'source_groups': [name_i, name_j],
                    'transfer_alignment': float(diag['transfer_alignment']),
                    'cross_transfer_gain': float(diag['cross_transfer_gain']),
                    'min_fact_delta': float(diag.get('min_fact_delta', 0.0)),
                    'signature': win_sig,
                    'subgraph_type': win_stype,
                    'feature_mask': win_fmask,
                    'split_validated': has_val_split,
                    'heldout_gain_nats': float(heldout_gain),
                    'discovery_evidence_refs': list(dev_refs[:64]),
                    'validation_evidence_refs': list(val_refs[:32]),
                    'lifecycle_status': 'active',
                    **({'origin_op_id': str(origin_op_id)} if origin_op_id is not None else {}),
                },
            )
            save_template(archive, new_tmpl, clock=clock)
            from scripts.ib_local.primal_sufficient_stats import (
                build_sufficient_stats_from_facts,
                save_template_sufficient_stats,
            )
            save_template_sufficient_stats(
                archive,
                tid,
                build_sufficient_stats_from_facts(
                    model,
                    (*facts_i, *facts_j),
                    feature_mask=win_fmask,
                    structure_sig=win_sig,
                    clock=clock,
                ),
            )
            existing_induced.append(new_tmpl)
            covered_refs.update(refs_ij)
            produced_template_ids.append(tid)
            induced += 1
            evaluated_outcomes.append(dict(
                template_id=tid,
                version=ver,
                accepted=True,
                proposed=True,
                verified=True,
                reason='induced',
                dl_gain_nats=float(diag['dl_gain_nats']),
                elapsed_ms=float(ev_ms),
            ))

    # 4. Live structural composition: chain an atomic MOTHER induced template with (TRANSPORT -> VALUE)
    # continuation. Newly composed structures enter in `probation` with dl_gain_nats=0.0 and
    # promote to `active` strictly based on realized downstream utility via `update_template_lifecycle_from_use`.
    if (time.perf_counter() - t0) * 1000.0 < ms_limit and existing_induced and len(existing_induced) < max_templates:
        d_var = Variable('decision', Port.DECISION)
        v_var = Variable('value', Port.VALUE)
        cont_calls = (
            Call(TRANSPORT, (c_atom, a_atom, m_atom), d_var),
            Call(VALUE, (d_var,), v_var),
        )
        cont_ports, cont_norm, _ = alpha_normalize_calls(cont_calls)
        cont_tmpl = ProgramTemplate(
            template_id='tmpl:cont_transport_value',
            version=1,
            parent_id=None,
            role_ports=cont_ports,
            calls=cont_norm,
        )
        ordered_for_comp = list(existing_induced)
        if proposal_weights:
            ordered_for_comp.sort(
                key=lambda t: float((proposal_weights.get(t.template_id) or {}).get('prob', 0.0)),
                reverse=True,
            )
        existing_comp_parents = {
            t.parent_id for t in existing_induced if t.metadata.get('composed_from') and t.parent_id
        }
        max_comp_step = 2 if learning_action == 'compose_or_split' else 1
        for t_a in ordered_for_comp:
            if (
                composed_count >= max_comp_step
                or (time.perf_counter() - t0) * 1000.0 >= ms_limit
                or len(existing_induced) >= max_templates
            ):
                break
            if t_a.template_id in existing_comp_parents:
                continue
            if not t_a.calls or t_a.calls[-1].result.port != Port.MOTHER:
                continue
            evaluated += 1
            t_c0 = time.perf_counter()
            comp_raw = compose_templates(t_a, cont_tmpl)
            c_tid = f'tmpl:comp_{comp_raw.structure_signature[:8]}_{t_a.template_id[-8:]}_v1'
            if load_template(archive, c_tid) is not None:
                continue
            t_state = _template_state(model, t_a, None, archive)
            ok_exec = False
            probe_evs = t_state.constraints[:2] if t_state.constraints else ()
            if probe_evs:
                ok_exec = True
                for probe_ev in probe_evs:
                    exec_rec = execute_program_template(
                        model,
                        comp_raw,
                        {Port.CONDITION: probe_ev.source, Port.ACTION: probe_ev.action},
                        state=t_state,
                        archive=archive,
                        ridge=ridge,
                    )
                    by_port = exec_rec.output_by_port
                    if not (
                        Port.MOTHER in by_port
                        and Port.DECISION in by_port
                        and Port.VALUE in by_port
                        and torch.isfinite(by_port[Port.DECISION].tensor).all()
                        and torch.isfinite(by_port[Port.VALUE].tensor).all()
                    ):
                        ok_exec = False
                        break
            c_ms = (time.perf_counter() - t_c0) * 1000.0
            if ok_exec:
                comp_tmpl = replace(
                    comp_raw,
                    template_id=c_tid,
                    parent_id=t_a.template_id,
                    dl_gain_nats=0.0,
                    active=True,
                    metadata={
                        **comp_raw.metadata,
                        'composed_from': [t_a.template_id, 'tmpl:cont_transport_value'],
                        'parent_template_id': t_a.template_id,
                        'lifecycle_status': 'probation',
                        'probation_uses': 0,
                        'probation_net_gain': 0.0,
                        **({'origin_op_id': str(origin_op_id)} if origin_op_id is not None else {}),
                    },
                )
                save_template(archive, comp_tmpl, clock=clock)
                existing_induced.append(comp_tmpl)
                existing_comp_parents.add(t_a.template_id)
                produced_template_ids.append(c_tid)
                composed_count += 1
                evaluated_outcomes.append(dict(
                    template_id=c_tid,
                    version=1,
                    accepted=True,
                    reason='composed_probation',
                    dl_gain_nats=0.0,
                    elapsed_ms=float(c_ms),
                ))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return dict(
        ran=True,
        groups_considered=len(groups),
        candidates_evaluated=evaluated,
        induced=induced,
        composed_count=composed_count,
        split_count=split_count,
        rejected_negative_transfer=rejected_neg,
        rejected_dl=rejected_dl,
        replay_bytes=replay_bytes,
        elapsed_ms=elapsed_ms,
        stopped_budget=stopped_budget,
        active_templates=len(list_templates(archive, active_only=True)),
        produced_template_ids=produced_template_ids,
        evaluated_outcomes=evaluated_outcomes,
    )


@torch.no_grad()
def freeze_program_predictions(model, archive, templates, source, action, *,
                               decision_id: str, clock: int, participant_id: str = ''):
    """Capture normalized candidate densities at the actual pre-world boundary."""
    from scripts.ib_local import generative_contract_runtime as rt
    from scripts.ib_local.compositional_contracts import build_functional_reference
    from scripts.ib_local.stage1_prior_and_ledger import coordinate_version, mapping_version
    rt.ensure_tables(archive)
    sid = f'prediction:{decision_id}'
    context_hash = rt.content_hash(dict(source=source.detach().cpu().tolist(), action=action.detach().cpu().tolist()))
    old = archive.db.execute('SELECT payload FROM generative_prediction_snapshots WHERE snapshot_id=?', (sid,)).fetchone()
    if old is not None:
        old_snapshot = json.loads(old[0])
        if old_snapshot.get('context_hash') != context_hash:
            raise ValueError('prediction identity reused with different condition/action bindings')
        return old_snapshot
    pool = [t for t in templates if t is not None and not t.metadata.get('seed')][:24]
    candidates = {}
    for tmpl in pool:
        rec = execute_program_template(model, tmpl, {Port.CONDITION: source, Port.ACTION: action}, archive=archive)
        pv = rec.output_by_port.get(Port.MOTHER) or rec.output_by_port.get(Port.RESPONSE)
        if not rec.applicable or rec.out_of_scope or pv is None:
            continue
        candidates[str(tmpl.template_id)] = dict(version=int(tmpl.version),
            density=rt.freeze_student_distribution(pv.metadata), prior=1.,
            structure_signature=str(tmpl.structure_signature))
    if not candidates:
        return None
    for item in candidates.values():
        item['prior'] = 1. / len(candidates)
    ref = build_functional_reference(
        target_signature='conditional_response_density', target_ports=('response',),
        target_dim=int(model.encoder.out_features), target_metric='joint_predictive_log_density',
        participant_scope=participant_id or 'unassigned', coordinate_version=coordinate_version(model),
        mapping_version=mapping_version(model, kind='mother', transport=False),
        structure_signature=rt.content_hash({k: (v['version'], v['structure_signature']) for k, v in candidates.items()}),
        belief_snapshot_key=sid, evaluation_event_ids=(),
        resource_clock_interval=(int(clock), int(clock)), frozen_pre_outcome=True,
    )
    enc = model.encoder
    return rt.freeze_prediction(archive, decision_id=decision_id, clock=clock, reference=ref,
        candidates=candidates, encoder=rt.freeze_encoder_frame(archive, enc), context_hash=context_hash)


@torch.no_grad()
def record_common_event_prequential_scores(
    model,
    archive,
    templates: tuple[ProgramTemplate, ...] | list[ProgramTemplate],
    incoming_evidence: Evidence,
    *,
    target_port: Port = Port.MOTHER,
    ridge: float = 0.1,
    clock: int = 0,
    max_templates: int = 24,
    frozen_snapshot: dict | None = None,
) -> dict[str, Any]:
    """Score the SAME newly arrived event using immutable pre-world distributions and coordinates.

    Records true signed prequential log predictive density `log p_F(y_t | x_t, H_<t)`
    (nats / dim, never clamped at 0) into `template_prequential_scores` keyed by
    `(template_id, template_version, event_id, target_port, coordinate_version)`.
    """
    from scripts.ib_local.compositional_contracts import ScoreQuantity
    from scripts.ib_local import generative_contract_runtime as rt

    if archive is None or incoming_evidence is None or (not templates and frozen_snapshot is None):
        return {}
    ensure_stage2_tables(archive)
    # Leave-one-out under post-event weights is retrospective, not prequential.
    if frozen_snapshot is None:
        return {}
    rt.ensure_tables(archive)
    saved = archive.db.execute('SELECT payload FROM generative_prediction_snapshots WHERE snapshot_id=?',
                              (frozen_snapshot['snapshot_id'],)).fetchone()
    if saved is None or json.loads(saved[0]) != frozen_snapshot:
        raise ValueError('prequential score requires its immutable pre-world snapshot')
    event_id = str(incoming_evidence.fact_id or f'clock:{int(clock)}')
    port_c = canonical_port(target_port)
    if port_c == Port.RESPONSE:
        port_c = Port.MOTHER
    port_s = str(port_c.value)
    if int(clock) < int(frozen_snapshot['created_clock']):
        raise ValueError('outcome predates prediction')
    cver = str(frozen_snapshot['reference']['coordinate_version'])
    raw = incoming_evidence.outcome.detach().double().cpu()
    if incoming_evidence.encoded:
        raise ValueError('encoded evidence must be transported into the frozen prediction coordinates first')
    enc_target = rt.encode_frozen_target(archive, frozen_snapshot['encoder'], raw)

    out: dict[str, ScoreQuantity] = {}
    rows_to_insert: list[tuple] = []
    for tid, candidate in frozen_snapshot['candidates'].items():
        val = float(rt.student_log_density(candidate['density'], enc_target)) / enc_target.numel()
        if not math.isfinite(val):
            continue
        rows_to_insert.append((
            tid,
            int(candidate['version']),
            event_id,
            port_s,
            cver,
            val,
            int(clock),
        ))
        out[tid] = ScoreQuantity(
            value=val,
            kind='predictive_log_score',
            reduction='per_event_mean_per_dim',
            target_signature=f'prequential:{port_s}',
            reference_measure='nats_per_dim_per_event',
            reference_model='prequential_common_events',
            evidence_set=(event_id,),
            effective_count=1.0,
            coordinate_version=cver,
            measured_status='measured',
        )
    if rows_to_insert:
        with archive.db:
            outcome = dict(event_id=event_id, observed_clock=int(clock),
                           target=enc_target.tolist(), snapshot_hash=frozen_snapshot['snapshot_hash'])
            rt._insert_immutable(archive.db, 'generative_prediction_outcomes', 'snapshot_id',
                frozen_snapshot['snapshot_id'], 'snapshot_id,event_id,observed_clock,payload',
                (frozen_snapshot['snapshot_id'], event_id, int(clock), rt.canonical_json(outcome)))
            archive.db.executemany('''INSERT OR IGNORE INTO generative_prediction_scores
                VALUES (?,?,?,?,?,?,?,?,?)''',
                [(frozen_snapshot['snapshot_id'], tid, ver, event_id, port_s, val * enc_target.numel(),
                  enc_target.numel(), cver, int(clock))
                 for tid, ver, _, _, _, val, _ in rows_to_insert])
            archive.db.executemany(
                '''INSERT OR IGNORE INTO template_prequential_scores
                   (template_id, template_version, event_id, target_port, coordinate_version, log_score_per_dim, clock)
                   VALUES (?,?,?,?,?,?,?)''',
                rows_to_insert,
            )
    return out


def common_event_prequential_scores(
    archive,
    templates: tuple[ProgramTemplate, ...] | list[ProgramTemplate],
    *,
    target_port: str = 'mother',
    coord_ver: str = '',
    max_events: int = 64,
) -> dict[str, Any]:
    """Return compatible common-event prequential predictive ScoreQuantities for competing templates.

    Intersects the exact `(event_id, target_port, coordinate_version)` evaluations
    shared by all competing templates. Returns neutral `uniform_predictive_score`
    when no common evaluated events exist yet (never substitutes MDL or counterfactual delta).
    """
    from scripts.ib_local.compositional_contracts import ScoreQuantity, uniform_predictive_score

    t_list = tuple(templates)
    if not t_list:
        return {}
    port_s = str(target_port or 'mother')
    cver = str(coord_ver or '')
    if archive is None:
        return {
            str(t.template_id): uniform_predictive_score(target_port=port_s, coord_ver=cver)
            for t in t_list
        }
    ensure_stage2_tables(archive)
    from scripts.ib_local import generative_contract_runtime as rt
    rt.ensure_tables(archive)
    # Every event has its own pre-outcome measurement frame, shared by ALL
    # competing candidates. Comparing their conditional densities over the same
    # event sequence remains valid while the encoder learns. Never rescore old
    # outcomes under new coordinates or silently mix retrospective legacy rows.
    frozen_per_template = {}
    for t in t_list:
        rows = archive.db.execute('''SELECT snapshot_id,event_id,log_density_joint,target_dim,observed_clock
            FROM generative_prediction_scores WHERE template_id=? AND template_version=? AND target_port=?
            ORDER BY observed_clock DESC,snapshot_id DESC LIMIT ?''',
            (str(t.template_id), int(t.version), port_s, int(max_events) * 4)).fetchall()
        frozen_per_template[str(t.template_id)] = {(sid, eid): (ll, dim, clk) for sid, eid, ll, dim, clk in rows}
    shared = set.intersection(*(set(r) for r in frozen_per_template.values())) if frozen_per_template else set()
    if shared:
        first = frozen_per_template[str(t_list[0].template_id)]
        selected = []
        seen_events = set()
        registered_dim = None
        for key in sorted(shared, key=lambda k: (-first[k][2], k)):
            if key[1] in seen_events:
                continue
            dims = {frozen_per_template[str(t.template_id)][key][1] for t in t_list}
            if len(dims) != 1:
                raise ValueError('common event has inconsistent frozen target dimensions')
            dim = next(iter(dims))
            if registered_dim is not None and dim != registered_dim:
                continue
            registered_dim = dim
            selected.append(key)
            seen_events.add(key[1])
            if len(selected) >= max_events:
                break
        return {str(t.template_id): ScoreQuantity(
            value=sum(frozen_per_template[str(t.template_id)][key][0] /
                      frozen_per_template[str(t.template_id)][key][1] for key in selected) / len(selected),
            kind='predictive_log_score', reduction='per_event_mean_per_dim',
            target_signature=f'prequential:{port_s}', reference_measure='nats_per_dim_per_event',
            reference_model='adaptive_frozen_measurement_protocol_v1',
            evidence_set=tuple(f'{sid}/{eid}' for sid, eid in selected), effective_count=float(len(selected)),
            coordinate_version=f'adaptive_frozen_response_d{registered_dim}_v1', measured_status='measured',
        ) for t in t_list}
    per_tmpl: dict[str, dict[str, tuple[float, int]]] = {}
    event_sets: list[set[str]] = []
    for t in t_list:
        tid = str(t.template_id)
        ver_i = int(t.version)
        if cver:
            rows = archive.db.execute(
                '''SELECT event_id, log_score_per_dim, clock FROM template_prequential_scores
                   WHERE template_id=? AND template_version=? AND target_port=? AND coordinate_version=?
                   ORDER BY clock DESC, event_id DESC LIMIT ?''',
                (tid, ver_i, port_s, cver, int(max_events) * 4),
            ).fetchall()
        else:
            rows = archive.db.execute(
                '''SELECT event_id, log_score_per_dim, clock FROM template_prequential_scores
                   WHERE template_id=? AND template_version=? AND target_port=?
                   ORDER BY clock DESC, event_id DESC LIMIT ?''',
                (tid, ver_i, port_s, int(max_events) * 4),
            ).fetchall()
        emap = {str(eid): (float(sc), int(clk)) for eid, sc, clk in rows if math.isfinite(float(sc))}
        per_tmpl[tid] = emap
        event_sets.append(set(emap.keys()))

    common_eids = set.intersection(*event_sets) if event_sets else set()
    if not common_eids:
        return {
            str(t.template_id): uniform_predictive_score(target_port=port_s, coord_ver=cver)
            for t in t_list
        }
    # Deterministic newest-first cap on the exact common event intersection.
    first_map = per_tmpl[str(t_list[0].template_id)]
    ordered_common = tuple(
        sorted(common_eids, key=lambda eid: (-first_map[eid][1], eid))[:int(max_events)]
    )
    out: dict[str, ScoreQuantity] = {}
    for t in t_list:
        tid = str(t.template_id)
        vals = [per_tmpl[tid][eid][0] for eid in ordered_common]
        mean_ll = sum(vals) / float(len(vals))
        out[tid] = ScoreQuantity(
            value=mean_ll,
            kind='predictive_log_score',
            reduction='per_event_mean_per_dim',
            target_signature=f'prequential:{port_s}',
            reference_measure='nats_per_dim_per_event',
            reference_model='prequential_common_events',
            evidence_set=ordered_common,
            effective_count=float(len(ordered_common)),
            coordinate_version=cver,
            measured_status='measured',
        )
    return out


def template_log_prior(
    templates: tuple[ProgramTemplate, ...] | list[ProgramTemplate],
    *,
    device=None,
    dtype: torch.dtype = torch.float64,
    archive=None,
    model=None,
    target_port: str = 'mother',
    coord_ver: str = '',
    temperature: float = 1.0,
) -> torch.Tensor:
    """Normalized log-weights strictly from compatible common-event prequential predictive log-scores.

    Preserves signed negative log-densities (no `max(0, ...)` clamping) and enforces
    `assert_compatible_scores` at the actual combination boundary.
    """
    from scripts.ib_local.compositional_contracts import prequential_combination_log_weights
    from scripts.ib_local.stage1_prior_and_ledger import coordinate_version

    t_list = tuple(templates)
    if not t_list:
        return torch.empty(0, dtype=dtype, device=device)
    eff_cver = str(coord_ver or (coordinate_version(model) if model is not None else ''))
    q_map = common_event_prequential_scores(
        archive, t_list, target_port=target_port, coord_ver=eff_cver,
    )
    q_list = [q_map[str(t.template_id)] for t in t_list]
    return prequential_combination_log_weights(
        q_list, temperature=temperature, device=device, dtype=dtype,
    )


def compute_program_identification_certificate(
    archive, templates, *, model=None, target_port='mother', coord_ver='',
    max_events=64, use_uniform_prior=True,
):
    """Report observed evidence separately from frozen conditional distribution overlap.

    No observed winner is designated as truth. The numeric error upper estimate
    takes the worst row over every possible generating candidate. Realized
    conditional contexts are never multiplied into an unjustified path bound.
    """
    from scripts.ib_local.compositional_contracts import ProgramIdentificationCertificate
    from scripts.ib_local import generative_contract_runtime as rt
    from scripts.ib_local.stage1_prior_and_ledger import coordinate_version
    pool = tuple(t for t in (templates or ()) if t is not None and not t.metadata.get('seed'))
    ids = tuple(str(t.template_id) for t in pool)
    cver = str(coord_ver or (coordinate_version(model) if model is not None else ''))
    qs = common_event_prequential_scores(archive, pool, target_port=target_port,
                                         coord_ver=cver, max_events=max_events) if pool else {}
    measured = bool(ids and qs[ids[0]].measured_status == 'measured')
    best = max(ids, key=lambda k: (qs[k].value, k)) if measured else (ids[0] if ids else '')
    differences = tuple((k, float(qs[k].value - qs[best].value)) for k in ids) if measured else ()
    experiment = None
    snapshot = None
    if archive is not None and len(pool) >= 2:
        rt.ensure_tables(archive)
        versions = {str(t.template_id): int(t.version) for t in pool}
        for (raw,) in archive.db.execute('SELECT payload FROM generative_prediction_snapshots ORDER BY created_clock DESC,rowid DESC LIMIT 64'):
            cand = json.loads(raw)
            if {k: int(v['version']) for k, v in cand['candidates'].items()} == versions:
                snapshot = cand
                experiment = rt.prediction_identification(cand)
                break
    priors = ({k: float(v['prior']) for k, v in snapshot['candidates'].items()}
              if snapshot else {k: 1. / max(1, len(ids)) for k in ids})
    prefactor = max((sum(math.sqrt(priors[b]/priors[a]) for b in ids if b != a)
                     for a in ids), default=0.)
    return ProgramIdentificationCertificate(
        candidate_ids=ids, candidate_count=len(ids), best_template_id=best,
        target_port=str(target_port), coordinate_version=(snapshot['reference']['coordinate_version'] if snapshot else cver),
        common_event_count=len(qs[ids[0]].evidence_set) if measured else 0,
        common_event_ids=tuple(qs[ids[0]].evidence_set) if measured else (),
        prior_weights=tuple(priors.items()), prior_ratio_prefactor_sum=prefactor,
        pairwise_overlap_bc=(),  # old field never contains a likelihood-ratio substitute
        map_error_bound_proxy=(experiment['worst_case_error_upper'] if experiment else None),
        path_model='single_event_conditional_density' if experiment else 'unmeasured',
        independent_channels_assumed=False,
        measured_status='numerical_conditional_overlap_upper' if experiment else 'unmeasured_no_frozen_distributions',
        distribution_experiment=experiment, observed_log_score_differences=differences,
    )


@torch.no_grad()
def prior_structure_slots(
    model,
    archive,
    template_ids: tuple[tuple[str, int], ...] | list[tuple[str, int]],
    prior_facts: tuple[Evidence, ...] | list[Evidence],
    *,
    clock: int = 0,
) -> tuple[Any, str | None, str]:
    """Return `(stats, feature_mask, structure_signature)` iff all prior facts are structurally homogeneous."""
    if archive is None or not template_ids:
        return None, None, ''
    objs: list[ProgramTemplate] = []
    for raw_tid, raw_ver in template_ids:
        tid = str(raw_tid)
        ver_i = int(raw_ver) if raw_ver is not None else None
        obj = load_template(archive, tid, version=ver_i) if ver_i is not None else None
        if obj is None:
            obj = load_template(archive, tid)
        if obj is None:
            return None, None, ''
        objs.append(obj)
    union_refs = {str(r) for o in objs for r in getattr(o, 'evidence_refs', ())}
    if not all(str(getattr(f, 'fact_id', '') or '') in union_refs for f in (prior_facts or ())):
        return None, None, ''
    pairs = {(_template_feature_mask(o), str(o.structure_signature)) for o in objs}
    if len(pairs) != 1:
        return None, None, ''
    fmask, sig = pairs.pop()
    p_stats = None
    if len(objs) == 1 and not objs[0].metadata.get('seed'):
        from scripts.ib_local.primal_sufficient_stats import get_or_rebuild_template_stats
        p_stats = get_or_rebuild_template_stats(model, archive, objs[0], clock=int(clock))
    return p_stats, fmask, sig


@torch.no_grad()
def prior_structure_mixture(
    model,
    archive,
    template_ids: tuple[tuple[str, int], ...] | list[tuple[str, int]],
    prior_facts: tuple[Evidence, ...] | list[Evidence],
    *,
    clock: int = 0,
) -> tuple[dict, ...]:
    """Build per-structure Bayesian mixture components `(weight, stats, facts, feature_mask, structure_signature)`."""
    if archive is None or not template_ids:
        return ()
    objs: list[ProgramTemplate] = []
    seen_tids: set[str] = set()
    for raw_tid, raw_ver in template_ids:
        tid = str(raw_tid)
        if tid in seen_tids:
            continue
        ver_i = int(raw_ver) if raw_ver is not None else None
        obj = load_template(archive, tid, version=ver_i) if ver_i is not None else None
        if obj is None:
            obj = load_template(archive, tid)
        if obj is None or obj.metadata.get('seed'):
            continue
        seen_tids.add(tid)
        objs.append(obj)
    if len(objs) < 2:
        return ()

    from scripts.ib_local.primal_sufficient_stats import get_or_rebuild_template_stats

    prior_fact_list = tuple(prior_facts or ())
    union_refs = {str(r) for o in objs for r in getattr(o, 'evidence_refs', ())}
    non_tmpl_facts = tuple(f for f in prior_fact_list if str(getattr(f, 'fact_id', '') or '') not in union_refs)

    from scripts.ib_local.compositional_contracts import prequential_combination_log_weights
    from scripts.ib_local.stage1_prior_and_ledger import coordinate_version

    active_idx = [
        i for i, o in enumerate(objs)
        if str(o.metadata.get('lifecycle_status', 'active')) != 'probation'
    ]
    active_objs = [objs[i] for i in active_idx]
    cver = str(coordinate_version(model)) if model is not None else ''
    w_by_obj = [0.0] * len(objs)
    w_non_tmpl = 0.0
    if active_objs:
        q_map = common_event_prequential_scores(
            archive, active_objs, target_port='mother', coord_ver=cver,
        )
        q_list = [q_map[str(o.template_id)] for o in active_objs]
        # Enforces assert_compatible_scores(..., require_same_events=True) and preserves signed negative log-scores!
        log_w_active = prequential_combination_log_weights(q_list, dtype=torch.float64)
        w_active_probs = log_w_active.exp().tolist()
        if non_tmpl_facts:
            # Reserve a neutral 1/(K+1) prior share for non-template facts when present alongside active templates.
            share_non = 1.0 / float(len(active_objs) + 1)
            scale_act = 1.0 - share_non
            for pos, idx in enumerate(active_idx):
                w_by_obj[idx] = float(w_active_probs[pos]) * scale_act
            w_non_tmpl = share_non
        else:
            for pos, idx in enumerate(active_idx):
                w_by_obj[idx] = float(w_active_probs[pos])
    elif non_tmpl_facts:
        w_non_tmpl = 1.0

    comps: list[dict] = []
    for o, w_k in zip(objs, w_by_obj):
        o_refs = set(str(r) for r in getattr(o, 'evidence_refs', ()))
        o_facts = tuple(f for f in prior_fact_list if str(getattr(f, 'fact_id', '') or '') in o_refs)
        o_stats = get_or_rebuild_template_stats(model, archive, o, clock=int(clock))
        comps.append(dict(
            template_id=str(o.template_id),
            version=int(o.version),
            weight=float(w_k),
            stats=o_stats,
            facts=o_facts,
            feature_mask=_template_feature_mask(o),
            structure_signature=str(o.structure_signature),
        ))
    if non_tmpl_facts:
        comps.append(dict(
            template_id='prior:non_template',
            version=0,
            weight=w_non_tmpl,
            stats=None,
            facts=non_tmpl_facts,
            feature_mask=None,
            structure_signature='',
        ))
    return tuple(comps)


@torch.no_grad()
def audit_transport_marginalization_mc(
    model,
    template: ProgramTemplate,
    bindings: dict,
    obs_dec,
    *,
    state: RelationState | None = None,
    archive=None,
    ridge: float = 0.1,
    num_samples: int = 256,
    seed: int = 20261127,
) -> dict:
    """Offline Monte Carlo diagnostic comparing online moment-matched marginalization vs large-sample MC truth."""
    ll_online, rec_online = program_joint_log_likelihood(
        model, template, bindings, {Port.DECISION: obs_dec},
        state=state, archive=archive, ridge=ridge,
    )
    pv_m = rec_online.output_by_port.get(Port.MOTHER) or rec_online.output_by_port.get(Port.RESPONSE)
    pv_d = rec_online.output_by_port.get(Port.DECISION)
    if pv_m is None or pv_d is None or not isinstance(pv_m.metadata, dict) or pv_m.metadata.get('scale2') is None:
        return dict(audited=False, reason='missing_mother_or_decision_port', online_ll=float(ll_online.mean()))

    mu_m = pv_m.tensor.to(dtype=torch.float64)
    s2_m = pv_m.metadata['scale2'].to(device=mu_m.device, dtype=torch.float64).clamp_min(1e-8)
    b_size, d_lat = int(mu_m.shape[0]), int(mu_m.shape[1])
    n_s = max(16, int(num_samples))
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    eps = torch.randn((n_s, b_size, d_lat), generator=gen, dtype=torch.float64).to(device=mu_m.device)
    samples = (mu_m.unsqueeze(0) + eps * s2_m.sqrt().unsqueeze(0)).to(dtype=pv_m.tensor.dtype)

    cond_raw = _binding_get(bindings, Port.CONDITION)
    act_raw = _binding_get(bindings, Port.ACTION)

    def _exp(arg):
        if arg is None:
            return None
        t = arg.tensor if isinstance(arg, PortValue) else arg
        if t.shape[0] == 1 and b_size > 1:
            t = t.expand(b_size, -1)
        out_t = t.unsqueeze(0).expand(n_s, b_size, -1).reshape(n_s * b_size, -1)
        return PortValue(out_t, arg.metadata) if isinstance(arg, PortValue) else out_t

    mc_bindings: dict = {}
    if cond_raw is not None:
        mc_bindings[Port.CONDITION] = _exp(cond_raw)
    if act_raw is not None:
        mc_bindings[Port.ACTION] = _exp(act_raw)
    mc_rec = execute_program_template(
        model, template, mc_bindings,
        observed={Port.MOTHER: samples.reshape(n_s * b_size, d_lat)},
        state=state, archive=archive, ridge=ridge,
    )
    pv_mc_d = mc_rec.output_by_port.get(Port.DECISION)
    if pv_mc_d is None:
        return dict(audited=False, reason='mc_missing_decision', online_ll=float(ll_online.mean()))

    obs_enc = _encode_observed(model, obs_dec)
    if obs_enc.shape[0] == 1 and b_size > 1:
        obs_enc = obs_enc.expand(b_size, -1)
    obs_rep = obs_enc.unsqueeze(0).expand(n_s, b_size, -1).reshape(n_s * b_size, -1)
    d_out = float(obs_enc.shape[-1])
    lp_per_s = log_score(pv_mc_d.metadata, obs_rep).to(dtype=torch.float64).reshape(n_s, b_size)
    ll_mc = (torch.logsumexp(d_out * lp_per_s, dim=0) - math.log(float(n_s))) / max(d_out, 1.0)
    half = n_s // 2
    ll_h1 = (torch.logsumexp(d_out * lp_per_s[:half], dim=0) - math.log(float(half))) / max(d_out, 1.0)
    ll_h2 = (torch.logsumexp(d_out * lp_per_s[half:], dim=0) - math.log(float(n_s - half))) / max(d_out, 1.0)

    mu_mc_k = pv_mc_d.tensor.to(dtype=torch.float64).reshape(n_s, b_size, -1)
    s2_mc_k = pv_mc_d.metadata['scale2'].to(dtype=torch.float64).reshape(n_s, b_size, -1)
    mu_mc = mu_mc_k.mean(dim=0)
    var_mc = (s2_mc_k + (mu_mc_k - mu_mc.unsqueeze(0)).square()).mean(dim=0)

    mu_on = pv_d.tensor.to(dtype=torch.float64)
    var_on = pv_d.metadata['scale2'].to(dtype=torch.float64)
    m_info = pv_d.metadata.get('marginalization_info', {}) if isinstance(pv_d.metadata, dict) else {}
    return dict(
        audited=True,
        num_samples=n_s,
        online_ll=float(ll_online.mean()),
        mc_ll=float(ll_mc.mean()),
        ll_abs_diff=float((ll_online.to(dtype=torch.float64) - ll_mc).abs().mean()),
        mc_half_split_diff=float((ll_h1 - ll_h2).abs().mean()),
        mean_max_diff=float((mu_on - mu_mc).abs().max()),
        var_max_rel_diff=float(((var_on - var_mc).abs() / var_mc.clamp_min(1e-6)).max()),
        online_method=str(m_info.get('method', '')),
        online_predictive_approx=str(pv_d.metadata.get('predictive_approx', '')),
    )


def _template_state(model, template: ProgramTemplate, base_state: RelationState | None, archive) -> RelationState:
    if base_state is None:
        dev = model.encoder.weight.device
        empty_t = torch.empty(0, dtype=torch.long, device=dev)
        empty_b = torch.empty(0, dtype=torch.bool, device=dev)
        base_state = RelationState(
            identity=0, generation=0, version=0, index=0,
            slots=empty_t, stamps=empty_t, valid=empty_b,
            evidence_bound=True,
        )

    fmask = _template_feature_mask(template)
    tmpl_facts: tuple[Evidence, ...] = ()
    meta_facts = template.metadata.get('facts')
    if meta_facts:
        tmpl_facts = tuple(meta_facts)
    elif archive is not None and template.evidence_refs:
        eids = []
        for ref in template.evidence_refs:
            if ref.startswith('episode:'):
                try:
                    eids.append(int(ref.split(':', 1)[1]))
                except ValueError:
                    pass
        if eids:
            tmpl_facts = _load_fact_group(archive, eids, max_facts=128)

    ssig = str(template.structure_signature)
    p_stats = None
    if archive is not None and not template.metadata.get('seed'):
        from scripts.ib_local.primal_sufficient_stats import get_or_rebuild_template_stats
        p_stats = get_or_rebuild_template_stats(model, archive, template)

    if not tmpl_facts and p_stats is None:
        if fmask is not None or ssig:
            return replace(
                base_state,
                prior_feature_mask=fmask,
                prior_structure_signature=ssig,
            )
        return base_state

    has_own = bool(getattr(base_state, 'constraints', ())) or bool(getattr(base_state, 'extra', ()))
    if not has_own and not getattr(base_state, 'prior_constraints', ()):
        return replace(
            base_state,
            constraints=tmpl_facts,
            evidence_bound=True,
            prior_sufficient_stats=p_stats,
            prior_feature_mask=fmask,
            prior_structure_signature=ssig,
        )
    pw = float(getattr(model, 'stage1_prior_weight', 0.5) or 0.5)
    merged_prior = tuple(dict.fromkeys((*getattr(base_state, 'prior_constraints', ()), *tmpl_facts)))
    return replace(
        base_state,
        prior_constraints=merged_prior,
        prior_weight=max(pw, float(getattr(base_state, 'prior_weight', 0.0) or 0.0)),
        prior_sufficient_stats=p_stats,
        prior_feature_mask=fmask,
        prior_structure_signature=ssig,
    )


def _binding_get(partial_bindings: dict, key: Port | str, default=None):
    if key in partial_bindings:
        return partial_bindings[key]
    if isinstance(key, Port):
        if key.value in partial_bindings:
            return partial_bindings[key.value]
    else:
        for k, v in partial_bindings.items():
            if isinstance(k, Port) and k.value == str(key):
                return v
    return default


def _encode_observed(model, observed) -> torch.Tensor:
    if isinstance(observed, Evidence):
        return observed.outcome if observed.encoded else model.encoder(observed.outcome)
    if isinstance(observed, (list, tuple)) and observed and isinstance(observed[0], Evidence):
        outs = []
        for ev in observed:
            outs.append(ev.outcome if ev.encoded else model.encoder(ev.outcome))
        return torch.cat(outs, 0)
    if torch.is_tensor(observed):
        raw_dim = int(model.memory.source.shape[-1])
        enc_dim = int(model.encoder.out_features)
        if observed.shape[-1] == enc_dim and raw_dim != enc_dim:
            return observed
        if observed.shape[-1] == raw_dim:
            return model.encoder(observed)
        return observed
    raise TypeError('observed outcome must be a Tensor, Evidence, or sequence of Evidence')


def _extract_initial_event_ids(partial_bindings: dict, observed_event_ids=None) -> tuple[str, ...]:
    out: list[str] = []

    def _add_ids(val):
        if val is None:
            return
        if isinstance(val, str):
            s = val.strip()
            if s:
                out.append(s)
        elif isinstance(val, (list, tuple, set)):
            for item in val:
                if isinstance(item, Evidence):
                    fid = str(getattr(item, 'fact_id', '') or '').strip()
                    if fid:
                        out.append(fid)
                else:
                    s = str(item or '').strip()
                    if s:
                        out.append(s)

    _add_ids(observed_event_ids)
    _add_ids(partial_bindings.get('observed_event_ids'))
    _add_ids(partial_bindings.get('event_id'))
    for key in ('observed', Port.MOTHER, Port.RESPONSE, Port.DECISION):
        val = _binding_get(partial_bindings, key)
        if isinstance(val, Evidence):
            fid = str(getattr(val, 'fact_id', '') or '').strip()
            if fid:
                out.append(fid)
        elif isinstance(val, (list, tuple)) and val and isinstance(val[0], Evidence):
            _add_ids(val)
    return tuple(dict.fromkeys(out))


@torch.no_grad()
def diagonal_unscented_sigma_points(
    mu: torch.Tensor,
    scale2: torch.Tensor,
    *,
    kappa: float = 2.0,
    max_exact_dim: int = 64,
    num_antithetic_pairs: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Generate quadrature points preserving exact mean and diagonal covariance (higher moments are not matched)."""
    mu_2d = mu if mu.ndim == 2 else mu.reshape(-1, mu.shape[-1])
    b_size, d_dim = int(mu_2d.shape[0]), int(mu_2d.shape[1])
    dev = mu.device
    mu64 = mu_2d.to(dtype=torch.float64)
    s2_64 = scale2.to(device=dev, dtype=torch.float64)
    if s2_64.ndim == 1:
        s2_64 = s2_64.unsqueeze(0).expand(b_size, d_dim)
    elif s2_64.shape[0] == 1 and b_size > 1:
        s2_64 = s2_64.expand(b_size, d_dim)
    s2_c = s2_64.clamp_min(1e-8)
    sigma = s2_c.sqrt()

    if d_dim <= int(max_exact_dim):
        denom = float(d_dim) + float(kappa)
        scale = math.sqrt(denom)
        eye_d = torch.eye(d_dim, device=dev, dtype=torch.float64)
        offsets = scale * sigma.unsqueeze(0) * eye_d.unsqueeze(1)
        pts64 = torch.cat((mu64.unsqueeze(0), mu64.unsqueeze(0) + offsets, mu64.unsqueeze(0) - offsets), dim=0)
        w0 = float(kappa) / denom
        wi = 0.5 / denom
        weights = torch.cat((
            torch.tensor([w0], dtype=torch.float64, device=dev),
            torch.full((2 * d_dim,), wi, dtype=torch.float64, device=dev),
        ), dim=0)
        method = 'unscented_2d_plus_1'
        exact_cov = True
    else:
        gen = torch.Generator(device='cpu').manual_seed(20261127)
        z = torch.randn((int(num_antithetic_pairs), d_dim), generator=gen, dtype=torch.float64)
        z_all = torch.cat((z, -z), dim=0).to(device=dev)
        z_rms = z_all.square().mean(dim=0, keepdim=True).clamp_min(1e-12).sqrt()
        z_norm = z_all / z_rms
        pts64 = mu64.unsqueeze(0) + z_norm.unsqueeze(1) * sigma.unsqueeze(0)
        k_pts = int(pts64.shape[0])
        weights = torch.full((k_pts,), 1.0 / float(k_pts), dtype=torch.float64, device=dev)
        method = 'antithetic_moment_matched_mc'
        exact_cov = False

    w1 = weights.view(-1, 1)
    m_hat = (w1 * pts64[:, 0, :]).sum(dim=0)
    diff = pts64[:, 0, :] - m_hat.unsqueeze(0)
    cov_hat = diff.T @ (w1 * diff)
    mean_err = float((m_hat - mu64[0]).abs().max())
    diag_err = float((cov_hat.diag() - s2_c[0]).abs().max())
    if d_dim > 1:
        off_mask = ~torch.eye(d_dim, dtype=torch.bool, device=dev)
        max_offdiag = float(cov_hat[off_mask].abs().max())
    else:
        max_offdiag = 0.0
    info = dict(
        method=method,
        latent_dim=d_dim,
        num_points=int(pts64.shape[0]),
        exact_covariance_preserved=exact_cov,
        axis_fourth_moment_ratio=(float(d_dim + float(kappa)) / 3.0 if exact_cov else None),
        mean_max_error=mean_err,
        diag_var_max_error=diag_err,
        max_abs_offdiag_cov=max_offdiag,
    )
    return pts64.to(dtype=mu.dtype, device=dev), weights, info


@torch.no_grad()
def marginalize_linear_gaussian_diag(
    mu_m: torch.Tensor,
    var_m: torch.Tensor,
    *,
    gain: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    var_d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytical marginal mean and diagonal variance for linear-Gaussian `D = A M + b + eps_D`."""
    dev = mu_m.device
    mu64 = mu_m.to(dtype=torch.float64)
    vm64 = var_m.to(device=dev, dtype=torch.float64).clamp_min(0.0)
    b64 = 0.0 if bias is None else bias.to(device=dev, dtype=torch.float64)
    vd64 = 0.0 if var_d is None else var_d.to(device=dev, dtype=torch.float64).clamp_min(0.0)
    if gain is None:
        mu_d = mu64 + b64
        var_tot = vm64 + vd64
    else:
        g64 = gain.to(device=dev, dtype=torch.float64)
        mu_d = mu64 @ g64.T + b64
        var_tot = (g64.square() * vm64.unsqueeze(-2)).sum(-1) + vd64
    return mu_d.to(dtype=mu_m.dtype), var_tot.to(dtype=mu_m.dtype)


@dataclass(frozen=True)
class ExecutionRecord:
    template_id: str
    template_version: int
    structure_signature: str
    mapping_version: str
    executed_nodes: tuple[dict, ...]
    bound_ports: tuple[str, ...]
    output_by_port: dict[Port, PortValue]
    applicable: bool
    applicable_mask: torch.Tensor | None = None
    used_persistent_stats: bool = False
    conditioned_ports: tuple[str, ...] = ()
    missing_ports: tuple[str, ...] = ()
    out_of_scope: bool = False


@torch.no_grad()
def execute_program_template(
    model,
    template: ProgramTemplate,
    bindings: dict,
    *,
    observed: dict | None = None,
    state: RelationState | None = None,
    archive=None,
    ridge: float = 0.1,
    exclude_fact: str = '',
) -> ExecutionRecord:
    """Shared execution semantics `Execute(F, bindings, observed)` supporting conditioning on observed ports."""
    from scripts.ib_local.navigation_internal_rollout import continuation
    from scripts.ib_local.stage1_prior_and_ledger import mapping_version

    t_state = _template_state(model, template, state, archive)
    cond_t = _binding_get(bindings, Port.CONDITION)
    act_t = _binding_get(bindings, Port.ACTION)
    mot_t = _binding_get(bindings, Port.MOTHER)
    dec_t = _binding_get(bindings, Port.DECISION)

    ext_values: dict[Port, PortValue] = {}
    if cond_t is not None:
        ext_values[Port.CONDITION] = cond_t if isinstance(cond_t, PortValue) else PortValue(cond_t, {})
    if act_t is not None:
        ext_values[Port.ACTION] = act_t if isinstance(act_t, PortValue) else PortValue(act_t, {})
    if mot_t is not None:
        ext_values[Port.MOTHER] = mot_t if isinstance(mot_t, PortValue) else PortValue(mot_t, {})
    if dec_t is not None:
        ext_values[Port.DECISION] = dec_t if isinstance(dec_t, PortValue) else PortValue(dec_t, {})

    obs_map: dict[Port, torch.Tensor] = {}
    batch_n = (
        int(ext_values[Port.CONDITION].tensor.shape[0]) if Port.CONDITION in ext_values
        else (int(ext_values[Port.ACTION].tensor.shape[0]) if Port.ACTION in ext_values else 1)
    )
    if observed:
        for raw_k, raw_v in observed.items():
            if raw_v is None:
                continue
            pk = Port.MOTHER if str(raw_k) == 'observed' else canonical_port(raw_k)
            if pk == Port.RESPONSE:
                pk = Port.MOTHER
            if pk in (Port.MOTHER, Port.DECISION):
                enc_v = _encode_observed(model, raw_v)
                if enc_v.shape[0] == 1 and batch_n > 1:
                    enc_v = enc_v.expand(batch_n, -1)
                obs_map[pk] = enc_v
            elif pk == Port.VALUE:
                obs_map[Port.VALUE] = torch.as_tensor(
                    raw_v, device=model.encoder.weight.device, dtype=model.encoder.weight.dtype,
                ).reshape(batch_n, -1)

    var_bindings: dict[Variable, PortValue] = {}
    bound_ports: list[str] = []
    conditioned_ports: list[str] = []
    for call in template.calls:
        for arg in call.arguments:
            if arg not in var_bindings and arg.port in ext_values:
                var_bindings[arg] = ext_values[arg.port]
                if arg.port.value not in bound_ports:
                    bound_ports.append(arg.port.value)
        res_port = Port.MOTHER if is_response_port(call.result.port) else call.result.port
        if res_port in obs_map and call.result not in var_bindings:
            # Pre-binding the produced node makes `execute()` score the node's own
            # predictive distribution while feeding `M_obs` to downstream `TRANSPORT` nodes.
            var_bindings[call.result] = PortValue(obs_map[res_port], {'observed': True})
            if res_port.value not in conditioned_ports:
                conditioned_ports.append(res_port.value)

    def _op_mother(s: PortValue, a: PortValue) -> PortValue:
        d = mechanism(model, t_state, s.tensor, a.tensor, kind=Port.MOTHER, ridge=ridge, exclude_fact=exclude_fact)
        return PortValue(d['mean'], d)

    def _op_mother_action_only(a: PortValue) -> PortValue:
        ref_s = cond_t.tensor if isinstance(cond_t, PortValue) else (cond_t if cond_t is not None else a.tensor.new_zeros(a.tensor.shape))
        d = mechanism(model, t_state, ref_s, a.tensor, kind=Port.MOTHER, ridge=ridge, exclude_fact=exclude_fact, feature_mask='action_only')
        return PortValue(d['mean'], d)

    def _op_mother_condition_only(s: PortValue) -> PortValue:
        ref_a = act_t.tensor if isinstance(act_t, PortValue) else (act_t if act_t is not None else s.tensor.new_zeros(s.tensor.shape))
        d = mechanism(model, t_state, s.tensor, ref_a, kind=Port.MOTHER, ridge=ridge, exclude_fact=exclude_fact, feature_mask='condition_only')
        return PortValue(d['mean'], d)

    def _op_transport(s: PortValue, a: PortValue, m_val: PortValue) -> PortValue:
        d = mechanism(model, t_state, s.tensor, a.tensor, kind=Port.DECISION, mother=m_val.tensor, ridge=ridge, exclude_fact=exclude_fact)
        return PortValue(d['mean'], d)

    def _op_transition(s: PortValue, a: PortValue) -> PortValue:
        d = mechanism(model, t_state, s.tensor, a.tensor, kind=Port.DECISION, ridge=ridge, exclude_fact=exclude_fact)
        return PortValue(d['mean'], d)

    def _op_value(z: PortValue) -> PortValue:
        val, pkt = continuation(model, z.tensor, reward_valid=False)
        return PortValue(val, pkt)

    generators = {
        MOTHER.name: _op_mother,
        MOTHER_ACTION_ONLY.name: _op_mother_action_only,
        MOTHER_CONDITION_ONLY.name: _op_mother_condition_only,
        TRANSPORT.name: _op_transport,
        TRANSITION.name: _op_transition,
        VALUE.name: _op_value,
    }
    _, trace = execute(template.calls, var_bindings, generators)
    output_by_port: dict[Port, PortValue] = {}
    executed_nodes: list[dict] = []
    used_stats = False
    for call, pv in trace:
        output_by_port[call.result.port] = pv
        if isinstance(pv.metadata, dict) and bool(pv.metadata.get('used_persistent_stats', False)):
            used_stats = True
        executed_nodes.append(dict(
            op=call.operation.name,
            inputs=[a.port.value for a in call.arguments],
            output=call.result.port.value,
        ))
    cond_raw = ext_values[Port.CONDITION].tensor if Port.CONDITION in ext_values else None
    app_mask = template.applicable(cond_raw) if cond_raw is not None else None
    app_all = bool(app_mask.all()) if app_mask is not None else True
    return ExecutionRecord(
        template_id=str(template.template_id),
        template_version=int(template.version),
        structure_signature=str(template.structure_signature),
        mapping_version=str(mapping_version(model, kind='mother', transport=False)),
        executed_nodes=tuple(executed_nodes),
        bound_ports=tuple(bound_ports),
        output_by_port=output_by_port,
        applicable=app_all,
        applicable_mask=app_mask,
        used_persistent_stats=used_stats,
        conditioned_ports=tuple(conditioned_ports),
    )


def _execute_template_forward(model, t_state: RelationState, tmpl: ProgramTemplate, condition: torch.Tensor, action: torch.Tensor, *, ridge: float):
    rec = execute_program_template(
        model, tmpl, {Port.CONDITION: condition, Port.ACTION: action}, state=t_state, ridge=ridge,
    )
    return {}, rec.output_by_port


@torch.no_grad()
def program_joint_log_likelihood(
    model,
    template: ProgramTemplate,
    bindings: dict,
    observed_by_port: dict,
    *,
    state: RelationState | None = None,
    archive=None,
    ridge: float = 0.1,
    exclude_fact: str = '',
) -> tuple[torch.Tensor, ExecutionRecord]:
    """Compute conditioned/marginalized joint log-likelihood across observed ports with leave-one-out exclusion."""
    norm_obs: dict[Port, object] = {}
    for raw_port, obs_val in observed_by_port.items():
        if obs_val is None:
            continue
        p = Port.MOTHER if str(raw_port) == 'observed' else canonical_port(raw_port)
        if p == Port.RESPONSE:
            p = Port.MOTHER
        norm_obs[p] = obs_val

    rec = execute_program_template(
        model, template, bindings, observed=norm_obs, state=state, archive=archive, ridge=ridge, exclude_fact=exclude_fact,
    )
    cond_raw = _binding_get(bindings, Port.CONDITION)
    act_raw = _binding_get(bindings, Port.ACTION)
    batch_n = int(cond_raw.shape[0]) if torch.is_tensor(cond_raw) else (int(act_raw.shape[0]) if torch.is_tensor(act_raw) else 1)
    dev = model.encoder.weight.device
    raw_dim = int(model.memory.source.shape[-1])
    total_ll = torch.zeros(batch_n, dtype=torch.float64, device=dev)
    missing_ports: list[str] = []

    def _empty_baseline_state() -> RelationState:
        emp_t = torch.empty(0, dtype=torch.long, device=dev)
        emp_b = torch.empty(0, dtype=torch.bool, device=dev)
        return RelationState(
            identity=0, generation=0, version=0, index=0,
            slots=emp_t, stamps=emp_t, valid=emp_b, evidence_bound=True,
        )

    def _score_downstream_ports(exec_rec: ExecutionRecord) -> torch.Tensor:
        dll = torch.zeros(batch_n, dtype=torch.float64, device=dev)
        if Port.DECISION in norm_obs:
            obs_dec = _encode_observed(model, norm_obs[Port.DECISION])
            if obs_dec.shape[0] == 1 and batch_n > 1:
                obs_dec = obs_dec.expand(batch_n, -1)
            pv_d = exec_rec.output_by_port.get(Port.DECISION)
            if pv_d is not None:
                dll = dll + log_score(pv_d.metadata, obs_dec).to(dtype=torch.float64)
            else:
                s0 = cond_raw if cond_raw is not None else obs_dec.new_zeros((batch_n, raw_dim))
                a0 = act_raw if act_raw is not None else obs_dec.new_zeros((batch_n, raw_dim))
                base_d = mechanism(model, _empty_baseline_state(), s0, a0, kind=Port.DECISION, ridge=ridge, exclude_fact=exclude_fact)
                dll = dll + log_score(base_d, obs_dec).to(dtype=torch.float64)
        if Port.VALUE in norm_obs:
            obs_v = torch.as_tensor(norm_obs[Port.VALUE], dtype=torch.float64, device=dev).reshape(batch_n, -1)
            pv_v = exec_rec.output_by_port.get(Port.VALUE)
            if pv_v is not None:
                pred_v = pv_v.tensor.to(dtype=torch.float64, device=dev).reshape(batch_n, -1)
            else:
                from scripts.ib_local.navigation_internal_rollout import continuation
                pred_raw, _ = continuation(model, model.encoder.weight.new_zeros((batch_n, int(model.encoder.out_features))), reward_valid=False)
                pred_v = pred_raw.to(dtype=torch.float64, device=dev).reshape(batch_n, -1)
            dll = dll - 0.5 * (obs_v - pred_v).square().mean(-1)
        return dll

    # 1. Score Port.MOTHER directly if observed, else check if downstream TRANSPORT consumes an unobserved MOTHER.
    if Port.MOTHER in norm_obs:
        obs_m = _encode_observed(model, norm_obs[Port.MOTHER])
        if obs_m.shape[0] == 1 and batch_n > 1:
            obs_m = obs_m.expand(batch_n, -1)
        pv_m = rec.output_by_port.get(Port.MOTHER) or rec.output_by_port.get(Port.RESPONSE)
        if pv_m is not None:
            total_ll = total_ll + log_score(pv_m.metadata, obs_m).to(dtype=torch.float64)
        else:
            missing_ports.append(Port.MOTHER.value)
            s0 = cond_raw if cond_raw is not None else obs_m.new_zeros((batch_n, raw_dim))
            a0 = act_raw if act_raw is not None else obs_m.new_zeros((batch_n, raw_dim))
            base_m = mechanism(model, _empty_baseline_state(), s0, a0, kind=Port.MOTHER, ridge=ridge, exclude_fact=exclude_fact)
            total_ll = total_ll + log_score(base_m, obs_m).to(dtype=torch.float64)
        total_ll = total_ll + _score_downstream_ports(rec)
    else:
        uses_transport = any(c.operation.name == TRANSPORT.name for c in template.calls)
        pv_m = rec.output_by_port.get(Port.MOTHER) or rec.output_by_port.get(Port.RESPONSE)
        if uses_transport and pv_m is not None and (Port.DECISION in norm_obs or Port.VALUE in norm_obs):
            mu_m = pv_m.tensor
            s2_m = pv_m.metadata.get('scale2') if isinstance(pv_m.metadata, dict) else None
            pv_d0 = rec.output_by_port.get(Port.DECISION)
            if (
                s2_m is not None
                and pv_d0 is not None
                and Port.VALUE not in norm_obs
                and int(pv_d0.metadata.get('bound_evidence', 0) or 0) == 0
                and int(pv_d0.metadata.get('prior_count', 0) or 0) == 0
                and int(pv_d0.metadata.get('basis_schema', 1) or 0) == 0
            ):
                mu_d_marg, var_d_marg = marginalize_linear_gaussian_diag(
                    mu_m, s2_m, var_d=pv_d0.metadata.get('scale2'),
                )
                m_info = dict(
                    method='analytical_linear_gaussian_diag',
                    predictive_approx='analytical_linear_gaussian',
                    latent_dim=int(mu_m.shape[-1]),
                    num_points=0,
                    exact_covariance_preserved=True,
                )
                marg_meta = {
                    **dict(pv_d0.metadata or {}),
                    'mean': mu_d_marg,
                    'scale2': var_d_marg,
                    'marginalized_ports': ('mother',),
                    'predictive_approx': 'analytical_linear_gaussian',
                    'marginalization_info': m_info,
                }
                rec.output_by_port[Port.DECISION] = PortValue(mu_d_marg, marg_meta)
                obs_dec = _encode_observed(model, norm_obs[Port.DECISION])
                if obs_dec.shape[0] == 1 and batch_n > 1:
                    obs_dec = obs_dec.expand(batch_n, -1)
                total_ll = total_ll + log_score(marg_meta, obs_dec).to(dtype=torch.float64)
            elif s2_m is not None:
                pts, weights, m_info = diagonal_unscented_sigma_points(mu_m, s2_m)
                m_info['predictive_approx'] = 'gaussian_moment_match'
                k_pts, b_pts, d_lat = pts.shape

                def _expand_batch_arg(raw_arg):
                    if raw_arg is None:
                        return None
                    t_arg = raw_arg.tensor if isinstance(raw_arg, PortValue) else raw_arg
                    if t_arg.shape[0] == 1 and b_pts > 1:
                        t_arg = t_arg.expand(b_pts, -1)
                    exp_t = t_arg.unsqueeze(0).expand(k_pts, b_pts, -1).reshape(k_pts * b_pts, -1)
                    return PortValue(exp_t, raw_arg.metadata) if isinstance(raw_arg, PortValue) else exp_t

                q_bindings: dict = {}
                if cond_raw is not None:
                    q_bindings[Port.CONDITION] = _expand_batch_arg(cond_raw)
                if act_raw is not None:
                    q_bindings[Port.ACTION] = _expand_batch_arg(act_raw)
                q_rec = execute_program_template(
                    model, template, q_bindings, observed={Port.MOTHER: pts.reshape(k_pts * b_pts, d_lat)},
                    state=state, archive=archive, ridge=ridge, exclude_fact=exclude_fact,
                )
                w_v = weights.view(k_pts, 1, 1)
                if Port.DECISION in norm_obs:
                    obs_dec = _encode_observed(model, norm_obs[Port.DECISION])
                    if obs_dec.shape[0] == 1 and batch_n > 1:
                        obs_dec = obs_dec.expand(batch_n, -1)
                    pv_qd = q_rec.output_by_port.get(Port.DECISION)
                    if pv_qd is not None:
                        mu_k = pv_qd.tensor.to(dtype=torch.float64).reshape(k_pts, b_pts, -1)
                        s2_raw = pv_qd.metadata.get('scale2') if isinstance(pv_qd.metadata, dict) else None
                        s2_k = (
                            torch.as_tensor(s2_raw, dtype=torch.float64, device=dev).expand(k_pts * b_pts, -1).reshape(k_pts, b_pts, -1)
                            if s2_raw is not None else torch.zeros_like(mu_k)
                        )
                        mu_d_marg = (w_v * mu_k).sum(dim=0)
                        var_d_marg = (w_v * (s2_k + (mu_k - mu_d_marg.unsqueeze(0)).square())).sum(dim=0)
                        df_raw = pv_qd.metadata.get('df', 1.0) if isinstance(pv_qd.metadata, dict) else 1.0
                        df_t = torch.as_tensor(df_raw, dtype=torch.float64, device=dev)
                        if df_t.ndim >= 1 and df_t.numel() == k_pts * b_pts:
                            df_marg = (weights.view(k_pts, 1) * df_t.reshape(k_pts, b_pts)).sum(dim=0)
                        else:
                            df_marg = df_t.mean() if df_t.ndim > 0 else df_t
                        base_meta = dict(pv_qd.metadata or {})
                        base_meta['mean'] = mu_d_marg.to(dtype=mu_m.dtype)
                        base_meta['scale2'] = var_d_marg.to(dtype=mu_m.dtype)
                        base_meta['df'] = df_marg.to(dtype=mu_m.dtype)
                        base_meta['marginalized_ports'] = ('mother',)
                        base_meta['predictive_approx'] = 'gaussian_moment_match'
                        base_meta['marginalization_info'] = m_info
                        rec.output_by_port[Port.DECISION] = PortValue(mu_d_marg.to(dtype=mu_m.dtype), base_meta)
                        total_ll = total_ll + log_score(base_meta, obs_dec).to(dtype=torch.float64)
                    else:
                        s0 = cond_raw if cond_raw is not None else obs_dec.new_zeros((batch_n, raw_dim))
                        a0 = act_raw if act_raw is not None else obs_dec.new_zeros((batch_n, raw_dim))
                        base_d = mechanism(model, _empty_baseline_state(), s0, a0, kind=Port.DECISION, ridge=ridge, exclude_fact=exclude_fact)
                        total_ll = total_ll + log_score(base_d, obs_dec).to(dtype=torch.float64)
                if Port.VALUE in norm_obs:
                    obs_v = torch.as_tensor(norm_obs[Port.VALUE], dtype=torch.float64, device=dev).reshape(batch_n, -1)
                    pv_qv = q_rec.output_by_port.get(Port.VALUE)
                    if pv_qv is not None:
                        v_k = pv_qv.tensor.to(dtype=torch.float64).reshape(k_pts, b_pts, -1)
                        v_mean = (w_v * v_k).sum(dim=0)
                        v_var = (w_v * (v_k - v_mean.unsqueeze(0)).square()).sum(dim=0)
                        pv_base = dict((rec.output_by_port.get(Port.VALUE).metadata if Port.VALUE in rec.output_by_port else {}) or {})
                        pv_base.update({
                            'mean': v_mean.to(dtype=mu_m.dtype),
                            'scale2': v_var.to(dtype=mu_m.dtype),
                            'marginalized_ports': ('mother',),
                            'predictive_approx': 'gaussian_moment_match',
                            'marginalization_info': m_info,
                        })
                        rec.output_by_port[Port.VALUE] = PortValue(v_mean.to(dtype=mu_m.dtype), pv_base)
                        total_ll = total_ll - 0.5 * ((obs_v - v_mean).square() / (1.0 + v_var) + torch.log1p(v_var)).mean(-1)
                    else:
                        from scripts.ib_local.navigation_internal_rollout import continuation
                        pred_raw, _ = continuation(model, model.encoder.weight.new_zeros((batch_n, int(model.encoder.out_features))), reward_valid=False)
                        pred_v = pred_raw.to(dtype=torch.float64, device=dev).reshape(batch_n, -1)
                        total_ll = total_ll - 0.5 * (obs_v - pred_v).square().mean(-1)
            else:
                total_ll = total_ll + _score_downstream_ports(rec)
        else:
            total_ll = total_ll + _score_downstream_ports(rec)

    if Port.DECISION in norm_obs and Port.DECISION not in rec.output_by_port:
        missing_ports.append(Port.DECISION.value)
    if Port.VALUE in norm_obs and Port.VALUE not in rec.output_by_port:
        missing_ports.append(Port.VALUE.value)

    if rec.applicable_mask is not None:
        app_mask = rec.applicable_mask.to(device=dev)
        if not bool(app_mask.all()):
            base_st = state if state is not None else _empty_baseline_state()
            base_ll = torch.zeros(batch_n, dtype=torch.float64, device=dev)
            s0 = cond_raw if cond_raw is not None else torch.zeros((batch_n, raw_dim), device=dev, dtype=model.encoder.weight.dtype)
            a0 = act_raw if act_raw is not None else torch.zeros((batch_n, raw_dim), device=dev, dtype=model.encoder.weight.dtype)
            obs_m_enc = None
            if Port.MOTHER in norm_obs:
                obs_m_enc = _encode_observed(model, norm_obs[Port.MOTHER])
                if obs_m_enc.shape[0] == 1 and batch_n > 1:
                    obs_m_enc = obs_m_enc.expand(batch_n, -1)
                d_bm = mechanism(model, base_st, s0, a0, kind=Port.MOTHER, ridge=ridge, exclude_fact=exclude_fact)
                base_ll = base_ll + log_score(d_bm, obs_m_enc).to(dtype=torch.float64)
            if Port.DECISION in norm_obs:
                obs_d_enc = _encode_observed(model, norm_obs[Port.DECISION])
                if obs_d_enc.shape[0] == 1 and batch_n > 1:
                    obs_d_enc = obs_d_enc.expand(batch_n, -1)
                d_bd = mechanism(model, base_st, s0, a0, kind=Port.DECISION, mother=obs_m_enc, ridge=ridge, exclude_fact=exclude_fact)
                base_ll = base_ll + log_score(d_bd, obs_d_enc).to(dtype=torch.float64)
            if Port.VALUE in norm_obs:
                obs_v = torch.as_tensor(norm_obs[Port.VALUE], dtype=torch.float64, device=dev).reshape(batch_n, -1)
                from scripts.ib_local.navigation_internal_rollout import continuation
                pred_raw, _ = continuation(model, model.encoder.weight.new_zeros((batch_n, int(model.encoder.out_features))), reward_valid=False)
                pred_v = pred_raw.to(dtype=torch.float64, device=dev).reshape(batch_n, -1)
                base_ll = base_ll - 0.5 * (obs_v - pred_v).square().mean(-1)
            total_ll = torch.where(app_mask, total_ll, base_ll)
            rec = replace(rec, out_of_scope=True)
    if missing_ports:
        rec = replace(rec, missing_ports=tuple(dict.fromkeys(missing_ports)))
    return total_ll, rec


def push_inference_frame(archive, frame: PausableInferenceFrame) -> PausableInferenceFrame:
    if archive is None:
        return frame
    ensure_stage2_tables(archive)
    payload = json.dumps(frame.to_record(), sort_keys=True, separators=(',', ':'), allow_nan=False)
    with archive.db:
        archive.db.execute(
            '''INSERT OR REPLACE INTO inference_stack VALUES (?,?,?,?,?,?)''',
            (
                str(frame.frame_id),
                str(frame.unknown_id),
                str(frame.status),
                int(frame.created_clock),
                int(frame.updated_clock),
                payload,
            ),
        )
    return frame


def load_inference_frame(
    archive,
    unknown_id: str,
    *,
    frame_id: str | None = None,
    active_only: bool = True,
) -> PausableInferenceFrame | None:
    if archive is None:
        return None
    ensure_stage2_tables(archive)
    if frame_id is not None:
        row = archive.db.execute(
            'SELECT payload FROM inference_stack WHERE frame_id=?',
            (str(frame_id),),
        ).fetchone()
    elif active_only:
        row = archive.db.execute(
            "SELECT payload FROM inference_stack WHERE unknown_id=? AND status='suspended' "
            'ORDER BY updated_clock DESC, created_clock DESC LIMIT 1',
            (str(unknown_id),),
        ).fetchone()
    else:
        row = archive.db.execute(
            'SELECT payload FROM inference_stack WHERE unknown_id=? '
            'ORDER BY updated_clock DESC, created_clock DESC LIMIT 1',
            (str(unknown_id),),
        ).fetchone()
    if row is None:
        return None
    return PausableInferenceFrame.from_record(json.loads(row[0]))


def list_inference_frames(archive, *, status: str | None = None) -> list[PausableInferenceFrame]:
    if archive is None:
        return []
    ensure_stage2_tables(archive)
    if status is None:
        rows = archive.db.execute(
            'SELECT payload FROM inference_stack ORDER BY updated_clock DESC, frame_id ASC'
        ).fetchall()
    else:
        rows = archive.db.execute(
            'SELECT payload FROM inference_stack WHERE status=? ORDER BY updated_clock DESC, frame_id ASC',
            (str(status),),
        ).fetchall()
    return [PausableInferenceFrame.from_record(json.loads(r[0])) for r in rows]


def resolve_inference_frame(archive, frame_id: str, *, clock: int = 0) -> None:
    if archive is None:
        return
    frame = load_inference_frame(archive, '', frame_id=frame_id, active_only=False)
    if frame is None:
        return
    push_inference_frame(archive, replace(frame, status='resolved', updated_clock=int(clock)))


def _serialize_inline_evidence(ev: Evidence) -> dict:
    return dict(
        source=[float(v) for v in ev.source.detach().cpu().reshape(-1).tolist()],
        action=[float(v) for v in ev.action.detach().cpu().reshape(-1).tolist()],
        outcome=[float(v) for v in ev.outcome.detach().cpu().reshape(-1).tolist()],
        kind=str(ev.kind.value if isinstance(ev.kind, Port) else ev.kind),
        encoded=bool(ev.encoded),
        fact_id=str(ev.fact_id or ''),
    )


def _deserialize_inline_evidence(recs: list[dict] | tuple[dict, ...], *, device, dtype) -> tuple[Evidence, ...]:
    out: list[Evidence] = []
    for rec in recs:
        out.append(Evidence(
            source=torch.tensor(rec['source'], device=device, dtype=dtype).view(1, -1),
            action=torch.tensor(rec['action'], device=device, dtype=dtype).view(1, -1),
            outcome=torch.tensor(rec['outcome'], device=device, dtype=dtype).view(1, -1),
            kind=canonical_port(str(rec.get('kind', Port.MOTHER.value))),
            observed=bool(rec.get('observed', True)),
            encoded=bool(rec.get('encoded', False)),
            fact_id=str(rec.get('fact_id', '')),
        ))
    return tuple(out)


@torch.no_grad()
def update_frame_with_evidence(
    archive,
    model,
    frame: PausableInferenceFrame,
    evidence: Evidence,
    *,
    templates: list[ProgramTemplate] | tuple[ProgramTemplate, ...] | None = None,
    ridge: float = 0.1,
    clock: int = 0,
) -> PausableInferenceFrame:
    """Fold newly arrived evidence into a suspended `PausableInferenceFrame` across all open roles."""
    ev_id = str(evidence.fact_id or '')
    if ev_id and ev_id in frame.observed_event_ids:
        return frame
    entries = list(frame.joint_candidates)
    if not entries and frame.target_role == 'template':
        entries = [
            dict(
                role='template',
                candidate_id=str(cid),
                template_id=str(cid),
                template_version=1,
                log_weight=float(lw),
            )
            for cid, lw in zip(frame.candidate_ids, frame.log_weights)
        ]
    if not entries:
        return frame

    tmpl_pool = list(templates) if templates is not None else list_templates(archive, active_only=True)
    tmpl_map = {t.template_id: t for t in tmpl_pool}
    enc_obs = evidence.outcome if evidence.encoded else model.encoder(evidence.outcome)
    obs_ports: dict = {}
    if evidence.kind == Port.DECISION:
        obs_ports[Port.DECISION] = enc_obs
        if evidence.mother is not None:
            obs_ports[Port.MOTHER] = evidence.mother
    else:
        obs_ports[Port.MOTHER] = enc_obs

    dev = evidence.source.device
    dt = evidence.source.dtype
    dev_empty_t = torch.empty(0, dtype=torch.long, device=dev)
    dev_empty_b = torch.empty(0, dtype=torch.bool, device=dev)

    entry_scores: list[float] = []
    valid_count = 0
    for jc in entries:
        prev_lw = float(jc.get('log_weight', 0.0))
        tid = str(jc.get('template_id') or jc.get('candidate_id') or '')
        tmpl = tmpl_map.get(tid)
        if tmpl is None and archive is not None and tid:
            tmpl = load_template(archive, tid)
        if tmpl is None:
            entry_scores.append(prev_lw)
            continue

        jc_role = str(jc.get('role') or frame.target_role or 'template').lower()
        src_t = evidence.source
        act_t = evidence.action
        cand_state: RelationState | None = None

        if jc_role == Port.PARTICIPANT.value:
            refs = tuple(jc.get('evidence_refs', ()) or ())
            eids = []
            for ref in refs:
                if isinstance(ref, str) and ref.startswith('episode:'):
                    try:
                        eids.append(int(ref.split(':', 1)[1]))
                    except ValueError:
                        pass
            p_facts = _load_fact_group(archive, eids, max_facts=128) if (archive is not None and eids) else ()
            inline_recs = tuple(jc.get('inline_facts', ()) or ())
            if inline_recs:
                p_facts = p_facts + _deserialize_inline_evidence(inline_recs, device=dev, dtype=dt)
            if p_facts:
                cand_state = RelationState(
                    identity=0,
                    generation=0,
                    version=0,
                    index=0,
                    slots=dev_empty_t,
                    stamps=dev_empty_t,
                    valid=dev_empty_b,
                    constraints=p_facts,
                    evidence_bound=True,
                )
        elif jc_role in (Port.CONDITION.value, Port.ACTION.value):
            cvec = jc.get('candidate_vector')
            if cvec is not None:
                cand_t = torch.tensor(cvec, device=dev, dtype=dt).view(1, -1)
                if jc_role == Port.CONDITION.value:
                    src_t = cand_t
                else:
                    act_t = cand_t

        ll, _ = program_joint_log_likelihood(
            model,
            tmpl,
            {Port.CONDITION: src_t, Port.ACTION: act_t},
            obs_ports,
            state=cand_state,
            archive=archive,
            ridge=ridge,
            exclude_fact=ev_id,
        )
        entry_scores.append(prev_lw + float(ll.sum()))
        valid_count += 1

    if valid_count == 0:
        return frame

    joint_lw = torch.tensor(entry_scores, dtype=torch.float64).log_softmax(0)
    new_joint_cands = tuple(
        {**dict(jc), 'log_weight': float(lw)}
        for jc, lw in zip(entries, joint_lw.tolist())
    )
    by_cid: dict[str, list[float]] = {str(cid): [] for cid in frame.candidate_ids}
    for jc, lw_val in zip(new_joint_cands, joint_lw.tolist()):
        cid = str(jc.get('candidate_id') or jc.get('template_id') or '')
        if cid in by_cid:
            by_cid[cid].append(float(lw_val))
    raw_cand_lw = []
    for cid, old_lw in zip(frame.candidate_ids, frame.log_weights):
        vals = by_cid.get(str(cid), [])
        if vals:
            raw_cand_lw.append(float(torch.tensor(vals, dtype=torch.float64).logsumexp(0)))
        else:
            raw_cand_lw.append(float(old_lw))
    lw_tensor = torch.tensor(raw_cand_lw, dtype=torch.float64).log_softmax(0)
    weights = lw_tensor.exp()
    entropy = float(-(weights * lw_tensor.clamp_min(-50.0)).sum())
    open_roles = (frame.target_role,) if (len(weights) >= 2 and entropy > 0.5 * math.log(len(weights))) else ()
    obs_ids = frame.observed_event_ids + ((ev_id,) if ev_id else ())
    updated = replace(
        frame,
        log_weights=tuple(float(v) for v in lw_tensor.tolist()),
        open_roles=open_roles,
        observed_event_ids=obs_ids,
        updated_clock=int(clock),
        joint_candidates=new_joint_cands,
    )
    if archive is not None:
        push_inference_frame(archive, updated)
    return updated


@torch.no_grad()
def infer_missing_role(
    model,
    templates: tuple[ProgramTemplate, ...] | list[ProgramTemplate] | None,
    partial_bindings: dict,
    target_role: Port | str,
    *,
    state: RelationState | None = None,
    candidates=None,
    ridge: float = 0.1,
    archive=None,
    stack_unknown_id: str | None = None,
    observed_event_ids: tuple[str, ...] | list[str] | str | None = None,
    exclude_fact: str | None = None,
    clock: int = 0,
) -> dict:
    """Unified multi-direction causal masking solver computing joint `p(F, z, X, Y | H, a)`."""
    pool = tuple(templates) if templates else _default_seed_templates()
    active_pool = tuple(t for t in pool if t.active) or pool
    role_str = target_role.value if isinstance(target_role, Port) else str(target_role).lower()
    init_obs_ids = _extract_initial_event_ids(partial_bindings, observed_event_ids)
    eff_exclude_fact = (
        str(exclude_fact) if exclude_fact is not None
        else (init_obs_ids[0] if len(init_obs_ids) == 1 else '')
    )

    def _log_tmpl_prior(t_list, dev, dtype=torch.float64):
        return template_log_prior(t_list, device=dev, dtype=dtype, archive=archive, model=model)

    # Case 3: Identify competing templates ('template')
    if role_str == 'template':
        condition = _binding_get(partial_bindings, Port.CONDITION)
        action = _binding_get(partial_bindings, Port.ACTION)
        observed = _binding_get(partial_bindings, 'observed')
        if observed is None:
            observed = _binding_get(partial_bindings, Port.MOTHER)
        obs_dec = _binding_get(partial_bindings, Port.DECISION)
        if condition is None or action is None or (observed is None and obs_dec is None):
            raise ValueError("target_role='template' requires condition, action, and observed in partial_bindings")
        obs_ports: dict = {}
        if observed is not None:
            obs_ports[Port.MOTHER] = observed
        if obs_dec is not None:
            obs_ports[Port.DECISION] = obs_dec
        scores = []
        exec_recs = []
        for tmpl in active_pool:
            ll_t, rec_t = program_joint_log_likelihood(
                model, tmpl, {Port.CONDITION: condition, Port.ACTION: action}, obs_ports,
                state=state, archive=archive, ridge=ridge, exclude_fact=eff_exclude_fact,
            )
            scores.append(float(ll_t.sum()))
            exec_recs.append(rec_t)
        log_w = torch.tensor(scores, dtype=torch.float64, device=condition.device).log_softmax(0)
        weights = log_w.exp()
        entropy = float(-(weights * log_w.clamp_min(-50.0)).sum())
        best_idx = int(weights.argmax())
        tids = tuple(t.template_id for t in active_pool)
        open_concern = bool(len(active_pool) >= 2 and entropy > 0.5 * math.log(len(active_pool)))
        out = dict(
            target_role='template',
            template_ids=tids,
            log_weights=log_w,
            posterior_weights=weights,
            entropy_nats=entropy,
            best_template_id=tids[best_idx],
            open_concern=open_concern,
            execution_records=tuple(exec_recs),
        )
        if archive is not None and stack_unknown_id is not None:
            frame = PausableInferenceFrame(
                frame_id=f'frame:{stack_unknown_id}:{uuid.uuid4().hex[:8]}',
                unknown_id=str(stack_unknown_id),
                target_role='template',
                candidate_ids=tids,
                log_weights=tuple(float(v) for v in log_w.tolist()),
                open_roles=('template',) if open_concern else (),
                observed_event_ids=init_obs_ids,
                created_clock=int(clock),
                updated_clock=int(clock),
                status='suspended',
                joint_candidates=tuple(
                    dict(
                        role='template',
                        candidate_id=t.template_id,
                        template_id=t.template_id,
                        template_version=int(t.version),
                        log_weight=float(lw),
                    )
                    for t, lw in zip(active_pool, log_w.tolist())
                ),
                bindings_summary=dict(bound_ports=sorted(str(k) for k in partial_bindings.keys())),
            )
            push_inference_frame(archive, frame)
            out['frame'] = frame
        return out

    role = canonical_port(role_str)

    # Case 1: Forward execution (Port.MOTHER / RESPONSE / DECISION / VALUE)
    if is_response_port(role) or role in (Port.DECISION, Port.VALUE):
        condition = _binding_get(partial_bindings, Port.CONDITION)
        action = _binding_get(partial_bindings, Port.ACTION)
        if condition is None or action is None:
            raise ValueError(f'forward inference for {role.value} requires condition and action')
        matched = [t for t in active_pool if bool(t.applicable(condition).all())]
        if not matched:
            matched = list(active_pool)

        t_weights = _log_tmpl_prior(matched, condition.device, dtype=condition.dtype).exp()
        per_template: list[dict] = []
        exec_recs: list[ExecutionRecord] = []
        means: list[torch.Tensor] = []
        scale2s: list[torch.Tensor] = []
        dfs: list[torch.Tensor] = []

        for tmpl in matched:
            rec = execute_program_template(
                model, tmpl, {Port.CONDITION: condition, Port.ACTION: action},
                state=state, archive=archive, ridge=ridge,
            )
            exec_recs.append(rec)
            by_port = rec.output_by_port
            if is_response_port(role):
                if Port.MOTHER in by_port:
                    dist = by_port[Port.MOTHER].metadata
                else:
                    t_state = _template_state(model, tmpl, state, archive)
                    dist = mechanism(model, t_state, condition, action, kind=Port.MOTHER, ridge=ridge)
                means.append(dist['mean'])
                scale2s.append(dist['scale2'])
                dfs.append(torch.as_tensor(dist['df'], dtype=condition.dtype, device=condition.device))
                per_template.append(dist)
            elif role == Port.DECISION:
                if Port.DECISION in by_port:
                    dist = by_port[Port.DECISION].metadata
                else:
                    t_state = _template_state(model, tmpl, state, archive)
                    dist = mechanism(model, t_state, condition, action, kind=Port.DECISION, ridge=ridge)
                means.append(dist['mean'])
                scale2s.append(dist['scale2'])
                dfs.append(torch.as_tensor(dist['df'], dtype=condition.dtype, device=condition.device))
                per_template.append(dist)
            else:
                if Port.VALUE in by_port:
                    val_pv = by_port[Port.VALUE]
                    v_t = val_pv.tensor
                    dist = dict(mean=v_t, metadata=val_pv.metadata)
                else:
                    t_state = _template_state(model, tmpl, state, archive)
                    d_dec = by_port.get(Port.DECISION)
                    z = (d_dec.tensor if d_dec is not None else
                         mechanism(model, t_state, condition, action, kind=Port.DECISION, ridge=ridge)['mean'])
                    from scripts.ib_local.navigation_internal_rollout import continuation
                    v_t, pkt = continuation(model, z, reward_valid=False)
                    dist = dict(mean=v_t, metadata=pkt)
                means.append(v_t)
                per_template.append(dist)

        stacked_means = torch.stack(means, 0)
        w_view = t_weights.view(-1, *([1] * (stacked_means.ndim - 1)))
        mix_mean = (w_view * stacked_means).sum(0)
        out = dict(
            target_role=role.value,
            mean=mix_mean,
            template_ids=tuple(t.template_id for t in matched),
            template_weights=t_weights,
            per_template=tuple(per_template),
            execution_records=tuple(exec_recs),
        )
        if scale2s:
            stacked_s2 = torch.stack(scale2s, 0)
            mix_var = (w_view * (stacked_s2 + (stacked_means - mix_mean.unsqueeze(0)).square())).sum(0)
            out['scale2'] = mix_var
            out['df'] = torch.stack(dfs, 0).mean(0)
        return out

    # Case 2a: Joint inference over (F, z) with marginalization for Port.PARTICIPANT
    if role == Port.PARTICIPANT:
        condition = _binding_get(partial_bindings, Port.CONDITION)
        action = _binding_get(partial_bindings, Port.ACTION)
        observed = _binding_get(partial_bindings, 'observed')
        if observed is None:
            observed = _binding_get(partial_bindings, Port.MOTHER)
        obs_dec = _binding_get(partial_bindings, Port.DECISION)
        if candidates is None or (observed is None and obs_dec is None) or len(candidates) == 0:
            raise ValueError('inverse PARTICIPANT inference requires non-empty candidates and observed outcome')
        dev = model.encoder.weight.device
        dev_empty_t = torch.empty(0, dtype=torch.long, device=dev)
        dev_empty_b = torch.empty(0, dtype=torch.bool, device=dev)
        obs_ports: dict = {}
        if observed is not None:
            obs_ports[Port.MOTHER] = observed
        if obs_dec is not None:
            obs_ports[Port.DECISION] = obs_dec

        p_specs: list[tuple[str, RelationState, torch.Tensor, torch.Tensor]] = []
        for cand in candidates:
            if isinstance(cand, dict):
                pid = str(cand['participant_id'])
                p_state = cand.get('state')
                if p_state is None:
                    facts = tuple(cand.get('facts', ()))
                    base_st = state if state is not None else RelationState(
                        identity=0, generation=0, version=0, index=0, slots=dev_empty_t, stamps=dev_empty_t, valid=dev_empty_b, evidence_bound=True,
                    )
                    p_state = replace(base_st, constraints=facts, evidence_bound=True, prior_constraints=(), prior_weight=0.0, prior_sufficient_stats=None)
                p_src = cand.get('source', condition)
                p_act = cand.get('action', action)
            else:
                pid, p_obj = cand
                pid = str(pid)
                if isinstance(p_obj, RelationState):
                    p_state = p_obj
                else:
                    base_st = state if state is not None else RelationState(
                        identity=0, generation=0, version=0, index=0, slots=dev_empty_t, stamps=dev_empty_t, valid=dev_empty_b, evidence_bound=True,
                    )
                    p_state = replace(base_st, constraints=tuple(p_obj), evidence_bound=True, prior_constraints=(), prior_weight=0.0, prior_sufficient_stats=None)
                p_src, p_act = condition, action
            if p_src is None or p_act is None:
                raise ValueError('condition and action must be provided globally or per participant candidate')
            p_specs.append((pid, p_state, p_src, p_act))

        log_tmpls = _log_tmpl_prior(active_pool, dev, dtype=torch.float64)
        joint_rows: list[list[float]] = []
        dists_first: list[dict] = []
        for t_idx, tmpl in enumerate(active_pool):
            row_scores: list[float] = []
            for p_idx, (pid, p_state, p_src, p_act) in enumerate(p_specs):
                ll_tp, rec_tp = program_joint_log_likelihood(
                    model, tmpl, {Port.CONDITION: p_src, Port.ACTION: p_act}, obs_ports,
                    state=p_state, archive=archive, ridge=ridge, exclude_fact=eff_exclude_fact,
                )
                row_scores.append(float(ll_tp.sum()) + float(log_tmpls[t_idx]))
                if t_idx == 0:
                    pv = rec_tp.output_by_port.get(Port.MOTHER) or rec_tp.output_by_port.get(Port.DECISION)
                    dists_first.append(pv.metadata if pv is not None else {})
            joint_rows.append(row_scores)

        joint_mat = torch.tensor(joint_rows, dtype=torch.float64, device=dev)
        p_ids = tuple(x[0] for x in p_specs)
        log_w = torch.logsumexp(joint_mat, dim=0).log_softmax(0)
        weights = log_w.exp()
        tmpl_log_w = torch.logsumexp(joint_mat, dim=1).log_softmax(0)
        entropy = float(-(weights * log_w.clamp_min(-50.0)).sum())
        best_idx = int(weights.argmax())
        open_concern = bool(len(p_ids) >= 2 and entropy > 0.5 * math.log(len(p_ids)))
        out = dict(
            target_role=Port.PARTICIPANT.value,
            participant_ids=p_ids,
            template_ids=tuple(t.template_id for t in active_pool),
            log_weights=log_w,
            posterior_weights=weights,
            template_posterior_weights=tmpl_log_w.exp(),
            joint_log_weights=joint_mat,
            entropy_nats=entropy,
            uncertainty_nats=entropy,
            open_concern=open_concern,
            best_participant_id=p_ids[best_idx],
            distributions=tuple(dists_first),
        )
        if archive is not None and stack_unknown_id is not None:
            p_refs = []
            p_inlines = []
            for _pid, p_st, _psrc, _pact in p_specs:
                refs_i = []
                inl_i = []
                for ev_c in getattr(p_st, 'constraints', ()):
                    fid = str(getattr(ev_c, 'fact_id', '') or '')
                    if fid.startswith('episode:'):
                        refs_i.append(fid)
                    else:
                        if fid:
                            refs_i.append(fid)
                        if len(inl_i) < 8:
                            inl_i.append(_serialize_inline_evidence(ev_c))
                p_refs.append(refs_i)
                p_inlines.append(inl_i)
            j_cands = tuple(
                {
                    'role': Port.PARTICIPANT.value,
                    'candidate_id': pid,
                    'template_id': t.template_id,
                    'template_version': int(t.version),
                    'evidence_refs': p_refs[pi],
                    **({'inline_facts': p_inlines[pi]} if p_inlines[pi] else {}),
                    'log_weight': float(joint_mat[ti, pi]),
                }
                for ti, t in enumerate(active_pool)
                for pi, pid in enumerate(p_ids)
            )
            frame = PausableInferenceFrame(
                frame_id=f'frame:{stack_unknown_id}:{uuid.uuid4().hex[:8]}',
                unknown_id=str(stack_unknown_id),
                target_role=Port.PARTICIPANT.value,
                candidate_ids=p_ids,
                log_weights=tuple(float(v) for v in log_w.tolist()),
                open_roles=(Port.PARTICIPANT.value,) if open_concern else (),
                observed_event_ids=init_obs_ids,
                created_clock=int(clock),
                updated_clock=int(clock),
                status='suspended',
                joint_candidates=j_cands,
            )
            push_inference_frame(archive, frame)
            out['frame'] = frame
        return out

    # Case 2b: Inverse Port.CONDITION or Port.ACTION reconstruction marginalized over F
    if role in (Port.CONDITION, Port.ACTION):
        observed = _binding_get(partial_bindings, 'observed')
        if observed is None:
            observed = _binding_get(partial_bindings, Port.MOTHER)
        obs_dec = _binding_get(partial_bindings, Port.DECISION)
        if candidates is None or (observed is None and obs_dec is None) or len(candidates) == 0:
            raise ValueError(f'inverse {role.value} inference requires candidates tensor and observed outcome')
        k = int(candidates.shape[0])
        condition = _binding_get(partial_bindings, Port.CONDITION)
        action = _binding_get(partial_bindings, Port.ACTION)
        if role == Port.CONDITION and action is None:
            raise ValueError('inverse CONDITION inference requires action in partial_bindings')
        if role == Port.ACTION and condition is None:
            raise ValueError('inverse ACTION inference requires condition in partial_bindings')

        src_batch = candidates if role == Port.CONDITION else condition.expand(k, -1)
        act_batch = candidates if role == Port.ACTION else action.expand(k, -1)
        obs_ports = {}
        if observed is not None:
            obs_ports[Port.MOTHER] = observed
        if obs_dec is not None:
            obs_ports[Port.DECISION] = obs_dec

        per_tmpl_scores = []
        for tmpl in active_pool:
            sc_t, _ = program_joint_log_likelihood(
                model, tmpl, {Port.CONDITION: src_batch, Port.ACTION: act_batch}, obs_ports,
                state=state, archive=archive, ridge=ridge, exclude_fact=eff_exclude_fact,
            )
            per_tmpl_scores.append(sc_t)

        log_tmpls = _log_tmpl_prior(active_pool, candidates.device, dtype=torch.float64)
        joint_mat = torch.stack(per_tmpl_scores, 0) + log_tmpls[:, None]
        cand_scores = torch.logsumexp(joint_mat, dim=0)
        log_w = cand_scores.log_softmax(0)
        weights = log_w.exp()
        entropy = float(-(weights * log_w.clamp_min(-50.0)).sum())
        best_idx = int(weights.argmax())
        open_concern = bool(k >= 2 and entropy > 0.5 * math.log(k))
        out = dict(
            target_role=role.value,
            candidates=candidates,
            log_weights=log_w,
            posterior_weights=weights,
            template_posterior_weights=torch.logsumexp(joint_mat, dim=1).log_softmax(0).exp(),
            entropy_nats=entropy,
            uncertainty_nats=entropy,
            open_concern=open_concern,
            best_index=best_idx,
            template_ids=tuple(t.template_id for t in active_pool),
        )
        if archive is not None and stack_unknown_id is not None:
            cand_vecs = [
                [float(v) for v in candidates[ci].detach().cpu().reshape(-1).tolist()]
                for ci in range(k)
            ]
            j_cands = tuple(
                dict(
                    role=role.value,
                    candidate_id=f'cand:{ci}',
                    template_id=t.template_id,
                    template_version=int(t.version),
                    candidate_vector=cand_vecs[ci],
                    log_weight=float(joint_mat[ti, ci]),
                )
                for ti, t in enumerate(active_pool)
                for ci in range(k)
            )
            frame = PausableInferenceFrame(
                frame_id=f'frame:{stack_unknown_id}:{uuid.uuid4().hex[:8]}',
                unknown_id=str(stack_unknown_id),
                target_role=role.value,
                candidate_ids=tuple(f'cand:{i}' for i in range(k)),
                log_weights=tuple(float(v) for v in log_w.tolist()),
                open_roles=(role.value,) if open_concern else (),
                observed_event_ids=init_obs_ids,
                created_clock=int(clock),
                updated_clock=int(clock),
                status='suspended',
                joint_candidates=j_cands,
            )
            push_inference_frame(archive, frame)
            out['frame'] = frame
        return out

    raise ValueError(f'unsupported target_role: {target_role}')


@torch.no_grad()
def measure_template_counterfactual_contributions(
    model,
    archive,
    executed_templates: tuple[dict, ...] | list[dict],
    *,
    incoming_evidence: Evidence | None,
    base_state: RelationState | None = None,
    incoming_decision_target: torch.Tensor | None = None,
    ridge: float = 0.1,
) -> dict[str, dict]:
    """Measure counterfactual log-likelihood delta WITH vs WITHOUT each version-locked template."""
    out: dict[str, dict] = {}
    if archive is None or not executed_templates:
        return out
    seen: set[tuple[str, int | None]] = set()
    items: list[tuple[str, int | None]] = []
    for item in executed_templates:
        tid = str(item['template_id'])
        ver_raw = item.get('version')
        ver_i = int(ver_raw) if ver_raw is not None else None
        key = (tid, ver_i)
        if key not in seen:
            seen.add(key)
            items.append(key)
    if incoming_evidence is None:
        for tid, ver_i in items:
            out[tid] = dict(
                marginal_delta=0.0, joint_delta=0.0, measured=False,
                template_version=ver_i, with_arm='none', reason='missing_incoming_evidence',
            )
        return out

    inc_fid = str(incoming_evidence.fact_id or '')
    dev = model.encoder.weight.device
    empty_t = torch.empty(0, dtype=torch.long, device=dev)
    empty_b = torch.empty(0, dtype=torch.bool, device=dev)
    base_prior_tids = (
        {str(ot) for ot, _ in getattr(base_state, 'prior_template_ids', ())}
        if base_state is not None else set()
    )

    def _state_without_templates(
        base_st: RelationState | None,
        remove_tids: set[str],
        remove_ref_set: set[str],
    ) -> RelationState:
        if base_st is None:
            return RelationState(
                identity=0, generation=0, version=0, index=0,
                slots=empty_t, stamps=empty_t, valid=empty_b, evidence_bound=True,
            )
        other_tids = tuple(
            (str(ot), int(ov))
            for ot, ov in getattr(base_st, 'prior_template_ids', ())
            if str(ot) not in remove_tids
        )
        if other_tids:
            other_objs = []
            for ot, ov in other_tids:
                o_obj = load_template(archive, ot, version=ov)
                if o_obj is None:
                    o_obj = load_template(archive, ot)
                if o_obj is not None:
                    other_objs.append(o_obj)
            other_refs = {r for obj in other_objs for r in getattr(obj, 'evidence_refs', ())}
            kept_prior = tuple(
                pe for pe in getattr(base_st, 'prior_constraints', ())
                if pe.fact_id in other_refs or pe.fact_id not in remove_ref_set
            )
            o_stats, o_fmask, o_sig = prior_structure_slots(model, archive, other_tids, kept_prior)
            o_comps = (
                prior_structure_mixture(model, archive, other_tids, kept_prior)
                if (o_stats is None and len(other_tids) >= 2) else ()
            )
            return replace(
                base_st,
                prior_constraints=kept_prior,
                prior_template_ids=other_tids,
                prior_sufficient_stats=o_stats,
                prior_feature_mask=o_fmask,
                prior_structure_signature=o_sig,
                prior_structure_components=o_comps,
            )
        cur_scope = str(getattr(base_st, 'prior_scope', 'none') or 'none')
        if cur_scope != 'template':
            kept_prior = tuple(
                pe for pe in getattr(base_st, 'prior_constraints', ())
                if pe.fact_id not in remove_ref_set
            )
        else:
            kept_prior = ()
        return replace(
            base_st,
            prior_constraints=kept_prior,
            prior_weight=(float(getattr(base_st, 'prior_weight', 0.0) or 0.0) if kept_prior else 0.0),
            prior_template_ids=(),
            prior_scope=(cur_scope if kept_prior else 'none'),
            prior_sufficient_stats=None,
            prior_feature_mask=None,
            prior_structure_signature='',
            prior_structure_components=(),
        )

    bindings = {Port.CONDITION: incoming_evidence.source, Port.ACTION: incoming_evidence.action}
    enc_mother = incoming_evidence.outcome if incoming_evidence.encoded else model.encoder(incoming_evidence.outcome)
    obs_mother = {Port.MOTHER: enc_mother}
    obs_with_dec = dict(obs_mother)
    if incoming_decision_target is not None:
        obs_with_dec[Port.DECISION] = incoming_decision_target

    atomic_entries: list[tuple[str, ProgramTemplate, float]] = []
    for tid, ver_i in items:
        tmpl = load_template(archive, tid, version=ver_i)
        if tmpl is None or tmpl.metadata.get('seed'):
            out[tid] = dict(
                marginal_delta=0.0, joint_delta=0.0, measured=False,
                template_version=ver_i, with_arm='none', reason='missing_or_seed',
            )
            continue
        without_state = _state_without_templates(base_state, {tid}, set(tmpl.evidence_refs))
        is_comp = bool(tmpl.metadata.get('composed_from') and tmpl.metadata.get('parent_template_id'))
        if is_comp:
            parent_tid = str(tmpl.metadata['parent_template_id'])
            p_ver_raw = tmpl.metadata.get('parent_template_version')
            parent_tmpl = (
                load_template(archive, parent_tid, version=int(p_ver_raw))
                if p_ver_raw is not None else None
            ) or load_template(archive, parent_tid)
            if incoming_decision_target is None or parent_tmpl is None:
                out[tid] = dict(
                    marginal_delta=0.0,
                    joint_delta=0.0,
                    measured=False,
                    template_version=int(tmpl.version),
                    separable=True,
                    with_arm='reconstructed',
                    attribution_mode='composed_unmeasured',
                    extra_nodes_unmeasured=(incoming_decision_target is None),
                    reason='extra_nodes_unmeasured',
                )
                continue
            ll_comp, _ = program_joint_log_likelihood(
                model, tmpl, bindings, obs_with_dec, state=without_state, archive=archive, ridge=ridge, exclude_fact=inc_fid,
            )
            ll_parent, _ = program_joint_log_likelihood(
                model, parent_tmpl, bindings, obs_with_dec, state=without_state, archive=archive, ridge=ridge, exclude_fact=inc_fid,
            )
            delta_c = float((ll_comp - ll_parent).mean())
            out[tid] = dict(
                marginal_delta=delta_c,
                joint_delta=delta_c,
                measured=True,
                template_version=int(tmpl.version),
                separable=True,
                with_arm='reconstructed',
                attribution_mode='composed_vs_parent',
                reason='composed_vs_parent',
            )
        else:
            d_wo = mechanism(
                model, without_state, incoming_evidence.source, incoming_evidence.action,
                kind=Port.MOTHER, ridge=ridge, exclude_fact=inc_fid,
            )
            ll_wo = float(log_score(d_wo, enc_mother).mean())
            if base_state is not None and tid in base_prior_tids:
                d_with = mechanism(
                    model, base_state, incoming_evidence.source, incoming_evidence.action,
                    kind=Port.MOTHER, ridge=ridge, exclude_fact=inc_fid,
                )
                ll_with_val = float(log_score(d_with, enc_mother).mean())
                with_arm = 'actual_base_state'
            else:
                if not bool(tmpl.applicable(incoming_evidence.source).all()):
                    out[tid] = dict(
                        marginal_delta=0.0,
                        joint_delta=0.0,
                        measured=False,
                        template_version=int(tmpl.version),
                        separable=True,
                        with_arm='none',
                        attribution_mode='out_of_scope',
                        reason='out_of_scope',
                    )
                    continue
                ll_with, _ = program_joint_log_likelihood(
                    model, tmpl, bindings, obs_mother, state=without_state, archive=archive, ridge=ridge, exclude_fact=inc_fid,
                )
                ll_with_val = float(ll_with.mean())
                with_arm = 'reconstructed'
            delta_a = ll_with_val - ll_wo
            atomic_entries.append((tid, tmpl, delta_a))
            out[tid] = dict(
                marginal_delta=delta_a,
                joint_delta=delta_a,
                measured=True,
                template_version=int(tmpl.version),
                separable=True,
                with_arm=with_arm,
                attribution_mode='separable_marginal',
                reason='atomic_vs_without',
            )

    if len(atomic_entries) >= 2:
        all_tids = tuple(tid for tid, _, _ in atomic_entries)
        union_refs = {r for _, tmpl_o, _ in atomic_entries for r in getattr(tmpl_o, 'evidence_refs', ())}
        all_without = _state_without_templates(base_state, set(all_tids), union_refs)
        d_all_wo = mechanism(
            model, all_without, incoming_evidence.source, incoming_evidence.action,
            kind=Port.MOTHER, ridge=ridge, exclude_fact=inc_fid,
        )
        ll_all_wo = float(log_score(d_all_wo, enc_mother).mean())
        if base_state is not None and any(tid in base_prior_tids for tid in all_tids):
            d_all_with = mechanism(
                model, base_state, incoming_evidence.source, incoming_evidence.action,
                kind=Port.MOTHER, ridge=ridge, exclude_fact=inc_fid,
            )
            ll_all_with = float(log_score(d_all_with, enc_mother).mean())
            joint_with_arm = 'actual_base_state'
        else:
            combined_facts: list[Evidence] = []
            seen_fkeys: set[str] = set()
            for _, tmpl_o, _ in atomic_entries:
                st_o = _template_state(model, tmpl_o, None, archive)
                for ev_c in (*getattr(st_o, 'constraints', ()), *getattr(st_o, 'prior_constraints', ())):
                    fk = str(ev_c.fact_id or id(ev_c))
                    if fk not in seen_fkeys:
                        seen_fkeys.add(fk)
                        combined_facts.append(ev_c)
            comb_state = replace(
                all_without,
                prior_constraints=tuple(dict.fromkeys((*getattr(all_without, 'prior_constraints', ()), *combined_facts))),
                prior_weight=(float(getattr(model, 'stage1_prior_weight', 0.5) or 0.5) if combined_facts else 0.0),
                prior_template_ids=tuple((tid, int(t_o.version)) for tid, t_o, _ in atomic_entries),
                prior_scope='template',
            )
            d_all_with = mechanism(
                model, comb_state, incoming_evidence.source, incoming_evidence.action,
                kind=Port.MOTHER, ridge=ridge, exclude_fact=inc_fid,
            )
            ll_all_with = float(log_score(d_all_with, enc_mother).mean())
            joint_with_arm = 'reconstructed'
        joint_delta = ll_all_with - ll_all_wo
        ref_sets = [set(t_o.evidence_refs) for _, t_o, _ in atomic_entries]
        has_overlap = any(
            bool(ref_sets[i] & ref_sets[j])
            for i in range(len(ref_sets))
            for j in range(i + 1, len(ref_sets))
        )
        has_masks = any(_template_feature_mask(t_o) is not None for _, t_o, _ in atomic_entries)
        non_additive = abs(sum(d_m for _, _, d_m in atomic_entries) - joint_delta) > 1e-4
        is_separable = not (has_overlap or has_masks or non_additive)
        attr_mode = 'separable_marginal' if is_separable else 'joint_inseparable'
        for tid, _, _ in atomic_entries:
            out[tid]['joint_delta'] = float(joint_delta)
            out[tid]['separable'] = bool(is_separable)
            out[tid]['attribution_mode'] = attr_mode
            out[tid]['joint_group'] = all_tids
            out[tid]['joint_with_arm'] = joint_with_arm
    return out
