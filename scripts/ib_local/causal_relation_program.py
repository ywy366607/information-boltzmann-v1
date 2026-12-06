"""Typed, bounded conditional mechanisms shared by real and imagined navigation.

The neural generators belong to the existing body. A relation stores a stable
identity, a condition and versioned references to real evidence, not a private
predictor. All local mechanisms use the same conjugate linear-residual update
in the current encoder coordinates. Posterior hypotheses are alternative
operators for ONE bound relation, not alternative neighbouring episodes.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import math

import torch
from torch import nn
from torch.nn import functional as F
from scripts.ib_local.revision_rules import Revision, inherited_model_revision, revision_of


class Port(str, Enum):
    CONDITION = 'condition'
    ACTION = 'action'
    MOTHER = 'mother'
    RESPONSE = 'response'
    DECISION = 'decision'
    VALUE = 'value'
    PARTICIPANT = 'participant'


RESPONSE_PORTS = (Port.RESPONSE, Port.MOTHER)


def is_response_port(port: Port | str) -> bool:
    val = port.value if isinstance(port, Port) else str(port)
    return val in ('mother', 'response')


def canonical_port(raw: Port | str) -> Port:
    if isinstance(raw, Port):
        return raw
    s = str(raw)
    return Port(s)


@dataclass(frozen=True)
class Operation:
    name: str
    inputs: tuple[Port, ...]
    output: Port


TRANSITION = Operation('body_transition', (Port.CONDITION, Port.ACTION), Port.DECISION)
MOTHER = Operation('mother_response', (Port.CONDITION, Port.ACTION), Port.MOTHER)
TRANSPORT = Operation('ambient_transport', (Port.CONDITION, Port.ACTION, Port.MOTHER), Port.DECISION)
VALUE = Operation('existing_continuation', (Port.DECISION,), Port.VALUE)


@dataclass(frozen=True)
class Variable:
    identity: str
    port: Port


@dataclass(frozen=True)
class Call:
    operation: Operation
    arguments: tuple[Variable, ...]
    result: Variable
    use_supplied: bool = False


@dataclass(frozen=True)
class PortValue:
    tensor: torch.Tensor
    metadata: dict


def _vkey(var: Variable) -> str:
    return f"{var.port.value}:{var.identity}"


def compile_calls_term(
    calls,
    *,
    higher_order_ops: tuple[str, ...] | set[str] | frozenset[str] = (),
    ports_var: str = "_provided_ports",
):
    """Compile typed string-diagram Calls into serializable D_exec Bind/Primitive/Apply terms."""
    from scripts.ib_local.lifecore_exec import Apply, Bind, Guard, Primitive, Value, Var

    def compatible(actual, expected):
        return actual == expected or (is_response_port(actual) and is_response_port(expected))

    ho = set(higher_order_ops)
    term = Primitive("pack_tuple", tuple(Var(_vkey(call.result), port=call.result.port.value) for call in calls))
    for idx, call in reversed(list(enumerate(calls))):
        types = tuple(v.port for v in call.arguments)
        if (len(types) != len(call.operation.inputs)
                or not all(compatible(actual, expected) for actual, expected in zip(types, call.operation.inputs))
                or not compatible(call.result.port, call.operation.output)):
            raise ValueError('mechanism composition has incompatible role types')
        arg_terms = tuple(
            Guard(
                Primitive("has_key", (Var(ports_var), Value(_vkey(v)))),
                Primitive("ctx_field", (Var(ports_var), Value(_vkey(v)))),
                Var(_vkey(v), port=v.port.value),
            )
            for v in call.arguments
        )
        if call.operation.name in ho:
            fn_lookup = Primitive("ctx_field", (Var("_ho_gens"), Value(call.operation.name)))
            arg_pack = arg_terms[0] if len(arg_terms) == 1 else Primitive("pack_tuple", arg_terms)
            call_term = Apply(fn_lookup, arg_pack)
        else:
            call_term = Primitive(f"gen:{idx}:{call.operation.name}", arg_terms)
        key = _vkey(call.result)
        if call.use_supplied:
            provided = (Var(ports_var), Value(key))
            call_term = Guard(Primitive("has_key", provided), Primitive("ctx_field", provided), call_term)
        term = Bind(
            call_term,
            key,
            term,
            bind_mode="preserve_prior",
            port=call.result.port.value,
        )
    return term


def build_causal_graph_closure(
    calls,
    *,
    obj_id: str | None = None,
    version: int = 1,
    version_refs: tuple = (),
    higher_order_ops: tuple[str, ...] | set[str] | frozenset[str] = (),
):
    """Compile a causal call diagram into a first-class strictly-lexical D_exec ClosureVal."""
    from scripts.ib_local.lifecore_exec import Bind, ClosureVal, PortValTy, Primitive, Value, Var

    inner = compile_calls_term(calls, higher_order_ops=higher_order_ops, ports_var="_provided_ports")
    wrapped = Bind(
        Primitive("ctx_field", (Var("_exec_ctx"), Value("ports"))),
        "_provided_ports",
        Bind(
            Primitive("ctx_field", (Var("_exec_ctx"), Value("ho_gens"))),
            "_ho_gens",
            inner,
            bind_mode="monadic",
        ),
        bind_mode="monadic",
    )
    return ClosureVal(
        param="_exec_ctx",
        body=wrapped,
        captured_env={},
        version_refs=tuple(version_refs),
        obj_id=obj_id,
        version=int(version),
        param_ty=PortValTy(port="graph_ctx"),
    )


def canonical_response_graph_closure(
    model,
    state: RelationState,
    *,
    skip_value: bool = False,
    skip_mother: bool = False,
    open_response: bool = False,
):
    """Build or load the persistent ClosureVal wiring MOTHER -> TRANSPORT -> TRANSITION -> VALUE."""
    from scripts.ib_local.lifecore_exec import LifecycleState

    custom = state.binding is not None
    condition = (state.binding if custom and state.binding.port == Port.CONDITION
                 else Variable('condition', Port.CONDITION))
    act = (state.binding if custom and state.binding.port == Port.ACTION
           else Variable('action', Port.ACTION))
    unknown = (state.binding if custom and is_response_port(state.binding.port)
               else Variable(f'{state.identity}:mother' if custom else 'response', Port.MOTHER))
    next_state = Variable(f'{state.identity}:decision' if custom else 'decision', Port.DECISION)
    gain = Variable(f'{state.identity}:value' if custom else 'value', Port.VALUE)
    if open_response:
        # Leave `unknown` (response port) unbound until an observation/hypothesis resumes it.
        calls = [
            Call(TRANSITION, (condition, act), next_state),
            Call(TRANSPORT, (condition, act, unknown), next_state),
        ]
    else:
        calls = [
            Call(MOTHER, (condition, act), unknown, use_supplied=bool(skip_mother)),
            Call(TRANSPORT, (condition, act, unknown), next_state),
            Call(TRANSITION, (condition, act), next_state),
        ]
    if not skip_value:
        calls.append(Call(VALUE, (next_state,), gain))
    ports = (condition, act, unknown, next_state, gain)

    custom = state.binding is not None
    obj_id = (
        None
        if custom
        else f"lifecore:graph:causal_response:{int(bool(skip_value))}:{int(bool(skip_mother))}:{int(bool(open_response))}"
    )
    archive = None if model is None else getattr(model, '_causal_archive', None)
    if obj_id is not None and archive is not None:
        from scripts.ib_local.lifecore_change import (
            _archive_is_writable,
            canonical_lifecore,
            get_lifecore_store,
            persist_lifecore_object,
        )
        store = get_lifecore_store(archive)
        if obj_id in store.records:
            return store.records[obj_id].closure, tuple(calls), ports, store
        cl = build_causal_graph_closure(calls, obj_id=obj_id, version=1)
        if canonical_lifecore(archive) and _archive_is_writable(archive):
            obj = store.register(
                obj_id,
                cl,
                lifecycle=LifecycleState(support_state='supported', call_worth='callable', residency='hot'),
                version=1,
                metadata={'kind': 'causal_response_graph', 'skip_value': bool(skip_value), 'skip_mother': bool(skip_mother), 'open_response': bool(open_response)},
            )
            persist_lifecore_object(archive, obj)
            return obj.closure, tuple(calls), ports, store
        return cl, tuple(calls), ports, store
    cl = build_causal_graph_closure(calls, obj_id=obj_id, version=1)
    return cl, tuple(calls), ports, None


def execute(calls, bindings, generators, *, allow_open=False, graph_closure=None, store=None, budget=None):
    """Execute typed string-diagram Calls through a persistent D_exec ClosureVal.

    Preserves shared variable identity (`preserve_prior` precedence: an actually
    bound value wins downstream while all intermediate predictions stay in trace),
    supports ClosureVal generators as well as host callables, and suspends
    resumably when `allow_open=True` and a premise port is missing.
    """
    from scripts.ib_local.lifecore_exec import (
        Apply,
        Budget,
        ClosureVal,
        OutcomeStatus,
        PrimitiveRegistry,
        Value,
        VersionRef,
        eval_term,
    )

    ho_ops = {k for k, v in generators.items() if isinstance(v, (ClosureVal, VersionRef))}
    cl = graph_closure if isinstance(graph_closure, ClosureVal) and not ho_ops else build_causal_graph_closure(
        calls, higher_order_ops=ho_ops
    )
    reg = PrimitiveRegistry()
    ports_dict = {_vkey(var): val for var, val in bindings.items()}
    ho_gens = {k: generators[k] for k in ho_ops}
    for idx, call in enumerate(calls):
        if call.operation.name in ho_ops:
            continue
        op_fn = generators[call.operation.name]

        def _wrapped(*args, _fn=op_fn):
            pred = _fn(*args)
            if not isinstance(pred, PortValue):
                raise TypeError('shared generator must return a typed port value')
            return pred

        reg.register(f"gen:{idx}:{call.operation.name}", _wrapped)

    bgt = budget if budget is not None else Budget(max_steps=max(256, len(calls) * 8 + 32))
    res = eval_term(
        Apply(Value(cl), Value({"ports": ports_dict, "ho_gens": ho_gens})),
        {},
        primitives=reg,
        store=store,
        budget=bgt,
    )
    if res.status in (OutcomeStatus.OPEN_PREMISE, OutcomeStatus.AWAITING_EXTERNAL):
        if allow_open:
            values = dict(bindings)
            for key, pred in res.trace:
                if str(key).startswith("_"):
                    continue
                for call in calls:
                    if _vkey(call.result) == key and isinstance(pred, PortValue):
                        values.setdefault(call.result, pred)
            return values, res.trace, res.continuation
        raise ValueError('unbound premise in relation program')
    if res.status != OutcomeStatus.OK:
        raise RuntimeError(f'D_exec string-diagram execution failed with {res.status}')

    values = dict(bindings)
    call_trace = [(k, v) for k, v in res.trace if not str(k).startswith("_")]
    trace = [(call, result) for call, (_, result) in zip(calls, call_trace, strict=True)]
    for call, pred in trace:
        values.setdefault(call.result, pred)
    if allow_open:
        return values, trace, None
    return values, trace


def check_program(operations, available):
    """Check the actual data dependencies of serial/parallel composition."""
    known = set(available)
    for op in operations:
        if not set(op.inputs) <= known:
            raise ValueError(f'{op.name} requires {set(op.inputs) - known}')
        known.add(op.output)
    return known


@dataclass(frozen=True)
class Evidence:
    source: torch.Tensor
    action: torch.Tensor
    outcome: torch.Tensor
    kind: Port
    observed: bool
    slot: int = -1
    stamp: int = -1
    encoded: bool = False
    mother: torch.Tensor | None = None
    fact_id: str = ''
    participant_id: str | None = None


@dataclass(frozen=True)
class RelationState:
    identity: int
    generation: int
    version: int
    index: int
    slots: torch.Tensor
    stamps: torch.Tensor
    valid: torch.Tensor
    extra: tuple[Evidence, ...] = ()
    release: int = -1
    program_weights: torch.Tensor | None = None
    revision_plan: dict | None = None
    scope: dict | None = None
    binding: Variable | None = None
    constraints: tuple[Evidence, ...] = ()
    organization: RelationState | None = None
    variable_uses: tuple = ()
    evidence_bound: bool = False
    retention_use: object = None
    retention_trace: dict | None = None
    binding_premises: dict | None = field(default=None, compare=False, repr=False)
    admission_contract: dict | None = field(default=None, compare=False, repr=False)
    evidence_admission: dict | None = field(default=None, compare=False, repr=False)
    inherited: tuple[Evidence, ...] = ()  # read-only parent facts; never committed to this question
    # A pending prediction retains the transition law under which it was issued.
    shared_transition_revision: int = 0
    inheritance: tuple | None = field(default=None, compare=False, repr=False)
    lifecore_ref: Any = field(default=None, compare=False, repr=False)
    dexec_programs: tuple | None = field(default=None, compare=False, repr=False)


def revise(state: RelationState, evidence: Evidence, *, model=None) -> RelationState:
    """The same U for an observed or hypothetical labelled transition.

    This functional update changes no live bank. Committing references is a
    separate observed-only operation, after the real experience is stored.
    Each bounded preview adds at most one observation per output port.
    """
    if not (is_response_port(evidence.kind) or evidence.kind == Port.DECISION):
        raise ValueError('only a typed observed outcome can revise a mechanism')
    if any((is_response_port(e.kind) and is_response_port(evidence.kind)) or e.kind == evidence.kind for e in state.extra):
        raise ValueError('one extra evidence item per typed port and preview')
    if (evidence.source.ndim != 2 or evidence.source.shape != evidence.action.shape or
            evidence.outcome.ndim != 2 or len(evidence.outcome) != len(evidence.source) or
            not all(bool(torch.isfinite(t).all()) for t in
                    (evidence.source, evidence.action, evidence.outcome))):
        raise ValueError('finite matched role-bound evidence required')
    if state.binding is not None:
        if model is None:
            raise ValueError('shared binding revision requires the current body coordinates')
        admission = None
        if int(getattr(model, 'question_chain_schema', 0) or 0) >= 1 and is_response_port(evidence.kind):
            from scripts.ib_local.question_evidence_chain import evaluate_evidence_admission
            admission = evaluate_evidence_admission(model, state, evidence)
            if not admission['admitted']:
                organization = getattr(state, 'organization', None)
                if getattr(model, 'joint_relation_update_schema', None) == 1 and organization is not None:
                    organization = revise(organization, evidence, model=model)
                return replace(state, organization=organization, evidence_admission=admission)
        from scripts.ib_local.shared_unknown_bindings import retain_constraints
        from scripts.ib_local.relation_retention_use import revise_raw
        kept,use,trace = revise_raw(model,state,evidence)
        organization = getattr(state,'organization',None)
        if getattr(model,'joint_relation_update_schema',None)==1 and organization is not None:
            organization = revise(organization,evidence,model=model)
        return replace(state, constraints=kept, extra=state.extra + (evidence,),organization=organization,
                       retention_use=use,retention_trace=trace,evidence_admission=admission)
    if getattr(model,'joint_relation_update_revision',1)>=3 and state.evidence_bound:
        from scripts.ib_local.shared_unknown_bindings import retain_constraints
        from scripts.ib_local.relation_retention_use import revise_raw
        kept,use,trace = revise_raw(model,state,evidence)
        updated=replace(state,constraints=kept,extra=state.extra+(evidence,),
                        retention_use=use,retention_trace=trace)
        if state.program_weights is not None:
            from scripts.ib_local.generative_relations import organize
            # The whole U, including pooled support compression, selects with
            # pre-event use. `updated` already carries the successor moments.
            if getattr(model,'relation_retention_use_schema',2)>=2:
                updated=organize(model,updated,evidence,selection_state=state)
            else:
                updated=organize(model,updated,evidence)  # exact legacy replay
        return updated
    valid = state.valid.clone()
    key = lambda e: (e.observed, e.slot, e.stamp)
    extra_events = {key(e) for e in state.extra}
    if key(evidence) not in extra_events and int(valid.sum()) + len(extra_events) >= len(valid):
        if state.release < 0 or not bool(valid[state.release]):
            raise ValueError('a full relation requires an evidence-supported release choice')
        valid[state.release] = False
    updated = replace(state, valid=valid, extra=state.extra + (evidence,))
    if model is not None and state.program_weights is not None:
        from scripts.ib_local.generative_relations import organize
        updated = organize(model, updated, evidence)
    return updated


def roles(source, action):
    """Factorized TPR: fixed condition/action role axes, continuous fillers."""
    if source.shape != action.shape or source.ndim != 2:
        raise ValueError('matched condition/action batches required')
    return torch.stack((source, action - source), -2)


def role_features(source, action, mother=None):
    bound = roles(source, action)
    if mother is not None:
        if mother.shape != source.shape:
            raise ValueError('mother and condition must use the same latent space')
        bound = torch.cat((bound, (mother - source)[:, None]), -2)
    return F.normalize(bound.flatten(1), dim=-1)


def _modulated_basis_active(model, mother=None, legacy=False):
    return (not legacy and mother is None and hasattr(model, 'relation_basis') and
            getattr(model.relation_basis, 'schema', 1) >= 2 and
            revision_of(model) >= Revision.OPERATOR_GEOMETRY)


def relation_features(model, source, action, mother=None, *, legacy=False):
    if not legacy and hasattr(model, 'relation_basis'):
        return model.relation_basis(source, action, mother,
                                    modulated=_modulated_basis_active(model, mother, legacy))
    return role_features(source, action, mother)


def posterior(x, y, query, ridge, *, noise_prior=None):
    """Normal-inverse-gamma residual mechanism, solved in evidence space.

    Per output: B|s2 ~ N(0,s2/ridge I), s2 ~ InvGamma(1,1).
    The unit prior is in the body's SIGReg latent coordinates. The inherited
    ridge remains explicit. All variance estimates below use PRIOR evidence;
    the outcome to be scored is never used to set its own noise floor.
    """
    ridge_scalar = (getattr(ridge, '_cached_float', None) if torch.is_tensor(ridge) else ridge)
    if ridge_scalar is None:
        ridge_scalar = float(ridge.detach())
    if ridge_scalar <= 0 or x.ndim != 2 or y.ndim != 2 or query.ndim != 2:
        raise ValueError('positive precision and 2D tensors required')
    if len(x) != len(y) or x.shape[1] != query.shape[1]:
        raise ValueError('incompatible role-bound evidence')
    if len(x) > x.shape[1] and x.shape[1] > 0:
        from scripts.ib_local.quadratic_revision import _eye
        f_dim = x.shape[1]
        s_xx = x.T @ x
        s_xy = x.T @ y
        a_mat = s_xx + ridge * _eye(f_dim, x.device, x.dtype)
        primal_factor = torch.linalg.lu_factor(a_mat)
        solved_p = torch.linalg.lu_solve(*primal_factor, torch.cat((s_xy, query.T), -1))
        primal_beta, a_inv_q = solved_p.split((y.shape[-1], len(query)), -1)
        mean = query @ primal_beta
        leverage = (query * a_inv_q.T).sum(-1).clamp_min(0)
        alpha = 1. + len(x) / 2.
        residual_sum = (y.square().sum(0) - (s_xy * primal_beta).sum(0))
        coefficient = (y - x @ primal_beta) / ridge
        kernel = None
        factor = None
    else:
        from scripts.ib_local.quadratic_revision import evidence_correction
        kernel, coefficient, mean, projected, factor, gram = evidence_correction(
            x, y, query, ridge, return_factor=True, return_gram=True)
        leverage = ((query.square().sum(-1) - (query @ x.T * projected.T).sum(-1)) / ridge).clamp_min(0)
        alpha = 1. + len(x) / 2.
        residual_sum = (y.square().sum(0) - (y * (gram @ coefficient)).sum(0))
        primal_factor = None
    if noise_prior is None:
        beta = (1. + .5 * residual_sum).clamp_min(torch.finfo(y.dtype).eps)
        noise = (beta / alpha).detach()
    else:
        if noise_prior.shape != y.shape[1:] or (
                not getattr(noise_prior, '_verified_positive', False) and not bool((noise_prior > 0).all())):
            raise ValueError('one positive shared prior scale per observed output required')
        beta = noise_prior + .5 * residual_sum.detach().clamp_min(0)
        noise = beta / alpha
    # X A^-1 X^T = K0 (K0+ridge I)^-1, as used above.
    scale2 = (1. + leverage[:, None]) * noise
    return dict(mean=mean, scale2=scale2, noise=noise, leverage=leverage,
                df=2*alpha, kernel=kernel, x=x, y=y, coefficient=coefficient, ridge=ridge,
                factor=factor, primal_factor=primal_factor)


def log_score(distribution, target):
    """Prequential Student-t score in the forecast's own latent coordinates."""
    if 'scale_matrix' in distribution:
        from scripts.ib_local.joint_successor import score
        return score(distribution,target)
    df = torch.as_tensor(distribution['df'],device=target.device,dtype=target.dtype)
    variance = distribution['scale2'].clamp_min(torch.finfo(target.dtype).eps)
    error = (target - distribution['mean']).square() / variance
    return (torch.lgamma((df+1)/2) - torch.lgamma(df/2) - .5*torch.log(df*math.pi*variance)
            - (df+1)/2*torch.log1p(error/df)).mean(-1)


def mechanism_hypotheses(distribution, query, directions, observation_directions):
    """Shared posterior operator draws, conditional on the fitted noise scale.

    A prior draw and a fictitious observation-noise draw are conditioned using
    the same dual solve. All actions therefore see the SAME operator draw.
    These are conditional Gaussian quadrature hypotheses, not calibrated
    discrete world explanations. Their likelihood is checked on real replies.
    """
    r_val = distribution['ridge']
    r_float = float(r_val.detach()) if torch.is_tensor(r_val) else float(r_val)
    prior = directions[:, :query.shape[1]] / math.sqrt(r_float)
    pf = distribution.get('primal_factor')
    e_noise = distribution.get('e_noise')
    if (
        pf is not None
        and e_noise is not None
        and 'fact_identities' in distribution
        and e_noise.shape == (len(observation_directions), query.shape[1], observation_directions.shape[-1])
    ):
        rhs = r_val * prior - e_noise.to(device=prior.device, dtype=prior.dtype)
        conditional = torch.linalg.lu_solve(pf[0][None], pf[1][None], rhs)
    else:
        x, kernel = distribution['x'], distribution['kernel']
        if 'fact_identities' in distribution:
            from scripts.ib_local.identity_preview import observation_noise
            eps = observation_noise(distribution['fact_identities'], observation_directions)
        else:
            eps = observation_directions[:, :len(x)]
        if pf is not None:
            rhs = r_val * prior - torch.einsum('fn,hnd->hfd', x.T, eps)
            conditional = torch.linalg.lu_solve(pf[0][None], pf[1][None], rhs)
        else:
            latent = torch.einsum('nf,hfd->hnd', x, prior) + eps
            factor = distribution.get('factor')
            solved = (torch.linalg.solve(kernel[None], latent) if factor is None else
                      torch.linalg.lu_solve(factor[0][None], factor[1][None], latent))
            conditional = prior - torch.einsum('fn,hnd->hfd', x.T, solved)
    deviation = torch.einsum('bf,hfd->bhd', query, conditional) * distribution['noise'].sqrt()
    return distribution['mean'][:, None] + deviation


def hypothesis_evidence(means, noise, observed):
    """Posterior weights for the same relation hypotheses under an outcome."""
    variance = noise.clamp_min(torch.finfo(means.dtype).eps)
    logits = -.5*((observed[..., None, :] - means).square()/variance).sum(-1)
    return logits.log_softmax(-1)


def response_hypotheses(model, distribution):
    """Shared world-response draws for every depth of finite-U imagination."""
    from scripts.ib_local import joint_response
    bank = model.causal_relations
    if joint_response.enabled(model):
        return joint_response.hypotheses(distribution, bank.directions, bank.observation_directions)
    centers = mechanism_hypotheses(distribution, distribution['query'],
                                  bank.directions, bank.observation_directions)
    points = centers+distribution['noise'].sqrt()*bank.observation_directions[:, -1]
    return centers, points, None


class RelationBank(nn.Module):
    """Fixed-size relation identities, fact references, and quadrature state."""
    def __init__(self, width, latent, capacity, evidence_budget, hypotheses, device, dtype):
        super().__init__()
        self.capacity, self.evidence_budget = capacity, evidence_budget
        self.register_buffer('condition', torch.zeros(capacity, width, device=device, dtype=dtype))
        self.register_buffer('identity', torch.zeros(capacity, device=device, dtype=torch.long))
        self.register_buffer('generation', torch.zeros_like(self.identity))
        self.register_buffer('version', torch.zeros_like(self.identity))
        self.register_buffer('last_use', torch.zeros_like(self.identity))
        self.register_buffer('next_identity', torch.ones((), device=device, dtype=torch.long))
        self.register_buffer('slots', torch.zeros(capacity, evidence_budget, device=device, dtype=torch.long))
        self.register_buffer('stamps', torch.zeros_like(self.slots))
        self.register_buffer('valid', torch.zeros_like(self.slots, dtype=torch.bool))
        # Saved, antithetic draws leave actor/world RNG streams unchanged.
        with torch.random.fork_rng(devices=[device] if torch.device(device).type == 'cuda' else []):
            torch.manual_seed(11010)
            half = (hypotheses+1)//2
            w = torch.randn(half, 3*latent, latent, device=device, dtype=dtype)
            e = torch.randn(half, evidence_budget+2, latent, device=device, dtype=dtype)
        self.register_buffer('directions', torch.cat((w, -w), 0)[:hypotheses])
        self.register_buffer('observation_directions', torch.cat((e, -e), 0)[:hypotheses])

    @torch.no_grad()
    def _raw_address_scores(self, model, sources):
        from scripts.ib_local.generative_relations import dataset
        from scripts.ib_local.learnable_precision_scales import effective_ridge
        from scripts.ib_local.preview_runtime import read, tensor_key
        basis = getattr(model, 'relation_basis', None)
        eps = torch.finfo(self.condition.dtype).eps
        w_rel = (F.softplus(basis.log_relevance[0]) + eps).sqrt()
        enc_cond = read(model, 'preview_raw_cond_enc',
            (tensor_key(self.condition), tuple(tensor_key(p) for p in model.encoder.parameters())),
            lambda: model.encoder(self.condition), anchors=(self,))
        enc_q = model.encoder(sources)
        global_cos = F.normalize(enc_q * w_rel, dim=-1) @ F.normalize(enc_cond * w_rel, dim=-1).T
        if not (hasattr(self, 'program_owner') and hasattr(model, 'long_predictor') and hasattr(model, 'mother_from_boundary')):
            return global_cos
        ridge = effective_ridge(model, getattr(model, 'causal_relation_ridge', 0.1))
        ridge_f = float(ridge.detach()) if torch.is_tensor(ridge) else float(ridge)
        archive = getattr(model, '_causal_archive', None)
        arch_changes = 0 if archive is None else int(archive.db.total_changes)
        key = (arch_changes, tensor_key(self.condition), tensor_key(self.valid), tensor_key(self.version),
               tensor_key(self.support_episode_ids) if hasattr(self, 'support_episode_ids') else None,
               tuple(tensor_key(p) for p in model.encoder.parameters()),
               tensor_key(basis.log_relevance), tensor_key(basis.scale),
               tensor_key(model.long_predictor.weight if hasattr(model.long_predictor, 'weight') else enc_cond),
               tensor_key(model.mother_from_boundary.weight if hasattr(model.mother_from_boundary, 'weight') else enc_cond),
               ridge_f, revision_of(model))
        cache = getattr(self, '_subspace_address_cache', None)
        cached = None if (cache is None or torch.is_grad_enabled()) else cache.get(key)
        if cached is not None:
            p_mul_k, p_sq = cached
        else:
            d = enc_cond.shape[-1]
            p_mat = w_rel.unsqueeze(0).repeat(self.capacity, 1)
            for j in range(self.capacity):
                support_count = (int((self.support_episode_ids[j] > 0).sum())
                                 if hasattr(self, 'support_episode_ids') else int(self.valid[j].sum()))
                if int(self.identity[j]) <= 0 or support_count < 4:
                    continue
                if hasattr(self, 'program_owner') and int(self.program_owner[j]) != int(self.identity[j]):
                    continue
                st = self.preview_state(j) if hasattr(self, 'preview_state') else self.state(j)
                ox, oy, _, _ = dataset(model, st)
                if len(ox) < 4:
                    continue
                n_obs = len(ox)
                gram = ox @ ox.T + ridge_f * torch.eye(n_obs, device=ox.device, dtype=ox.dtype)
                coeff = torch.linalg.solve(gram, oy)
                w_j = ox.T @ coeff
                if not bool((oy - ox @ w_j).square().sum() < oy.square().sum()):
                    continue
                g_sq = w_j[:d].square().sum(-1)
                if w_j.shape[0] >= 3 * d:
                    g_sq = g_sq + w_j[2 * d:3 * d].square().sum(-1)
                if float(g_sq.sum()) > float(eps) * d:
                    g = (g_sq + eps).sqrt()
                    p_mat[j] = w_rel * (g / g.mean().clamp_min(eps))
            norm_sub_keys = F.normalize(enc_cond * p_mat, dim=-1)
            p_mul_k = p_mat * norm_sub_keys
            p_sq = p_mat.square()
            if not torch.is_grad_enabled():
                self._subspace_address_cache = {key: (p_mul_k, p_sq)}
        denom = (enc_q.square() @ p_sq.T).clamp_min(eps).sqrt()
        sub_cos = (enc_q @ p_mul_k.T) / denom
        return torch.maximum(global_cos, sub_cos)

    def _use_subspace_addressing(self, model):
        return (revision_of(model) >= Revision.OPERATOR_GEOMETRY and
                hasattr(model, 'relation_basis') and getattr(model.relation_basis, 'schema', 1) >= 2 and
                hasattr(model.relation_basis, 'log_relevance') and hasattr(model.encoder, 'parameters'))

    def binding_address(self, model, source):
        from scripts.ib_local.preview_runtime import read, tensor_key
        live = self.identity > 0
        if hasattr(self, 'applicable'):
            live = live & self.applicable(source)
        if self._use_subspace_addressing(model):
            score = self._raw_address_scores(model, source)[0]
        else:
            keys = read(model, 'preview_relation_keys',
                (tensor_key(self.condition), tuple(tensor_key(p) for p in model.encoder.parameters())),
                lambda: F.normalize(model.encoder(self.condition), dim=-1), anchors=(self,))
            score = (F.normalize(model.encoder(source), dim=-1) @ keys.T)[0]
        score = score.masked_fill(~live, -2)
        value, index = score.max(0)
        return bool(live.any()) and float(value.detach()) >= model.memory.threshold, int(index), value

    def binding_address_batch(self, model, sources):
        from scripts.ib_local.preview_runtime import read, tensor_key
        live = (self.identity > 0)[None]
        if hasattr(self, 'applicable_batch'):
            live = live & self.applicable_batch(sources)
        elif hasattr(self, 'applicable'):
            live = torch.stack([live[0] & self.applicable(sources[i:i+1]) for i in range(len(sources))])
        else:
            live = live.expand(len(sources), -1)
        if self._use_subspace_addressing(model):
            scores = self._raw_address_scores(model, sources)
        else:
            keys = read(model, 'preview_relation_keys',
                (tensor_key(self.condition), tuple(tensor_key(p) for p in model.encoder.parameters())),
                lambda: F.normalize(model.encoder(self.condition), dim=-1), anchors=(self,))
            scores = F.normalize(model.encoder(sources), dim=-1) @ keys.T
        scores = scores.masked_fill(~live, -2)
        values, indices = scores.max(-1)
        any_live = live.any(-1)
        matched_t = any_live & (values >= model.memory.threshold)
        matched_list = matched_t.cpu().tolist()
        idx_list = indices.cpu().tolist()
        return [(bool(m), int(i), values[k]) for k, (m, i) in enumerate(zip(matched_list, idx_list))]

    @torch.no_grad()
    def bind(self, model, source):
        m, enc = model.memory, model.encoder
        matched, i, _ = self.binding_address(model, source)
        if not matched:
            free = torch.nonzero(self.identity == 0).flatten()
            if hasattr(self, 'applicable'):
                archive = getattr(model, '_causal_archive', None)
                protected = getattr(self, '_protected_identities', set())
                if archive is not None:
                    protected = protected | archive._protected()[1]
                candidates = [j for j in range(self.capacity) if int(self.identity[j]) not in protected]
                if not len(free) and not candidates:
                    raise RuntimeError('all relation slots are pinned by unfinished causal events')
                i = int(free[0]) if len(free) else min(candidates, key=lambda j: int(self.last_use[j]))
                if archive is not None and int(self.identity[i]) > 0:
                    archive.sync()
            else:
                i = int(free[0]) if len(free) else int(self.last_use.argmin())
            if int(self.next_identity) == torch.iinfo(torch.long).max:
                raise OverflowError('relation identity exhausted')
            self.condition[i].copy_(source[0])
            self.identity[i] = self.next_identity
            self.next_identity.add_(1); self.generation[i].add_(1); self.version[i] = 0
            # Existing real evidence supplies the initial mechanism. Selection
            # supplies applicability, not competing-hypothesis probabilities.
            eligible = m.occupied & (m.count == 1) & m.mother_valid & (m.mother_stamp == m.last_write)
            read = m.read_encoded(enc(source), enc, eligible=eligible, topk=self.evidence_budget)
            slots = read.slots[0]
            self.slots[i].copy_(slots); self.stamps[i].copy_(m.last_write[slots])
            self.valid[i].copy_(eligible[slots])
            if hasattr(self,'support_episode_ids'):
                archive=model._causal_archive
                identities=[archive.hot[str(int(slot))]['id'] for slot in slots if bool(eligible[slot])]
                from scripts.ib_local.relation_evidence import install_episode_ids
                install_episode_ids(self,model,i,identities)
        self.last_use[i] = m.clock
        self.valid[i] &= m.occupied[self.slots[i]] & (m.count[self.slots[i]] == 1)
        self.valid[i] &= (m.last_write[self.slots[i]] == self.stamps[i])
        self.valid[i] &= m.mother_valid[self.slots[i]] & (m.mother_stamp[self.slots[i]] == self.stamps[i])
        state = self.state(i)
        state = replace(state, release=release_choice(model, state))
        if getattr(model,'joint_relation_update_schema',None)==1:
            from scripts.ib_local.joint_relation_update import relation_variables
            state = relation_variables(model,state)
        return state

    def state(self, index):
        return RelationState(int(self.identity[index]), int(self.generation[index]),
            int(self.version[index]), index, self.slots[index].clone(),
            self.stamps[index].clone(), self.valid[index].clone(),
            shared_transition_revision=getattr(self, 'shared_transition_revision', 0))

    @torch.no_grad()
    def commit(self, model, state, evidence):
        if not evidence.observed or evidence.encoded:
            raise ValueError('imagined/encoded outcomes cannot become world facts')
        i, m = state.index, model.memory
        if (int(self.identity[i]) != state.identity or int(self.generation[i]) != state.generation
                or int(self.version[i]) != state.version):
            return False
        s = evidence.slot
        if (s < 0 or not bool(m.occupied[s]) or int(m.count[s]) != 1 or
                int(m.last_write[s]) != evidence.stamp or not bool(m.mother_valid[s]) or
                int(m.mother_stamp[s]) != evidence.stamp):
            return False
        valid = state.valid & m.occupied[state.slots] & (m.count[state.slots] == 1)
        valid &= m.last_write[state.slots] == state.stamps
        duplicate = valid & (self.slots[i] == s) & (self.stamps[i] == evidence.stamp)
        if not bool(duplicate.any()):
            # Real commit and imaginary revision use precisely the same
            # fixed-budget U, including which old evidence is released.
            valid = revise(replace(state, valid=valid), evidence).valid
            free = torch.nonzero(~valid).flatten()
            j = int(free[0])
            self.slots[i,j] = s; self.stamps[i,j] = evidence.stamp; valid[j] = True
        self.valid[i].copy_(valid)
        self.version[i].add_(1)
        self.last_use[i] = m.clock
        return True


def real_evidence(model, state, kind, exclude=-1):
    m = model.memory
    valid = state.valid & m.occupied[state.slots] & (m.count[state.slots] == 1)
    valid &= (m.last_write[state.slots] == state.stamps) & (state.slots != exclude)
    valid &= m.mother_valid[state.slots] & (m.mother_stamp[state.slots] == state.stamps)
    if kind == Port.DECISION:
        valid &= m.internal_valid[state.slots] & (m.internal_stamp[state.slots] == state.stamps)
    elif not is_response_port(kind):
        raise ValueError('unknown outcome port')
    return state.slots[valid]


@torch.no_grad()
def release_choice(model, state):
    """D-optimal release on actual bound condition/action/outcome distinctions.

    The least-leverage old observation contributes the least log determinant
    of supported role geometry. Age alone does not decide retention. The
    choice is frozen in the execution receipt, so real/shadow U agree.
    """
    from scripts.ib_local.preview_runtime import read, tensor_key
    if not bool(state.valid.all()):
        return -1
    m, enc = model.memory, model.encoder
    def _compute():
        x = relation_features(model, enc(m.source[state.slots]), enc(m.action[state.slots]),
                          enc(m.mother_next[state.slots]))
        x_cpu = x.detach().cpu()
        gram = x_cpu @ x_cpu.T
        from scripts.ib_local.learnable_precision_scales import effective_ridge
        precision = effective_ridge(model, getattr(model, 'causal_relation_ridge', .1))
        prec_f = getattr(precision, '_cached_float', None) if torch.is_tensor(precision) else float(precision)
        if prec_f is None:
            prec_f = float(precision.detach())
        eye = torch.eye(len(x_cpu), dtype=x_cpu.dtype)
        hat = gram @ torch.linalg.solve(gram + prec_f * eye, eye)
        return int(hat.diag().argmin())
    key = (tensor_key(state.slots), tensor_key(state.valid),
           tensor_key(m.source), tensor_key(m.action), tensor_key(m.mother_next))
    return read(model, 'preview_release_choice', key, _compute, anchors=(m, state.slots, state.valid))


def shared_response_transition(model, source, action, response):
    """Shared continuation of a response innovation in the original latent roles.

    F is the existing long predictor. An expected response changes nothing in
    its own prior; actual differences are transported by F with the SAME
    relative action. Both the query and every real support use this function.
    """
    if (source.ndim != 2 or action.shape != source.shape or response.ndim != 2
            or response.shape[-1] != source.shape[-1]
            or response.shape[0] not in (1, source.shape[0])):
        raise ValueError('matched latent source, action and response rows required')
    # A genuinely known response may condition a batch of alternative actions,
    # as in the original mechanism. This broadcasts no missing observation.
    response = response.expand_as(source)
    from scripts.ib_local.navigation_internal_rollout import next_boundary_encoded
    direct = next_boundary_encoded(model, source, action)
    expected = direct + model.mother_from_boundary(direct)
    delta = action-source
    anchors = torch.cat((response, expected), 0)
    actions = torch.cat((response+delta, expected+delta), 0)
    continued = next_boundary_encoded(model, anchors, actions)
    actual, predicted = continued.chunk(2, dim=0)
    return direct + (actual-predicted)


def _bound_evidence_design(model, facts, kind, transport, legacy, *, transition_revision=0, return_base=False):
    """Same ordered facts, batched shared encoders/operators, no cached graph."""
    if not torch.is_grad_enabled():
        from scripts.ib_local.preview_runtime import _scope, tensor_key
        active = _scope.get()
        if active is not None and active[0] is model:
            cache = active[1]
            arch = getattr(model, '_causal_archive', None)
            key = ('bound_evidence_design', kind, transport, legacy, transition_revision, return_base,
                   revision_of(model), 0 if arch is None else int(arch.db.total_changes),
                   _modulated_basis_active(model, True if transport else None, legacy),
                   tuple((tensor_key(e.source), tensor_key(e.action), tensor_key(e.outcome),
                          e.encoded, None if not transport else tensor_key(e.mother)) for e in facts))
            entry = cache.get(key)
            if entry is not None:
                return entry[0]
            res = _bound_evidence_design_compute(model, facts, kind, transport, legacy, transition_revision=transition_revision, return_base=return_base)
            cache[key] = (res, tuple(facts))
            return res
    return _bound_evidence_design_compute(model, facts, kind, transport, legacy, transition_revision=transition_revision, return_base=return_base)


def transition_prior(model, source, action, *, kind=Port.DECISION, momentum=None):
    """One continuous operator for the current body chart, including response transport."""
    latent = model.long_predictor(torch.cat((source, action), dim=-1))
    if momentum is not None:
        latent = latent + model.momentum_to_boundary(momentum)
    return latent + model.mother_from_boundary(latent) if is_response_port(kind) else latent


def response_prior(model, source, action, *, momentum=None, legacy=False, premise=None, effects=False):
    """Forward consequence, shared by inquiry, fitted evidence and real revision."""
    prior = transition_prior(model, source, action, kind=Port.RESPONSE, momentum=momentum)
    archive = getattr(model, '_causal_archive', None)
    if (legacy or archive is None or not len(source) or
            max(revision_of(model), inherited_model_revision(model)) < Revision.GENERATIVE_DISCOVERY):
        return prior, None
    if effects:
        from scripts.ib_local.relation_discovery import evaluate_discovered
        effect = evaluate_discovered(model, archive, source, action, premise=premise)
        return prior + effect["shift"], effect
    from scripts.ib_local.relation_discovery import predict_discovered
    return prior + predict_discovered(model, archive, source, action), None


def _bound_evidence_design_compute(model, facts, kind, transport, legacy, *, transition_revision=0, return_base=False):
    enc = model.encoder
    es = enc(torch.cat([e.source for e in facts]))
    ea = enc(torch.cat([e.action for e in facts]))

    def outcomes(name):
        raw = [getattr(e, name) for e in facts if not e.encoded]
        converted = [] if not raw else list(enc(torch.cat(raw)).split([len(v) for v in raw]))
        cursor, pieces = 0, []
        for e in facts:
            if e.encoded:
                pieces.append(getattr(e, name))
            else:
                pieces.append(converted[cursor]); cursor += 1
        return torch.cat(pieces)

    ey = outcomes('outcome')
    if transport:
        em = outcomes('mother')
        base = shared_response_transition(model, es, ea, em) if transition_revision else em
        result = (relation_features(model, es, ea, em, legacy=legacy), ey-base)
        return (*result, base) if return_base else result
    ex = relation_features(model, es, ea, legacy=legacy)
    prior = (response_prior(model, es, ea, legacy=legacy)[0] if is_response_port(kind)
             else transition_prior(model, es, ea))
    result = (ex, ey-prior)
    return (*result, prior) if return_base else result


class _LazyCarrierDict(dict):
    """Result dict that materializes raw x/y/coefficient only if a caller asks for them."""

    def __init__(self, initial: dict[str, Any], *, lazy_xy_fn=None):
        super().__init__(initial)
        self._lazy_xy_fn = lazy_xy_fn

    def _ensure_xy(self) -> None:
        fn = self._lazy_xy_fn
        if fn is not None:
            self._lazy_xy_fn = None
            super().update(fn())

    def __getitem__(self, key: Any) -> Any:
        if key in ('x', 'y', 'coefficient') and not super().__contains__(key) and self._lazy_xy_fn is not None:
            self._ensure_xy()
        return super().__getitem__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        if key in ('x', 'y', 'coefficient') and not super().__contains__(key) and self._lazy_xy_fn is not None:
            self._ensure_xy()
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        if key in ('x', 'y', 'coefficient') and self._lazy_xy_fn is not None:
            return True
        return super().__contains__(key)


def persist_relation_carrier(archive, carrier, *, obj_id: str) -> int | None:
    """Persist a compressed primal carrier in schema-4 SQLite without duplicating matrices."""
    if archive is None or getattr(carrier, 'mode', None) != 'primal':
        return None
    from scripts.ib_local.lifecore_carriers import wrap_carrier_closure
    from scripts.ib_local.lifecore_change import (
        _archive_is_writable,
        canonical_lifecore,
        commit_lifecore_change,
        get_lifecore_store,
        persist_lifecore_object,
    )
    from scripts.ib_local.lifecore_exec import EditSpec, LifecycleState

    if not _archive_is_writable(archive):
        return None
    store = get_lifecore_store(archive)
    if store is None:
        return None
    existing = store.records.get(obj_id)
    meta = carrier.summary_metadata()
    if existing is None:
        cl = wrap_carrier_closure(carrier, obj_id=obj_id, version=1)
        obj = store.register(
            obj_id,
            cl,
            lifecycle=LifecycleState(
                support_state='supported',
                call_worth='callable',
                residency='warm',
            ),
            version=1,
            metadata=meta,
        )
        if canonical_lifecore(archive):
            persist_lifecore_object(archive, obj)
        return obj.version
    cl_new = wrap_carrier_closure(carrier, obj_id=obj_id, version=existing.version + 1)
    spec = EditSpec(
        target_id=obj_id,
        source_version=existing.version,
        edit_kind='replace_body',
        payload={'body': cl_new.body.to_dict(), 'captured_env': cl_new.captured_env},
    )
    commit_lifecore_change(archive, store, spec, outcome_info=meta)
    return store.records[obj_id].version


def mechanism(model, state, source, action, *, kind=Port.MOTHER, mother=None,
              ridge=.1, momentum=None, exclude=-1, exclude_fact='', legacy=False):
    """Execute a role-bound body mechanism from its real and shadow evidence."""
    from scripts.ib_local.learnable_precision_scales import effective_ridge
    ridge = effective_ridge(model, ridge)
    enc, m = model.encoder, model.memory
    canonical=getattr(model,'joint_relation_update_revision',1)>=3
    linked = getattr(model,'joint_relation_update_schema',None)==1 and bool(state.variable_uses)
    slots = (real_evidence(model, state, kind, exclude=exclude) if not canonical and state.binding is None and not linked
             else torch.empty(0, device=m.source.device, dtype=torch.long))
    s, a = enc(source), enc(action)
    transport = mother is not None
    if transport and kind != Port.DECISION:
        raise ValueError('only mother-to-decision transport consumes a mother port')
    effect = None
    if transport:
        query = relation_features(model, s, a, mother, legacy=legacy)
        base = (shared_response_transition(model, s, a, mother)
                if getattr(state, 'shared_transition_revision', 0) else mother)
    else:
        query = relation_features(model, s, a, legacy=legacy)
        if is_response_port(kind):
            base, effect = response_prior(model, s, a, momentum=momentum, legacy=legacy,
                                          premise=state.binding, effects=True)
        else:
            base = transition_prior(model, s, a, momentum=momentum)
    if canonical:
        # Canonical evidence is supplied by identified constraints below.
        # Its legacy hot-slot prefix is exactly empty; avoid running shared
        # neural operators on zero rows before concatenating the real facts.
        x = query[:0]
        y = base[:0]
    else:
        old_s, old_a = enc(m.source[slots]), enc(m.action[slots])
        if transport:
            old_mother = enc(m.mother_next[slots])
            x = relation_features(model, old_s, old_a, old_mother, legacy=legacy)
            old_base = (shared_response_transition(model, old_s, old_a, old_mother)
                        if getattr(state, 'shared_transition_revision', 0) else old_mother)
            y = enc(m.internal_next[slots]) - old_base
        else:
            x = relation_features(model, old_s, old_a, legacy=legacy)
            old_base = transition_prior(model, old_s, old_a, kind=kind)
            target = m.mother_next[slots] if is_response_port(kind) else m.internal_next[slots]
            y = enc(target) - old_base
    if canonical:
        from scripts.ib_local.relation_evidence import mechanism_evidence
        facts=mechanism_evidence(model,state,kind,exclude=exclude,exclude_fact=exclude_fact)
    else:facts=state.constraints+state.extra
    accepted = []
    for evidence in facts:
        if evidence.kind != kind or (transport and evidence.mother is None):
            continue
        if canonical:
            from scripts.ib_local.relation_evidence import excludes_evidence
            if excludes_evidence(model,evidence,exclude=exclude,exclude_fact=exclude_fact):continue
        else:
            if exclude_fact and (evidence.fact_id in exclude_fact if isinstance(exclude_fact, frozenset) else evidence.fact_id == exclude_fact):continue
            if exclude >= 0 and evidence.slot == exclude:continue
        accepted.append(evidence)
    direct_count = len(accepted)
    if kind == Port.MOTHER and getattr(state, 'inherited', ()):
        from scripts.ib_local.relation_evidence import excludes_evidence
        direct_ids = {e.fact_id for e in accepted}
        accepted.extend(e for e in state.inherited if e.fact_id not in direct_ids
                        and not excludes_evidence(model,e,exclude=exclude,exclude_fact=exclude_fact))
    mech_cache = None
    mech_key = None
    if (canonical and not torch.is_grad_enabled() and not transport and kind == Port.DECISION):
        from scripts.ib_local.preview_runtime import _scope, tensor_key
        active = _scope.get()
        if active is not None and active[0] is model:
            mech_cache = active[1]
            r_id = getattr(ridge, '_cached_float', None) if torch.is_tensor(ridge) else ridge
            mech_key = ('preview_direct_mechanism', legacy, getattr(state, 'shared_transition_revision', 0),
                        _modulated_basis_active(model, None, legacy),
                        tuple((tensor_key(e.source), tensor_key(e.action), tensor_key(e.outcome), e.encoded)
                              for e in accepted),
                        tensor_key(source), tensor_key(action),
                        None if momentum is None else tensor_key(momentum), r_id)
            cached_m = mech_cache.get(mech_key)
            if cached_m is not None:
                return cached_m[0]
    noise_prior = (model.relation_basis.noise(mother=is_response_port(kind), transport=transport)
                   if hasattr(model,'relation_basis') and not legacy else None)
    use_r2_carrier = False
    fact_ids: tuple[str, ...] = ()
    if canonical and accepted and not torch.is_grad_enabled():
        from scripts.ib_local.identity_preview import fact_identity
        fact_ids = tuple(fact_identity(e) for e in accepted)
        if len(set(fact_ids)) == len(fact_ids):
            use_r2_carrier = True

    if use_r2_carrier:
        from scripts.ib_local.lifecore_carriers import (
            CarrierContract,
            CausalCarrierState,
            can_substitute,
            coord_signature,
            wrap_carrier_closure,
        )
        carriers = getattr(model, '_r2_carriers', None)
        if carriers is None:
            carriers = {}
            object.__setattr__(model, '_r2_carriers', carriers)
        cstats = getattr(model, '_r2_carrier_stats', None)
        if cstats is None:
            cstats = dict(
                hits=0, incremental_adds=0, incremental_downdates=0,
                rebuilds=0, coord_invalidations=0, fallback_unstable=0,
            )
            object.__setattr__(model, '_r2_carrier_stats', cstats)

        trans_rev = getattr(state, 'shared_transition_revision', 0)
        mod_sig = _modulated_basis_active(model, True if transport else None, legacy)
        mods = [
            model.encoder,
            getattr(model, 'relation_basis', None),
            getattr(model, 'long_predictor', None),
            getattr(model, 'mother_from_boundary', None),
        ]
        coord_key, coord_ver = coord_signature(mods, extra=(legacy, kind.value, bool(transport), trans_rev, mod_sig))
        base_key = (int(getattr(state, 'identity', -1)), kind.value, bool(transport), bool(legacy), int(trans_rev))
        target_contract = CarrierContract(
            coord_version=coord_ver,
            input_space='relation_features',
            obs_kind=f"{kind.value}:{'transport' if transport else 'direct'}",
            horizon=1,
            requires_grad=False,
            carrier_kind='sufficient_primal',
        )
        obs_tmpl = None
        if getattr(model, 'identity_preview_revision', 0) >= 1 and hasattr(model, 'causal_relations'):
            obs_tmpl = getattr(model.causal_relations, 'observation_directions', None)
        ridge_f = float(getattr(ridge, '_cached_float', None) if torch.is_tensor(ridge) else ridge) if (not torch.is_tensor(ridge) or getattr(ridge, '_cached_float', None) is not None) else float(ridge.detach())
        is_excluded = bool(exclude_fact) or int(exclude) >= 0

        entry = carriers.get(base_key)
        use_carrier = None
        row_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if entry is not None:
            ok_sub, _ = can_substitute(entry['carrier'].contract, target_contract)
            if ok_sub and entry['coord_key'] == coord_key:
                old_carrier: CausalCarrierState = entry['carrier']
                old_ids = old_carrier.fact_ids
                old_set = set(old_ids)
                new_set = set(fact_ids)
                added_pairs = [(e, fid) for e, fid in zip(accepted, fact_ids) if fid not in old_set]
                removed_ids = tuple(fid for fid in old_ids if fid not in new_set)
                row_cache = dict(entry['row_cache'])
                if not added_pairs and not removed_ids:
                    use_carrier = old_carrier
                    cstats['hits'] += 1
                else:
                    can_inc = (
                        bool(old_ids)
                        and (len(added_pairs) + len(removed_ids)) <= max(4, len(old_ids) // 2)
                        and len(added_pairs) < len(accepted)
                        and all(fid in row_cache for fid in removed_ids)
                    )
                    if can_inc:
                        ax = ay = rx = ry = None
                        added_ids = tuple(fid for _, fid in added_pairs)
                        if added_pairs:
                            ax_t, ay_t = _bound_evidence_design(
                                model, [e for e, _ in added_pairs], kind, transport, legacy,
                                transition_revision=trans_rev,
                            )
                            ax = ax_t.detach().double()
                            ay = ay_t.detach().double()
                            for i, fid in enumerate(added_ids):
                                row_cache[fid] = (ax[i].clone(), ay[i].clone())
                        if removed_ids:
                            rx = torch.stack([row_cache[fid][0] for fid in removed_ids], dim=0)
                            ry = torch.stack([row_cache[fid][1] for fid in removed_ids], dim=0)
                        nxt = old_carrier.advance(
                            add_ids=added_ids,
                            add_x=ax,
                            add_y=ay,
                            remove_ids=removed_ids,
                            remove_x=rx,
                            remove_y=ry,
                            ridge_check=ridge_f,
                            obs_template=obs_tmpl,
                        )
                        if nxt is not None:
                            use_carrier = nxt
                            if added_pairs and not is_excluded:
                                cstats['incremental_adds'] += 1
                            else:
                                cstats['incremental_downdates'] += 1
                            if not is_excluded:
                                entry['carrier'] = nxt
                                for fid in removed_ids:
                                    row_cache.pop(fid, None)
                                entry['row_cache'] = row_cache
                        else:
                            cstats['fallback_unstable'] += 1
            elif entry['coord_key'] != coord_key:
                cstats['coord_invalidations'] += 1

        if use_carrier is None:
            ex, residual = _bound_evidence_design(
                model, accepted, kind, transport, legacy, transition_revision=trans_rev,
            )
            use_carrier = CausalCarrierState.from_evidence(
                ex, residual, fact_ids, target_contract, obs_template=obs_tmpl,
            )
            row_cache = {fid: (ex[i].detach().double().clone(), residual[i].detach().double().clone()) for i, fid in enumerate(fact_ids)}
            cstats['rebuilds'] += 1
            if not is_excluded:
                if base_key not in carriers and len(carriers) >= 64:
                    carriers.pop(next(iter(carriers)))
                carriers[base_key] = dict(carrier=use_carrier, coord_key=coord_key, row_cache=row_cache)

        if obs_tmpl is not None and use_carrier.mode == 'primal' and (
            use_carrier.e_noise is None or use_carrier.e_noise.shape[0] != obs_tmpl.shape[0]
        ):
            use_carrier = use_carrier.ensure_e_noise(obs_tmpl, row_lookup={fid: rc[0] for fid, rc in row_cache.items()})

        ro = use_carrier.readout(query, ridge, noise_prior=noise_prior, dtype=query.dtype, device=query.device)
        if use_carrier.mode == 'primal':
            _snap_ids = fact_ids
            _snap_rows = {fid: row_cache[fid] for fid in fact_ids if fid in row_cache}
            _snap_model = model
            _snap_acc = tuple(accepted)
            _snap_ridge = ridge
            _snap_q = query

            def _lazy_xy():
                if len(_snap_rows) == len(_snap_ids):
                    xm = torch.stack([_snap_rows[fid][0] for fid in _snap_ids], dim=0).to(device=_snap_q.device, dtype=_snap_q.dtype)
                    ym = torch.stack([_snap_rows[fid][1] for fid in _snap_ids], dim=0).to(device=_snap_q.device, dtype=_snap_q.dtype)
                else:
                    xm, ym = _bound_evidence_design(
                        _snap_model, _snap_acc, kind, transport, legacy, transition_revision=trans_rev,
                    )
                beta = ro.get('primal_beta')
                if beta is not None:
                    r_val = float(getattr(_snap_ridge, '_cached_float', None) if torch.is_tensor(_snap_ridge) else _snap_ridge) if (not torch.is_tensor(_snap_ridge) or getattr(_snap_ridge, '_cached_float', None) is not None) else float(_snap_ridge.detach())
                    coeff = (ym - xm @ beta) / r_val
                else:
                    coeff = ym.new_zeros(ym.shape)
                return dict(x=xm, y=ym, coefficient=coeff)

            result = _LazyCarrierDict(ro, lazy_xy_fn=_lazy_xy)
        else:
            result = _LazyCarrierDict(ro)
        result['carrier_contract'] = use_carrier.contract.to_dict()
        result['carrier_mode'] = use_carrier.mode
        result['carrier_closure'] = wrap_carrier_closure(
            use_carrier,
            obj_id=f"lifecore:carrier:rel:{getattr(state, 'identity', -1)}:{kind.value}:{int(bool(transport))}",
        )
    else:
        if accepted:
            ex, residual = _bound_evidence_design(model, accepted, kind, transport, legacy,
                transition_revision=getattr(state, 'shared_transition_revision', 0))
            x, y = (ex, residual) if canonical else (torch.cat((x, ex)), torch.cat((y, residual)))
        if (canonical and accepted and len(x) <= x.shape[1] and not torch.is_grad_enabled()
                and revision_of(model) >= Revision.OPERATOR_GEOMETRY):
            from scripts.ib_local.preview_runtime import _scope, tensor_key
            scope = _scope.get()
        else:
            scope = None
        if scope is not None and scope[0] is model:
            # The immutable preview owns the encoded evidence. Reuse its factor and
            # residual fit while reading each new action at its own query position.
            arch_fit = getattr(model, '_causal_archive', None)
            key = ('relation_fit', tensor_key(x), tensor_key(y),
                   tensor_key(ridge) if torch.is_tensor(ridge) else ridge,
                   legacy, is_response_port(kind), transport,
                   revision_of(model), 0 if arch_fit is None else int(arch_fit.db.total_changes),
                   _modulated_basis_active(model, True if transport else None, legacy))
            entry = scope[1].get(key)
            if entry is None:
                result = posterior(x, y, query, ridge, noise_prior=noise_prior)
                scope[1][key] = (dict(result), ridge)
            else:
                fit = entry[0]
                cross = query @ x.T
                proj = torch.linalg.lu_solve(*fit['factor'], cross.T)
                leverage = ((query.square().sum(-1) - (cross * proj.T).sum(-1))/ridge).clamp_min(0)
                result = dict(fit, mean=cross @ fit['coefficient'], leverage=leverage,
                              scale2=(1 + leverage[:, None]) * fit['noise'])
        else:
            result = posterior(x, y, query, ridge, noise_prior=noise_prior)
    result['mean'] = base + result['mean']
    if effect is not None:
        result['scale2'] = result['scale2'] + effect['variance'].to(result['scale2'])
        result['open_mass'] = effect['open_mass'].to(result['mean'])
        result['open_premises'] = effect['premises']
    result.update(base=base, query=query, slots=slots, bound_evidence=direct_count,
                  basis_schema=(0 if legacy or not hasattr(model,'relation_basis') else
                                getattr(model.relation_basis, 'schema', 1)))
    if canonical and getattr(model, 'identity_preview_revision', 0) >= 1:
        from scripts.ib_local.identity_preview import fact_identity
        assert len(slots) == 0 and (use_r2_carrier or len(accepted) == len(x))
        result['fact_identities'] = tuple(fact_identity(e) for e in accepted)
    if mech_cache is not None and mech_key is not None:
        mech_cache[mech_key] = (result, (source, action, momentum, tuple(accepted)))
    return result


def _compose_fixed(model, state, source, action, *, ridge, reward_valid, momentum=None,
            mother=None, skip_value=False, skip_mother=False, response_read=None, graph_closure=None):
    """Mother effect -> actual ambient transport -> next action/value via persistent ClosureVal."""
    from scripts.ib_local.navigation_internal_rollout import continuation

    supplied = skip_mother and mother is not None
    cl, calls, ports, lc_store = canonical_response_graph_closure(
        model, state, skip_value=skip_value, skip_mother=supplied, open_response=False,
    )
    if graph_closure is not None:
        cl = graph_closure
    condition, act, unknown, _, gain = ports

    def predict_mother(s, a):
        d = response_read
        if d is None:
            d = mechanism(model, state, s.tensor, a.tensor, kind=Port.MOTHER, ridge=ridge, momentum=momentum)
        return PortValue(d['mean'], d)

    def transport(s, a, m):
        d = mechanism(model, state, s.tensor, a.tensor, kind=Port.DECISION, mother=m.tensor, ridge=ridge)
        return PortValue(d['mean'], d)

    def direct_prediction(s, a):
        d = mechanism(model, state, s.tensor, a.tensor, kind=Port.DECISION, ridge=ridge, momentum=momentum)
        return PortValue(d['mean'], d)

    def value_prediction(z):
        value, packet = continuation(model, z.tensor, reward_valid=reward_valid)
        return PortValue(value, packet)

    bindings = {condition: PortValue(source, {}), act: PortValue(action, {})}
    if mother is not None:
        bindings[unknown] = PortValue(mother, {'source': 'bound observation or imagined response'})
    values, trace = execute(
        calls,
        bindings,
        {
            MOTHER.name: predict_mother,
            TRANSPORT.name: transport,
            TRANSITION.name: direct_prediction,
            VALUE.name: value_prediction,
        },
        graph_closure=cl,
        store=lc_store,
    )
    response, decision, direct = (trace[i][1].metadata for i in range(3))
    if supplied:
        response = None
    if skip_value:
        value, packet = None, None
    else:
        value, packet = values[gain].tensor, values[gain].metadata
    return dict(
        mother=response,
        decision=decision,
        direct_decision=direct,
        overlap_residual=decision['mean'] - direct['mean'],
        value=value,
        continuation=packet,
        graph_closure_ref=cl.obj_id,
    )


def open_compose(model, state, source, action, *, ridge, reward_valid, momentum=None):
    """Build a shared open ContinuationVal waiting for one response sample to revise and continue."""
    from scripts.ib_local.lifecore_exec import Bind, OutcomeStatus, Primitive, PrimitiveRegistry, Var, eval_term

    term = Bind(
        Var("_hyp_reply", port=Port.RESPONSE.value),
        "_y",
        Primitive("_compose_hypothetical_branch", (Var("_y"),)),
        bind_mode="monadic",
        port=Port.DECISION.value,
    )

    def _run_branch(y_val):
        evidence = Evidence(source, action, y_val, Port.MOTHER, observed=False, encoded=True)
        updated = revise(state, evidence, model=model)
        path = compose(
            model,
            updated,
            source,
            action,
            ridge=ridge,
            reward_valid=reward_valid,
            momentum=momentum,
            mother=(y_val if state.program_weights is not None else None),
            skip_mother=(state.program_weights is not None),
        )
        return dict(updated=updated, path=path)

    reg = PrimitiveRegistry()
    reg.register("_compose_hypothetical_branch", _run_branch)
    res = eval_term(term, {}, primitives=reg)
    if res.status != OutcomeStatus.OPEN_PREMISE or res.continuation is None:
        raise RuntimeError(f"open_compose failed to construct open continuation: {res.status}")
    return res.continuation, reg


def compose(model, state, source, action, *, ridge, reward_valid, momentum=None, mother=None,
            skip_mother=False, response_read=None):
    engine=getattr(model,'_epistemic_value_engine',None)
    carries_momentum=getattr(engine,'epistemic_value_schema',0)>=2
    if carries_momentum and momentum is None:
        from scripts.ib_local.navigation_momentum_wood import decision_momentum_read
        momentum=decision_momentum_read(model,engine.bfss_momenta,source)
    skip_val = state.program_weights is not None
    path = _compose_fixed(model, state, source, action, ridge=ridge,
        reward_valid=reward_valid, momentum=momentum, mother=mother,
        skip_value=skip_val, skip_mother=skip_mother, response_read=response_read)
    if state.program_weights is not None:
        from scripts.ib_local.generative_relations import execute_programs
        path = execute_programs(model, state, path, reward_valid=reward_valid)
    if carries_momentum:
        path['prediction_momentum']=momentum
    return path


@torch.no_grad()
def imagine(model, state, source, actions, *, ridge, reward_valid, momentum=None):
    """Functional U branches with read reuse scoped to this exact preview."""
    from scripts.ib_local.preview_runtime import preview_scope
    with preview_scope(model):
        return _imagine(model, state, source, actions, ridge=ridge,
                        reward_valid=reward_valid, momentum=momentum)


def _imagine(model, state, source, actions, *, ridge, reward_valid, momentum=None):
    """Execute the same graph after the same U under finite response hypotheses.

    The information quantity is conditional on the local residual model and
    quadrature. It is logged, not added as a hand-written question reward.
    """
    bank = model.causal_relations
    from scripts.ib_local.lifecore_exec import OutcomeStatus, resume

    current = compose(model, state, source, actions, ridge=ridge,
                      reward_valid=reward_valid, momentum=momentum)
    momentum = current.get('prediction_momentum', momentum)
    dist = current['mother']
    hypotheses, response_points, response_geometry = response_hypotheses(model, dist)
    h_count = hypotheses.shape[1]
    after, information, shifts = [], [], []
    epistemic = []
    successor_routes = []
    for b in range(len(source)):
        futures, kls, state_shifts = [], [], []
        epistemic_futures = []
        routes = []
        open_cont, branch_reg = open_compose(
            model,
            state,
            source[b:b+1],
            actions[b:b+1],
            ridge=ridge,
            reward_valid=reward_valid,
            momentum=(None if momentum is None else momentum[b:b+1]),
        )
        # One shared open ContinuationVal per candidate action, resumed per hypothesis without mutating live banks.
        for h in range(h_count):
            y = response_points[b:b+1, h]
            res = resume(open_cont, y, primitives=branch_reg, supply_mode="hypothetical")
            if res.status != OutcomeStatus.OK:
                raise RuntimeError(f"hypothetical continuation resume failed: {res.status}")
            updated = res.outcome['updated']
            path = res.outcome['path']
            futures.append(path['value'][0])
            if hasattr(model, '_epistemic_value_engine'):
                from scripts.ib_local.epistemic_value_reference import branch_value
                epistemic_futures.append(branch_value(model, updated, path['decision']['mean'],
                    momentum=None if momentum is None else momentum[b:b+1],
                    source=source[b:b+1], action=actions[b:b+1], mother=y,
                    decision_distribution=path['decision'])[0])
                if getattr(model._epistemic_value_engine, 'epistemic_value_schema', 0) >= 5:
                    from copy import deepcopy
                    routes.append(deepcopy(model._epistemic_value_engine.successor_distribution_last))
            state_shifts.append((path['decision']['mean'][0] - current['decision']['mean'][b]).norm())
            if response_geometry is None:
                posterior_log = hypothesis_evidence(hypotheses[b:b+1], dist['noise'], y)
            else:
                from scripts.ib_local.joint_response import evidence as response_evidence
                posterior_log = response_evidence(hypotheses[b:b+1], response_geometry, y)
            kls.append((posterior_log.exp() * (posterior_log + math.log(h_count))).sum())
        after.append(torch.stack(futures).mean())
        information.append(torch.stack(kls).mean())
        shifts.append(torch.stack(state_shifts).mean())
        if epistemic_futures:
            epistemic.append(torch.stack(epistemic_futures).mean())
        if routes:
            successor_routes.append(routes)
    after = torch.stack(after)
    # Exact coefficient information CONDITIONAL on a noise value in this
    # Gaussian residual model. Avoid the log(H) ceiling of a finite operator
    # quadrature being mistaken for the information of the full posterior.
    conditional_information = .5*dist['mean'].shape[-1]*torch.log1p(dist['leverage'])
    result = dict(path=current, hypotheses=hypotheses, expected_after_value=after,
                future_delta=after-current['value'], information=conditional_information,
                quadrature_information=torch.stack(information),
                shadow_state_shift=torch.stack(shifts))
    if epistemic:
        result['epistemic_after_value'] = torch.stack(epistemic)
    if successor_routes:result['successor_routes']=successor_routes
    return result


def transported_actions(condition, old_source, old_action):
    """Rebind archived action displacements to a fixed current condition."""
    return condition + old_action - old_source


def infer_role(model, state, *, open_role, condition, action, candidates=None,
               observed=None, ridge=.1):
    """Finite conditional inference on a common mechanism and typed role axes.

    Forward consequence queries and inverse condition/action queries use the
    same mechanism. Actual candidate production belongs to the existing body;
    this function cannot create actions or introduce an external goal.
    """
    if is_response_port(open_role):
        return mechanism(model, state, condition, action, kind=Port.MOTHER, ridge=ridge)
    if open_role not in (Port.ACTION, Port.CONDITION) or candidates is None or observed is None:
        raise ValueError('inverse binding requires typed candidates and an observed/desired outcome')
    source = candidates if open_role == Port.CONDITION else condition.expand_as(candidates)
    act = candidates if open_role == Port.ACTION else action.expand_as(candidates)
    distribution = mechanism(model, state, source, act, kind=Port.MOTHER, ridge=ridge)
    scores = log_score(distribution, observed.expand_as(distribution['mean']))
    return dict(distribution=distribution, scores=scores,
                log_weights=scores.log_softmax(0), candidates=candidates)
