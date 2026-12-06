"""Score the body's bounded U, including the evidence it actually releases.

Wood integrates over its existing response hypotheses. Metal substitutes the
observed source, action and response in the same U. Old queries stay held out
and both scores use one current encoder, preventing coordinate drift from
being paid as evidence utility.
"""
from dataclasses import replace

import torch

from scripts.ib_local.causal_relation_program import (
    Evidence, Port, log_score, mechanism, response_hypotheses, revise,
)
from scripts.ib_local.causal_use_transport import clone_fact
from scripts.ib_local.relation_evidence import mechanism_evidence
from scripts.ib_local.revision_rules import Revision, SUPPORTED_REVISIONS, revision_of


def score_scope(engine, state, facts):
    model = engine.model
    if len(facts) > 1 and getattr(model, 'joint_relation_update_revision', 1) >= 3:
        from scripts.ib_local.causal_relation_program import _bound_evidence_design
        from scripts.ib_local.generative_relations import leave_one_out_scores
        from scripts.ib_local.learnable_precision_scales import effective_ridge
        support = [e for e in mechanism_evidence(model, state, Port.MOTHER) if e.kind == Port.MOTHER]
        direct = {e.fact_id for e in support}
        support.extend(e for e in getattr(state, 'inherited', ()) if e.fact_id not in direct)
        by_id = {e.fact_id: i for i, e in enumerate(support)}
        if len(by_id) == len(support) and all(f.fact_id and f.fact_id in by_id and not f.encoded for f in facts):
            indices = [by_id[f.fact_id] for f in facts]
            x, y = _bound_evidence_design(model, support, Port.MOTHER, False, False)
            # A caller can hold an independent query snapshot with the same ID.
            heldout = None if all(support[i] is f for i, f in zip(indices, facts)) else (
                _bound_evidence_design(model, facts, Port.MOTHER, False, False))
            noise = model.relation_basis.noise(mother=True) if hasattr(model, 'relation_basis') else None
            return leave_one_out_scores(x, y, indices, effective_ridge(model, engine.relation_ridge),
                                       noise_prior=noise, heldout=heldout)
    values = []
    for fact in facts:
        d = mechanism(engine.model, state, fact.source, fact.action,
                      exclude_fact=fact.fact_id, ridge=engine.relation_ridge)
        values.append(log_score(d, engine.model.encoder(fact.outcome)).mean())
    return torch.stack(values) if values else engine.model.encoder.weight.new_empty(0)


def conditional_response_scores(model, distributions, targets, *, shared_base=False):
    """Actual response pairing, in total nats, with the current solve's scale frozen.

    Row i asks which of the bounded REAL responses belongs to condition i.
    Equal responses remain interchangeable; event identities are never labels.
    Per-row common offsets cancel exactly. Targets cannot learn to collapse
    in order to improve this conditional identification objective.
    """
    if not distributions:
        return targets.new_empty((0, len(targets)))
    from scripts.ib_local.joint_response import enabled, distribution as joint
    rows = []
    for d in distributions:
        frozen = joint(d) if enabled(model) else d
        scored = {k: (v.detach() if torch.is_tensor(v) else v)
                  for k, v in frozen.items() if k in ('mean', 'scale2', 'df', 'scale_matrix')}
        scored['mean'] = d['base'] if shared_base else d['mean']
        rows.append(log_score(scored, targets.detach()) * targets.shape[-1])
    return torch.stack(rows)


def _marginal_centered_scores(scores):
    """Cancel per-column marginal target density offsets (log p(y_j)) while preserving row-offset invariance."""
    if scores.ndim != 2 or scores.shape[0] < 2:
        return scores
    return scores - scores.mean(0, keepdim=True)


def _common_scale_distributions(distributions):
    """Align per-row predictive scale2 to the common cross-row median so column marginal density cancels."""
    if len(distributions) < 2 or not all('scale2' in d for d in distributions):
        return distributions
    med_s2 = torch.stack([d['scale2'].detach() for d in distributions], dim=0).median(dim=0).values
    return [{k: v for k, v in d.items() if k != 'scale_matrix'} | {'scale2': med_s2} for d in distributions]


def _tempered_centered_information(centered):
    """Concave optimal temperature beta in [0, 1] for column-centered conditional information."""
    import math
    if centered.ndim != 2 or len(centered) < 2:
        return 0., 0.
    c = centered.to(torch.float64)
    entropy = math.log(len(c))
    diag = c.diagonal()
    d0 = float((diag - c.mean(dim=-1)).mean())
    if not math.isfinite(d0) or d0 <= 0.0:
        return 0., 0.

    def _info_and_deriv(beta):
        scaled = beta * c
        ls = scaled.log_softmax(dim=-1)
        info = float((ls.diagonal() + entropy).mean())
        probs = ls.exp()
        deriv = float((diag - (probs * c).sum(dim=-1)).mean())
        return info, deriv

    info1, d1 = _info_and_deriv(1.0)
    if d1 >= 0.0:
        return max(0., info1), 1.0
    lo, hi = 0.0, 1.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        _, dm = _info_and_deriv(mid)
        if dm > 0.0:
            lo = mid
        else:
            hi = mid
    beta_star = 0.5 * (lo + hi)
    info_star, _ = _info_and_deriv(beta_star)
    return max(0., info_star), beta_star


def conditional_response_loss(scores):
    """Negative conditional log likelihood of the actual bounded pairing."""
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError('one real response per conditioning row required')
    if len(scores) < 2:
        return scores.sum()*0
    centered = _marginal_centered_scores(scores)
    return -centered.log_softmax(-1).diagonal().mean()


@torch.no_grad()
def response_calibration(engine, state, facts):
    """Held-out conditional discrimination, computed before any new response.

    This finite empirical information is NOT a confidence certificate or a
    semantic novelty bonus. It qualifies extra model-dependent lookahead.
    Missing/identical responses supply no evidence of a distinction.
    """
    if len(facts) < 2:
        return dict(weight=0., information=0., queries=len(facts))
    if any(not f.observed or f.encoded or not f.fact_id for f in facts):
        raise ValueError('conditional calibration requires identified real raw observations')
    if len({f.fact_id for f in facts}) != len(facts):
        raise ValueError('one calibration entry per actual evidence identity required')
    from scripts.ib_local.preview_runtime import read, tensor_key
    signature = (id(state), revision_of(engine), float(engine.relation_ridge), tuple(tensor_key(p) for p in engine.model.parameters()),
                 tuple((f.fact_id, f.stamp, tensor_key(f.source), tensor_key(f.action),
                        tensor_key(f.outcome)) for f in facts))
    def compute():
        if revision_of(engine) >= Revision.FORWARD_ADAPTATION:
            distributions, _ = causal_replay_distributions(engine, score_state(state), facts)
        else:
            distributions = [mechanism(engine.model, score_state(state), f.source, f.action,
                             exclude_fact=f.fact_id, ridge=engine.relation_ridge) for f in facts]
        targets = engine.model.encoder(torch.cat([f.outcome for f in facts]))
        scaled_distributions = _common_scale_distributions(distributions)
        scores = conditional_response_scores(engine.model, scaled_distributions, targets)
        if not bool(torch.isfinite(scores).all()):
            raise FloatingPointError('nonfinite held-out conditional response score')
        import math
        entropy = math.log(len(facts))
        centered = _marginal_centered_scores(scores)
        if bool((targets == targets[:1]).all()):
            information, beta = 0., 0.
        else:
            information, beta = _tempered_centered_information(centered)
        return dict(weight=max(0., min(1., information/entropy)),
                    information=information, queries=len(facts),
                    temperature_beta=beta)
    return read(engine.model, 'conditional_response_calibration', signature, compute,
                anchors=(state, *facts))


def score_state(state):
    # The bound predictor consumes these constraints. Organization is updated
    # by the production U at commit, but does not enter this port's score.
    return replace(state, organization=None, variable_uses=())


@torch.no_grad()
def expected(engine, state, source, actions, distribution, facts, *, return_future=False):
    """Same finite U; optionally its original post-response continuation value.

    Current-use payment is unchanged. Future use reads compatible original
    gain labels at the predicted genuinely later boundary, not a new reward,
    imagined world label, second native language rollout or nested search.
    """
    full_state = state
    state = score_state(state)
    if not facts and not return_future:
        return actions.new_zeros(len(actions))
    from scripts.ib_local import joint_response, epistemic_value_reference as ev
    batch = getattr(engine.model, '_preview_batch_enabled', joint_response.enabled(engine.model))
    before = None if batch or not facts else score_scope(engine, state, facts)
    gains, after_states, future_rows = [], [], []
    valid_reward = engine.reward_label_valid() if return_future else None
    has_future = False
    response_weight = 1.
    native_future = actions.new_zeros(len(actions))
    if return_future:
        from scripts.ib_local.navigation_internal_rollout import continuation_evidence_mask
        has_future = bool(continuation_evidence_mask(engine.model, valid_reward).any())
        if has_future and revision_of(engine) >= Revision.RESPONSE_DISTINCTIONS:
            response_weight = response_calibration(engine, full_state, facts)['weight']
            if response_weight < 1:
                from scripts.ib_local.causal_relation_program import compose
                known = full_state.program_weights is not None
                # Retain the original opportunity value even for a new concern.
                # Qualification only governs the EXTRA post-U correction.
                native_future = compose(engine.model, full_state, source, actions,
                    ridge=engine.relation_ridge, reward_valid=valid_reward,
                    mother=distribution['mean'] if known else None, skip_mother=known)['value']
        if not facts and (not has_future or response_weight == 0):
            return actions.new_zeros(len(actions)), native_future
    _, hypotheses, _ = response_hypotheses(engine.model, distribution)
    for b in range(len(actions)):
        samples, future = [], []
        for h in range(hypotheses.shape[1]):
            y = hypotheses[b:b+1, h]
            incoming = Evidence(source[b:b+1], actions[b:b+1], y,
                                Port.MOTHER, observed=False, encoded=True)
            # Preserve the full carried condition for continuation. Only the
            # original paid marginal strips organization / variable-use tags.
            updated = revise(full_state if return_future else state, incoming, model=engine.model)
            if facts:
                scored = score_state(updated) if return_future else updated
                if batch:
                    after_states.append(scored)
                else:
                    samples.append((score_scope(engine, scored, facts)-before).mean())
            if return_future and has_future and response_weight > 0:
                from scripts.ib_local.causal_relation_program import compose
                known_response = updated.program_weights is not None
                path = compose(engine.model, updated, source[b:b+1], actions[b:b+1],
                    ridge=engine.relation_ridge, reward_valid=valid_reward,
                    mother=y if known_response else None, skip_mother=known_response)
                future.append(path['value'][0])
        if facts and not batch:
            gains.append(torch.stack(samples).mean())
        if return_future:
            future_rows.append(torch.stack(future).mean() if future else actions.new_zeros(()))
    if not facts:
        result = actions.new_zeros(len(actions))
    elif batch:
        contexts = [ev.from_body(engine, st, facts) for st in [state, *after_states]]
        before, *after = ev.batched_context_scores(engine.model, contexts, ridge=engine.relation_ridge)
        result = torch.stack([(v-before).mean() for v in after]).reshape(len(actions), hypotheses.shape[1]).mean(-1)
    else:
        result = torch.stack(gains)
    if return_future:
        after = torch.stack(future_rows)
        qualified = (after if response_weight == 1 else
                     native_future+response_weight*(after-native_future))
        return result, qualified
    return result


@torch.no_grad()
def begin(engine, record, distribution, facts):
    organization=engine._program_question_state.organization
    orig_state = score_state(engine._program_question_state)
    state = replace(orig_state, constraints=tuple(clone_fact(f) for f in orig_state.constraints),
                    extra=tuple(clone_fact(f) for f in orig_state.extra))
    selected = record['choice']
    facts = tuple(clone_fact(f) for f in facts)
    values = distribution.get('finite_expected')
    expected_val = None if values is None else float(values[selected])
    if expected_val is None:
        # The action-conditioned distribution is sliced only on its query axis;
        # fitted evidence and posterior factors retain their original dimensions.
        d = dict(distribution)
        for key in ('query', 'mean', 'base', 'scale2', 'leverage'):
            if key in d:
                d[key] = d[key][selected:selected+1]
        value = expected(engine, state, engine._internal_source.reshape(1, -1),
                         engine._internal_action[selected:selected+1], d, facts)
        expected_val = float(value[0])
    engine.causal_use_pending['finite'] = dict(state=state, facts=facts,
        expected=expected_val, before_action=score_scope(engine, state, facts).tolist())
    if revision_of(engine) >= Revision.RESPONSE_DISTINCTIONS:
        engine.causal_use_pending['finite']['response_calibration'] = response_calibration(
            engine, orig_state, facts)
    if getattr(state, 'inheritance', None) is not None:
        from scripts.ib_local.selective_inheritance import begin, KEY
        selected_distribution = dict(distribution)
        for key in ('query', 'mean', 'scale2', 'leverage', 'scale_matrix'):
            if key in selected_distribution:
                selected_distribution[key] = selected_distribution[key][selected:selected+1]
        if 'probe_family' in selected_distribution:
            selected_distribution['probe_family'] = selected_distribution['probe_family'][selected]
        engine.causal_use_pending[KEY] = begin(engine, state,
            engine._internal_source.reshape(1, -1), engine._internal_action[selected:selected+1],
            selected_distribution)
    from scripts.ib_local.relation_retention_use import begin_fresh
    engine.causal_use_pending['finite']['fresh']=begin_fresh(engine,state,
        engine._internal_source.reshape(1,-1),engine._internal_action[selected:selected+1])
    engine.causal_use_pending['finite']['fresh_organization']=(None if organization is None else
        begin_fresh(engine,organization,engine._internal_source.reshape(1,-1),
                    engine._internal_action[selected:selected+1]))
    if getattr(engine.model, 'reference_use_enabled', False):
        from scripts.ib_local.reference_use import begin as begin_references
        engine.causal_use_pending['finite']['fresh_references'] = begin_references(
            engine, engine._reference_use_boundary, engine._internal_source.reshape(1, -1),
            engine._internal_action[selected:selected+1])
        engine._reference_use_boundary = None


@torch.no_grad()
def observed(engine, receipt, slot, merged):
    """After actual episode allocation, resume the open call or synchronize into one shared successor."""
    p = receipt['finite']
    target = engine._mother_boundary_target
    from scripts.ib_local.identified_event_credit import current
    event = current(engine)
    if (merged and event is None) or target is None:
        return [], dict(committed=False, reason='episode has no individual response constraint')
    memory = engine.model.memory
    # Allocate the persisted identity before scoring. Later boundary/credit
    # fields update this same record; solver ordering now matches the commit.
    archive = engine.model._causal_archive
    archive.sync()
    identity = f"episode:{archive.hot[str(slot)]['id']}"
    prepared = p.get('settlement_state', p['state'])
    current_state = getattr(engine, '_program_question_state', None)
    common_source = current_state is not None and current_state.binding == prepared.binding
    full_state = current_state if common_source else prepared
    state = score_state(full_state)
    cur_pid = (state.admission_contract or {}).get('participant_id')
    if event is not None:
        incoming = event
    else:
        incoming = Evidence(memory.source[slot:slot+1], memory.action[slot:slot+1],
            target.reshape(1, -1), Port.MOTHER, True, slot=slot,
            stamp=int(memory.last_write[slot]), fact_id=identity, participant_id=cur_pid)

    from scripts.ib_local.lifecore_exec import (
        Bind,
        OutcomeStatus,
        Primitive,
        PrimitiveRegistry,
        Var,
        eval_term,
        resume,
    )
    active_cont = getattr(engine, '_active_open_action_call', None)
    reply_meta = getattr(engine, '_active_reply_event_meta', None)
    reject_reason = None

    def _verify_receipt(prov, ctx):
        nonlocal reject_reason
        meta = ctx if isinstance(ctx, dict) else reply_meta
        if not isinstance(meta, dict) or meta.get('store') is None:
            reject_reason = 'missing_external_reply_meta'
            return False
        from scripts.ib_local.event_world_ledger import verify_external_reply_receipt
        ok, why = verify_external_reply_receipt(
            meta['store'],
            event_id=str(meta.get('event_id', '')),
            action_id=str(prov.get('action_id', '')),
            expected_recipients=prov.get('recipients', ()),
            actor_id=str(prov.get('actor_id', 'mengli')),
            issued_version=int(prov.get('issued_version', 1)),
            learner_id='open_call_resume',
            require_unused=True,
        )
        if not ok:
            reject_reason = str(why)
        return ok

    def _settle_open_reply(_call_spec, _reply_val):
        successor = revise(full_state, incoming, model=engine.model)
        updated = score_state(successor)
        admission = updated.evidence_admission
        admitted = True if admission is None else bool(admission.get('admitted', True))
        before = score_scope(engine, state, p['facts'])
        after = score_scope(engine, updated, p['facts']) if admitted else before
        comparisons = [
            dict(
                query=f.fact_id, query_stamp=f.stamp, before=float(a),
                after=float(b), contribution=float(b - a), expected=p['expected'],
            )
            for f, a, b in zip(p['facts'], before, after)
        ]
        supports = [f.fact_id for f in mechanism_evidence(engine.model, updated, Port.MOTHER)]
        new_concern_opening = bool(admitted and len(p['facts']) == 0)
        pending_record = dict(
            state=state,
            facts=p['facts'],
            episode_id=int(incoming.fact_id.split(':')[1]),
            unknown_id=state.binding.identity,
            before=before.clone(),
            after=after.clone(),
            supports=supports,
            evidence_admitted=admitted,
            admission=admission,
            new_concern_opening=new_concern_opening,
            source=incoming.source.clone(),
            action=incoming.action.clone(),
            outcome=incoming.outcome.clone(),
            retention_use=getattr(updated, 'retention_use', None),
            source_binding=full_state.binding,
            successor=successor if common_source else None,
            open_call_ref=(None if active_cont is None else active_cont.provenance.get('open_call_ref')),
            action_id=(None if active_cont is None else active_cont.provenance.get('action_id')),
            event_id=(None if not isinstance(reply_meta, dict) else reply_meta.get('event_id')),
            resumed_from_continuation=bool(active_cont is not None),
        )
        from scripts.ib_local.relation_retention_use import finish_fresh
        reference_report = {}
        if 'fresh_references' in p:
            from scripts.ib_local.reference_use import settle
            reference_report['reference_use'] = settle(p['fresh_references'], target, incoming.fact_id)
        original = before if state is p['state'] or not len(before) else score_scope(engine, p['state'], p['facts'])
        report = dict(
            committed=admitted,
            measured=True,
            new_concern_opening=new_concern_opening,
            **({'response_calibration': p['response_calibration']} if 'response_calibration' in p else {}),
            evidence_admitted=admitted,
            admission=admission,
            supports=supports,
            fresh_use=finish_fresh(engine, p.get('fresh'), target),
            fresh_organization=finish_fresh(engine, p.get('fresh_organization'), target),
            **reference_report,
            open_call_ref=pending_record['open_call_ref'],
            resumed_from_continuation=pending_record['resumed_from_continuation'],
            representation_shift=(float((original - before.new_tensor(p['before_action'])).mean())
                                  if len(before) else 0.),
            intervening_evidence_effect=(float((before - original).mean())
                                         if len(before) and 'settlement_state' in p else 0.),
        )
        return dict(comparisons=comparisons, pending_record=pending_record, report=report)

    reg = PrimitiveRegistry()
    reg.register('settle_open_action_reply', _settle_open_reply)
    if active_cont is None:
        sync_term = Bind(
            Var('_sync_reply', port='response'),
            '_reply',
            Primitive('settle_open_action_reply', (Var('_call_spec'), Var('_reply'))),
            bind_mode='monadic',
            port='decision',
        )
        open_res = eval_term(sync_term, {'_call_spec': {}}, primitives=reg)
        open_cont = open_res.continuation
    else:
        open_cont = active_cont

    lc_store = None
    if archive is not None:
        try:
            from scripts.ib_local.lifecore_change import get_lifecore_store
            lc_store = get_lifecore_store(archive)
        except Exception:
            lc_store = None

    reply_payload = incoming.outcome.detach().float().cpu().tolist()
    rres = resume(
        open_cont,
        reply_payload,
        primitives=reg,
        store=lc_store,
        supply_mode='factual',
        receipt_verifier=_verify_receipt if (active_cont is not None and active_cont.provenance.get('require_verified_receipt')) else None,
        receipt_context=reply_meta,
    )
    if rres.status != OutcomeStatus.OK:
        return [], dict(committed=False, reason=reject_reason or f'continuation_rejected:{rres.status.value}')

    outcome_bundle = rres.outcome
    resumed = outcome_bundle['pending_record']
    engine._resumed_open_call_outcome = resumed
    if (active_cont is not None and isinstance(reply_meta, dict) and reply_meta.get('store') is not None
            and active_cont.provenance.get('action_id')):
        aid = str(active_cont.provenance['action_id'])
        ev_id = str(reply_meta.get('event_id', ''))
        issued_ver = int(active_cont.provenance.get('issued_version', 1))
        reply_meta['store'].apply_credit_once(ev_id, aid, 'open_call_resume', issued_ver)
        from scripts.ib_local.shared_contact import mark_open_action_call_settled
        mark_open_action_call_settled(
            archive,
            aid,
            event_id=ev_id,
            responder=reply_meta.get('responder'),
            successor_summary={'admitted': bool(resumed['evidence_admitted']), 'episode_id': int(resumed['episode_id'])},
            clock=int(getattr(memory, 'clock', 0)),
        )
    return outcome_bundle['comparisons'], outcome_bundle['report']


@torch.no_grad()
def verify_commit(engine, revision):
    """Bind the paid U to its actual SSD identity before the next actor update."""
    if getattr(engine, 'causal_use_arm', None) != 'C2':
        return
    p = getattr(engine, '_resumed_open_call_outcome', None)
    if p is None:
        p = getattr(engine, '_finite_use_commit_pending', None)
    if p is None:
        if revision['committed']:
            raise RuntimeError('finite U committed without its settlement receipt')
        return
    from scripts.ib_local.causal_relation_program import is_response_port
    from scripts.ib_local.shared_unknown_bindings import _supports, _evidence

    expected_admitted = bool(p.get('evidence_admitted', True))
    if bool(revision.get("committed")) != expected_admitted:
        raise RuntimeError("paid finite U and persisted evidence admission differ")
    archive = engine.model._causal_archive
    if expected_admitted:
        incoming = _evidence(archive, revision["observed_episode"])[0]
        for name in ("source", "action", "outcome"):
            torch.testing.assert_close(getattr(incoming, name), p[name], rtol=0, atol=0)
    supports = _supports(archive, revision["identity"])
    actual_ids = tuple(f.fact_id for f in supports if is_response_port(f.kind))
    expected_ids = tuple(p["supports"])
    shared_revision = revision.get("shared_revision", False)
    exact_order = shared_revision and expected_admitted
    agrees = actual_ids == expected_ids if exact_order else set(actual_ids) == set(expected_ids)
    if not agrees:
        raise RuntimeError("paid finite U and persisted evidence differ")
    if expected_admitted and p.get("retention_use") is not None:
        from scripts.ib_local.relation_retention_use import _load, filtered

        saved = _load(engine.model, p["retention_use"].scope)
        if saved != filtered(p["retention_use"], actual_ids):
            raise RuntimeError("paid finite U and persisted retention state differ")
    error = 0.0
    if not shared_revision:
        after = score_scope(engine, replace(p["state"], constraints=supports, extra=()), p["facts"])
        torch.testing.assert_close(after, p["after"], rtol=2e-5, atol=3e-6)
        if len(after):
            error = float((after - p["after"]).abs().max())
    engine.causal_use_last["finite_U"].update(
        verified=True, evidence_admitted=expected_admitted, observed_episode=revision.get("observed_episode"),
        committed_score_max_error=error, supports=list(actual_ids),
    )
    vars(engine).pop('_resumed_open_call_outcome', None)
    vars(engine).pop('_finite_use_commit_pending', None)


def ensure_revision_archive(engine, schema):
    """Open the indices for this restored law after the private archive is attached."""
    archive = getattr(engine.model, '_causal_archive', None)
    if schema >= Revision.FAMILY_SUPPORT and archive is not None:
        from scripts.ib_local.selective_inheritance import ensure_family_index
        ensure_family_index(archive)
    if schema >= Revision.LAW_CONSOLIDATION and archive is not None:
        from scripts.ib_local.selective_inheritance import ensure_law_family_index
        ensure_law_family_index(archive)
    if schema >= Revision.FAMILY_PROBE and archive is not None:
        from scripts.ib_local.selective_inheritance import ensure_unknown_relation_index
        ensure_unknown_relation_index(archive)


def configure_revision_learning(engine, config=None, *, schema=1):
    """Learn the same bounded U that imagination and real commit execute.

    Schema 1 changes revision training. Schema 2 adds shared continuation and
    joint acquisition. Schema 3 includes original post-U future use in that
    acquisition. Schema 4 adds concrete open relation applications. Schema 5
    learns real conditional distinctions and qualifies extra lookahead. Schema 6
    composes a recalled law with a different witnessed goal. Schema 7 learns
    strictly forward support adaptation at current parameters. Schema 8
    compares inherited and local knowledge. Schema 9 shares a verified
    response correction through its parent version and permits local vetoes. Existing
    issued states retain their law. Rewards, budgets and neural weights keep
    their existing definitions; saved config reconstructs the selected law.
    """
    arm = getattr(engine, 'causal_use_arm', None) or (config or {}).get('causal_use_value', {}).get('arm')
    if (getattr(engine.model, 'joint_relation_update_revision', 0) < 3 or arm != 'C2'):
        raise ValueError('shared revision learning requires canonical evidence and finite C2 use')
    if schema not in SUPPORTED_REVISIONS:
        raise ValueError('unknown shared revision learning contract')
    if schema >= Revision.OPEN_APPLICATIONS and int(getattr(engine, 'question_chain_schema', 0)) < 2:
        raise ValueError('open applications require clean versioned questions (schema 2)')
    engine.shared_revision_learning_schema = schema
    object.__setattr__(engine.model, '_shared_revision_learning_schema', schema)
    ensure_revision_archive(engine, schema)
    if schema >= Revision.SHARED_ACQUISITION or hasattr(engine.model, 'causal_relations'):
        engine.model.causal_relations.shared_transition_revision = int(schema >= Revision.SHARED_ACQUISITION)
    if config is not None:
        config['shared_revision_learning'] = dict(schema=schema,
            operation='same functional revise as imagined and committed evidence',
            transfer='old real queries exclude their own identity after actual innovation',
            compression='shared prior learns beneficial posterior corrections at posterior precision',
            budget='replace existing real replay queries; no extra backbone execution')
        if schema >= Revision.SHARED_ACQUISITION:
            config['shared_revision_learning']['continuation'] = (
                'original shared transition transports response innovation with relative action; '
                'query and support use the same base; issued states retain their revision')
            config['shared_revision_learning']['acquisition'] = (
                'same finite U compares candidate recipient/reference sets against the selected prefix; '
                'original joint proposal budget and frozen score eligibility')
        if schema >= Revision.ACQUISITION_FUTURE:
            config['shared_revision_learning']['acquisition_horizon'] = (
                'same U yields current marginal use and original compatible continuation; '
                '10*calibrated_current + original_gamma*post_U_future; '
                'no old-query scope does not invent current use')
        if schema >= Revision.OPEN_APPLICATIONS:
            config['shared_revision_learning']['applications'] = (
                'recalled learned relation rebound at current source; immediate current parent facts '
                'remain read-only; concrete inverse binding; actual response revises this application; '
                'same finite U and shared training assess transfer on identity-held-out real parent queries')


        if schema >= Revision.RESPONSE_DISTINCTIONS:
            config['shared_revision_learning']['acquisition_horizon'] = (
                '10*calibrated_current + original_gamma*(native_future + '
                'conditional_weight*(post_U_future-native_future)); keep native opportunity value')
            config['shared_revision_learning']['distinctions'] = (
                'bounded real response pairing with own identity held out; frozen targets and '
                'issued precision; shared base learns conditional distinctions in the same update')
            config['shared_revision_learning']['lookahead'] = (
                'zero or original one-step horizon; actual held-out conditional response '
                'information qualifies extra continuation; full finite U payment unchanged; '
                'no empirical score is claimed as an external error certificate')
        if schema >= Revision.GOAL_COMPOSITION:
            config['shared_revision_learning']['composition'] = (
                'recalled conditional law applied inversely at actual current source to a different '
                'identified real goal; original concrete action candidates and real execution; '
                'goal is an operand, never achieved evidence or policy reward')
        if schema >= Revision.FORWARD_ADAPTATION:
            config['shared_revision_learning']['adaptation'] = (
                'original bounded real replay queries predicted from strictly earlier observed supports; '
                'current shared parameters differentiate through the original conditional solve; '
                'later actual evidence still teaches beneficial shared compression; no historical accuracy claim')
        if schema >= Revision.SELECTIVE_INHERITANCE:
            config['shared_revision_learning']['inheritance'] = (
                'one-step value of deciding whether to use parent support; update a binding only '
                'from its own linked real response, in the frozen issuance coordinates')
        if schema >= Revision.VERSIONED_SUPPORT:
            config['shared_revision_learning']['shared_support'] = (
                'one verified reply benefiting distinct held-out parent contexts is available '
                'to later bindings of that version; the same inheritance comparison can '
                'reject just that episode locally')
        if schema >= Revision.FAMILY_SUPPORT:
            config['shared_revision_learning']['shared_support'] = (
                'one probe law values changes to distinct earlier sibling decisions; '
                'the issued scope can share only individually validated child identities')
        if schema >= Revision.LAW_CONSOLIDATION:
            config['shared_revision_learning']['law_consolidation'] = (
                'effective-ridge mutual cross-prediction merges distant-condition relations '
                'into non-destructive families; primal sufficient statistics bound posterior '
                'solve cost; local odds veto exceptions')
        if schema >= Revision.FAMILY_PROBE:
            config['shared_revision_learning']['family_active_probe'] = (
                'consolidated mechanism families participate in Wood shared EVSI probing across '
                'surface-distant siblings; Metal validates frozen sibling queries; Water publishes '
                'family common supports to validated children only with local negative-odds veto')
        if schema >= Revision.OPERATOR_GEOMETRY:
            config['shared_revision_learning']['question_acquisition'] = (
                'symmetric context-modulated basis phi_mod(s,a)=[u_s, u_a, tanh(z_s)*u_a], '
                'operator-subspace nullspace addressing, and all-role prospective family '
                'decision EVSI probing across participants with local negative-odds veto')
        if schema >= Revision.THREE_TIER:
            config['shared_revision_learning']['three_tier_distillation'] = (
                'cross-context contrast-preserving Metal admission for slow-weight distillation '
                '(local quirks remain in fast cognitive offloading; confounded constant bias blocked), '
                'cheap O(1) three-tier Wood epistemic gate (direct_slow / memory_recall / external_probe) '
                'with localized veto reopening, and read-only write-side optimizer friction diagnostics')
        if schema >= Revision.RESPONSE_WRITE:
            config['shared_revision_learning']['response_write'] = (
                'admitted response innovation refines the native linear readout step on its open '
                'support, preserving readout effects on non-admitted queries')
        if schema >= Revision.VALIDATED_READ:
            config['shared_revision_learning']['early_response_read'] = (
                'use a covered, decision-separated slow response before the actual relation fit; '
                'complete linked replies verify or reopen the local decision')
        if schema >= Revision.CHOICE_CONTRAST:
            config['shared_revision_learning']['choice_sensitive_response_write'] = (
                'retain top-2 competing choice contrast across slow/full disagreement on delayed '
                'receipts without relaxing witness admission; project value-sensitive margin '
                'directions orthogonal to held contexts inside open support and verify via discrete '
                'recheck before committing to mother_from_boundary')
        if schema >= Revision.EARLIER_CONTRAST:
            config['shared_revision_learning']['cross_event_choice_write'] = (
                'retain a previously verified disagreement on its typed relation scope; '
                'require independent linked evidence, pre-arrival held-out contrast and positive '
                'earlier support use before a protected write')
        if schema >= Revision.OPERATOR_ENVELOPE:
            config['shared_revision_learning']['slow_readout_closure'] = (
                'curvature-bounded nullspace trust radius on mother_from_boundary with memory-anchor protection, '
                'value-envelope choice-preserving witness calibration, and operator-subspace coverage with local veto reopening')
        if schema >= Revision.FAMILY_REOPEN:
            config['shared_revision_learning']['family_scope_reopen'] = (
                'pool slow_response witnesses at consolidated law-family scope with strictly member-local '
                'veto keys; calibrate direct_slow contradiction against nearest covered anchor error '
                '(median-capped) and prior_base correction-reversal; block degraded slow predictions from '
                'entering the witness pool')
        if schema >= Revision.RECIPIENT_FAMILY_USE:
            config['shared_revision_learning']['recipient_family_use'] = (
                'value a directed contact and its references by their effect on witnessed '
                'same-family decisions before sampling the actual recipient set')
        if schema >= Revision.ACTIVE_SECOND_CONTACT:
            config['shared_revision_learning']['active_second_contact'] = (
                'activate single-witness binary EVSI contact and EventReference valuation, '
                'include incoming admitted contrast in slow write preparation, and balance '
                'mother_from_boundary updates across outcome clusters inside the protected nullspace')
        if schema >= Revision.GENERATIVE_DISCOVERY:
            config['shared_revision_learning']['generative_relation_discovery'] = (
                'propose low-rank operators on deflated residuals over modulated, even-tangent, '
                'and parent-relation ports; validate prequentially on held-out contexts with local '
                'counterexample half-space splitting; generate targeted unknown bindings')


def causal_replay_distributions(engine, state, facts):
    """Learn adaptation on a real query using only strictly EARLIER supports.

    Current shared parameters are used throughout: this is a present training
    objective, not a reconstruction of what an old model predicted then.
    Gradients traverse the ORIGINAL conditional solve and its shared encoded
    support geometry. Equal stamps are unordered and never support each other.
    No current reply, future support, new example or optimizer step is added.
    """
    from scripts.ib_local.causal_relation_program import _bound_evidence_design, posterior, is_response_port
    from scripts.ib_local.learnable_precision_scales import effective_ridge
    from scripts.ib_local.relation_evidence import evidence_key
    if not facts:
        return [], []
    if any(not f.observed or f.encoded or not f.fact_id or f.stamp < 0 for f in facts):
        raise ValueError('causal replay queries require identified real stamped raw observations')
    if len({evidence_key(f) for f in facts}) != len(facts):
        raise ValueError('one causal query per actual event identity required')
    model = engine.model
    direct = mechanism_evidence(model, state, Port.MOTHER)
    by_id = {evidence_key(f): f for f in (*getattr(state, 'inherited', ()), *direct)
             if is_response_port(f.kind) and f.observed and not f.encoded and f.fact_id and f.stamp >= 0}
    supports = tuple(by_id[k] for k in sorted(by_id))
    qx, _, bases = _bound_evidence_design(model, facts, Port.MOTHER, False, False, return_base=True)
    if supports:
        sx, sy = _bound_evidence_design(model, supports, Port.MOTHER, False, False)
    else:
        sx, sy = qx[:0], bases[:0]
    ridge = effective_ridge(model, engine.relation_ridge)
    noise = model.relation_basis.noise(mother=True) if hasattr(model, 'relation_basis') else None
    distributions, counts = [], []
    for i, query in enumerate(facts):
        keep = [j for j, f in enumerate(supports)
                if f.stamp < query.stamp and evidence_key(f) != evidence_key(query)]
        x, y = sx[keep], sy[keep]
        distribution = posterior(x, y, qx[i:i+1], ridge, noise_prior=noise)
        distribution['mean'] = bases[i:i+1]+distribution['mean']
        distribution['base'] = bases[i:i+1]
        distributions.append(distribution)
        counts.append(len(keep))
    return distributions, counts


def _count_distinct_contexts(fact_list, indices) -> int:
    distinct = []
    for idx in indices:
        f = fact_list[idx]
        if not any(torch.allclose(f.source, r.source, atol=1e-5)
                   and torch.allclose(f.action, r.action, atol=1e-5)
                   for r in distinct):
            distinct.append(f)
    return len(distinct)


@torch.no_grad()
def _verify_contrast_gate(model, fact_list, dists, label_list, indices, *, has_positive_inh: bool):
    distinct_n = _count_distinct_contexts(fact_list, indices)
    cross_ok = bool(distinct_n >= 2 or (has_positive_inh and len(indices) >= 1))
    candidates = []
    if len(indices) >= 2:
        candidates.append(indices)
    if len(fact_list) >= 2 and len(indices) >= 1:
        candidates.append(list(range(len(fact_list))))
    contrast_ok = False
    diag_contrast = 0.0
    for check_idx in candidates:
        sub_labels = torch.cat([label_list[i].detach() for i in check_idx], dim=0)
        if bool((sub_labels == sub_labels[:1]).all()):
            continue
        sub_dists = _common_scale_distributions([dists[i] for i in check_idx])
        c_scores = _marginal_centered_scores(conditional_response_scores(model, sub_dists, sub_labels))
        if bool(torch.isfinite(c_scores).all()):
            diag_contrast = float((c_scores.diagonal() - c_scores.mean(dim=-1)).mean().item())
            contrast_ok = bool(diag_contrast > 0.0)
            if contrast_ok:
                break
    return distinct_n, cross_ok, contrast_ok, diag_contrast


def revision_training_loss(engine, source, action, target, facts):
    """Real innovation -> held-out predictive use -> reusable neural prior.

    `facts` are the existing bounded real replay queries, never generated labels
    or benchmark answers. The current response is used as evidence only for OLD
    queries. Its own likelihood is still scored by the ordinary pre-update
    mechanism outside this function. No revised state is persisted here.
    """
    from scripts.ib_local.causal_relation_program import Evidence, Port, mechanism, revise, log_score
    from scripts.ib_local.joint_response import predictive_score
    from scripts.ib_local.relation_evidence import evidence_key
    state = engine._program_question_state
    zero = source.sum()*0
    schema = revision_of(engine)
    if schema >= Revision.RESPONSE_WRITE:
        engine.__dict__.pop('_pending_shared_response_write', None)
    if not facts:
        return zero, dict(queries=0, innovation_used=False, compressed=0)
    incoming = None
    if target is not None:
        # This ephemeral evidence is a genuinely heard response. Its SSD fact
        # ID is allocated later by the existing commit, so never invent one.
        participant = ((state.admission_contract or {}).get('participant_id')
                       if getattr(state, 'admission_contract', None) else None)
        incoming = Evidence(source.detach().reshape(1, -1), action.detach().reshape(1, -1),
                            target.detach().reshape(1, -1), Port.MOTHER,
                            observed=True, encoded=False, participant_id=participant)
        candidate = revise(score_state(state), incoming, model=engine.model)
        admitted = (getattr(candidate, 'evidence_admission', None) or {}).get('admitted', True)
        revised = candidate if admitted else score_state(state)
    else:
        revised, admitted = score_state(state), False
    losses, compression, compressed = [], [], 0
    causal_learning = schema >= Revision.FORWARD_ADAPTATION
    contrast_gating = schema >= Revision.THREE_TIER
    distributions, labels = [], []
    useful_indices, useful_penalties, res_rms_list, base_gaps = [], [], [], []
    for idx, fact in enumerate(facts):
        identity = evidence_key(fact)
        # Stable identity prevents a cold/evicted slot from being used as a
        # surrogate label exclusion. Exactly the same model U is optimized.
        distribution = mechanism(engine.model, revised, fact.source, fact.action,
                                 ridge=engine.relation_ridge, exclude_fact=identity)
        label = engine.model.encoder(fact.outcome)
        distributions.append(distribution)
        labels.append(label)
        if not causal_learning:
            losses.append(-predictive_score(engine.model, distribution, label).mean())
        # The shared neural base must absorb useful residual structure rather
        # than leave every learned correction permanently in a support solve.
        # Require real held-out label evidence that the correction helps.
        # Both comparisons use ONE posterior precision/df; no uncertainty or
        # new learned gate is manufactured to decide that comparison.
        scale = distribution['scale2'].detach().clamp_min(torch.finfo(label.dtype).eps)
        frozen = {k:(v.detach() if torch.is_tensor(v) else v)
                  for k,v in distribution.items() if k in ('mean','scale2','df','scale_matrix')}
        base = dict(frozen, mean=distribution['base'].detach())
        with torch.no_grad():
            f_score = log_score(frozen, label.detach())
            b_score = log_score(base, label.detach())
            useful = bool((f_score > b_score).all())
            base_gaps.append(float((f_score - b_score).mean().item()))
            res_rms_list.append(float((distribution['mean'].detach() - distribution['base'].detach()).square().mean().sqrt().item()))
        if useful:
            delta = distribution['base']-distribution['mean'].detach()
            # Same conditional quadratic precision as the revision law. This
            # is a compression training term, not another policy reward or
            # a claim of exact Student-t KL. Its minimum is the teacher mean.
            if 'scale_matrix' in frozen:
                covariance = frozen['scale_matrix']
                solved = torch.linalg.solve(covariance, delta.unsqueeze(-1)).squeeze(-1)
                penalty = .5*(delta*solved).sum(-1).mean()/delta.shape[-1]
            else:
                penalty = .5*(delta.square()/scale).mean()
            useful_indices.append(idx)
            useful_penalties.append(penalty)
            if not contrast_gating:
                compression.append(penalty)
                compressed += 1
    distill_diag = {}
    if contrast_gating:
        # Cross-context & contrast-preserving admission for slow-weight distillation:
        # 1) Require >= 2 distinct (source, action) contexts OR positive inherited cross-origin use.
        # 2) Require strictly positive conditional contrast (diag - offdiag > 0) so confounded
        #    constant bias stays in fast cognitive offloading instead of polluting global slow weights.
        inherited_ids = {evidence_key(e) for e in getattr(state, 'inherited', ())}
        has_positive_inh = (getattr(state, 'inheritance', None) is not None
                            and float(state.inheritance[1]) >= 0.0
                            and any(evidence_key(facts[idx]) in inherited_ids for idx in useful_indices))
        distinct_useful_contexts, cross_context_verified, contrast_verified, diag_contrast = _verify_contrast_gate(
            engine.model, facts, distributions, labels, useful_indices, has_positive_inh=has_positive_inh)
        prep_facts, prep_dists, prep_useful = facts, distributions, useful_indices
        inc_contrast_used = False
        if (schema >= Revision.ACTIVE_SECOND_CONTACT and admitted and target is not None
                and incoming is not None and not (cross_context_verified and contrast_verified)):
            with torch.no_grad():
                d_inc = mechanism(engine.model, revised, incoming.source, incoming.action, ridge=engine.relation_ridge)
                if distributions and 'scale2' in d_inc and all('scale2' in d for d in distributions):
                    med_s2 = torch.stack([d['scale2'].detach() for d in distributions], dim=0).median(dim=0).values
                    d_inc = dict(d_inc, scale2=torch.maximum(d_inc['scale2'], med_s2))
                z_inc = engine.model.encoder(incoming.outcome).detach()
                frozen_inc = {k: (v.detach() if torch.is_tensor(v) else v)
                              for k, v in d_inc.items() if k in ('mean', 'scale2', 'df', 'scale_matrix')}
                base_inc = dict(frozen_inc, mean=d_inc['base'].detach())
                inc_useful = bool((log_score(frozen_inc, z_inc) > log_score(base_inc, z_inc)).all())
                all_facts_w = [*facts, incoming]
                all_dists_w = [*distributions, d_inc]
                all_labels_w = [*labels, z_inc]
                all_useful_w = [*useful_indices, len(facts)] if inc_useful else list(useful_indices)
                d_w, cross_w, contrast_w, diag_w = _verify_contrast_gate(
                    engine.model, all_facts_w, all_dists_w, all_labels_w, all_useful_w,
                    has_positive_inh=has_positive_inh)
                if cross_w and contrast_w:
                    cross_context_verified = True
                    contrast_verified = True
                    diag_contrast = diag_w
                    distinct_useful_contexts = d_w
                    inc_contrast_used = True
                    if inc_useful:
                        prep_facts = all_facts_w
                        prep_dists = all_dists_w
                        prep_useful = all_useful_w
        if cross_context_verified and contrast_verified:
            compression.extend(useful_penalties)
            compressed = len(useful_penalties)
            held_local_only = 0
            if schema >= Revision.RESPONSE_WRITE and admitted and getattr(engine, 'outcome_weight', 1.0) > 0:
                from scripts.ib_local.shared_response_write import prepare
                pending_choice = None
                if schema >= Revision.CHOICE_CONTRAST and target is not None:
                    pending_sr = (getattr(engine, 'causal_use_pending', None) or {}).get('slow_response_read')
                    if isinstance(pending_sr, dict) and isinstance(pending_sr.get('choice_contrast'), dict):
                        cc = pending_sr['choice_contrast']
                        p_exp = pending_sr.get('participant')
                        p_act = (getattr(state, 'admission_contract', None) or {}).get('participant_id')
                        if p_act is None or p_exp is None or p_act == p_exp:
                            pending_choice = dict(cc, actual_target=target.detach().reshape(1, -1).clone())
                engine._pending_shared_response_write = prepare(
                    prep_facts, prep_dists, prep_useful,
                    choice=pending_choice,
                    write_mode=getattr(engine, 'shared_response_write_mode', 'coupled'),
                )
        else:
            held_local_only = len(useful_penalties)
        confounded_bias_blocked = bool(cross_context_verified and not contrast_verified)
        mean_res_rms = float(sum(res_rms_list) / len(res_rms_list)) if res_rms_list else 0.0
        from scripts.ib_local.three_tier_gate import record_distillation_residual
        record_distillation_residual(engine, getattr(state, 'identity', None), mean_res_rms,
                                     verified=False)
        distill_diag = dict(
            cross_context_verified=cross_context_verified,
            contrast_verified=contrast_verified,
            confounded_bias_blocked=confounded_bias_blocked,
            held_local_only=held_local_only,
            distinct_useful_contexts=distinct_useful_contexts,
            diag_contrast=round(diag_contrast, 6),
            distilled_to_slow_weights=compressed,
            incoming_contrast_included=inc_contrast_used,
            slow_base_gap_mean=round(float(sum(base_gaps) / len(base_gaps)) if base_gaps else 0.0, 6),
            slow_residual_rms_mean=round(mean_res_rms, 6),
        )
        if schema >= Revision.EARLIER_CONTRAST and admitted and getattr(engine, 'outcome_weight', 1.0) > 0:
            pending_sr = (getattr(engine, 'causal_use_pending', None) or {}).get('slow_response_read')
            if pending_sr is not None and 'earlier_contrast' in pending_sr:
                from scripts.ib_local.slow_response_read import delayed_write
                batch = delayed_write(engine, target, facts, pending_sr)
                if batch is not None:
                    engine._pending_shared_response_write = replace(
                        batch, fallback=getattr(engine, '_pending_shared_response_write', None),
                    )
                    distill_diag['cross_event_choice'] = batch.delayed[1:]
    predictive = zero if causal_learning else torch.stack(losses).mean()
    causal_counts = None
    if causal_learning:
        distributions, causal_counts = causal_replay_distributions(engine, score_state(state), facts)
        predictive = torch.stack([-predictive_score(engine.model, d, y).mean()
                                  for d, y in zip(distributions, labels)]).mean()
    # Normalize by the original query count, so weak/absent transfer never
    # receives an enlarged weight merely because few queries qualified.
    shared = sum(compression, zero)/len(facts)
    distinction = zero
    if schema >= Revision.RESPONSE_DISTINCTIONS and len(facts) > 1:
        scores = conditional_response_scores(engine.model, distributions, torch.cat(labels), shared_base=True)
        distinction = conditional_response_loss(scores)/labels[0].shape[-1]
    return predictive+shared+distinction, dict(queries=len(facts), innovation_used=bool(admitted),
        compressed=compressed, predictive_loss=float(predictive.detach()),
        **({'causal_support_counts': causal_counts,
            'adaptation': 'strict earlier real supports; original differentiable conditional revision'}
           if causal_counts is not None else {}),
        shared_compression_loss=float(shared.detach()),
        conditional_response_loss=float(distinction.detach()),
        **distill_diag,
        scope=('cross-context contrast-gated slow-weight distillation; local quirks stay in fast cognitive offloading'
               if contrast_gating else
               ('strict earlier-support adaptation at current parameters; later real revision compresses useful structure'
                if causal_learning else 'same actual revision; identity-held-out old real queries and original shared prior')))
