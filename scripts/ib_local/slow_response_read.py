"""Use validated slow response predictions before fitting the response relation."""
from __future__ import annotations

from dataclasses import replace
import json
import math

import torch
from torch.nn import functional as F
from scripts.ib_local.revision_rules import Revision, issued_revision, revision_of


def scope(engine, state):
    schema = revision_of(engine)
    if (schema < Revision.VALIDATED_READ or
            getattr(engine, 'causal_use_arm', None) != 'C2' or
            getattr(getattr(engine, 'world', None), 'event_world_v21', None) is None or
            state.binding is None or state.identity <= 0 or
            getattr(engine.model, '_causal_archive', None) is None):
        return None
    participant = (state.binding_premises or {}).get('participant_id')
    if not participant:
        return None
    if schema >= Revision.FAMILY_REOPEN:
        from scripts.ib_local.selective_inheritance import _resolve_law_family_id, _resolve_relation_family
        archive = engine.model._causal_archive
        fam_id = None
        if state.inheritance is not None and state.inheritance[1] >= 0:
            fam_id = _resolve_law_family_id(archive, state)
        if fam_id is None:
            fam_id = _resolve_relation_family(archive, state.identity)
        owner = ['family', int(fam_id)]
    else:
        owner = ['relation', state.identity, state.generation]
        if state.inheritance is not None:
            parent, version = state.inheritance[0]
            owner = [parent, version]
    return dict(key='slow_response:' + json.dumps([owner, participant, state.binding.port.value]),
                member=state.binding.identity, participant=participant)


def _saved(engine, route):
    archive = engine.model._causal_archive
    witnesses = archive._meta(route['key'], [])
    veto = archive._meta(route['key'] + ':' + route['member'])
    return witnesses, veto


def _coverage_envelope(model, state, source, actions, witnesses, *, schema: int = 0):
    # The real episode must still support this binding. A shared scope key
    # alone conveys neither applicability nor coverage of new candidate actions.
    facts = {f.fact_id: f for f in state.constraints + state.inherited
             if f.observed and not f.encoded}
    active_pairs = [(w, facts[w['episode']]) for w in witnesses if w['episode'] in facts]
    active_ws = [w for w, _ in active_pairs]
    anchors = [f for _, f in active_pairs]
    members = {w['member'] for w in active_ws}
    max_resp = max((float(w.get('response_error', 0.0)) for w in active_ws), default=0.0)
    max_val = max((float(w.get('value_error', 0.0)) for w in active_ws), default=0.0)
    if len(members) < 2:
        return False, max_resp, max_val, None
    known_source = torch.cat([f.source for f in anchors])
    known_action = torch.cat([f.action - f.source for f in anchors])
    delta = actions - source
    threshold = model.memory.threshold
    raw_s = F.cosine_similarity(source[:, None], known_source[None], dim=-1)
    raw_a = F.cosine_similarity(delta[:, None], known_action[None], dim=-1)
    raw_exact_a = (delta[:, None] == known_action[None]).all(-1)
    if schema < Revision.OPERATOR_ENVELOPE:
        match_source = raw_s >= threshold
        match_action = (raw_a >= threshold) | raw_exact_a
        covered = bool((match_source & match_action).any(-1).all())
        return covered, max_resp, max_val, None
    sim_s = raw_s
    sim_a = raw_a
    enc_exact_a = torch.zeros_like(raw_exact_a)
    basis = getattr(model, 'relation_basis', None)
    if (hasattr(model, 'encoder') and basis is not None
            and getattr(basis, 'schema', 1) >= 2 and hasattr(basis, 'log_relevance')):
        from scripts.ib_local.causal_relation_program import Port, is_response_port
        with torch.no_grad():
            eps = torch.finfo(source.dtype).eps
            enc_s = model.encoder(source)
            enc_a = model.encoder(actions)
            enc_da = enc_a - enc_s
            enc_ks = model.encoder(known_source)
            enc_ka = model.encoder(torch.cat([f.action for f in anchors])) - enc_ks
            p_s = (F.softplus(basis.log_relevance[0]) + eps).sqrt().to(enc_s)
            p_a = (F.softplus(basis.log_relevance[1]) + eps).sqrt().to(enc_da)
            all_obs = [f for f in state.constraints + state.inherited
                       if is_response_port(f.kind) and f.observed and not f.encoded]
            if len(all_obs) >= 2 and hasattr(model, 'long_predictor') and hasattr(model, 'mother_from_boundary'):
                try:
                    from scripts.ib_local.causal_relation_program import _bound_evidence_design
                    from scripts.ib_local.learnable_precision_scales import effective_ridge
                    ox, oy = _bound_evidence_design(model, all_obs, Port.MOTHER, False, False)
                    if len(ox) >= 2 and bool(torch.isfinite(ox).all()) and bool(torch.isfinite(oy).all()):
                        ridge_val = effective_ridge(model, getattr(model, 'causal_relation_ridge', 0.1))
                        ridge_f = float(ridge_val.detach()) if torch.is_tensor(ridge_val) else float(ridge_val)
                        gram = ox @ ox.T + ridge_f * torch.eye(len(ox), device=ox.device, dtype=ox.dtype)
                        w_j = ox.T @ torch.linalg.solve(gram, oy)
                        if bool((oy - ox @ w_j).square().sum() < oy.square().sum()):
                            d = enc_s.shape[-1]
                            g_s_sq = w_j[:d].square().sum(-1)
                            g_a_sq = w_j[d:2 * d].square().sum(-1)
                            if w_j.shape[0] >= 3 * d:
                                mod_sq = w_j[2 * d:3 * d].square().sum(-1)
                                g_s_sq = g_s_sq + mod_sq
                                g_a_sq = g_a_sq + mod_sq
                            if float(g_s_sq.sum()) > float(eps) * d:
                                g_s = (g_s_sq + eps).sqrt().to(p_s)
                                p_s = p_s * (g_s / g_s.mean().clamp_min(eps))
                            if float(g_a_sq.sum()) > float(eps) * d:
                                g_a = (g_a_sq + eps).sqrt().to(p_a)
                                p_a = p_a * (g_a / g_a.mean().clamp_min(eps))
                except Exception:
                    pass
            sub_s = F.cosine_similarity((enc_s * p_s)[:, None], (enc_ks * p_s)[None], dim=-1)
            sub_a = F.cosine_similarity((enc_da * p_a)[:, None], (enc_ka * p_a)[None], dim=-1)
            sim_s = torch.maximum(raw_s, sub_s)
            sim_a = torch.maximum(raw_a, sub_a)
            enc_exact_a = (enc_da[:, None] == enc_ka[None]).all(-1)
            match_source = sim_s >= threshold
            match_action = (sim_a >= threshold) | raw_exact_a | enc_exact_a
            covered = bool((match_source.any(-1) & match_action.any(-1)).all())
    else:
        match_source = raw_s >= threshold
        match_action = (raw_a >= threshold) | raw_exact_a
        covered = bool((match_source & match_action).any(-1).all())
    if schema < Revision.FAMILY_REOPEN or not covered:
        return covered, max_resp, max_val, None
    if schema >= Revision.ACTIVE_SECOND_CONTACT and hasattr(model, 'encoder'):
        all_obs = [
            f.outcome.detach().reshape(1, -1)
            for f in (state.constraints + state.inherited)
            if f.observed and not f.encoded and getattr(f, 'outcome', None) is not None
        ]
        anc_obs = [
            f.outcome.detach().reshape(1, -1)
            for f in anchors
            if getattr(f, 'outcome', None) is not None
        ]
        if len(all_obs) >= 2 and len(anc_obs) >= 2:
            with torch.no_grad():
                all_y = model.encoder(torch.cat(all_obs, dim=0)).float()
                anc_y = model.encoder(torch.cat(anc_obs, dim=0)).float()
                all_max_d2 = float(torch.cdist(all_y, all_y).square().max().item())
                anc_max_d2 = float(torch.cdist(anc_y, anc_y).square().max().item())
            if all_max_d2 > 1e-4 and anc_max_d2 < 0.25 * all_max_d2:
                return False, max_resp, max_val, None
    cov_mask = (match_source | match_action).any(dim=0)
    covered_ws = [active_ws[j] for j in range(len(active_ws)) if bool(cov_mask[j])] or active_ws
    local_val = max((float(w.get('value_error', 0.0)) for w in covered_ws), default=0.0)
    sorted_resp = sorted(float(w.get('response_error', 0.0)) for w in active_ws)
    n_w = len(sorted_resp)
    med_resp = sorted_resp[-1] if n_w <= 2 else 0.5 * (sorted_resp[(n_w - 1) // 2] + sorted_resp[n_w // 2])
    exact_bonus = (raw_exact_a | enc_exact_a).to(sim_s.dtype)
    score = sim_s + sim_a + exact_bonus
    per_cand_resp = []
    for c in range(len(actions)):
        j_star = int(score[c].argmax().item())
        anchor_err = float(active_ws[j_star].get('response_error', 0.0))
        local_center = med_resp if n_w <= 2 else 0.5 * (min(anchor_err, med_resp) + med_resp)
        per_cand_resp.append(1.25 * local_center)
    return True, max(per_cand_resp, default=0.0), local_val, per_cand_resp


def covers(model, state, source, actions, witnesses, *, schema: int = 0):
    covered, _, _, _ = _coverage_envelope(model, state, source, actions, witnesses, schema=schema)
    return covered


def slow_response(model, source, actions, momentum, ridge):
    from scripts.ib_local.causal_relation_program import relation_features
    from scripts.ib_local.learnable_precision_scales import effective_ridge

    z, a = model.encoder(source), model.encoder(actions)
    base = model.long_predictor(torch.cat((z, a), -1))
    if momentum is not None:
        base = base + model.momentum_to_boundary(momentum)
    mean = base + model.mother_from_boundary(base)
    query = relation_features(model, z, a)
    ridge = effective_ridge(model, ridge)
    leverage = query.square().sum(-1) / ridge
    noise = model.relation_basis.noise(mother=True)
    return dict(mean=mean, base=mean, prior_base=base, query=query, x=query[:0], y=mean[:0],
                scale2=(1 + leverage[:, None]) * noise, leverage=leverage, noise=noise,
                df=2., ridge=ridge, slots=torch.empty(0, dtype=torch.long, device=query.device),
                bound_evidence=0)


def _margin(values):
    if values.numel() < 2 or not bool(values.isfinite().all()):
        return 0.
    top = values.topk(2).values
    return float(top[0] - top[1])


def plan(engine, state, source, actions, momentum, reward_valid):
    """Return the real decision path and a bounded pre-world validation packet."""
    from scripts.ib_local.causal_relation_program import compose, imagine

    model = engine.model
    kwargs = dict(ridge=engine.relation_ridge, reward_valid=reward_valid, momentum=momentum)
    route = scope(engine, state)
    if route is None:
        return imagine(model, state, source, actions, **kwargs), None
    slow = slow_response(model, source, actions, momentum, engine.relation_ridge)
    path = compose(model, state, source, actions, **kwargs, response_read=slow)
    values = engine.gamma * path['value']
    witnesses, veto = _saved(engine, route)
    inherited_veto = state.inheritance is not None and state.inheritance[1] < 0
    relevant = {f.fact_id for f in state.constraints + state.inherited}
    witnesses = [w for w in witnesses if w['episode'] in relevant]
    valid = bool(path['continuation']['support'].all())
    schema = revision_of(engine)
    covered, response_error, value_error, per_cand_resp = _coverage_envelope(
        model, state, source, actions, witnesses, schema=schema)
    use_slow = (valid and veto is None and not inherited_veto and bool(witnesses) and
                _margin(values) > 2 * value_error and covered)
    check = dict(**route, mode='direct_slow' if use_slow else 'full',
                 issued=int(engine.autonomous_event_clock), issued_revision=schema,
                 slow=slow['mean'], values=values,
                 valid=valid, response_error=response_error)
    if schema >= Revision.FAMILY_REOPEN and per_cand_resp is not None:
        check['response_errors'] = per_cand_resp
    if schema >= Revision.FAMILY_REOPEN:
        check['inherited_veto'] = bool(inherited_veto)
        obs_outcomes = [
            f.outcome.detach().reshape(1, -1)
            for f in (state.constraints + state.inherited)
            if f.observed and not f.encoded and getattr(f, 'outcome', None) is not None
        ]
        if obs_outcomes:
            check['anchor_outcomes'] = torch.cat(obs_outcomes[-16:], dim=0).clone()
    if schema >= Revision.CHOICE_CONTRAST:
        check.update(
            source=source[:1].detach().clone(),
            actions=actions.detach().clone(),
            momentum=(None if momentum is None else momentum.detach().clone()),
            reward_valid=(None if reward_valid is None else reward_valid.detach().clone()),
            state=replace(state, organization=None),
        )
    if schema >= Revision.OPERATOR_ENVELOPE:
        check['prior_base'] = slow['prior_base']
    if use_slow:
        zero = values.new_zeros(values.shape)
        return dict(path=path, hypotheses=slow['mean'][:, None], expected_after_value=path['value'],
                    future_delta=zero, information=zero, shadow_state_shift=zero,
                    slow_response_read=dict(tier='direct_slow', response_fits_skipped=1,
                                            counterfactual_rollout_skipped=True)), check
    full = imagine(model, state, source, actions, **kwargs)
    full['slow_response_read'] = dict(tier='external_probe' if veto is not None or inherited_veto else 'full',
                                      response_fits_skipped=0, counterfactual_rollout_skipped=False)
    check['full'] = full['path']['mother']['mean']
    if schema >= Revision.OPERATOR_ENVELOPE:
        check['full_path_values'] = engine.gamma * full['path']['value']
    return full, check


def issue(engine, record, planned):
    packet = planned.get('slow_response_validation')
    if packet is None or not packet['valid']:
        return None
    selected = int(record['choice'])
    encoder = engine.model.encoder
    schema = issued_revision(packet, engine)
    check = {k: packet[k] for k in ('key', 'member', 'participant', 'mode', 'issued', 'response_error')}
    check['issued_revision'] = schema
    if schema >= Revision.FAMILY_REOPEN:
        per_cand = packet.get('response_errors')
        if per_cand is not None and 0 <= selected < len(per_cand):
            check['response_error'] = float(per_cand[selected])
        if 'prior_base' in packet:
            check['prior_base'] = packet['prior_base'][selected].detach().clone()
        check['inherited_veto'] = bool(packet.get('inherited_veto', False))
        if 'anchor_outcomes' in packet:
            check['anchor_outcomes'] = packet['anchor_outcomes']
    check.update(slow=packet['slow'][selected].detach().clone(),
                 encoder=encoder.weight.detach().clone(),
                 bias=None if encoder.bias is None else encoder.bias.detach().clone())
    if packet['mode'] == 'full':
        values, full_values = packet['values'], packet['full_values']
        if not bool(full_values.isfinite().all()):
            return None
        agree = bool(_margin(values) > 0 and int(values.argmax()) == int(full_values.argmax()) == selected)
        if schema < Revision.CHOICE_CONTRAST:
            if not agree:
                return None
            check.update(full=packet['full'][selected].detach().clone(),
                         value_error=float((values - full_values).abs().max()))
            return check
        check['witness_eligible'] = agree
        if agree:
            ref_vals = (packet['full_path_values']
                        if schema >= Revision.OPERATOR_ENVELOPE and packet.get('full_path_values') is not None
                        else full_values)
            check.update(full=packet['full'][selected].detach().clone(),
                         value_error=float((values - ref_vals).abs().max()))
            if schema >= Revision.OPERATOR_ENVELOPE and 'prior_base' in packet:
                check.update(slow_margin=float(_margin(values)),
                             prior_base=packet['prior_base'][selected].detach().clone())
        if len(full_values) >= 2 and 'actions' in packet and 'source' in packet:
            others = [i for i in range(len(full_values)) if i != selected]
            runner = max(others, key=lambda i: (float(full_values[i]), float(values[i])))
            mom = packet.get('momentum')
            check['choice_contrast'] = dict(
                chosen_idx=selected,
                runner_idx=runner,
                source=packet['source'][:1].detach().clone(),
                chosen_action=packet['actions'][selected:selected + 1].detach().clone(),
                runner_action=packet['actions'][runner:runner + 1].detach().clone(),
                momentum=(None if mom is None else mom[:1].detach().clone()),
                reward_valid=packet.get('reward_valid'),
                state=packet.get('state'),
                slow_chosen=packet['slow'][selected:selected + 1].detach().clone(),
                slow_runner=packet['slow'][runner:runner + 1].detach().clone(),
                full_chosen=packet['full'][selected:selected + 1].detach().clone(),
                full_runner=packet['full'][runner:runner + 1].detach().clone(),
                slow_pair=[float(values[selected]), float(values[runner])],
                full_pair=[float(full_values[selected]), float(full_values[runner])],
                agreed=agree,
            )
        elif not agree:
            return None
        if schema >= Revision.EARLIER_CONTRAST and 'choice_contrast' in check:
            _bind_earlier_contrast(engine, check)
    return check


def _contrast_scope(receipt):
    # Local relation versions are mutable. A frozen parent/version can be
    # shared across distinct bindings without equating their local versions.
    state = receipt['choice_contrast']['state']
    if state is None or state.binding is None:
        return None
    inheritance = state.inheritance
    if inheritance is not None:
        if inheritance[1] < 0:
            return None
        owner = ('parent', *inheritance[0])
    else:
        owner = ('relation', state.identity, state.generation)
    return (*owner, receipt['participant'], state.binding.port.value)


@torch.no_grad()
def _bind_earlier_contrast(engine, receipt):
    """Freeze the early and new predictions in the same pre-arrival frame."""
    from scripts.ib_local.causal_relation_program import mechanism

    fresh = ((getattr(engine, 'causal_use_pending', None) or {}).get('finite') or {}).get('fresh')
    scope = _contrast_scope(receipt)
    if scope is None or fresh is None:
        return
    late = receipt['choice_contrast']
    archive = engine.model._causal_archive
    candidates = []
    for key, earlier in getattr(engine, '_slow_choice_carry', {}).items():
        if (earlier['episode'] not in fresh['cut'] or earlier['member'] == receipt['member']
                or earlier['issued'] >= receipt['issued']):
            continue
        old = earlier['choice']
        if (torch.allclose(old['source'], late['source'], atol=1e-5)
                and torch.allclose(old['chosen_action'], late['chosen_action'], atol=1e-5)):
            continue
        origin = earlier.get('origin_scope')
        if origin is None and scope[:2] == ('parent', earlier['member']):
            # Migrate a carried receipt from the earlier s19 snapshot using
            # the actual episode's admission version, not the current head.
            version = archive.db.execute(
                'SELECT question_version FROM unknown_turns WHERE episode_id=? AND unknown_id=?',
                (int(earlier['episode'].split(':', 1)[1]), earlier['member']),
            ).fetchone()
            if version is not None:
                origin = ('parent', earlier['member'], version[0] + 1, *key[-2:])
        same_parent = earlier.get('issued_scope', key) == scope
        if (origin == scope or same_parent) and archive._meta(earlier['key'] + ':' + earlier['member']) is None:
            candidates.append((origin == scope, earlier['issued'], key, earlier))
    if not candidates:
        return
    _, _, key, earlier = max(candidates, key=lambda candidate: candidate[:2])
    old = earlier['choice']
    early = mechanism(engine.model, old['state'], old['source'], old['chosen_action'],
                      ridge=engine.relation_ridge,
                      momentum=old['momentum'],
                      exclude_fact=earlier['episode'])
    receipt['earlier_contrast'] = dict(
        episode=earlier['episode'], event=earlier['event'], carry_key=key,
        mean=early['mean'][:1].detach().clone(),
    )


@torch.no_grad()
def delayed_write(engine, target, facts, receipt):
    """Reinstate one earlier decision only after an independent linked arrival."""
    from scripts.ib_local.causal_relation_program import Evidence, Port, log_score
    from scripts.ib_local.relation_retention_use import finish_fresh
    from scripts.ib_local.shared_response_write import prepare

    linked = getattr(engine, '_event_slow_reply', None)
    if linked is None:
        return None
    paired = receipt.get('earlier_contrast')
    if paired is None:
        return None
    key = paired['carry_key']
    earlier = getattr(engine, '_slow_choice_carry', {}).get(key)
    if (earlier is None or earlier['event'] != paired['event']
            or earlier['event'] == linked.event_id):
        return None
    archive = engine.model._causal_archive
    for item in (earlier, receipt):
        veto = archive._meta(item['key'] + ':' + item['member'])
        if veto is not None and item['issued'] <= veto:
            return None
    fresh = engine.causal_use_pending['finite']['fresh']
    if fresh is None or earlier['episode'] not in fresh['cut']:
        return None
    assessment = finish_fresh(engine, fresh, target)
    if not assessment['benefits'].get(earlier['episode'], 0.) > 0.:
        return None
    # In the later issuance frame, remove the early outcome from the later
    # row before testing whether each response belongs to its own condition.
    # Both predictions precede the new response. Neither uses either
    # response as explicit support. The weights can reflect earlier learning.
    cutoff = fresh['cut'][earlier['episode']]
    old = earlier['choice']
    late = receipt['choice_contrast']
    targets = F.linear(torch.cat((earlier['target'], target.reshape(1, -1))),
                       fresh['encoder'], fresh['bias'])
    early_dist = dict(cutoff, mean=paired['mean'])
    pair_score = log_score(early_dist, targets) - log_score(cutoff, targets)
    if not bool(torch.isfinite(pair_score).all() and pair_score[0] > pair_score[1]):
        return None
    anchors = (Evidence(old['source'], old['chosen_action'], earlier['target'], Port.MOTHER, True),
               Evidence(late['source'], late['chosen_action'], target.reshape(1, -1), Port.MOTHER, True))
    held = tuple(f for f in facts if f.fact_id != earlier['episode'])
    # The residual itself is re-encoded after the native projection. Use the
    # pre-arrival scalar precision for that penalty in the new coordinates.
    scale = cutoff['scale2'].mean()
    dists = [dict(mean=y.reshape(1, -1), scale2=scale) for y in targets]
    return prepare(anchors + held, dists, [0, 1],
                   choice=dict(old, actual_target=earlier['target']),
                   write_mode=getattr(engine, 'shared_response_write_mode', 'coupled'),
                   delayed=(key, earlier['event'], linked.event_id))


def _retain_contrast(engine, receipt, target, event, episode, member_version):
    choice = receipt.get('choice_contrast')
    if choice is None or choice['state'] is None or choice['state'].binding is None:
        return False
    slow_gap = choice['slow_pair'][0] - choice['slow_pair'][1]
    full_gap = choice['full_pair'][0] - choice['full_pair'][1]
    if not (math.isfinite(slow_gap) and math.isfinite(full_gap) and full_gap > 0. >= slow_gap):
        return False
    scope = _contrast_scope(receipt)
    if scope is None:
        return False
    origin = (None if member_version is None else
              ('parent', receipt['member'], int(member_version), *scope[-2:]))
    key = scope if origin is None else origin
    carry = vars(engine).setdefault('_slow_choice_carry', {})
    prior = carry.get(key)
    if prior is not None:
        if prior['event'] == event or prior['issued'] >= receipt['issued'] or 'earlier_contrast' in receipt:
            return False
        del carry[key]
    capacity = engine.model.memory.topk
    if capacity < 1:
        return False
    if len(carry) >= capacity:
        del carry[next(iter(carry))]
    carry[key] = dict(choice=choice, target=target.reshape(1, -1).detach().clone(),
                        event=event, episode=f'episode:{episode}', issued=receipt['issued'],
                        member=receipt['member'], key=receipt['key'], origin_scope=origin,
                        issued_scope=scope)
    return True


def _contrast_branch_flipped(pred: torch.Tensor, actual: torch.Tensor, anchor_outcomes: torch.Tensor | None,
                             encoder_w: torch.Tensor, encoder_b: torch.Tensor | None) -> bool:
    if anchor_outcomes is None or len(anchor_outcomes) < 2:
        return False
    y_anc = F.linear(anchor_outcomes.to(encoder_w.device, dtype=encoder_w.dtype), encoder_w, encoder_b).float()
    p = pred.reshape(-1).float()
    a = actual.reshape(-1).float()
    k_p = int((y_anc - p[None, :]).square().sum(-1).argmin().item())
    k_a = int((y_anc - a[None, :]).square().sum(-1).argmin().item())
    if k_p == k_a:
        return False
    y_pos, y_neg = y_anc[k_p], y_anc[k_a]
    v = y_pos - y_neg
    v_sq = float(v.square().sum().item())
    if v_sq <= 1e-6:
        return False
    m = 0.5 * (y_pos + y_neg)
    t_p = 2.0 * float(((p - m) * v).sum().item()) / v_sq
    t_a = 2.0 * float(((a - m) * v).sum().item()) / v_sq
    a_dist_sq = float((a - y_neg).square().sum().item())
    return bool(t_p > 0.01 and t_a < -0.25 and a_dist_sq <= 0.5 * v_sq)


@torch.no_grad()
def settle(engine, receipt, target, *, event, finite, member_version=None):
    """Advance eligibility only from an actual, paid-for-by-experience reply."""
    actual = F.linear(target.reshape(1, -1), receipt['encoder'], receipt['bias'])[0]
    error = float((actual - receipt['slow']).square().mean().sqrt())
    if not math.isfinite(error) or not finite.get('verified'):
        return None
    archive = engine.model._causal_archive
    witnesses, veto = _saved(engine, receipt)
    veto_key = receipt['key'] + ':' + receipt['member']
    schema = issued_revision(receipt, engine)
    contrast_flipped = False
    if schema >= Revision.FAMILY_REOPEN:
        contrast_flipped = _contrast_branch_flipped(
            receipt['slow'], actual, receipt.get('anchor_outcomes'), receipt['encoder'], receipt['bias'])
    if receipt['mode'] == 'direct_slow':
        base_error = None
        correction_degraded = False
        if schema >= Revision.FAMILY_REOPEN and receipt.get('prior_base') is not None:
            base_error = float((actual - receipt['prior_base'].reshape(-1)).square().mean().sqrt())
            correction_degraded = error > base_error + 1e-4
        contradicted = (
            error > receipt['response_error']
            or correction_degraded
            or contrast_flipped
            or not finite.get('evidence_admitted')
        )
        if contradicted:
            with archive.db:
                archive._set_meta(veto_key, int(engine.autonomous_event_clock))
                archive._set_meta(receipt['key'], [w for w in witnesses if w['member'] != receipt['member']])
        out_fast = dict(event=event, response_error=error, counterexample=contradicted)
        if schema >= Revision.FAMILY_REOPEN:
            out_fast['base_error'] = base_error
            out_fast['correction_degraded'] = bool(correction_degraded)
            out_fast['contrast_flipped'] = bool(contrast_flipped)
        return out_fast
    cc = receipt.get('choice_contrast')
    full_pred = receipt.get('full')
    if full_pred is None and cc is not None:
        full_pred = cc.get('full_chosen')
    full_error = (float((actual - full_pred.reshape(-1)).square().mean().sqrt())
                  if full_pred is not None else float('inf'))
    witness_eligible = bool(receipt.get('witness_eligible', True))
    episode = finite.get('observed_episode')
    base_error = None
    envelope_ok = False
    if schema >= Revision.OPERATOR_ENVELOPE:
        prior_base = receipt.get('prior_base')
        if prior_base is not None:
            base_error = float((actual - prior_base.reshape(-1)).square().mean().sqrt())
        slow_margin = float(receipt.get('slow_margin', 0.0))
        val_err = float(receipt.get('value_error', float('inf')))
        envelope_ok = (
            math.isfinite(val_err) and math.isfinite(slow_margin)
            and val_err < 0.5 * slow_margin
            and (
                (error <= full_error * 1.25 + 1e-6 and (base_error is None or error <= base_error + 1e-6))
                or (
                    base_error is not None
                    and error < base_error - 1e-4
                    and error <= 0.5 * (base_error + full_error) + 1e-6
                )
            )
        )
        if schema >= Revision.FAMILY_REOPEN:
            no_degrade = base_error is None or error <= base_error + 1e-6
            error_ok = ((error <= full_error) and no_degrade) or envelope_ok
        else:
            error_ok = (error <= full_error) or envelope_ok
    else:
        error_ok = (error <= full_error)
    qualified = (witness_eligible and 'full' in receipt and episode is not None and
                 finite.get('evidence_admitted') and error_ok and
                 (veto is None or receipt['issued'] > veto) and
                 (schema < Revision.FAMILY_REOPEN or (not contrast_flipped and not receipt.get('inherited_veto', False))))
    if qualified and not any(w['event'] == event for w in witnesses):
        witness = dict(event=event, member=receipt['member'], episode=f'episode:{episode}',
                       response_error=error, value_error=receipt['value_error'])
        kept_ws = ([w for w in witnesses if w.get('member') != receipt['member']]
                   if schema >= Revision.FAMILY_REOPEN else list(witnesses))
        with archive.db:
            archive._set_meta(receipt['key'], (kept_ws + [witness])[-engine.model.memory.topk:])
            archive._set_meta(veto_key, None)
    out = dict(event=event, response_error=error, full_error=full_error, qualified=bool(qualified))
    if schema >= Revision.OPERATOR_ENVELOPE:
        out['base_error'] = base_error
        out['envelope_qualified'] = bool(qualified and envelope_ok and error > full_error)
    if schema >= Revision.FAMILY_REOPEN:
        out['contrast_flipped'] = bool(contrast_flipped)
    if cc is not None:
        out['choice_contrast_verified'] = dict(
            agreed=bool(cc.get('agreed', False)),
            slow_pair=cc.get('slow_pair'),
            full_pair=cc.get('full_pair'),
            slow_better_or_equal=bool(error <= full_error),
        )
    if 'earlier_contrast' in receipt:
        out['earlier_contrast_event'] = receipt['earlier_contrast']['event']
    if (schema >= Revision.EARLIER_CONTRAST
            and episode is not None and finite.get('evidence_admitted')
            and (veto is None or receipt['issued'] > veto)):
        out['contrast_carried'] = _retain_contrast(engine, receipt, target, event, episode, member_version)
    return out
