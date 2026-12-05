"""One-step value of checking inherited support on a continuing application."""
from __future__ import annotations

from dataclasses import replace
import json
import math

import torch
from torch.nn import functional as F

from scripts.ib_local.causal_relation_program import (Port, compose, infer_role, is_response_port,
                                                      transported_actions)
from scripts.ib_local.revision_rules import Revision, revision_of


KEY = 'selective_inheritance'
COMMON = 'shared_response_support'


def ensure_family_index(archive):
    if getattr(archive, '_shared_probe_index', False):
        return
    archive.db.execute("""CREATE INDEX IF NOT EXISTS unknown_application_scope
        ON unknown_bindings(json_extract(payload, '$.application.origin'),
                            json_extract(payload, '$.application.version'),
                            json_extract(payload, '$.participant_id'), touched DESC, id)
        WHERE json_extract(payload, '$.application.origin') IS NOT NULL""")
    archive._shared_probe_index = True


def ensure_law_family_index(archive):
    if getattr(archive, '_law_family_index', False):
        return
    archive.db.execute("""CREATE INDEX IF NOT EXISTS relation_law_family
        ON relation_program(json_extract(payload, '$.family'), relation_id)""")
    archive._law_family_index = True


def _has_table(db, name):
    return bool(db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone())


def ensure_unknown_relation_index(archive):
    if getattr(archive, '_unknown_rel_index', False) or not _has_table(archive.db, 'unknown_bindings'):
        return
    archive.db.execute("""CREATE INDEX IF NOT EXISTS unknown_prior_relation
        ON unknown_bindings(json_extract(payload, '$.transfer_prior_relation'),
                            COALESCE(json_extract(payload, '$.participant_id'),
                                     json_extract(payload, '$.receiver'), 'mother'),
                            touched DESC, id)""")
    archive._unknown_rel_index = True


def _resolve_relation_family(archive, rel):
    rel = int(rel)
    engine = getattr(archive, 'engine', None)
    bank = getattr(getattr(engine, 'model', None), 'causal_relations', None)
    if bank is not None and hasattr(bank, 'family'):
        matches = torch.nonzero(bank.identity == rel).flatten()
        if len(matches):
            fam = int(bank.family[int(matches[0])])
            if fam:
                return fam
    if _has_table(archive.db, 'relation_program'):
        row = archive.db.execute(
            "SELECT json_extract(payload, '$.family') FROM relation_program WHERE relation_id=?",
            (rel,),
        ).fetchone()
        if row is not None and row[0] is not None:
            return int(row[0]) or rel
    return rel


def _resolve_law_family_id(archive, state):
    if getattr(state, 'inheritance', None) is None:
        return None
    parent_id, _ = state.inheritance[0]
    if isinstance(parent_id, str) and parent_id.startswith('family:'):
        return int(parent_id.split(':', 1)[1])
    rel = None
    if _has_table(archive.db, 'unknown_bindings'):
        from scripts.ib_local.shared_unknown_bindings import _row
        prow = _row(archive, parent_id)
        if prow is not None:
            rel = prow['payload'].get('transfer_prior_relation')
    if rel is None:
        rel = (getattr(state, 'binding_premises', None) or {}).get('transfer_prior_relation')
    if rel is None and isinstance(getattr(state, 'identity', None), int):
        rel = int(state.identity)
    if rel is None:
        return None
    return _resolve_relation_family(archive, rel)


def _family_common_key(fam_id, participant):
    return f'{COMMON}:family:{int(fam_id)}:{str(participant)}'


def _get_family_common(archive, fam_id, participant):
    if not _has_table(archive.db, 'meta'):
        return None
    row = archive.db.execute(
        'SELECT value FROM meta WHERE key=?',
        (_family_common_key(fam_id, participant),),
    ).fetchone()
    return None if row is None else json.loads(row[0])


def _set_family_common(archive, fam_id, participant, common):
    archive.db.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    archive.db.execute(
        'INSERT OR REPLACE INTO meta VALUES (?,?)',
        (_family_common_key(fam_id, participant), json.dumps(common)),
    )


def evsi(values, response, prior):
    """values[mode, decision], response[probe, mode, outcome]."""
    weighted = response * prior[None, :, None]
    after = torch.einsum('pmo,md->pod', weighted, values).amax(dim=-1).sum(dim=-1)
    before = (prior @ values).amax()
    return (after - before).clamp_min(0.)


def read_scope(archive, state, payload, facts, application, *, parent_payload=None):
    if revision_of(archive.engine) < Revision.SELECTIVE_INHERITANCE or not facts:
        return replace(state, inherited=facts, inheritance=None)
    key = [application['origin'], application['version']]
    saved = payload.get(KEY) or {}
    odds = float(saved['odds']) if saved.get('parent') == key else 0.
    common = (parent_payload or {}).get(COMMON)
    if (revision_of(archive.engine) >= Revision.VERSIONED_SUPPORT
            and odds >= 0. and common and common['version'] == key[1]
            and ('scopes' not in common or state.binding.identity in common['scopes'])):
        from scripts.ib_local.shared_unknown_bindings import _evidence
        eid = common['episode']
        occupied = {e.fact_id for e in state.constraints + state.extra + facts
                    if is_response_port(e.kind)}
        support_cap = (max(len(state.valid), 64)
                       if revision_of(archive.engine) >= Revision.LAW_CONSOLIDATION
                       else len(state.valid))
        if (f'episode:{eid}' not in occupied and len(occupied) < support_cap
                and archive.db.execute('SELECT 1 FROM episodes WHERE id=?', (eid,)).fetchone()):
            correction = _evidence(archive, eid)[0]
            enriched = facts + (correction,)
            local = saved.get(COMMON) or {}
            odds = float(local['odds']) if local.get('scope') == [*key, eid] else 0.
            return replace(state, inherited=enriched if odds >= 0. else facts,
                           inheritance=(tuple(key), odds, enriched, facts, eid))
    elif (revision_of(archive.engine) >= Revision.FAMILY_PROBE
            and odds >= 0. and getattr(state, 'binding', None) is not None
            and _has_table(archive.db, 'meta')):
        rel = ((parent_payload or {}).get('transfer_prior_relation')
               or payload.get('transfer_prior_relation'))
        fam_id = _resolve_relation_family(archive, rel) if rel is not None else None
        pid = payload.get('participant_id') or payload.get('receiver') or 'mother'
        fam_common = _get_family_common(archive, fam_id, pid) if fam_id is not None else None
        uid = state.binding.identity
        cur_row = (archive.db.execute('SELECT version FROM unknown_bindings WHERE id=?', (uid,)).fetchone()
                   if _has_table(archive.db, 'unknown_bindings') else None)
        cur_ver = None if cur_row is None else int(cur_row[0])
        if (fam_common and cur_ver is not None and uid in fam_common.get('scopes', ())
                and fam_common.get('child_versions', {}).get(uid) == cur_ver):
            from scripts.ib_local.shared_unknown_bindings import _evidence
            eid = int(fam_common['episode'])
            occupied = {e.fact_id for e in state.constraints + state.extra + facts
                        if is_response_port(e.kind)}
            support_cap = max(len(state.valid), 64)
            if (f'episode:{eid}' not in occupied and len(occupied) < support_cap
                    and archive.db.execute('SELECT 1 FROM episodes WHERE id=?', (eid,)).fetchone()):
                correction = _evidence(archive, eid)[0]
                enriched = facts + (correction,)
                local = saved.get(COMMON) or {}
                c_odds = float(local['odds']) if local.get('scope') == [*key, eid] else 0.
                return replace(state, inherited=enriched if c_odds >= 0. else facts,
                               inheritance=(tuple(key), c_odds, enriched, facts, eid))
    return replace(state, inherited=facts if odds >= 0. else (),
                   inheritance=(tuple(key), odds, facts))


def read_family_scope(archive, state, payload, facts, fam_id):
    if revision_of(archive.engine) < Revision.LAW_CONSOLIDATION or not facts:
        return replace(state, inherited=facts, inheritance=None)
    key = [f'family:{fam_id}', None]
    saved = payload.get(KEY) or {}
    odds = float(saved['odds']) if saved.get('parent') == key else 0.
    if (revision_of(archive.engine) >= Revision.FAMILY_PROBE
            and odds >= 0. and getattr(state, 'binding', None) is not None
            and _has_table(archive.db, 'meta')):
        pid = payload.get('participant_id') or payload.get('receiver') or 'mother'
        common = _get_family_common(archive, fam_id, pid)
        uid = state.binding.identity
        cur_row = (archive.db.execute('SELECT version FROM unknown_bindings WHERE id=?', (uid,)).fetchone()
                   if _has_table(archive.db, 'unknown_bindings') else None)
        cur_ver = None if cur_row is None else int(cur_row[0])
        if (common and cur_ver is not None and uid in common.get('scopes', ())
                and common.get('child_versions', {}).get(uid) == cur_ver):
            from scripts.ib_local.shared_unknown_bindings import _evidence
            eid = int(common['episode'])
            occupied = {e.fact_id for e in state.constraints + state.extra + facts
                        if is_response_port(e.kind)}
            support_cap = max(len(state.valid), 64)
            if (f'episode:{eid}' not in occupied and len(occupied) < support_cap
                    and archive.db.execute('SELECT 1 FROM episodes WHERE id=?', (eid,)).fetchone()):
                correction = _evidence(archive, eid)[0]
                enriched = facts + (correction,)
                local = saved.get(COMMON) or {}
                c_odds = float(local['odds']) if local.get('scope') == [*key, eid] else 0.
                return replace(state, inherited=enriched if c_odds >= 0. else facts,
                               inheritance=(tuple(key), c_odds, enriched, facts, eid))
    return replace(state, inherited=facts if odds >= 0. else (),
                   inheritance=(tuple(key), odds, facts))


def _modes(state):
    facts = state.inheritance[2]
    fallback = state.inheritance[3] if len(state.inheritance) > 3 else ()
    return replace(state, inherited=facts), replace(state, inherited=fallback)


def _frozen(d):
    return {k: v.detach().clone() for k, v in d.items()
            if k in ('mean', 'scale2', 'df', 'scale_matrix') and torch.is_tensor(v)} | (
                {'df': d['df']} if not torch.is_tensor(d['df']) else {})


def _scale_diag(d):
    if 'scale2' in d:
        return d['scale2']
    if 'scale_matrix' in d:
        return d['scale_matrix'].diagonal(dim1=-2, dim2=-1)
    raise KeyError('scale2')


def _pooled_variance(shared, local):
    eps = torch.finfo(shared['mean'].dtype).eps
    return 0.5 * (_scale_diag(shared).clamp_min(eps) + _scale_diag(local).clamp_min(eps))


def _bin(shared, local, target):
    mu_s, mu_l = shared['mean'], local['mean']
    diff = mu_s - mu_l
    mid = 0.5 * (mu_s + mu_l)
    v = diff / _pooled_variance(shared, local)
    return ((target - mid) * v).sum(dim=-1) > 0.


def _contact(model, shared, local):
    # A binary partition of real language outcomes, not a binary world. Use the
    # scale-neutral Mahalanobis hyperplane so posterior variance asymmetry
    # cannot collapse both hypotheses onto the same half-space.
    frozen = _frozen(shared), _frozen(local)
    eps = torch.finfo(shared['mean'].dtype).eps
    diff = shared['mean'] - local['mean']
    v = diff / _pooled_variance(shared, local)
    half_d2 = 0.5 * (diff * v).sum(dim=-1)
    nonzero = half_d2 > 1e-12
    positive = []
    for d, sign in ((shared, 1.0), (local, -1.0)):
        if 'scale_matrix' in d:
            proj_var = torch.einsum('...i,...ij,...j->...', v, d['scale_matrix'], v).clamp_min(eps)
        else:
            proj_var = (v.square() * _scale_diag(d).clamp_min(eps)).sum(dim=-1).clamp_min(eps)
        t = (sign * half_d2) / proj_var.sqrt()
        prob = torch.special.ndtr(t.float()).to(t.dtype)
        prob = torch.where(nonzero, prob.clamp(1e-4, 1.0 - 1e-4), prob.new_full(prob.shape, 0.5))
        positive.append(prob)
    p = torch.stack(positive, dim=-1)
    return frozen, torch.stack((1.-p, p), dim=-1)


def _goal_values(engine, state, fact, goal, ridge):
    # Both hypotheses see one executable menu and the same independently
    # retained target. Only access to the parent's evidence differs.
    modes = _modes(state)
    history = modes[0].inherited + state.constraints
    source = fact.source
    options = torch.cat((source, fact.action.to(source), *(
        transported_actions(source, old.source.to(source), old.action.to(source)) for old in history)))
    duplicates = (options[:, None] == options[None, :]).all(-1).tril(-1).any(-1)
    menu = options[~duplicates][:engine.binding_proposal_budget]
    if len(menu) < 2:
        return None
    target = engine.model.encoder(goal.outcome)
    # Match the log-score conversion used by Wood's finite-use continuation.
    return 10. * torch.stack([
        infer_role(engine.model, mode, open_role=Port.ACTION, condition=source,
                   action=source, candidates=menu, observed=target, ridge=ridge)['scores']
        for mode in modes])


def _condition_values(engine, state, fact, goal, ridge):
    """Inverse condition menu for consolidated condition-role siblings."""
    modes = _modes(state)
    history = modes[0].inherited + state.constraints
    source = fact.source
    options = torch.cat((source, *(
        old.source.to(source) for old in history
        if is_response_port(old.kind) and not old.encoded)))
    duplicates = (options[:, None] == options[None, :]).all(-1).tril(-1).any(-1)
    menu = options[~duplicates][:engine.binding_proposal_budget]
    if len(menu) < 2:
        return None
    target = engine.model.encoder(goal.outcome.to(fact.action))
    return 10. * torch.stack([
        infer_role(engine.model, mode, open_role=Port.CONDITION, condition=None,
                   action=fact.action, candidates=menu, observed=target, ridge=ridge)['scores']
        for mode in modes])


def _changes_choice(values):
    if values is None or not bool(values.isfinite().all()):
        return False
    best, indices = values.topk(2, dim=-1)
    return bool((best[:, 0] > best[:, 1]).all() and indices[0, 0] != indices[1, 0])


def _family_decisions(engine, state, opts):
    """Bounded earlier sibling decisions in the issuer's parent/version/participant or law family."""
    from scripts.ib_local.shared_unknown_bindings import _evidence, _supports, _with_constraints
    archive = getattr(getattr(engine, 'model', None), '_causal_archive', None)
    db = None if archive is None else getattr(archive, 'db', None)
    if (db is None or getattr(state, 'binding', None) is None
            or not getattr(state, 'binding_premises', None)
            or not _has_table(db, 'unknown_bindings')):
        return
    parent, version = state.inheritance[0]
    schema = revision_of(engine)
    if len(state.inheritance) != 3 or (schema < Revision.FAMILY_PROBE and version is None):
        return
    ensure_family_index(archive)
    participant = state.binding_premises['participant_id']
    if schema >= Revision.FAMILY_PROBE:
        if not participant or participant == 'open':
            return
        ensure_unknown_relation_index(archive)
        has_ue = _has_table(archive.db, 'unknown_evidence')
        ue_clause = ("AND EXISTS (SELECT 1 FROM unknown_evidence ue WHERE ue.unknown_id = unknown_bindings.id)"
                     if has_ue else "")
        pid_expr = "COALESCE(json_extract(payload, '$.participant_id'), json_extract(payload, '$.receiver'), 'mother')"
        goal_expr = "COALESCE(json_extract(payload, '$.application.goal'), json_extract(payload, '$.anchor'))"
        row_limit = max(int(engine.binding_proposal_budget) * 2, 16)
        role_clause = ("json_extract(payload, '$.role') IN ('action', 'condition')"
                       if schema >= Revision.OPERATOR_GEOMETRY else "json_extract(payload, '$.role') = 'action'")
        rows = []
        seen_ids = {state.binding.identity}
        if version is not None:
            app_rows = archive.db.execute(f"""SELECT id, version, payload FROM unknown_bindings
                WHERE json_extract(payload, '$.application.origin') IS NOT NULL
                  AND json_extract(payload, '$.application.origin') = ?
                  AND json_extract(payload, '$.application.version') = ?
                  AND {pid_expr} = ? AND id <> ?
                  AND {role_clause}
                  AND {goal_expr} LIKE 'episode:%'
                  {ue_clause}
                ORDER BY touched DESC, id LIMIT ?""",
                (parent, version, participant, state.binding.identity, row_limit)).fetchall()
            for r in app_rows:
                if r[0] not in seen_ids:
                    seen_ids.add(r[0])
                    rows.append(r)
        fam_id = _resolve_law_family_id(archive, state)
        if fam_id is not None:
            if _has_table(archive.db, 'relation_program'):
                total_fam_rels = int(archive.db.execute(
                    "SELECT COUNT(*) FROM relation_program WHERE json_extract(payload, '$.family') = ?",
                    (fam_id,),
                ).fetchone()[0])
                if total_fam_rels == 0:
                    fam_rels = [fam_id]
                elif total_fam_rels > 20:
                    anchor_rel = (state.binding_premises or {}).get('transfer_prior_relation') or fam_id
                    fam_rels = [int(anchor_rel)]
                elif _has_table(archive.db, 'relations'):
                    fam_rels = [int(r[0]) for r in archive.db.execute(
                        "SELECT rp.relation_id FROM relation_program rp "
                        "JOIN relations r ON r.id = rp.relation_id "
                        "WHERE json_extract(rp.payload, '$.family') = ? "
                        "ORDER BY r.touched DESC, rp.relation_id DESC LIMIT 16",
                        (fam_id,),
                    ).fetchall()]
                else:
                    fam_rels = [int(r[0]) for r in archive.db.execute(
                        "SELECT relation_id FROM relation_program "
                        "WHERE json_extract(payload, '$.family') = ? "
                        "ORDER BY relation_id DESC LIMIT 16",
                        (fam_id,),
                    ).fetchall()]
            else:
                fam_rels = [fam_id]
            if fam_rels:
                placeholders = ','.join('?' for _ in fam_rels)
                fam_rows = archive.db.execute(f"""SELECT id, version, payload FROM unknown_bindings
                    WHERE id <> ?
                      AND {role_clause}
                      AND {pid_expr} = ?
                      AND {goal_expr} LIKE 'episode:%'
                      AND json_extract(payload, '$.transfer_prior_relation') IN ({placeholders})
                      {ue_clause}
                    ORDER BY touched DESC, id LIMIT ?""",
                    (state.binding.identity, participant, *fam_rels, row_limit)).fetchall()
                for r in fam_rows:
                    if r[0] not in seen_ids:
                        seen_ids.add(r[0])
                        rows.append(r)
                if schema >= Revision.OPERATOR_GEOMETRY and len(rows) < 2 and total_fam_rels <= 20:
                    cross_rows = archive.db.execute(f"""SELECT id, version, payload FROM unknown_bindings
                        WHERE id <> ?
                          AND {role_clause}
                          AND {pid_expr} <> 'open'
                          AND {goal_expr} LIKE 'episode:%'
                          AND json_extract(payload, '$.transfer_prior_relation') IN ({placeholders})
                          {ue_clause}
                        ORDER BY touched DESC, id LIMIT ?""",
                        (state.binding.identity, *fam_rels, row_limit)).fetchall()
                    for r in cross_rows:
                        if r[0] not in seen_ids:
                            seen_ids.add(r[0])
                            rows.append(r)
        if len(rows) < (1 if schema >= Revision.ACTIVE_SECOND_CONTACT else 2):
            return
        grounded = True
    else:
        grounded = schema >= Revision.GROUNDED_BINDINGS
        role_clause = ("AND json_extract(payload, '$.role') = 'action' "
                       "AND json_type(payload, '$.application.goal') = 'text'" if grounded else "")
        rows = archive.db.execute(f"""SELECT id, version, payload FROM unknown_bindings
            WHERE json_extract(payload, '$.application.origin') IS NOT NULL
              AND json_extract(payload, '$.application.origin') = ?
              AND json_extract(payload, '$.application.version') = ?
              AND json_extract(payload, '$.participant_id') = ? AND id <> ?
            {role_clause} ORDER BY touched DESC, id LIMIT ?""",
            (parent, version, participant, state.binding.identity, engine.binding_proposal_budget)).fetchall()
        if len(rows) < (1 if schema >= Revision.ACTIVE_SECOND_CONTACT else 2):
            return
    used = []
    goals = set()
    for child, child_version, payload in rows:
        facts = tuple(f for f in _supports(archive, child) if is_response_port(f.kind))
        if not facts:
            continue
        pl_dict = json.loads(payload)
        sib_role = pl_dict.get('role', 'action')
        fact = max(facts, key=lambda f: (f.stamp, f.fact_id))
        if (torch.equal(fact.source, opts['issuer_source'])
                or any(torch.equal(fact.source, f.source) for f in used)
                or (sib_role != 'condition' and torch.equal(fact.source, fact.action))):
            continue
        sibling = _with_constraints(archive, replace(state, extra=()),
            dict(identity=child, version=child_version, payload=pl_dict))
        if (sibling.inheritance is None or len(sibling.inheritance) != 3 or sibling.inheritance[1] < 0.
                or any(fact.fact_id == f.fact_id for f in sibling.inherited)):
            continue
        held_out = replace(sibling, constraints=tuple(f for f in facts if f.fact_id != fact.fact_id),
                           organization=None, variable_uses=())
        witness = dict(child=child, version=child_version, query=fact.fact_id)
        if grounded:
            premises = sibling.binding_premises
            if schema >= Revision.FAMILY_PROBE:
                goal_id = (premises.get('application') or {}).get('goal') or premises.get('anchor')
            else:
                goal_id = premises['application']['goal']
            if (not isinstance(goal_id, str) or goal_id in goals or not goal_id.startswith('episode:') or
                    goal_id in {f.fact_id for f in facts + sibling.inherited}):
                continue
            try:
                goal = _evidence(archive, int(goal_id.removeprefix('episode:')))[0]
            except (ValueError, IndexError):
                continue
            target = premises['target']
            if (target is None or not goal.observed or goal.encoded or not is_response_port(goal.kind)
                    or not torch.equal(target, goal.outcome.to(target))):
                continue
            values = (_condition_values(engine, held_out, fact, goal, opts['ridge'])
                      if sib_role == 'condition' else
                      _goal_values(engine, held_out, fact, goal, opts['ridge']))
            if values is None:
                continue
            witness['goal'] = goal_id
            if schema >= Revision.OPERATOR_GEOMETRY and premises.get('participant_id'):
                witness['participant'] = premises['participant_id']
        else:
            menu = torch.cat((fact.source, fact.action))
            values = torch.stack([compose(engine.model, mode, fact.source.expand_as(menu), menu,
                ridge=opts['ridge'], reward_valid=opts['reward_valid'])['value'] for mode in _modes(held_out)])
        if _changes_choice(values):
            used.append(fact)
            goals.add(witness.get('goal'))
            yield witness, values
            if schema >= Revision.FAMILY_PROBE and len(used) >= int(engine.binding_proposal_budget):
                break


def _single_witness_calibration_weight(engine, state, facts) -> float:
    """Return multi-witness contrast weight, or single-witness improvement weight for schema >= 23."""
    from scripts.ib_local.causal_relation_program import log_score, mechanism
    from scripts.ib_local.finite_use_value import response_calibration, score_state

    valid_cal = [f for f in (facts or ()) if is_response_port(f.kind) and f.observed and not f.encoded]
    w = 0.0
    if len(valid_cal) >= 2 and all(f.fact_id for f in valid_cal):
        w = float(response_calibration(engine, state, tuple(valid_cal))['weight'])
    if w > 0.0 or revision_of(engine) < Revision.ACTIVE_SECOND_CONTACT or len(valid_cal) != 1:
        return w
    f = valid_cal[-1]
    score_st = score_state(state)
    present = any(
        e is f or (f.fact_id and e.fact_id == f.fact_id)
        for e in (*getattr(score_st, 'constraints', ()), *getattr(score_st, 'inherited', ()))
    )
    if not present:
        score_st = replace(score_st, constraints=(*getattr(score_st, 'constraints', ()), f))
    d = mechanism(engine.model, score_st, f.source, f.action, ridge=engine.relation_ridge)
    z_y = engine.model.encoder(f.outcome).detach()
    frozen_post = {k: (v.detach() if torch.is_tensor(v) else v)
                   for k, v in d.items() if k in ('mean', 'scale2', 'df', 'scale_matrix')}
    frozen_base = dict(frozen_post, mean=d['base'].detach())
    gain = float((log_score(frozen_post, z_y) - log_score(frozen_base, z_y)).mean().item())
    res_rms = float((d['mean'].detach() - d['base'].detach()).square().mean().sqrt().item())
    if math.isfinite(gain) and gain > 1e-3 and res_rms > 1e-3:
        return 0.5 * math.tanh(min(gain, 4.0))
    return 0.0


def _effective_binary_state(engine, state, source, *, single_only: bool = False):
    """Build a binary inherited-vs-local state from a single verified experience if not yet forked."""
    inh = getattr(state, 'inheritance', None) if state is not None else None
    if inh is not None and len(inh) == 3 and float(inh[1]) >= 0.0 and inh[2]:
        return state
    if state is None or revision_of(engine) < Revision.ACTIVE_SECOND_CONTACT:
        return None
    src1 = source[:1]
    prior_facts = tuple(
        f for f in (*getattr(state, 'constraints', ()), *getattr(state, 'inherited', ()))
        if is_response_port(f.kind) and f.observed and not f.encoded
        and not torch.equal(f.source.to(src1), src1)
    )
    if not prior_facts or (single_only and len(prior_facts) != 1):
        return None
    local_only = tuple(
        f for f in getattr(state, 'constraints', ())
        if not is_response_port(f.kind) or torch.equal(f.source.to(src1), src1)
    )
    archive = getattr(engine.model, '_causal_archive', None)
    rel_id = int(getattr(state, 'identity', 0) or 0)
    fam_id = _resolve_relation_family(archive, rel_id) if archive is not None and rel_id > 0 else rel_id
    return replace(state, constraints=local_only, inherited=prior_facts,
                   inheritance=((f'family:{fam_id}', None), 0.0, prior_facts))


def _local_decision_stake(engine, eff_state, source, opts, *, candidate_actions=None):
    """Evaluate binary-mode decision flip on a local action menu when sibling history is sparse."""
    src1 = source[:1]
    menu_items = [src1]
    for f in eff_state.inheritance[2]:
        if not torch.equal(f.source.to(src1), f.action.to(src1)):
            menu_items.append(transported_actions(src1, f.source.to(src1), f.action.to(src1)))
    if candidate_actions is not None and torch.is_tensor(candidate_actions) and len(candidate_actions):
        for i in range(len(candidate_actions)):
            menu_items.append(candidate_actions[i:i+1].to(src1))
    raw_menu = torch.cat(menu_items, dim=0)
    duplicates = (raw_menu[:, None] == raw_menu[None, :]).all(-1).tril(-1).any(-1)
    cap = max(int(getattr(engine, 'binding_proposal_budget', 4) or 4), 4)
    menu = raw_menu[~duplicates][:cap]
    if len(menu) < 2:
        return None
    stake_opts = dict(opts)
    if stake_opts.get('momentum') is not None:
        stake_opts['momentum'] = stake_opts['momentum'][:1].expand(len(menu), -1)
    values = torch.stack([
        compose(engine.model, mode, src1.expand_as(menu), menu, **stake_opts)['value']
        for mode in _modes(eff_state)
    ])
    goal_out = (getattr(eff_state, 'binding_premises', None) or {}).get('goal_outcome')
    flat_values = (float((values[0] - values[1]).abs().max().item()) < 1e-4
                   and float(values[0].std().item()) < 1e-4)
    if (torch.is_tensor(goal_out) or (not _changes_choice(values) and flat_values)) and hasattr(engine.model, 'encoder'):
        if not torch.is_tensor(goal_out):
            witnessed = [f.outcome for f in eff_state.inheritance[2] if getattr(f, 'outcome', None) is not None]
            goal_out = witnessed[-1] if witnessed else None
        if torch.is_tensor(goal_out):
            target = engine.model.encoder(goal_out.to(src1).reshape(1, -1))
            values = 10. * torch.stack([
                infer_role(engine.model, mode, open_role=Port.ACTION, condition=src1,
                           action=src1, candidates=menu, observed=target, ridge=opts['ridge'])['scores']
                for mode in _modes(eff_state)
            ])
    if not _changes_choice(values):
        return None
    last_id = eff_state.inheritance[2][-1].fact_id or 'local_witness'
    meta = dict(
        child=getattr(getattr(eff_state, 'binding', None), 'identity', 'current'),
        version=0,
        query=last_id,
        local_stake=True,
    )
    return meta, values


def _collect_contact_family(engine, eff_state, source, opts, *, candidate_actions=None):
    family = list(_family_decisions(engine, eff_state, dict(opts, issuer_source=source[:1])))
    if len(family) < 2:
        stake = _local_decision_stake(engine, eff_state, source, opts, candidate_actions=candidate_actions)
        if stake is not None:
            family.append(stake)
    return family


def _reduce_contact_gain(family, response, prior):
    if not family:
        return response.new_zeros(len(response)), []
    if len(family) >= 2 and all(not w.get('local_stake') for w, _ in family):
        return _family_decision_gain(family, response, prior)
    return torch.stack([evsi(values, response, prior) for _, values in family]).sum(0), []


@torch.no_grad()
def evaluate(engine, state, source, actions, path, *, carry_family=False, family_weight=0.):
    """Contrast both modes on the same bounded native action menu."""
    schema = revision_of(engine)
    eff_state = state
    if getattr(state, 'inheritance', None) is None:
        if schema < Revision.ACTIVE_SECOND_CONTACT:
            return None
        eff_state = _effective_binary_state(engine, state, source, single_only=True)
        if eff_state is None:
            return None
    single_family = (schema >= Revision.OPERATOR_GEOMETRY
                     and carry_family and family_weight > 0.)
    if len(actions) < 2 and not single_family:
        return None
    opts = dict(ridge=engine.relation_ridge, reward_valid=engine.reward_label_valid(wood=True),
                momentum=path.get('prediction_momentum'))
    old_mode = int(eff_state.inheritance[1] < 0.)
    modes = list(_modes(eff_state))
    alt = 1 - old_mode
    paths = [None, None]
    paths[old_mode] = path
    paths[alt] = compose(engine.model, modes[alt], source, actions, **opts)
    v = torch.stack([p['value'] for p in paths])
    prior = v.new_tensor(eff_state.inheritance[1]).sigmoid()
    prior = torch.stack((prior, 1.-prior))
    same = bool(v[0].argmax() == v[1].argmax())
    scoped = carry_family and schema >= Revision.FAMILY_SUPPORT
    if scoped:
        path['mother'].pop('probe_family', None)
    family_enabled = scoped and family_weight > 0.
    if same and not family_enabled:
        return v.new_zeros(len(actions))
    _, p = _contact(engine.model, paths[0]['mother'], paths[1]['mother'])
    local = v.new_zeros(len(actions)) if same else evsi(v, p, prior)
    if not family_enabled:
        return local
    if (source.ndim != 2 or not len(source) or len(eff_state.inheritance) != 3
            or not torch.equal(source, source[:1].expand_as(source))
            or bool((p[:, 0] == p[:, 1]).all())):
        return local
    gain, scopes = _family_gain(engine, eff_state, source, p, prior, opts)
    if scopes:
        path['mother']['probe_family'] = scopes
    return local + family_weight * gain


def _family_gain(engine, state, source, response, prior, opts):
    family = list(_family_decisions(engine, state, dict(opts, issuer_source=source[:1])))
    return _family_decision_gain(family, response, prior)


def _family_decision_gain(family, response, prior):
    if len(family) < 2:
        return response.new_zeros(len(response)), []
    gains = torch.stack([evsi(values, response, prior) for _, values in family])
    relevant = gains > 0
    scopes = [[family[i][0] for i, use in enumerate(column) if use] if sum(column) >= 2 else []
              for column in relevant.T.tolist()]
    return torch.where(relevant.sum(0) >= 2, gains.sum(0), torch.zeros_like(gains[0])), scopes


@torch.no_grad()
def question_probe_values(engine, state, source, actions):
    """Value each concrete contact before question choice, including a singleton.

    Follow-on decisions come from distinct real sibling goals. A prospective
    score creates no issued receipt. Issue time recomputes the actual contact.
    """
    if revision_of(engine) >= Revision.ACTIVE_SECOND_CONTACT:
        score = prepare_family_contact(engine, state, source, candidate_actions=actions)
    else:
        score = prepare_family_contact(engine, state, source)
    return actions.new_zeros(len(actions)) if score is None else score(actions)


@torch.no_grad()
def prepare_family_contact(engine, state, source, *, candidate_actions=None):
    """Freeze witnessed sibling decisions (or single-witness local stakes for schema >= 23)."""
    from scripts.ib_local.causal_use_value import queries
    from scripts.ib_local.finite_use_value import response_calibration
    schema = revision_of(engine)
    if schema < Revision.ACTIVE_SECOND_CONTACT:
        inh = state.inheritance
        if inh is None or len(inh) != 3 or inh[1] < 0 or not inh[2]:
            return None
        weight = response_calibration(engine, state, queries(engine, state))['weight']
        if weight <= 0:
            return None
        opts = dict(ridge=engine.relation_ridge, reward_valid=engine.reward_label_valid(wood=True))
        family = list(_family_decisions(engine, state, dict(opts, issuer_source=source[:1])))
        if len(family) < 2:
            return None
        odds = source.new_tensor(float(inh[1])).sigmoid()
        prior = torch.stack((odds, 1-odds))

        @torch.no_grad()
        def score(actions):
            src = source[:1].expand_as(actions)
            predictions = [compose(engine.model, mode, src, actions, **opts)['mother'] for mode in _modes(state)]
            _, response = _contact(engine.model, *predictions)
            gain, _ = _family_decision_gain(family, response, prior)
            return engine.gamma * weight * gain

        return score

    eff_state = _effective_binary_state(engine, state, source)
    if eff_state is None:
        return None
    q_facts = queries(engine, eff_state) or list(eff_state.inheritance[2])
    weight = _single_witness_calibration_weight(engine, eff_state, q_facts)
    if weight <= 0.0:
        return None
    opts = dict(ridge=engine.relation_ridge, reward_valid=engine.reward_label_valid(wood=True))
    family = _collect_contact_family(engine, eff_state, source, opts, candidate_actions=candidate_actions)
    if not family:
        return None
    odds = source.new_tensor(float(eff_state.inheritance[1])).sigmoid()
    prior = torch.stack((odds, 1.0 - odds))

    @torch.no_grad()
    def score(actions):
        src = source[:1].expand_as(actions)
        predictions = [compose(engine.model, mode, src, actions, **opts)['mother'] for mode in _modes(eff_state)]
        _, response = _contact(engine.model, *predictions)
        gain, _ = _reduce_contact_gain(family, response, prior)
        return engine.gamma * weight * gain

    return score


@torch.no_grad()
def begin(engine, state, source, action, distribution):
    if getattr(state, 'inheritance', None) is None:
        return None
    old_mode = int(state.inheritance[1] < 0.)
    modes = _modes(state)
    alternative = compose(engine.model, modes[1-old_mode], source, action,
                          ridge=engine.relation_ridge,
                          reward_valid=engine.reward_label_valid(wood=True))['mother']
    predictions = [alternative, alternative]
    predictions[old_mode] = distribution
    frozen, p = _contact(engine.model, *predictions)
    if bool((p[0, 0] == p[0, 1]).all()):
        return None
    encoder = engine.model.encoder
    receipt = dict(parent=list(state.inheritance[0]), unknown=state.binding.identity,
                participant=state.binding_premises['participant_id'],
                shared=frozen[0], local=frozen[1], probability=p[0].detach().clone(),
                weight=encoder.weight.detach().clone(),
                bias=None if encoder.bias is None else encoder.bias.detach().clone())
    if len(state.inheritance) > 3:
        receipt['correction_episode'] = state.inheritance[4]
    elif revision_of(engine) >= Revision.FAMILY_SUPPORT:
        receipt['probe_family'] = distribution.get('probe_family', ())
    elif revision_of(engine) >= Revision.VERSIONED_SUPPORT:
        # These are direct parent observations. Finite U will freeze the actual
        # query subset separately and score it with each query held out.
        receipt['common_witnesses'] = [f.fact_id for f in state.inheritance[2]]
    return receipt


def record(archive, receipt, action_id, delta):
    from scripts.ib_local.shared_unknown_bindings import _row
    with archive.db:
        child = _row(archive, receipt['unknown'])
        if child is None:
            return None
        payload = child['payload']
        parent_id, parent_ver = receipt['parent']
        is_family_law = (isinstance(parent_id, str) and parent_id.startswith('family:')
                         and parent_ver is None)
        correction = receipt.get('correction_episode')
        if is_family_law:
            if correction is not None:
                if revision_of(archive.engine) < Revision.FAMILY_PROBE:
                    return None
                fam_id = int(parent_id.split(':', 1)[1])
                pid = (receipt.get('participant') or payload.get('participant_id')
                       or payload.get('receiver') or 'mother')
                common = _get_family_common(archive, fam_id, pid) or {}
                if (common.get('episode') != correction
                        or child['identity'] not in common.get('scopes', ())
                        or common.get('child_versions', {}).get(child['identity']) != child['version']):
                    return None
                scope = [*receipt['parent'], correction]
                saved = payload.get(KEY) or {}
                old = saved.get(COMMON) or {}
                if old.get('scope') != scope:
                    old = {}
            parent = None
        else:
            parent = _row(archive, parent_id)
            if (parent is None or parent['version'] != parent_ver or
                    (payload.get('application') or {}).get('origin') != parent['identity']):
                return None
        saved = payload.get(KEY) or {}
        if correction is None:
            old = saved if saved.get('parent') == receipt['parent'] else {}
        elif not is_family_law:
            common = parent['payload'].get(COMMON) or {}
            if (common.get('episode') != correction or common.get('version') != parent['version']):
                if revision_of(archive.engine) >= Revision.FAMILY_PROBE:
                    rel = parent['payload'].get('transfer_prior_relation') or payload.get('transfer_prior_relation')
                    fam_id = _resolve_relation_family(archive, rel) if rel is not None else None
                    pid = (receipt.get('participant') or payload.get('participant_id')
                           or payload.get('receiver') or 'mother')
                    fam_common = _get_family_common(archive, fam_id, pid) if fam_id is not None else None
                    if (not fam_common or fam_common.get('episode') != correction
                            or child['identity'] not in fam_common.get('scopes', ())
                            or fam_common.get('child_versions', {}).get(child['identity']) != child['version']):
                        return None
                else:
                    return None
            scope = [*receipt['parent'], correction]
            old = saved.get(COMMON) or {}
            if old.get('scope') != scope:
                old = {}
        actions = old.get('actions', [])
        if action_id in actions:
            return None
        odds = float(old.get('odds', 0.)) + delta
        observation = dict(odds=odds, actions=(actions + [action_id])[-8:])
        if correction is None:
            payload[KEY] = dict(saved, parent=receipt['parent'], **observation)
        else:
            payload[KEY] = dict(saved, **{COMMON: dict(scope=scope, **observation)})
        archive.db.execute('UPDATE unknown_bindings SET payload=? WHERE id=?',
                           (json.dumps(payload), child['identity']))
    if revision_of(archive.engine) >= Revision.THREE_TIER:
        from scripts.ib_local.three_tier_gate import record_local_veto, sketch_of
        rel_id = payload.get('transfer_prior_relation')
        if rel_id is None and isinstance(parent_id, str) and parent_id.startswith('family:'):
            try:
                rel_id = int(parent_id.split(':', 1)[1])
            except ValueError:
                rel_id = None
        if odds < 0.:
            record_local_veto(archive.engine, rel_id, odds=odds)
        elif rel_id is not None and int(rel_id) in sketch_of(archive.engine).vetoed_relations:
            del sketch_of(archive.engine).vetoed_relations[int(rel_id)]
    return dict(log_likelihood_ratio=delta, odds=odds, inherit=odds >= 0.)


def _validated_family(engine, issued, family, eid):
    from scripts.ib_local.finite_use_value import score_scope
    from scripts.ib_local.shared_unknown_bindings import _evidence, _row, _with_constraints
    archive = engine.model._causal_archive
    schema = revision_of(engine)
    issued_fam = _resolve_law_family_id(archive, issued) if schema >= Revision.FAMILY_PROBE else None
    issued_pid = (getattr(issued, 'binding_premises', None) or {}).get('participant_id')
    incoming = _evidence(archive, eid)[0]
    verdicts = []
    for witness in family:
        child = _row(archive, witness['child'])
        if child is None or child['version'] != witness['version']:
            continue
        if 'goal' in witness:
            c_goal = ((child['payload'].get('application') or {}).get('goal')
                      or (child['payload'].get('anchor') if schema >= Revision.FAMILY_PROBE else None))
            if c_goal != witness['goal']:
                continue
        state = _with_constraints(archive, replace(issued, extra=()), child)
        if state.inheritance is None or len(state.inheritance) != 3 or state.inheritance[1] < 0.:
            continue
        same_origin = (state.inheritance[0] == issued.inheritance[0])
        st_pid = (getattr(state, 'binding_premises', None) or {}).get('participant_id')
        if not same_origin:
            if schema < Revision.FAMILY_PROBE or issued_fam is None:
                continue
            st_fam = _resolve_law_family_id(archive, state)
            pid_ok = (st_pid != 'open') if schema >= Revision.OPERATOR_GEOMETRY else (st_pid == issued_pid)
            if st_fam != issued_fam or not pid_ok:
                continue
        facts = tuple(f for f in state.constraints if f.fact_id == witness['query'] and is_response_port(f.kind))
        occupied = {f.fact_id for f in state.constraints + state.inherited if is_response_port(f.kind)}
        support_cap = (max(len(state.valid), 64)
                       if schema >= Revision.LAW_CONSOLIDATION
                       else len(state.valid))
        if not facts or incoming.fact_id in occupied or len(occupied) >= support_cap:
            continue
        updated = replace(state, inherited=state.inherited + (incoming,))
        gain = float((score_scope(engine, updated, facts) - score_scope(engine, state, facts))[0])
        if math.isfinite(gain):
            entry = dict(witness, gain=gain)
            if schema >= Revision.OPERATOR_GEOMETRY and st_pid:
                entry['participant'] = st_pid
            verdicts.append(entry)
    return verdicts


@torch.no_grad()
def publish_common_support(engine, pending, span, settlement, observation):
    """Make one verified response available as a conditional parent correction.

    The episode remains the issuing child's real evidence. Siblings borrow it
    through the existing predictor and keep their own correction odds.
    """
    receipt = pending['causal_use'][KEY]
    witnesses = set(receipt.get('common_witnesses', ()))
    family = receipt.get('probe_family', ())
    finite = settlement.get('finite_U') or {}
    if ((len(witnesses) < 2 and len(family) < 2) or observation['log_likelihood_ratio'] <= 0.
            or settlement.get('unknown') != receipt['unknown']
            or not finite.get('verified') or not finite.get('evidence_admitted')):
        return None
    eid = finite['observed_episode']
    from scripts.ib_local.shared_unknown_bindings import _row
    archive = engine.model._causal_archive
    issued = pending['causal_use']['finite']
    frozen_queries = issued['facts']
    existing = {f.fact_id for f in issued['state'].constraints if is_response_port(f.kind)}
    after = set(finite['supports'])
    if not existing <= after or f'episode:{eid}' not in after - existing:
        # The observed U must have added this response, not exchanged an
        # earlier constraint for it. The later read supplies only the addition.
        return None
    schema = revision_of(engine)
    parent_id, version = receipt['parent']
    is_family_law = (isinstance(parent_id, str) and parent_id.startswith('family:') and version is None)
    if is_family_law:
        if schema < Revision.FAMILY_PROBE or receipt.get('participant') != span.producer_id or len(family) < 2:
            return None
        fam_id = int(parent_id.split(':', 1)[1])
        with archive.db:
            verdicts = _validated_family(engine, issued['state'], family, eid)
            observation['family_validation'] = verdicts
            positive = [v for v in verdicts if v['gain'] > 0.]
            if len(positive) < 2:
                return None
            if schema >= Revision.OPERATOR_GEOMETRY:
                published = []
                by_pid = {}
                for v in positive:
                    target_pid = str(v.get('participant') or span.producer_id)
                    if target_pid != 'open':
                        by_pid.setdefault(target_pid, []).append(v)
                if not by_pid:
                    return None
                for target_pid, group in by_pid.items():
                    child_versions = {v['child']: int(v['version']) for v in group}
                    prior = _get_family_common(archive, fam_id, target_pid) or {}
                    if prior.get('episode') == eid or prior.get('child_versions') == child_versions:
                        continue
                    common_pid = dict(
                        family=fam_id, version=None, participant=target_pid, episode=eid,
                        child=receipt['unknown'], action=pending['action_id'], event=span.event_id,
                        scopes=[v['child'] for v in group], child_versions=child_versions,
                        witnesses=[v['query'] for v in group],
                    )
                    _set_family_common(archive, fam_id, target_pid, common_pid)
                    published.append(common_pid)
                if not published:
                    return None
                primary = next((c for c in published if c['participant'] == span.producer_id), published[0])
                return dict(parent=parent_id, **primary,
                            participants=[c['participant'] for c in published])
            child_versions = {v['child']: int(v['version']) for v in positive}
            prior = _get_family_common(archive, fam_id, span.producer_id) or {}
            if prior.get('episode') == eid or prior.get('child_versions') == child_versions:
                return None
            common = dict(
                family=fam_id, version=None, participant=span.producer_id, episode=eid,
                child=receipt['unknown'], action=pending['action_id'], event=span.event_id,
                scopes=[v['child'] for v in positive], child_versions=child_versions,
                witnesses=[v['query'] for v in positive],
            )
            _set_family_common(archive, fam_id, span.producer_id, common)
        return dict(parent=parent_id, **common)
    with archive.db:
        parent = _row(archive, parent_id)
        if (parent is None or parent['version'] != version
                or parent['payload'].get('participant_id') != span.producer_id):
            return None
        prior = parent['payload'].get(COMMON) or {}
        if prior.get('version') == version:
            return None
        fam_common = None
        if family:
            verdicts = _validated_family(engine, issued['state'], family, eid)
            observation['family_validation'] = verdicts
            positive = [v for v in verdicts if v['gain'] > 0.]
            if len(positive) < 2:
                return None
            scope = dict(scopes=[v['child'] for v in positive], witnesses=[v['query'] for v in positive])
            if schema >= Revision.FAMILY_PROBE:
                fam_id = _resolve_law_family_id(archive, issued['state'])
                if fam_id is not None:
                    fam_common = dict(
                        family=fam_id, version=None, participant=span.producer_id, episode=eid,
                        child=receipt['unknown'], action=pending['action_id'], event=span.event_id,
                        child_versions={v['child']: int(v['version']) for v in positive},
                        **scope,
                    )
        else:
            gains = {x['query']: x['contribution'] for x in settlement['comparisons']}
            anchors = [f for f in frozen_queries if f.fact_id in witnesses and f.fact_id in gains]
            if (len(anchors) < 2 or not all(gains[f.fact_id] > 0. for f in anchors)
                    or not any(not torch.equal(f.source, anchors[0].source) for f in anchors[1:])):
                return None
            scope = dict(witnesses=[f.fact_id for f in anchors])
        common = dict(version=version, episode=eid, child=receipt['unknown'],
                      action=pending['action_id'], event=span.event_id,
                      **scope)
        payload = dict(parent['payload'], **{COMMON: common})
        archive.db.execute('UPDATE unknown_bindings SET payload=? WHERE id=? AND version=?',
                           (json.dumps(payload), parent_id, version))
        if fam_common is not None:
            if schema >= Revision.OPERATOR_GEOMETRY:
                by_pid = {}
                for v in positive:
                    target_pid = str(v.get('participant') or span.producer_id)
                    if target_pid != 'open':
                        by_pid.setdefault(target_pid, []).append(v)
                for target_pid, group in by_pid.items():
                    _set_family_common(archive, fam_common['family'], target_pid, dict(
                        family=fam_common['family'], version=None, participant=target_pid,
                        episode=eid, child=receipt['unknown'], action=pending['action_id'],
                        event=span.event_id,
                        scopes=[v['child'] for v in group],
                        child_versions={v['child']: int(v['version']) for v in group},
                        witnesses=[v['query'] for v in group],
                    ))
            else:
                _set_family_common(archive, fam_common['family'], span.producer_id, fam_common)
    return dict(parent=parent_id, **common)


def reply_span(pending, batch, store, *, receipt=None, require_first=True):
    if receipt is None:
        receipt = (pending.get('causal_use') or {}).get(KEY)
    if receipt is None or not receipt.get('participant'):
        return None
    action, participant = pending['action_id'], receipt['participant']
    matches = [s for s in batch.spans if s.producer_id == participant and
               tuple(s.reply_to_action_ids) == (action,)]
    if len(matches) != 1 or (require_first and matches[0] is not batch.spans[0]):
        # The forecast has not conditioned on an earlier unrelated response.
        return None
    span = matches[0]
    event = store.events[span.event_id]
    size = span.byte_end - span.byte_start - len(event.envelope_prefix.encode('utf-8'))
    if (span.exposure_kind != 'first_exposure' or span.original_offset != 0
            or size != len(event.payload_bytes)
            or event.metadata.get('speech_end') in ('speaking', 'budget', 'interrupted', 'transport_error')):
        return None
    return span


@torch.no_grad()
def observe(engine, pending, span, target):
    receipt = (pending.get('causal_use') or {}).get(KEY)
    if receipt is None or target is None or span is None:
        return None
    action = pending['action_id']
    y = F.linear(target.reshape(1, -1), receipt['weight'], receipt['bias'])
    if not bool(y.isfinite().all()):
        return None
    outcome = int(_bin(receipt['shared'], receipt['local'], y).item())
    p = receipt['probability']
    delta = math.log(float(p[0, outcome])) - math.log(float(p[1, outcome]))
    return record(engine.model._causal_archive, receipt, action, delta)
