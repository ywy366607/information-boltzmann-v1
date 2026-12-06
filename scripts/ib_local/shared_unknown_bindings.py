"""Persistent typed questions in the SAME bounded causal archive.

A question fixes its known premises and leaves one port open. Recalling it
re-evaluates those premises in the current encoder, rather than treating a
new context with a similar desired outcome as the same inverse problem.
Evidence is actual episode identity, not a stored gradient or imagined fact.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json

import numpy as np
import torch

from scripts.ib_local.causal_relation_program import (
    Evidence, Port, Variable, infer_role, is_response_port, real_evidence, revise, relation_features,
    transported_actions)
from scripts.ib_local.revision_rules import Revision, inherited_model_revision, revision_of


def _archive(engine):
    archive = getattr(engine.model, '_causal_archive', None)
    if archive is None:
        raise ValueError('shared unknowns require the continuing disk causal archive')
    return archive


def configure_shared_unknowns(engine):
    if not hasattr(engine, 'generative_relation_schema'):
        raise ValueError('requires the existing complete generative cycle')
    archive = _archive(engine)
    if getattr(engine,'shared_unknown_schema',1) != 1:
        raise ValueError('unknown shared-binding schema')
    archive.db.executescript('''
        CREATE TABLE IF NOT EXISTS unknown_bindings (
            id TEXT PRIMARY KEY, signature TEXT UNIQUE NOT NULL,
            payload TEXT NOT NULL, version INTEGER NOT NULL, touched INTEGER NOT NULL,
            anchor_episode INTEGER REFERENCES episodes(id));
        CREATE TABLE IF NOT EXISTS unknown_evidence (
            unknown_id TEXT NOT NULL REFERENCES unknown_bindings(id) ON DELETE CASCADE,
            ordinal INTEGER NOT NULL, episode_id INTEGER NOT NULL REFERENCES episodes(id),
            PRIMARY KEY(unknown_id,ordinal));
        CREATE INDEX IF NOT EXISTS unknown_episode ON unknown_evidence(episode_id);
        CREATE TABLE IF NOT EXISTS unknown_turns (
            episode_id INTEGER PRIMARY KEY REFERENCES episodes(id) ON DELETE CASCADE,
            unknown_id TEXT NOT NULL REFERENCES unknown_bindings(id) ON DELETE CASCADE,
            question_version INTEGER NOT NULL);
    ''')
    if int(getattr(engine, 'question_chain_schema', 0) or 0) >= 1:
        from scripts.ib_local.question_evidence_chain import ensure_tables
        ensure_tables(archive)
    engine.shared_unknown_schema = 1


def _premises_from_payload(payload, like):
    raw = lambda name: (None if payload.get(name) is None
                        else like.new_tensor(payload[name]).reshape(1, -1).detach().clone())
    pid = payload.get('participant_id') or payload.get('receiver') or 'mother'
    result = dict(
        role=Port(payload['role']),
        source=raw('source'),
        action=raw('action'),
        target=raw('target'),
        anchor=payload.get('anchor', ''),
        participant_id=str(pid),
    )
    if payload.get('application') is not None:
        result['application'] = dict(payload['application'])
    if payload.get('transfer_prior_relation') is not None:
        result['transfer_prior_relation'] = int(payload['transfer_prior_relation'])
    return result


def _payload(role, source, action, target, anchor, *, participant_id='mother', application=None):
    raw = lambda x: None if x is None else x.detach().cpu().reshape(-1).tolist()
    pid = 'open' if role == Port.PARTICIPANT else str(participant_id or 'mother')
    value = dict(role=role.value, source=raw(source), action=raw(action),
                 target=raw(target), anchor=anchor,
                 subject='continuing_body', receiver=pid, participant_id=pid)
    # Only KNOWN premises determine equality. Inverse action problems in
    # different conditions or for different participants stay distinct.
    known = dict(role=role.value, subject=value['subject'], receiver=pid)
    open_key = {
        Port.MOTHER: 'target',
        Port.RESPONSE: 'target',
        Port.ACTION: 'action',
        Port.CONDITION: 'source',
        Port.PARTICIPANT: 'participant',
    }[role]
    for name in ('source', 'action', 'target'):
        if name != open_key:
            known[name] = value[name]
    if role not in (Port.MOTHER, Port.RESPONSE):
        known['anchor'] = anchor
    if application is not None:
        value['application'] = dict(application)
        known['applied_relation'] = application['origin']
    signature = hashlib.sha256(json.dumps(known, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return signature, value


def _row(archive, identity):
    row = archive.db.execute('SELECT id,payload,version FROM unknown_bindings WHERE id=?',
                             (identity,)).fetchone()
    return None if row is None else dict(identity=row[0], payload=json.loads(row[1]), version=row[2])


def _evidence(archive, eid):
    from scripts.ib_local.preview_runtime import read
    return read(archive.engine.model, 'episode', eid,
                lambda: _read_evidence(archive, eid), anchors=(archive,))


def _read_evidence(archive, eid):
    ep_cache = getattr(archive, '_episode_payload_cache', None)
    entry = None if ep_cache is None else ep_cache.get(eid)
    if entry is None:
        row = archive.db.execute('SELECT payload FROM episodes WHERE id=?', (eid,)).fetchone()
        if row is None:
            raise ValueError('shared unknown refers to a released fact')
        data = archive._unpack(row[0])
        if (int(data['count']) != 1 or not bool(data['mother_valid']) or
                int(data['mother_stamp']) != int(data['last_write'])):
            raise ValueError('merged or unlabelled episode cannot constrain an unknown')
        m = archive.engine.model.memory
        internal = bool(data['internal_valid']) and int(data['internal_stamp']) == int(data['last_write'])
        names = ['source', 'action', 'mother_next']+(['internal_next'] if internal else [])
        # The SQLite payload is already one immutable episode. Transfer its
        # equally shaped fields together instead of synchronizing CUDA five times.
        packed = torch.as_tensor(np.stack([data[name] for name in names]),
                                 device=m.source.device, dtype=m.source.dtype)
        tensors = {name: t.reshape(1, -1) for name, t in zip(names, packed.unbind(0))}
        entry = (tensors, int(data['last_write']), internal)
        if ep_cache is not None:
            if len(ep_cache) >= 1024:
                ep_cache.pop(next(iter(ep_cache)))
            ep_cache[eid] = entry
    tensors, stamp, internal = entry
    hot = archive.hot_slot_for(eid)
    common = dict(source=tensors['source'], action=tensors['action'], observed=True,
                  slot=hot, stamp=stamp, fact_id=f'episode:{eid}')
    result = [Evidence(outcome=tensors['mother_next'], kind=Port.MOTHER, **common)]
    if internal:
        result.append(Evidence(outcome=tensors['internal_next'], kind=Port.DECISION,
                               mother=tensors['mother_next'], **common))
    return result


def _supports(archive, identity):
    ue_cache = getattr(archive, '_unknown_evidence_cache', None)
    eids = None if ue_cache is None else ue_cache.get(identity)
    if eids is None:
        rows = archive.db.execute('SELECT episode_id FROM unknown_evidence WHERE unknown_id=? '
                                  'ORDER BY ordinal', (identity,)).fetchall()
        eids = tuple(eid for (eid,) in rows)
        if ue_cache is not None:
            if len(ue_cache) >= 1024:
                ue_cache.pop(next(iter(ue_cache)))
            ue_cache[identity] = eids
    return tuple(e for eid in eids for e in _evidence(archive, eid))


def _seed(archive, state):
    if getattr(archive.engine.model,'joint_relation_update_revision',1)>=3:
        from scripts.ib_local.relation_evidence import mechanism_evidence
        ids=list(dict.fromkeys(int(e.fact_id.split(':')[1]) for e in
            mechanism_evidence(archive.engine.model,state,Port.MOTHER)
            if e.observed and e.fact_id.startswith('episode:')))
        return ids[:len(state.valid)]
    ids=[]
    for slot in real_evidence(archive.engine.model,state,Port.MOTHER).tolist():
        mapping=archive.hot.get(str(slot))
        if mapping and archive._signature(slot)==mapping['signature'] and mapping['id'] not in ids:
            ids.append(mapping['id'])
    return ids[:len(state.valid)]


def retain_constraints(model, old, incoming, budget, *, use=None):
    """Same D-optimal release as local relations; incoming evidence survives U.

    The mother/decision ports of an episode consume ONE fact budget. The
    result contains old constraints only; incoming evidence stays in extra.
    Both real revision and imagination call this function through revise().
    """
    from scripts.ib_local.preview_runtime import read, tensor_key
    key = lambda e: e.fact_id or f'event:{e.slot}:{e.stamp}'
    identity = (tuple((id(e), tensor_key(e.source), tensor_key(e.action),
                       tensor_key(e.outcome)) for e in old),
                tuple(sorted({key(e) for e in incoming})), budget, use)
    return read(model, 'retained_support', identity,
                lambda: _retain_constraints(model, old, incoming, budget, use=use),
                anchors=(old, incoming))


def _retain_constraints(model, old, incoming, budget, *, use=None):
    key = lambda e: e.fact_id or f'event:{e.slot}:{e.stamp}'
    new_keys = {key(e) for e in incoming}
    kept = [e for e in old if key(e) not in new_keys]
    if len({key(e) for e in kept} | new_keys) <= budget:
        return tuple(kept)
    representatives = {key(e): e for e in kept if e.kind == Port.MOTHER}
    if not representatives:
        raise ValueError('incoming constraints exceed the fixed evidence budget')
    names = list(representatives)
    values = list(representatives.values())
    with torch.no_grad():
        enc = model.encoder
        x_all = relation_features(model, enc(torch.cat([e.source for e in values])),
                                  enc(torch.cat([e.action for e in values])),
                                  enc(torch.cat([e.outcome for e in values]))).cpu()
        ridge = getattr(model, 'causal_relation_ridge', .1)
        if revision_of(model) >= Revision.LAW_CONSOLIDATION:
            from scripts.ib_local.learnable_precision_scales import effective_ridge
            r_val = effective_ridge(model, ridge)
            ridge = float(r_val.detach()) if torch.is_tensor(r_val) else float(r_val)
        from scripts.ib_local.relation_retention_use import select
        alive = list(range(len(names)))
        evicted = set()
        remaining = len({key(e) for e in kept} | new_keys)
        while remaining > budget:
            if not alive:
                raise ValueError('incoming constraints exceed the fixed evidence budget')
            cur_names = [names[i] for i in alive]
            x = x_all[alive]
            index, _ = select(x, cur_names, use, ridge)
            evicted.add(cur_names[index])
            alive.pop(index)
            remaining -= 1
    return tuple(e for e in kept if key(e) not in evicted)


LAW_SUPPORT_BUDGET = 48


def _consolidated_family_facts(archive, anchor_rel, pid, exclude_uid,
                               existing_ids=frozenset(), budget=LAW_SUPPORT_BUDGET):
    """Collect participant-matched non-destructive facts across a relation's mechanism family."""
    from scripts.ib_local.causal_relation_program import _bound_evidence_design, posterior
    from scripts.ib_local.generative_relations import _fast_loo_scores
    from scripts.ib_local.learnable_precision_scales import effective_ridge
    from scripts.ib_local.selective_inheritance import ensure_law_family_index

    ensure_law_family_index(archive)
    model = archive.engine.model
    anchor_rel = int(anchor_rel)
    fam_id = anchor_rel
    bank = getattr(model, 'causal_relations', None)
    if bank is not None and hasattr(bank, 'family'):
        matches = torch.nonzero(bank.identity == anchor_rel).flatten()
        if len(matches):
            fam_id = int(bank.family[int(matches[0])]) or anchor_rel
    if fam_id == anchor_rel:
        row_fam = archive.db.execute(
            "SELECT json_extract(payload, '$.family') FROM relation_program WHERE relation_id=?",
            (anchor_rel,),
        ).fetchone()
        if row_fam is not None and row_fam[0] is not None:
            fam_id = int(row_fam[0]) or anchor_rel

    cache = getattr(archive, '_law_family_cache', None)
    if cache is None:
        cache = {}
        archive._law_family_cache = cache
    schema = revision_of(archive.engine)
    key = (anchor_rel, fam_id, str(pid), str(exclude_uid), tuple(sorted(existing_ids)),
           int(budget), int(archive.db.total_changes), int(model.encoder.weight._version),
           schema >= Revision.OPERATOR_GEOMETRY)
    if schema >= Revision.OPERATOR_GEOMETRY:
        # Membership includes a neural residual and noise-based leave-one-out
        # decision. Any of its coordinates can move independently of the encoder.
        from scripts.ib_local.preview_runtime import tensor_key
        modules = (model.encoder, model.long_predictor, model.mother_from_boundary,
                   getattr(model, 'relation_basis', None))
        versions = tuple(tensor_key(t) for module in modules if module is not None
                         for t in (*module.parameters(), *module.buffers()))
        ridge = getattr(model, 'log_relation_ridge', None)
        key += (versions, tensor_key(ridge) if ridge is not None else archive.engine.relation_ridge)
    cached = cache.get(key)
    if cached is not None:
        c_fam, c_eids = cached
        facts = tuple(e for eid in c_eids for e in _evidence(archive, eid) if e.kind == Port.MOTHER)
        return c_fam, facts

    seen = set(existing_ids)
    collected = []
    eids_out = []

    def _query_rel_eids(rid):
        return [r[0] for r in archive.db.execute(
            "SELECT DISTINCT e.episode_id FROM evidence e "
            "JOIN unknown_turns t ON t.episode_id=e.episode_id "
            "JOIN unknown_bindings u ON u.id=t.unknown_id "
            "WHERE e.relation_id=? AND t.unknown_id<>? "
            "AND COALESCE(json_extract(u.payload,'$.participant_id'),"
            "json_extract(u.payload,'$.receiver'),'mother')=? "
            "ORDER BY e.ordinal",
            (rid, exclude_uid, pid),
        ).fetchall()]

    own_facts = []
    for eid in _query_rel_eids(anchor_rel):
        for e in _evidence(archive, eid):
            if e.kind == Port.MOTHER and e.fact_id not in seen:
                seen.add(e.fact_id)
                own_facts.append(e)
                collected.append(e)
                eids_out.append(eid)
                if len(collected) >= budget:
                    break
        if len(collected) >= budget:
            break

    if len(collected) < budget:
        from scripts.ib_local.causal_relation_program import log_score
        ridge_v = effective_ridge(model, getattr(archive.engine, 'relation_ridge', .1))
        ridge_f = float(ridge_v.detach()) if torch.is_tensor(ridge_v) else float(ridge_v)
        noise = model.relation_basis.noise(mother=True) if hasattr(model, 'relation_basis') else None
        ox = oy = own_loo_sum = None
        if len(own_facts) >= 2:
            ox, oy = _bound_evidence_design(model, own_facts[:budget], Port.MOTHER, False, False)
            own_loo_sum = float(_fast_loo_scores(ox, oy, ridge_f, noise).sum())
        if schema >= Revision.OPERATOR_GEOMETRY:
            cross_rows = archive.db.execute(
                "SELECT DISTINCT e.episode_id FROM evidence e "
                "JOIN unknown_turns t ON t.episode_id=e.episode_id "
                "JOIN unknown_bindings u ON u.id=t.unknown_id "
                "WHERE e.relation_id=? AND t.unknown_id<>? "
                "AND COALESCE(json_extract(u.payload,'$.participant_id'),"
                "json_extract(u.payload,'$.receiver'),'mother') NOT IN (?, 'open') "
                "ORDER BY e.ordinal",
                (anchor_rel, exclude_uid, pid),
            ).fetchall()
            cross_candidates = []
            for (eid,) in cross_rows:
                for e in _evidence(archive, eid):
                    if e.kind == Port.MOTHER and e.fact_id not in seen:
                        cross_candidates.append((eid, e))
            if len(cross_candidates) >= 2:
                cf = [e for _, e in cross_candidates[:budget]]
                sx, sy = _bound_evidence_design(model, cf, Port.MOTHER, False, False)
                admit_cross = False
                if own_loo_sum is not None:
                    pred_so = posterior(sx, sy, ox, ridge_f, noise_prior=noise)['mean']
                    pred_os = posterior(ox, oy, sx, ridge_f, noise_prior=noise)['mean']
                    if bool((oy - pred_so).square().mean() < oy.square().mean()
                            and (sy - pred_os).square().mean() < sy.square().mean()):
                        cross_loo_sum = float(_fast_loo_scores(sx, sy, ridge_f, noise).sum())
                        pooled_sum = float(_fast_loo_scores(
                            torch.cat((ox, sx)), torch.cat((oy, sy)), ridge_f, noise).sum())
                        admit_cross = pooled_sum > own_loo_sum + cross_loo_sum
                else:
                    cross_loo_sum = float(_fast_loo_scores(sx, sy, ridge_f, noise).sum())
                    empty_sum = float(log_score(
                        posterior(sx[:0], sy[:0], sx, ridge_f, noise_prior=noise), sy).sum())
                    admit_cross = cross_loo_sum > empty_sum
                if admit_cross:
                    for eid, e in cross_candidates:
                        if e.fact_id in seen:
                            continue
                        seen.add(e.fact_id)
                        collected.append(e)
                        eids_out.append(eid)
                        if len(collected) >= budget:
                            break
    if len(collected) < budget:
        total_fam_rels = int(archive.db.execute(
            "SELECT COUNT(*) FROM relation_program WHERE json_extract(payload, '$.family') = ?",
            (fam_id,),
        ).fetchone()[0])
        sib_rows = archive.db.execute(
            "SELECT rp.relation_id FROM relation_program rp "
            "JOIN relations r ON r.id = rp.relation_id "
            "WHERE json_extract(rp.payload, '$.family') = ? AND rp.relation_id <> ? "
            "ORDER BY r.touched DESC, rp.relation_id DESC LIMIT 8",
            (fam_id, anchor_rel),
        ).fetchall()
        for (sib_rid,) in sib_rows:
            sib_candidates = []
            for eid in _query_rel_eids(int(sib_rid)):
                for e in _evidence(archive, eid):
                    if e.kind == Port.MOTHER and e.fact_id not in seen:
                        sib_candidates.append((eid, e))
            if not sib_candidates:
                continue
            sib_facts = [e for _, e in sib_candidates]
            if own_loo_sum is not None and len(sib_facts) >= 2:
                sx, sy = _bound_evidence_design(model, sib_facts, Port.MOTHER, False, False)
                pred_so = posterior(sx, sy, ox, ridge_f, noise_prior=noise)['mean']
                pred_os = posterior(ox, oy, sx, ridge_f, noise_prior=noise)['mean']
                if not bool((oy - pred_so).square().mean() < oy.square().mean()
                            and (sy - pred_os).square().mean() < sy.square().mean()):
                    continue
                sib_loo_sum = float(_fast_loo_scores(sx, sy, ridge_f, noise).sum())
                pooled_sum = float(_fast_loo_scores(
                    torch.cat((ox, sx)), torch.cat((oy, sy)), ridge_f, noise).sum())
                if pooled_sum <= own_loo_sum + sib_loo_sum:
                    continue
            elif own_loo_sum is None and total_fam_rels > 8:
                continue
            for eid, e in sib_candidates:
                if e.fact_id in seen:
                    continue
                seen.add(e.fact_id)
                collected.append(e)
                eids_out.append(eid)
                if len(collected) >= budget:
                    break
            if len(collected) >= budget:
                break

    if len(cache) >= 512:
        cache.pop(next(iter(cache)))
    cache[key] = (fam_id, tuple(eids_out[:budget]))
    return fam_id, tuple(collected[:budget])


@torch.no_grad()
def _inherit_parent(archive, state, payload):
    """Read existing parent support without presenting it as this question's history."""
    application = payload.get('application')
    if application is not None:
        # A single existing unknown is a callable conditional relation. Read
        # its CURRENT direct facts, not its ancestors or a copied history.
        origin = application['origin']
        if origin == state.binding.identity:
            raise ValueError('an application cannot inherit itself')
        question = _row(archive, origin)
        same_participant = (question is not None and
            question['payload'].get('participant_id', 'mother') ==
            payload.get('participant_id', 'mother'))
        facts = (() if not same_participant else tuple(e for e in _supports(archive, origin)
            if is_response_port(e.kind)))
        if (same_participant and question is not None
                and revision_of(archive.engine) >= Revision.LAW_CONSOLIDATION):
            origin_rel = question['payload'].get('transfer_prior_relation')
            if origin_rel is not None and len(facts) < LAW_SUPPORT_BUDGET:
                direct_ids = {e.fact_id for e in state.constraints + facts if is_response_port(e.kind)}
                _, fam_facts = _consolidated_family_facts(
                    archive, int(origin_rel), payload.get('participant_id', 'mother'),
                    state.binding.identity, existing_ids=direct_ids,
                    budget=max(0, LAW_SUPPORT_BUDGET - len(facts)))
                facts = facts + fam_facts
        premises = dict(state.binding_premises)
        premises['application'] = dict(application, version=(None if question is None else question['version']))
        from scripts.ib_local.selective_inheritance import read_scope
        return read_scope(archive, replace(state, binding_premises=premises),
                          payload, facts, premises['application'],
                          parent_payload=question['payload'] if same_participant else None)
    parent = payload.get('transfer_prior_relation', state.identity)
    if int(getattr(archive.engine, 'question_chain_schema', 0)) < 2:
        return state
    pid = payload.get('participant_id')
    if not pid or pid == 'open':
        return state
    if revision_of(archive.engine) >= Revision.LAW_CONSOLIDATION:
        direct_ids = {e.fact_id for e in state.constraints if is_response_port(e.kind)}
        fam_id, facts = _consolidated_family_facts(
            archive, int(parent), pid, state.binding.identity,
            existing_ids=direct_ids, budget=LAW_SUPPORT_BUDGET)
        from scripts.ib_local.selective_inheritance import read_family_scope
        return read_family_scope(archive, state, payload, facts, fam_id)
    rows = archive.db.execute('SELECT e.episode_id FROM evidence e '
        'JOIN unknown_turns t ON t.episode_id=e.episode_id '
        'JOIN unknown_bindings u ON u.id=t.unknown_id '
        "WHERE e.relation_id=? AND t.unknown_id<>? AND json_extract(u.payload,'$.participant_id')=? "
        'ORDER BY e.ordinal', (parent, state.binding.identity, pid))
    facts = []
    for (eid,) in rows:
        facts.extend(f for f in _evidence(archive, eid) if f.kind == Port.MOTHER)
    if not facts:
        return state
    model = archive.engine.model
    premises = state.binding_premises
    s = model.encoder(torch.cat([f.source for f in facts]))
    a = model.encoder(torch.cat([f.action for f in facts])) - s
    ps = model.encoder(premises['source']); pa = model.encoder(premises['action']) - ps
    cosine = torch.nn.functional.cosine_similarity
    source_match = cosine(s, ps) >= model.memory.threshold
    # An unchanged action is meaningful even if both displacements are zero.
    action_match = (cosine(a, pa) >= model.memory.threshold) | ((a == pa).all(-1))
    role = state.binding.port
    matches = (action_match if role == Port.CONDITION else source_match if role == Port.ACTION
               else source_match & action_match)
    return replace(state, inherited=tuple(f for f, keep in zip(facts, matches.tolist()) if keep))


def _with_constraints(archive, state, question):
    supports=_supports(archive,question['identity'])
    canonical=getattr(archive.engine.model,'joint_relation_update_revision',1)>=3
    organization = None
    if getattr(archive.engine.model,'joint_relation_update_schema',None)==1:
        from scripts.ib_local.relation_retention_use import load
        own = load(archive.engine.model,f'relation:{state.identity}:{state.generation}')
        organization = replace(state,binding=None,constraints=supports if canonical else (),extra=(),
                               evidence_bound=canonical,
                               organization=None,variable_uses=(),retention_use=own)
    from scripts.ib_local.relation_retention_use import load, with_prior
    from scripts.ib_local.relation_evidence import evidence_key
    use = with_prior(archive.engine.model, load(archive.engine.model, question['identity']),
                     None if organization is None else organization.retention_use,
                     [evidence_key(f) for f in supports])
    premises = _premises_from_payload(question['payload'], archive.engine.model.memory.source)
    bound_st = replace(state, binding=Variable(question['identity'], Port(question['payload']['role'])),
                       constraints=supports, organization=organization, evidence_bound=canonical,
                       retention_use=use, binding_premises=premises)
    if int(getattr(archive.engine, 'question_chain_schema', 0) or 0) >= 1:
        from scripts.ib_local.question_evidence_chain import build_admission_contract
        bound_st = replace(bound_st, admission_contract=build_admission_contract(
            bound_st, participant_id=premises.get('participant_id'), is_opening_turn=(len(supports) == 0),
        ))
    return _inherit_parent(archive, bound_st, question['payload'])


def _protected(engine):
    result = set()
    from scripts.ib_local.event_participation import pending_expressions
    for event_pending in pending_expressions(engine):
        if event_pending.get('causal_use'):
            result.add(event_pending['causal_use']['finite']['state'].binding.identity)
    pending = getattr(engine, 'internal_pending', None)
    if pending and 'causal_program' in pending:
        binding = getattr(pending['causal_program']['state'], 'binding', None)
        if binding is not None:
            result.add(binding.identity)
    # Only live/in-flight applications pin their immediate origin. There is
    # no permanent transitive dependency forest or unbounded history walk.
    carried = []
    for event_pending in pending_expressions(engine):
        finite = (event_pending.get('causal_use') or {}).get('finite') or {}
        carried.append(finite.get('state'))
    if pending and 'causal_program' in pending:
        carried.append(pending['causal_program'].get('state'))
    for st in carried:
        app = (getattr(st, 'binding_premises', None) or {}).get('application')
        if app is not None:
            result.add(app['origin'])
    current = getattr(engine, '_shared_question_receipt', None)
    if current is not None:
        result.add(current['identity'])
        if current.get('application') is not None:
            result.add(current['application']['origin'])
    return result


def _open(engine, state, payload, signature):
    archive, db = _archive(engine), _archive(engine).db
    existing = db.execute('SELECT id FROM unknown_bindings WHERE signature=?', (signature,)).fetchone()
    clock = int(engine.model.memory.clock)
    if existing:
        with db:
            db.execute('UPDATE unknown_bindings SET touched=? WHERE id=?', (clock,existing[0]))
        return _row(archive, existing[0])
    # Identity lives on SSD, not in the 64-relation CUDA workset. Reuse the
    # existing cold relation quota so old questions need not expire after
    # merely filling the hot bank once.
    chain_v2 = int(getattr(engine, 'question_chain_schema', 0) or 0) >= 2
    payload_to_store = dict(payload)
    if chain_v2 and 'transfer_prior_relation' not in payload_to_store:
        payload_to_store['transfer_prior_relation'] = int(state.identity)
    capacity = archive.budgets['relations']
    with db:
        if db.execute('SELECT COUNT(*) FROM unknown_bindings').fetchone()[0] >= capacity:
            candidates = db.execute('SELECT id FROM unknown_bindings ORDER BY touched,rowid').fetchall()
            protected = _protected(engine)
            if payload.get('application') is not None:
                protected.add(payload['application']['origin'])
            victim = next((r[0] for r in candidates if r[0] not in protected), None)
            if victim is None:
                raise RuntimeError('all unknown slots are pinned by pending real participation')
            db.execute('DELETE FROM unknown_bindings WHERE id=?', (victim,))
            archive._unknown_evidence_cache.pop(victim, None)
            archive._retention_cache.pop(victim, None)
            archive._relation_vars_cache.clear()
        counter = archive._meta('next_unknown_identity', 1)
        identity = f'unknown:{counter}'
        archive._set_meta('next_unknown_identity', counter+1)
        anchor = payload_to_store['anchor']
        eid = int(anchor.split(':')[1]) if anchor.startswith('episode:') else None
        db.execute('INSERT INTO unknown_bindings VALUES (?,?,?,?,?,?)',
            (identity,signature,json.dumps(payload_to_store,allow_nan=False),0,clock,eid))
        # Clean new questions (chain v2) begin with EMPTY own direct supports (the parent
        # relation stays available as a read-only transfer prior); legacy schema seeds existing bank.
        if chain_v2:
            ids = []
        else:
            ids = _seed(archive, state)[:len(state.valid)]
            db.executemany('INSERT INTO unknown_evidence VALUES (?,?,?)',
                           ((identity,i,eid) for i,eid in enumerate(ids)))
    archive._unknown_evidence_cache[identity] = tuple(ids)
    return _row(archive, identity)


_DEFAULT_RECEIPT = object()


def _application_proposals(engine, proposals, source):
    """Bind a genuinely learned, already recalled relation at this boundary.

    Nothing is observed or written here. The target is an earlier REAL goal,
    never a predicted response relabelled as evidence. One new local binding
    per existing recalled question; no all-history search or new network.
    """
    archive = _archive(engine)
    participant = str(getattr(engine, '_current_target_participant', None) or 'mother')
    seen = {p['signature'] for p in proposals}
    result = []
    for p in proposals:
        q = p.get('question')
        if not p.get('recalled') or q is None:
            continue
        old = q['payload']
        role = Port(old['role'])
        pid = old.get('participant_id', 'mother')
        if pid not in (participant, 'open'):
            continue
        if not any(is_response_port(e.kind) for e in _supports(archive, q['identity'])):
            continue
        old_source = source.new_tensor(old['source']).reshape_as(source)
        if torch.equal(source, old_source):
            continue
        old_action = source.new_tensor(old['action']).reshape_as(source)
        action = source if role == Port.ACTION else source + old_action - old_source
        target = None if is_response_port(role) else source.new_tensor(old['target']).reshape_as(source)
        app = dict(origin=q['identity'], version=q['version'])
        signature, payload = _payload(role, source, action, target, old['anchor'],
                                     participant_id=pid, application=app)
        if signature in seen:
            continue
        seen.add(signature)
        found = archive.db.execute('SELECT id FROM unknown_bindings WHERE signature=?',
                                   (signature,)).fetchone()
        result.append(dict(signature=signature, payload=payload,
            question=None if found is None else _row(archive, found[0]),
            recalled=False, recall_source='application'))
    return result


def _goal_composition_proposals(engine, proposals, source, target, anchor):
    """Apply a recalled response law to a different, already witnessed goal.

    This is a concrete inverse call: law A(current condition, goal B) -> action.
    A supplies conditional knowledge; B supplies a known operand, never a new
    response label. Both are existing bounded reads. The original solver and
    real executor still decide and realize the action.
    """
    if (target is None or not isinstance(anchor, str) or not anchor.startswith('episode:')
            or target.shape != source.shape):
        return []
    archive = _archive(engine)
    try:
        goal = _evidence(archive, int(anchor.split(':')[1]))[0]
    except (ValueError, IndexError):
        return []
    if (not goal.observed or goal.encoded or not is_response_port(goal.kind) or
            not torch.equal(goal.outcome.to(target), target.reshape_as(goal.outcome))):
        return []
    participant = str(getattr(engine, '_current_target_participant', None) or 'mother')
    seen = {p['signature'] for p in proposals}
    result = []
    for p in proposals:
        q = p.get('question')
        if not p.get('recalled') or q is None:
            continue
        old = q['payload']
        # A conditional law for one receiver is not silently a law for another.
        if old.get('participant_id', 'mother') != participant:
            continue
        facts = tuple(e for e in _supports(archive, q['identity']) if is_response_port(e.kind))
        if not facts or anchor in {e.fact_id for e in facts}:
            continue
        if old.get('target') is not None and torch.equal(
                source.new_tensor(old['target']).reshape_as(target), target):
            continue
        app = dict(origin=q['identity'], version=q['version'], goal=anchor)
        signature, payload = _payload(Port.ACTION, source, source, target, anchor,
                                     participant_id=participant, application=app)
        if signature in seen:
            continue
        seen.add(signature)
        found = archive.db.execute('SELECT id FROM unknown_bindings WHERE signature=?',
                                   (signature,)).fetchone()
        result.append(dict(signature=signature, payload=payload,
            question=None if found is None else _row(archive, found[0]),
            recalled=False, recall_source='goal_composition'))
    return result


def candidates(engine, state, source, initial_action, target_raw, anchor, *,
               retained_packet=_DEFAULT_RECEIPT, state_transform=None):
    """Current three open roles plus one question recalled by the EXISTING read.

    The selector learns whether to resume an old question. No fixed persistence
    schedule, question bonus or source-location information is introduced.
    """
    archive, model, m = _archive(engine), engine.model, engine.model.memory
    chain_schema = int(getattr(engine, 'question_chain_schema', 0) or 0)
    chain_v2 = chain_schema >= 2
    active_pid = str(getattr(engine, '_current_target_participant', None) or 'mother')
    directed = active_pid != 'open' and getattr(getattr(engine, 'world', None), 'event_world_v21', None) is not None
    candidate_participants = tuple(getattr(engine, '_candidate_participants', ()) or ())
    roles = [Port.MOTHER, Port.ACTION, Port.CONDITION]
    if chain_v2 and target_raw is not None and len(candidate_participants) >= 2:
        roles.append(Port.PARTICIPANT)
    proposals=[]
    for role in roles:
        if not is_response_port(role) and target_raw is None:
            continue
        signature,payload=_payload(role,source,initial_action if is_response_port(role) else source,
                                    None if is_response_port(role) else target_raw,anchor,
                                    participant_id=active_pid)
        found=archive.db.execute('SELECT id FROM unknown_bindings WHERE signature=?',(signature,)).fetchone()
        proposals.append(dict(signature=signature,payload=payload,
            question=None if found is None else _row(archive,found[0]),recalled=False,
            recall_source='fresh'))
    packet=(getattr(engine,'_retained_question_receipt',None)
            if retained_packet is _DEFAULT_RECEIPT else retained_packet)
    if packet is not None:
        mapping=archive.hot.get(str(packet['anchor']))
        if (mapping is not None and int(m.last_write[packet['anchor']])==packet['stamp'] and
                archive._signature(packet['anchor'])==mapping['signature']):
            row=archive.db.execute('SELECT u.id,u.signature FROM unknown_bindings u '
                'JOIN unknown_turns t ON t.unknown_id=u.id WHERE t.episode_id=?',
                (mapping['id'],)).fetchone()
            if row and all(p['signature']!=row[1] for p in proposals):
                q=_row(archive,row[0])
                if not directed or q['payload'].get('participant_id', 'mother') in (active_pid, 'open'):
                    proposals.append(dict(signature=row[1],payload=q['payload'],question=q,recalled=True,
                        recall_source='episode_receipt'))
    if chain_schema >= 1:
        active = getattr(engine, '_active_concern', None)
        if isinstance(active, dict) and active.get('unknown_id'):
            row = archive.db.execute('SELECT id,signature FROM unknown_bindings WHERE id=?',
                                     (active['unknown_id'],)).fetchone()
            if row and all(p['signature'] != row[1] for p in proposals):
                q = _row(archive, row[0])
                if q is not None and (not directed or q['payload'].get('participant_id', 'mother') in (active_pid, 'open')):
                    proposals.append(dict(signature=row[1], payload=q['payload'], question=q,
                                          recalled=True, recall_source='active_concern'))
    applications = revision_of(engine) >= Revision.OPEN_APPLICATIONS
    if applications:
        proposals.extend(_application_proposals(engine, proposals, source))
    if revision_of(engine) >= Revision.GOAL_COMPOSITION:
        proposals.extend(_goal_composition_proposals(engine, proposals, source, target_raw, anchor))
    if revision_of(engine) >= Revision.GENERATIVE_DISCOVERY:
        from scripts.ib_local.relation_discovery import propose_unknown_binding
        disc_prop = propose_unknown_binding(engine, source, anchor, participant_id=active_pid)
        if disc_prop is not None:
            d_sig, d_payload = _payload(
                disc_prop['role'], disc_prop['source'], disc_prop['action'], disc_prop['target'],
                disc_prop['anchor'], participant_id=disc_prop['participant_id'],
            )
            d_payload['discovered_relation_id'] = disc_prop['discovered_relation_id']
            d_payload['parent_discovered_ids'] = disc_prop['parent_discovered_ids']
            if all(p['signature'] != d_sig for p in proposals):
                found_d = archive.db.execute('SELECT id FROM unknown_bindings WHERE signature=?',
                                             (d_sig,)).fetchone()
                proposals.append(dict(
                    signature=d_sig, payload=d_payload,
                    question=None if found_d is None else _row(archive, found_d[0]),
                    recalled=False, recall_source='discovered_relation',
                ))
    # A fresh forward question may append one alternate binding. That binding
    # passes through this same loop with its own evidence and identity.
    for proposal in proposals:
        q,payload=proposal['question'],proposal['payload']
        from scripts.ib_local.relation_retention_use import load
        if q is not None:
            bound_state = _with_constraints(archive, state, q)
        else:
            premises = _premises_from_payload(payload, source)
            pending_constraints = (() if chain_v2 else
                tuple(e for eid in _seed(archive,state) for e in _evidence(archive,eid)))
            bound_state = replace(
                state,
                binding=Variable('pending:'+proposal['signature'], Port(payload['role'])),
                constraints=pending_constraints,
                retention_use=load(model, 'pending:'+proposal['signature']),
                binding_premises=premises, inherited=(),
            )
            if chain_schema >= 1:
                from scripts.ib_local.question_evidence_chain import build_admission_contract
                bound_state = replace(bound_state, admission_contract=build_admission_contract(
                    bound_state, participant_id=premises.get('participant_id'), is_opening_turn=True,
                ))
            bound_state = _inherit_parent(archive, bound_state, payload)
        if getattr(model,'joint_relation_update_schema',None)==1:
            canonical=getattr(model,'joint_relation_update_revision',1)>=3
            bound_state=replace(bound_state,organization=replace(state,binding=None,
                constraints=bound_state.constraints if canonical else (),extra=(),
                evidence_bound=canonical,organization=None,variable_uses=()),evidence_bound=canonical)
        from scripts.ib_local.relation_retention_use import with_prior
        from scripts.ib_local.relation_evidence import evidence_key
        bound_state = replace(bound_state, retention_use=with_prior(model, bound_state.retention_use,
            load(model, f'relation:{state.identity}:{state.generation}'),
            [evidence_key(f) for f in bound_state.constraints]))
        if state_transform is not None:
            bound_state=state_transform(proposal,bound_state)
        raw=lambda name: source.new_tensor(payload[name]).reshape(1,-1)
        role=Port(payload['role']);s,a=raw('source'),raw('action')
        slots=real_evidence(model,state,Port.MOTHER)
        probe_enabled = (revision_of(engine) >= Revision.OPERATOR_GEOMETRY
                         and bound_state.inheritance is not None
                         and active_pid != 'open' and payload['participant_id'] == active_pid)
        if probe_enabled:
            from scripts.ib_local.selective_inheritance import question_probe_values
            history_facts = [f for f in bound_state.constraints + bound_state.inherited
                             if f.observed and not f.encoded and is_response_port(f.kind)]
            base_acts = [a] if torch.equal(s, source) else [source, transported_actions(source, s, a)]
            alternatives = [transported_actions(source, f.source, f.action) for f in history_facts]
            raw_menu = torch.cat([*base_acts, *alternatives])
            duplicate = (raw_menu[:, None] == raw_menu[None, :]).all(-1).tril(-1).any(-1)
            menu = raw_menu[~duplicate][:engine.binding_proposal_budget]
        if is_response_port(role):
            if probe_enabled:
                gains = question_probe_values(engine, bound_state, source, menu)
                if torch.equal(s, source):
                    proposal['probe_value'] = gains[0]
                if proposal['recall_source'] != 'family_probe':
                    best = int(gains.argmax())
                    if gains[best] > float(proposal.get('probe_value', 0.)):
                        sig, other = _payload(Port.MOTHER, source, menu[best:best+1], None, anchor,
                                              participant_id=active_pid)
                        other['transfer_prior_relation'] = int(payload.get('transfer_prior_relation', state.identity))
                        if all(p['signature'] != sig for p in proposals):
                            row = archive.db.execute('SELECT id FROM unknown_bindings WHERE signature=?',
                                                     (sig,)).fetchone()
                            proposals.append(dict(signature=sig, payload=other, recalled=False,
                                question=_row(archive, row[0]) if row else None, recall_source='family_probe',
                                incumbent_probe_value=float(proposal.get('probe_value', 0.))))
            y=infer_role(model,bound_state,open_role=role,condition=s,action=a,
                         ridge=engine.relation_ridge)['mean']
        elif role == Port.PARTICIPANT:
            y=model.encoder(raw('target'))
        else:
            y=model.encoder(raw('target'))
            facts=[e for e in bound_state.constraints + (bound_state.inherited if applications else ())
                   if is_response_port(e.kind)]
            old_s=(torch.cat([e.source for e in facts]) if facts else m.source[slots])
            old_a=(torch.cat([e.action for e in facts]) if facts else m.action[slots])
            budget = engine.binding_proposal_budget
            options=(torch.cat((s,transported_actions(s, old_s, old_a)))[:budget]
                     if role==Port.ACTION else torch.cat((s,old_s))[:budget])
            inferred=infer_role(model,bound_state,open_role=role,condition=s,action=a,
                                candidates=options,observed=y,ridge=engine.relation_ridge)
            # A nonlinear action/condition is a concrete binding, not the
            # arithmetic mixture of incompatible applications. Its inference
            # is trained by the original observed inverse-binding likelihood.
            if applications:
                if probe_enabled and role == Port.ACTION and torch.equal(s, source):
                    act_gains = question_probe_values(engine, bound_state, source, options)
                    from scripts.ib_local.navigation_gain_units import WOOD_GAIN_SCALE
                    index = int((WOOD_GAIN_SCALE * inferred['scores'] + act_gains).argmax())
                    proposal['probe_value'] = act_gains[index]
                else:
                    index = int(inferred['log_weights'].argmax())
                if probe_enabled:
                    gains = question_probe_values(engine, bound_state, source, menu)
                    if role == Port.CONDITION and torch.equal(s, source):
                        proposal['probe_value'] = gains[0]
                    best = int(gains.argmax())
                    if gains[best] > float(proposal.get('probe_value', 0.)):
                        sig, other = _payload(Port.MOTHER, source, menu[best:best+1], None, anchor,
                                              participant_id=active_pid)
                        other['transfer_prior_relation'] = int(payload.get('transfer_prior_relation', state.identity))
                        if all(p['signature'] != sig for p in proposals):
                            row = archive.db.execute('SELECT id FROM unknown_bindings WHERE signature=?',
                                                     (sig,)).fetchone()
                            proposals.append(dict(signature=sig, payload=other, recalled=False,
                                question=_row(archive, row[0]) if row else None, recall_source='family_probe',
                                incumbent_probe_value=float(proposal.get('probe_value', 0.))))
                inferred_value = options[index:index+1]
                proposal['binding_alternative'] = dict(index=index, count=len(options))
            else:
                inferred_value=(inferred['log_weights'].exp()[:,None]*options).sum(0,keepdim=True)
            if role==Port.ACTION:a=inferred_value
            else:s=inferred_value
        proposal.update(state=bound_state,role=role,source=s,action=a,target=y)
    return [p for p in proposals if p['recall_source'] != 'family_probe' or
            p.get('probe_value', 0.) > p['incumbent_probe_value']]


def select(engine, proposal, state):
    archive=_archive(engine)
    q=_open(engine,state,proposal['payload'],proposal['signature'])
    if getattr(engine.model,'joint_relation_update_schema',None)==1:
        from scripts.ib_local.joint_relation_update import register_use
        register_use(engine,state,q)
    bound_state=_with_constraints(archive,state,q)
    active_pid = str(q['payload'].get('participant_id') or proposal['payload'].get('participant_id') or getattr(engine, '_current_target_participant', None) or 'mother')
    prior_rel = q['payload'].get('transfer_prior_relation', int(state.identity))
    engine._shared_question_receipt=dict(identity=q['identity'],version=q['version'],
        role=proposal['role'].value,recalled=proposal['recalled'],
        recall_source=proposal.get('recall_source', 'episode_receipt' if proposal['recalled'] else 'fresh'),
        relation_identity=state.identity,signature=proposal['signature'],
        participant_id=active_pid, transfer_prior_relation=prior_rel)
    if q['payload'].get('application') is not None:
        engine._shared_question_receipt['application'] = dict(bound_state.binding_premises['application'])
        engine._shared_question_receipt['inherited_facts'] = [e.fact_id for e in bound_state.inherited]
        inheritance = bound_state.inheritance
        if inheritance is not None and len(inheritance) > 3 and inheritance[1] >= 0.:
            engine._shared_question_receipt['shared_support_episode'] = inheritance[4]
    elif revision_of(engine) >= Revision.FAMILY_PROBE and bound_state.inheritance is not None:
        if bound_state.inherited:
            engine._shared_question_receipt['inherited_facts'] = [e.fact_id for e in bound_state.inherited]
        inheritance = bound_state.inheritance
        if len(inheritance) > 3 and inheritance[1] >= 0.:
            engine._shared_question_receipt['shared_support_episode'] = inheritance[4]
    if proposal.get('binding_alternative') is not None:
        engine._shared_question_receipt['binding_alternative'] = dict(proposal['binding_alternative'])
    return bound_state



def commit(engine, row):
    """Actual participation supplies a conditional constraint, NOT an answer.

    In particular, performing an action does not prove it achieves a previously
    desired outcome. The posterior must predict the actually observed result.
    """
    archive=_archive(engine); state=engine._program_question_state
    identity=state.binding.identity
    chain_v2 = int(getattr(engine, 'question_chain_schema', 0) or 0) >= 1
    channel = str((row.get('world') or {}).get('channel') or row.get('interaction_mode') or 'unknown')
    event_clock = int(getattr(engine, 'autonomous_event_clock', 0))
    if chain_v2:
        from scripts.ib_local.question_evidence_chain import (
            ensure_tables, measure_question_progress, record_participation, save_progress,
        )
        ensure_tables(archive)
    if not row['causal_program']['evidence_committed']:
        vars(engine).pop('_resumed_open_call_outcome', None)
        if chain_v2:
            with archive.db:
                record_participation(
                    archive,
                    unknown_id=identity,
                    episode_id=None,
                    event_clock=event_clock,
                    question_version=int(engine._shared_question_receipt['version']),
                    turn_kind='external',
                    admitted=False,
                    admission_score=0.0,
                    admission_reason='episode_not_individually_valid',
                    channel=channel,
                )
            return dict(identity=identity,committed=False,evidence_admitted=False,
                        participation_recorded=True,reason='real episode not individually valid')
        return dict(identity=identity,committed=False,reason='real episode not individually valid')
    archive.sync()
    committed_identity = row['causal_program'].get('committed_episode_identity')
    eid=(int(committed_identity.split(':')[1]) if committed_identity else
         archive.hot[str(row['episode_slot'])]['id'])
    evidence=_evidence(archive,eid)[0]
    pending = getattr(engine, '_resumed_open_call_outcome', None)
    if pending is None:
        pending = getattr(engine, '_finite_use_commit_pending', None)
    successor = None
    if (isinstance(pending, dict) and pending.get('episode_id') == eid
            and pending.get('source_binding') == state.binding):
        successor = pending.get('successor')
    if successor is not None:
        # Persist the evidence already selected by the causal payment. Do
        # not ask another view of the body to repeat that selection.
        for name in ("source", "action", "outcome"):
            torch.testing.assert_close(getattr(evidence, name), pending[name], rtol=0, atol=0)
        updated = successor
    else:
        updated = revise(state, evidence, model=engine.model)
    admission = updated.evidence_admission
    admitted = True if admission is None else bool(admission.get('admitted', True))
    from scripts.ib_local.relation_evidence import state_episode_ids
    # Keep the legacy order for bodies that still issue the old receipt.
    if successor is not None:
        ids = state_episode_ids(engine.model, updated)
    else:
        ids = list(dict.fromkeys(int(e.fact_id.split(':')[1]) for e in
                   updated.constraints+updated.extra if e.observed and e.fact_id.startswith('episode:')))
        if len(ids) > len(state.valid):
            raise RuntimeError('shared unknown exceeded evidence budget')
    from scripts.ib_local.relation_retention_use import commit as commit_use, filtered
    progress_info = (measure_question_progress(
        engine, state, updated, evidence, admitted=admitted,
        metal_g=row.get('metal_g'), channel=channel) if chain_v2 else None)
    if chain_v2:
        with archive.db:
            record_participation(
                archive,
                unknown_id=identity,
                episode_id=eid,
                event_clock=event_clock,
                question_version=int(engine._shared_question_receipt['version']),
                turn_kind='external',
                admitted=admitted,
                admission_score=float(admission['score']) if admission else 1.0,
                admission_reason=str(admission['reason']) if admission else 'legacy_unfiltered',
                channel=channel,
            )
            save_progress(archive, identity, progress_info['persisted'])
    if admitted:
        from scripts.ib_local.lifecore_change import (
            commit_lifecore_change,
            get_lifecore_store,
            hydrate_lifecore_object,
            persist_lifecore_object,
        )
        from scripts.ib_local.lifecore_exec import (
            EditSpec,
            LifecycleState,
            build_unknown_premise_closure,
        )

        store = get_lifecore_store(archive)
        u_key = str(identity) if str(identity).startswith('unknown:') else f'unknown:{identity}'
        if u_key not in store.records:
            hydrate_lifecore_object(archive, store, u_key)
        part_id = str(
            engine._shared_question_receipt.get('participant_id')
            or getattr(engine, '_current_target_participant', None)
            or 'mother'
        )
        u_ver = int(engine._shared_question_receipt['version'])
        action_anchor = None
        if getattr(state.binding, 'action', None) is not None and hasattr(engine.model, 'encoder'):
            action_anchor = engine.model.encoder(state.binding.action.reshape(1, -1))[0].detach().cpu().tolist()
        if u_key not in store.records:
            u_init = store.register(
                u_key,
                build_unknown_premise_closure(
                    str(identity),
                    support_count=max(0, len(ids) - 1),
                    participant_id=part_id,
                    action_anchor=action_anchor,
                    version=u_ver,
                ),
                lifecycle=LifecycleState(support_state='supported', call_worth='callable', residency='hot'),
                version=u_ver,
                metadata={'participant_id': part_id},
            )
            persist_lifecore_object(archive, u_init, clock=int(engine.model.memory.clock))
        cur_u = store.records[u_key]
        payload_u = {
            'unknown_id': identity,
            'observed_episode': int(eid),
            'support': len(ids),
            'episode_ids': [int(x) for x in ids],
            'question_version': int(engine._shared_question_receipt['version']),
            'participant_id': part_id,
            'action_anchor': action_anchor,
        }
        commit_lifecore_change(
            archive,
            store,
            EditSpec(
                target_id=u_key,
                source_version=int(cur_u.version),
                edit_kind='bind_unknown_premise',
                payload=payload_u,
            ),
            clock=int(engine.model.memory.clock),
            outcome_info={'observed_episode': int(eid), 'support': len(ids)},
        )
        commit_use(engine.model, getattr(state, 'retention_use', None),
                   filtered(getattr(updated, 'retention_use', None), [f'episode:{x}' for x in ids]))
        archive._unknown_evidence_cache[identity] = tuple(ids)
        archive._relation_vars_cache.clear()
    q=_row(archive,identity)
    receipt=dict(identity=identity,committed=admitted,version_before=engine._shared_question_receipt['version'],
                version_after=q['version'],support=len(ids),observed_episode=eid,
                shared_revision=successor is not None,
                open_call_ref=(pending.get('open_call_ref') if isinstance(pending, dict) else None),
                resumed_from_continuation=(bool(pending.get('resumed_from_continuation', False)) if isinstance(pending, dict) else False),
                meaning=('observed mechanism constraint, not equality to an inverse-query answer'
                         if admitted else 'participated without admitting off-premise episode into constraints'))
    if chain_v2:
        receipt['evidence_admitted'] = admitted
        receipt['participation_recorded'] = True
        receipt['admission'] = admission
        receipt['placement'] = (admission or {}).get('placement', 'admitted_direct' if admitted else 'off_premise_unrelated')
        receipt['revision_effect'] = (admission or {}).get('revision_effect', 'supplement' if admitted else 'none')
        receipt['participant_id'] = str(
            engine._shared_question_receipt.get('participant_id')
            or getattr(engine, '_current_target_participant', None)
            or 'mother'
        )
        if 'transfer_prior_relation' in engine._shared_question_receipt:
            receipt['transfer_prior_relation'] = engine._shared_question_receipt['transfer_prior_relation']
        receipt['progress'] = progress_info['step']
    if admitted and getattr(updated,'retention_use',None) is not None:
        receipt['retention_use']=dict(trace=updated.retention_trace,
            scope=updated.retention_use.scope,revision=updated.retention_use.revision,
            moments=list(filtered(updated.retention_use,[f'episode:{x}' for x in ids]).moments))
    if getattr(engine.model,'joint_relation_update_schema',None)==1:
        receipt['dependent_relations']=archive.db.execute(
            'SELECT COUNT(*) FROM relation_variables WHERE unknown_id=?',(identity,)).fetchone()[0]
        receipt['propagation']=('new unknown version; dependents re-execute on next use; pending snapshots unchanged'
                                if admitted else 'unchanged unknown version; rejected off-premise episode recorded as participation only')
    return receipt


@torch.no_grad()
def publish_discovery(engine, receipt):
    """Update the discovery prior after evidence verification and credit payment."""
    eid = receipt.get('observed_episode')
    if eid is None or revision_of(engine) < Revision.GENERATIVE_DISCOVERY:
        return
    from scripts.ib_local.relation_discovery import observe_consequence, propose_and_validate

    archive = _archive(engine)
    evidence = _evidence(archive, eid)[0]
    splits = observe_consequence(engine, evidence.source, evidence.action, evidence.outcome)
    if splits:
        receipt['discovered_counterexample_splits'] = splits
    participant = str(
        receipt.get('participant_id')
        or engine._shared_question_receipt.get('participant_id')
        or getattr(engine, '_current_target_participant', None)
        or 'mother'
    )
    surprise = float((receipt.get('progress') or {}).get('surprise_z2', 0.0))
    if receipt['committed'] or surprise > 1.2:
        record = propose_and_validate(engine, participant_id=participant)
        if record is not None:
            receipt['discovered_relation_admitted'] = {
                k: record[k] for k in ('id', 'rank', 'supported_roles', 'parent_ids',
                                       'val_log_score_gain', 'discovery_ms')
            }
    question = _row(archive, receipt['identity'])
    if question and question['payload'].get('discovered_relation_id'):
        receipt['discovered_relation_id'] = question['payload']['discovered_relation_id']
