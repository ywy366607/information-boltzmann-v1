from __future__ import annotations

from dataclasses import dataclass, replace
import json
import sqlite3
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from scripts.ib_local.causal_relation_program import (
    Evidence, Port, mechanism_hypotheses, posterior, revise,
)
from scripts.ib_local.generative_relations import GenerativeBank, _fast_loo_scores
from scripts.ib_local.selective_inheritance import read_family_scope, record
from scripts.ib_local.successor_joint_reference import residual_scatter


def _dual_posterior_reference(x, y, query, ridge, noise_prior=None):
    gram = x @ x.T
    kernel = gram + ridge * torch.eye(len(x), device=x.device, dtype=x.dtype)
    factor = torch.linalg.lu_factor(kernel)
    solved = torch.linalg.lu_solve(*factor, torch.cat((y, x @ query.T), -1))
    coeff, proj = solved.split((y.shape[-1], len(query)), -1)
    mean = (query @ x.T) @ coeff
    leverage = ((query.square().sum(-1) - (query @ x.T * proj.T).sum(-1)) / ridge).clamp_min(0)
    alpha = 1. + len(x) / 2.
    rss = y.square().sum(0) - (y * (gram @ coeff)).sum(0)
    if noise_prior is None:
        noise = ((1. + .5 * rss).clamp_min(torch.finfo(y.dtype).eps) / alpha).detach()
    else:
        noise = (noise_prior + .5 * rss.detach().clamp_min(0)) / alpha
    scale2 = (1. + leverage[:, None]) * noise
    return dict(mean=mean, scale2=scale2, noise=noise, leverage=leverage,
                coefficient=coeff, kernel=kernel, factor=factor)


@pytest.mark.parametrize('use_prior', [False, True])
def test_primal_posterior_and_quadrature_match_dual_exactly(use_prior):
    torch.manual_seed(7)
    n, dx, dy, q = 40, 12, 6, 5
    x = torch.randn(n, dx, dtype=torch.float64, requires_grad=True)
    y = torch.randn(n, dy, dtype=torch.float64, requires_grad=True)
    query = torch.randn(q, dx, dtype=torch.float64)
    ridge = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
    noise_prior = torch.linspace(0.4, 1.4, dy, dtype=torch.float64) if use_prior else None

    primal_dist = posterior(x, y, query, ridge, noise_prior=noise_prior)
    assert primal_dist['primal_factor'] is not None
    assert primal_dist['kernel'] is None

    dual_dist = _dual_posterior_reference(x.detach(), y.detach(), query, float(ridge.detach()), noise_prior=noise_prior)
    for key in ('mean', 'scale2', 'noise', 'leverage', 'coefficient'):
        torch.testing.assert_close(primal_dist[key], dual_dist[key], rtol=1e-10, atol=1e-10)

    # Mechanism quadrature equivalence
    h = 4
    directions = torch.randn(h, dx, dy, dtype=torch.float64)
    obs_dir = torch.randn(h, n + 2, dy, dtype=torch.float64)
    dual_full = dict(dual_dist, x=x.detach(), ridge=float(ridge.detach()))
    q_primal = mechanism_hypotheses(primal_dist, query, directions, obs_dir)
    q_dual = mechanism_hypotheses(dual_full, query, directions, obs_dir)
    torch.testing.assert_close(q_primal, q_dual, rtol=1e-10, atol=1e-10)

    # Residual scatter equivalence
    sc_primal = residual_scatter(x.detach(), y.detach(), float(ridge.detach()))
    kernel_d = x.detach() @ x.detach().T + float(ridge.detach()) * torch.eye(n, dtype=torch.float64)
    sc_dual = float(ridge.detach()) * y.detach().T @ torch.linalg.solve(kernel_d, y.detach())
    torch.testing.assert_close(sc_primal, sc_dual, rtol=1e-10, atol=1e-10)

    # Autograd gradient check wrt x, y, ridge
    loss_p = primal_dist['mean'].square().sum()
    gx_p, gy_p, gr_p = torch.autograd.grad(loss_p, (x, y, ridge))

    xd = x.detach().requires_grad_(True)
    yd = y.detach().requires_grad_(True)
    rd = ridge.detach().requires_grad_(True)
    dual_g = _dual_posterior_reference(xd, yd, query, rd, noise_prior=noise_prior)
    loss_d = dual_g['mean'].square().sum()
    gx_d, gy_d, gr_d = torch.autograd.grad(loss_d, (xd, yd, rd))
    torch.testing.assert_close(gx_p, gx_d, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(gy_p, gy_d, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(gr_p, gr_d, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize('n,dx', [(6, 12), (24, 8)])
def test_fast_loo_scores_matches_bruteforce_posterior(n, dx):
    from scripts.ib_local.causal_relation_program import log_score
    torch.manual_seed(11 + n)
    dy = 5
    x = torch.randn(n, dx, dtype=torch.float64)
    y = torch.randn(n, dy, dtype=torch.float64)
    ridge = 1.75
    noise_prior = torch.linspace(0.5, 1.5, dy, dtype=torch.float64)

    fast = _fast_loo_scores(x, y, ridge, noise_prior)
    brute = []
    for i in range(n):
        mask = torch.ones(n, dtype=torch.bool)
        mask[i] = False
        d = posterior(x[mask], y[mask], x[i:i + 1], ridge, noise_prior=noise_prior)
        brute.append(log_score(d, y[i:i + 1])[0])
    torch.testing.assert_close(fast, torch.stack(brute), rtol=1e-10, atol=1e-10)


def test_schema12_non_destructive_family_consolidation():
    torch.manual_seed(19)
    d = 8
    cap_mem = 64
    bank = GenerativeBank(d, d, capacity=4, evidence_budget=8, hypotheses=4,
                          device='cpu', dtype=torch.float32)

    mem = SimpleNamespace(
        capacity=cap_mem,
        occupied=torch.zeros(cap_mem, dtype=torch.bool),
        count=torch.zeros(cap_mem, dtype=torch.long),
        last_write=torch.zeros(cap_mem, dtype=torch.long),
        mother_valid=torch.zeros(cap_mem, dtype=torch.bool),
        mother_stamp=torch.zeros(cap_mem, dtype=torch.long),
        internal_valid=torch.zeros(cap_mem, dtype=torch.bool),
        internal_stamp=torch.zeros(cap_mem, dtype=torch.long),
        source=torch.zeros(cap_mem, d),
        action=torch.zeros(cap_mem, d),
        mother_next=torch.zeros(cap_mem, d),
        internal_next=torch.zeros(cap_mem, d),
        clock=20,
        threshold=0.7,
    )

    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE relations (id INTEGER PRIMARY KEY, generation INTEGER, version INTEGER, condition BLOB, touched INTEGER)')
    db.execute('CREATE TABLE relation_program (relation_id INTEGER PRIMARY KEY, payload TEXT)')
    archive = SimpleNamespace(db=db, sync=lambda: None, _law_family_cache={'stale': 1})

    model = SimpleNamespace(
        encoder=lambda t: t,
        long_predictor=lambda sa: torch.zeros(len(sa), d),
        mother_from_boundary=lambda b: torch.zeros_like(b),
        memory=mem,
        causal_relations=bank,
        causal_relation_ridge=0.1,
        joint_relation_update_revision=1,
        joint_relation_update_schema=None,
        _shared_revision_learning_schema=12,
        _causal_archive=archive,
    )

    # Same underlying linear law W across surface-distant conditions (cosine < 0.2)
    W = torch.randn(d, d) * 0.8
    W_orth = torch.randn(d, d) * 0.8
    cond0 = torch.tensor([1., 0., 0., 0., 0., 0., 0., 0.])
    cond1 = torch.tensor([0., 1., 0., 0., 0., 0., 0., 0.])  # orthogonal (cos=0)
    cond2 = torch.tensor([0., 0., 1., 0., 0., 0., 0., 0.])  # orthogonal, opposite law -W
    cond3 = torch.tensor([0., 0., 0., 1., 0., 0., 0., 0.])  # orthogonal, unrelated law W_orth

    def _fill_relation(slot_idx, rid, cond, slots_range, w_mat):
        bank.identity[slot_idx] = rid
        bank.generation[slot_idx] = 1
        bank.version[slot_idx] = 1
        bank.condition[slot_idx].copy_(cond)
        bank.family[slot_idx] = rid
        bank.program_owner[slot_idx] = rid
        for k, mslot in enumerate(slots_range):
            s = cond + 0.05 * torch.randn(d)
            a = s + torch.randn(d) * 0.5
            feat = F.normalize(torch.cat((s, a - s), -1)[None], dim=-1)
            # In role_features without basis: 2*d dims, so build y = (a - s) @ w_mat which fits roles
            y = (a - s) @ w_mat
            mem.occupied[mslot] = True
            mem.count[mslot] = 1
            mem.last_write[mslot] = 100 + mslot
            mem.mother_valid[mslot] = True
            mem.mother_stamp[mslot] = 100 + mslot
            mem.source[mslot].copy_(s)
            mem.action[mslot].copy_(a)
            mem.mother_next[mslot].copy_(y)
            bank.slots[slot_idx, k] = mslot
            bank.stamps[slot_idx, k] = 100 + mslot
            bank.valid[slot_idx, k] = True
        db.execute('INSERT INTO relation_program VALUES (?, ?)', (rid, json.dumps({'family': rid})))

    _fill_relation(0, 10, cond0, range(0, 6), W)
    _fill_relation(1, 20, cond1, range(10, 16), W)
    _fill_relation(2, 30, cond2, range(20, 26), -W)
    _fill_relation(3, 40, cond3, range(30, 36), W_orth)
    assert float(F.cosine_similarity(cond0[None], cond1[None])) < 0.2

    # Observe one new compatible fact on relation 0 (cond0 -> slot 6)
    s_new = (cond0 + 0.05 * torch.randn(d))[None]
    a_new = s_new + torch.randn(1, d) * 0.5
    y_new = (a_new - s_new) @ W
    mem.occupied[6] = True
    mem.count[6] = 1
    mem.last_write[6] = 200
    mem.mother_valid[6] = True
    mem.mother_stamp[6] = 200
    mem.source[6].copy_(s_new[0])
    mem.action[6].copy_(a_new[0])
    mem.mother_next[6].copy_(y_new[0])
    ev = Evidence(s_new, a_new, y_new, Port.MOTHER, observed=True, slot=6, stamp=200)

    state0 = bank.state(0)
    state0 = replace(state0, release=0)
    j_slots_before = bank.slots[1].clone()
    j_valid_before = bank.valid[1].clone()

    updated = revise(state0, ev, model=model)
    assert updated.revision_plan['operation'] == 'share'
    assert updated.revision_plan['consolidation_schema'] == 12
    assert updated.revision_plan['other_identity'] == 20  # compatible rel 20, not incompatible rel 30

    assert bank.commit(model, state0, ev, updated=updated)
    assert int(bank.family[0]) == 10 and int(bank.family[1]) == 10
    assert int(bank.family[2]) == 30  # opposite relation remains separate
    assert int(bank.family[3]) == 40  # orthogonal-law relation remains separate
    # Non-destructive: relation 1 keeps its exact distinct local slots!
    assert torch.equal(bank.slots[1], j_slots_before)
    assert torch.equal(bank.valid[1], j_valid_before)
    # Archive relation_program synced and cache cleared
    fam20 = json.loads(db.execute('SELECT payload FROM relation_program WHERE relation_id=20').fetchone()[0])['family']
    fam30 = json.loads(db.execute('SELECT payload FROM relation_program WHERE relation_id=30').fetchone()[0])['family']
    assert fam20 == 10 and fam30 == 30
    assert archive._law_family_cache == {}


@dataclass
class _FamilyState:
    inherited: tuple = ()
    inheritance: tuple | None = None


def test_family_scope_veto_and_record():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE unknown_bindings (id TEXT, payload TEXT, version INTEGER)')
    db.execute('INSERT INTO unknown_bindings VALUES (?,?,?)', ('u1', '{}', 1))
    archive = SimpleNamespace(db=db, engine=SimpleNamespace(shared_revision_learning_schema=12))

    facts = ('ep:1', 'ep:2', 'ep:3')
    st0 = read_family_scope(archive, _FamilyState(), {}, facts, 42)
    assert st0.inherited == facts
    assert st0.inheritance == (('family:42', None), 0.0, facts)

    receipt = dict(unknown='u1', parent=['family:42', None])
    res = record(archive, receipt, 'action:1', -1.5)
    assert res is not None and not res['inherit']

    saved_payload = json.loads(db.execute("SELECT payload FROM unknown_bindings WHERE id='u1'").fetchone()[0])
    st1 = read_family_scope(archive, _FamilyState(), saved_payload, facts, 42)
    assert st1.inherited == ()
    assert st1.inheritance == (('family:42', None), -1.5, facts)

    # A different family id starts fresh at 0.0 and inherits again
    st2 = read_family_scope(archive, _FamilyState(), saved_payload, facts, 99)
    assert st2.inherited == facts


def test_schema13_family_decisions_and_positive_evsi(monkeypatch):
    from scripts.ib_local import selective_inheritance as si, shared_unknown_bindings as bindings

    @dataclass
    class S13State:
        identity: str = 'issuer'
        binding: object = None
        inheritance: tuple | None = None
        inherited: tuple = ()
        constraints: tuple = ()
        extra: tuple = ()
        valid: tuple = (False,) * 4
        binding_premises: dict | None = None
        organization: object = None
        variable_uses: tuple = ()

    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE relations (id INTEGER PRIMARY KEY, touched INTEGER)')
    db.execute('CREATE TABLE relation_program (relation_id INTEGER PRIMARY KEY, payload TEXT)')
    db.execute('CREATE TABLE unknown_bindings (id TEXT, payload TEXT, version INTEGER, touched INTEGER)')
    db.execute('CREATE TABLE unknown_evidence (unknown_id TEXT, ordinal INTEGER, episode_id INTEGER)')
    db.executemany('INSERT INTO relations VALUES (?, ?)', [(4465, 100), (4694, 110), (4729, 120)])
    db.executemany('INSERT INTO relation_program VALUES (?, ?)', [
        (4465, json.dumps({'family': 4465})),
        (4694, json.dumps({'family': 4465})),
        (4729, json.dumps({'family': 4465})),
    ])

    s1 = [1.0, 0.0]
    s2 = [0.0, 1.0]
    s3 = [1.0, 1.0]
    t1 = [2.0, 0.0]
    t2 = [0.0, 2.0]

    def row_pl(role, tpr, goal_id, target, app=None):
        pl = dict(role=role, participant_id='mother', transfer_prior_relation=tpr, anchor=goal_id, target=target)
        if app is not None:
            pl['application'] = app
        return json.dumps(pl)

    db.executemany('INSERT INTO unknown_bindings VALUES (?,?,?,?)', [
        ('issuer', row_pl('mother', 4729, 'episode:99', t1), 3, 200),
        ('sib_app', row_pl('action', 4694, 'episode:201', t1, app=dict(origin='unknown:other', version=1, goal='episode:101')), 2, 190),
        ('sib_dir', row_pl('action', 4465, 'episode:102', t2), 1, 180),
        ('sib_open', json.dumps(dict(role='action', participant_id='open', transfer_prior_relation=4465, anchor='episode:102', target=t2)), 1, 170),
    ])
    db.executemany('INSERT INTO unknown_evidence VALUES (?,?,?)', [
        ('issuer', 0, 1), ('sib_app', 0, 2), ('sib_dir', 0, 3),
    ])

    archive = SimpleNamespace(db=db)
    engine = SimpleNamespace(
        shared_revision_learning_schema=12,
        binding_proposal_budget=4,
        relation_ridge=0.1,
        reward_label_valid=lambda **kw: None,
        model=SimpleNamespace(_causal_archive=archive),
    )
    archive.engine = engine

    parent_ev = Evidence(torch.tensor([s1]), torch.tensor([s1]), torch.tensor([t1]), Port.MOTHER, True, stamp=0, fact_id='episode:0')
    goals = {
        101: Evidence(torch.tensor([s2]), torch.tensor([s1]), torch.tensor([t1]), Port.MOTHER, True, encoded=False, fact_id='episode:101'),
        102: Evidence(torch.tensor([s3]), torch.tensor([s2]), torch.tensor([t2]), Port.MOTHER, True, encoded=False, fact_id='episode:102'),
    }
    supports = {
        'sib_app': (Evidence(torch.tensor([s2]), torch.tensor([s1]), torch.tensor([t1]), Port.MOTHER, True, stamp=2, fact_id='episode:2'),),
        'sib_dir': (Evidence(torch.tensor([s3]), torch.tensor([s2]), torch.tensor([t2]), Port.MOTHER, True, stamp=3, fact_id='episode:3'),),
    }

    monkeypatch.setattr(bindings, '_supports', lambda arch, cid: supports[cid])
    monkeypatch.setattr(bindings, '_evidence', lambda arch, eid: (goals[eid],))

    def fake_with_constraints(arch, base, row):
        pl = row['payload']
        target = None if pl.get('target') is None else torch.tensor([pl['target']])
        return S13State(
            identity=row['identity'],
            binding=SimpleNamespace(identity=row['identity']),
            inheritance=(('family:4465', None), 0.5, (parent_ev,)),
            inherited=(parent_ev,),
            constraints=supports[row['identity']],
            extra=(),
            valid=(False,) * 4,
            binding_premises=dict(application=pl.get('application'), target=target,
                                  anchor=pl.get('anchor'), participant_id=pl.get('participant_id'),
                                  transfer_prior_relation=pl.get('transfer_prior_relation')),
        )

    monkeypatch.setattr(bindings, '_with_constraints', fake_with_constraints)
    monkeypatch.setattr(si, '_goal_values', lambda eng, st, f, g, r: torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
    path = dict(mother={}, value=torch.tensor([1.0, 1.0]))
    monkeypatch.setattr(si, 'compose', lambda *a, **k: path)
    monkeypatch.setattr(si, '_contact', lambda *a: (None, torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]]])))

    issuer_st = S13State(
        binding=SimpleNamespace(identity='issuer'),
        inheritance=(('family:4465', None), 0.5, (parent_ev,)),
        inherited=(parent_ev,),
        binding_premises=dict(participant_id='mother', transfer_prior_relation=4729),
        extra=(),
    )
    source = torch.tensor([[9.0, 9.0], [9.0, 9.0]])
    actions = torch.tensor([[0.0, 0.0], [1.0, 1.0]])

    evsi_s12 = si.evaluate(engine, issuer_st, source, actions, path, carry_family=True, family_weight=1.0)
    torch.testing.assert_close(evsi_s12, torch.zeros(2))
    assert 'probe_family' not in path['mother']

    engine.shared_revision_learning_schema = 13
    evsi_s13 = si.evaluate(engine, issuer_st, source, actions, path, carry_family=True, family_weight=1.0)
    assert float(evsi_s13[0]) > 0.0 and float(evsi_s13[1]) == 0.0
    assert [w['child'] for w in path['mother']['probe_family'][0]] == ['sib_app', 'sib_dir']

    # Legacy snowball family (>20 relations) must restrict strictly to anchor relation (4729), excluding 4465/4694
    db.executemany('INSERT INTO relation_program VALUES (?, ?)', [
        (5000 + i, json.dumps({'family': 4465})) for i in range(25)
    ])
    path['mother'].pop('probe_family', None)
    evsi_snowball = si.evaluate(engine, issuer_st, source, actions, path, carry_family=True, family_weight=1.0)
    torch.testing.assert_close(evsi_snowball, torch.zeros(2))


def test_schema13_family_common_publish_read_local_veto_and_expiry(monkeypatch):
    from scripts.ib_local import selective_inheritance as si, shared_unknown_bindings as bindings

    def fact(eid, value):
        src = torch.tensor([[float(value)]])
        return Evidence(src, src, src, Port.MOTHER, True, fact_id=f'episode:{eid}')

    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE unknown_bindings (id TEXT, payload TEXT, version INTEGER)')
    db.execute('CREATE TABLE relation_program (relation_id INTEGER PRIMARY KEY, payload TEXT)')
    db.execute('CREATE TABLE episodes (id INTEGER PRIMARY KEY)')
    db.execute('INSERT INTO episodes VALUES (10)')
    db.executemany('INSERT INTO relation_program VALUES (?, ?)', [
        (4806, json.dumps({'family': 4806})),
        (4818, json.dumps({'family': 4806})),
    ])
    db.executemany('INSERT INTO unknown_bindings VALUES (?,?,?)', [
        ('issuer', json.dumps({'participant_id': 'book', 'transfer_prior_relation': 4806}), 1),
        ('sib1', json.dumps({'participant_id': 'book', 'transfer_prior_relation': 4806}), 2),
        ('sib2', json.dumps({'participant_id': 'book', 'transfer_prior_relation': 4818}), 3),
        ('sib_bad', json.dumps({'participant_id': 'book', 'transfer_prior_relation': 4818}), 1),
    ])

    archive = SimpleNamespace(db=db)
    engine = SimpleNamespace(model=SimpleNamespace(_causal_archive=archive), shared_revision_learning_schema=13)
    archive.engine = engine
    fam_facts = (fact(1, 1), fact(2, 2))
    correction = fact(10, 10)
    monkeypatch.setattr(bindings, '_evidence', lambda arch, eid: (correction,))

    pending = dict(
        action_id='action:10',
        causal_use={
            si.KEY: dict(
                unknown='issuer', parent=['family:4806', None], participant='book',
                probe_family=[
                    dict(child='sib1', version=2, query='episode:1'),
                    dict(child='sib2', version=3, query='episode:2'),
                    dict(child='sib_bad', version=1, query='episode:3'),
                ],
            ),
            'finite': dict(facts=fam_facts, state=SimpleNamespace(constraints=(fact(9, 9),))),
        },
    )
    span = SimpleNamespace(event_id='event:10', producer_id='book')
    settlement = dict(
        unknown='issuer',
        finite_U=dict(verified=True, evidence_admitted=True, observed_episode=10, supports=['episode:9', 'episode:10']),
        comparisons=[],
    )
    monkeypatch.setattr(
        si, '_validated_family',
        lambda *a: [dict(w, gain=g) for w, g in zip(pending['causal_use'][si.KEY]['probe_family'], (0.2, 0.1, -0.1))],
    )
    pub = si.publish_common_support(engine, pending, span, settlement, dict(log_likelihood_ratio=1.0))
    assert pub is not None and pub['family'] == 4806 and pub['scopes'] == ['sib1', 'sib2']

    @dataclass
    class FamilyBound:
        binding: object = None
        constraints: tuple = ()
        extra: tuple = ()
        valid: tuple = (False,) * 4
        inherited: tuple = ()
        inheritance: tuple | None = None

    def read_sib(cid):
        row = bindings._row(archive, cid)
        return read_family_scope(archive, FamilyBound(binding=SimpleNamespace(identity=cid)),
                                 row['payload'], fam_facts, 4806)

    assert [f.fact_id for f in read_sib('sib1').inherited] == ['episode:1', 'episode:2', 'episode:10']
    assert [f.fact_id for f in read_sib('sib2').inherited] == ['episode:1', 'episode:2', 'episode:10']
    assert read_sib('sib_bad').inherited == fam_facts  # unvalidated excluded

    # Local veto blocks only sib1 for correction episode 10
    veto_receipt = dict(unknown='sib1', parent=['family:4806', None], participant='book', correction_episode=10)
    veto_res = record(archive, veto_receipt, 'action:11', -1.2)
    assert veto_res is not None and not veto_res['inherit']
    assert read_sib('sib1').inherited == fam_facts
    assert [f.fact_id for f in read_sib('sib2').inherited] == ['episode:1', 'episode:2', 'episode:10']

    # Version change on sib2 expires the published family support for sib2
    db.execute("UPDATE unknown_bindings SET version=4 WHERE id='sib2'")
    assert read_sib('sib2').inherited == fam_facts


def test_schema14_symmetric_modulated_basis_gates_and_reverses_slope():
    from scripts.ib_local.causal_relation_program import _modulated_basis_active, log_score, posterior, relation_features
    from scripts.ib_local.shared_relation_basis import NativeRelationBasis

    torch.manual_seed(1401)
    d = 16
    basis = NativeRelationBasis(d)
    basis.log_relevance.data.fill_(2.0)

    m13 = SimpleNamespace(relation_basis=basis, _shared_revision_learning_schema=13)
    m14 = SimpleNamespace(relation_basis=basis, _shared_revision_learning_schema=14)
    assert not _modulated_basis_active(m13)
    assert _modulated_basis_active(m14)

    s_null = torch.randn(4, d)
    phi_null = relation_features(m14, s_null, s_null)
    assert phi_null.shape == (4, 3 * d)
    assert float(phi_null[:, d:].detach().abs().max()) == 0.0
    assert relation_features(m14, s_null[:0], s_null[:0]).shape == (0, 3 * d)
    assert relation_features(m14, s_null, s_null, mother=s_null).shape == (4, 3 * d)

    # Context-gated + slope-reversing law in ONE symmetric modulated operator:
    # First half dims gate action on/off (supported vs mid-air); second half reverse action slope sign.
    half = d // 2
    w_act = torch.randn(half, d) * 0.6
    w_rev = torch.randn(d - half, d) * 0.6

    def make_batch(n):
        idx = torch.arange(n)
        src = torch.zeros(n, d)
        src[:, :half] = torch.where(idx % 2 == 0, 2.5, -2.5)[:, None]
        src[:, half:] = torch.where((idx // 2) % 2 == 0, 2.5, -2.5)[:, None]
        act = src + torch.randn(n, d) * 0.5
        gate_fall = (src[:, 0] < 0).to(src.dtype)[:, None]
        sign_resp = torch.where(src[:, half] > 0, 1.0, -1.0)[:, None]
        da = act - src
        y = gate_fall * (da[:, :half] @ w_act) + sign_resp * (da[:, half:] @ w_rev)
        return src, act, y

    tr_s, tr_a, tr_y = make_batch(64)
    te_s, te_a, te_y = make_batch(32)

    x13_tr = relation_features(m13, tr_s, tr_a)
    x13_te = relation_features(m13, te_s, te_a)
    d13 = posterior(x13_tr, tr_y, x13_te, ridge=0.05)

    x14_tr = relation_features(m14, tr_s, tr_a)
    x14_te = relation_features(m14, te_s, te_a)
    d14 = posterior(x14_tr, tr_y, x14_te, ridge=0.05)

    mse13 = float((te_y - d13['mean']).detach().square().mean())
    mse14 = float((te_y - d14['mean']).detach().square().mean())
    assert mse14 < mse13 * 0.1
    assert float(log_score(d14, te_y).detach().mean()) > float(log_score(d13, te_y).detach().mean())


def test_schema14_operator_subspace_nullspace_addressing():
    from scripts.ib_local.causal_relation_program import Port, relation_features
    from scripts.ib_local.generative_relations import GenerativeBank
    from scripts.ib_local.shared_relation_basis import NativeRelationBasis

    torch.manual_seed(1402)
    d = 12
    bank = GenerativeBank(width=d, latent=d, capacity=4, evidence_budget=8, hypotheses=4,
                          device='cpu', dtype=torch.float32)
    mem = SimpleNamespace(
        occupied=torch.zeros(32, dtype=torch.bool),
        count=torch.ones(32, dtype=torch.long),
        last_write=torch.arange(100, 132, dtype=torch.long),
        mother_valid=torch.ones(32, dtype=torch.bool),
        mother_stamp=torch.arange(100, 132, dtype=torch.long),
        source=torch.zeros(32, d),
        action=torch.zeros(32, d),
        mother_next=torch.zeros(32, d),
        internal_next=torch.zeros(32, d),
        clock=20,
        threshold=0.7,
    )
    basis = NativeRelationBasis(d)
    basis.scale.fill_(1.0)
    enc = torch.nn.Linear(d, d, bias=False)
    with torch.no_grad():
        enc.weight.copy_(torch.eye(d))
    model = SimpleNamespace(
        encoder=enc,
        long_predictor=lambda sa: torch.zeros(len(sa), d),
        mother_from_boundary=lambda b: torch.zeros_like(b),
        relation_basis=basis,
        memory=mem,
        causal_relations=bank,
        causal_relation_ridge=0.05,
        joint_relation_update_revision=1,
        _shared_revision_learning_schema=13,
    )

    # Sparse causal subspace on dims [0, 1]; dims [2:] are surface nullspace noise (different objects).
    w_true = torch.zeros(d, d)
    w_true[0, 0] = 2.0
    w_true[1, 1] = -2.0
    bank.identity[0] = 7
    bank.generation[0] = 1
    bank.version[0] = 1
    bank.program_owner[0] = 7
    cond0 = torch.tensor([1.0, 0.5] + [0.0] * (d - 2))
    bank.condition[0].copy_(cond0)
    for k in range(8):
        s = cond0.clone()
        s[0] += 0.25 * (1 if k % 2 == 0 else -1)
        s[1] += 0.25 * (1 if k < 4 else -1)
        s[2:] = torch.randn(d - 2) * 0.8
        a = s.clone()
        y = s @ w_true
        mem.occupied[k] = True
        mem.source[k].copy_(s)
        mem.action[k].copy_(a)
        mem.mother_next[k].copy_(y)
        bank.slots[0, k] = k
        bank.stamps[0, k] = 100 + k
        bank.valid[0, k] = True

    # Surface-distant query matching active subspace [0, 1] with strong orthogonal nullspace shift on [2:].
    q_match = torch.tensor([[1.0, 0.5] + [1.2] * (d - 2)])
    q_miss = torch.tensor([[-1.0, -0.5] + [1.2] * (d - 2)])
    assert float(F.cosine_similarity(q_match, cond0[None])) < 0.4

    matched13, _, score13 = bank.binding_address(model, q_match)
    assert not matched13 and float(score13) < 0.7

    model._shared_revision_learning_schema = 14
    assert relation_features(model, q_match, q_match).shape == (1, 3 * d)
    matched14, idx14, score14 = bank.binding_address(model, q_match)
    assert matched14 and idx14 == 0 and float(score14) > 0.8
    missed14, _, miss_score14 = bank.binding_address(model, q_miss)
    assert not missed14 and float(miss_score14) < 0.7


def test_schema14_cross_schema_deferred_transport_receipt(monkeypatch):
    import math
    from scripts.ib_local import causal_use_transport, shared_unknown_bindings
    from scripts.ib_local.shared_relation_basis import NativeRelationBasis

    d = 16
    basis = NativeRelationBasis(d)
    basis.scale.fill_(1.0)
    enc = torch.nn.Linear(d, d, bias=False)
    with torch.no_grad():
        enc.weight.copy_(torch.eye(d))
    model = SimpleNamespace(
        encoder=enc,
        long_predictor=lambda sa: torch.zeros(len(sa), d),
        mother_from_boundary=lambda b: torch.zeros_like(b),
        relation_basis=basis,
        memory=SimpleNamespace(clock=0, source=torch.zeros(0, d)),
        joint_relation_update_revision=3,
        _causal_archive=SimpleNamespace(),
        _shared_revision_learning_schema=14,
    )

    @dataclass
    class TransportState:
        binding: object
        constraints: tuple
        extra: tuple = ()
        valid: tuple = (True,)
        evidence_bound: bool = True
        organization: object = None
        variable_uses: tuple = ()
        inherited: tuple = ()

    f_old = Evidence(torch.ones(1, d) * 0.5, torch.ones(1, d) * 0.25, torch.zeros(1, d),
                     Port.MOTHER, True, fact_id='episode:1', stamp=10)
    f_inc = Evidence(torch.ones(1, d) * 0.3, torch.ones(1, d) * -0.4, torch.ones(1, d) * 0.2,
                     Port.MOTHER, True, fact_id='episode:2', stamp=20)
    state = TransportState(
        binding=SimpleNamespace(identity='unknown:99'),
        constraints=(f_old,),
    )

    monkeypatch.setattr(shared_unknown_bindings, '_evidence', lambda arch, eid: [f_inc])
    monkeypatch.setattr(shared_unknown_bindings, '_supports', lambda arch, uid: (f_old, f_inc))

    pred_x_256 = torch.zeros(1, 2 * d)
    engine = SimpleNamespace(
        causal_use_transport_audit=True,
        causal_use_arm='C2',
        autonomous_event_clock=50,
        relation_ridge=0.1,
        model=model,
        _use_transport_pending=dict(
            state=state,
            queries=(f_old,),
            initial_scores={'episode:1': -0.5},
            predicted_x=pred_x_256,
            prediction_event=40,
        ),
    )
    row = {'shared_unknown': {'revision': {
        'committed': True, 'identity': 'unknown:99', 'observed_episode': 2,
    }}}
    causal_use_transport.finish(engine, row)
    ut = row['use_transport']
    assert ut['committed'] is True
    assert math.isfinite(ut['incoming_feature_change']) and ut['incoming_feature_change'] > 0.0
    assert ut['feature_dimension_changed'] is True
    assert ut['predicted_feature_dim'] == 2 * d
    assert ut['actual_feature_dim'] == 3 * d
    assert not hasattr(engine, '_use_transport_pending')


def test_schema15_three_tier_gate_transitions_and_local_veto():
    from scripts.ib_local.three_tier_gate import (
        decide_tier, record_distillation_residual, record_local_veto, sketch_of,
    )

    engine = SimpleNamespace(shared_revision_learning_schema=15)
    st_cold = SimpleNamespace(identity=42, constraints=(), inherited=(), inheritance=None)
    st_mem = SimpleNamespace(identity=42, constraints=(1, 2, 3, 4), inherited=(), inheritance=None)
    st_other = SimpleNamespace(identity=99, constraints=(1, 2, 3, 4), inherited=(), inheritance=None)

    # 1. Cold start (0 supports, small slow margin) -> external_probe
    d0 = decide_tier(engine, st_cold, torch.tensor([0.50, 0.495]), residual_rms=0.12)
    assert d0['tier'] == 'external_probe' and not d0['skip_external_probe']

    # 2. Cognitive offloading (4 supports, moderate residual, vop <= c_ask, vor > c_mem) -> memory_recall
    d1 = decide_tier(engine, st_mem, torch.tensor([0.50, 0.49]), residual_rms=0.04)
    assert d1['tier'] == 'memory_recall' and d1['skip_external_probe'] and not d1['skip_memory']

    # 3. Slow weights absorbed (large margin, tiny residual) -> direct_slow on both 42 and 99
    record_distillation_residual(engine, 42, 0.002, verified=True)
    record_distillation_residual(engine, 99, 0.002, verified=True)
    d2 = decide_tier(engine, st_mem, torch.tensor([0.80, 0.20]), residual_rms=0.002)
    d_other = decide_tier(engine, st_other, torch.tensor([0.80, 0.20]), residual_rms=0.002)
    assert d2['tier'] == 'direct_slow' and d2['skip_memory'] and d2['skip_external_probe']
    assert d_other['tier'] == 'direct_slow'

    # 4. Localized counterexample veto on relation 42 re-opens ONLY relation 42
    record_local_veto(engine, 42, odds=-2.5)
    d3 = decide_tier(engine, st_mem, torch.tensor([0.80, 0.20]), residual_rms=0.002)
    d_other_after = decide_tier(engine, st_other, torch.tensor([0.80, 0.20]), residual_rms=0.002)
    assert d3['tier'] == 'external_probe' and d3['veto_active'] and not d3['skip_memory']
    assert d_other_after['tier'] == 'direct_slow' and not d_other_after['veto_active']
    assert sketch_of(engine).veto_reopens >= 1


def test_schema15_contrast_distillation_blocks_local_quirk_and_confounded_bias(monkeypatch):
    from scripts.ib_local import finite_use_value as fuv, causal_relation_program as crp
    from dataclasses import dataclass

    d = 4
    enc = torch.nn.Linear(d, d, bias=False)
    torch.nn.init.eye_(enc.weight)
    model = SimpleNamespace(
        encoder=enc,
        memory=SimpleNamespace(clock=0, source=torch.zeros(0, d)),
        joint_relation_update_revision=3,
        _shared_revision_learning_schema=15,
    )

    @dataclass
    class DistillState:
        identity: int = 7
        constraints: tuple = ()
        inherited: tuple = ()
        inheritance: object = None
        extra: tuple = ()
        valid: tuple = (True, True)
        evidence_bound: bool = True
        admission_contract: object = None
        organization: object = None
        variable_uses: tuple = ()

    f1 = Evidence(torch.tensor([[1., 0., 0., 0.]]), torch.tensor([[1., 1., 0., 0.]]),
                  torch.tensor([[1., 0., 0., 0.]]), Port.MOTHER, True, fact_id='episode:1', stamp=1)
    f2_same = Evidence(torch.tensor([[0., 1., 0., 0.]]), torch.tensor([[0., 1., 1., 0.]]),
                       torch.tensor([[1., 0., 0., 0.]]), Port.MOTHER, True, fact_id='episode:2', stamp=2)
    f2_diff = Evidence(torch.tensor([[0., 1., 0., 0.]]), torch.tensor([[0., 1., 1., 0.]]),
                       torch.tensor([[-1., 0., 0., 0.]]), Port.MOTHER, True, fact_id='episode:3', stamp=3)

    # Fake mechanism: slow base predicts 0; fast posterior matches true label accurately.
    def fake_mechanism(m, st, s, a, ridge=0.1, exclude_fact=None):
        base = torch.zeros(1, d, requires_grad=True) + 0.0 * m.encoder.weight.sum()
        mean = torch.tensor([[1., 0., 0., 0.]]) if float(s[0, 0]) > 0.5 else (
            torch.tensor([[1., 0., 0., 0.]]) if exclude_fact == 'episode:2' else torch.tensor([[-1., 0., 0., 0.]])
        )
        return dict(mean=mean, base=base, scale2=torch.full((1, d), 0.1), df=torch.tensor([5.0]))

    monkeypatch.setattr(crp, 'mechanism', fake_mechanism)
    monkeypatch.setattr(fuv, 'causal_replay_distributions',
                        lambda eng, st, facts: ([fake_mechanism(eng.model, st, f.source, f.action, exclude_fact=f.fact_id) for f in facts], [1] * len(facts)))

    engine = SimpleNamespace(
        model=model,
        relation_ridge=0.1,
        shared_revision_learning_schema=15,
        _program_question_state=DistillState(constraints=(f1, f2_same)),
    )

    # Case A: Single isolated local quirk -> blocked from slow weights in schema=15
    _, diag_single = fuv.revision_training_loss(engine, f1.source, f1.action, None, [f1])
    assert diag_single['cross_context_verified'] is False
    assert diag_single['distilled_to_slow_weights'] == 0
    assert diag_single['held_local_only'] == 1
    assert diag_single['shared_compression_loss'] == 0.0

    # Case B: Confounded constant bias across 2 contexts (y1 == y2 == +1, zero contrast) -> blocked!
    _, diag_conf = fuv.revision_training_loss(engine, f1.source, f1.action, None, [f1, f2_same])
    assert diag_conf['cross_context_verified'] is True
    assert diag_conf['contrast_verified'] is False
    assert diag_conf['confounded_bias_blocked'] is True
    assert diag_conf['distilled_to_slow_weights'] == 0
    assert diag_conf['shared_compression_loss'] == 0.0

    # Case C: Cross-context with true conditional contrast (y1=+1, y2=-1) -> distilled to slow weights!
    engine._program_question_state = DistillState(constraints=(f1, f2_diff))
    loss_good, diag_good = fuv.revision_training_loss(engine, f1.source, f1.action, None, [f1, f2_diff])
    assert diag_good['cross_context_verified'] is True
    assert diag_good['contrast_verified'] is True
    assert diag_good['confounded_bias_blocked'] is False
    assert diag_good['distilled_to_slow_weights'] == 2
    assert diag_good['shared_compression_loss'] > 0.0
    assert float(loss_good.detach()) > 0.0


def test_schema15_causal_use_utility_three_tier_bypass(monkeypatch):
    from scripts.ib_local import causal_use_value as cuv, finite_use_value as fuv
    from scripts.ib_local.three_tier_gate import record_local_veto

    expected_calls = {'n': 0}

    def counting_expected(*args, **kwargs):
        expected_calls['n'] += 1
        return torch.tensor([0.1, 0.2])

    monkeypatch.setattr(fuv, 'expected', counting_expected)
    monkeypatch.setattr(fuv, 'response_calibration', lambda *a, **k: {'weight': 0.0})
    monkeypatch.setattr(cuv, 'queries', lambda *a, **k: [])

    engine = SimpleNamespace(
        causal_use_arm='C2',
        causal_use_calibration=dict(count=0, cross=0.0, second=0.0),
        shared_revision_learning_schema=15,
        epistemic_value_schema=0,
        gamma=0.9,
        model=SimpleNamespace(),
    )
    state = SimpleNamespace(identity=55, constraints=(1, 2, 3, 4), inherited=(), inheritance=None)
    src = torch.zeros(2, 4)
    acts = torch.zeros(2, 4)

    # High slow margin + tiny residual -> Tier 0 bypasses expected()
    fc_direct = dict(path=dict(
        mother=dict(mean=torch.zeros(2, 4), base=torch.zeros(2, 4)),
        value=torch.tensor([1.0, 0.1]),
    ))
    u0 = cuv.utility(engine, state, src, acts, fc_direct, carry_expected=True)
    assert expected_calls['n'] == 0
    assert engine.three_tier_gate_last['tier'] == 'direct_slow'
    torch.testing.assert_close(u0, torch.tensor([0.9, 0.09]))

    # Localized veto forces Tier 2 -> expected() IS called
    record_local_veto(engine, 55, odds=-3.0)
    cuv.utility(engine, state, src, acts, fc_direct, carry_expected=True)
    assert expected_calls['n'] == 1
    assert engine.three_tier_gate_last['tier'] == 'external_probe'


def test_schema15_write_side_diagnostics_observer_zero_mutation():
    from information_boltzmann.budgeted_adamw import BudgetedAdamW
    from scripts.ib_local.body_weight_update import protect_body_update, step_optimizer

    torch.manual_seed(0)

    def make_pair():
        m = torch.nn.Module()
        m.encoder = torch.nn.Linear(8, 4, bias=False)
        m.long_predictor = torch.nn.Linear(4, 4, bias=False)
        m.memory = SimpleNamespace(
            occupied=torch.tensor([True, True, False, False]),
            source=torch.randn(4, 8),
        )
        return m

    torch.manual_seed(7)
    m_ref = make_pair()
    torch.manual_seed(7)
    m_obs = make_pair()
    opt_ref = BudgetedAdamW(m_ref.parameters(), lr=1e-2, tile_size=4, allocation=True, cooling=True, fused=False)
    opt_obs = BudgetedAdamW(m_obs.parameters(), lr=1e-2, tile_size=4, allocation=True, cooling=True, fused=False)

    x = torch.randn(2, 8)
    y = torch.randn(2, 4)

    # Reference step
    loss_ref = (m_ref.long_predictor(m_ref.encoder(x)) - y).square().mean()
    loss_ref.backward()
    opt_ref.step()

    # Observed step (must produce bit-identical weights)
    eng = SimpleNamespace(model=m_obs, optimizer=opt_obs, shared_revision_learning_schema=15)
    loss_obs = (m_obs.long_predictor(m_obs.encoder(x)) - y).square().mean()
    loss_obs.backward()
    with protect_body_update(eng, outcome={'shared_revision_learning': {'distilled_to_slow_weights': 2}}, observe_write=True):
        step_optimizer(eng)

    for p1, p2 in zip(m_ref.parameters(), m_obs.parameters()):
        torch.testing.assert_close(p1, p2, atol=0.0, rtol=0.0)
    diag = eng._last_write_side_diagnostics
    assert diag['encoder_grad_norm'] > 0.0
    assert diag['step_displacement_norm'] > 0.0
    assert diag['grad_step_cosine'] > 0.5
    assert diag['budget_gate_mean'] is not None
    assert diag['encoder_gram_drift'] is not None and diag['encoder_gram_drift'] >= 0.0
    assert diag['distilled_to_slow_weights'] == 2


def test_write_diagnostics_measure_after_encoder_protection():
    from contextlib import contextmanager
    from scripts.ib_local.body_weight_update import protect_body_update, step_optimizer

    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(2, 2, bias=False)
    model.memory = SimpleNamespace(occupied=torch.ones(2, dtype=torch.bool), source=torch.eye(2))
    model.encoder.weight.grad = torch.ones_like(model.encoder.weight)
    engine = SimpleNamespace(model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                             shared_revision_learning_schema=15)

    @contextmanager
    def protect():
        before = model.encoder.weight.detach().clone()
        yield
        with torch.no_grad():
            model.encoder.weight.copy_(before)

    with protect_body_update(engine, outcome={'shared_revision_learning': {'distilled_to_slow_weights': 2}}, observe_write=True), protect():
        step_optimizer(engine)
    diag = engine._last_write_side_diagnostics
    assert diag['raw_encoder_gram_drift'] > 0.01
    assert diag['encoder_gram_drift'] == 0.0
    assert not diag['write_friction_flags']['memory_drifted']


def test_coupled_response_write_preserves_support_and_held_responses():
    from scripts.ib_local.shared_response_write import coupled_direction

    x = torch.tensor([[1., 2., 1.], [1., -1., 1.]], dtype=torch.float64)
    old = torch.tensor([[1., 1., 0.]], dtype=x.dtype)
    residual = torch.tensor([[2., -1.], [-1., 1.]], dtype=x.dtype)
    support = torch.tensor([[True, True, False], [True, True, True]])
    step = coupled_direction(x, residual, old, support, 0.1)
    assert not step[~support].any()
    torch.testing.assert_close(old @ step.T, torch.zeros(1, 2, dtype=x.dtype))
    assert (residual - x @ step.T).square().sum() < residual.square().sum()

    rotation = torch.tensor([[0.6, -0.8, 0.], [0.8, 0.6, 0.], [0., 0., 1.]], dtype=x.dtype)
    rotated = coupled_direction(x @ rotation, residual, old @ rotation, support, 0.1)
    torch.testing.assert_close(rotated, step @ rotation)


def test_schema16_one_native_step_consumes_verified_response_write():
    from scripts.ib_local.shared_response_write import prepare
    from scripts.ib_local.body_weight_update import protect_body_update, step_optimizer

    model = torch.nn.Module()
    model.encoder = torch.nn.Identity()
    model.long_predictor = torch.nn.Linear(4, 2, bias=False)
    model.mother_from_boundary = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.long_predictor.weight.copy_(torch.eye(2, 4))
        model.mother_from_boundary.weight.zero_()
    port = model.mother_from_boundary
    opt = torch.optim.SGD(port.parameters(), lr=0.1)
    engine = SimpleNamespace(model=model, optimizer=opt, relation_ridge=0.1,
                             shared_revision_learning_schema=16)
    xs = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
    ys = torch.tensor([[1.4, -0.4], [-0.4, 1.4]])
    facts = [SimpleNamespace(source=x[None], action=torch.zeros(1, 2)) for x in xs]
    predictions = [dict(mean=y[None], scale2=torch.ones(1, 2)) for y in ys]
    engine._pending_shared_response_write = prepare(facts, predictions, [0, 1])
    grad = torch.full_like(port.weight, 0.2)
    native = -0.1 * grad
    port.weight.grad = grad

    with protect_body_update(engine, outcome={'shared_revision_learning': {'distilled_to_slow_weights': 2}}, observe_write=True):
        step_optimizer(engine)
    assert '_pending_shared_response_write' not in vars(engine)
    assert engine._last_write_side_diagnostics['distilled_to_slow_weights'] == 2
    assert engine._last_write_side_diagnostics['response_write']['applied']
    assert (port.weight.detach() - native).norm() <= native.norm() + 1e-7
    torch.testing.assert_close(port(xs[2:]), xs[2:] @ native.T, atol=1e-7, rtol=0.)
    before = (xs[:2] + xs[:2] @ native.T - ys).square().sum()
    after = (xs[:2] + port(xs[:2]) - ys).square().sum()
    assert after < before


def test_schema17_root_skips_response_fit_and_linked_counterexample_reopens(monkeypatch):
    from scripts.ib_local import causal_relation_program as crp, slow_response_read as slow
    from scripts.ib_local import navigation_internal_rollout as rollout
    from scripts.ib_local.shared_relation_basis import NativeRelationBasis

    archive = SimpleNamespace(db=sqlite3.connect(':memory:'))
    archive.db.execute('CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)')
    archive._meta = lambda key, default=None: (
        json.loads(row[0]) if (row := archive.db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone())
        else default)
    archive._set_meta = lambda key, value: archive.db.execute(
        'INSERT OR REPLACE INTO meta VALUES (?,?)', (key, json.dumps(value)))
    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(2, 2, bias=False)
    model.long_predictor = torch.nn.Linear(4, 2, bias=False)
    model.mother_from_boundary = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.encoder.weight.copy_(torch.eye(2))
        model.long_predictor.weight.copy_(torch.cat((torch.zeros(2, 2), torch.eye(2)), dim=1))
        model.mother_from_boundary.weight.zero_()
    model.memory = SimpleNamespace(threshold=.85, topk=4, source=torch.zeros(2, 2))
    model.relation_basis = NativeRelationBasis(2)
    model.joint_relation_update_revision = 4
    model._causal_archive = archive
    engine = SimpleNamespace(model=model, world=SimpleNamespace(event_world_v21=object()),
                             shared_revision_learning_schema=17, causal_use_arm='C2',
                             autonomous_event_clock=10, relation_ridge=.1, gamma=.9)
    source = torch.tensor([[1., 0.], [1., 0.]])
    actions = torch.tensor([[1., 1.], [1., -1.]])
    facts = tuple(Evidence(s[None], a[None], a[None], Port.MOTHER, True, fact_id=f'episode:{i}')
                  for i, (s, a) in enumerate(zip(source, actions), start=1))
    zeros = torch.zeros(0, dtype=torch.long)
    state = crp.RelationState(17, 2, 4, 0, zeros, zeros, zeros.bool(),
                              binding=crp.Variable('unseen', Port.MOTHER), constraints=facts,
                              binding_premises={'participant_id': 'book'})
    monkeypatch.setattr(rollout, 'continuation', lambda model, latent, **kw: (
        latent[:, 1], dict(support=torch.ones(len(latent), dtype=torch.bool))))
    # Real composition and relation solver, without secondary shadow branches.
    monkeypatch.setattr(crp, 'imagine', lambda *args, **kw: dict(path=crp.compose(*args, **kw)))
    counts = {k: 0 for k in (Port.MOTHER, Port.DECISION)}
    mechanism = crp.mechanism

    def counted(*args, kind=Port.MOTHER, **kwargs):
        counts[kind] += 1
        return mechanism(*args, kind=kind, **kwargs)

    monkeypatch.setattr(crp, 'mechanism', counted)
    with torch.no_grad():
        full, probe = slow.plan(engine, state, source, actions, None, None)
        assert full['slow_response_read']['response_fits_skipped'] == 0
        assert counts[Port.MOTHER] == 1
        probe['full_values'] = engine.gamma * full['path']['value']
        for selected, sign in ((0, 1), (1, -1)):
            episode = selected + 1
            witness = dict(probe, member=f'known:{episode}', values=sign * probe['values'],
                           full_values=sign * probe['full_values'])
            receipt = slow.issue(engine, {'choice': selected}, dict(slow_response_validation=witness))
            result = slow.settle(engine, receipt, actions[selected], event=f'e{episode}',
                                 finite=dict(verified=True, evidence_admitted=True, observed_episode=episode))
            assert result['qualified']
        # Covered actions in a new member of the validated relation use the
        # actual slow response in the same program without its response fit.
        counts[Port.MOTHER] = 0
        direct, check = slow.plan(engine, state, source, actions, None, None)
        assert counts[Port.MOTHER] == 0
        assert direct['slow_response_read']['response_fits_skipped'] == 1
        torch.testing.assert_close(direct['path']['value'], full['path']['value'])
        receipt = slow.issue(engine, {'choice': 0}, dict(slow_response_validation=check))
        assert slow.settle(engine, receipt, -actions[0], event='opposite-reply',
                           finite=dict(verified=True, evidence_admitted=True))['counterexample']
        reopened, _ = slow.plan(engine, state, source, actions, None, None)
        assert counts[Port.MOTHER] == 1
        assert reopened['slow_response_read']['tier'] == 'external_probe'
        sibling = replace(state, binding=crp.Variable('sibling', Port.MOTHER))
        sibling_plan, _ = slow.plan(engine, sibling, source, actions, None, None)
        assert sibling_plan['slow_response_read']['tier'] == 'direct_slow'
        force_inquiry = actions.clone()
        force_inquiry[1] = source[1]  # A action outside the two witnessed displacements.
        outside, _ = slow.plan(engine, sibling, source, force_inquiry, None, None)
        assert counts[Port.MOTHER] == 2
        assert outside['slow_response_read']['response_fits_skipped'] == 0
    archive.db.close()


def _make_schema18_toy(monkeypatch):
    from scripts.ib_local import causal_relation_program as crp
    from scripts.ib_local import navigation_internal_rollout as rollout
    from scripts.ib_local.shared_relation_basis import NativeRelationBasis

    archive = SimpleNamespace(db=sqlite3.connect(':memory:'))
    archive.db.execute('CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)')
    archive._meta = lambda key, default=None: (
        json.loads(row[0]) if (row := archive.db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone())
        else default)
    archive._set_meta = lambda key, value: archive.db.execute(
        'INSERT OR REPLACE INTO meta VALUES (?,?)', (key, json.dumps(value)))

    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(2, 2, bias=False)
    model.long_predictor = torch.nn.Linear(4, 2, bias=False)
    model.mother_from_boundary = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.encoder.weight.copy_(torch.eye(2))
        model.long_predictor.weight.copy_(torch.cat((torch.zeros(2, 2), torch.eye(2)), dim=1))
        model.mother_from_boundary.weight.zero_()
    model.memory = SimpleNamespace(threshold=0.7, topk=4, source=torch.zeros(2, 2))
    model.relation_basis = NativeRelationBasis(2)
    model.joint_relation_update_revision = 4
    model._causal_archive = archive
    monkeypatch.setattr(rollout, 'continuation', lambda m, latent, **kw: (
        latent[:, 1], dict(support=torch.ones(len(latent), dtype=torch.bool))))
    engine = SimpleNamespace(
        model=model, world=SimpleNamespace(event_world_v21=object()),
        shared_revision_learning_schema=18, causal_use_arm='C2',
        autonomous_event_clock=10, relation_ridge=0.1, gamma=0.9,
        optimizer=None, shared_response_write_mode='coupled',
    )
    return archive, model, engine, crp


def test_schema18_choice_contrast_retained_on_disagreement_without_relaxing_witness(monkeypatch):
    from scripts.ib_local import slow_response_read as slow

    archive, model, engine, crp = _make_schema18_toy(monkeypatch)
    source = torch.tensor([[1., 0.], [1., 0.]])
    actions = torch.tensor([[1., 0.5], [1., -0.5]])
    zeros = torch.zeros(0, dtype=torch.long)
    state = crp.RelationState(18, 2, 4, 0, zeros, zeros, zeros.bool(),
                              binding=crp.Variable('unseen', Port.MOTHER), constraints=(),
                              binding_premises={'participant_id': 'book'})
    monkeypatch.setattr(crp, 'imagine', lambda *args, **kw: dict(path=crp.compose(*args, **kw)))
    with torch.no_grad():
        full, probe = slow.plan(engine, state, source, actions, None, torch.ones(2, dtype=torch.bool))
    # Inject slow vs full disagreement: slow thinks choice 0 < choice 1, full thinks choice 0 > choice 1
    probe['values'] = torch.tensor([0.1, 0.8])
    probe['full_values'] = torch.tensor([0.9, 0.2])
    receipt = slow.issue(engine, {'choice': 0}, dict(slow_response_validation=probe))
    assert receipt is not None
    assert receipt['witness_eligible'] is False
    cc = receipt['choice_contrast']
    assert cc['chosen_idx'] == 0 and cc['runner_idx'] == 1
    assert cc['agreed'] is False
    res = slow.settle(engine, receipt, actions[0], event='e_disagree',
                      finite=dict(verified=True, evidence_admitted=True, observed_episode=1))
    assert res is not None and res['qualified'] is False
    assert res['choice_contrast_verified']['agreed'] is False
    archive.db.close()


def test_cross_event_choice_requires_independent_linked_evidence(monkeypatch):
    from scripts.ib_local import slow_response_read as slow

    archive, model, engine, crp = _make_schema18_toy(monkeypatch)
    engine.shared_revision_learning_schema = 19
    zeros = torch.zeros(0, dtype=torch.long)
    early, late = torch.eye(2).split(1)
    def receipt(member, issued, source, version=1, parent='parent'):
        state = crp.RelationState(18, 2, 4, 0, zeros, zeros, zeros.bool(),
                                  binding=crp.Variable(member, Port.MOTHER),
                                  inheritance=((parent, version), 1.))
        return dict(key='scope', member=member, participant='book', mode='full',
                    issued=issued, slow=-source, encoder=torch.eye(2), bias=None,
                    witness_eligible=False, choice_contrast=dict(
                        state=state, source=source, chosen_action=source, runner_action=-source,
                        momentum=None, reward_valid=torch.ones(2, dtype=torch.bool),
                        slow_pair=(0., 1.), full_pair=(1., 0.), full_runner=-source,
                        full_chosen=source))

    first = receipt('early', 1, early)
    def settle(event, verified=True):
        return slow.settle(engine, first, early, event=event, member_version=3, finite=dict(
            verified=verified, evidence_admitted=True, observed_episode=11))

    assert settle('original', verified=False) is None
    assert settle('original')['contrast_carried']
    assert not settle('original')['contrast_carried']
    cutoff = dict(mean=late * 0.5, scale2=torch.ones_like(late), df=2.)
    fresh = dict(full=dict(cutoff, mean=late), cut={'episode:11': cutoff},
                 encoder=torch.eye(2), bias=None, scope='late', consumed=[])
    engine.causal_use_pending = {'finite': {'fresh': fresh}}
    monkeypatch.setattr(crp, 'mechanism', lambda *args, **kwargs: {'mean': early})
    wrong_version = receipt('late', 2, late, version=2)
    slow._bind_earlier_contrast(engine, wrong_version)
    assert 'earlier_contrast' not in wrong_version
    second = receipt('late', 2, late)
    slow._bind_earlier_contrast(engine, second)
    assert second['earlier_contrast']['event'] == 'original'
    wrong_child = receipt('child', 2, late, version=2, parent='early')
    slow._bind_earlier_contrast(engine, wrong_child)
    assert 'earlier_contrast' not in wrong_child
    second = receipt('child', 2, late, version=3, parent='early')
    slow._bind_earlier_contrast(engine, second)
    assert second['earlier_contrast']['carry_key'] == ('parent', 'early', 3, 'book', 'mother')

    assert slow.delayed_write(engine, late, (), second) is None
    engine._event_slow_reply = SimpleNamespace(event_id='original')
    assert slow.delayed_write(engine, late, (), second) is None
    engine._event_slow_reply = SimpleNamespace(event_id='independent')
    assert slow.delayed_write(engine, early, (), second) is None
    write = slow.delayed_write(engine, late, (), second)
    assert write.delayed[1:] == ('original', 'independent')
    torch.testing.assert_close(write.raw_targets, torch.eye(2))
    torch.testing.assert_close(write.choice.actual_target, early)
    archive.db.close()


@pytest.mark.parametrize('delayed', [False, True])
def test_choice_sensitive_write_preserves_held_and_flips_wrong_slow_choice(monkeypatch, delayed):
    from scripts.ib_local.shared_response_write import prepare
    from scripts.ib_local.body_weight_update import protect_body_update, step_optimizer

    archive, model, engine, crp = _make_schema18_toy(monkeypatch)
    original_mechanism = crp.mechanism
    port = model.mother_from_boundary
    with torch.no_grad():
        # Negative weight on dim0 makes slow prefer runner ([-0.5, 0.2]) over chosen ([1.0, 0.1])
        port.weight.copy_(torch.tensor([[0.0, 0.0], [-0.4, 0.0]]))
    opt = torch.optim.SGD(port.parameters(), lr=0.45)
    engine.optimizer = opt

    # Held input [0, 1] stays protected, while chosen/runner separate on dim 0 in Z^perp
    x_active = torch.tensor([[1.0, 0.0]])
    x_held = torch.tensor([[0.0, 1.0]])
    facts = [
        SimpleNamespace(source=torch.zeros(1, 2), action=x_active),
        SimpleNamespace(source=torch.zeros(1, 2), action=x_held),
    ]
    predictions = [dict(mean=torch.tensor([[1.0, 0.8]]), scale2=torch.ones(1, 2))]

    source = torch.zeros(1, 2)
    a_chosen = torch.tensor([[1.0, 0.1]])
    a_runner = torch.tensor([[-0.5, 0.2]])
    zeros = torch.zeros(0, dtype=torch.long)
    state = crp.RelationState(18, 2, 4, 0, zeros, zeros, zeros.bool(),
                              binding=crp.Variable('unseen', Port.MOTHER), constraints=(),
                              binding_premises={'participant_id': 'mother'})
    choice = dict(
        source=source,
        chosen_action=a_chosen,
        runner_action=a_runner,
        actual_target=torch.tensor([[1.0, 0.8]]),
        full_runner=torch.tensor([[-0.5, 0.2]]),
        reward_valid=torch.ones(2, dtype=torch.bool),
        state=state,
        slow_pair=(0.0, 0.0),
        full_pair=(0.72, 0.18),
        agreed=False,
    )
    events = None
    if delayed:
        scope = ('parent', 'parent-id', 1, 'mother', 'mother')
        events = (scope, 'first', 'second')
        engine.shared_revision_learning_schema = 19
        engine._slow_choice_carry = {scope: {'event': 'first'}}
        facts[0].outcome = predictions[0]['mean']

        def mechanism(*args, **kwargs):
            if kwargs.get('kind', Port.MOTHER) == Port.MOTHER:
                return {'mean': choice['full_runner']}
            return original_mechanism(*args, **kwargs)

        monkeypatch.setattr(crp, 'mechanism', mechanism)
    engine._pending_shared_response_write = prepare(
        facts, predictions, [0], choice=choice, write_mode='coupled', delayed=events,
    )

    held_before = port(x_held).detach().clone()
    # Native step moves slightly in same direction so support opens on row 1
    grad = torch.tensor([[0.0, 0.0], [-0.8, -0.1]])
    native = -0.45 * grad
    port.weight.grad = grad
    with protect_body_update(engine, outcome={'shared_revision_learning': {'distilled_to_slow_weights': 1}}, observe_write=True):
        step_optimizer(engine)

    diag = engine._last_write_side_diagnostics['response_write']
    assert diag['applied'] and diag['choice_sensitive_applied'] and diag['discrete_recheck_passed']
    assert diag['margin_before'] < 0.0 and diag['margin_after'] > 0.0
    assert diag['chosen_err_after'] < diag['chosen_err_before']
    assert diag['protected_max_effect'] < 1e-6
    if delayed:
        assert diag['cross_event_applied']
        assert diag['earlier_event'] == 'first' and diag['later_event'] == 'second'
        assert not engine._slow_choice_carry
    torch.testing.assert_close(port(x_held), held_before + x_held @ native.T, atol=1e-6, rtol=0.0)
    archive.db.close()


def test_schema18_discrete_recheck_rejects_harmful_choice_flip(monkeypatch):
    from scripts.ib_local import navigation_internal_rollout as rollout
    from scripts.ib_local.shared_response_write import prepare
    from scripts.ib_local.body_weight_update import protect_body_update, step_optimizer

    archive, model, engine, crp = _make_schema18_toy(monkeypatch)
    # Non-monotone continuation where pushing chosen prediction further flips sign badly or target == cur
    port = model.mother_from_boundary
    opt = torch.optim.SGD(port.parameters(), lr=0.2)
    engine.optimizer = opt

    # Chosen prediction already equals actual_target -> any movement away increases chosen_err_after > chosen_err_before!
    x_active = torch.tensor([[1.0, 0.0]])
    x_held = torch.tensor([[0.0, 1.0]])
    facts = [
        SimpleNamespace(source=torch.zeros(1, 2), action=x_active),
        SimpleNamespace(source=torch.zeros(1, 2), action=x_held),
    ]
    predictions = [dict(mean=torch.tensor([[1.0, 0.8]]), scale2=torch.ones(1, 2))]
    zeros = torch.zeros(0, dtype=torch.long)
    state = crp.RelationState(18, 2, 4, 0, zeros, zeros, zeros.bool(),
                              binding=crp.Variable('unseen', Port.MOTHER), constraints=(),
                              binding_premises={'participant_id': 'mother'})
    a_chosen = torch.tensor([[1.0, 0.2]])
    # Set actual_target exact to slow's post-Adam output so pushing along choice direction worsens chosen error
    native_w = -0.2 * torch.tensor([[0.0, 0.0], [-0.5, 0.0]])
    exact_cur = a_chosen + (a_chosen @ native_w.T)
    choice = dict(
        source=torch.zeros(1, 2),
        chosen_action=a_chosen,
        runner_action=torch.tensor([[1.0, 0.1]]),
        actual_target=exact_cur,
        full_runner=torch.tensor([[1.0, 0.1]]),
        reward_valid=torch.ones(2, dtype=torch.bool),
        state=state,
    )
    engine._pending_shared_response_write = prepare(facts, predictions, [0], choice=choice, write_mode='coupled')
    port.weight.grad = torch.tensor([[0.0, 0.0], [-0.5, 0.0]])
    held_before = port(x_held).detach().clone()
    with protect_body_update(engine, outcome={'shared_revision_learning': {'distilled_to_slow_weights': 1}}, observe_write=True):
        step_optimizer(engine)

    diag = engine._last_write_side_diagnostics['response_write']
    assert diag['choice_sensitive_applied'] is False
    assert diag['discrete_recheck_passed'] is False
    torch.testing.assert_close(port(x_held), held_before, atol=1e-6, rtol=0.0)
    archive.db.close()


def test_schema18_diagonal_vs_coupled_same_budget_and_nullspace():
    from scripts.ib_local.shared_response_write import choice_direction

    # Strongly correlated 2D input directions on open dims [0, 1], with held dir orthogonal on dim 2
    pair_x = torch.tensor([[1.0, 0.9, 1.0], [1.0, 0.7, 1.0]], dtype=torch.float64)
    old = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    support = torch.ones((2, 3), dtype=torch.bool)
    grad_pair = torch.tensor([[0.0, 1.0], [0.0, -1.0]], dtype=torch.float64)

    d_diag = choice_direction(pair_x, grad_pair, old, support, 0.01, mode='diagonal')
    d_coup = choice_direction(pair_x, grad_pair, old, support, 0.01, mode='coupled')

    torch.testing.assert_close(old @ d_diag.T, torch.zeros(1, 2, dtype=torch.float64))
    torch.testing.assert_close(old @ d_coup.T, torch.zeros(1, 2, dtype=torch.float64))

    # Compare optimal quadratic fit along each unit direction at identical norm cap on correlated inputs
    def best_residual(direction):
        pred = pair_x @ direction.T
        alpha = float((pred * grad_pair).sum() / pred.square().sum())
        return float((pair_x @ (alpha * direction).T - grad_pair).square().sum())

    res_diag = best_residual(d_diag)
    res_coup = best_residual(d_coup)
    assert res_coup < 0.05 and res_coup < res_diag * 0.1


def test_schema21_curvature_trust_radius_flips_wrong_choice_and_preserves_memory_anchors(monkeypatch):
    from scripts.ib_local.shared_relation_basis import NativeRelationBasis
    from scripts.ib_local.shared_response_write import prepare
    from scripts.ib_local.body_weight_update import protect_body_update, step_optimizer

    archive, model, engine, crp = _make_schema18_toy(monkeypatch)
    # 8D latent so Z + M_anchors stay well below d // 2 and still leave free dims
    model.encoder = torch.nn.Linear(8, 8, bias=False)
    model.long_predictor = torch.nn.Linear(16, 8, bias=False)
    model.mother_from_boundary = torch.nn.Linear(8, 8, bias=False)
    model.relation_basis = NativeRelationBasis(8)
    with torch.no_grad():
        model.encoder.weight.copy_(torch.eye(8))
        lp_w = torch.zeros(8, 16)
        lp_w[:, 8:] = torch.eye(8)
        model.long_predictor.weight.copy_(lp_w)
        # Wrong sign on dim 0 so slow prefers runner over chosen initially
        m_w = torch.zeros(8, 8)
        m_w[1, 0] = -0.6
        model.mother_from_boundary.weight.copy_(m_w)
    # Memory anchors along orthogonal dim 3
    mem_src = torch.zeros(4, 8)
    mem_act = torch.zeros(4, 8)
    mem_act[0, 3] = 1.0
    mem_act[1, 3] = 0.5
    model.memory = SimpleNamespace(
        threshold=0.7, topk=4,
        occupied=torch.tensor([True, True, False, False]),
        mother_valid=torch.tensor([True, True, False, False]),
        count=torch.tensor([1, 1, 0, 0]),
        last_write=torch.tensor([10, 8, 0, 0]),
        mother_stamp=torch.tensor([10, 8, 0, 0]),
        source=mem_src,
        action=mem_act,
    )

    x_active = torch.zeros(1, 8); x_active[0, 0] = 1.0
    x_held = torch.zeros(1, 8); x_held[0, 2] = 1.0
    facts = [
        SimpleNamespace(source=torch.zeros(1, 8), action=x_active),
        SimpleNamespace(source=torch.zeros(1, 8), action=x_held),
    ]
    target_vec = torch.zeros(1, 8); target_vec[0, 0] = 1.0; target_vec[0, 1] = 0.8
    predictions = [dict(mean=target_vec, scale2=torch.ones(1, 8))]
    a_chosen = torch.zeros(1, 8); a_chosen[0, 0] = 1.0; a_chosen[0, 1] = 0.1
    a_runner = torch.zeros(1, 8); a_runner[0, 0] = -0.5; a_runner[0, 1] = 0.2
    zeros = torch.zeros(0, dtype=torch.long)
    state = crp.RelationState(21, 2, 4, 0, zeros, zeros, zeros.bool(),
                              binding=crp.Variable('unseen', Port.MOTHER), constraints=(),
                              binding_premises={'participant_id': 'mother'})
    choice = dict(
        source=torch.zeros(1, 8),
        chosen_action=a_chosen,
        runner_action=a_runner,
        actual_target=target_vec,
        full_runner=a_runner,
        reward_valid=torch.ones(8, dtype=torch.bool),
        state=state,
    )

    # Very tiny native step (~1e-4) opens support without moving weights enough under s18
    tiny_grad = torch.zeros(8, 8)
    tiny_grad[1, :2] = -1e-4
    opt18 = torch.optim.SGD(model.mother_from_boundary.parameters(), lr=1.0)
    engine.optimizer = opt18
    engine.shared_revision_learning_schema = 18
    engine._pending_shared_response_write = prepare(facts, predictions, [0], choice=choice, write_mode='coupled')
    model.mother_from_boundary.weight.grad = tiny_grad.clone()
    with protect_body_update(engine, outcome={'shared_revision_learning': {'distilled_to_slow_weights': 1}}, observe_write=True):
        step_optimizer(engine)
    diag18 = engine._last_write_side_diagnostics['response_write']
    assert diag18['correction_norm'] <= float(tiny_grad.norm()) + 1e-6

    # Reset weight and run with schema=21: curvature trust radius flips choice while protecting held & memory anchors
    with torch.no_grad():
        model.mother_from_boundary.weight.copy_(m_w)
    opt21 = torch.optim.SGD(model.mother_from_boundary.parameters(), lr=1.0)
    engine.optimizer = opt21
    engine.shared_revision_learning_schema = 21
    # Test multiple steps inside budget so margin strictly flips even under 5% w_scale per step
    for step_idx in range(3):
        engine._pending_shared_response_write = prepare(facts, predictions, [0], choice=choice, write_mode='coupled')
        model.mother_from_boundary.weight.grad = tiny_grad.clone()
        held_before = model.mother_from_boundary(x_held).detach().clone()
        mem_before = model.mother_from_boundary(mem_act[:1]).detach().clone()
        with protect_body_update(engine, outcome={'shared_revision_learning': {'distilled_to_slow_weights': 1}}, observe_write=True):
            step_optimizer(engine)
        d21 = engine._last_write_side_diagnostics['response_write']
        assert d21['memory_anchors_protected'] == 2
        assert d21['protected_max_effect'] < 1e-5
        torch.testing.assert_close(model.mother_from_boundary(x_held), held_before, atol=1e-5, rtol=0.0)
        torch.testing.assert_close(model.mother_from_boundary(mem_act[:1]), mem_before, atol=1e-5, rtol=0.0)
    assert d21['choice_sensitive_applied'] and d21['discrete_recheck_passed']
    assert d21['correction_norm'] > float(tiny_grad.norm()) * 10.0
    assert d21['margin_after'] > d21['margin_before']
    archive.db.close()


def test_schema21_value_envelope_witness_admits_safe_skip_and_blocks_worse_than_prior(monkeypatch):
    import math
    from scripts.ib_local import slow_response_read as slow

    archive, model, engine, crp = _make_schema18_toy(monkeypatch)
    base_receipt = dict(
        key='scope', member='m1', participant='book', mode='full', issued=10,
        response_error=0.0, value_error=0.05,
        slow=torch.tensor([0.8, 0.0]),
        full=torch.tensor([0.9, 0.0]),
        prior_base=torch.tensor([0.4, 0.0]),
        encoder=torch.eye(2), bias=None, witness_eligible=True, slow_margin=0.4,
    )
    # Actual target = [1.0, 0.0] -> slow_err = sqrt(0.02)=0.1414, full_err = sqrt(0.005)=0.0707, base_err = sqrt(0.18)=0.424
    #Wait: slow_err <= 1.25*full_err? Let's use slow=[0.89,0], full=[0.9,0], actual=[1.0,0] -> slow_err=0.0778 <= 1.25*0.0707=0.0884
    actual = torch.tensor([[1.0, 0.0]])
    rec_good = dict(base_receipt, slow=torch.tensor([0.89, 0.0]))
    finite = dict(verified=True, evidence_admitted=True, observed_episode=1)

    # schema=20 strictly rejects error > full_error
    engine.shared_revision_learning_schema = 20
    res20 = slow.settle(engine, rec_good, actual, event='e20', finite=finite)
    assert res20['qualified'] is False

    # schema=21 admits under value_envelope (val_err=0.05 < 0.5*0.4=0.2, err <= 1.25*full, err <= base_err)
    engine.shared_revision_learning_schema = 21
    res21 = slow.settle(engine, rec_good, actual, event='e21', finite=finite)
    assert res21['qualified'] is True and res21['envelope_qualified'] is True

    # Rejects when error > prior_base error (slow made prediction worse than prior_base)
    rec_worse_base = dict(rec_good, prior_base=torch.tensor([0.99, 0.0]))
    res_bad_base = slow.settle(engine, rec_worse_base, actual, event='e_bad_base', finite=finite)
    assert res_bad_base['qualified'] is False

    # Rejects when 2 * value_error >= slow_margin
    rec_tight_margin = dict(rec_good, slow_margin=0.08)
    res_bad_margin = slow.settle(engine, rec_tight_margin, actual, event='e_bad_margin', finite=finite)
    assert res_bad_margin['qualified'] is False

    # Converged slow (base=0.25, full=0.02, slow=0.04) captures >85% reduction -> admits under s21, rejects under s20
    actual2 = torch.tensor([[1.0, 0.0]])
    rec_conv = dict(
        base_receipt,
        slow=torch.tensor([1.0 - 0.04 * math.sqrt(2), 0.0]),
        full=torch.tensor([1.0 - 0.02 * math.sqrt(2), 0.0]),
        prior_base=torch.tensor([1.0 - 0.25 * math.sqrt(2), 0.0]),
    )
    engine.shared_revision_learning_schema = 20
    assert slow.settle(engine, rec_conv, actual2, event='e_conv20', finite=finite)['qualified'] is False
    engine.shared_revision_learning_schema = 21
    res_conv21 = slow.settle(engine, rec_conv, actual2, event='e_conv21', finite=finite)
    assert res_conv21['qualified'] is True and res_conv21['envelope_qualified'] is True

    # Untrained slow (error == base_error > 1.25 * full_error) is strictly rejected under s21
    rec_untrained = dict(
        base_receipt,
        slow=torch.tensor([1.0 - 0.25 * math.sqrt(2), 0.0]),
        full=torch.tensor([1.0 - 0.02 * math.sqrt(2), 0.0]),
        prior_base=torch.tensor([1.0 - 0.25 * math.sqrt(2), 0.0]),
    )
    assert slow.settle(engine, rec_untrained, actual2, event='e_untrained', finite=finite)['qualified'] is False

    # issue() under schema=21 uses full_path_values so a constant +0.10 utility offset does not inflate value_error
    pkt_offset = dict(
        key='scope', member='m_off', participant='book', mode='full', issued=11, response_error=0.0,
        valid=True,
        slow=torch.tensor([[1.0 - 0.04 * math.sqrt(2), 0.0], [0.0, 0.0]]),
        full=torch.tensor([[1.0 - 0.02 * math.sqrt(2), 0.0], [0.0, 0.0]]),
        prior_base=torch.tensor([[1.0 - 0.25 * math.sqrt(2), 0.0], [0.0, 0.0]]),
        values=torch.tensor([0.90, 0.50]),
        full_values=torch.tensor([1.00, 0.60]),
        full_path_values=torch.tensor([0.92, 0.50]),
    )
    rec_off = slow.issue(engine, {'choice': 0}, dict(slow_response_validation=pkt_offset))
    assert rec_off['witness_eligible'] is True and rec_off['value_error'] == pytest.approx(0.02, abs=1e-5)
    assert slow.settle(engine, rec_off, actual2, event='e_off', finite=finite)['qualified'] is True
    archive.db.close()


def test_schema21_operator_subspace_covers_nuisance_shifted_family_and_rejects_novel_action(monkeypatch):
    from scripts.ib_local import slow_response_read as slow
    from scripts.ib_local.shared_relation_basis import NativeRelationBasis

    archive = SimpleNamespace(db=sqlite3.connect(':memory:'))
    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(16, 16, bias=False)
    model.long_predictor = torch.nn.Linear(32, 16, bias=False)
    model.mother_from_boundary = torch.nn.Linear(16, 16, bias=False)
    with torch.no_grad():
        model.encoder.weight.copy_(torch.eye(16))
        model.long_predictor.weight.zero_()
        model.mother_from_boundary.weight.zero_()
    model.memory = SimpleNamespace(threshold=0.7, topk=4, source=torch.zeros(2, 16))
    basis = NativeRelationBasis(16)
    with torch.no_grad():
        # Strong relevance on active causal dims 0..1, near-zero relevance on nuisance dims 4..15
        basis.log_relevance.fill_(-12.0)
        basis.log_relevance[0, :2] = 6.0
        basis.log_relevance[1, :2] = 6.0
    model.relation_basis = basis
    model.joint_relation_update_revision = 4

    from scripts.ib_local import causal_relation_program as crp
    s1 = torch.zeros(1, 16); s1[0, 0] = 1.0
    a1 = torch.zeros(1, 16); a1[0, 0] = 1.0; a1[0, 1] = 1.0
    s2 = torch.zeros(1, 16); s2[0, 0] = -1.0
    a2 = torch.zeros(1, 16); a2[0, 0] = -1.0; a2[0, 1] = -1.0
    f1 = Evidence(s1, a1, s1, Port.MOTHER, True, fact_id='episode:1')
    f2 = Evidence(s2, a2, -s2, Port.MOTHER, True, fact_id='episode:2')
    zeros = torch.zeros(0, dtype=torch.long)
    state = crp.RelationState(21, 2, 4, 0, zeros, zeros, zeros.bool(),
                              binding=crp.Variable('unseen', Port.MOTHER),
                              constraints=(f1, f2), binding_premises={'participant_id': 'book'})
    witnesses = [dict(member='m1', episode='episode:1'), dict(member='m2', episode='episode:2')]

    # Unseen family member with huge orthogonal nuisance on dims 4..15 (raw surface cosine ~ 1/sqrt(1+9) = 0.316 < 0.7)
    s_new = s1.clone(); s_new[0, 4:13] = 1.0
    acts_compositional = torch.cat((s_new + (a1 - s1), s_new + (a2 - s2)), dim=0)
    src_pair = s_new.expand(2, -1)

    assert slow.covers(model, state, src_pair, acts_compositional, witnesses, schema=20) is False
    assert slow.covers(model, state, src_pair, acts_compositional, witnesses, schema=21) is True

    # Novel action displacement along orthogonal causal dim 2 -> must NOT be covered
    novel_act = s_new.clone(); novel_act[0, 2] = 2.0
    acts_novel = torch.cat((acts_compositional[:1], novel_act), dim=0)
    assert slow.covers(model, state, src_pair, acts_novel, witnesses, schema=21) is False
    archive.db.close()


def test_schema21_local_counterexample_reopens_exception_without_blocking_sibling(monkeypatch):
    from scripts.ib_local import slow_response_read as slow
    from scripts.ib_local import navigation_internal_rollout as rollout
    from scripts.ib_local.shared_relation_basis import NativeRelationBasis

    archive = SimpleNamespace(db=sqlite3.connect(':memory:'))
    archive.db.execute('CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)')
    archive._meta = lambda key, default=None: (
        json.loads(row[0]) if (row := archive.db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone())
        else default)
    archive._set_meta = lambda key, value: archive.db.execute(
        'INSERT OR REPLACE INTO meta VALUES (?,?)', (key, json.dumps(value)))

    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(8, 8, bias=False)
    model.long_predictor = torch.nn.Linear(16, 8, bias=False)
    model.mother_from_boundary = torch.nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        model.encoder.weight.copy_(torch.eye(8))
        lp = torch.zeros(8, 16); lp[:, 8:] = torch.eye(8)
        model.long_predictor.weight.copy_(lp)
        model.mother_from_boundary.weight.zero_()
    model.memory = SimpleNamespace(threshold=0.7, topk=4, source=torch.zeros(2, 8))
    basis = NativeRelationBasis(8)
    with torch.no_grad():
        basis.log_relevance.fill_(-12.0)
        basis.log_relevance[0, :2] = 6.0
        basis.log_relevance[1, :2] = 6.0
    model.relation_basis = basis
    model.joint_relation_update_revision = 4
    model._causal_archive = archive

    from scripts.ib_local import causal_relation_program as crp
    monkeypatch.setattr(rollout, 'continuation', lambda m, latent, **kw: (
        latent[:, 1], dict(support=torch.ones(len(latent), dtype=torch.bool))))
    monkeypatch.setattr(crp, 'imagine', lambda *args, **kw: dict(path=crp.compose(*args, **kw)))
    counts = {Port.MOTHER: 0, Port.DECISION: 0}
    orig_mech = crp.mechanism

    def counted(*args, kind=Port.MOTHER, **kwargs):
        counts[kind] += 1
        return orig_mech(*args, kind=kind, **kwargs)

    monkeypatch.setattr(crp, 'mechanism', counted)
    engine = SimpleNamespace(model=model, world=SimpleNamespace(event_world_v21=object()),
                             shared_revision_learning_schema=21, causal_use_arm='C2',
                             autonomous_event_clock=10, relation_ridge=0.1, gamma=0.9)
    s1 = torch.zeros(1, 8); s1[0, 0] = 1.0
    actions = torch.zeros(2, 8); actions[0, 0] = 1.0; actions[0, 1] = 1.0; actions[1, 0] = 1.0; actions[1, 1] = -1.0
    facts = (
        Evidence(s1, actions[0:1], actions[0:1], Port.MOTHER, True, fact_id='episode:1'),
        Evidence(s1, actions[1:2], actions[1:2], Port.MOTHER, True, fact_id='episode:2'),
    )
    zeros = torch.zeros(0, dtype=torch.long)
    state = crp.RelationState(21, 2, 4, 0, zeros, zeros, zeros.bool(),
                              binding=crp.Variable('exc_member', Port.MOTHER), constraints=facts,
                              binding_premises={'participant_id': 'book'})
    with torch.no_grad():
        full, probe = slow.plan(engine, state, s1.expand(2, -1), actions, None, None)
        probe['full_values'] = engine.gamma * full['path']['value']
        for selected, sign in ((0, 1), (1, -1)):
            w_pkt = dict(probe, member=f'known:{selected + 1}',
                         values=sign * probe['values'], full_values=sign * probe['full_values'],
                         full_path_values=sign * probe['full_path_values'])
            rec = slow.issue(engine, {'choice': selected}, dict(slow_response_validation=w_pkt))
            assert slow.settle(engine, rec, actions[selected], event=f'e{selected + 1}',
                               finite=dict(verified=True, evidence_admitted=True, observed_episode=selected + 1))['qualified']

        # Nuisance-shifted unseen member hits direct_slow (0 MOTHER fits!)
        s_nuis = s1.clone(); s_nuis[0, 4:] = 2.0
        acts_nuis = actions.clone(); acts_nuis[:, 4:] = 2.0
        counts[Port.MOTHER] = 0
        direct, check = slow.plan(engine, state, s_nuis.expand(2, -1), acts_nuis, None, None)
        assert counts[Port.MOTHER] == 0
        assert direct['slow_response_read']['tier'] == 'direct_slow'
        assert direct['slow_response_read']['response_fits_skipped'] == 1

        # Contradicting reply on exc_member triggers veto and reopens external_probe ONLY for exc_member
        rec_exc = slow.issue(engine, {'choice': 0}, dict(slow_response_validation=check))
        assert slow.settle(engine, rec_exc, -actions[0], event='e_contra',
                           finite=dict(verified=True, evidence_admitted=True))['counterexample']
        reopened, _ = slow.plan(engine, state, s_nuis.expand(2, -1), acts_nuis, None, None)
        assert counts[Port.MOTHER] == 1
        assert reopened['slow_response_read']['tier'] == 'external_probe'

        # Un-vetoed nuisance-shifted sibling still skips Port.MOTHER fit
        sibling = replace(state, binding=crp.Variable('reg_sibling', Port.MOTHER))
        sib_plan, _ = slow.plan(engine, sibling, s_nuis.expand(2, -1), acts_nuis, None, None)
        assert counts[Port.MOTHER] == 1
        assert sib_plan['slow_response_read']['tier'] == 'direct_slow'
    archive.db.close()


def _make_s22_fixture(monkeypatch, *, relation_identity=21, relation_family=700, generation=2):
    from scripts.ib_local import slow_response_read as slow
    from scripts.ib_local import navigation_internal_rollout as rollout
    from scripts.ib_local.shared_relation_basis import NativeRelationBasis
    from scripts.ib_local import causal_relation_program as crp

    archive = SimpleNamespace(db=sqlite3.connect(':memory:'))
    archive.db.execute('CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)')
    archive._meta = lambda key, default=None: (
        json.loads(row[0]) if (row := archive.db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone())
        else default)
    archive._set_meta = lambda key, value: archive.db.execute(
        'INSERT OR REPLACE INTO meta VALUES (?,?)', (key, json.dumps(value)))

    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(8, 8, bias=False)
    model.long_predictor = torch.nn.Linear(16, 8, bias=False)
    model.mother_from_boundary = torch.nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        model.encoder.weight.copy_(torch.eye(8))
        lp = torch.zeros(8, 16); lp[:, 8:] = torch.eye(8)
        model.long_predictor.weight.copy_(lp)
        model.mother_from_boundary.weight.zero_()
    model.memory = SimpleNamespace(threshold=0.7, topk=4, source=torch.zeros(2, 8))
    basis = NativeRelationBasis(8)
    with torch.no_grad():
        basis.log_relevance.fill_(-12.0)
        basis.log_relevance[0, :2] = 6.0
        basis.log_relevance[1, :2] = 6.0
    model.relation_basis = basis
    model.causal_relations = SimpleNamespace(
        identity=torch.tensor([relation_identity, relation_identity + 1], dtype=torch.long),
        family=torch.tensor([relation_family, relation_family], dtype=torch.long),
    )
    model.joint_relation_update_revision = 4
    model._causal_archive = archive
    monkeypatch.setattr(rollout, 'continuation', lambda m, latent, **kw: (
        latent[:, 1], dict(support=torch.ones(len(latent), dtype=torch.bool))))
    monkeypatch.setattr(crp, 'imagine', lambda *args, **kw: dict(path=crp.compose(*args, **kw)))
    engine = SimpleNamespace(model=model, world=SimpleNamespace(event_world_v21=object()),
                             shared_revision_learning_schema=22, causal_use_arm='C2',
                             autonomous_event_clock=10, relation_ridge=0.1, gamma=0.9)
    archive.engine = engine
    s1 = torch.zeros(1, 8); s1[0, 0] = 1.0
    actions = torch.zeros(2, 8); actions[0, 0] = 1.0; actions[0, 1] = 1.0; actions[1, 0] = 1.0; actions[1, 1] = -1.0
    facts = (
        Evidence(s1, actions[0:1], actions[0:1], Port.MOTHER, True, fact_id='episode:1'),
        Evidence(s1, actions[1:2], actions[1:2], Port.MOTHER, True, fact_id='episode:2'),
    )
    zeros = torch.zeros(0, dtype=torch.long)
    state = crp.RelationState(relation_identity, generation, 4, 0, zeros, zeros, zeros.bool(),
                              binding=crp.Variable('m0', Port.MOTHER), constraints=facts,
                              binding_premises={'participant_id': 'book'})
    return slow, crp, archive, model, engine, s1, actions, state


def test_schema22_family_scope_pools_witnesses_across_generations_with_local_veto(monkeypatch):
    slow, crp, archive, model, engine, s1, actions, state = _make_s22_fixture(
        monkeypatch, relation_identity=21, relation_family=700, generation=2)
    counts = {Port.MOTHER: 0, Port.DECISION: 0}
    orig_mech = crp.mechanism

    def counted(*args, kind=Port.MOTHER, **kwargs):
        counts[kind] += 1
        return orig_mech(*args, kind=kind, **kwargs)

    monkeypatch.setattr(crp, 'mechanism', counted)
    with torch.no_grad():
        full, probe = slow.plan(engine, state, s1.expand(2, -1), actions, None, None)
        probe['full_values'] = engine.gamma * full['path']['value']
        # Witness 1 stored under relation 21 gen=2; Witness 2 stored under sibling relation 22 gen=9 (same family 700)
        for idx, (st, mem, sign) in enumerate(((state, 'known:1', 1), (replace(state, identity=22, generation=9), 'known:2', -1))):
            r_state = replace(st, binding=crp.Variable(mem, Port.MOTHER))
            _, w_pkt = slow.plan(engine, r_state, s1.expand(2, -1), actions, None, None)
            w_pkt['full_values'] = sign * probe['full_values']
            w_pkt['values'] = sign * probe['values']
            w_pkt['full_path_values'] = sign * probe['full_path_values']
            rec = slow.issue(engine, {'choice': idx}, dict(slow_response_validation=w_pkt))
            assert slow.settle(engine, rec, actions[idx], event=f'e{idx + 1}',
                               finite=dict(verified=True, evidence_admitted=True, observed_episode=idx + 1))['qualified']

        # In s21, switching generation=15 or identity=22 splits scope() so skips do not share; in s22 they pool!
        counts[Port.MOTHER] = 0
        drifted_member = replace(state, identity=22, generation=15, binding=crp.Variable('exc_sib', Port.MOTHER))
        direct, check = slow.plan(engine, drifted_member, s1.expand(2, -1), actions, None, None)
        assert direct['slow_response_read']['tier'] == 'direct_slow'
        assert counts[Port.MOTHER] == 0

        # Veto on exc_sib only reopens exc_sib, leaving another sibling in the same family fast-path capable
        rec_exc = slow.issue(engine, {'choice': 0}, dict(slow_response_validation=check))
        assert slow.settle(engine, rec_exc, -actions[0], event='e_veto',
                           finite=dict(verified=True, evidence_admitted=True))['counterexample']
        reopened, _ = slow.plan(engine, drifted_member, s1.expand(2, -1), actions, None, None)
        assert reopened['slow_response_read']['tier'] == 'external_probe'
        sibling = replace(drifted_member, binding=crp.Variable('clean_sib', Port.MOTHER))
        sib_plan, _ = slow.plan(engine, sibling, s1.expand(2, -1), actions, None, None)
        assert sib_plan['slow_response_read']['tier'] == 'direct_slow'
    archive.db.close()


def test_schema22_local_anchor_bound_detects_counterexample_masked_by_noisy_witness(monkeypatch):
    slow, crp, archive, model, engine, s1, actions, state = _make_s22_fixture(monkeypatch)
    route = slow.scope(engine, state)
    # Two clean witnesses (resp_err=0.05, 0.06) + one noisy witness (0.40) on an orthogonal action direction.
    s_far = s1.clone(); s_far[0, 3] = 1.0
    a_far = actions[1].unsqueeze(0).clone(); a_far[0, 3] = 1.0
    f_noisy = Evidence(s_far, a_far, a_far, Port.MOTHER, True, fact_id='episode:3')
    noisy_state = replace(state, constraints=state.constraints + (f_noisy,))
    with archive.db:
        archive._set_meta(route['key'], [
            dict(event='e1', member='k1', episode='episode:1', response_error=0.05, value_error=0.001),
            dict(event='e2', member='k2', episode='episode:2', response_error=0.06, value_error=0.001),
            dict(event='e3', member='k3', episode='episode:3', response_error=0.40, value_error=0.001),
        ])
    with torch.no_grad():
        plan_s22, check_s22 = slow.plan(engine, noisy_state, s1.expand(2, -1), actions, None, None)
        assert plan_s22['slow_response_read']['tier'] == 'direct_slow'
        assert check_s22['response_error'] <= 0.08
        rec_s22 = slow.issue(engine, {'choice': 0}, dict(slow_response_validation=check_s22))
        # Reply with error ~0.12: below noisy max 0.40 (so s21 misses it) but > local anchor median 0.06!
        err_target = actions[0].clone(); err_target[2] = 0.12 * (8.0 ** 0.5)
        res_s22 = slow.settle(engine, rec_s22, err_target, event='e_mask_22',
                              finite=dict(verified=True, evidence_admitted=True))
        assert res_s22['counterexample'] is True

        # Contrast: under s21, the noisy 0.40 max hides the 0.12 counterexample
        engine.shared_revision_learning_schema = 21
        route21 = slow.scope(engine, noisy_state)
        with archive.db:
            archive._set_meta(route21['key'], [
                dict(event='e1', member='k1', episode='episode:1', response_error=0.05, value_error=0.001),
                dict(event='e2', member='k2', episode='episode:2', response_error=0.06, value_error=0.001),
                dict(event='e3', member='k3', episode='episode:3', response_error=0.40, value_error=0.001),
            ])
        _, check_s21 = slow.plan(engine, noisy_state, s1.expand(2, -1), actions, None, None)
        assert abs(check_s21['response_error'] - 0.40) < 1e-6
        rec_s21 = slow.issue(engine, {'choice': 0}, dict(slow_response_validation=check_s21))
        res_s21 = slow.settle(engine, rec_s21, err_target, event='e_mask_21',
                              finite=dict(verified=True, evidence_admitted=True))
        assert res_s21['counterexample'] is False
    archive.db.close()


def test_schema22_correction_reversal_triggers_direct_slow_veto_and_blocks_bad_witness(monkeypatch):
    slow, crp, archive, model, engine, s1, actions, state = _make_s22_fixture(monkeypatch)
    # Introduce a wrong correction in mother_from_boundary so slow prediction is WORSE than prior_base
    with torch.no_grad():
        model.mother_from_boundary.weight.zero_()
        model.mother_from_boundary.weight[2, 1] = 0.4  # pushes slow prediction off on dim 2
    route = slow.scope(engine, state)
    with archive.db:
        archive._set_meta(route['key'], [
            dict(event='e1', member='k1', episode='episode:1', response_error=0.90, value_error=0.001),
            dict(event='e2', member='k2', episode='episode:2', response_error=0.90, value_error=0.001),
        ])
    with torch.no_grad():
        direct, check = slow.plan(engine, state, s1.expand(2, -1), actions, None, None)
        assert direct['slow_response_read']['tier'] == 'direct_slow'
        assert 'prior_base' in check
        rec = slow.issue(engine, {'choice': 0}, dict(slow_response_validation=check))
        # Even though response_error bound is huge (0.90), slow error > base_error triggers correction_degraded veto!
        res = slow.settle(engine, rec, actions[0], event='e_rev',
                          finite=dict(verified=True, evidence_admitted=True))
        assert res['correction_degraded'] is True
        assert res['counterexample'] is True

        # During full settle, a slow prediction worse than prior_base must NOT enter witness pool without envelope_ok
        model.mother_from_boundary.weight[2, 1] = 0.4
        bad_full_pkt = dict(check, member='bad_m', mode='full', full=actions.clone(),
                            full_values=check['values'].clone(), value_error=10.0, slow_margin=0.01)
        bad_full_pkt['full'][0, 0] = actions[0, 0] + 5.0  # full also off so slow <= full, yet slow > prior_base!
        rec_full = slow.issue(engine, {'choice': 0}, dict(slow_response_validation=bad_full_pkt))
        rec_full['value_error'] = 10.0
        res_full = slow.settle(engine, rec_full, actions[0], event='e_bad_w',
                               finite=dict(verified=True, evidence_admitted=True, observed_episode=1))
        assert res_full['qualified'] is False
    archive.db.close()


def test_schema22_contrast_hyperplane_flip_catches_subnoise_exception_and_dedups_member(monkeypatch):
    slow, crp, archive, model, engine, s1, actions, state = _make_s22_fixture(monkeypatch)
    # Place two opposite branch outcomes 0.08 apart along dim 0 while noisy witness tolerance is 0.40
    y_pos = torch.zeros(1, 8); y_pos[0, 0] = 0.04 * (8.0 ** 0.5)
    y_neg = torch.zeros(1, 8); y_neg[0, 0] = -0.04 * (8.0 ** 0.5)
    f_pos = Evidence(s1, actions[0:1], y_pos, Port.MOTHER, True, fact_id='episode:1')
    f_neg = Evidence(s1, actions[1:2], y_neg, Port.MOTHER, True, fact_id='episode:2')
    st_opp = replace(state, constraints=(f_pos, f_neg))
    route = slow.scope(engine, st_opp)
    with archive.db:
        archive._set_meta(route['key'], [
            dict(event='e1', member='k1', episode='episode:1', response_error=0.40, value_error=0.001),
            dict(event='e2', member='k2', episode='episode:2', response_error=0.40, value_error=0.001),
        ])
    with torch.no_grad():
        # Set slow prediction to predict y_pos when actual reply flips to y_neg (scalar RMS error 0.08 << 0.40)
        direct, check = slow.plan(engine, st_opp, s1.expand(2, -1), actions, None, None)
        assert direct['slow_response_read']['tier'] == 'direct_slow'
        rec = slow.issue(engine, {'choice': 0}, dict(slow_response_validation=check))
        rec['slow'] = y_pos[0].clone()
        rec['prior_base'] = None
        res_fast = slow.settle(engine, rec, y_neg[0], event='e_flip',
                               finite=dict(verified=True, evidence_admitted=True))
        assert res_fast['contrast_flipped'] is True
        assert res_fast['counterexample'] is True

        # During full settle: block opposite-branch slow predictions and inherited_veto from witness pool,
        # and deduplicate repeated admissions of the same member so topk diverse members are preserved.
        engine.model.memory.topk = 2
        with archive.db:
            archive._set_meta(route['key'], [
                dict(event='e_keep', member='other_m', episode='episode:2', response_error=0.05, value_error=0.001),
                dict(event='e_old_dup', member='dup_m', episode='episode:1', response_error=0.08, value_error=0.001),
            ])
        pkt = dict(check, member='dup_m', mode='full', full=torch.cat((y_pos, y_neg), dim=0),
                   values=torch.tensor([1.0, 0.0]), full_values=torch.tensor([1.0, 0.0]),
                   full_path_values=torch.tensor([1.0, 0.0]), value_error=0.001)
        rec_ok = slow.issue(engine, {'choice': 0}, dict(slow_response_validation=pkt))
        rec_ok['slow'] = y_pos[0].clone()
        res_dedup = slow.settle(engine, rec_ok, y_pos[0], event='e_new_dup',
                                finite=dict(verified=True, evidence_admitted=True, observed_episode=1))
        assert res_dedup['qualified'] is True
        saved_members = [w['member'] for w in archive._meta(route['key'], [])]
        assert saved_members == ['other_m', 'dup_m']

        # Contrast flip during full settle -> rejected
        rec_flip = slow.issue(engine, {'choice': 0}, dict(slow_response_validation=dict(pkt, member='bad_flip')))
        rec_flip['slow'] = y_pos[0].clone()
        assert slow.settle(engine, rec_flip, y_neg[0], event='e_bad_flip',
                           finite=dict(verified=True, evidence_admitted=True, observed_episode=2))['qualified'] is False
    archive.db.close()


def _make_s23_single_witness_fixture(monkeypatch):
    from scripts.ib_local import causal_relation_program as crp
    from scripts.ib_local import navigation_internal_rollout as rollout
    from scripts.ib_local import slow_response_read as slow
    from scripts.ib_local.shared_relation_basis import NativeRelationBasis

    archive = SimpleNamespace(db=sqlite3.connect(':memory:'))
    archive.db.execute('CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)')
    archive._meta = lambda key, default=None: (
        json.loads(row[0]) if (row := archive.db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone())
        else default)
    archive._set_meta = lambda key, value: archive.db.execute(
        'INSERT OR REPLACE INTO meta VALUES (?,?)', (key, json.dumps(value)))

    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(8, 8, bias=False)
    model.long_predictor = torch.nn.Linear(16, 8, bias=False)
    model.mother_from_boundary = torch.nn.Linear(8, 8, bias=False)
    model.reward_predictor = torch.nn.Linear(8, 8, bias=False)
    model.reward_predictor_log_scale = torch.nn.Parameter(torch.zeros(8))
    with torch.no_grad():
        model.encoder.weight.copy_(torch.eye(8))
        lp = torch.zeros(8, 16)
        lp[:, 8:] = torch.eye(8)
        model.long_predictor.weight.copy_(lp)
        model.mother_from_boundary.weight.zero_()
        model.reward_predictor.weight.copy_(torch.eye(8))
    model.memory = SimpleNamespace(
        threshold=0.5, topk=4,
        occupied=torch.zeros(4, dtype=torch.bool),
        mother_valid=torch.zeros(4, dtype=torch.bool),
        internal_valid=torch.zeros(4, dtype=torch.bool),
        count=torch.zeros(4, dtype=torch.long),
        last_write=torch.zeros(4, dtype=torch.long),
        mother_stamp=torch.zeros(4, dtype=torch.long),
        internal_stamp=torch.zeros(4, dtype=torch.long),
        wood_option=torch.zeros(4, dtype=torch.long),
        wood_target_count=torch.zeros(4, dtype=torch.long),
        source=torch.zeros(4, 8),
        action=torch.zeros(4, 8),
    )
    model.relation_basis = NativeRelationBasis(8)
    dirs = torch.zeros(2, 24, 8)
    dirs[0, :8] = torch.eye(8)
    dirs[1, :8] = -torch.eye(8)
    obs_dirs = torch.zeros(2, 4, 8)
    obs_dirs[0, 0, 1] = 0.5
    obs_dirs[1, 0, 1] = -0.5
    model.causal_relations = SimpleNamespace(
        identity=torch.tensor([21], dtype=torch.long),
        generation=torch.tensor([1], dtype=torch.long),
        family=torch.tensor([700], dtype=torch.long),
        directions=dirs,
        observation_directions=obs_dirs,
    )
    model.joint_relation_update_revision = 4
    model._causal_archive = archive
    monkeypatch.setattr(rollout, 'continuation', lambda m, latent, **kw: (
        latent[:, 1], dict(support=torch.ones(len(latent), dtype=torch.bool))))
    monkeypatch.setattr(crp, 'imagine', lambda *args, **kw: dict(path=crp.compose(*args, **kw)))

    engine = SimpleNamespace(
        model=model,
        world=SimpleNamespace(event_world_v21=object()),
        shared_revision_learning_schema=23,
        causal_use_arm='C2',
        autonomous_event_clock=10,
        relation_ridge=0.05,
        relation_scale=1.0,
        gamma=0.9,
        binding_proposal_budget=4,
        causal_use_calibration=dict(count=0, cross=0.0, second=0.0),
        reward_label_valid=lambda wood=False: torch.ones(4, dtype=torch.bool),
    )
    archive.engine = engine
    return slow, crp, archive, model, engine


def test_schema23_single_witness_evsi_zero_when_local_sufficient_and_positive_on_flip(monkeypatch):
    from scripts.ib_local.selective_inheritance import (
        _single_witness_calibration_weight, prepare_family_contact,
    )
    from scripts.ib_local.causal_use_value import utility

    slow, crp, archive, model, engine = _make_s23_single_witness_fixture(monkeypatch)
    # Single prior experience: (s0, a_probe) produced strong outcome displacement +2.5 on dim 1.
    s0 = torch.zeros(1, 8); s0[0, 0] = 1.0
    a_probe = torch.zeros(1, 8); a_probe[0, 0] = 1.0; a_probe[0, 2] = 1.0
    y_pos = torch.zeros(1, 8); y_pos[0, 1] = 2.5
    e1 = Evidence(s0, a_probe, y_pos, Port.MOTHER, True, fact_id='episode:1', stamp=1)

    s_cur = torch.zeros(1, 8); s_cur[0, 3] = 1.0
    # Wait action vs probe action: under shared mode (with e1), probe action yields +0.97 on dim 1;
    # under local mode, wait (+0.50) wins. With ~0.625 posterior separation, outcome 0 favors probe and
    # outcome 1 favors wait (strictly positive EVSI per single_witness_evsi_strict_when_posterior_flips_winner).
    a_wait = torch.zeros(1, 8); a_wait[0, 3] = 1.0; a_wait[0, 1] = 0.50
    a_ask = torch.zeros(1, 8); a_ask[0, 3] = 1.0; a_ask[0, 2] = 1.0
    actions = torch.cat((a_wait, a_ask), dim=0)

    slots4 = torch.zeros(4, dtype=torch.long)
    state = crp.RelationState(
        21, 1, 4, 0, slots4, slots4, slots4.bool(),
        binding=None, constraints=(e1,), evidence_bound=True,
        binding_premises={'participant_id': 'mother'},
    )

    with torch.no_grad():
        # Under s22: single witness cannot form a contact score (< 2 witnesses/siblings).
        engine.shared_revision_learning_schema = 22
        assert _single_witness_calibration_weight(engine, state, (e1,)) == 0.0
        assert prepare_family_contact(engine, state, s_cur) is None

        # Under s23: single witness unlocks active second-contact EVSI strictly > 0 on opposing modes!
        engine.shared_revision_learning_schema = 23
        w23 = _single_witness_calibration_weight(engine, state, (e1,))
        assert w23 > 0.0
        scorer = prepare_family_contact(engine, state, s_cur, candidate_actions=actions)
        assert scorer is not None
        gains = scorer(actions)
        assert float(gains[1].item()) > float(gains[0].item())
        assert float(gains[1].item()) > 0.0

        # Utility path also sees positive acquisition from the single witness under s23 (0 under s22)
        path = crp.compose(model, state, s_cur.expand(2, -1), actions, ridge=engine.relation_ridge,
                           reward_valid=engine.reward_label_valid(True))
        u23 = utility(engine, state, s_cur.expand(2, -1), actions, dict(path=path), carry_expected=True)
        engine.shared_revision_learning_schema = 22
        u22 = utility(engine, state, s_cur.expand(2, -1), actions, dict(path=path), carry_expected=True)
        assert float(u23[1].item() - u22[1].item()) > 0.0

        # Local-sufficiency case: action 0 already strongly dominates under BOTH modes (+5.0 on dim 1)
        engine.shared_revision_learning_schema = 23
        a_dom = torch.zeros(1, 8); a_dom[0, 3] = 1.0; a_dom[0, 1] = 5.0
        acts_dom = torch.cat((a_dom, a_ask), dim=0)
        scorer_dom = prepare_family_contact(engine, state, s_cur, candidate_actions=acts_dom)
        assert scorer_dom is None
    archive.db.close()


def test_schema23_event_reference_valued_in_joint_condition_use(monkeypatch):
    from scripts.ib_local.event_world_runtime import joint_condition_use

    _, crp, archive, model, engine = _make_s23_single_witness_fixture(monkeypatch)
    s0 = torch.zeros(1, 8); s0[0, 0] = 1.0
    a_probe = torch.zeros(1, 8); a_probe[0, 0] = 1.0; a_probe[0, 2] = 1.0
    y_pos = torch.zeros(1, 8); y_pos[0, 1] = 2.5
    e1 = Evidence(s0, a_probe, y_pos, Port.MOTHER, True, fact_id='episode:1', stamp=1)

    s_cur = torch.zeros(1, 8); s_cur[0, 3] = 1.0
    a_wait = torch.zeros(1, 8); a_wait[0, 3] = 1.0; a_wait[0, 1] = 0.58
    slots4 = torch.zeros(4, dtype=torch.long)
    state = crp.RelationState(
        21, 1, 4, 0, slots4, slots4, slots4.bool(),
        binding=None, constraints=(e1,), evidence_bound=True,
        binding_premises={'participant_id': 'mother'},
    )
    engine._program_question_state = state
    engine._program_question_action = a_wait.clone()
    engine._internal_source = s_cur.clone()
    engine._read_source = lambda: s_cur.clone()

    # Recipient_action shifts along reference key direction when reference_key is supplied!
    def _recipient_action(raw, recipient_keys, key=None):
        if key is not None:
            return (raw + key.reshape(1, -1)).clone()
        return raw.clone()

    model.gaze_pointer = SimpleNamespace(
        recipient_keys=lambda ids: torch.zeros((len(ids), 8)),
        recipient_action=_recipient_action,
    )
    # Reference key points along probe direction (dim 2) with slight negative direct prior (dim 1 = -0.60),
    # matching real recipient_action(raw, keys, reference_key) = raw + key.
    ref_vec = torch.zeros(8); ref_vec[1] = -0.60; ref_vec[2] = 1.0

    with torch.no_grad():
        engine.shared_revision_learning_schema = 22
        fn22 = joint_condition_use(engine)
        v22, _ = fn22((), ('ref:e1', 'book'), {'ref:e1': ref_vec})

        engine.shared_revision_learning_schema = 23
        fn23 = joint_condition_use(engine)
        v23, _ = fn23((), ('ref:e1', 'book'), {'ref:e1': ref_vec})
        # Under s23, pointing 'ref:e1' gains strict EVSI uplift compared to unaddressed/book & vs s22
        assert v23[0] > v22[0] + 1e-4
        assert v23[0] > v23[1] + 1e-4
    archive.db.close()


def test_schema23_cluster_balanced_write_equalizes_imbalanced_branches_and_protects_anchors(monkeypatch):
    from scripts.ib_local import causal_relation_program as crp
    from scripts.ib_local.shared_response_write import _outcome_cluster_weights, prepare
    from scripts.ib_local.body_weight_update import protect_body_update, step_optimizer

    archive, model, engine, _ = _make_schema18_toy(monkeypatch)
    # Upgrade dimensions to 16-D so prior_dim//2 - occupied_count >= 2 protects memory anchors.
    model.encoder = torch.nn.Linear(16, 16, bias=False)
    model.long_predictor = torch.nn.Linear(32, 16, bias=False)
    model.mother_from_boundary = torch.nn.Linear(16, 16, bias=False)
    with torch.no_grad():
        model.encoder.weight.copy_(torch.eye(16))
        lp = torch.zeros(16, 32); lp[:, 16:] = torch.eye(16)
        model.long_predictor.weight.copy_(lp)
        model.mother_from_boundary.weight.zero_()
    # 2 memory anchors on dims [14, 15]
    mem_act = torch.zeros(2, 16); mem_act[0, 14] = 1.0; mem_act[1, 15] = 1.0
    model.memory = SimpleNamespace(
        threshold=0.7, topk=4,
        occupied=torch.tensor([True, True, False, False]),
        mother_valid=torch.tensor([True, True, False, False]),
        count=torch.tensor([1, 1, 0, 0]),
        last_write=torch.tensor([10, 8, 0, 0]),
        mother_stamp=torch.tensor([10, 8, 0, 0]),
        source=torch.zeros(4, 16),
        action=torch.cat((mem_act, torch.zeros(2, 16)), dim=0),
    )

    y_maj = torch.zeros(1, 16); y_maj[0, 0] = -1.0
    y_min = torch.zeros(1, 16); y_min[0, 0] = 1.0
    # 4 majority facts + 1 minority fact sharing open support dim 1 (with non-zero overlap)
    facts, predictions = [], []
    for k in range(4):
        ak = torch.zeros(1, 16); ak[0, 1] = 1.0; ak[0, 2] = 0.05 * (k + 1)
        facts.append(SimpleNamespace(source=torch.zeros(1, 16), action=ak))
        predictions.append(dict(mean=y_maj, scale2=torch.ones(1, 16)))
    a_min = torch.zeros(1, 16); a_min[0, 1] = 1.0; a_min[0, 2] = -0.1
    facts.append(SimpleNamespace(source=torch.zeros(1, 16), action=a_min))
    predictions.append(dict(mean=y_min, scale2=torch.ones(1, 16)))

    w_bal = _outcome_cluster_weights(torch.cat([p['mean'] for p in predictions], dim=0))
    assert float(w_bal[4].item()) > 2.5 * float(w_bal[0].item())
    assert float(w_bal.sum().item()) == pytest.approx(5.0, abs=1e-4)

    tiny_grad = torch.zeros(16, 16)
    tiny_grad[0, 1:3] = -0.1

    def _run_write(schema: int):
        with torch.no_grad():
            model.mother_from_boundary.weight.zero_()
        engine.shared_revision_learning_schema = schema
        engine.optimizer = torch.optim.SGD(model.mother_from_boundary.parameters(), lr=1.0)
        engine._pending_shared_response_write = prepare(facts, predictions, list(range(5)), write_mode='coupled')
        model.mother_from_boundary.weight.grad = tiny_grad.clone()
        mem_before = model.mother_from_boundary(mem_act).detach().clone()
        with protect_body_update(engine, outcome={'shared_revision_learning': {'distilled_to_slow_weights': 1}}, observe_write=True):
            step_optimizer(engine)
        diag = engine._last_write_side_diagnostics['response_write']
        torch.testing.assert_close(model.mother_from_boundary(mem_act), mem_before, atol=1e-5, rtol=0.0)
        pred_min = a_min + model.mother_from_boundary(a_min)
        min_mse = float((pred_min - y_min).square().mean().item())
        return diag, min_mse

    d22, mse22 = _run_write(22)
    d23, mse23 = _run_write(23)
    assert d22['cluster_balanced'] is False and d23['cluster_balanced'] is True
    assert d23['memory_anchors_protected'] == 2 and d23['protected_max_effect'] < 1e-5
    assert mse23 < mse22
    archive.db.close()


def test_schema23_incoming_admitted_contrast_distills_unseen_minority_surface(monkeypatch):
    from scripts.ib_local import causal_relation_program as crp
    from scripts.ib_local.finite_use_value import revision_training_loss
    from scripts.ib_local.shared_relation_basis import NativeRelationBasis

    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(8, 8, bias=False)
    model.long_predictor = torch.nn.Linear(16, 8, bias=False)
    model.mother_from_boundary = torch.nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        model.encoder.weight.copy_(torch.eye(8))
        model.long_predictor.weight.zero_()
        model.mother_from_boundary.weight.zero_()
    model.memory = SimpleNamespace(threshold=0.7, topk=4, source=torch.zeros(2, 8))
    model.relation_basis = NativeRelationBasis(8)
    model.causal_relations = SimpleNamespace(identity=torch.tensor([21], dtype=torch.long),
                                           family=torch.tensor([700], dtype=torch.long))
    model.joint_relation_update_revision = 4

    s0 = torch.zeros(1, 8); s0[0, 0] = 1.0
    a0 = torch.zeros(1, 8); a0[0, 0] = 1.0; a0[0, 3] = 1.0
    y_maj = torch.zeros(1, 8); y_maj[0, 1] = -2.0
    s1 = torch.zeros(1, 8); s1[0, 2] = 1.0
    a1 = torch.zeros(1, 8); a1[0, 2] = 1.0; a1[0, 4] = 1.0
    y_min = torch.zeros(1, 8); y_min[0, 1] = 2.0

    # Two prior majority facts share action direction dim 3 so both are useful under LOO yet
    # have identical target y_maj (so contrast_verified is False on facts alone). Incoming adds
    # contrasting target y_min, unlocking slow write distillation under schema=23.
    s0b = torch.zeros(1, 8); s0b[0, 5] = 1.0
    a0b = torch.zeros(1, 8); a0b[0, 5] = 1.0; a0b[0, 3] = 1.0
    f_maj = Evidence(s0, a0, y_maj, Port.MOTHER, True, fact_id='episode:1', stamp=1)
    f_maj_b = Evidence(s0b, a0b, y_maj, Port.MOTHER, True, fact_id='episode:2', stamp=2)
    slots4 = torch.zeros(4, dtype=torch.long)
    state = crp.RelationState(
        21, 1, 4, 0, slots4, slots4, slots4.bool(),
        binding=crp.Variable('q0', Port.MOTHER), constraints=(f_maj, f_maj_b),
        evidence_bound=True,
        binding_premises={'participant_id': 'mother'},
        admission_contract={'participant_id': 'mother'},
    )
    engine = SimpleNamespace(
        model=model, shared_revision_learning_schema=22,
        causal_use_arm='C2', relation_ridge=0.05, outcome_weight=1.0,
        _program_question_state=state,
    )

    _, diag22 = revision_training_loss(engine, s1, a1, y_min, [f_maj, f_maj_b])
    assert diag22['contrast_verified'] is False
    assert getattr(engine, '_pending_shared_response_write', None) is None

    engine.shared_revision_learning_schema = 23
    loss23, diag23 = revision_training_loss(engine, s1, a1, y_min, [f_maj, f_maj_b])
    assert diag23['incoming_contrast_included'] is True
    assert diag23['contrast_verified'] is True
    pending = getattr(engine, '_pending_shared_response_write', None)
    assert pending is not None and len(pending.active) == 3 and bool(loss23.requires_grad)


def test_schema22_backward_invariance_under_schema23_code(monkeypatch):
    from scripts.ib_local.selective_inheritance import prepare_family_contact

    slow, crp, archive, model, engine = _make_s23_single_witness_fixture(monkeypatch)
    s0 = torch.zeros(1, 8); s0[0, 0] = 1.0
    a0 = torch.zeros(1, 8); a0[0, 0] = 1.0; a0[0, 2] = 1.0
    y0 = torch.zeros(1, 8); y0[0, 1] = 2.5
    e1 = Evidence(s0, a0, y0, Port.MOTHER, True, fact_id='episode:1', stamp=1)
    s_cur = torch.zeros(1, 8); s_cur[0, 3] = 1.0
    slots4 = torch.zeros(4, dtype=torch.long)
    state = crp.RelationState(
        21, 1, 4, 0, slots4, slots4, slots4.bool(),
        binding=None, constraints=(e1,), evidence_bound=True,
        binding_premises={'participant_id': 'mother'},
    )
    engine.shared_revision_learning_schema = 22
    assert prepare_family_contact(engine, state, s_cur) is None
    archive.db.close()


def test_hippocampal_anchor_wood_replay_aligns_bases_and_trains_gain_channel():
    from scripts.ib_local.alif_executive import hippocampal_anchor_loss
    from scripts.ib_local.language_navigation_kanli_v4p import ActionEvidence

    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        model.encoder.weight.copy_(torch.eye(8))
    head = torch.nn.Linear(19, 4, bias=True)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    model.kanli = SimpleNamespace(outcome=head)

    w_ev = ActionEvidence()
    c_ev = ActionEvidence()
    with torch.no_grad():
        w_ev.seen.fill_(10)
        w_ev.mean[:, 0] = 0.8
        w_ev.mean[:, 1] = 0.5
        w_ev.mean[:, 2] = 0.7  # sigmoid(logit(0.7) + 0) == 0.7
        c_ev.seen.fill_(10)
        c_ev.mean[:, 3] = 0.5
    model.wood_evidence = w_ev
    model._causal_use_value_evidence = c_ev

    rs = torch.zeros(4, 8)
    ra = torch.zeros(4, 8)
    rt = torch.tensor([
        [0.8, 0.5, 0.7, 0.1],  # invalid gain -> masked out
        [0.8, 0.5, 0.7, 0.9],  # valid gain != 0.5 -> trains ch3!
        [0.8, 0.5, 0.7, 0.5],  # valid gain == 0.5
        [0.8, 0.5, 0.7, 0.2],  # invalid gain -> masked out
    ])
    opts = torch.tensor([0, 1, 2, 0], dtype=torch.long)

    engine = SimpleNamespace(
        model=model,
        _reward_replay_valid=torch.tensor([False, True, True, False]),
        _wood_replay_batch=lambda: (rs, ra, rt, opts),
    )
    loss, info = hippocampal_anchor_loss(engine, torch.zeros(1, 8))
    assert info['wood_replay_samples'] == 4
    assert info['wood_gain_replay_samples'] == 2
    loss.backward()
    # Channels 0..2 matched bases -> zero loss/grad; channel 3 valid row error drives positive grad.
    assert float(head.bias.grad[:3].abs().max().item()) < 1e-6
    assert float(head.bias.grad[3].abs().item()) > 1e-2


def test_historical_wood_baseline_replay_eliminates_epoch_bias():
    import numpy as np
    from scripts.ib_local.alif_executive import hippocampal_anchor_loss
    from scripts.ib_local.causal_value_learning import gain_loss
    from scripts.ib_local.language_navigation_kanli_v4p import ActionEvidence

    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        model.encoder.weight.copy_(torch.eye(8))
    head = torch.nn.Linear(19, 4, bias=True)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    model.kanli = SimpleNamespace(outcome=head)

    w_ev = ActionEvidence()
    c_ev = ActionEvidence()
    with torch.no_grad():
        w_ev.seen.fill_(10)
        w_ev.mean[:, :3] = 0.8
        c_ev.seen.fill_(10)
        # Shifted current regime baseline (+0.53), whereas replayed memory slots belong to older -0.07 epoch.
        c_ev.mean[:, 3] = 0.53
    model.wood_evidence = w_ev
    model._causal_use_value_evidence = c_ev

    n_slots = 4
    mem = SimpleNamespace(
        occupied=torch.ones(n_slots, dtype=torch.bool),
        count=torch.ones(n_slots, dtype=torch.long),
        wood_target_count=torch.ones(n_slots, dtype=torch.long),
        wood_option=torch.ones(n_slots, dtype=torch.long),
        source=torch.zeros(n_slots, 8),
        action=torch.zeros(n_slots, 8),
        wood_target=torch.tensor([[0.60, 0.40, 0.70, -0.07]] * n_slots),
        wood_baseline=torch.tensor([[0.60, 0.40, 0.70, -0.07]] * n_slots),
    )
    mem.occupied[0] = False  # slot 0 = current episode (excluded), slots 1..3 = old epoch zero-innovation slots
    model.memory = mem

    engine = SimpleNamespace(
        model=model,
        _reward_replay_valid=torch.ones(n_slots, dtype=torch.bool),
        _wood_replay_batch=lambda: (mem.source, mem.action, mem.wood_target, mem.wood_option, mem.wood_baseline),
        _causal_gain_current_slot=0,
        replay_batch=3,
        replay_rng=np.random.default_rng(0),
        reward_label_valid=lambda wood=False: torch.ones(n_slots, dtype=torch.bool),
        _wood_source=torch.zeros(8),
        _wood_action=torch.zeros(8),
        _pending_record={'choice': 1},
        outcome_weight=1.0,
    )

    # Zero innovation (rt == rb) across all 4 channels -> hippocampal_anchor_loss has zero loss and zero grad!
    h_loss, h_info = hippocampal_anchor_loss(engine, torch.zeros(1, 8))
    assert h_info['wood_gain_replay_samples'] == 4
    assert float(h_loss.item()) < 1e-10
    h_loss.backward()
    assert float(head.bias.grad.abs().max().item()) < 1e-6

    # gain_loss with current episode also matching current c_base (+0.53) and replayed slots matching rb (-0.07): zero loss!
    head.zero_grad()
    target_cur = torch.tensor([0.8, 0.8, 0.8, 0.53])
    g_loss, g_info = gain_loss(engine, target_cur)
    assert g_info['replay_samples'] == 3
    assert float(g_loss.item()) < 1e-10
    g_loss.backward()
    assert float(head.bias.grad.abs().max().item()) < 1e-6


def test_schema23_direct_slow_requires_multi_branch_witnesses_for_multi_branch_family(monkeypatch):
    from scripts.ib_local import slow_response_read as slow

    slow_mod, crp, archive, model, engine = _make_s23_single_witness_fixture(monkeypatch)
    with torch.no_grad():
        model.memory.threshold = -1.0  # force similarity pass so branch coverage check is isolated

    s0 = torch.zeros(1, 8); s0[0, 0] = 1.0
    a0 = torch.zeros(1, 8); a0[0, 0] = 1.0; a0[0, 2] = 1.0
    y_fall = torch.zeros(1, 8); y_fall[0, 1] = -2.0
    y_stay = torch.zeros(1, 8); y_stay[0, 1] = 2.0

    e_f1 = Evidence(s0, a0, y_fall, Port.MOTHER, True, fact_id='episode:1', stamp=1)
    e_f2 = Evidence(s0, a0, y_fall, Port.MOTHER, True, fact_id='episode:2', stamp=2)
    e_s1 = Evidence(s0, a0, y_stay, Port.MOTHER, True, fact_id='episode:3', stamp=3)
    slots4 = torch.zeros(4, dtype=torch.long)
    state = crp.RelationState(
        21, 1, 4, 0, slots4, slots4, slots4.bool(),
        binding=None, constraints=(e_f1, e_f2, e_s1), evidence_bound=True,
    )
    w_f1 = dict(event='ev:1', member='m1', episode='episode:1', response_error=0.2, value_error=0.05)
    w_f2 = dict(event='ev:2', member='m2', episode='episode:2', response_error=0.2, value_error=0.05)
    w_s1 = dict(event='ev:3', member='m3', episode='episode:3', response_error=0.2, value_error=0.05)

    # Under s22, two fall-only witnesses cover all 3; under s23, multi-branch state requires multi-branch witnesses.
    cov22, *_ = slow._coverage_envelope(model, state, s0, a0, [w_f1, w_f2], schema=22)
    cov23_one_sided, *_ = slow._coverage_envelope(model, state, s0, a0, [w_f1, w_f2], schema=23)
    cov23_balanced, *_ = slow._coverage_envelope(model, state, s0, a0, [w_f1, w_s1], schema=23)
    assert cov22 is True
    assert cov23_one_sided is False
    assert cov23_balanced is True
    archive.db.close()


def test_schema23_local_decision_stake_uses_native_goal_role_when_value_head_flat(monkeypatch):
    from scripts.ib_local import navigation_internal_rollout as rollout
    from scripts.ib_local.selective_inheritance import prepare_family_contact

    slow, crp, archive, model, engine = _make_s23_single_witness_fixture(monkeypatch)
    engine.relation_ridge = 0.5
    # Simulate locked confidence == 0.0 -> continuation() returns a constant independent of state/action.
    monkeypatch.setattr(rollout, 'continuation', lambda m, latent, **kw: (
        torch.full((len(latent),), 0.5138, device=latent.device),
        dict(support=torch.ones(len(latent), dtype=torch.bool)),
    ))

    s0 = torch.zeros(1, 8); s0[0, 0] = 1.0
    a_probe = torch.zeros(1, 8); a_probe[0, 0] = 1.0; a_probe[0, 2] = 1.0
    y_pos = torch.zeros(1, 8); y_pos[0, 1] = 2.5; y_pos[0, 2] = 0.8
    e1 = Evidence(s0, a_probe, y_pos, Port.MOTHER, True, fact_id='episode:1', stamp=1)

    s_cur = torch.zeros(1, 8); s_cur[0, 3] = 1.0
    a_wait = torch.zeros(1, 8); a_wait[0, 3] = 1.0; a_wait[0, 1] = 0.5
    a_ask = torch.zeros(1, 8); a_ask[0, 3] = 1.0; a_ask[0, 2] = 1.0
    actions = torch.cat((a_wait, a_ask), dim=0)

    slots4 = torch.zeros(4, dtype=torch.long)
    state = crp.RelationState(
        21, 1, 4, 0, slots4, slots4, slots4.bool(),
        binding=None, constraints=(e1,), evidence_bound=True,
        binding_premises={'participant_id': 'mother', 'goal_outcome': y_pos},
    )
    with torch.no_grad():
        scorer = prepare_family_contact(engine, state, s_cur, candidate_actions=actions)
        assert scorer is not None
        gains = scorer(actions)
        assert float(gains[1].item()) > float(gains[0].item())
        assert float(gains[1].item()) > 0.0

        # When wait already dominates under both modes (+1.5 on dim 1, +0.8 on dim 2), EVSI remains None.
        a_dom = torch.zeros(1, 8); a_dom[0, 3] = 1.0; a_dom[0, 1] = 1.5; a_dom[0, 2] = 0.8
        assert prepare_family_contact(engine, state, s_cur, candidate_actions=torch.cat((a_dom, a_ask), dim=0)) is None
    archive.db.close()
