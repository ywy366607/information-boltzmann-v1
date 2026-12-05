import sqlite3
from types import SimpleNamespace
from dataclasses import dataclass, field

import torch

from scripts.ib_local.selective_inheritance import evsi, observe, read_scope, record


def test_probe_only_pays_when_response_can_change_follow_on_action():
    v = torch.tensor([[1., 0.], [0., 1.]])
    p = torch.tensor([[[1., 0.], [0., 1.]], [[.5, .5], [.5, .5]], [[.9, .1], [.6, .4]]])
    torch.testing.assert_close(evsi(v, p, torch.tensor([.5, .5])), torch.tensor([.5, 0., .15]))
    torch.testing.assert_close(evsi(v, p, torch.tensor([.95, .05])), torch.tensor([.05, 0., 0.]))
    assert not evsi(v + torch.tensor([2., 0.]), p, torch.tensor([.5, .5])).any()


def test_one_probe_changes_multiple_frozen_sibling_choices(monkeypatch):
    from scripts.ib_local import selective_inheritance as si

    # Both current modes choose the same action, so the local EVSI is zero.
    path = dict(mother={}, value=torch.tensor([1., 0.]))
    monkeypatch.setattr(si, 'compose', lambda *a, **k: path)
    reply = torch.tensor([[[1., 0.], [0., 1.]], [[.5, .5], [.5, .5]]])
    monkeypatch.setattr(si, '_contact', lambda *a: (None, reply))
    changed = torch.tensor([[1., 0.], [0., 1.]])
    unchanged = torch.tensor([[1., 0.], [1., 0.]])
    monkeypatch.setattr(si, '_family_decisions', lambda *a: [
        (dict(child='a', version=1, query='episode:1'), changed),
        (dict(child='b', version=2, query='episode:2'), changed),
        (dict(child='c', version=3, query='episode:3'), unchanged),
    ])
    engine = SimpleNamespace(shared_revision_learning_schema=10, model=None, relation_ridge=.1,
                             reward_label_valid=lambda **kw: None)
    state = State(inherited=('parent fact',), inheritance=(('p', 1), 0., ('parent fact',)))
    source = torch.zeros(2, 1)
    actions = torch.tensor([[0.], [1.]])
    torch.testing.assert_close(si.evaluate(engine, state, source, actions, path, carry_family=True,
                                           family_weight=.75), torch.tensor([.75, 0.]))
    assert [[w['child'] for w in scope] for scope in path['mother']['probe_family']] == [['a', 'b'], []]
    torch.testing.assert_close(si.evaluate(engine, state, source, actions, path, carry_family=True),
                               torch.zeros(2))
    assert 'probe_family' not in path['mother']


def test_single_issued_contact_keeps_distinct_follow_on_decisions(monkeypatch):
    from scripts.ib_local import selective_inheritance as si

    src = torch.zeros(1, 1)
    state = State(inherited=('fact',), inheritance=(('family:1', None), 0., ('fact',)))
    path = dict(value=torch.zeros(1), mother={})
    modes = torch.tensor([[1., 0.], [0., 1.]])
    siblings = [(dict(child=child), modes) for child in ('a', 'b')]
    monkeypatch.setattr(si, 'compose', lambda *args, **kw: path)
    monkeypatch.setattr(si, '_contact', lambda *args: (None, torch.eye(2)[None]))
    monkeypatch.setattr(si, '_family_decisions', lambda *args: siblings)
    engine = SimpleNamespace(shared_revision_learning_schema=13, relation_ridge=.1,
                             model=None, reward_label_valid=lambda **kw: None)
    assert si.evaluate(engine, state, src, src, path, carry_family=True, family_weight=1.) is None
    engine.shared_revision_learning_schema = 14
    gain = si.evaluate(engine, state, src, src, path, carry_family=True, family_weight=.75)
    torch.testing.assert_close(gain, torch.tensor([.75]))
    assert path['mother']['probe_family'] == [[dict(child='a'), dict(child='b')]]
    siblings.clear()
    assert not si.evaluate(engine, state, src, src, path, carry_family=True, family_weight=.75).any()
    assert 'probe_family' not in path['mother']


@dataclass
class State:
    inherited: tuple = ()
    inheritance: tuple | None = None


def test_counterevidence_reopens_only_this_scope_and_parent_version():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE unknown_bindings (id TEXT, payload TEXT, version INTEGER)')
    db.executemany('INSERT INTO unknown_bindings VALUES (?,?,?)', [
        ('parent', '{}', 4), ('child', '{"application":{"origin":"parent"}}', 1),
        ('other', '{"application":{"origin":"parent"}}', 1)])
    archive = SimpleNamespace(db=db, engine=SimpleNamespace(shared_revision_learning_schema=8))
    receipt = dict(unknown='child', parent=['parent', 4])
    assert not record(archive, receipt, 'action:1', -1.)['inherit']
    assert record(archive, receipt, 'action:1', 2.) is None
    from scripts.ib_local.shared_unknown_bindings import _row
    app = dict(origin='parent', version=4)
    child = read_scope(archive, State(), _row(archive, 'child')['payload'], ('fact',), app)
    assert not child.inherited and child.inheritance[-1] == ('fact',)
    assert read_scope(archive, State(), _row(archive, 'other')['payload'], ('fact',), app).inherited
    db.execute('UPDATE unknown_bindings SET version=5 WHERE id="parent"')
    assert record(archive, receipt, 'action:2', -1.) is None
    app['version'] = 5
    assert read_scope(archive, State(), _row(archive, 'child')['payload'], ('fact',), app).inherited


def test_mixed_batch_scores_one_complete_reply_from_the_issued_participant():
    from dataclasses import replace
    from scripts.ib_local.event_world_ledger import MembraneSpan, WorldEvent
    from scripts.ib_local.selective_inheritance import reply_span

    issue = dict(action_id='action:8', causal_use={'selective_inheritance': {'participant': 'manual'}})
    target = MembraneSpan('event:1', 'manual', 0, 5, 0, reply_to_action_ids=('action:8',))
    peer = MembraneSpan('event:2', 'history', 5, 10, 0, reply_to_action_ids=('action:8',))
    store = SimpleNamespace(events={'event:1': WorldEvent('event:1', 'manual', payload_bytes=b'hello')})
    assert reply_span(issue, SimpleNamespace(spans=[target, peer]), store) is target
    assert reply_span(issue, SimpleNamespace(spans=[peer, target]), store) is None
    assert reply_span(issue, SimpleNamespace(spans=[peer, target]), store, require_first=False) is target
    assert reply_span(issue, SimpleNamespace(spans=[peer, target, target]), store, require_first=False) is None
    for incomplete in (replace(target, byte_end=4), replace(target, original_offset=1),
                       replace(target, exposure_kind='revisit'), replace(target, reply_to_action_ids=('action:9',))):
        assert reply_span(issue, SimpleNamespace(spans=[incomplete, peer]), store) is None
    assert reply_span(issue, SimpleNamespace(spans=[target, target]), store) is None


def test_linked_observation_uses_frozen_encoder_and_likelihood(monkeypatch):
    from scripts.ib_local import selective_inheritance as module
    shared = dict(mean=torch.tensor([[1.]]), scale2=torch.ones(1, 1), df=4.)
    local = dict(shared, mean=-shared['mean'])
    receipt = dict(shared=shared, local=local, probability=torch.tensor([[.2, .8], [.9, .1]]),
                   weight=torch.ones(1, 1), bias=None)
    pending = dict(action_id='action:8', causal_use={module.KEY: receipt})
    span = SimpleNamespace(event_id='event:1', reply_to_action_ids=('action:8',))
    engine = SimpleNamespace(model=SimpleNamespace(_causal_archive='archive'))
    monkeypatch.setattr(module, 'record', lambda archive, cut, action, odds: (archive, action, odds))
    archive, action, odds = module.observe(engine, pending, span, torch.tensor([-1.]))
    assert (archive, action) == ('archive', 'action:8')
    torch.testing.assert_close(torch.tensor(odds).exp(), torch.tensor(.2/.9))


def test_verified_shared_response_reenters_predictor_and_local_veto_keeps_parent(monkeypatch):
    from scripts.ib_local import selective_inheritance as si, shared_unknown_bindings as bindings
    from scripts.ib_local.causal_relation_program import Evidence, Port

    def fact(eid, value):
        source = torch.tensor([[float(value)]])
        return Evidence(source, source, source, Port.MOTHER, True, fact_id=f'episode:{eid}')

    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE unknown_bindings (id TEXT, payload TEXT, version INTEGER)')
    db.execute('CREATE TABLE episodes (id INTEGER PRIMARY KEY)')
    db.execute('INSERT INTO episodes VALUES (3)')
    db.executemany('INSERT INTO unknown_bindings VALUES (?,?,?)', [
        ('parent', '{"participant_id":"book"}', 4),
        ('issuer', '{"application":{"origin":"parent"}}', 1),
        ('child', '{"application":{"origin":"parent"}}', 1),
        ('sibling', '{"application":{"origin":"parent"}}', 1)])
    archive = SimpleNamespace(db=db)
    engine = SimpleNamespace(model=SimpleNamespace(_causal_archive=archive), shared_revision_learning_schema=9)
    archive.engine = engine
    parent_facts = (fact(1, 1), fact(2, 2))
    correction = fact(3, 3)
    monkeypatch.setattr(bindings, '_evidence', lambda archive, eid: (correction,))
    pending = dict(action_id='action:3', causal_use={si.KEY: dict(
        unknown='issuer', parent=['parent', 4], common_witnesses=['episode:1', 'episode:2']),
        'finite': dict(facts=parent_facts, state=SimpleNamespace(constraints=(fact(4, 4),)))})
    span = SimpleNamespace(event_id='event:3', producer_id='book')
    settlement = dict(unknown='issuer', finite_U=dict(verified=True, evidence_admitted=True,
        observed_episode=3, supports=['episode:3', 'episode:4']), comparisons=[
            dict(query='episode:1', contribution=.1), dict(query='episode:2', contribution=.2)])
    supports = settlement['finite_U']['supports']
    settlement['finite_U']['supports'] = ['episode:3']
    assert si.publish_common_support(engine, pending, span, settlement, dict(log_likelihood_ratio=1.)) is None
    settlement['finite_U']['supports'] = supports
    settled = si.publish_common_support(engine, pending, span, settlement, dict(log_likelihood_ratio=1.))
    assert settled['episode'] == 3 and settled['witnesses'] == ['episode:1', 'episode:2']

    @dataclass
    class Bound(State):
        binding: object = None
        constraints: tuple = ()
        extra: tuple = ()
        valid: tuple = (False,) * 4

    def read(child, version=4):
        return read_scope(archive, Bound(), bindings._row(archive, child)['payload'], parent_facts,
                          dict(origin='parent', version=version),
                          parent_payload=bindings._row(archive, 'parent')['payload'])

    received = read('child')
    assert [f.fact_id for f in received.inherited] == ['episode:1', 'episode:2', 'episode:3']
    assert si._modes(received)[1].inherited == parent_facts
    veto = dict(unknown='child', parent=['parent', 4], correction_episode=3)
    assert not record(archive, veto, 'action:4', -1.)['inherit']
    assert record(archive, veto, 'action:4', 2.) is None
    assert read('child').inherited == parent_facts
    assert [f.fact_id for f in read('sibling').inherited] == ['episode:1', 'episode:2', 'episode:3']
    assert read('sibling', version=5).inherited == parent_facts
    engine.shared_revision_learning_schema = 8
    assert read('sibling').inherited == parent_facts

    engine.shared_revision_learning_schema = 10
    db.execute('UPDATE unknown_bindings SET payload=? WHERE id=?', ('{"participant_id":"book"}', 'parent'))
    next_receipt = pending['causal_use'][si.KEY]
    next_receipt.pop('common_witnesses')
    next_receipt['probe_family'] = [dict(child=child, version=1, query=f'episode:{eid}')
                                   for eid, child in enumerate(('child', 'sibling', 'unrelated'), 1)]
    monkeypatch.setattr(si, '_validated_family', lambda *a: [dict(w, gain=g) for w, g in
                        zip(next_receipt['probe_family'], (.1, .2, -.1))])
    scope = si.publish_common_support(engine, pending, span, settlement, dict(log_likelihood_ratio=1.))
    assert scope['scopes'] == ['child', 'sibling']
    db.execute('INSERT INTO unknown_bindings VALUES (?,?,?)', ('unrelated', '{}', 1))
    scoped_state = Bound(binding=SimpleNamespace(identity='unrelated'))
    assert read_scope(archive, scoped_state, {}, parent_facts,
                      dict(origin='parent', version=4),
                      parent_payload=bindings._row(archive, 'parent')['payload']).inherited == parent_facts


def test_native_recipe_keeps_participant_identity_without_changing_saved_width():
    from scripts.ib_local.causal_relation_program import Port, Variable
    from scripts.ib_local.native_amortized_decision import _binding_features, _hash_features
    identity = 'unknown:participant'
    for i, port in enumerate((Port.MOTHER, Port.ACTION, Port.CONDITION)):
        tag = [0.]*4
        tag[i] = 1.
        assert _binding_features(Variable(identity, port)) == tag+_hash_features(identity)
    participant = _binding_features(Variable(identity, Port.PARTICIPANT))
    assert participant == [0., 0., 0., 1.]+_hash_features(identity)
    assert participant != _binding_features(None)


def test_actor_restore_uses_saved_names_not_constructor_order():
    from scripts.ib_local.run_navigation_residual_wood import actor_parameter_names, restore_actor_parameters
    model = torch.nn.Module()
    model.body = torch.nn.Linear(2, 2, bias=False)
    model.head = torch.nn.Linear(2, 2, bias=False)
    engine = SimpleNamespace(model=model, params=[model.body.weight], head_mask=[False])
    state = dict(config={'shared_relation_basis': {'schema': 2}}, model={
        'head.weight': model.head.weight, 'body.weight': model.body.weight})
    restore_actor_parameters(engine, state)
    assert actor_parameter_names(engine) == ('head.weight', 'body.weight')
    assert engine.head_mask == [True, False]
    state['actor_parameter_names'] = ('body.weight', 'head.weight')
    restore_actor_parameters(engine, state)
    assert actor_parameter_names(engine) == state['actor_parameter_names']


def test_changes_choice_requires_finite_strict_winner_flip():
    from scripts.ib_local.selective_inheritance import _changes_choice

    assert _changes_choice(torch.tensor([[2.0, 1.0, 0.5], [0.5, 2.0, 1.0]]))
    assert not _changes_choice(torch.tensor([[2.0, 1.0], [3.0, 1.0]]))
    assert not _changes_choice(torch.tensor([[1.0, 1.0], [0.0, 2.0]]))
    assert not _changes_choice(torch.tensor([[float('nan'), 1.0], [0.0, 2.0]]))
    assert not _changes_choice(None)


def test_goal_values_and_transported_actions_build_deduplicated_menu(monkeypatch):
    from scripts.ib_local import selective_inheritance as si
    from scripts.ib_local.causal_relation_program import Evidence, Port, transported_actions

    s = torch.tensor([[1.0, 0.0]])
    a = torch.tensor([[0.0, 1.0]])
    old_same = Evidence(torch.tensor([[2.0, 0.0]]), torch.tensor([[1.0, 1.0]]), s, Port.MOTHER, True, fact_id='e1')
    old_new = Evidence(torch.tensor([[3.0, 1.0]]), torch.tensor([[2.0, 3.0]]), s, Port.MOTHER, True, fact_id='e2')
    torch.testing.assert_close(transported_actions(s, old_new.source, old_new.action), torch.tensor([[0.0, 2.0]]))

    fact = Evidence(s, a, s, Port.MOTHER, True, fact_id='e0')
    goal = Evidence(s, a, torch.tensor([[5.0, -1.0]]), Port.MOTHER, True, fact_id='episode:9')
    captured = []

    def fake_infer(model, mode, *, open_role, condition, action, candidates, observed, ridge):
        assert open_role == Port.ACTION
        captured.append((mode.inherited, candidates.clone(), observed.clone()))
        base = torch.arange(len(candidates), dtype=candidates.dtype)
        return dict(scores=base if mode.inherited else -base)

    monkeypatch.setattr(si, 'infer_role', fake_infer)
    engine = SimpleNamespace(
        binding_proposal_budget=3,
        model=SimpleNamespace(encoder=lambda x: x * 2.0),
    )
    @dataclass
    class GoalState:
        inherited: tuple = ()
        inheritance: tuple | None = None
        constraints: tuple = ()

    st = GoalState(inherited=(old_same, old_new), inheritance=(('p', 1), 0.5, (old_same, old_new)),
                   constraints=())
    vals = si._goal_values(engine, st, fact, goal, 0.1)
    assert vals.shape == (2, 3)
    assert len(captured) == 2
    expected_menu = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    torch.testing.assert_close(captured[0][1], expected_menu)
    torch.testing.assert_close(captured[0][2], torch.tensor([[10.0, -2.0]]))
    torch.testing.assert_close(vals, torch.tensor([[0.0, 10.0, 20.0], [-0.0, -10.0, -20.0]]))

    deg_fact = Evidence(s, s, s, Port.MOTHER, True, fact_id='e_deg')
    deg_st = GoalState(inherited=(), inheritance=(('p', 1), 0.5, ()), constraints=())
    assert si._goal_values(engine, deg_st, deg_fact, goal, 0.1) is None


def test_schema11_family_decisions_and_goal_lock(monkeypatch):
    import json
    from scripts.ib_local import selective_inheritance as si, shared_unknown_bindings as bindings
    from scripts.ib_local.causal_relation_program import Evidence, Port

    @dataclass
    class FamilyState:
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
    db.execute('CREATE TABLE unknown_bindings (id TEXT, payload TEXT, version INTEGER, touched INTEGER)')
    s1 = [1.0, 0.0]
    s2 = [0.0, 1.0]
    s3 = [1.0, 1.0]
    s4 = [-1.0, 0.0]
    t_a = [2.0, 0.0]
    t_b = [0.0, 2.0]
    t_bad = [9.0, 9.0]

    def row_payload(role, goal_id, target):
        p = dict(role=role, participant_id='mother', application=dict(origin='parent', version=1))
        if goal_id is not None:
            p['application']['goal'] = goal_id
        p['target'] = target
        return json.dumps(p)

    db.executemany('INSERT INTO unknown_bindings VALUES (?,?,?,?)', [
        ('issuer', row_payload('mother', None, None), 1, 100),
        ('good_a', row_payload('action', 'episode:101', t_a), 1, 90),
        ('good_b', row_payload('action', 'episode:102', t_b), 1, 80),
        ('dup_goal', row_payload('action', 'episode:102', t_b), 1, 70),
        ('bad_target', row_payload('action', 'episode:103', t_bad), 1, 60),
        ('non_action', row_payload('mother', 'episode:104', t_a), 1, 50),
    ])
    archive = SimpleNamespace(db=db)
    engine = SimpleNamespace(
        shared_revision_learning_schema=11,
        binding_proposal_budget=8,
        model=SimpleNamespace(_causal_archive=archive),
    )
    archive.engine = engine

    goals = {
        101: Evidence(torch.tensor([s1]), torch.tensor([s2]), torch.tensor([t_a]), Port.MOTHER, True, encoded=False, fact_id='episode:101'),
        102: Evidence(torch.tensor([s2]), torch.tensor([s1]), torch.tensor([t_b]), Port.MOTHER, True, encoded=False, fact_id='episode:102'),
        103: Evidence(torch.tensor([s3]), torch.tensor([s1]), torch.tensor([t_a]), Port.MOTHER, True, encoded=False, fact_id='episode:103'),
    }
    supports = {
        'good_a': (Evidence(torch.tensor([s1]), torch.tensor([s2]), torch.tensor([t_a]), Port.MOTHER, True, stamp=1, fact_id='episode:1'),),
        'good_b': (Evidence(torch.tensor([s2]), torch.tensor([s1]), torch.tensor([t_b]), Port.MOTHER, True, stamp=2, fact_id='episode:2'),),
        'dup_goal': (Evidence(torch.tensor([s3]), torch.tensor([s2]), torch.tensor([t_b]), Port.MOTHER, True, stamp=3, fact_id='episode:3'),),
        'bad_target': (Evidence(torch.tensor([s4]), torch.tensor([s2]), torch.tensor([t_a]), Port.MOTHER, True, stamp=4, fact_id='episode:4'),),
    }

    monkeypatch.setattr(bindings, '_supports', lambda arch, cid: supports[cid])
    monkeypatch.setattr(bindings, '_evidence', lambda arch, eid: (goals[eid],))

    parent_ev = Evidence(torch.tensor([s1]), torch.tensor([s1]), torch.tensor([t_a]), Port.MOTHER, True, stamp=0, fact_id='episode:0')

    def fake_with_constraints(arch, base, row):
        pl = row['payload']
        target = None if pl.get('target') is None else torch.tensor([pl['target']])
        return FamilyState(
            identity=row['identity'],
            binding=SimpleNamespace(identity=row['identity']),
            inheritance=(('parent', 1), 0.5, (parent_ev,)),
            inherited=(parent_ev,),
            constraints=supports[row['identity']],
            extra=(),
            valid=(False,) * 4,
            binding_premises=dict(application=pl.get('application'), target=target, participant_id='mother'),
        )

    monkeypatch.setattr(bindings, '_with_constraints', fake_with_constraints)
    monkeypatch.setattr(si, '_goal_values', lambda eng, st, f, g, r: torch.tensor([[2.0, 0.0], [0.0, 2.0]]))

    issuer_state = FamilyState(
        binding=SimpleNamespace(identity='issuer'),
        inheritance=(('parent', 1), 0.5, (parent_ev,)),
        binding_premises=dict(participant_id='mother'),
        extra=(),
    )
    selected = list(si._family_decisions(engine, issuer_state, dict(issuer_source=torch.tensor([[9.0, 9.0]]), ridge=0.1, reward_valid=None)))
    assert [(w['child'], w['goal']) for w, _ in selected] == [('good_a', 'episode:101'), ('good_b', 'episode:102')]

    from scripts.ib_local import finite_use_value as fuv
    monkeypatch.setattr(fuv, 'score_scope', lambda eng, st, facts: torch.tensor([1.0 if len(st.inherited) > 1 else 0.5]))
    db.execute('UPDATE unknown_bindings SET payload=? WHERE id=?', (row_payload('action', 'episode:999', t_b), 'good_b'))
    family = [w for w, _ in selected]
    verdicts = si._validated_family(engine, issuer_state, family, 102)
    assert [v['child'] for v in verdicts] == ['good_a'] and verdicts[0]['gain'] == 0.5


def test_schema14_condition_role_and_cross_participant_family_probe(monkeypatch):
    import json
    from scripts.ib_local import selective_inheritance as si, shared_unknown_bindings as bindings
    from scripts.ib_local.causal_relation_program import Evidence, Port

    @dataclass
    class S14State:
        identity: int = 4729
        generation: int = 1
        version: int = 1
        index: int = 0
        slots: torch.Tensor = field(default_factory=lambda: torch.zeros(4, dtype=torch.long))
        stamps: torch.Tensor = field(default_factory=lambda: torch.zeros(4, dtype=torch.long))
        valid: torch.Tensor = field(default_factory=lambda: torch.zeros(4, dtype=torch.bool))
        binding: object = None
        inheritance: tuple | None = None
        inherited: tuple = ()
        constraints: tuple = ()
        extra: tuple = ()
        binding_premises: dict | None = None
        organization: object = None
        variable_uses: tuple = ()
        evidence_bound: bool = True
        retention_use: object = None
        admission_contract: dict | None = None

    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE relations (id INTEGER PRIMARY KEY, touched INTEGER)')
    db.execute('CREATE TABLE relation_program (relation_id INTEGER PRIMARY KEY, payload TEXT)')
    db.execute('CREATE TABLE unknown_bindings (id TEXT, signature TEXT, payload TEXT, version INTEGER, touched INTEGER)')
    db.execute('CREATE TABLE unknown_evidence (unknown_id TEXT, ordinal INTEGER, episode_id INTEGER)')
    db.execute('CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)')
    db.execute('CREATE TABLE episodes (id INTEGER PRIMARY KEY)')
    db.execute('INSERT INTO episodes VALUES (20)')
    db.executemany('INSERT INTO relations VALUES (?, ?)', [(4465, 100), (4729, 120)])
    db.executemany('INSERT INTO relation_program VALUES (?, ?)', [
        (4465, json.dumps({'family': 4465})),
        (4729, json.dumps({'family': 4465})),
    ])

    s1 = [1.0, 0.0]
    s2 = [0.0, 1.0]
    s3 = [1.0, 1.0]
    t1 = [2.0, 0.0]
    t2 = [0.0, 2.0]

    def pl(role, pid, tpr, anchor, target):
        return json.dumps(dict(role=role, participant_id=pid, transfer_prior_relation=tpr,
                               anchor=anchor, source=s2, action=s1, target=target))

    db.executemany('INSERT INTO unknown_bindings VALUES (?,?,?,?,?)', [
        ('unknown:6837', 'sig6837', pl('condition', 'mother', 4729, 'episode:11', t1), 5, 200),
        ('sib_cond', 'sig_c', pl('condition', 'book', 4465, 'episode:12', t1), 2, 190),
        ('sib_act', 'sig_a', pl('action', 'mother', 4465, 'episode:13', t2), 2, 180),
        ('sib_open', 'sig_o', pl('condition', 'open', 4465, 'episode:12', t1), 1, 170),
    ])
    db.executemany('INSERT INTO unknown_evidence VALUES (?,?,?)', [
        ('unknown:6837', 0, 1), ('sib_cond', 0, 2), ('sib_act', 0, 3), ('sib_open', 0, 4),
    ])

    archive = SimpleNamespace(db=db, _unknown_evidence_cache={}, _episode_payload_cache={},
                              _retention_cache={}, _law_family_cache={})
    mem = SimpleNamespace(source=torch.zeros(4, 2), action=torch.zeros(4, 2),
                          mother_next=torch.zeros(4, 2), occupied=torch.zeros(4, dtype=torch.bool),
                          last_write=torch.zeros(4, dtype=torch.long))
    model = SimpleNamespace(
        encoder=lambda t: t,
        memory=mem,
        _causal_archive=archive,
        joint_relation_update_revision=4,
        joint_relation_update_schema=None,
        _shared_revision_learning_schema=14,
    )
    engine = SimpleNamespace(
        shared_revision_learning_schema=14,
        question_chain_schema=2,
        binding_proposal_budget=4,
        relation_ridge=0.1,
        gamma=0.9,
        _current_target_participant='mother',
        _active_concern=dict(unknown_id='unknown:6837'),
        reward_label_valid=lambda **kw: None,
        model=model,
    )
    archive.engine = engine

    parent_ev = Evidence(torch.tensor([s1]), torch.tensor([s1]), torch.tensor([t1]), Port.MOTHER, True, stamp=0, fact_id='episode:0')
    goals = {
        11: Evidence(torch.tensor([s1]), torch.tensor([s2]), torch.tensor([t1]), Port.MOTHER, True, encoded=False, fact_id='episode:11'),
        12: Evidence(torch.tensor([s2]), torch.tensor([s2]), torch.tensor([t1]), Port.MOTHER, True, encoded=False, fact_id='episode:12'),
        13: Evidence(torch.tensor([s2]), torch.tensor([s1]), torch.tensor([t2]), Port.MOTHER, True, encoded=False, fact_id='episode:13'),
        20: Evidence(torch.tensor([s1]), torch.tensor([s2]), torch.tensor([t2]), Port.MOTHER, True, encoded=False, fact_id='episode:20'),
    }
    supports = {
        'unknown:6837': (Evidence(torch.tensor([s1]), torch.tensor([s2]), torch.tensor([t1]), Port.MOTHER, True, stamp=1, fact_id='episode:1'),),
        'sib_cond': (Evidence(torch.tensor([s3]), torch.tensor([s3]), torch.tensor([t1]), Port.MOTHER, True, stamp=2, fact_id='episode:2'),),
        'sib_act': (Evidence(torch.tensor([s2]), torch.tensor([s1]), torch.tensor([t2]), Port.MOTHER, True, stamp=3, fact_id='episode:3'),),
    }

    monkeypatch.setattr(bindings, '_supports', lambda arch, cid: supports[cid])
    monkeypatch.setattr(bindings, '_evidence', lambda arch, eid: (goals[eid],))

    def fake_with_constraints(arch, base, row):
        p = row['payload']
        target = None if p.get('target') is None else torch.tensor([p['target']])
        return S14State(
            binding=bindings.Variable(row['identity'], Port(p['role'])),
            inheritance=(('family:4465', None), 0.5, (parent_ev,)),
            inherited=(parent_ev,),
            constraints=supports.get(row['identity'], ()),
            binding_premises=dict(role=Port(p['role']), source=torch.tensor([s1]), action=torch.tensor([s2]),
                                  target=target, anchor=p.get('anchor'), participant_id=p.get('participant_id'),
                                  transfer_prior_relation=p.get('transfer_prior_relation')),
        )

    monkeypatch.setattr(bindings, '_with_constraints', fake_with_constraints)
    monkeypatch.setattr(bindings, '_inherit_parent', lambda arch, st, p: fake_with_constraints(arch, st, dict(
        identity=st.binding.identity, payload=p)))
    monkeypatch.setattr(si, '_condition_values', lambda eng, st, f, g, r: torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
    monkeypatch.setattr(si, '_goal_values', lambda eng, st, f, g, r: torch.tensor([[2.0, 0.0], [0.0, 2.0]]))

    issuer_st = S14State(
        identity=4729,
        binding=bindings.Variable('unknown:6837', Port.CONDITION),
        inheritance=(('family:4465', None), 0.5, (parent_ev,)),
        inherited=(parent_ev,),
        constraints=supports['unknown:6837'],
        binding_premises=dict(participant_id='mother', transfer_prior_relation=4729),
    )

    decisions = list(si._family_decisions(engine, issuer_st, dict(issuer_source=torch.tensor([[9.0, 9.0]]), ridge=0.1, reward_valid=None)))
    assert [w['child'] for w, _ in decisions] == ['sib_act', 'sib_cond']
    assert 'sib_open' not in [w['child'] for w, _ in decisions]

    # Verify publish_common_support validates and stores both mother & book participants (excluding open)
    from scripts.ib_local import finite_use_value as fuv
    monkeypatch.setattr(fuv, 'score_scope', lambda eng, st, facts: torch.tensor([1.0 if len(st.inherited) > 1 else 0.5]))
    pending = dict(
        action_id='action:20',
        causal_use={
            si.KEY: dict(
                unknown='unknown:6837', parent=['family:4465', None], participant='mother',
                probe_family=[w for w, _ in decisions],
            ),
            'finite': dict(facts=(parent_ev,), state=issuer_st),
        },
    )
    span = SimpleNamespace(event_id='event:20', producer_id='mother')
    settlement = dict(
        unknown='unknown:6837',
        finite_U=dict(verified=True, evidence_admitted=True, observed_episode=20, supports=['episode:1', 'episode:20']),
        comparisons=[],
    )
    pub = si.publish_common_support(engine, pending, span, settlement, dict(log_likelihood_ratio=1.0))
    assert pub is not None and set(pub['participants']) == {'mother', 'book'}
    assert si._get_family_common(archive, 4465, 'mother')['scopes'] == ['sib_act']
    assert si._get_family_common(archive, 4465, 'book')['scopes'] == ['sib_cond']
    assert si._get_family_common(archive, 4465, 'open') is None

    # Verify candidates() under schema=14 scores CONDITION-role probe_value and emits family_probe carrying transfer_prior_relation
    from scripts.ib_local import relation_retention_use as rru
    monkeypatch.setattr(rru, 'load', lambda m, ident: None)
    monkeypatch.setattr(rru, 'with_prior', lambda m, u, p, ids: None)
    monkeypatch.setattr(bindings, 'real_evidence', lambda *a: torch.empty(0, dtype=torch.long))
    monkeypatch.setattr(bindings, 'infer_role', lambda m, st, **kw: (
        dict(mean=torch.tensor([t1])) if kw.get('open_role') == Port.MOTHER
        else dict(scores=torch.zeros(len(kw['candidates'])), log_weights=torch.zeros(len(kw['candidates'])).log_softmax(0))))
    monkeypatch.setattr(si, 'question_probe_values', lambda eng, st, src, menu: torch.tensor([0.05] * len(menu)))

    base_st = S14State(identity=4729)
    cands = bindings.candidates(engine, base_st, torch.tensor([s1]), torch.tensor([s2]),
                                torch.tensor([t1]), 'episode:11', retained_packet=None)
    fp = [p for p in cands if p['recall_source'] == 'family_probe']
    assert any(p['role'] == Port.CONDITION and float(p.get('probe_value', 0.0)) > 0.0 for p in cands)
    assert fp and fp[0]['payload']['transfer_prior_relation'] == 4729


def test_schema20_recipient_family_use_adds_family_contact_value_to_addressed_participant(monkeypatch):
    from scripts.ib_local import event_world_runtime as ewr
    from scripts.ib_local import selective_inheritance as si

    source = torch.tensor([[1.0, 0.0]])
    raw = torch.tensor([[0.5, 0.5]])
    state = SimpleNamespace(
        inheritance=(('family:4465', None), 0.5, ()),
        binding_premises={'participant_id': 'book'},
    )
    gp = SimpleNamespace(
        recipient_keys=lambda recs: torch.ones((max(1, len(recs)), 2)) if recs else torch.zeros((0, 2)),
        recipient_action=lambda r, keys, ref=None: r + 0.1 * keys.sum(0, keepdim=True) + (0.0 if ref is None else 0.05 * ref),
    )
    engine = SimpleNamespace(
        shared_revision_learning_schema=20,
        model=SimpleNamespace(gaze_pointer=gp),
    )

    monkeypatch.setattr(ewr, '_use_context', lambda eng: (state, (), source, raw))
    monkeypatch.setattr(ewr, '_condition_use_values', lambda eng, ctx, acts: acts.new_full((len(acts),), 1.0))
    monkeypatch.setattr(si, 'prepare_family_contact', lambda eng, st, src: (lambda acts: acts.new_full((len(acts),), 0.25)))

    fn20 = ewr.joint_condition_use(engine)
    ref_keys = {'reference:e1': torch.tensor([[1.0, 0.0]])}
    props, base = fn20((), ('book', 'mother', 'reference:e1'), ref_keys)
    assert abs(props[0] - 1.25) < 1e-5
    assert abs(props[1] - 1.0) < 1e-5
    assert abs(props[2] - 1.0) < 1e-5
    assert abs(base - 1.0) < 1e-5

    # schema=19 must not add family_contact bonus
    engine.shared_revision_learning_schema = 19
    fn19 = ewr.joint_condition_use(engine)
    props19, base19 = fn19((), ('book', 'mother', 'reference:e1'), ref_keys)
    assert all(abs(v - 1.0) < 1e-5 for v in props19) and abs(base19 - 1.0) < 1e-5
