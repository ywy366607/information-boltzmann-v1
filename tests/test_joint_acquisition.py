"""Joint condition/recipient policy contracts, not capability experiments."""
import copy
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from scripts.ib_local.gaze_pointer import GazeObjectPointer
from scripts.ib_local.event_participation import active_expression, event_participation


class Draws:
    def __init__(self, values): self.values=iter(values)
    def choice(self, count, p):
        value=next(self.values)
        assert value < count and np.isclose(p.sum(), 1.)
        return value


def test_prefix_condition_values_are_bounded_frozen_and_exactly_replayed():
    torch.manual_seed(291230)
    gp=GazeObjectPointer(8, d_gaze=4)
    values=dict(kind='out', h=torch.randn(8), u=torch.zeros(8), ctx=torch.zeros(4),
        keys=torch.eye(8)[:3], recency=torch.zeros(3,2), obj_states=None,
        unread_flags=torch.zeros(3), prior_vec=torch.zeros(3))
    calls=[]
    def conditional(prefix, proposals):
        calls.append((prefix,proposals))
        # A joint numerical contrast: changing the prefix changes the SAME
        # candidate's consequence. These are test tensors, not reward labels.
        return [float(i==0)*(1. if 2 in prefix else -.25) for i in proposals], 0.
    actual=gp._eval_sequential_logits(**values, max_picks=3, conditional_values=conditional,
        conditional_budget=3, rng=Draws([2,0,1]))
    assert [c[0] for c in calls]==[(),(2,),(2,0)]
    assert all(len(proposals)<=3 for _,proposals in calls)
    assert any(any(x!=0 for x in s['causal_offset']) for s in actual['steps_meta'])
    replay=gp._eval_sequential_logits(**values,steps_meta=actual['steps_meta'])
    assert abs(float(replay['path_logp'].detach())-actual['path_logp'])<1e-6
    replay['path_logp'].backward()
    assert gp.q_state.weight.grad is not None
    json.dumps(actual['steps_meta'])


def test_proposal_budget_never_removes_other_affordable_actions():
    gp=GazeObjectPointer(8,d_gaze=4)
    counts=[]
    def values(prefix, proposals):
        counts.append(len(proposals)); return [0.]*len(proposals),0.
    result=gp._eval_sequential_logits(kind='out',h=torch.zeros(8),u=torch.zeros(8),ctx=torch.zeros(4),
        keys=torch.eye(8)[:6],recency=torch.zeros(6,2),obj_states=None,
        unread_flags=torch.zeros(6),prior_vec=torch.zeros(6),max_picks=1,
        conditional_values=values,conditional_budget=2,rng=Draws([5]))
    assert counts==[2]
    assert result['chosen_indices']==[5]
    assert len(result['steps_meta'][0]['causal_offset'])==6
    assert len(result['step_probs'][0]['probs'])==6


def test_issued_prefix_use_changes_only_later_credit_and_survives_restore():
    gp = GazeObjectPointer(8, d_gaze=4)
    values = dict(kind='out', h=torch.randn(8), u=torch.zeros(8), ctx=torch.zeros(4),
                  keys=torch.eye(8)[:2], recency=torch.zeros(2, 2), obj_states=None,
                  unread_flags=torch.zeros(2), prior_vec=torch.zeros(2))
    received = .08

    def forecast(prefix, proposals):
        stop = received if prefix else 0.
        return [0.] * len(proposals), 0., stop

    actual = gp._eval_sequential_logits(**values, conditional_values=forecast,
        conditional_budget=2, max_picks=2, rng=Draws([0, 0]))
    did = gp._record_pending_decision(dict(values, sampled=True, steps_meta=actual['steps_meta']))
    frozen = gp._pending_ledger[did]
    assert any(key.startswith('prefix_eligibility_') for key in frozen)
    other = GazeObjectPointer(8, d_gaze=4)
    other.load_state_dict(gp.state_dict())
    other.load_dynamic_state(json.loads(json.dumps(gp.export_dynamic_state())))
    applied = {}
    other._step_accumulated_gradients = lambda gradients: applied.update(gradients)
    ids = [did]
    other.settle_trajectory_credit(ids, settlement_id='heard', measured_value=received,
                                   evidence_kind='unavailable')
    assert applied == {}
    other.settle_trajectory_credit(ids, settlement_id='heard', measured_value=received)

    first = gp._eval_sequential_logits(**values, steps_meta=actual['steps_meta'][:1])['path_logp']
    params = list(gp.parameters()) + list(gp._dual().parameters()) + list(gp._seq().parameters())
    for i, g in enumerate(torch.autograd.grad(first, params, allow_unused=True)):
        if g is not None:
            torch.testing.assert_close(applied[i], -received * g)
    applied.clear()
    other.settle_trajectory_credit(ids, settlement_id='later', measured_value=.02)
    for i in applied:
        torch.testing.assert_close(applied[i], -.02 * frozen[f'eligibility_{i}'])


def test_first_attention_after_restore_keeps_the_pending_expression_decision():
    from scripts.ib_local.event_world_runtime import carry_expressions

    original = GazeObjectPointer(8, d_gaze=4)
    original._max_pending_ledger = 2
    decision = original._record_pending_decision(dict(kind='out', sampled=False, settled=True))
    disposable = original._record_pending_decision(dict(kind='out', sampled=False, settled=True))
    restored = GazeObjectPointer(8, d_gaze=4)
    restored._max_pending_ledger = 2
    restored.load_dynamic_state(original.export_dynamic_state())
    action = SimpleNamespace(decision_id=decision)
    store = SimpleNamespace(actions={'action:1': action})
    engine = SimpleNamespace(world=SimpleNamespace(event_world_v21=SimpleNamespace(store=store)))
    event_participation(engine)['pending']['action:1'] = dict(action_id='action:1', settled=True)

    restored.select_attention_sequence(engine, [])
    assert decision in restored._pending_ledger
    assert disposable not in restored._pending_ledger

    carry_expressions(engine, [])
    restored.select_attention_sequence(engine, [])
    assert decision not in restored._pending_ledger


def test_same_finite_use_scorer_receives_joint_known_conditions_once_per_set(monkeypatch):
    from scripts.ib_local import event_world_runtime as runtime
    gp=GazeObjectPointer(8,d_gaze=4)
    gp.fingerprints={'mother':torch.eye(8)[0], 'book':torch.eye(8)[1]}
    with torch.no_grad(): gp.target_to_action.weight.copy_(torch.eye(8)*.03)
    engine=SimpleNamespace(model=SimpleNamespace(gaze_pointer=gp))
    raw=torch.ones(1,8)
    context=(None,(),raw,raw)
    monkeypatch.setattr(runtime,'_use_context',lambda e:context)
    scored=[]
    def score(e,ctx,actions):
        scored.append(actions.clone());return actions.square().sum(-1)
    monkeypatch.setattr(runtime,'_condition_use_values',score)
    f=runtime.joint_condition_use(engine)
    refs={'reference:heard':torch.eye(8)[2]}
    first,stop=f((),('mother','reference:heard'),refs)
    joint,joint_stop=f(('reference:heard',),('mother',),refs)
    assert joint_stop==first[1]
    assert joint[0]-joint_stop != first[0]-stop
    assert [len(t) for t in scored]==[3,1]
    again,again_stop=f(('mother',),('reference:heard',),refs)
    assert again==joint and again_stop==first[0]
    assert len(scored)==2


def test_actual_recipient_menu_uses_family_information_only_on_addressed_contact(monkeypatch):
    from scripts.ib_local import event_world_runtime as runtime, selective_inheritance as si
    from scripts.ib_local import finite_use_value, causal_use_value
    gp = GazeObjectPointer(8, d_gaze=4)
    gp.fingerprints = {'reader': torch.eye(8)[0], 'other': torch.eye(8)[1]}
    raw = torch.ones(1, 8)
    state = SimpleNamespace(inheritance=(('unknown:1', 1), 0., ('episode:1',)),
                            binding_premises={'participant_id': 'reader'})
    model = SimpleNamespace(gaze_pointer=gp)
    engine = SimpleNamespace(model=model, shared_revision_learning_schema=20, gamma=1.,
                             relation_ridge=.1, reward_label_valid=lambda **kw: None)
    refs = {'reference:old': torch.eye(8)[2]}
    monkeypatch.setattr(runtime, '_use_context', lambda e: (state, (), raw, raw))
    monkeypatch.setattr(runtime, '_condition_use_values', lambda e, c, a: a.new_zeros(len(a)))
    monkeypatch.setattr(causal_use_value, 'queries', lambda *args: [])
    monkeypatch.setattr(finite_use_value, 'response_calibration', lambda *args: {'weight': 1.})
    monkeypatch.setattr(si, '_modes', lambda st: (0, 1))
    monkeypatch.setattr(si, 'compose', lambda model, mode, s, a, **opts: {'mother': a})
    builds = []
    def family(e, st, opts):
        builds.append(1)
        return [(goal, torch.eye(2)) for goal in ('one', 'two')]
    monkeypatch.setattr(si, '_family_decisions', family)
    monkeypatch.setattr(si, '_contact', lambda m, a, b: (None, torch.eye(2).expand(len(a), -1, -1)))
    evaluate = runtime.joint_condition_use(engine)
    values, stop = evaluate((), ('other', 'reference:old'), refs)
    assert values == [0., 0.] and stop == 0. and builds == []
    values, stop = evaluate((), ('reader', 'other'), refs)
    assert values == [1., 0.] and stop == 0.
    values, stop = evaluate(('reader',), ('other', 'reference:old'), refs)
    assert values == [stop, stop] and stop == 1. and builds == [1]
    capture = {}
    issued = runtime.joint_condition_use(engine, capture=capture)
    values, stop, stop_return = issued(('reader',), ('other',), refs)
    assert values == [1.] and stop == 1. and stop_return == 0.
    capture.pop('retain')(('reader',), refs)
    torch.testing.assert_close(capture['action'], gp.recipient_action(raw, gp.recipient_keys(('reader',))))
    # The identical contact ceases to buy a changed decision as inheritance settles.
    state.inheritance = (state.inheritance[0], 100., state.inheritance[2])
    values, stop = runtime.joint_condition_use(engine)((), ('reader',), refs)
    assert values == [stop] and stop == 0.
    engine.shared_revision_learning_schema = 19
    state.inheritance = (state.inheritance[0], 0., state.inheritance[2])
    assert runtime.joint_condition_use(engine)((), ('reader',), refs) == ([0.], 0.)


def test_open_concern_values_each_attainable_contact_and_does_not_count_a_quote_as_contact(monkeypatch):
    from scripts.ib_local import event_world_runtime as runtime, selective_inheritance as si

    gp = GazeObjectPointer(8, d_gaze=4)
    gp.fingerprints = {'mother': torch.eye(8)[0], 'tool:calculator': torch.eye(8)[1]}
    with torch.no_grad():
        gp.target_to_action.weight.copy_(torch.eye(8) * .1)
    raw = torch.zeros(1, 8)
    state = SimpleNamespace(inheritance=None, binding_premises={})
    engine = SimpleNamespace(model=SimpleNamespace(gaze_pointer=gp), shared_revision_learning_schema=23)
    refs = {'reference:old': torch.eye(8)[2]}
    monkeypatch.setattr(runtime, '_use_context', lambda e: (state, (), raw, raw))
    monkeypatch.setattr(runtime, '_condition_use_values', lambda e, c, a: a.new_zeros(len(a)))
    monkeypatch.setattr(si, 'prepare_family_contact', lambda *a, **kw: lambda v: v[:, 0] + 2 * v[:, 1])

    evaluate = runtime.joint_condition_use(engine)
    (mother, tool, quote), stop = evaluate((), ('mother', 'tool:calculator', 'reference:old'), refs)
    assert tool > mother > 0 and quote == stop == 0
    (joint,), stop = evaluate(('mother',), ('tool:calculator',), refs)
    assert joint == tool and stop == mother

    state.binding_premises['participant_id'] = 'mother'
    evaluate = runtime.joint_condition_use(engine)
    (alone,), stop = evaluate((), ('tool:calculator',), refs)
    assert alone == stop == 0
    (carried,), stop = evaluate(('reference:old',), ('tool:calculator',), refs)
    assert carried > stop == 0


def test_world_contacts_carry_the_existing_concern_and_calculate_real_results(tmp_path):
    from scripts.ib_local import event_world_runtime as runtime
    from scripts.ib_local.event_world_ledger import AttentionPlan
    from scripts.ib_local.test_v21_event_driven_social_world import _make_v21_port
    from scripts.run_unified_mengli_life import calculate

    port, adapter, _, _ = _make_v21_port(tmp_path, scripted_replies=['Five plus eight is thirteen.'])
    port.register_tool('calculator', calculate)
    engine = SimpleNamespace(world=port, _shared_question_receipt=dict(identity='unknown:8', version=4))
    for oid in ('mother', 'tool:calculator'):
        engine._event_output_decision = dict(intended_recipients=(oid,), decision_id=oid, policy_version=0)
        runtime.transport_take(engine, b'8 + 5')
        action = adapter.store.actions[engine._event_dispatch_receipt['action_id']]
        assert (action.concern_id, action.concern_version) == ('unknown:8', 4)
    result = adapter.consume(AttentionPlan(selected_object_ids=('tool:calculator',)))
    assert b'8 + 5 = 13' in bytes(result.payload)
    assert calculate('4 / 3') == '4 / 3 = 4/3'
    assert calculate('7/0') == 'Division by zero is undefined.'


def test_address_reads_draft_outcomes_without_multiplying_equal_modes(monkeypatch):
    from scripts.ib_local import event_world_runtime as runtime, selective_inheritance as si

    gp = GazeObjectPointer(8, d_gaze=4)
    gp.fingerprints = {'mother': torch.eye(8)[0], 'tool:calculator': torch.eye(8)[1]}
    with torch.no_grad():
        gp.target_to_action.weight.copy_(torch.eye(8) * .1)
    raw = torch.zeros(1, 8)
    state = SimpleNamespace(inheritance=None, binding_premises={})
    engine = SimpleNamespace(model=SimpleNamespace(gaze_pointer=gp),
                             shared_revision_learning_schema=23, precision=lambda: 1.)
    monkeypatch.setattr(runtime, '_use_context', lambda e: (state, (), raw, raw))
    monkeypatch.setattr(runtime, '_condition_use_values', lambda e, c, a: a[:, 0] * a[:, 2] + a[:, 1] * a[:, 3])
    monkeypatch.setattr(si, 'prepare_family_contact', lambda *args, **kw: None)

    def frequencies(probs):
        evaluate = runtime.joint_condition_use(engine, drafts=(torch.eye(8)[2:4], probs.log()))
        return evaluate((), ('mother', 'tool:calculator'), {})

    (mother, tool), stop = frequencies(torch.tensor([.8, .2]))
    (other_mother, other_tool), other_stop = frequencies(torch.tensor([.2, .8]))
    assert mother > tool > stop
    assert other_tool > other_mother > other_stop
    capture, selected = {}, {}
    assess = runtime.joint_condition_use(engine, capture=capture, draft_selection=selected,
                                         drafts=(torch.eye(8)[2:4], torch.tensor([.5, .5]).log()))
    targets = ('mother', 'tool:calculator')
    target_values, _, _ = assess((), targets, {})
    for target, expected in zip(targets, target_values, strict=True):
        capture['retain']((target,), {})
        assert torch.logsumexp(selected['logits'], 0).item() == pytest.approx(expected)
        assert int(selected['logits'].argmax()) == targets.index(target)
    torch.testing.assert_close(
        runtime.marginal_contact_value(torch.tensor([[.4, .4]]), torch.tensor([.8, .2]).log(), 2.),
        torch.tensor([.4]))


def test_address_impression_does_not_issue_a_decision():
    gp = GazeObjectPointer(8, d_gaze=4)
    engine = SimpleNamespace(model=SimpleNamespace(), device='cpu')
    cue = {'object_id': 'mother', 'label': 'Mother', 'description': 'a conversation partner'}
    impression = gp.select_action_recipients(engine, [cue], impression_only=True, rng=Draws([]))
    assert 0. < float(impression['mean'].norm()) <= 1.
    assert not gp._pending_ledger


def test_distinct_object_contexts_replace_the_impression_at_the_native_encoder():
    from scripts.ib_local.event_world_runtime import outgoing_draft_contexts

    keys = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
    weights = torch.tensor([.7, .2, .1])
    encoder = torch.nn.Linear(2, 2)
    with torch.no_grad():
        encoder.weight.copy_(torch.eye(2))
        encoder.bias.fill_(.3)
    mean = weights @ keys
    known = torch.tensor([.3, 1.2])
    model = SimpleNamespace(encoder=encoder, _question_context=known+mean)
    engine = SimpleNamespace(model=model, joint_proposal_budget=4,
        _event_address_impression=dict(keys=keys, weights=weights, mean=mean,
                                       objects=('mother', 'book', None)))
    drafts = outgoing_draft_contexts(engine, budget=1)
    assert [draft['object'] for draft in drafts] == ['mother', 'book']
    torch.testing.assert_close(drafts[0]['context'], known+keys[0])
    torch.testing.assert_close(drafts[1]['context'], known+keys[1])
    torch.testing.assert_close(model._question_context, known+mean)
    encoder.weight.data.zero_()
    assert outgoing_draft_contexts(engine, budget=1) == []


def test_known_word_cache_is_scoped_to_action_time_speech_condition():
    from scripts.ib_local.known_utterance_runtime import deliver, remember
    from scripts.ib_local.variable_expression import proposal_context

    original = torch.tensor([1.])
    prospect = torch.tensor([2.])
    model = SimpleNamespace(_question_context=original)
    engine = SimpleNamespace(model=model, _utterance_payload_cache={},
                             decision=SimpleNamespace(state=torch.tensor([3.])))
    remember(engine, b'i', [np.zeros(256, np.float32)], torch.tensor([4.]))
    with proposal_context(model, {'context': prospect}):
        assert deliver(engine, b'i', {}) is None
        remember(engine, b'i', [np.zeros(256, np.float32)], torch.tensor([6.]))
    assert model._question_context is original
    assert len(engine._utterance_payload_cache) == 2


@pytest.mark.parametrize('shared_revision', [2,3,20])
def test_native_joint_choice_has_no_world_call_and_keeps_frozen_credit(tmp_path,monkeypatch,shared_revision):
    from test_shared_event_consequence import routed_body
    from scripts.ib_local.event_world_runtime import step as event_world_step
    from scripts.ib_local.event_world_runtime import prepare_recipients
    from scripts.ib_local.finite_use_value import configure_revision_learning
    engine,archive,_,adapter,transport=routed_body(tmp_path,monkeypatch)
    try:
        event_participation(engine)['phase']='express'
        event_world_step(engine, torch.randn(8,4))
        pending=copy.deepcopy(active_expression(engine))
        adapter.commit_external_message(producer_id='mother',text='Here is an actual reply.',
            reply_to_action_ids=(pending['action_id'],))
        event_participation(engine)['phase']='receive'
        event_world_step(engine, torch.randn(8,4))
        gp=engine.model.gaze_pointer
        monkeypatch.setattr(gp,'select_action_recipients',
            lambda *a,**kw:GazeObjectPointer.select_action_recipients(gp,*a,**kw))
        configure_revision_learning(engine,{},schema=shared_revision)
        calls=len(transport.calls)
        decision=prepare_recipients(engine)
        frozen=gp._pending_ledger[decision['decision_id']]
        assert abs(frozen['behavior_logp']-decision['path_logp'])<1e-6
        assert len(transport.calls)==calls
        assert any(k.startswith('eligibility_') for k in frozen)
        assert callable(gp.settle_trajectory_credit)
        json.dumps(decision)
        saved=json.loads(json.dumps(gp.export_dynamic_state()))
        other=GazeObjectPointer(gp.d_model,d_gaze=gp.d_gaze)
        other.load_state_dict(copy.deepcopy(gp.state_dict()))
        other.load_dynamic_state(saved)
        result=gp.settle_decision_credit(decision['decision_id'],settlement_id='actual-interface-return',
            measured_value=.02)
        restored=other.settle_decision_credit(decision['decision_id'],settlement_id='actual-interface-return',
            measured_value=.02)
        assert result==restored and result['applied']
        for key,value in gp.state_dict().items():
            torch.testing.assert_close(value,other.state_dict()[key],rtol=0,atol=0)
        assert gp.settle_decision_credit(decision['decision_id'],settlement_id='actual-interface-return',
            measured_value=.02)['application_status']=='duplicate_skipped'
    finally:
        archive.close()


def test_acquisition_includes_original_future_and_keeps_zero_current_when_no_old_queries(tmp_path,monkeypatch):
    from test_joint_relation_update import body
    from scripts.ib_local.causal_use_value import configure
    from scripts.ib_local.finite_use_value import configure_revision_learning
    from scripts.ib_local import event_world_runtime as runtime
    import scripts.ib_local.finite_use_value as finite
    engine,archive=body(tmp_path,revision=4)
    try:
        configure(engine,'C2')
        configure_revision_learning(engine,{},schema=3)
        engine.autonomous_event_clock=0
        engine.step(torch.randn(8,4))
        state=engine._program_question_state
        source=engine._read_source().reshape(1,-1)
        context=(state,[],source,source)
        seen=[]
        def use(e,st,sources,actions,d,facts,**kw):
            seen.append(kw)
            zero=actions.new_zeros(len(actions))
            return (zero,zero+2.) if kw.get('return_future') else zero
        monkeypatch.setattr(finite,'expected',use)
        result=runtime._condition_use_values(engine,context,source.repeat(2,1))
        torch.testing.assert_close(result,result.new_full((2,),2.*engine.gamma))
        assert seen==[dict(return_future=True)]
        configure_revision_learning(engine,{},schema=2)
        old=runtime._condition_use_values(engine,context,source.repeat(2,1))
        torch.testing.assert_close(old,torch.zeros_like(old))
        assert seen[-1]=={}
    finally:
        archive.close()


def test_same_U_reuses_hypotheses_for_current_and_future_without_body_or_world_updates(tmp_path,monkeypatch):
    from test_joint_relation_update import body
    from scripts.ib_local.causal_use_value import configure,queries
    from scripts.ib_local.finite_use_value import configure_revision_learning
    import scripts.ib_local.finite_use_value as finite
    from scripts.ib_local.causal_relation_program import mechanism,revise,compose,Port,response_hypotheses
    from scripts.ib_local.shared_unknown_bindings import _row,_with_constraints
    from test_joint_world_cycle import assert_same_saved_values
    engine,archive=body(tmp_path,revision=4)
    try:
        configure(engine,'C2');configure_revision_learning(engine,{},schema=3)
        for i in range(2):
            engine.autonomous_event_clock=i
            engine.step(torch.randn(8,4))
        state=_with_constraints(archive,engine._program_question_state,
                               _row(archive,engine._program_question_state.binding.identity))
        facts=queries(engine,state)
        assert facts
        source=engine._read_source().reshape(1,-1)
        actions=source.repeat(2,1)
        actions[1]+= .1
        sources=source.expand_as(actions)
        before=copy.deepcopy(engine.model.state_dict())
        changes=archive.db.total_changes
        with torch.no_grad():
            d=mechanism(engine.model,state,sources,actions,ridge=engine.relation_ridge)
            old=finite.expected(engine,state,sources,actions,d,facts)
            _,hypotheses,_=response_hypotheses(engine.model,d)
        calls=[]
        original=finite.revise
        def counted(*args,**kw):
            calls.append(1);return original(*args,**kw)
        monkeypatch.setattr(finite,'revise',counted)
        monkeypatch.setattr(engine.model,'predict_observed',lambda *a,**kw: (_ for _ in ()).throw(
            AssertionError('extra backbone execution')))
        current,future=finite.expected(engine,state,sources,actions,d,facts,return_future=True)
        torch.testing.assert_close(current,old,rtol=3e-5,atol=4e-6)
        assert len(calls)==len(actions)*hypotheses.shape[1]
        assert torch.isfinite(future).all()
        # The reference is the ORIGINAL post-U shared port composition. Its
        # predictions are hypothetical and cannot be committed as observations.
        manual=[]
        with torch.no_grad():
            for b in range(len(actions)):
                values=[]
                for h in range(hypotheses.shape[1]):
                    from scripts.ib_local.causal_relation_program import Evidence
                    y=hypotheses[b:b+1,h]
                    updated=revise(state,Evidence(sources[b:b+1],actions[b:b+1],y,Port.MOTHER,
                        observed=False,encoded=True),model=engine.model)
                    known=updated.program_weights is not None
                    path=compose(engine.model,updated,sources[b:b+1],actions[b:b+1],
                        ridge=engine.relation_ridge,reward_valid=engine.reward_label_valid(),
                        mother=y if known else None,skip_mother=known)
                    values.append(path['value'][0])
                manual.append(torch.stack(values).mean())
        torch.testing.assert_close(future,torch.stack(manual))
        empty_current,empty_future=finite.expected(engine,state,sources,actions,d,[],return_future=True)
        torch.testing.assert_close(empty_current,torch.zeros_like(empty_current),rtol=0,atol=0)
        torch.testing.assert_close(empty_future,future)
        assert archive.db.total_changes==changes
        assert_same_saved_values(engine.model.state_dict(),before)
    finally:
        archive.close()


def test_absent_queries_and_absent_compatible_future_do_no_hypothesis_work(tmp_path,monkeypatch):
    from test_joint_relation_update import body
    from scripts.ib_local.causal_use_value import configure
    import scripts.ib_local.finite_use_value as finite
    from scripts.ib_local.navigation_internal_rollout import continuation_evidence_mask
    engine,archive=body(tmp_path,revision=4)
    try:
        configure(engine,'C2')
        state=engine.model.causal_relations.state(0)
        weight=engine.model.encoder.weight
        source=weight.new_zeros(1,weight.shape[1])
        valid=engine.reward_label_valid()
        assert not bool(continuation_evidence_mask(engine.model,valid).any())
        monkeypatch.setattr(finite,'response_hypotheses',lambda *a,**kw:pytest.fail('unnecessary response hypotheses'))
        current,future=finite.expected(engine,state,source,source,{},[],return_future=True)
        torch.testing.assert_close(current,torch.zeros_like(current),rtol=0,atol=0)
        torch.testing.assert_close(future,torch.zeros_like(future),rtol=0,atol=0)
    finally:
        archive.close()


def test_explicit_later_use_excludes_unrelated_returns_and_pays_baseline_once():
    gp=GazeObjectPointer(8,d_gaze=4)
    values=dict(kind='out',h=torch.randn(8),u=torch.zeros(8),ctx=torch.zeros(4),
        keys=torch.eye(8)[:2],recency=torch.zeros(2,2),obj_states=None,
        unread_flags=torch.zeros(2),prior_vec=torch.zeros(2))
    actual=gp._eval_sequential_logits(**values,max_picks=1,rng=Draws([0]))
    def record():return gp._record_pending_decision(dict(values,sampled=True,steps_meta=actual['steps_meta']))
    origin,other=record(),record()
    gp._step_accumulated_gradients=lambda accum: bool(accum)
    gp._pending_ledger[origin]['baseline_at_decision']=.01
    gp.settle_trajectory_credit((other,),settlement_id='other-first',measured_value=.02)
    gp.settle_trajectory_credit((),settlement_id='unrelated',measured_value=.5,
                               excluded_future_decisions=(origin,))
    assert 'return_start' not in gp._pending_ledger[origin]
    other_return=gp._pending_ledger[other]['observed_return']
    gp.settle_trajectory_credit((origin,),settlement_id='use:1',measured_value=.04,
        include_future=False,apply_prefix_baseline=True)
    second=gp.settle_trajectory_credit((origin,),settlement_id='use:2',measured_value=.02,
        include_future=False,apply_prefix_baseline=True)
    assert abs(gp._pending_ledger[origin]['paid_advantage']-.05)<1e-6
    assert abs(second['decisions'][0]['return_correction']-.02)<1e-6
    assert gp._pending_ledger[other]['observed_return']==other_return
    repeated=gp.settle_trajectory_credit((origin,),settlement_id='use:2',measured_value=.02,
        include_future=False,apply_prefix_baseline=True)
    assert repeated['decisions'][0]['application_status']=='duplicate_skipped'
