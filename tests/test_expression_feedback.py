from types import SimpleNamespace

import torch

from scripts.ib_local.expression_feedback import learn, localized_score, prepare


def test_tool_help_and_rereads_do_not_teach_the_expression_as_a_reply():
    engine = SimpleNamespace(learn_expression_feedback=True, model=object())
    tool = SimpleNamespace(exposure_kind='first_exposure', reply_to_action_ids=('action:1',),
                           causal_link_kind='tool_result')
    revisit = SimpleNamespace(exposure_kind='revisit', reply_to_action_ids=('action:1',),
                              causal_link_kind='reply')
    pending = [dict(action_id='action:1', expression_feedback={})]
    assert prepare(engine, pending, SimpleNamespace(spans=(tool, revisit))) == {}


def test_prefix_contrast_resolves_within_expression_score():
    policy = torch.full((3, 256), 1 / 256)
    a, w = localized_score(policy, b'a b', [2, 3], torch.tensor([[2.], [2.], [0.]]), torch.zeros(1))
    torch.testing.assert_close(w, torch.tensor([0., 1.]))
    torch.testing.assert_close(a[2, ord('b')], torch.tensor(255 / 256))
    torch.testing.assert_close(a.sum(), torch.tensor(0.))


def test_late_feedback_accumulates_real_scored_bytes_and_writes_once():
    model = SimpleNamespace(question_to_logits=torch.nn.Linear(2, 256, bias=False))
    model.base = SimpleNamespace(decoder=torch.nn.Linear(2, 256, bias=False))
    optimizer = torch.optim.SGD([model.question_to_logits.weight, model.base.decoder.weight], lr=0.1)
    store = SimpleNamespace(applied_credit_keys=set())
    engine = SimpleNamespace(model=model, optimizer=optimizer,
                             world=SimpleNamespace(event_world_v21=SimpleNamespace(store=store)))
    issued = dict(action_id='action:1', settled=True, words=b'a b', expression_feedback=dict(
        policy=torch.full((3, 256), 1 / 256), ends=[2, 3], context=torch.tensor([1., 0.]),
        decoder_inputs=torch.tensor([[1., 0.], [1., 0.], [0., 1.]]), progress={}))
    first = dict(event_id='event:9', bytes=3, pre=2., post=1.8)
    second = dict(event_id='event:9', bytes=1, pre=2., post=1.4)
    assert learn(engine, {'event:9': dict(item=issued)}, [first]) == ([], 0)
    before = model.question_to_logits.weight.detach().clone()
    decoder_before = model.base.decoder.weight.detach().clone()
    complete = {'event:9': dict(item=issued, forecast=torch.tensor([[2.], [2.], [0.]]), target=torch.zeros(1))}
    rows, writes = learn(engine, complete, [second])
    assert writes == 1 and rows[0]['after_native_settlement']
    assert rows[0]['scored_bytes'] == 4
    assert abs(rows[0]['gain'] - 0.3) < 1e-7
    assert model.question_to_logits.weight[ord('b'), 0] > before[ord('b'), 0]
    torch.testing.assert_close(model.base.decoder.weight[:, 0], decoder_before[:, 0])
    assert model.base.decoder.weight[ord('b'), 1] > decoder_before[ord('b'), 1]
    assert learn(engine, complete, [second]) == ([], 0)


def test_fresh_receipts_accumulate_directional_coherence_without_replaying_old_gradients():
    from information_boltzmann.budgeted_adamw import BudgetedAdamW

    torch.manual_seed(7)
    d_in, d_q = 64, 64
    model = SimpleNamespace(
        question_to_logits=torch.nn.Linear(d_q, 256, bias=False),
        question_to_hidden=torch.nn.Linear(d_q, 2 * d_in, bias=False),
        body=SimpleNamespace(base=SimpleNamespace(decoder=torch.nn.Linear(d_in, 256, bias=False))),
    )
    torch.nn.init.zeros_(model.question_to_hidden.weight)
    optimizer = BudgetedAdamW(
        [model.question_to_logits.weight, model.question_to_hidden.weight, model.body.base.decoder.weight],
        lr=3e-4, cooling=True, allocation=True, wiener_gate=True, fused=False, tile_size=64,
    )
    # Seed prior noise floor E comparable to one noisy gradient so isolated/cancelling
    # updates remain cooled while repeated coherent receipts open the Wiener gate.
    for p in (model.question_to_hidden.weight, model.question_to_logits.weight):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(8):
            p.grad = torch.randn_like(p) * 3e-3
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        st = optimizer.state[p]
        st['exp_avg'].zero_()
        st['budget_gate'].zero_()

    store = SimpleNamespace(applied_credit_keys=set())
    engine = SimpleNamespace(
        model=model,
        optimizer=optimizer,
        precision=lambda: 10.0,
        world=SimpleNamespace(event_world_v21=SimpleNamespace(store=store)),
    )
    decoder_before = model.body.base.decoder.weight.detach().clone()
    q_dir = torch.nn.functional.normalize(torch.ones(d_q), dim=-1)
    h_pre = torch.ones(3, d_in) * 0.5

    def make_prepared(ev_id, act_id):
        issued = dict(
            action_id=act_id, settled=True, words=b'a b',
            expression_feedback=dict(
                policy=torch.full((3, 256), 1 / 256),
                ends=[2, 3],
                context=q_dir.clone(),
                pre_hiddens=h_pre.clone(),
                concern_scope='fam:1',
                progress={},
            ),
        )
        return {ev_id: dict(item=issued, forecast=torch.tensor([[2.], [2.], [0.]]), target=torch.zeros(1))}

    # Contradictory pair (+0.08 then -0.08) should cancel and stay gated at 0 displacement.
    r_pos, w_pos = learn(engine, make_prepared('event:101', 'action:101'), [dict(event_id='event:101', bytes=10, pre=2.0, post=1.92)])
    assert w_pos == 1
    r_neg, w_neg = learn(engine, make_prepared('event:102', 'action:102'), [dict(event_id='event:102', bytes=10, pre=2.0, post=2.08)])
    assert w_neg == 1
    assert r_neg[0]['coherence_pool_net_gain'] < 0
    assert r_neg[0]['coherence_pool_size'] == 1
    assert r_neg[0]['parameters_changed'] is False
    assert r_neg[0]['question_to_hidden_displacement'] == 0.0

    # Two consistent cross-situational receipts on the same scope open the Wiener gate naturally.
    learn(engine, make_prepared('event:103', 'action:103'), [dict(event_id='event:103', bytes=20, pre=2.0, post=1.90)])
    rows, writes = learn(engine, make_prepared('event:104', 'action:104'), [dict(event_id='event:104', bytes=20, pre=2.0, post=1.90)])
    assert writes == 1
    assert rows[0]['question_to_hidden_displacement'] > 0.0
    assert rows[0]['question_to_hidden_gate']['max'] > 0.0
    # Shared English lexicon decoder stays intact.
    torch.testing.assert_close(model.body.base.decoder.weight, decoder_before)


def _use_body():
    import sqlite3
    torch.manual_seed(11)
    model = SimpleNamespace(question_to_logits=torch.nn.Linear(2, 256, bias=False),
        question_to_hidden=torch.nn.Linear(2, 6, bias=False),
        body=SimpleNamespace(base=SimpleNamespace(decoder=torch.nn.Linear(3, 256, bias=False))))
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE episodes(id INTEGER PRIMARY KEY)')
    db.execute('INSERT INTO episodes VALUES (7)')
    model._causal_archive = SimpleNamespace(db=db)
    optimizer = torch.optim.SGD([model.question_to_logits.weight, model.question_to_hidden.weight], lr=.1)
    store = SimpleNamespace(applied_credit_keys=set(), actions={})
    engine = SimpleNamespace(model=model, optimizer=optimizer, precision=lambda: 1.,
        learn_expression_feedback=True, world=SimpleNamespace(event_world_v21=SimpleNamespace(store=store)))
    item = dict(action_id='action:1', settled=True, words=b'a b',
        causal_use=dict(unknown='unknown:1', unknown_version=2, relation=5),
        expression_feedback=dict(policy=torch.full((3, 256), 1/256), ends=[2, 3],
            context=torch.tensor([1., 0.]), pre_hiddens=torch.ones(3, 3), progress={}))
    prepared={'event:9': dict(item=item,forecast=torch.tensor([[2.], [2.], [0.]]),target=torch.zeros(1))}
    return engine,item,prepared


def test_question_expression_waits_for_real_later_use_and_restores_signed_credit():
    import io
    from scripts.ib_local.expression_feedback import bind_observed_use, settle_later_use
    engine,item,prepared=_use_body()
    initial=engine.model.question_to_logits.weight.detach().clone()
    decoder=engine.model.body.base.decoder.weight.detach().clone()
    rows,writes=learn(engine,prepared,[dict(event_id='event:9',bytes=3,pre=2.,post=1.)])
    assert writes==0 and rows[0]['gain_source']=='awaiting_later_predictive_use'
    torch.testing.assert_close(engine.model.question_to_logits.weight,initial)
    bound=dict(world=dict(linked_reply_event_id='event:9'),
        causal_use=dict(unknown='unknown:1',finite_U=dict(verified=True,evidence_admitted=True,observed_episode=7)))
    assert bind_observed_use(engine,bound,[item])[0]['fact_id']=='episode:7'
    payload=io.BytesIO();torch.save(item,payload);payload.seek(0)
    item=torch.load(payload,weights_only=False)
    def later(label,benefit,kind='first_exposure'):
        return dict(evidence_available=True,world=dict(received_messages=[dict(exposure_kind=kind)]),
            causal_program=dict(committed_episode_identity=label),causal_use=dict(finite_U=dict(
                fresh_use=dict(scope='unknown:next',benefits={'episode:7':benefit}))))
    assert settle_later_use(engine,later('episode:7',.2),[item])==[]
    assert settle_later_use(engine,later('episode:8',.2,'revisit'),[item])==[]
    rows=settle_later_use(engine,later('episode:8',.2),[item])
    assert len(rows)==1 and rows[0]['parameters_changed']
    assert engine.model.question_to_logits.weight[ord('b'),0]>initial[ord('b'),0]
    assert settle_later_use(engine,later('episode:8',.2),[item])==[]
    rows=settle_later_use(engine,later('episode:10',-.2),[item])
    assert rows[0]['gain']<0
    torch.testing.assert_close(engine.model.question_to_logits.weight,initial)
    torch.testing.assert_close(engine.model.body.base.decoder.weight,decoder)


def test_only_same_unknown_verified_native_fact_can_bind_expression_use():
    from scripts.ib_local.expression_feedback import bind_observed_use, has_later_use
    engine,item,prepared=_use_body()
    learn(engine,prepared,[])
    wrong=dict(world=dict(linked_reply_event_id='event:9'),causal_use=dict(unknown='unknown:other',
        finite_U=dict(verified=True,evidence_admitted=True,observed_episode=7)))
    assert bind_observed_use(engine,wrong,[item])==[]
    assert not has_later_use(engine,item)


def test_fresh_use_score_keeps_before_arrival_predictions_and_signed_outcome():
    from scripts.ib_local.relation_retention_use import finish_fresh
    model=SimpleNamespace()
    engine=SimpleNamespace(model=model)
    def dist(value):return dict(mean=torch.tensor([[value]]),scale2=torch.ones(1,1),df=5.)
    frozen=dict(full=dist(1.),cut={'episode:7':dist(-1.)},encoder=torch.ones(1,1),bias=None,
                scope='unknown:1',consumed=[])
    assert finish_fresh(engine,frozen,torch.tensor([1.]))['benefits']['episode:7']>0
    assert finish_fresh(engine,frozen,torch.tensor([-1.]))['benefits']['episode:7']<0
    assert frozen['full']['mean'].item()==1.


def test_multiple_replies_from_one_expression_receive_one_joint_use_payment():
    import copy
    from scripts.ib_local.expression_feedback import bind_observed_use, settle_later_use
    engine,item,prepared=_use_body()
    learn(engine,prepared,[])
    bound=dict(world=dict(linked_reply_event_id='event:9'),causal_use=dict(unknown='unknown:1',
        finite_U=dict(verified=True,evidence_admitted=True,observed_episode=7)))
    bind_observed_use(engine,bound,[item])
    item['expression_use']['episode:8']=copy.deepcopy(item['expression_use']['episode:7'])
    item['expression_use']['episode:8']['fact_id']='episode:8'
    engine.model._causal_archive.db.execute('INSERT INTO episodes VALUES (8)')
    before=engine.model.question_to_logits.weight.detach().clone()
    row=dict(evidence_available=True,world=dict(received_messages=[dict(exposure_kind='first_exposure')]),
        causal_program=dict(committed_episode_identity='episode:10'),causal_use=dict(finite_U=dict(
        fresh_use=dict(benefits={'episode:7':.3,'episode:8':.3},origin_benefits={'action:1':.2}))))
    result=settle_later_use(engine,row,[item])
    assert len(result)==1 and result[0]['gain']==.2 and result[0]['origin_reply_count']==2
    delta=engine.model.question_to_logits.weight[ord('b'),0]-before[ord('b'),0]
    torch.testing.assert_close(delta,torch.tensor(.1*.25*.2*255/256),atol=1e-7,rtol=1e-5)
    assert settle_later_use(engine,row,[item])==[]
