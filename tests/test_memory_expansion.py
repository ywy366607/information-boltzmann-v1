"""Capacity, actual-use admission and pending continuity; numerical contracts."""
import copy
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from test_past_present_coevolution import engine,populated,SPEC
from scripts.ib_local.past_present_coevolution import configure_coevolution,expand_workspace,refresh_workset
from scripts.ib_local.relation_read_adoption import request,apply_requested
from scripts.ib_local.event_participation import active_expression, carry_expressions, event_participation


def prepared():
    cfg,e=engine();configure_coevolution(e,SPEC);cfg['past_present_coevolution']=dict(SPEC)
    populated(e)
    from scripts.ib_local.run_causal_water_reply import ReplyTopicWorld
    e.world=ReplyTopicWorld(np.frombuffer(bytes(range(256))*32,dtype=np.uint8).copy(),window=4096,seed=0)
    m=e.model.memory
    m.count[:8]=1;m.mother_valid[:8]=True;m.mother_stamp[:8]=m.last_write[:8]
    m.mother_next[:8].copy_(m.long_successor[:8])
    return cfg,e


def expansion():
    return dict(schema=2,kind='native_diagonal',evidence_budget=16,memory_topk=8,
        workspace_slots=16,workspace_candidates=32,workspace_baseline=8,
        workspace_admission='positive_read_credit')


def test_expansion_preserves_original_cells_parameters_and_empty_slot_function():
    cfg,e=prepared();field=e.model.body.coevolution
    old=e.recurrent.clone();old_params=list(e.model.parameters());old_ids=field.slots_id.clone()
    ids=torch.tensor([[3,8,1,5]]);lp=torch.full((1,4,256),-5.54517744448)
    with torch.no_grad():before=e.model.predict(ids,old,lp)
    result=expand_workspace(e,cfg,expansion())
    assert result['new_parameters']==0 and old_params==list(e.model.parameters())
    assert torch.equal(e.recurrent[...,:old.shape[-1]],old)
    assert not bool(e.recurrent[...,old.shape[-1]:].any())
    assert torch.equal(field.slots_id[:8],old_ids) and not bool(field.valid[8:].any())
    with torch.no_grad():after=e.model.predict(ids,e.recurrent,lp)
    torch.testing.assert_close(before[0],after[0],rtol=3e-5,atol=3e-6)
    torch.testing.assert_close(before[1],after[1][...,:old.shape[-1]],rtol=3e-5,atol=3e-6)


def test_extra_admission_uses_real_read_evidence_and_can_shrink():
    cfg,e=prepared();m=e.model.memory
    m.occupied[:32]=True
    with torch.no_grad():
        for name in ('source','action','successor','long_successor'):getattr(m,name)[8:32].normal_()
    expand_workspace(e,cfg,expansion())
    first=refresh_workset(e)
    assert first['valid']==8
    base=set(first['slots'][:8]);pool=m.read_encoded(e.model.encoder(m.pending[-1:]),e.model.encoder,topk=32).slots[0]
    extra=next(int(v) for v in pool if int(v) not in base)
    m.read_credit_count[extra]=1;m.read_credit_mean[extra]=1
    second=refresh_workset(e)
    assert second['valid']==9 and extra in second['slots'][:9]
    m.read_credit_mean[extra]=-1
    assert refresh_workset(e)['valid']==8
    m.read_credit_mean[extra]=1;m.read_credit_count[extra]=0
    assert refresh_workset(e)['valid']==8


def test_request_preserves_issued_map_and_adopts_without_global_quiescence():
    from scripts.ib_local.relation_read_adoption import issued_geometry
    cfg,e=prepared();old=e.model.relation_basis
    pending=dict(action_id='actually-issued:17')
    carry_expressions(event_participation(e), [pending])
    physical=e.model.base.layers[0].state_size
    before=e.recurrent[...,:physical].clone()
    s=e.model.encoder(e.model.memory.source[:2]);a=e.model.encoder(e.model.memory.action[:2])
    with torch.no_grad():expected=old(s,a).clone()
    result=request(e,cfg,expansion())
    assert result['status']=='applied' and e.model.relation_basis.schema==2
    assert active_expression(e) is pending
    assert pending['relation_read_geometry']['schema']==1
    assert torch.equal(e.recurrent[...,:physical],before)
    current=e.model.relation_basis;noise=current.log_noise;rng=torch.get_rng_state().clone()
    with issued_geometry(e,pending):
        assert e.model.relation_basis.log_noise is noise
        torch.testing.assert_close(e.model.relation_basis(s,a),expected,rtol=0,atol=0)
    assert torch.equal(rng,torch.get_rng_state()) and e.model.relation_basis is current
    assert e.model.causal_relations.evidence_budget==16
    assert not hasattr(e,'pending_relation_read_spec')


def test_invalid_request_is_rejected_before_any_expansion():
    cfg,e=prepared();carry_expressions(event_participation(e), [{'action_id':'issued'}])
    before=e.recurrent.clone();bank=e.model.causal_relations
    bad=expansion();bad['evidence_budget']=e.model.memory.capacity+1
    with pytest.raises(ValueError):request(e,cfg,bad)
    assert torch.equal(e.recurrent,before) and e.model.body.coevolution.slots==8
    assert e.model.causal_relations is bank and not hasattr(e,'pending_relation_read_spec')


def test_expanded_pending_request_restores_and_keeps_same_next_prediction():
    from scripts.ib_local.navigation_checkpoint import snapshot,restore
    cfg,e=prepared();carry_expressions(event_participation(e), [{'action_id':'issued'}])
    e.unsettled_geometry_score=tuple(torch.ones_like(p) if p is e.model.relation_basis.condition.weight else None for p in e.params)
    request(e,cfg,expansion())
    saved=snapshot(e)
    _,other=engine()
    other.world=copy.deepcopy(e.world)
    configure_coevolution(other,cfg['past_present_coevolution'])
    restore(other,saved)
    assert other.pending_relation_read_spec==e.pending_relation_read_spec
    assert active_expression(other)==active_expression(e)
    ids=torch.tensor([[3,8,1,5]]);lp=torch.full((1,4,256),-5.54517744448)
    with torch.no_grad():a=e.model.predict(ids,e.recurrent,lp);b=other.model.predict(ids,other.recurrent,lp)
    torch.testing.assert_close(a[0],b[0],rtol=0,atol=0)
    torch.testing.assert_close(a[1],b[1],rtol=0,atol=0)




def test_active_training_cells_keep_full_capacity_result_and_gradient(monkeypatch):
    cfg,e=prepared();field=e.model.body.coevolution
    expand_workspace(e,cfg,expansion())
    ids=torch.tensor([[3,8,1,5]]);lp=torch.full((1,4,256),-5.54517744448)
    seen=[]
    hook=field.memory_ffn.register_forward_pre_hook(lambda module,args:seen.append(args[0].shape[-2]))
    parameters=(field.bind.weight,field.memory_ffn[0].weight,e.model.base.layers[0].q_proj.weight)
    a=e.model.predict(ids,e.recurrent,lp)
    ga=torch.autograd.grad(a[0].square().mean()+a[1].square().mean(),parameters)
    hook.remove()
    assert seen and set(seen)=={8}
    monkeypatch.setattr(field,'exchange',field._exchange)
    b=e.model.predict(ids,e.recurrent,lp)
    gb=torch.autograd.grad(b[0].square().mean()+b[1].square().mean(),parameters)
    torch.testing.assert_close(a[0],b[0],rtol=3e-5,atol=3e-6)
    torch.testing.assert_close(a[1],b[1],rtol=3e-5,atol=3e-6)
    for x,y in zip(ga,gb):torch.testing.assert_close(x,y,rtol=1e-4,atol=1e-6)


def test_coordinate_adoption_remaps_existing_credit_by_parameter_identity():
    cfg,e=prepared();old=list(e.params)
    e.carried_credit=tuple(torch.ones_like(p) for p in old)
    e.prev=None;e.internal_pending=None
    request(e,cfg,expansion())
    prior={id(p):g for p,g in zip(old,[torch.ones_like(p) for p in old])}
    assert len(e.carried_credit)==len(e.params)
    for p,g in zip(e.params,e.carried_credit):
        if id(p) in prior:torch.testing.assert_close(g,prior[id(p)],rtol=0,atol=0)
        else:assert g is None


def test_workspace_runtime_keeps_original_fusion_and_capture_settings(monkeypatch):
    from scripts.ib_local.past_present_coevolution import rebuild_workspace_runtime
    from scripts.ib_local import scoped_decision_graph
    _,e=prepared();called=[]
    old=SimpleNamespace(capture=False,optimize=False,_input_host=object(),
        _capture_handover_budget=object(),step_bundles=[object()])
    e.decision=old
    monkeypatch.setattr(scoped_decision_graph,'ScopedDecisionGraph',
        lambda model,**kwargs:called.append(kwargs) or old)
    rebuild_workspace_runtime(e)
    assert called==[dict(capture=False,optimize=False,pack_inputs=True,capture_handover=True,fused_step=True)]


def test_empty_expanded_workspace_has_finite_language_gradient():
    cfg,e=prepared();expand_workspace(e,cfg,expansion())
    e.model.memory.occupied.zero_();refresh_workset(e)
    ids=torch.tensor([[3,8,1,5]]);lp=torch.full((1,4,256),-5.54517744448)
    logits=e.model.predict(ids,e.recurrent,lp)[0]
    assert torch.isfinite(logits).all()
    gradient,=torch.autograd.grad(logits.square().mean(),[e.model.base.layers[0].q_proj.weight])
    assert torch.isfinite(gradient).all()


def test_later_resource_expansion_keeps_learned_native_metric_and_optimizer_state():
    cfg,e=prepared();e.prev=None;e.internal_pending=None
    request(e,cfg,expansion())
    module=e.model.relation_basis
    with torch.no_grad():module.log_relevance.fill_(.7)
    e.optimizer.state[module.log_relevance]={'step':torch.tensor(3.),'exp_avg':torch.ones_like(module.log_relevance),'exp_avg_sq':torch.ones_like(module.log_relevance)}
    original=copy.deepcopy(e.optimizer.state_dict())
    more=dict(expansion(),workspace_slots=32,workspace_candidates=64,evidence_budget=32)
    request(e,cfg,more)
    assert e.model.relation_basis is module
    assert torch.equal(module.log_relevance,torch.full_like(module.log_relevance,.7))
    from test_joint_world_cycle import assert_same_saved_values
    assert_same_saved_values(original,e.optimizer.state_dict())
    assert e.model.body.coevolution.slots==e.model.causal_relations.evidence_budget==32


def test_nonzero_retiring_coordinate_credit_waits_without_mutating_geometry():
    cfg,e=prepared();old=e.model.relation_basis;old_budget=e.model.causal_relations.evidence_budget
    score=tuple(torch.ones_like(p) if p is old.condition.weight else None for p in e.params)
    e.prev={'actor':score}
    result=request(e,cfg,expansion())
    assert result['status']=='waiting_for_issued_coordinate_credit'
    assert e.model.relation_basis is old and e.prev['actor'] is score
    assert e.model.causal_relations.evidence_budget==old_budget
    e.prev['actor']=None
    assert apply_requested(e,cfg)['status']=='applied'


def test_issued_map_restores_live_geometry_even_when_receive_raises():
    from scripts.ib_local.relation_read_adoption import issued_geometry
    cfg,e=prepared();pending={'action_id':'issued'};carry_expressions(event_participation(e), [pending])
    request(e,cfg,expansion());current=e.model.relation_basis
    with pytest.raises(RuntimeError,match='receive failed'):
        with issued_geometry(e,pending):raise RuntimeError('receive failed')
    assert e.model.relation_basis is current
