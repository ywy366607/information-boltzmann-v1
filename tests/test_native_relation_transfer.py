import json

import torch
import pytest

from scripts.run_native_relation_transfer import (
    encode_dialogues, historical_native_prior, prefix_query, select_dialogues,
    speaker_partition, sustained_cost,
)


def test_cost_requires_sustained_attainment_and_preserves_censoring():
    assert sustained_cost({0:1., 1:.8, 2:1.1, 3:.9}, .95) == 3
    assert sustained_cost({0:1., 1:.8, 2:1.1}, .95) is None
    assert sustained_cost({0:.8, 1:.7}, .95) == 0


def test_metric_calibration_uses_only_valid_source_checkpoint_facts():
    from types import SimpleNamespace
    from scripts.ib_local.shared_relation_basis import NativeRelationBasis
    encoder=torch.nn.Linear(2,2,bias=False)
    with torch.no_grad():encoder.weight.copy_(torch.eye(2))
    memory=SimpleNamespace(occupied=torch.ones(3,dtype=torch.bool),count=torch.ones(3),
        mother_valid=torch.ones(3,dtype=torch.bool),mother_stamp=torch.tensor([1,2,2]),
        last_write=torch.tensor([1,2,3]),source=torch.tensor([[1.,0.],[3.,2.],[900.,800.]]),
        action=torch.tensor([[2.,0.],[4.,2.],[900.,800.]]),
        mother_next=torch.tensor([[1.,1.],[3.,3.],[900.,800.]]))
    old=NativeRelationBasis(2)
    module,receipt=historical_native_prior(SimpleNamespace(
        encoder=encoder,memory=memory,relation_basis=old))
    assert receipt['facts'] == 2
    torch.testing.assert_close(module.center,torch.tensor([2.,1.]))
    torch.testing.assert_close(module.log_noise,old.log_noise)


def test_sealed_response_never_enters_prefix():
    row = dict(s=torch.arange(8.)[:,None], a=torch.ones(8,1), y=torch.arange(8.)[:,None])
    s,a,y,qs,qa,truth = prefix_query(row, 6)
    assert y.max() == 5 and truth.min() == 6
    assert set(y.flatten().tolist()).isdisjoint(truth.flatten().tolist())
    with pytest.raises(ValueError):
        prefix_query(row, 7)


def test_whole_conversation_speaker_split_and_old_duplicate_exclusion(tmp_path):
    names = {key:[] for key in ('train','dev','test')}
    for i in range(100):
        name = f'person_{i}'
        names[speaker_partition(name)].append(name)
    scenes=[]
    for key, ns in names.items():
        for j in range(2):
            scenes.append(dict(scene='soda_en', turns=[dict(speaker=ns[t%2],
                text=f'{key} conversation {j} turn {t}') for t in range(8)]))
    # An earlier exact copy must not be relabelled as a new held-out scene.
    corpus=tmp_path/'dialogues.jsonl'
    corpus.write_text('\n'.join(json.dumps(x) for x in [scenes[0],*scenes]), encoding='utf8')
    split=select_dialogues(corpus,1,dict(train=1,dev=1,test=1))
    assert split['train'][0]['line'] == 2
    participants={k:set(r[0]['speakers']) for k,r in split.items()}
    assert participants['train'].isdisjoint(participants['test'])
    assert participants['train'].isdisjoint(participants['dev'])
    assert participants['dev'].isdisjoint(participants['test'])


def test_later_reply_is_not_in_the_input_that_forms_earlier_roles(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from scripts.ib_local import navigation_live_witness
    calls = []
    class Body:
        memory = SimpleNamespace(width=1)
        max_chunk = 10000
        encoder = torch.nn.Identity()
        def initial_state(self, batch, device):
            return torch.zeros(1)
        def predict_observed(self, ids, state, lp, decode):
            calls.append(bytes(ids[0].tolist()))
            h = ids.float().cumsum(1)[...,None]+state
            return None,h[0,-1],None,h,None
        def long_predictor(self, roles):
            return torch.zeros(len(roles),1)
        def mother_from_boundary(self, base):
            return base
    monkeypatch.setattr(navigation_live_witness,'frozen_table_logp',
                        lambda table,ids:np.zeros((len(ids),256),dtype=np.float32))
    engine=SimpleNamespace(model=Body(),device='cpu',table=None)
    scene=dict(line=1,fingerprint='x',speakers=['a','b'],
               turns=[dict(speaker='A' if i%2==0 else 'B',text=text)
                      for i,text in enumerate(['context','action','reply','next','later'])])
    before=encode_dialogues(engine,[scene])[0]
    scene['turns'][2]['text']='a completely different reply'
    after=encode_dialogues(engine,[scene])[0]
    assert torch.equal(before['s'][0],after['s'][0])
    assert torch.equal(before['a'][0],after['a'][0])
    assert not torch.equal(before['y'][0],after['y'][0])
    assert calls[:3] == ['A：context\n'.encode(),'B：action\n'.encode(),'A：reply\n'.encode()]
