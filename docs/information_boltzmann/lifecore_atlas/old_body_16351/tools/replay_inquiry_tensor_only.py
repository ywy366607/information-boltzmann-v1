"""Recheck 16351 inquiry and consequence bookkeeping with frozen CPU tensors.
Read exact public assets only; compare two masked-slot write policies.
No body startup, network dispatch, external observation, or archive mutation.
"""
import argparse
import ast
import copy
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from shared_relation_basis import NativeRelationBasis
from replay_slots_tensor_only import defs, load, verify

def episode_rows(db):
    schema=json.loads(db.execute("select value from meta where key='schema'").fetchone()[0])
    layouts={}
    off=0
    for k,v in sorted(schema.items()):
        dt=np.dtype(v['dtype']); n=int(np.prod(v['shape']))
        layouts[k]=(dt,n,off); off+=n*dt.itemsize
    def vec(raw,k):
        dt,n,o=layouts[k]
        return np.frombuffer(raw,dt,count=n,offset=o)
    for eid,stamp,raw in db.execute('select id,stamp,payload from episodes order by id'):
        assert len(raw)==off
        if vec(raw,'count')[0]==1 and vec(raw,'mother_valid')[0] and vec(raw,'mother_stamp')[0]==vec(raw,'last_write')[0]:
            yield eid,stamp,*(vec(raw,k).copy() for k in ('source','action','mother_next'))

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--query-only',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(2)
    verify(args.archive,'6f39a72f91af89ac0e298cd3eae822743fc97bb514e8fbe313abec3b0b49536d')
    snapshot=load(); w=snapshot['model']; assert snapshot['cycle']==16351
    model=SimpleNamespace(_causal_archive=object(),memory=SimpleNamespace(clock=0))
    def lin(key):
        a=w[key+'.weight']; b=w.get(key+'.bias')
        l=nn.Linear(a.shape[1],a.shape[0],bias=b is not None,dtype=a.dtype)
        l.weight.copy_(a)
        if b is not None: l.bias.copy_(b)
        return l
    model.encoder=lin('encoder')
    model.long_predictor=nn.Sequential(lin('long_predictor.0'),nn.SiLU(),lin('long_predictor.2'))
    model.mother_from_boundary=lin('mother_from_boundary')
    model.relation_basis=NativeRelationBasis(128)
    model.relation_basis.load_state_dict({k.removeprefix('relation_basis.'):v for k,v in w.items() if k.startswith('relation_basis.')})
    ns=dict(torch=torch,F=F,COMP_WIDTH=16,COMP_RANK=2,Revision=SimpleNamespace(OPERATOR_GEOMETRY=14),
            revision_of=lambda m:snapshot['config']['shared_revision_learning']['schema'],
            Port=SimpleNamespace(MOTHER='mother'))
    path='relation_discovery.py'
    defs('causal_relation_program.py',['relation_features','_modulated_basis_active'],ns)
    defs(path,['even_tangent_features','_scope_mask','_compose_features','evaluate_relations','_body_mother_prior',
               'observe_consequence','propose_unknown_binding'],ns)
    orig=ns['evaluate_relations']
    src=Path(path).read_text()
    fn=next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='evaluate_relations')
    snippet=ast.get_source_segment(src,fn)
    needle='comp_buf[:, comp_slot:comp_slot + r_dim] = coords_masked[:, :r_dim]'
    subst=('comp_buf[:, comp_slot:comp_slot + r_dim] = torch.where(in_scope[:, None], '
           'coords_masked[:, :r_dim], comp_buf[:, comp_slot:comp_slot + r_dim])')
    assert snippet.count(needle)==1
    gs=dict(ns)
    exec(compile(snippet.replace(needle,subst),'<audited-guarded-write-variant>','exec'),gs)
    guard=gs['evaluate_relations']
    with sqlite3.connect(args.archive.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        R=[dict(json.loads(p),id=i,status=s,created_clock=c) for i,c,s,p in db.execute(
            "select id,created_clock,status,payload from discovered_relations where status='active' order by created_clock,id")]
        rows=list(episode_rows(db))
    X,A,Y=[torch.from_numpy(np.stack([p[i] for p in rows])) for i in (2,3,4)]
    ids=[p['id'] for p in R]; ns['_load_records']=lambda *a,**kw:R
    engine=SimpleNamespace(model=model)
    scope_count=shift_count=total_count=winner_count=sampled=0
    examples=[]
    def winners(t):
        v,j=torch.stack([p['shift'].norm(dim=-1) for p in t],dim=-1).max(-1)
        return [ids[int(i)] if val>0 else None for val,i in zip(v,j)]
    for start in range(0,len(X),args.batch_size):
        raw=X[start:start+args.batch_size]; s=model.encoder(raw)
        d1,*_,t1=orig(model,R,s,s,return_all=True)
        d2,*_,t2=guard(model,R,s,s,return_all=True)
        gate=torch.stack([a['in_scope']!=b['in_scope'] for a,b in zip(t1,t2)]).any(0)
        shift=torch.stack([(a['shift']-b['shift']).abs().amax(-1)>1e-6 for a,b in zip(t1,t2)]).any(0)
        scope_count+=int(gate.sum()); shift_count+=int(shift.sum())
        total_count+=int(((d1-d2).abs().amax(-1)>1e-6).sum())
        for j,(a,b) in enumerate(zip(winners(t1),winners(t2))):
            changed=a!=b; winner_count+=changed; eid=rows[start+j][0]
            if j%127==0 or (changed and len(examples)<8):
                val=ns['propose_unknown_binding'](engine,raw[j],f'episode:{eid}')
                assert (val['discovered_relation_id'] if val is not None else None)==b,(eid,a,b)
                sampled+=1
            if changed and len(examples)<8: examples.append(dict(episode=eid,forecast=a,inquiry=b))
    out=dict(cycle=16351,episodes=len(rows),scope_changed=scope_count,per_rule_shift_changed=shift_count,
             aggregate_shift_changed=total_count,winner_changed=winner_count,native_inquiry_checks=sampled,examples=examples)
    if not args.query_only:
        j=next(i for i,r in enumerate(rows) if r[0]==24)
        # clock is a fixture for the in-memory cut stamp only. No stamps are compared.
        model.memory.clock=int(rows[j][1])
        def observe(ev):
            records=copy.deepcopy(R)
            updates={}
            ns.update(evaluate_relations=ev,_load_records=lambda *a,**k:records,
                      _save_record=lambda _,r:updates.update({r['id']:{k:r.get(k) for k in
                        ('post_uses','cumulative_post_gain','reversal_count','status')}}))
            events=ns['observe_consequence'](engine,X[j],A[j],Y[j])
            return dict(events=events,updated=updates)
        out['factual_witness']=dict(episode=24,old=observe(orig),guarded=observe(guard))
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
