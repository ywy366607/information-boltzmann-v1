"""Executable witnesses from pinned 16351 source, plus a read-only history scan.

Run in a scratch folder containing the exact 7313651 scripts
causal_relation_program.py, relation_discovery.py and shared_unknown_bindings.py,
and (for history) the published archive.sqlite and logs.zip. Requires torch CPU.
All test writes use a separate in-memory SQLite. No dispatch or training engine.
"""
import argparse, ast, hashlib, json, sqlite3, zipfile
from collections import Counter
from enum import Enum
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from torch.nn import functional as F

def load_parts(file, names, ns):
    tree=ast.parse(Path(file).read_text(),str(file))
    keep=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names]
    assert {x.name for x in keep}==set(names)
    exec(compile(ast.Module(body=keep,type_ignores=[]),str(file),'exec',flags=__import__('__future__').annotations.compiler_flag),ns)

def verify(path,sha):
    with open(path,'rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==sha,path

SOURCE_HASHES = {'causal_relation_program.py': 'ad5456f54e3fba9694ce2c0cfbe39463874a74a6a27a7e5a4aeb118d6d1d2d95', 'relation_discovery.py': '7a1f47162951aa845009faee584550dcddd2bcc08a50a06f254dc118e928ca3a', 'shared_unknown_bindings.py': 'aa340bdb4ce0fbcc652d103f64b1b522c2cd1778e3970b07faf252a3e4306fbb'}

@torch.no_grad()
def controlled():
    for file,digest in SOURCE_HASHES.items(): verify(file,digest)
    ns=dict(torch=torch,F=F,Enum=Enum,hashlib=hashlib,json=json,
            Revision=NS(OPERATOR_GEOMETRY=14),revision_of=lambda _:24,COMP_RANK=2,COMP_WIDTH=16)
    load_parts('causal_relation_program.py',['Port','roles','role_features','_modulated_basis_active','relation_features'],ns)
    load_parts('relation_discovery.py',['_compose_features','_scope_mask','even_tangent_features','evaluate_relations',
               'predict_discovered','_body_mother_prior','observe_consequence','propose_unknown_binding'],ns)
    load_parts('shared_unknown_bindings.py',['_payload','_row','_open'],ns)
    clock=NS(clock=1)
    prior=torch.nn.Sequential(torch.nn.Linear(4,2,bias=False))
    prior[0].weight.zero_()
    model=NS(encoder=lambda x:x,long_predictor=prior,
             mother_from_boundary=torch.zeros_like,memory=clock,_causal_archive=object())
    engine=NS(model=model,question_chain_schema=2)
    src=torch.tensor([.25,0.]); act=torch.tensor([.5,0.]); result=torch.tensor([1.,0.])
    def run_rule(id,participant,parents=()):
        rec=dict(id=id,participant_id=participant,parent_ids=[],mu_in=[0.,0.],u_in=[[0.],[0.]],
                 theta=[[1.]],b_out=[1.],v_out=[[1.],[0.]],comp_slot=0,status='active')
        if parents:
            # Known parent with an output too small to win; it is still actually read by the gate.
            parent=dict(rec,id=parents[0],b_out=[.01],comp_slot=2)
            rec['parent_ids']=list(parents)
            rules=[parent,rec]
        else:
            rules=[rec]
        ns['_load_records']=lambda *_,**kw:rules
        saves={}
        ns['_save_record']=lambda archive,r:saves.update({r['id']:dict(r)})
        prediction=ns['predict_discovered'](model,model._causal_archive,src[None],act[None])
        question=ns['propose_unknown_binding'](engine,src,'episode:1',participant_id='caller-default')
        events=ns['observe_consequence'](engine,src,act,result)
        return prediction.tolist(),question,events,{rid:{k:v for k,v in r.items() if k!='participant_id'} for rid,r in saves.items()}
    a=run_rule('test:A','object:A')
    b=run_rule('test:A','object:B')
    assert a[0]==b[0] and a[2:]==b[2:] and a[3]['test:A']['post_uses']==1
    assert a[1]['discovered_relation_id']==b[1]['discovered_relation_id']=='test:A'
    assert a[1]['participant_id']=='object:A' and b[1]['participant_id']=='object:B'
    print('LABEL_ONLY',json.dumps(dict(prediction=a[0],revision_same=True,
                                     post_uses=a[3]['test:A']['post_uses'],recipients=[a[1]['participant_id'],b[1]['participant_id']])))

    c=run_rule('test:RA','object:A',('test:parent-A',))[1]
    d=run_rule('test:RB','object:A',('test:parent-B',))[1]
    def candidate(q):
        sig, value=ns['_payload'](q['role'],q['source'],q['action'],q['target'],q['anchor'],participant_id=q['participant_id'])
        value.update(discovered_relation_id=q['discovered_relation_id'],parent_discovered_ids=q['parent_discovered_ids'])
        return sig,value
    sc,pc=candidate(c); sd,pd=candidate(d)
    assert sc==sd and pc['discovered_relation_id']!=pd['discovered_relation_id']
    assert candidate(dict(d,participant_id='object:B'))[0]!=sc
    assert candidate(dict(d,action=d['action']+.125))[0]!=sc
    # Exercise the exact discovery proposal branch, omitting only its import
    # because the unchanged target function is injected into this fixture.
    tree=ast.parse(Path('shared_unknown_bindings.py').read_text())
    branch=next(n for n in ast.walk(tree) if isinstance(n,ast.If)
        and ast.unparse(n.test)=='revision_of(engine) >= Revision.GENERATIVE_DISCOVERY'
        and any(isinstance(x,ast.ImportFrom) and x.module=='scripts.ib_local.relation_discovery' for x in n.body))
    branch.body=[n for n in branch.body if not isinstance(n,ast.ImportFrom)]
    publication=compile(ast.Module(body=[branch],type_ignores=[]),'pinned-discovery-proposal-branch','exec')
    db=sqlite3.connect(':memory:')
    db.execute('create table unknown_bindings(id text primary key, signature text unique, payload text,version integer,touched integer,anchor_episode integer)')
    meta={}
    ar=NS(db=db,budgets={'relations':100},_unknown_evidence_cache={},
          _meta=lambda k,d=None:meta.get(k,d),_set_meta=lambda k,v:meta.update({k:v}))
    ns.update(_archive=lambda e:ar,_protected=lambda e:set())
    state=NS(identity=42)
    first=ns['_open'](engine,state,pc,sc)
    proposals=[dict(signature=sc,payload=pc)]
    fixture=dict(ns,Revision=NS(GENERATIVE_DISCOVERY=24),engine=engine,source=src,anchor='episode:1',
                 active_pid='object:A',archive=ar,proposals=proposals,propose_unknown_binding=lambda *args,**kw:d)
    exec(publication,fixture)
    assert len(proposals)==1 and proposals[0]['payload']['discovered_relation_id']=='test:RA'
    # If B is the only candidate in this round, the DB-hit/open path also
    # preserves the old row, not the proposed B parent or B provenance.
    fresh=[];fixture['proposals']=fresh;exec(publication,fixture)
    assert fresh[0]['payload']['discovered_relation_id']=='test:RB'
    assert fresh[0]['question']['identity']==first['identity']
    clock.clock=2
    second=ns['_open'](engine,state,pd,sd)
    print('SAME_KNOWN_PREMISES',json.dumps(dict(signature_equal=True,same_round_new_origin_skipped=True,
          first=first,second=second,proposed_second_origin=pd['discovered_relation_id'],
          separate_if_receiver_or_action_changes=True),ensure_ascii=False))
    assert second==first and second['payload']['parent_discovered_ids']==['test:parent-A']
    assert db.execute('select count(*),max(touched) from unknown_bindings').fetchone()==(1,2)
    db.close()

def history(archive,logs):
    verify(archive,'6f39a72f91af89ac0e298cd3eae822743fc97bb514e8fbe313abec3b0b49536d')
    verify(logs,'b1997c13a1da5105b479c90843ba8e6d2ad38ca61555f10b85719efc22a4e549')
    with sqlite3.connect(archive.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        disc={i:(s,json.loads(p)) for i,s,p in db.execute('select id,status,payload from discovered_relations')}
        questions={i:(s,json.loads(p)) for i,s,p in db.execute('select id,signature,payload from unknown_bindings')}
    with zipfile.ZipFile(logs) as z:
        rows=[json.loads(line) for line in z.read('metrics.jsonl').splitlines() if line.strip()]
    active=Counter(p.get('participant_id') for s,p in disc.values() if s=='active')
    tagged=[(i,p) for i,(_,p) in questions.items() if p.get('discovered_relation_id')]
    tagged_stats=Counter(p.get('participant_id') for i,p in tagged)
    provenance={}
    for r in rows:
        u=r.get('shared_unknown') or {}
        v=u.get('revision') or {}
        for identity in [v.get('identity') or u.get('identity')]:
            if identity and v.get('discovered_relation_id'):
                provenance.setdefault(identity,set()).add(v['discovered_relation_id'])
    changed={i:sorted(x) for i,x in provenance.items() if len(x)>1}
    print('ARCHIVE',json.dumps(dict(active_participant_labels=active,unknown_rows=len(questions),
       unknowns_with_discovery_tags=len(tagged),tagged_unknown_participants=tagged_stats,
       distinct_discovery_rules_on_tagged_unknowns=len({p['discovered_relation_id'] for i,p in tagged}),
       revision_logged_unknowns=len(provenance),revision_logged_multiple_origins=changed,
       limitation='Rows and committed telemetry do not enumerate suppressed candidates before deduplication.'),ensure_ascii=False))

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archive',type=Path);cli.add_argument('--logs',type=Path)
    args=cli.parse_args();controlled()
    if args.archive and args.logs: history(args.archive,args.logs)
    elif args.archive or args.logs: cli.error('provide both historical assets')
