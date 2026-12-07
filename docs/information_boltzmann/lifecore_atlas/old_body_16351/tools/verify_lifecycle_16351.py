"""Read-only cohort/ledger audit and controlled pinned-source witnesses.

From scratch with pinned 7313651 gaze_pointer.py and relation_discovery.py,
plus the files needed by replay_slots_tensor_only.py, run:
  MENGLI_CHECKPOINT=/path/to/exact/last.pt python .../verify_lifecycle_16351.py logs.zip archive.sqlite
No world execution, checkpoint mutation, or archive write.
"""
import argparse, ast, hashlib, json, sqlite3, statistics, zipfile
from collections import Counter, OrderedDict
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from torch.nn import functional as F
from replay_slots_tensor_only import load, verify

LOG='b1997c13a1da5105b479c90843ba8e6d2ad38ca61555f10b85719efc22a4e549'
DB='6f39a72f91af89ac0e298cd3eae822743fc97bb514e8fbe313abec3b0b49536d'
SRC={'gaze_pointer.py': 'b070623305b626e4af3d85d81b79bddbadf2f87e3845685b8b4e22acba6b15d2', 'relation_discovery.py': '7a1f47162951aa845009faee584550dcddd2bcc08a50a06f254dc118e928ca3a'}
def pinned(file):
    p=Path(file); verify(p,SRC[file]); return ast.parse(p.read_text(),file)
def fn(t,name,nested=False):
    nodes=ast.walk(t) if nested else t.body
    return next(x for x in nodes if isinstance(x,ast.FunctionDef) and x.name==name)
def code(nodes,ns):
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<pinned-source-witness>','exec',
                 flags=__import__('__future__').annotations.compiler_flag),ns)

@torch.no_grad()
def controls():
    nav=pinned('gaze_pointer.py'); rel=pinned('relation_discovery.py')
    entry=fn(nav,'_record_pending_decision',True)
    # The fixture has no live external contracts. Replace the one import
    # by an empty pending_expressions stub; preserve the eviction loop verbatim.
    imports=[x for x in ast.walk(entry) if isinstance(x,ast.ImportFrom)]
    assert len(imports)==1 and imports[0].module=='scripts.ib_local.event_participation'
    for n in ast.walk(entry):
        if isinstance(n,ast.While):
            n.body=[x for x in n.body if x not in imports]
    e=dict(torch=torch,pending_expressions=lambda _e:[])
    code([entry],e)
    def calc(out_not_settled):
        a=OrderedDict((f'dec_out:{i}',dict(kind='out',settled=not out_not_settled)) for i in range(1,64))
        a['dec_in:64']=dict(kind='in',settled=False)
        closed=[]
        p=NS(_decision_seq=64,_pending_ledger=a,_max_pending_ledger=64,
             device=torch.device('cpu'),_close_return_trace=lambda row:closed.append(row['kind']))
        d=e['_record_pending_decision'](p,dict(kind='in',sampled=False),engine=NS(world=None))
        return dict(previous_input_retained='dec_in:64' in a,new_input_retained=d in a,closed_kind=closed)
    ledger=dict(out_unsettled=calc(True),out_settled_control=calc(False))
    assert ledger['out_unsettled']['previous_input_retained'] is False
    assert ledger['out_settled_control']['previous_input_retained'] is True

    env=dict(json=json,torch=torch,F=F,MAX_DISCOVERED_RELATIONS=32,COMP_WIDTH=16,COMP_RANK=2)
    code([fn(rel,k) for k in ('ensure_tables','_save_record','_next_comp_slot','_compose_features','_scope_mask')],env)
    with sqlite3.connect(':memory:') as db:
        a=NS(db=db);save=env['_save_record']
        save(a,dict(id='parent',status='revoked',touched_clock=1))
        save(a,dict(id='child',status='active',parent_ids=['parent'],touched_clock=2))
        for i in range(30):save(a,dict(id=f'filler:{i}',status='active',touched_clock=10+i))
        save(a,dict(id='new',status='active',touched_clock=100))
        kept=dict(db.execute('select id,payload from discovered_relations'))
    vac={'limit':len(kept),'parent_evicted':'parent' not in kept,'child_keeps_reference':json.loads(kept['child'])['parent_ids']}
    assert vac=={'limit':32,'parent_evicted':True,'child_keeps_reference':['parent']}
    starts=[2,0,4,6,8,10,12,14]
    vac['nonzero_fallback_control']=env['_next_comp_slot']([dict(comp_slot=i) for i in starts])
    assert vac['nonzero_fallback_control']==2

    def composed(v):
        b=torch.zeros(1,16,dtype=torch.float64);b[0,0]=v
        s=torch.tensor([[1.,0.]],dtype=torch.float64)
        return env['_compose_features'](s.new_zeros(1,0),b,s.new_zeros(1,2),s,s)
    x,y=composed(0),composed(1e-7)
    j=x.shape[-1]-4
    center=torch.zeros_like(x);center[0,j]=.05
    normal=torch.zeros_like(x);normal[0,j]=1
    record=dict(mu_in=torch.zeros_like(x).flatten().tolist(),scope_cuts=[dict(center=center.flatten().tolist(),normal=normal.flatten().tolist())])
    numerical=dict(buffer_delta=1e-7,p_cond_cross_delta=float((y-x)[0,j]),first_scope=bool(env['_scope_mask'](x,record)[0]),second_scope=bool(env['_scope_mask'](y,record)[0]))
    assert numerical['first_scope'] is False and numerical['second_scope'] is True
    return dict(credit_eviction=ledger,physical_retirement=vac,numerical_gate=numerical)

def audit(logs,archive):
    verify(logs,LOG);verify(archive,DB)
    with zipfile.ZipFile(logs) as z:
        q=[json.loads(l) for l in z.read('metrics.jsonl').splitlines()]
        m=json.loads(z.read('last.metadata.json'))
    hz=m['config']['unified_world_port']['event_horizon_ledger']
    def span_summary(rows):
        return dict(n=len(rows),span_counts=dict(Counter(len(r['event_world']['consumption_ids']) for r in rows)),
                    logged_shared_support=sum('shared_support' in (r.get('selective_inheritance') or {}) for r in rows))
    receive=[r for r in q if (r.get('event_world') or {}).get('phase')=='receive']
    mother=[r for r in receive if any(x.get('speaker_id')=='mother' for x in r['world'].get('received_messages',[]))]
    age=[]; kinds=Counter()
    for r in receive:
        w=r['event_world'];current=w['attention_decision']['decision_id']
        for x in w['credit_results']:
            k=x['decision_id'];n=x['application_status']
            kinds[(n,k==current,k.split(':')[0])]+=1
            if n=='missing_decision':age.append(int(current.split(':')[-1])-int(k.split(':')[-1]))
    assert kinds=={('applied',True,'dec_in'):98,('missing_decision',False,'dec_in'):338}
    d=load(); assert d['cycle']==16351
    st=d['gaze_dynamic_state']; ledger=dict(st['pending_ledger'])
    types=Counter((r.get('kind'),bool(r.get('settled')),r.get('operation')) for r in ledger.values())
    max_in=max(int(r.split(':')[-1]) for r in ledger)
    ages=[max_in-int(k.split(':')[-1]) for k,x in ledger.items() if x['kind']=='out' and not x.get('settled')]
    with sqlite3.connect(archive.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        records={i:(s,json.loads(p)) for i,s,p in db.execute('select id,status,payload from discovered_relations')}
    active={k:p for k,(s,p) in records.items() if s=='active'}
    blocked={i for i,r in active.items() if set(r.get('parent_ids') or [])-active.keys()}
    zero={i for i,r in active.items() if r.get('comp_slot')==0}
    return dict(credit=tuple(dict(status=k[0],current=k[1],kind=k[2],n=v) for k,v in sorted(kinds.items())),
                missing_id_distance=dict(min=min(age),median=statistics.median(age),max=max(age)),
                checkpoint_pending_rows=len(ledger),
                checkpoint_pending=tuple(dict(kind=k[0],settled=k[1],operation=k[2],n=v) for k,v in sorted(types.items())),
                oldest_unsettled_out_decision_sequence_distance=max(ages),
                receive=span_summary(receive), receive_with_mother=span_summary(mother),
                horizon_retained_lengths={k:len(hz[k]) for k in ('reconciled','last_donor')},
                active_slots=dict(sorted(Counter(r.get('comp_slot') for r in active.values()).items())),
                slot_zero_blocked_count=len(zero&blocked),
                disc_rel_22_present_at_endpoint='disc_rel:22' in records)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('logs',type=Path);p.add_argument('archive',type=Path);args=p.parse_args()
    print(json.dumps(dict(cycle=16351,controlled=controls(),**audit(args.logs,args.archive)),indent=2,ensure_ascii=False))
