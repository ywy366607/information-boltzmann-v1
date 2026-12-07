"""Read-only, CPU replay of MengLi 16351. Python 3.12, numpy, PyTorch 2.8 CPU.

Run from a scratch directory with the verified SQLite and logs ZIP from:
https://github.com/ywy366607/information-boltzmann-v1/releases/tag/checkpoint-old-body-16351-20261207

Also place relation_discovery.py, causal_relation_program.py, and
shared_relation_basis.py there from scripts/ib_local/ at commit
731365146bdf95359a62cb24a5fd50581545a800. Use only these reviewed source
files. Extract last.pt.gz to a .pt file, and set MENGLI_CHECKPOINT to it.
The script does not run the body, load its custom classes, or write to the archive.
Older episodes are replayed with final weights and rules, not historical weights.
The paired rerun compares whole-cohort batching with fixed 256-row batches.
"""
import os, importlib, ast, glob, json, sqlite3, hashlib
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import numpy as np, torch
from torch.nn import functional as F
from shared_relation_basis import NativeRelationBasis
P=os.environ.get('MENGLI_CHECKPOINT', '/tmp/mengli-16351-ct.pt')
def verify(path, expected):
 with open(path,'rb') as f:
  if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
   raise ValueError('unexpected digest: '+Path(path).name)

def load():
 verify(P,'362423892f60796187ce42a903b50701d82b0b163f0112958e11ee61b4003c67')
 allow=[]
 for name in torch.serialization.get_unsafe_globals_in_checkpoint(P):
  mod,a=name.rsplit('.',1)
  if name.startswith('scripts.ib_local.'):
   c=type(a,(),{'__new__':lambda cls,*a,**k:object.__new__(cls)})
   allow.append((c,name))
  elif mod in ('numpy._core.multiarray','numpy','numpy.random._pickle','numpy.random.bit_generator','numpy.random._pcg64','torch.return_types','builtins'):
   allow.append((getattr(importlib.import_module(mod),a),name))
 allow += list({type(np.dtype(t)) for t in ('bool','uint8','int32','int64','float16','float32','float64','object','uint64','uint32','int16')})
 with torch.serialization.safe_globals(allow):
  return torch.load(P,map_location='cpu',weights_only=True,mmap=True)

def defs(path,names,env):
 parsed=ast.parse(open(path).read(),path)
 selected=[n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name in names]
 assert set(names)=={f.name for f in selected}
 exec(compile(ast.Module(body=selected,type_ignores=[]),path,'exec'),env)

@torch.no_grad()
def main():
 torch.set_num_threads(int(os.environ.get('MENGLI_THREADS','1')))
 d=load(); w=d['model']; assert d['cycle']==16351
 mode=os.environ.get('MENGLI_SLOT_CASE','baseline')
 if mode not in ('baseline','float64','source_axis_plus_1e-6'): raise ValueError('unknown sensitivity case')
 tdtype=torch.float64 if mode=='float64' else torch.float32
 if mode!='baseline':
  w={k:v.to(dtype=tdtype) for k,v in w.items() if k.startswith(('encoder.','long_predictor.0.','relation_basis.'))}
 scope=dict(torch=torch,F=F,COMP_WIDTH=16,COMP_RANK=2,Revision=SimpleNamespace(OPERATOR_GEOMETRY=14),revision_of=lambda m:d['config']['shared_revision_learning']['schema'])
 defs('causal_relation_program.py',['relation_features','_modulated_basis_active'],scope)
 defs('relation_discovery.py',['even_tangent_features','_scope_mask','_compose_features','evaluate_relations','_body_mother_prior'],scope)
 M=SimpleNamespace()
 M.encoder=lambda x:F.linear(x,w['encoder.weight'])
 def linear(p):
  return lambda x:F.linear(x,w[p+'.weight'],w.get(p+'.bias'))
 # Only even_tangent_features uses the first layer; it reads its saved weight directly.
 M.long_predictor=[SimpleNamespace(weight=w['long_predictor.0.weight'],bias=w['long_predictor.0.bias'])]
 M.relation_basis=NativeRelationBasis(128).to(dtype=tdtype)
 M.relation_basis.load_state_dict({k.removeprefix('relation_basis.'):v for k,v in w.items() if k.startswith('relation_basis.')})
 archives=glob.glob('*.sqlite')
 if len(archives)!=1: raise ValueError('place exactly one SQLite archive in the current folder')
 archive=Path(archives[0]).resolve()
 verify(archive,'6f39a72f91af89ac0e298cd3eae822743fc97bb514e8fbe313abec3b0b49536d')
 db=sqlite3.connect(archive.as_uri()+'?mode=ro&immutable=1',uri=True)
 schema=json.loads(db.execute("select value from meta where key='schema'").fetchone()[0])
 off=0; layouts={}
 for k, v in sorted(schema.items()):
  dtype=np.dtype(v['dtype']); shape=v['shape']; n=int(np.prod(shape)); layouts[k]=(dtype,n,off); off+=dtype.itemsize*n
 def unpack(b,k):
  dt,n,o=layouts[k];return np.frombuffer(b,dt,count=n,offset=o).copy()
 R=[json.loads(p) for p, in db.execute("select payload from discovered_relations where status='active' order by created_clock,id")]
 ids={r['id'] for r in R}
 disabled={r['id'] for r in R if not set(r.get('parent_ids',[]))<=ids}
 P=[]; archived=[]
 for e,stamp,b in db.execute('select id,stamp,payload from episodes order by id'):
  assert len(b)==off
  if int(unpack(b,'count')[0])==1 and bool(unpack(b,'mother_valid')[0]) and int(unpack(b,'mother_stamp')[0])==int(unpack(b,'last_write')[0]):
   P.append((e,stamp,*(unpack(b,k) for k in ('source','action','mother_next'))))
  archived.append((e,stamp,*(unpack(b,k) for k in ('source','action','mother_next'))))

 ev=scope['evaluate_relations']
 alt=[dict(r,comp_slot=-1) if r['id'] in disabled else r for r in R]
 results={}
 keep={p[0] for p in P}
 cases=((P,len(P),'cohort_all_at_once'),(P,256,'cohort_batch_256'),(archived,256,'full_archive_batch_256_then_filter')) if mode=='baseline' else ((P,256,'cohort_batch_256'),)
 for dataset,batch,label in cases:
  X=[torch.from_numpy(np.stack([p[i] for p in dataset])).to(dtype=tdtype) for i in (2,3)]
  deltas=[]
  for j in range(0,len(dataset),batch):
   s,a=[M.encoder(x[j:j+batch]) for x in X]
   if mode=='source_axis_plus_1e-6': s[:,0] += 1e-6
   old=ev(M,R,s,a); new=ev(M,alt,s,a)
   deltas.append((old-new).abs().amax(-1).cpu())
  delta=torch.cat(deltas)[torch.tensor([p[0] in keep for p in dataset])]
  assert len(delta)==len(P) and bool(torch.isfinite(delta).all())
  results[label]={'changed':{str(t):int((delta>t).sum()) for t in (0.,1e-7,1e-6,1e-3)},
                       'maximum':float(delta.max()),'worst_episode':P[int(delta.argmax())][0]}
 out={'cycle':16351,'episodes':len(P),'blocked':len(disabled),
      'threads':torch.get_num_threads(),'torch':str(torch.__version__),'paired_results':results}
 if mode!='baseline':out['mode']=mode
 print(json.dumps(out,indent=2))

if __name__=='__main__': main()
