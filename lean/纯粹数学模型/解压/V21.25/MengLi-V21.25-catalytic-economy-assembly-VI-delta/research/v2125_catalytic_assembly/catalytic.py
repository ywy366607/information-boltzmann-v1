"""V21.25: exact shared component organizations for V21.24's factor Jets.
No extra evidence/posterior; optional organization admission and bounded LRU.
The original run is loaded into a private module; only its factor evaluator is
injected. The old live carrier, policy, tickets, credit, and wallet are unchanged.
"""
import sys,importlib.util,json,gzip,time,hashlib
from collections import Counter,OrderedDict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent
OLD=ROOT/'research/v2124_credit_assembly/credit_assembly.py'

def instance():
    spec=importlib.util.spec_from_file_location('_v2125_private_credit',OLD)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

C=instance();N=C.N;K=C.K;B=C.S.BYTES;CAP=32
MODES=('cold','whole','shared','admit')

class Compiler:
    def __init__(self,mode,cap=CAP,diagnostic=True):
        if mode not in MODES or cap<4:raise ValueError('mode/cap')
        self.mode=mode;self.cap=cap;self.cache=OrderedDict();self.probation=OrderedDict();self.work=Counter();self.peak=0
        # Only diagnostics, never consulted for admission or choice.
        self.seen=set() if diagnostic else None
    def size(self):return len(self.cache)*(4 if self.mode=='whole' else 1)
    def unpack(self,m):
        self.work['decodes']+=1
        return np.unpackbits(np.frombuffer(m.to_bytes(B,'little'),np.uint8),bitorder='little')[:N]
    def insert(self,key,value,weight):
        while self.size()+weight>self.cap:
            self.cache.popitem(last=False);self.work['evictions']+=1
        self.cache[key]=value;self.work['births']+=1;self.work['birth_blocks']+=weight;self.peak=max(self.peak,self.size())
    def mask(self,m,key):
        self.work['lookups']+=1
        if m in self.cache:
            v,origin=self.cache[m];self.cache.move_to_end(m);self.work['hits']+=1
            if key!=origin:self.work['cross_factor_hits']+=1
            return v
        v=self.unpack(m)
        if self.mode=='admit':
            # Pay formation only after a second observed demand; bounded admission metadata.
            self.work['admission_checks']+=1
            if m not in self.probation:
                if len(self.probation)>=2*self.cap:self.probation.popitem(last=False)
                self.probation[m]=None;return v
            del self.probation[m]
        self.insert(m,(v,key),1);return v
    def masks(self,f):
        key=f.masks;self.work['calls']+=1;old=self.work['decodes'];cross0=self.work['cross_factor_hits']
        if self.mode=='cold':
            self.work['decodes']+=4
            m=np.unpackbits(np.frombuffer(b''.join(x.to_bytes(B,'little') for x in key),np.uint8).reshape(4,B),axis=1,bitorder='little')[:,:N]
        elif self.mode=='whole':
            self.work['lookups']+=1
            if key in self.cache:
                m=self.cache[key];self.cache.move_to_end(key);self.work['hits']+=4
            else:
                self.work['decodes']+=4
                m=np.unpackbits(np.frombuffer(b''.join(x.to_bytes(B,'little') for x in key),np.uint8).reshape(4,B),axis=1,bitorder='little')[:,:N]
                self.insert(key,m,4)
        else:m=np.stack([self.mask(x,key) for x in key])
        self.work['resident_block_calls']+=self.size()
        if self.seen is not None and key not in self.seen:
            self.seen.add(key);self.work['novel_factors']+=1
            # Whole tuple has never been seen in this life. Compare deleting prior
            # organizations at this entrance to the identical cold evaluator.
            d=self.work['decodes']-old;self.work['novel_decodes']+=d
            self.work['novel_saved']+=4-d
            self.work['novel_cross_reuse']+=int(self.work['cross_factor_hits']>cross0)
            self.work['novel_cross_hits']+=self.work['cross_factor_hits']-cross0
            self.work['novel_isolated_unique']+=len(set(key))
            if self.mode=='shared':self.work['novel_prior_saved']+=len(set(key))-d
        return m
    def jet(self,f,theta):
        m=C.sigmoid(theta)[1:];z=f.n/N;mask=self.masks(f)
        l=np.r_[z,(m[:,None]*mask+(1-m[:,None])*z).ravel()];dl=np.zeros((K,len(l)))
        for c in range(4):dl[c+1,1+c*N:1+(c+1)*N]=m[c]*(1-m[c])*(mask[c]-z)
        return l,dl
    def metrics(self):
        w=dict(self.work);w['peak_blocks']=self.peak;w['peak_numeric_bytes']=self.peak*N
        w['metadata_bound_entries']=self.cap+2*self.cap if self.mode=='admit' else self.cap
        return w

def run(mode,policy,seed,variant,diagnostic=True):
    mod=instance();org=Compiler(mode,diagnostic=diagnostic)
    mod.factor_jet=org.jet # dependency injection inside private module only
    t=time.perf_counter();meta,rows=mod.run(policy,seed,variant);elapsed=time.perf_counter()-t
    # Original results and trajectory are untouched, work is separate.
    return meta,rows,org.metrics(),elapsed

def canon(x):return json.loads(json.dumps(x))
def main():
    C.A.torch.set_num_threads(1);out=[]
    # Full original 10 paired seeds, both fixed-model and actual post-use learning.
    for policy in ([sys.argv[1]] if len(sys.argv)>1 else ('prior','credit2')):
        hist=json.load(gzip.open(C.HERE/(policy+'.json.gz')));ref={(m['variant'],m['seed']):(m,r) for m,r in hist}
        for mode in MODES:
            for (variant,seed),old in ref.items():
                meta,rows,w,t=run(mode,policy,seed,variant)
                assert canon((meta,rows))==canon(old),(mode,policy,seed)
                out.append(dict(mode=mode,policy=policy,variant=variant,seed=seed,tasks=meta['tasks'],receipts=meta['receipts'],cost=meta['cost'],work=w,seconds=t,trace_sha=hashlib.sha256(json.dumps(canon((meta,rows)),separators=(',',':')).encode()).hexdigest()))
            print(policy,mode,flush=True)
        (HERE/('results_'+policy+'.json')).write_text(json.dumps([x for x in out if x['policy']==policy],indent=2))
    print('flows',len(out),'tasks',sum(x['tasks'] for x in out),'receipts',sum(x['receipts'] for x in out))
if __name__=='__main__':main()
