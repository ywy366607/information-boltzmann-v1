"""Finite relation grammar on actual V20.2 gate-Jets. Observation proposes;
formal polynomial identity in the declared generator (not sample fit) admits.
No direction-specific sharing rule in the macro representation.
"""
from pathlib import Path
import sys,itertools,json,hashlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v2134_generated_credit'))
import growth as G
from growth import P,U,H,D,SAFE,EDIT,CAP,np,torch,array,read,pack,sha,BASE_RAW,key,bits
import sympy as sp
N=H*D*D*8
FEE=24
# declared expression graph: normalized key and value fixed under the two gate offsets.
a,b,I,K,V=sp.symbols('a b I K V')
GATES=(a,b);BASE=(a*(I-b*K),b*V)
DERIV=tuple(tuple(sp.diff(e,g)*g*(1-g) for g in GATES) for e in BASE)
GRAMMAR=tuple(sorted(itertools.product((-1,0,1),repeat=3),key=lambda c:(sum(abs(x) for x in c),c)))
MODEL=sha(pack(dict(base=list(map(str,BASE)),gates=list(map(str,GATES)),grammar=GRAMMAR,sources={p:sha((HERE.parent/p).read_bytes()) for p in ('v202_jet/jet.py','v2134_generated_credit/growth.py','v2130_durable_credit/living.py','v2129_living_boundary/runtime.py','v2135_relational_compiler/discover.py')})).encode())

def coeff(c,a,b):return c[0]+c[1]*a+c[2]*b

def certify(block,direction,c):
    """Entrywise identity over a polynomial ring with independent I,K,V.
    Stronger than checking a batch of normalized keys; no division by A.
    Only homogeneous A obeys the product cocycle under macro composition.
    """
    if block not in (0,1) or direction not in (0,1) or tuple(c) not in GRAMMAR:return False
    return sp.Poly(DERIV[block][direction]-coeff(c,a,b)*BASE[block],a,b,I,K,V).is_zero

def local_dense(source,prev,byte,theta):
    """Historical torch implementation, used for discovery, not a fitted oracle."""
    raw=P.raw(source,prev,byte,theta);basis=torch.from_numpy(np.vstack([np.zeros((2*D,2)),np.eye(2)]));op=P.local_jet(raw,basis)
    return tuple(x.numpy()[0] for x in op)

def discover(source,prev,data,theta):
    # Actual settled packet only. Test all four block/direction pairs.
    av,bv=1/(1+np.exp(-(BASE_RAW+theta+np.array([4.,0.]))));observations=[]
    for byte in data:
        observations.append(local_dense(source,prev,byte,theta));prev=byte
    candidates=[];rules={};checks=0;proofs=0
    for block in range(2):
        for direction in range(2):
            matched=[];proved=[]
            for c in GRAMMAR:
                scalar=coeff(c,av,bv);checks+=1
                if all(np.max(np.abs(x[block+2][:,direction]-scalar*x[block]))<=1e-12 for x in observations):
                    matched.append(c);proofs+=1
                    if certify(block,direction,c):proved.append(c)
            # Generic closure contract: d(AC) = dA C + A dC.
            # B' = BC+E has independent additions; no generic scalar closure.
            chosen=proved[0] if block==0 and proved else None
            if chosen is not None:rules[direction]=chosen
            candidates.append(dict(block=block,direction=direction,matches=matched,proved=proved,chosen=chosen,closure='product' if block==0 else 'affine_sum_not_admitted'))
    return rules,dict(model=MODEL,observed_bytes=len(data),candidate_checks=checks,polynomial_checks=proofs,candidates=candidates)

def local(source,prev,byte,theta,rules):
    k,v,av,bv=G.factors(source,prev,byte,theta);kk=k[:,:,None]*k[:,None,:];vk=v[None,:,None]*k[:,None,:];I0=np.eye(D);Q=I0-bv*kk;A=av*Q;B=bv*vk
    # Generic derivative construction on basis gate directions; only evaluate
    # the unshared dA blocks. dB always retained (affine composition).
    da=(av*(1-av),0.);db=(0.,bv*(1-bv));dA=tuple(float(coeff(rules[d],av,bv)) if d in rules else da[d]*Q-av*db[d]*kk for d in range(2));dB=tuple(db[d]*vk for d in range(2))
    return A,B,dA,dB

def ident(rules):
    A=np.broadcast_to(np.eye(D),(H,D,D)).copy();z=np.zeros_like(A)
    return A,z,tuple(0. if d in rules else z.copy() for d in range(2)),(z.copy(),z.copy())

def scalar(x):return np.ndim(x)==0

def matrix(x,A):return x*A if scalar(x) else x

def compose(x,y):
    A,B,DA,DB=x;C,E,DC,DE=y;bc=B@C;dA=[];dB=[];products=2
    for u,v,w,z in zip(DA,DC,DB,DE):
        if scalar(u) and scalar(v):dA.append(u+v)
        else:dA.append(matrix(u,A)@C+A@matrix(v,C));products+=2
        if scalar(v):dB.append(w@C+v*bc+z);products+=1
        else:dB.append(w@C+B@v+z);products+=2
    return (A@C,bc+E,tuple(dA),tuple(dB)),products

def apply(S,J,x):
    A,B,DA,DB=x;sa=S@A;out=[];products=1
    for d,(u,v) in enumerate(zip(DA,DB)):
        out.append(J[:,d]@A+(u*sa if scalar(u) else S@u)+v);products+=1+int(not scalar(u))
    return sa+B,np.stack(out,axis=1),products

def encode(x):
    A,B,DA,DB=x;mask=sum(1<<i for i,v in enumerate(DA) if scalar(v));return bytes([mask])+b''.join(array(v) for v in (A,B,*DA,*DB))

def decode(buf):
    mask=buf[0];assert mask<4;at=1;out=[]
    for i in range(6):
        n=8 if 2<=i<=3 and mask&(1<<(i-2)) else N;assert at+n<=len(buf);x=read(buf[at:at+n],(1,) if n==8 else (H,D,D));out.append(float(x[0]) if n==8 else x);at+=n
    assert at==len(buf);return out[0],out[1],tuple(out[2:4]),tuple(out[4:6])

class Body(G.Growth):
    def __init__(self,path):
        super().__init__(path);self.c.executescript('''CREATE TABLE IF NOT EXISTS compiler(id INTEGER PRIMARY KEY CHECK(id=1),arm TEXT,rule TEXT,certificate TEXT,origin TEXT,model TEXT,discovery_fee INTEGER NOT NULL);CREATE TABLE IF NOT EXISTS compiler_ops(ticket TEXT PRIMARY KEY,mask INTEGER,products INTEGER,composes INTEGER,applies INTEGER,bytes INTEGER);''')
    def init(self,uid='body',wallet=CAP,mode='auto',discovery_fee=FEE):
        if mode not in ('auto','cut','cold') or type(discovery_fee) is not int or discovery_fee<0:raise ValueError('compiler init')
        super().init(uid,wallet,'full');self.c.execute('INSERT INTO compiler VALUES(1,?,NULL,NULL,NULL,?,?)',(mode,MODEL,discovery_fee))
    def rules(self):
        x=self.c.execute('SELECT * FROM compiler').fetchone()
        if x['model']!=MODEL:raise ValueError('generator version mismatch; cannot transport certificate')
        return {} if x['arm']!='auto' or x['rule'] is None else {int(k):v for k,v in json.loads(x['rule']).items()}
    def probe(self,t,q,data,r,oldS,prefront,refund,grad,p):
        # Invoked in inherited commit after real evidence arrives. Inspect only
        # one actual packet; reserve fee + edit before any search. New rule is
        # available only to subsequent packets, no rewrite of prior slot data.
        z=dict(reason='compiler_idle',inspect=0,fee=0,birth=0);x=self.c.execute('SELECT * FROM compiler').fetchone()
        if x['arm']=='cold' or x['certificate'] is not None:return grad,z,None
        fee=x['discovery_fee']
        if r['wallet']+refund-SAFE-EDIT<fee:z['reason']='compiler_budget';return grad,z,None
        th=np.array(json.loads(self.c.execute('SELECT theta FROM frozen WHERE ticket=?',(t,)).fetchone()[0]));rules,cert=discover(q['source'],q['prev'],data,th)
        self.c.execute('UPDATE compiler SET rule=?,certificate=?,origin=? WHERE id=1',(pack(rules),pack(cert),t));z.update(reason='compiler_certified' if rules else 'compiler_no_rule',inspect=fee,certificate=cert,rules={str(k):v for k,v in rules.items()});return grad,z,None
    def refine(self,t,q,data,theta,Q):
        assert np.array_equal(Q,np.eye(2));rules=self.rules();c=self.c.execute('SELECT * FROM chain').fetchone();S=read(c['S'],(H,D,D));J=read(c['J'],(H,2,D,D));front=c['front'];op=ident(rules);products=composes=applies=work=0;prev=q['prev']
        for byte in data:
            op,n=compose(op,local(q['source'],prev,byte,theta,rules));products+=n;composes+=1;work+=2;prev=byte
        slot=self.c.execute('SELECT * FROM slot WHERE ticket=?',(t,)).fetchone();assert slot is not None and slot['op'] is None;seq=slot['seq'];late=int(self.c.execute('SELECT COUNT(*) FROM slot WHERE seq>? AND op IS NOT NULL',(seq,)).fetchone()[0]>0)
        blob=encode(op);self.c.execute('UPDATE slot SET op=? WHERE ticket=?',(blob,t));rows=list(self.c.execute('SELECT * FROM slot ORDER BY seq'))
        if c['compact']:
            merged=[]
            for row in rows:
                row=dict(row)
                if merged and row['op'] is not None and merged[-1]['op'] is not None:
                    left=merged[-1];assert left['endseq']+1==row['seq'];op,n=compose(decode(left['op']),decode(row['op']));products+=n;composes+=1;work+=1;left['op']=encode(op);left['endseq']=row['endseq'];self.c.execute('UPDATE slot SET op=?,endseq=? WHERE seq=?',(left['op'],left['endseq'],left['seq']));self.c.execute('DELETE FROM slot WHERE seq=?',(row['seq'],))
                else:merged.append(row)
            rows=merged
        for row in rows:
            if row['op'] is None:break
            assert row['seq']==front+1;S,J,n=apply(S,J,decode(row['op']));products+=n;applies+=1;work+=1;front=row['endseq']
        self.c.execute('UPDATE chain SET front=?,S=?,J=? WHERE id=1',(front,array(S),array(J)));self.c.execute('DELETE FROM slot WHERE seq<=?',(front,));tail=[row for row in rows if row['seq']>front]
        for row in tail:
            if row['op'] is not None:S,J,n=apply(S,J,decode(row['op']));products+=n;applies+=1;work+=1
        assert work<=P.reserve(q['n']);size=sum(len(row['op'] or b'') for row in tail);self.c.execute('INSERT INTO refine VALUES(?,?,?,?,?,?,?)',(t,work,work*P.WORK,late,len(tail),front,size));self.c.execute('INSERT INTO compiler_ops VALUES(?,?,?,?,?,?)',(t,blob[0],products,composes,applies,len(blob)));return S,J,work
    def report(self):
        z=super().report();r=self.c.execute('SELECT * FROM compiler').fetchone();x=self.c.execute('SELECT COALESCE(SUM(products),0),COALESCE(SUM(composes),0),COALESCE(SUM(applies),0),COALESCE(SUM(mask!=0),0) FROM compiler_ops').fetchone();z.update(compiler=dict(arm=r['arm'],discovery_fee=r['discovery_fee'],origin=r['origin'],rule=json.loads(r['rule']) if r['rule'] is not None else None,products=x[0],composes=x[1],applies=x[2],compressed_packets=x[3]));return z
