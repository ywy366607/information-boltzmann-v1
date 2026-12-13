"""V21.32: exact sealed-boundary credit release and paid reopen.
Directly inherit Causal.refine, durable port and ledger. Fee model declared.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v2131_causal_continuation'))
import causal as C
from causal import *
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v205_future'))
from future import gramian
HORIZON=3; GAMMA=.9; RATIO=.10; PLAN_FEE=7; SWITCH_FEE=1

def forecast(contexts,theta):
    # Seven equally weighted historical public source/previous-byte contexts.
    # Frozen iid model; not an actual future sequence and no future bytes consulted.
    contexts=(contexts*7)[:7];ks=np.stack([key(s,p) for s,p in contexts]);a=1/(1+np.exp(-(BASE_RAW[0]+theta[0]+4)));b=1/(1+np.exp(-(BASE_RAW[1]+theta[1])))
    A=a*(np.eye(D)-b*ks[...,None]*ks[...,None,:]);T=np.stack([[np.kron(np.eye(D),m.T) for m in row] for row in A]).transpose(1,0,2,3)[None]
    # Per-head squared logit contributions summed; upper bounds squared joint logits
    # after multiplying by H (Cauchy). This is old tangent transport only.
    M=np.mean(ks[...,None]*ks[...,None,:],axis=0)*4/H
    O=np.stack([np.kron(np.eye(D),m) for m in M])[None];P=np.full((1,7,7),1/7)
    return tuple(torch.from_numpy(x) for x in (T,P,O)),a

def score_bounds(J,G,O,a,h):
    j=J.reshape(H,2,-1)
    lower=np.einsum('hki,hij,hkj->k',j,G,j)
    lam=np.linalg.eigvalsh(O.numpy()[0])[:,-1];norm=np.sum(j*j,axis=-1)
    rem=sum((GAMMA*a*a)**i for i in range(h+1,HORIZON+1));upper=lower+rem*np.sum(lam[:,None]*norm,axis=0)
    return lower,upper

def bounds(J,model,a,h):
    T,P,O=model;return score_bounds(J,gramian(T,P,O,h,GAMMA)[0,:,0].numpy(),O,a,h)

def extend_gramian(G,model):
    T,P,O=model;pulled=T.transpose(-1,-2)@G@T
    return O[:,:,None]+GAMMA*torch.einsum('nqj,nhjxy->nhqxy',P,pulled)

class Paid(C.Causal):
    def __init__(self,path):
        super().__init__(path)
        self.c.executescript("CREATE TABLE IF NOT EXISTS lease(seq INTEGER PRIMARY KEY AUTOINCREMENT,version INTEGER,kind TEXT,fee INTEGER,detail TEXT);")
    def charge(self,kind,fee,detail):
        r,_=self.state();assert fee>=0 and r['wallet']-fee>=SAFE
        self.c.execute('UPDATE body SET wallet=wallet-? WHERE id=1',(fee,));self.c.execute('INSERT INTO ledger(kind,delta) VALUES(?,?)',(kind,-fee));self.c.execute('INSERT INTO lease(version,kind,fee,detail) VALUES(?,?,?,?)',(r['version'],kind,fee,pack(detail)))
    def sealed(self):return self.c.execute('SELECT COUNT(*) FROM slot').fetchone()[0]==0
    def contexts(self):
        r=self.c.execute("SELECT request,reply FROM ticket WHERE status='ok' ORDER BY settled_version DESC LIMIT 1").fetchone()
        if r is None:return [('none',-1)]
        q=json.loads(r['request']);data=bytes.fromhex(json.loads(r['reply'])['data']);return [(q['source'],p) for p in ([q['prev']]+list(data[:-1]))[-7:]]
    def reopen_cost(self):
        n,count=self.c.execute("SELECT COALESCE(SUM(n),0),COUNT(*) FROM events").fetchone();return 2*(2*n+count)+SWITCH_FEE
    def switch(self,target,keep=0,crash=None):
        self.c.execute('BEGIN IMMEDIATE')
        try:
            r,S=self.state();m,theta,J,Q=self.medium();old=m['mode'];assert target in ('rank1','full') and old in ('rank1','full')
            if not self.sealed():self.c.rollback();return 'pending'
            if old==target:self.c.rollback();return 'same'
            fee=SWITCH_FEE if target=='rank1' else self.reopen_cost()
            if r['wallet']-fee<SAFE+keep:self.c.rollback();return 'budget'
            if target=='rank1':new=J[:,1:2].copy()
            else:
                # Read only actual settled immutable receipt logs in original issue order.
                # Reconstruct omitted alpha direction, not a zero-padded history.
                Q1=np.eye(2)[:,[0]];s=np.zeros_like(S);j=np.zeros((H,1,D,D));work=0
                for x in self.c.execute('SELECT ticket.request,ticket.reply,frozen.theta FROM ticket JOIN frozen ON frozen.ticket=ticket.id ORDER BY ticket.rowid'):
                    q=json.loads(x['request']);e=json.loads(x['reply']);data=bytes.fromhex(e['data']);op,w=compile_packet(q['source'],q['prev'],data,np.array(json.loads(x['theta'])),Q1);s,j=apply(s,j,op);work+=w+1
                assert 2*work+SWITCH_FEE==fee;np.testing.assert_allclose(s,S,atol=2e-11,rtol=0);new=np.concatenate([j,J],axis=1)
            self.charge('rank',fee,dict(old=old,new=target,old_bytes=J.nbytes,new_bytes=new.nbytes,state=sha(array(S)),trace=sha(array(new))))
            self.c.execute('UPDATE medium SET mode=?,J=? WHERE id=1',(target,array(new)));self.c.execute('UPDATE chain SET J=? WHERE id=1',(array(new),));die('rank-before',crash);self.c.commit();die('rank-after',crash);return 'changed'
        except BaseException:self.c.rollback();raise
    def inspect(self,kind='interval',keep=0):
        # V21.7 principle: only spend on finer bounds when the current comparison
        # is not resolved. Pay before computation. One transaction, no observations.
        self.c.execute('BEGIN IMMEDIATE')
        try:
            r,_=self.state();m,theta,J,Q=self.medium();assert m['mode']=='full' and self.sealed();ctx=self.contexts();history=[];decision='unresolved';model=None;G=None
            for h in range(HORIZON+1):
                if kind=='exact' and h!=HORIZON:continue
                # Incremental: one new DP level, retain the current computed Gramian
                # until comparison ends. Exact: pay all four levels at once.
                fee=PLAN_FEE*(h+1 if kind=='exact' else 1);r,_=self.state()
                if r['wallet']-fee<SAFE+keep:break
                self.charge('inspect',fee,dict(h=h,kind=kind,contexts=ctx));
                if model is None:model,a=forecast(ctx,theta)
                if kind=='exact':lo,hi=bounds(J,model,a,h)
                else:
                    T,P,O=model;G=O[:,:,None].expand(-1,-1,7,-1,-1).clone() if G is None else extend_gramian(G,model)
                    lo,hi=score_bounds(J,G[0,:,0].numpy(),O,a,h)
                history.append(dict(h=h,lo=lo.tolist(),hi=hi.tolist(),fee=fee))
                if hi[0]<=RATIO*lo[1]:decision='drop';break
                if lo[0]>RATIO*hi[1]:decision='keep';break
            self.c.execute('INSERT INTO lease(version,kind,fee,detail) VALUES(?,?,?,?)',(r['version'],'decision',0,pack(dict(kind=kind,contexts=ctx,history=history,decision=decision))));self.c.commit();return decision,history
        except BaseException:self.c.rollback();raise
    def issue(self,source,n,crash=None):
        if not 1<=n<=MAX:raise ValueError('size')
        self.c.execute('BEGIN IMMEDIATE')
        try:
            r,S=self.state();m,theta,J,Q=self.medium()
            if self.c.execute('SELECT COUNT(*) FROM slot').fetchone()[0]>=TAIL:raise ValueError('open continuation capacity')
            extra=TRACE*Q.shape[1]+EVAL*(m['shadow'] is not None);fee=BASE+BYTE*n+extra+reserve(n)*(1+Q.shape[1])
            if r['wallet']-fee<SAFE:raise ValueError('unaffordable')
            if self.c.execute("SELECT 1 FROM ticket WHERE source=? AND status='pending'",(source,)).fetchone():raise ValueError('same source pending')
            c=self.c.execute('SELECT * FROM cursor WHERE source=?',(source,)).fetchone();offset,prev=(c['offset'],c['prev']) if c else (0,-1)
            seq=self.c.execute('SELECT COUNT(*) FROM ticket').fetchone()[0]+1;t=f"{r['uid']}:{seq}";req=pack(dict(id=t,source=source,offset=offset,prev=prev,n=n,version=r['version']));p=predict(S,source,prev)
            shadow=None if m['shadow'] is None else pack(predict(read(m['shadow'],(H,D,D)),source,prev).tolist())
            self.c.execute('INSERT INTO ticket VALUES(?,?,?,?,?,?,NULL,NULL)',(t,source,req,pack(p.tolist()),fee,'pending'))
            self.c.execute('INSERT INTO frozen VALUES(?,?,?,?,?,?)',(t,pack(theta.tolist()),pack(dlogit(J,source,prev).tolist()),shadow,m['origin'],extra))
            self.c.execute('INSERT INTO slot VALUES(?,?,NULL,?)',(seq,t,seq))
            self.c.execute('UPDATE body SET wallet=wallet-? WHERE id=1',(fee,));self.c.execute('INSERT INTO ledger(kind,ticket,delta) VALUES(?,?,?)',('reserve',t,-fee));die('issue-before',crash);self.c.commit();die('issue-after',crash);return t
        except BaseException:self.c.rollback();raise
    def commit(self,port,t,crash=None):
        self.c.execute('BEGIN IMMEDIATE')
        try:
            x=self.c.execute('SELECT * FROM ticket WHERE id=?',(t,)).fetchone();y=port.receipt(t)
            if x is None or y is None or x['request']!=y['request']:raise ValueError('unmatched receipt')
            if x['status']!='pending':
                if x['reply']!=y['reply']:raise ValueError('conflicting duplicate')
                self.c.commit();return False
            f=self.c.execute('SELECT * FROM frozen WHERE ticket=?',(t,)).fetchone();q=json.loads(x['request']);e=json.loads(y['reply']);data=bytes.fromhex(e['data']);r,S=self.state();m,theta,J,Q=self.medium();before=theta.copy();oldS=S.copy()
            if e['id']!=t or e['request_hash']!=sha(x['request'].encode()) or len(data)>q['n'] or (e['status']=='ok')!=bool(data):raise ValueError('bad reply')
            # Past action's generator parameter is frozen at issue, not current theta.
            S,J,work=self.refine(t,q,data,np.array(json.loads(f['theta'])),Q)
            self.c.execute('UPDATE refine SET actual=? WHERE ticket=?',(work*(1+Q.shape[1]),t))
            refund=BYTE*(q['n']-len(data))+(reserve(q['n'])-work*WORK)*(1+Q.shape[1])
            new=r['version']+1;first=None;benefit=None;grad=None;fee=0;reason='empty';score=m['score'];credit_n=m['credit_n'];eligible=m['eligible'];shadow=m['shadow'];origin=m['origin']
            if data:
                p=np.array(json.loads(x['pred']));first=loss(p,data[0]);dl=np.array(json.loads(f['dlogit'])).reshape(Q.shape[1],D);grad=Q@(dl@(p-bits(data[0])))
                if f['shadow_pred'] is not None:
                    benefit=loss(np.array(json.loads(f['shadow_pred'])),data[0])-first;score=.9*score+.1*benefit;credit_n+=1
                self.c.execute('INSERT INTO cursor VALUES(?,?,?) ON CONFLICT(source) DO UPDATE SET offset=excluded.offset,prev=excluded.prev',(q['source'],q['offset']+len(data),data[-1]))
                if Q.shape[1]:shadow=array(oldS);origin=t
                # Lifecore: optional paid first-use evaluation, in the existing commit.
                if hasattr(self,'postuse_credit'):
                    self.postuse_credit(t,q,data,p)
                    r,_=self.state()  # the hook may have paid from the same wallet
                reason='fixed'
                if Q.shape[1]:
                    if q['version']==r['version']:eligible+=1
                    if q['version']!=r['version']:reason='stale'
                    elif m['mode']=='gated' and (eligible%LAG!=0 or score<=0):reason='gate'
                    elif hasattr(self,'admit_edit') and not self.admit_edit(t,eligible):reason='postgate'
                    elif r['wallet']+refund-EDIT<SAFE:reason='budget'
                    else:
                        candidate=np.clip(theta-RATE*np.clip(grad,-1,1),-BOUND,BOUND)
                        if np.array_equal(candidate,theta):reason='zero'
                        else:theta=candidate;fee=EDIT;reason='edit'
            self.c.execute('UPDATE body SET version=?,wallet=wallet+?,S=? WHERE id=1',(new,refund-fee,array(S)))
            self.c.execute('UPDATE medium SET theta=?,J=?,shadow=?,origin=?,score=?,credit_n=?,edits=edits+?,eligible=? WHERE id=1',(array(theta),array(J),shadow,origin,score,credit_n,int(fee>0),eligible))
            self.c.execute('UPDATE ticket SET status=?,reply=?,settled_version=? WHERE id=?',(e['status'],y['reply'],new,t));self.c.execute('INSERT INTO ledger(kind,ticket,delta) VALUES(?,?,?)',('refund',t,refund))
            if fee:self.c.execute('INSERT INTO ledger(kind,ticket,delta) VALUES(?,?,?)',('edit',t,-fee))
            self.c.execute('INSERT INTO events(ticket,version,loss,err,n,digest) VALUES(?,?,?,?,?,?)',(t,new,first,None,len(data),sha(array(S))))
            # prequential field is NULL: do not invent retrospective predictions.
            self.c.execute('INSERT INTO credit VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',(t,q['version'],new,f['origin'],benefit,None if grad is None else pack(grad.tolist()),pack(before.tolist()),pack(theta.tolist()),fee,reason,None,sha(array(J)),score))
            die('commit-before',crash);self.c.commit();die('commit-after',crash);return True
        except BaseException:self.c.rollback();raise
