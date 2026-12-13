"""Receipt-induced local credit purpose on V21.33, with exact common-source alpha replay."""
from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v2133_use_continuation'))
import use as U
P=U.P
from paid import np,torch,pack,sha,array,read,SAFE,CAP,H,D,die,BASE_RAW,BASE,BYTE,EDIT,RATE,BOUND,LAG,WORK,reserve,predict,dlogit,bits,loss,key
MODES=('base','full','local','dense','cut')
TAU=.003; INSPECT=1

def factors(source,prev,byte,theta):
    k=key(source,prev);v=2*bits(byte)-1;a,b=1/(1+np.exp(-(BASE_RAW+theta+np.array([4.,0.]))));return k,v,a,b

def step(S,J,source,prev,byte,theta):
    """One shared source: alpha injection = (1-a)*(S_next-B). No dense dA."""
    k,v,a,b=factors(source,prev,byte,theta);sk=(S@k[...,None]).squeeze(-1);jk=(J[:,0]@k[...,None]).squeeze(-1)
    w=b*v[None,:,None]*k[:,None,:];transport=a*(S-b*sk[:,:,None]*k[:,None,:]);N=transport+w
    return N,(a*(J[:,0]-b*jk[:,:,None]*k[:,None,:])+(1-a)*transport)[:,None]

class Growth(U.Use):
    def __init__(self,path):
        super().__init__(path);self.c.executescript('''CREATE TABLE IF NOT EXISTS growth_config(id INTEGER PRIMARY KEY CHECK(id=1),mode TEXT);CREATE TABLE IF NOT EXISTS growth(ticket TEXT PRIMARY KEY,detail TEXT);''')
    def init(self,uid='body',wallet=CAP,mode='local'):
        if mode not in MODES:raise ValueError('mode')
        super().init(uid,wallet,policy='retain' if mode=='full' else 'replay');self.c.execute('INSERT INTO growth_config VALUES(1,?)',(mode,))
    def mode(self):return self.c.execute('SELECT mode FROM growth_config').fetchone()[0]
    def recover_alpha(self,start,front):
        if self.mode()=='dense':return super().recover_alpha(start,front)
        s=np.zeros(U.SHAPE);j=np.zeros(U.JSHAPE);work=0
        if start:
            x=self.c.execute('SELECT * FROM archive WHERE front=?',(start,)).fetchone();assert sha(x['S']+x['J'])==x['digest'];s=read(x['S'],U.SHAPE);j=read(x['J'],U.JSHAPE)
        for x in self.c.execute('SELECT ticket.request,ticket.reply,frozen.theta FROM ticket JOIN frozen ON frozen.ticket=ticket.id WHERE ticket.rowid>? AND ticket.rowid<=? ORDER BY ticket.rowid',(start,front)):
            q=json.loads(x['request']);data=bytes.fromhex(json.loads(x['reply'])['data']);th=np.array(json.loads(x['theta']));prev=q['prev']
            for byte in data:s,j=step(s,j,q['source'],prev,byte,th);prev=byte
            work+=2*len(data)+1 # identical proxy fee, not claimed equal FLOPs
        return s,j,work
    def probe(self,t,q,data,r,oldS,prefront,refund,grad,p):
        """Called before current receipt is recorded; no future or audit labels."""
        z=dict(reason='disabled',front=prefront,signal=None,exact=None,work=0,start=0,origin=None,inspect=0,fee=0,birth=0,bytes=0)
        if self.mode() in ('base','full','shared_full'):return grad,z,None
        if q['version']!=r['version'] or prefront!=r['version']:z['reason']='unavailable_prefix';return grad,z,None
        # Require one last real write; preceding empty receipts do not create a source.
        x=self.c.execute("SELECT request,reply,frozen.theta FROM ticket JOIN frozen ON frozen.ticket=ticket.id WHERE ticket.rowid<=? AND ticket.status='ok' ORDER BY ticket.rowid DESC LIMIT 1",(prefront,)).fetchone()
        if x is None:z['reason']='no_source';return grad,z,None
        available=r['wallet']+refund-SAFE-EDIT
        if available<INSPECT:z['reason']='inspect_budget';return grad,z,None
        z['inspect']=INSPECT;available-=INSPECT
        last=json.loads(x['request']);raw=bytes.fromhex(json.loads(x['reply'])['data']);prev=raw[-2] if len(raw)>1 else last['prev'];k,v,a,b=factors(last['source'],prev,raw[-1],np.array(json.loads(x['theta'])))
        # Actual error pulls back through the last write's missing alpha source.
        src=(1-a)*(oldS-b*v[None,:,None]*k[:,None,:]);signal=float(dlogit(src[:,None],q['source'],q['prev'])[0]@(p-bits(data[0])));z['signal']=signal
        if abs(signal)<TAU:z['reason']='small';return grad,z,None
        work,start,origin=self.plan_use({'front':prefront},cut=self.mode()=='cut');cost=2*work+U.READOUT
        z.update(work=work,start=start,origin=origin)
        if available<cost:z['reason']='replay_budget';return grad,z,None
        s,j,w=self.recover_alpha(start,prefront);assert w==work;np.testing.assert_allclose(s,oldS,atol=3e-11,rtol=0);g=float(dlogit(j,q['source'],q['prev'])[0]@(p-bits(data[0])));grad=grad.copy();grad[0]=g
        z.update(reason='recovered',fee=cost,exact=g,bytes=(work-(prefront-start))//2);checkpoint=(s,j) if available-cost>=U.ARCHIVE else None
        if checkpoint is not None:z['birth']=U.ARCHIVE
        return grad,z,checkpoint
    def commit(self,port,t,crash=None):
        self.c.execute('BEGIN IMMEDIATE')
        try:
            x=self.c.execute('SELECT * FROM ticket WHERE id=?',(t,)).fetchone();y=port.receipt(t)
            if x is None or y is None or x['request']!=y['request']:raise ValueError('unmatched receipt')
            if x['status']!='pending':
                if x['reply']!=y['reply']:raise ValueError('conflicting duplicate')
                self.c.commit();return False
            f=self.c.execute('SELECT * FROM frozen WHERE ticket=?',(t,)).fetchone();q=json.loads(x['request']);e=json.loads(y['reply']);data=bytes.fromhex(e['data']);r,S=self.state();m,theta,J,Q=self.medium();before=theta.copy();oldS=S.copy();prefront=self.c.execute("SELECT front FROM chain").fetchone()[0]
            if e['id']!=t or e['request_hash']!=sha(x['request'].encode()) or len(data)>q['n'] or (e['status']=='ok')!=bool(data):raise ValueError('bad reply')
            # Past action's generator parameter is frozen at issue, not current theta.
            S,J,work=self.refine(t,q,data,np.array(json.loads(f['theta'])),Q)
            self.c.execute('UPDATE refine SET actual=? WHERE ticket=?',(work*(1+Q.shape[1]),t))
            refund=BYTE*(q['n']-len(data))+(reserve(q['n'])-work*WORK)*(1+Q.shape[1])
            new=r['version']+1;first=None;benefit=None;grad=None;fee=0;reason='empty';score=m['score'];credit_n=m['credit_n'];eligible=m['eligible'];shadow=m['shadow'];origin=m['origin']
            z=dict(reason='empty',inspect=0,fee=0,birth=0);checkpoint=None
            if data:
                p=np.array(json.loads(x['pred']));first=loss(p,data[0]);dl=np.array(json.loads(f['dlogit'])).reshape(Q.shape[1],D);grad=Q@(dl@(p-bits(data[0])))
                grad,z,checkpoint=self.probe(t,q,data,r,oldS,prefront,refund,grad,p)
                if f['shadow_pred'] is not None:
                    benefit=loss(np.array(json.loads(f['shadow_pred'])),data[0])-first;score=.9*score+.1*benefit;credit_n+=1
                self.c.execute('INSERT INTO cursor VALUES(?,?,?) ON CONFLICT(source) DO UPDATE SET offset=excluded.offset,prev=excluded.prev',(q['source'],q['offset']+len(data),data[-1]))
                if Q.shape[1]:shadow=array(oldS);origin=t
                reason='fixed'
                if Q.shape[1]:
                    if q['version']==r['version']:eligible+=1
                    if q['version']!=r['version']:reason='stale'
                    elif m['mode']=='gated' and (eligible%LAG!=0 or score<=0):reason='gate'
                    elif r['wallet']+refund-z['inspect']-z['fee']-z['birth']-EDIT<SAFE:reason='budget'
                    else:
                        candidate=np.clip(theta-RATE*np.clip(grad,-1,1),-BOUND,BOUND)
                        if np.array_equal(candidate,theta):reason='zero'
                        else:theta=candidate;fee=EDIT;reason='edit'
            self.c.execute('UPDATE body SET version=?,wallet=wallet+?,S=? WHERE id=1',(new,refund-fee,array(S)))
            self.c.execute('UPDATE medium SET theta=?,J=?,shadow=?,origin=?,score=?,credit_n=?,edits=edits+?,eligible=? WHERE id=1',(array(theta),array(J),shadow,origin,score,credit_n,int(fee>0),eligible))
            self.c.execute('UPDATE ticket SET status=?,reply=?,settled_version=? WHERE id=?',(e['status'],y['reply'],new,t));self.c.execute('INSERT INTO ledger(kind,ticket,delta) VALUES(?,?,?)',('refund',t,refund))
            if fee:self.c.execute('INSERT INTO ledger(kind,ticket,delta) VALUES(?,?,?)',('edit',t,-fee))
            for kind,amount in [('local_inspect',z['inspect']),('local_replay',z['fee']),('local_birth',z['birth'])]:
                if amount:self.charge(kind,amount,dict(ticket=t,**z))
            if checkpoint is not None:
                a,b=map(array,checkpoint);self.c.execute('INSERT OR REPLACE INTO archive VALUES(1,?,?,?,?,?)',(prefront,a,b,sha(a+b),t))
            self.c.execute('INSERT INTO growth VALUES(?,?)',(t,pack(z)))
            self.c.execute('INSERT INTO events(ticket,version,loss,err,n,digest) VALUES(?,?,?,?,?,?)',(t,new,first,None,len(data),sha(array(S))))
            # prequential field is NULL: do not invent retrospective predictions.
            self.c.execute('INSERT INTO credit VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',(t,q['version'],new,f['origin'],benefit,None if grad is None else pack(grad.tolist()),pack(before.tolist()),pack(theta.tolist()),fee,reason,None,sha(array(J)),score))
            die('commit-before',crash);self.c.commit();die('commit-after',crash);return True
        except BaseException:self.c.rollback();raise
