"""V21.31: durable ordered refinement of known read-only evidence.
Adapt the V21.30 transaction; reuse its port, raw generator and historical Jet.
An unresolved file-read slot has no assimilation yet (identity), NOT a marginal
probability kernel. All actions, frozen predictions and past edits are immutable.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v2130_durable_credit'))
import living as L
from living import *
HERE=Path(__file__).resolve().parent
from jet import compose_jet
TAIL=8
# Charge actual local generator, composition and application counts. Proxy only.
WORK=1

def reserve(n):return 2*n+2*TAIL

def ident(Q):
    a=torch.eye(D,dtype=torch.float64).expand(1,H,D,D).clone(); b=torch.zeros_like(a)
    j=torch.zeros((1,H,Q.shape[1],D,D),dtype=torch.float64)
    return a,b,j,j.clone()
def encode(j):return b''.join(array(t.numpy()) for t in j)
def decode(data,Q):
    n=H*D*D*8;k=Q.shape[1];assert len(data)==2*n*(1+k)
    return tuple(torch.from_numpy(read(x,sh)) for x,sh in zip((data[:n],data[n:2*n],data[2*n:2*n+k*n],data[2*n+k*n:]),((1,H,D,D),(1,H,D,D),(1,H,k,D,D),(1,H,k,D,D))))
def apply(S,J,op):
    a,b=apply_jet(torch.from_numpy(S[None]),torch.from_numpy(J[None]),op)
    return a.numpy()[0],b.numpy()[0]
def compile_packet(source,prev,data,theta,Q):
    b=torch.from_numpy(np.vstack([np.zeros((2*D,Q.shape[1])),Q]));op=ident(Q);work=0
    for byte in data:
        op=compose_jet(op,local_jet(raw(source,prev,byte,theta),b));work+=2;prev=byte
    return op,work

def pullback(op,V,c=0.):
    # V shape H,D,D; linear effect on S. Not a probability or a Bellman value.
    A,B,_,_=op;A=A.numpy()[0];B=B.numpy()[0]
    return V@A.transpose(0,2,1),float(c+np.sum(B*V))

class Causal(Living):
    def __init__(self,path):
        super().__init__(path)
        self.c.executescript('''CREATE TABLE IF NOT EXISTS chain(id INTEGER PRIMARY KEY CHECK(id=1),front INTEGER,S BLOB,J BLOB,compact INTEGER); CREATE TABLE IF NOT EXISTS slot(seq INTEGER PRIMARY KEY,ticket TEXT UNIQUE,op BLOB,endseq INTEGER); CREATE TABLE IF NOT EXISTS refine(ticket TEXT PRIMARY KEY,work INTEGER,actual INTEGER,late INTEGER,tail INTEGER,front INTEGER,slot_bytes INTEGER);''')
    def init(self,uid='body',wallet=CAP,mode='fixed',compact=True):
        # New databases only. All initial rows in the same transaction.
        if mode not in MODES or not SAFE<=wallet<=CAP:raise ValueError('init')
        self.c.execute('BEGIN IMMEDIATE')
        try:
            S=array(np.zeros((H,D,D)));J=array(np.zeros((H,basis(mode).shape[1],D,D)))
            self.c.execute('INSERT INTO body VALUES(1,?,?,?,?)',(uid,0,wallet,S))
            self.c.execute('INSERT INTO medium VALUES(1,?,?,?,?,?,?,?,?,?)',(mode,array(np.zeros(2)),J,None,None,0.,0,0,0))
            self.c.execute('INSERT INTO chain VALUES(1,0,?,?,?)',(S,J,int(compact)));self.c.commit()
        except BaseException:self.c.rollback();raise
    def issue(self,source,n,crash=None):
        if not 1<=n<=MAX:raise ValueError('size')
        self.c.execute('BEGIN IMMEDIATE')
        try:
            r,S=self.state();m,theta,J,Q=self.medium()
            if self.c.execute('SELECT COUNT(*) FROM slot').fetchone()[0]>=TAIL:raise ValueError('open continuation capacity')
            extra=TRACE*bool(Q.shape[1])+EVAL*(m['shadow'] is not None);fee=BASE+BYTE*n+extra+reserve(n)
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
    def refine(self,t,q,data,theta,Q):
        """Called inside commit. Slot NULL is unresolved, never a resolved empty packet."""
        c=self.c.execute('SELECT * FROM chain WHERE id=1').fetchone();S=read(c['S'],(H,D,D));J=read(c['J'],(H,Q.shape[1],D,D));front=c['front']
        op,work=compile_packet(q['source'],q['prev'],data,theta,Q)
        slot=self.c.execute('SELECT * FROM slot WHERE ticket=?',(t,)).fetchone();assert slot is not None and slot['op'] is None
        seq=slot['seq'];late=int(self.c.execute('SELECT COUNT(*) FROM slot WHERE seq>? AND op IS NOT NULL',(seq,)).fetchone()[0]>0)
        self.c.execute('UPDATE slot SET op=? WHERE ticket=?',(encode(op),t));rows=list(self.c.execute('SELECT * FROM slot ORDER BY seq'))
        # A sealed prefix may be reduced to its current state. Behind an unresolved
        # slot, preserve the transfer function, not merely its current output.
        # Adjacent settled immutable operators share one macro in compact mode.
        # Never merge across a hole or discard the frozen public obligations.
        if c['compact']:
            merged=[]
            for row in rows:
                row=dict(row)
                if merged and row['op'] is not None and merged[-1]['op'] is not None:
                    left=merged[-1];assert left['endseq']+1==row['seq']
                    left['op']=encode(compose_jet(decode(left['op'],Q),decode(row['op'],Q)));left['endseq']=row['endseq'];work+=1
                    self.c.execute('UPDATE slot SET op=?,endseq=? WHERE seq=?',(left['op'],left['endseq'],left['seq']));self.c.execute('DELETE FROM slot WHERE seq=?',(row['seq'],))
                else:merged.append(row)
            rows=merged
        for row in rows:
            if row['op'] is None:break
            assert row['seq']==front+1;S,J=apply(S,J,decode(row['op'],Q));work+=1;front=row['endseq']
        self.c.execute('UPDATE chain SET front=?,S=?,J=? WHERE id=1',(front,array(S),array(J)));self.c.execute('DELETE FROM slot WHERE seq<=?',(front,))
        tail=[row for row in rows if row['seq']>front]
        for row in tail:
            if row['op'] is not None:S,J=apply(S,J,decode(row['op'],Q));work+=1
        assert work<=reserve(q['n']);size=sum(len(row['op'] or b'') for row in tail)
        self.c.execute('INSERT INTO refine VALUES(?,?,?,?,?,?,?)',(t,work,work*WORK,late,len(tail),front,size))
        return S,J,work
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
            refund=BYTE*(q['n']-len(data))+reserve(q['n'])-work*WORK
            new=r['version']+1;first=None;benefit=None;grad=None;fee=0;reason='empty';score=m['score'];credit_n=m['credit_n'];eligible=m['eligible'];shadow=m['shadow'];origin=m['origin']
            if data:
                p=np.array(json.loads(x['pred']));first=loss(p,data[0]);dl=np.array(json.loads(f['dlogit'])).reshape(Q.shape[1],D);grad=Q@(dl@(p-bits(data[0])))
                if f['shadow_pred'] is not None:
                    benefit=loss(np.array(json.loads(f['shadow_pred'])),data[0])-first;score=.9*score+.1*benefit;credit_n+=1
                self.c.execute('INSERT INTO cursor VALUES(?,?,?) ON CONFLICT(source) DO UPDATE SET offset=excluded.offset,prev=excluded.prev',(q['source'],q['offset']+len(data),data[-1]))
                if Q.shape[1]:shadow=array(oldS);origin=t
                reason='fixed'
                if Q.shape[1]:
                    if q['version']==r['version']:eligible+=1
                    if q['version']!=r['version']:reason='stale'
                    elif m['mode']=='gated' and (eligible%LAG!=0 or score<=0):reason='gate'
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
    def report(self):
        x=super().report();x.pop("maxerr",None);c=self.c.execute('SELECT front,compact FROM chain WHERE id=1').fetchone();x.update(front=c['front'],compact=bool(c['compact']),tail=self.c.execute('SELECT COUNT(*) FROM slot').fetchone()[0],slot_bytes=self.c.execute('SELECT COALESCE(SUM(LENGTH(op)),0) FROM slot').fetchone()[0],work=self.c.execute('SELECT COALESCE(SUM(work),0) FROM refine').fetchone()[0]);return x

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('body');p.add_argument('port');p.add_argument('op');p.add_argument('args',nargs='*');p.add_argument('--crash');a=p.parse_args();b=Causal(a.body);w=Port(a.port)
    if a.op=='init':b.init(a.args[0],mode=a.args[1],compact=(len(a.args)<3 or a.args[2]!='split'))
    elif a.op=='register':print(w.register(*a.args))
    elif a.op=='issue':print(b.issue(a.args[0],int(a.args[1]),a.crash))
    elif a.op=='dispatch':print(b.dispatch(w,a.args[0],a.crash))
    elif a.op=='commit':print(b.commit(w,a.args[0],a.crash))
    elif a.op=='recover':b.recover(w)
    elif a.op=='report':print(pack(b.report()))
    else:raise ValueError(a.op)
if __name__=='__main__':main()
