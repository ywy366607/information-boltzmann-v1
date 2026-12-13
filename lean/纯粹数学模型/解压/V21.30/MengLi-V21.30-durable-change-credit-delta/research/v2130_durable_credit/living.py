"""Durable V21.29 body + inherited V20.2 Jet; all new fees in one SQLite transaction.
No external labels. A frozen first-byte prediction is the only learning target.
"""
import sys, math, json, argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v2129_living_boundary'))
from runtime import Body,Port,db,sha,pack,key,bits,predict,die,CAP,SAFE,BASE,BYTE,MAX,H,D,np,torch,transition
sys.path.insert(0,str(HERE.parent/'v202_jet'))
from jet import local_jet,apply_jet
MODES=('fixed','rank1','full','gated')
TRACE=1;EVAL=1;EDIT=1;RATE=.2;BOUND=2.;LAG=4
BASE_RAW=np.array([math.log(.995/.005)-4,math.log(.2/.8)])

def array(x):return np.asarray(x,dtype='<f8').tobytes()
def read(x,shape):return np.frombuffer(x,dtype='<f8').reshape(shape).copy()
def loss(p,b):return float(-np.sum(bits(b)*np.log(p)+(1-bits(b))*np.log1p(-p)))
def basis(mode):return np.eye(2)[:,[1]] if mode=='rank1' else np.eye(2) if mode!='fixed' else np.zeros((2,0))
def raw(source,prev,b,theta):
    k=key(source,prev);v=2*bits(b)-1
    return torch.from_numpy(np.concatenate([k,np.broadcast_to(v,(H,D)),np.broadcast_to(BASE_RAW+theta,(H,2))],axis=1).reshape(1,-1))
def native_step(S,J,source,prev,b,theta,Q):
    r=raw(source,prev,b,theta);s=torch.from_numpy(S[None]);n=transition(s,r)
    if Q.shape[1]:
        B=torch.from_numpy(np.vstack([np.zeros((2*D,Q.shape[1])),Q]));j=torch.from_numpy(J[None]);a,z=apply_jet(s,j,local_jet(r,B));err=float((a-n).abs().max());return n.numpy()[0],z.numpy()[0],err
    return n.numpy()[0],J,0.
def dlogit(J,source,prev):return 2*np.einsum('hrij,hj->ri',J,key(source,prev))/H

class Living(Body):
    def __init__(self,path):
        super().__init__(path)
        self.c.executescript('''CREATE TABLE IF NOT EXISTS medium(id INTEGER PRIMARY KEY CHECK(id=1),mode TEXT,theta BLOB,J BLOB,shadow BLOB,origin TEXT,score REAL,credit_n INTEGER,edits INTEGER,eligible INTEGER); CREATE TABLE IF NOT EXISTS frozen(ticket TEXT PRIMARY KEY,theta TEXT,dlogit TEXT,shadow_pred TEXT,origin TEXT,extra INTEGER); CREATE TABLE IF NOT EXISTS credit(ticket TEXT PRIMARY KEY,source_version INTEGER,settle_version INTEGER,origin TEXT,benefit REAL,grad TEXT,theta_before TEXT,theta_after TEXT,edit_fee INTEGER,reason TEXT,prequential REAL,jdigest TEXT,score REAL);''')
    def init(self,uid='body',wallet=CAP,mode='fixed'):
        if mode not in MODES or not SAFE<=wallet<=CAP:raise ValueError('init')
        self.c.execute('BEGIN IMMEDIATE')
        try:
            self.c.execute('INSERT INTO body VALUES(1,?,?,?,?)',(uid,0,wallet,array(np.zeros((H,D,D)))))
            self.c.execute('INSERT INTO medium VALUES(1,?,?,?,?,?,?,?,?,?)',(mode,array(np.zeros(2)),array(np.zeros((H,basis(mode).shape[1],D,D))),None,None,0.,0,0,0));self.c.commit()
        except BaseException:self.c.rollback();raise
    def medium(self):
        m=self.c.execute('SELECT * FROM medium WHERE id=1').fetchone();Q=basis(m['mode']);return m,read(m['theta'],(2,)),read(m['J'],(H,Q.shape[1],D,D)),Q
    def issue(self,source,n,crash=None):
        if not 1<=n<=MAX:raise ValueError('size')
        self.c.execute('BEGIN IMMEDIATE')
        try:
            r,S=self.state();m,theta,J,Q=self.medium();extra=TRACE*bool(Q.shape[1])+EVAL*(m['shadow'] is not None);fee=BASE+BYTE*n+extra
            if r['wallet']-fee<SAFE:raise ValueError('unaffordable')
            if self.c.execute("SELECT 1 FROM ticket WHERE source=? AND status='pending'",(source,)).fetchone():raise ValueError('same source pending')
            c=self.c.execute('SELECT * FROM cursor WHERE source=?',(source,)).fetchone();offset,prev=(c['offset'],c['prev']) if c else (0,-1)
            t=f"{r['uid']}:{self.c.execute('SELECT COUNT(*) FROM ticket').fetchone()[0]+1}";req=pack(dict(id=t,source=source,offset=offset,prev=prev,n=n,version=r['version']));p=predict(S,source,prev)
            shadow=None if m['shadow'] is None else pack(predict(read(m['shadow'],(H,D,D)),source,prev).tolist())
            self.c.execute('INSERT INTO ticket VALUES(?,?,?,?,?,?,NULL,NULL)',(t,source,req,pack(p.tolist()),fee,'pending'))
            self.c.execute('INSERT INTO frozen VALUES(?,?,?,?,?,?)',(t,pack(theta.tolist()),pack(dlogit(J,source,prev).tolist()),shadow,m['origin'],extra))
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
            prev=q['prev'];pre=0.;err=0.;first=None;benefit=None;grad=None;fee=0;reason='empty';score=m['score'];credit_n=m['credit_n'];eligible=m['eligible'];shadow=m['shadow'];origin=m['origin'];refund=BYTE*(q['n']-len(data));new=r['version']+1
            if data:
                p=np.array(json.loads(x['pred']));first=loss(p,data[0]);dl=np.array(json.loads(f['dlogit'])).reshape(Q.shape[1],D);grad=Q@(dl@(p-bits(data[0])))
                if f['shadow_pred'] is not None:
                    benefit=loss(np.array(json.loads(f['shadow_pred'])),data[0])-first;score=.9*score+.1*benefit;credit_n+=1
                # Actual writing uses current parameters, before this receipt's edit.
                for b in data:
                    pre+=loss(predict(S,q['source'],prev),b);S,J,d=native_step(S,J,q['source'],prev,b,theta,Q);err=max(err,d);prev=b
                self.c.execute('INSERT INTO cursor VALUES(?,?,?) ON CONFLICT(source) DO UPDATE SET offset=excluded.offset,prev=excluded.prev',(q['source'],q['offset']+len(data),prev))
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
            self.c.execute('INSERT INTO events(ticket,version,loss,err,n,digest) VALUES(?,?,?,?,?,?)',(t,new,first,err,len(data),sha(array(S))))
            self.c.execute('INSERT INTO credit VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',(t,q['version'],new,f['origin'],benefit,None if grad is None else pack(grad.tolist()),pack(before.tolist()),pack(theta.tolist()),fee,reason,pre,sha(array(J)),score))
            die('commit-before',crash);self.c.commit();die('commit-after',crash);return True
        except BaseException:self.c.rollback();raise
    def report(self):
        x=super().report();m,theta,J,Q=self.medium();x.update(mode=m['mode'],theta=theta.tolist(),jdigest=sha(array(J)),trace_bytes=J.nbytes,shadow_bytes=len(m['shadow'] or b''),credit_n=m['credit_n'],edits=m['edits'],eligible=m['eligible'],score=m['score']);return x

def main():
    p=argparse.ArgumentParser();p.add_argument('body');p.add_argument('port');p.add_argument('op');p.add_argument('args',nargs='*');p.add_argument('--crash');a=p.parse_args();b=Living(a.body);w=Port(a.port)
    if a.op=='init':b.init(a.args[0],mode=a.args[1])
    elif a.op=='register':print(w.register(*a.args))
    elif a.op=='issue':print(b.issue(a.args[0],int(a.args[1]),a.crash))
    elif a.op=='dispatch':print(b.dispatch(w,a.args[0],a.crash))
    elif a.op=='commit':print(b.commit(w,a.args[0],a.crash))
    elif a.op=='recover':b.recover(w)
    elif a.op=='report':print(pack(b.report()))
    else:raise ValueError(a.op)
if __name__=='__main__':main()
