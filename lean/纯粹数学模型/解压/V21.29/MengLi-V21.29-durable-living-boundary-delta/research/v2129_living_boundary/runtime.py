"""V21.29 narrow durable byte boundary. Local read-only port, one writer per DB.
Proxy fees; GDN recurrence imported from V20.1. No hidden truth or reset.
"""
import argparse, hashlib, json, math, os, sqlite3, sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v201_credit'))
from native_v200 import transition, H, D
from algebra import affine
CAP=4096; SAFE=16; BASE=3; BYTE=2; MAX=64

def sha(x):return hashlib.sha256(x).hexdigest()
def pack(x):return json.dumps(x,sort_keys=True,separators=(',',':'))
def db(path):
    c=sqlite3.connect(path,timeout=30,isolation_level=None);c.row_factory=sqlite3.Row
    c.execute('PRAGMA journal_mode=WAL');c.execute('PRAGMA synchronous=FULL');return c

def key(source,prev):
    seed=int.from_bytes(hashlib.sha256(pack([source,prev]).encode()).digest()[:8],'little')
    k=np.random.default_rng(seed).normal(size=(H,D));return k/np.linalg.norm(k,axis=-1,keepdims=True)
def predict(S,source,prev):
    z=np.einsum('hij,hj->hi',S,key(source,prev)).mean(0)
    return 1/(1+np.exp(-2*z))
def bits(b):return np.array([(b>>i)&1 for i in range(8)],dtype=np.float64)
def advance(S,source,prev,b):
    p=predict(S,source,prev);v=2*bits(b)-1;k=key(source,prev)
    raw=np.concatenate([k,np.broadcast_to(v,(H,D)),np.full((H,1),math.log(.995/.005)-4),np.full((H,1),math.log(.2/.8))],axis=1).reshape(1,-1)
    s=torch.from_numpy(S[None]);r=torch.from_numpy(raw)
    with torch.no_grad():new=transition(s,r);a,c=affine(r);err=float((new-(s@a+c)).abs().max())
    return new.numpy()[0],float(-np.sum(bits(b)*np.log(p)+(1-bits(b))*np.log1p(-p))),err

def die(stage,wanted):
    if stage==wanted:os._exit(91)

class Port:
    def __init__(self,path):
        self.c=db(path);self.c.executescript('''CREATE TABLE IF NOT EXISTS source(name TEXT PRIMARY KEY,path TEXT NOT NULL,digest TEXT NOT NULL);CREATE TABLE IF NOT EXISTS receipt(ticket TEXT PRIMARY KEY,request TEXT NOT NULL,reply TEXT NOT NULL);''')
    def register(self,name,path):
        p=Path(path).resolve();h=sha(p.read_bytes())
        self.c.execute('INSERT INTO source VALUES(?,?,?)',(name,str(p),h));return h
    def execute(self,request,crash=None):
        r=json.loads(request);t=r['id'];self.c.execute('BEGIN IMMEDIATE')
        try:
            old=self.c.execute('SELECT * FROM receipt WHERE ticket=?',(t,)).fetchone()
            if old:
                if old['request']!=request:raise ValueError('ticket collision')
                self.c.commit();return old['reply']
            src=self.c.execute('SELECT * FROM source WHERE name=?',(r['source'],)).fetchone();data=b'';status='error'
            if src:
                try:
                    content=Path(src['path']).read_bytes()
                    if sha(content)==src['digest']:
                        data=content[r['offset']:r['offset']+r['n']];status='ok' if data else 'eof'
                    else:status='changed'
                except OSError:status='unavailable'
            reply=pack(dict(id=t,request_hash=sha(request.encode()),status=status,data=data.hex()))
            self.c.execute('INSERT INTO receipt VALUES(?,?,?)',(t,request,reply));die('port-before',crash);self.c.commit();die('port-after',crash);return reply
        except BaseException:self.c.rollback();raise
    def receipt(self,t):return self.c.execute('SELECT * FROM receipt WHERE ticket=?',(t,)).fetchone()

class Body:
    def __init__(self,path):
        self.c=db(path);self.c.executescript('''CREATE TABLE IF NOT EXISTS body(id INTEGER PRIMARY KEY CHECK(id=1),uid TEXT,version INTEGER,wallet INTEGER,S BLOB);CREATE TABLE IF NOT EXISTS cursor(source TEXT PRIMARY KEY,offset INTEGER,prev INTEGER);CREATE TABLE IF NOT EXISTS ticket(id TEXT PRIMARY KEY,source TEXT,request TEXT,pred TEXT,fee INTEGER,status TEXT,reply TEXT,settled_version INTEGER);CREATE TABLE IF NOT EXISTS ledger(seq INTEGER PRIMARY KEY AUTOINCREMENT,kind TEXT,ticket TEXT,delta INTEGER);CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,ticket TEXT UNIQUE,version INTEGER,loss REAL,err REAL,n INTEGER,digest TEXT);''')
    def init(self,uid='body',wallet=CAP):
        if not SAFE<=wallet<=CAP:raise ValueError('wallet')
        self.c.execute('INSERT INTO body VALUES(1,?,?,?,?)',(uid,0,wallet,np.zeros((H,D,D),dtype='<f8').tobytes()))
    def state(self):
        r=self.c.execute('SELECT * FROM body WHERE id=1').fetchone()
        if r is None:raise ValueError('uninitialized')
        return r,np.frombuffer(r['S'],dtype='<f8').reshape(H,D,D).copy()
    def preview(self,source):
        r,S=self.state();c=self.c.execute('SELECT * FROM cursor WHERE source=?',(source,)).fetchone();prev=c['prev'] if c else -1
        return predict(S,source,prev).tolist()
    def grant(self,n):
        if n<0:raise ValueError('grant')
        self.c.execute('BEGIN IMMEDIATE')
        try:
            r,_=self.state();held=self.c.execute("SELECT COALESCE(SUM(fee),0) FROM ticket WHERE status='pending'").fetchone()[0];d=min(CAP-r['wallet']-held,n);self.c.execute('UPDATE body SET wallet=wallet+? WHERE id=1',(d,));self.c.execute('INSERT INTO ledger(kind,delta) VALUES(?,?)',('grant',d));self.c.commit()
        except BaseException:self.c.rollback();raise
    def issue(self,source,n,crash=None):
        if not 1<=n<=MAX:raise ValueError('size')
        self.c.execute('BEGIN IMMEDIATE')
        try:
            r,S=self.state();fee=BASE+BYTE*n
            if r['wallet']-fee<SAFE:raise ValueError('unaffordable')
            if self.c.execute("SELECT 1 FROM ticket WHERE source=? AND status='pending'",(source,)).fetchone():raise ValueError('same source pending')
            c=self.c.execute('SELECT * FROM cursor WHERE source=?',(source,)).fetchone();offset,prev=(c['offset'],c['prev']) if c else (0,-1)
            counter=self.c.execute('SELECT COUNT(*) FROM ticket').fetchone()[0]+1;t=f"{r['uid']}:{counter}"
            req=pack(dict(id=t,source=source,offset=offset,prev=prev,n=n,version=r['version']))
            p=pack(predict(S,source,prev).tolist());self.c.execute('INSERT INTO ticket VALUES(?,?,?,?,?,?,NULL,NULL)',(t,source,req,p,fee,'pending'))
            self.c.execute('UPDATE body SET wallet=wallet-? WHERE id=1',(fee,));self.c.execute('INSERT INTO ledger(kind,ticket,delta) VALUES(?,?,?)',('reserve',t,-fee));die('issue-before',crash);self.c.commit();die('issue-after',crash);return t
        except BaseException:self.c.rollback();raise
    def dispatch(self,port,t,crash=None):
        x=self.c.execute('SELECT * FROM ticket WHERE id=?',(t,)).fetchone()
        if x is None:raise ValueError('unknown ticket')
        return port.execute(x['request'],crash)
    def commit(self,port,t,crash=None):
        # Port journal is trusted local source; no fabricated replies accepted.
        self.c.execute('BEGIN IMMEDIATE')
        try:
            x=self.c.execute('SELECT * FROM ticket WHERE id=?',(t,)).fetchone();y=port.receipt(t)
            if x is None or y is None or x['request']!=y['request']:raise ValueError('unmatched receipt')
            if x['status']!='pending':
                if x['reply']!=y['reply']:raise ValueError('conflicting duplicate')
                self.c.commit();return False
            q=json.loads(x['request']);e=json.loads(y['reply']);data=bytes.fromhex(e['data']);r,S=self.state()
            if e['id']!=t or e['request_hash']!=sha(x['request'].encode()) or len(data)>q['n'] or (e['status']=='ok')!=bool(data):raise ValueError('bad reply')
            prev=q['prev'];loss=0.;err=0.
            for b in data:
                S,l,d=advance(S,q['source'],prev,b);loss+=l;err=max(err,d);prev=b
            # Frozen prediction used for delayed first-byte credit, current state for assimilation.
            first_loss=None
            if data:
                p=np.array(json.loads(x['pred']));bb=bits(data[0]);first_loss=float(-np.sum(bb*np.log(p)+(1-bb)*np.log1p(-p)))
                self.c.execute('INSERT INTO cursor VALUES(?,?,?) ON CONFLICT(source) DO UPDATE SET offset=excluded.offset,prev=excluded.prev',(q['source'],q['offset']+len(data),prev))
            refund=BYTE*(q['n']-len(data));new=r['version']+1
            self.c.execute('UPDATE body SET version=?,wallet=wallet+?,S=? WHERE id=1',(new,refund,S.astype('<f8').tobytes()))
            self.c.execute('UPDATE ticket SET status=?,reply=?,settled_version=? WHERE id=?',(e['status'],y['reply'],new,t));self.c.execute('INSERT INTO ledger(kind,ticket,delta) VALUES(?,?,?)',('refund',t,refund));self.c.execute('INSERT INTO events(ticket,version,loss,err,n,digest) VALUES(?,?,?,?,?,?)',(t,new,first_loss,err,len(data),sha(S.astype('<f8').tobytes())))
            die('commit-before',crash);self.c.commit();die('commit-after',crash);return True
        except BaseException:self.c.rollback();raise
    def recover(self,port):
        for row in list(self.c.execute("SELECT id FROM ticket WHERE status='pending' ORDER BY rowid")):
            self.dispatch(port,row['id']);self.commit(port,row['id'])
    def report(self):
        r,S=self.state();return dict(version=r['version'],wallet=r['wallet'],digest=sha(r['S']),pending=self.c.execute("SELECT COUNT(*) FROM ticket WHERE status='pending'").fetchone()[0],bytes=self.c.execute('SELECT COALESCE(SUM(n),0) FROM events').fetchone()[0],maxerr=self.c.execute('SELECT COALESCE(MAX(err),0) FROM events').fetchone()[0])

def main():
    p=argparse.ArgumentParser();p.add_argument('body');p.add_argument('port');p.add_argument('op');p.add_argument('args',nargs='*');p.add_argument('--crash');a=p.parse_args();b=Body(a.body);w=Port(a.port)
    if a.op=='init':b.init(a.args[0] if a.args else 'body')
    elif a.op=='register':print(w.register(*a.args))
    elif a.op=='issue':print(b.issue(a.args[0],int(a.args[1]),a.crash))
    elif a.op=='dispatch':print(b.dispatch(w,a.args[0],a.crash))
    elif a.op=='commit':print(b.commit(w,a.args[0],a.crash))
    elif a.op=='recover':b.recover(w)
    elif a.op=='report':print(pack(b.report()))
    else:raise ValueError(a.op)
if __name__=='__main__':main()
