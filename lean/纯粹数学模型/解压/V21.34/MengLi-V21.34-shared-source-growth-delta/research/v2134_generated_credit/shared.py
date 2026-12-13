"""Exact generated relation dA_alpha=lambda*A, closed under affine composition.
Actual durable slot encoding; no dense dA_alpha ever formed in this path.
"""
from growth import *
N=H*D*D*8
# operator: A, B, dA_beta, dB_alpha, dB_beta, lambda (same across heads).
def ident():
    a=np.broadcast_to(np.eye(D),(H,D,D)).copy();z=np.zeros_like(a);return a,z,z.copy(),z.copy(),z.copy(),0.
def local(source,prev,byte,theta):
    k,v,a,b=factors(source,prev,byte,theta);kk=k[:,:,None]*k[:,None,:];A=a*(np.eye(D)-b*kk);B=b*v[None,:,None]*k[:,None,:];return A,B,-a*b*(1-b)*kk,np.zeros_like(A),(1-b)*B,1-a

def compose(x,y):
    A,B,U,V,W,l=x;C,E,X,Y,Z,m=y;bc=B@C
    return A@C,bc+E,U@C+A@X,V@C+m*bc+Y,W@C+B@X+Z,l+m

def apply(S,J,x):
    A,B,U,V,W,l=x;sa=S@A
    return sa+B,np.stack([J[:,0]@A+l*sa+V,J[:,1]@A+S@U+W],axis=1)

def encode(x):return b''.join(array(t) for t in x)
def decode(buf):
    assert len(buf)==5*N+8
    return tuple(read(buf[i*N:(i+1)*N],(H,D,D)) for i in range(5))+(float(read(buf[5*N:],(1,))[0]),)
def compile_packet(source,prev,data,theta):
    op=ident();work=0
    for byte in data:op=compose(op,local(source,prev,byte,theta));work+=2;prev=byte
    return op,work

class SharedFull(Growth):
    def init(self,uid='body',wallet=CAP,mode='shared_full'):
        # Parent policy full, but local growth_config uses explicit shared label.
        super().init(uid,wallet,mode='full');self.c.execute("UPDATE growth_config SET mode='shared_full'")
    def refine(self,t,q,data,theta,Q):
        """Called inside commit. Slot NULL is unresolved, never a resolved empty packet."""
        assert np.array_equal(Q,np.eye(2))
        c=self.c.execute('SELECT * FROM chain WHERE id=1').fetchone();S=read(c['S'],(H,D,D));J=read(c['J'],(H,Q.shape[1],D,D));front=c['front']
        op,work=compile_packet(q['source'],q['prev'],data,theta)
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
                    left['op']=encode(compose(decode(left['op']),decode(row['op'])));left['endseq']=row['endseq'];work+=1
                    self.c.execute('UPDATE slot SET op=?,endseq=? WHERE seq=?',(left['op'],left['endseq'],left['seq']));self.c.execute('DELETE FROM slot WHERE seq=?',(row['seq'],))
                else:merged.append(row)
            rows=merged
        for row in rows:
            if row['op'] is None:break
            assert row['seq']==front+1;S,J=apply(S,J,decode(row['op']));work+=1;front=row['endseq']
        self.c.execute('UPDATE chain SET front=?,S=?,J=? WHERE id=1',(front,array(S),array(J)));self.c.execute('DELETE FROM slot WHERE seq<=?',(front,))
        tail=[row for row in rows if row['seq']>front]
        for row in tail:
            if row['op'] is not None:S,J=apply(S,J,decode(row['op']));work+=1
        assert work<=reserve(q['n']);size=sum(len(row['op'] or b'') for row in tail)
        self.c.execute('INSERT INTO refine VALUES(?,?,?,?,?,?,?)',(t,work,work*WORK,late,len(tail),front,size))
        return S,J,work
