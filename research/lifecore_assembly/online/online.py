"""LC21 bounded paid first-use bridge. Existing file-port commit owns the txn.
No outside labels; exact finite deletion at the reader's frozen issue cut.
Proxy costs conservatively prepaid; not hardware work or an optimal policy.
"""
from pathlib import Path
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'threeway'),str(HERE.parent/'research/v2132_paid_continuation')]
from assembly import Arena,domain,certificates,T
import paid as P

class Online(P.Paid):
    def __init__(self,path):
        super().__init__(path)
        self.c.executescript('''CREATE TABLE IF NOT EXISTS postconfig(policy TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS postuse(reader TEXT PRIMARY KEY,edit INTEGER,status TEXT,detail TEXT);
        CREATE UNIQUE INDEX IF NOT EXISTS once_postuse ON postuse(edit) WHERE status='observed';''')
    def init(self,policy='feedback'):
        assert policy in ('base','sham','feedback')
        super().init(mode='rank1');self.c.execute('INSERT INTO postconfig VALUES(?)',(policy,))
    def policy(self):return self.c.execute('SELECT policy FROM postconfig').fetchone()[0]
    def enough(self,fee):return self.state()[0]['wallet']-fee>=P.SAFE+200
    def mark(self,t,v,status,**detail):
        self.c.execute('INSERT INTO postuse VALUES(?,?,?,?)',(t,v,status,P.pack(detail)))
    def postuse_credit(self,t,q,data,p):
        if self.policy()=='base' or q['version']<2:return
        cut=q['version'];scan=1+2*cut
        if not self.enough(scan):self.mark(t,None,'scan-budget',fee=0);return
        self.charge('post-scan',scan,dict(reader=t,cut=cut))
        # The cut excludes all writes unsettled at the reader's issue.
        rows=[]
        for x in self.c.execute('SELECT ticket.id,ticket.request,ticket.reply,frozen.theta FROM ticket JOIN frozen ON frozen.ticket=ticket.id WHERE ticket.settled_version<=? ORDER BY ticket.rowid',(cut,)):
            rows.append(dict(ticket=x['id'],request=json.loads(x['request']),reply=json.loads(x['reply']),frozen=dict(theta=x['theta'])))
        assert len(rows)==cut
        edits=[(x['settle_version'],np.array(json.loads(x['theta_after']))-np.array(json.loads(x['theta_before']))) for x in self.c.execute("SELECT * FROM credit WHERE reason='edit' AND settle_version<=? AND settle_version NOT IN(SELECT edit FROM postuse WHERE status='observed') ORDER BY settle_version",(cut,))]
        exposed=lambda v:any(T.issued(x)>=v and T.data(x) for x in rows)
        active=next((e for e in edits if exposed(e[0])),None)
        if active is None:self.mark(t,None,'unexposed',scan=scan);return
        # Include an unexposed direction if available, so the same WP can
        # certify which candidate branches need no new numerical program.
        other=next((e for e in reversed(edits) if not exposed(e[0])),None)
        chosen=[active]+([other] if other is not None else [])
        variants=2**len(chosen);work=sum(2*len(T.data(x))+1 for x in rows)
        # Conservative bound: all variants could require all packet products;
        # plus path-key formation, guard enumeration, refutation replay and readout.
        fee=variants*(work+2*cut+16)+32
        if not self.enough(fee):self.mark(t,active[0],'build-budget',scan=scan,quote=fee);return
        self.charge('post-build',fee,dict(reader=t,edit=active[0],cut=cut,variants=variants,work=work))
        arena=Arena(r=0);K,recipes,paths,invalid=domain(rows,chosen,arena);rules,st=certificates(K,paths)
        base=(0,)*len(chosen);alt=(1,)+(0,)*(len(chosen)-1)
        if alt not in paths:self.mark(t,active[0],'invalid',scan=scan,fee=fee);return
        programs={};losses={}
        # Only compile one program per proved structure, then use real receipt
        # as a terminal readout. No simulated reply becomes a true observation.
        for m in (base,alt):
            ids={j for g,j in rules if all(m[i]==v for i,v in g)};assert len(ids)==1
            j=ids.pop()
            if j not in programs:programs[j]=arena.build(rows,recipes[j][1])
            s=T.state(programs[j].run(T.zero(0)));z=T.logit(s,q)
            if m==base:np.testing.assert_allclose(T.sigmoid(z),p,atol=3e-11,rtol=0)
            losses[m]=T.loss(z,data[0])
        gain=losses[alt]-losses[base]
        value=float(np.clip(gain/max(float(np.linalg.norm(active[1])),.001),-1,1))
        self.mark(t,active[0],'observed',cut=cut,scan=scan,fee=fee,edits=[v for v,_ in chosen],gain=gain,value=value,guards=st['guards'],full=st['full_conditions'],kept=st['retained_conditions'],distinct=len(recipes),variants=variants,compiled=len(programs),compositions=arena.stats['compositions'],parents=arena.stats['parent_depth2'])
    def admit_edit(self,t,eligible):
        if self.policy()!='feedback':return True
        # Candidate policy only: V20.6 clipped normalized score with 4 zero
        # pseudo-samples; preserve the old LAG cadence as a retry opportunity.
        values=[json.loads(x[0])['value'] for x in self.c.execute("SELECT detail FROM postuse WHERE status='observed'")]
        score=sum(values)/(4+len(values))
        return not values or score>0 or eligible%P.LAG==0
