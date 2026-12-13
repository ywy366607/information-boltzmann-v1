"""Replace only V21.33's paid missing-direction generator by first-class programs.
The old admission, checkpoint persistence, fee, real file port, obligations and
transaction remain in charge. This tests use/reproduction, not credit training.
"""
from pathlib import Path
import sys,json
import numpy as np
from assembly import Arena,T
ROOT=Path(__file__).resolve().parent.parent/'research'
sys.path.insert(0,str(ROOT/'v2133_use_continuation'))
import use as U
import witness_use as W

def recover_alpha(self,start,front):
    S=np.zeros(U.SHAPE);J=np.zeros(U.JSHAPE)
    if start:
        x=self.c.execute('SELECT * FROM archive WHERE front=?',(start,)).fetchone();assert x is not None and U.sha(x['S']+x['J'])==x['digest'];S=U.read(x['S'],U.SHAPE);J=U.read(x['J'],U.JSHAPE)
    rows=[];theta=[];work=0
    for x in self.c.execute('SELECT ticket.id,ticket.request,ticket.reply,frozen.theta FROM ticket JOIN frozen ON frozen.ticket=ticket.id WHERE ticket.rowid>? AND ticket.rowid<=? ORDER BY ticket.rowid',(start,front)):
        q=json.loads(x['request']);e=json.loads(x['reply']);rows.append(dict(ticket=x['id'],request=q,reply=e,frozen=dict(theta=x['theta'])));theta.append(np.array(json.loads(x['theta'])));work+=2*len(bytes.fromhex(e['data']))+1
    a=Arena(r=1);p=a.build(rows,theta);v=T.zero(1);v[:,:,:T.D]=S;v[:,:,T.N:T.N+T.D]=J[:,0];z=p.run(v)
    return T.state(z),T.jet(z,1),work

def main():
    U.torch.set_num_threads(1);old=U.Use.recover_alpha;out={}
    for schedule in ('sequential','reverse'):
        U.Use.recover_alpha=old;s,x=W.run('checkpoint',schedule)
        U.Use.recover_alpha=recover_alpha;t,y=W.run('checkpoint',schedule)
        assert x['ledger']==y['ledger'];assert s['cost']==t['cost'];assert len(x['rows'])==len(y['rows']);err=0.
        for r,q in zip(x['rows'],y['rows'],strict=True):
            for k in ('ticket','request','reply','theta','rank','extra','fee','refine'):assert r[k]==q[k],k
            err=max(err,float(np.max(abs(np.array(r['prediction'])-q['prediction']))))
        for r,q in zip(x['uses'],y['uses'],strict=True):
            for k in ('id','front','source','work','coldwork','start','origin','fee','wallet'):assert r[k]==q[k],k
            for k in ('prob','dlogit'):err=max(err,float(np.max(abs(np.array(r['reply'][k])-q['reply'][k]))))
        assert err<3e-11;out[schedule]=dict(old=s,new=t,max_error=err);print(schedule,t['cost'],t['receipts'],t['uses'],t['archive_hits'],err,flush=True)
    U.Use.recover_alpha=old;Path(__file__).with_name('live_results.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
