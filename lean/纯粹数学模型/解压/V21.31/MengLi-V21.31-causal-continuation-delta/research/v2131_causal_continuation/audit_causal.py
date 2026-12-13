"""Independent raw NumPy replay of *only acquired* receipts in issue order.
Audit is intentionally unbounded; not a live policy or extra evidence.
"""
from causal import *
import collections, gzip, tempfile, time
from functools import lru_cache
# Audit only: cache deterministic public keys, not evidence or live state.
audit_key=lru_cache(maxsize=4096)(key)

def step(S,J,source,prev,b,theta,Q):
    k=audit_key(source,prev);v=2*bits(b)-1;kk=k[:,:,None]*k[:,None,:];vk=v[None,:,None]*k[:,None,:]
    a=1/(1+np.exp(-(BASE_RAW[0]+theta[0]+4)));be=1/(1+np.exp(-(BASE_RAW[1]+theta[1])));A=a*(np.eye(D)-be*kk);B=be*vk
    da=a*(1-a)*Q[0];db=be*(1-be)*Q[1];dA=(np.eye(D)-be*kk)[:,None]*da[None,:,None,None]-a*kk[:,None]*db[None,:,None,None];dB=vk[:,None]*db[None,:,None,None]
    return S@A+B,J@A[:,None]+S[:,None]@dA+dB

def packet(S,J,item,Q,delta=None):
    q,data,theta=item;prev=q['prev'];theta=theta if delta is None else theta+delta
    for byte in data:S,J=step(S,J,q['source'],prev,byte,theta,Q);prev=byte
    return S,J

def zero(Q):return np.zeros((H,D,D)),np.zeros((H,Q.shape[1],D,D))

def oracle(known,Q,delta=None):
    S,J=zero(Q)
    for _,item in sorted(known.items()):S,J=packet(S,J,item,Q,delta)
    return S,J

def audit(b,p,initial=CAP,observed=None):
    m,_,_,Q=b.medium();mode=m['mode'];compact=bool(b.c.execute('SELECT compact FROM chain').fetchone()[0]);S,J=zero(Q);arrival,AJ=zero(Q);theta=np.zeros(2);shadow=None;origin=None;score=0.;eligible=0;credits=0;edits=0;count=0;known={};cursor={};snap={0:(S.copy(),J.copy(),theta.copy(),shadow,origin)};errors=collections.Counter();first=[];reasons=collections.Counter();work=0;flat=0;late=0;peak=0;peakslots=0;front=0;arrivaldiff=0.;rows=[];rng=np.random.default_rng(2131);dual_checks=0
    all_tickets=list(b.c.execute('SELECT rowid,* FROM ticket ORDER BY rowid'));seq={x['id']:x['rowid'] for x in all_tickets};issued={}
    def close(name,a,c,tol=2e-11):
        err=float(np.max(np.abs(np.asarray(a)-np.asarray(c)),initial=0));errors[name]=max(errors[name],err);assert err<tol,(name,err)
    for ev in b.c.execute('SELECT * FROM events ORDER BY seq'):
        t=ev['ticket'];i=seq[t];x=all_tickets[i-1];f=b.c.execute('SELECT * FROM frozen WHERE ticket=?',(t,)).fetchone();c=b.c.execute('SELECT * FROM credit WHERE ticket=?',(t,)).fetchone();z=b.c.execute('SELECT * FROM refine WHERE ticket=?',(t,)).fetchone();y=p.receipt(t);assert x['request']==y['request'] and x['reply']==y['reply'];q=json.loads(x['request']);e=json.loads(y['reply']);data=bytes.fromhex(e['data']);source=q['source'];off,prev=cursor.get(source,(0,-1));assert (q['offset'],q['prev'])==(off,prev);assert q['version']==c['source_version'] and c['settle_version']==ev['version']==count+1 and x['settled_version']==count+1;assert sha(x['request'].encode())==e['request_hash'] and len(data)==ev['n'] and c['prequential'] is None
        s0,j0,t0,sh0,o0=snap[q['version']];close('frozen_theta',json.loads(f['theta']),t0);p0=predict(s0,source,prev);close('frozen_prediction',json.loads(x['pred']),p0);dl=dlogit(j0,source,prev);close('frozen_jet',np.array(json.loads(f['dlogit'])).reshape(Q.shape[1],D),dl);close('theta_before',json.loads(c['theta_before']),theta);assert f['origin']==c['origin']==o0
        if sh0 is not None:close('shadow_prediction',json.loads(f['shadow_pred']),predict(sh0,source,prev))
        else:assert f['shadow_pred'] is None
        old=S.copy();oldJ=J.copy();islate=int(any(k>i for k in known));assert z['late']==islate;late+=islate
        # The unknown slot was an identity, not a likelihood observation. Check exact
        # forward delta vs the backward effect using the same realized suffix.
        before=oracle({k:v for k,v in known.items() if k<i},Q);after=packet(*before,(q,data,t0),Q);suffix=ident(Q)
        for k,it in sorted(known.items()):
            if k>i:suffix=compose_jet(suffix,compile_packet(it[0]['source'],it[0]['prev'],it[1],it[2],Q)[0])
        known[i]=(q,data,t0);S,J=oracle(known,Q);arrival,AJ=packet(arrival,AJ,known[i],Q)
        A=suffix[0].numpy()[0];dA=suffix[2].numpy()[0];delta=after[0]-before[0];dj=after[1]-before[1];close('late_forward_delta',S-old,delta@A);close('late_jet_delta',J-oldJ,dj@A[:,None]+delta[:,None]@dA)
        V=rng.normal(size=S.shape);Vp,cp=pullback(suffix,V);close('dual_delta',np.sum((S-old)*V),np.sum(delta*Vp));close('dual_value',np.sum(S*V),np.sum(after[0]*Vp)+cp);dual_checks+=1
        arrivaldiff=max(arrivaldiff,float(np.max(np.abs(arrival-S))))
        if data:
            first.append(loss(p0,data[0]));close('first_loss',ev['loss'],first[-1]);grad=Q@(dl@(p0-bits(data[0])));close('gradient',json.loads(c['grad']),grad)
            if sh0 is not None:
                gain=loss(predict(sh0,source,prev),data[0])-first[-1];close('credit',gain,c['benefit']);score=.9*score+.1*gain;credits+=1
            else:assert c['benefit'] is None
            cursor[source]=(off+len(data),data[-1])
            if Q.shape[1]:shadow=old;origin=t
            if Q.shape[1] and q['version']==count:eligible+=1
            if c['reason']=='edit':
                assert q['version']==count and Q.shape[1] and c['edit_fee']==EDIT
                if mode=='gated':assert eligible%LAG==0 and score>0
                theta=np.clip(theta-RATE*np.clip(grad,-1,1),-BOUND,BOUND);edits+=1
            elif c['reason']=='stale':assert q['version']!=count
            elif c['reason']=='fixed':assert mode=='fixed'
            elif c['reason']=='gate':assert mode=='gated' and (eligible%LAG or score<=0)
            elif c['reason']=='zero':close('zero',theta,np.clip(theta-RATE*np.clip(grad,-1,1),-BOUND,BOUND))
            else:assert c['reason']=='budget'
        else:assert c['reason']=='empty' and c['grad'] is None and c['benefit'] is None
        close('theta_after',json.loads(c['theta_after']),theta);close('score',score,c['score']);reasons[c['reason']]+=1
        # Each already-known packet beyond the previous sealed frontier is applied once.
        active=sorted(k for k in known if k>front);runs=lambda a:sum(j==0 or k!=a[j-1]+1 for j,k in enumerate(a))
        prev_active=[k for k in active if k!=i];nrun=runs(active);merges=runs(prev_active)+1-nrun if compact else 0
        expect=2*len(data)+merges+(nrun if compact else len(active));assert z['work']==z['actual']==expect,(z['work'],expect);work+=expect;flat+=sum(len(known[k][1]) for k in active)
        while front+1 in known:front+=1
        assert z['front']==front;remaining=sorted(k for k in known if k>front);resident=runs(remaining) if compact else len(remaining);assert z['slot_bytes']==resident*len(encode(ident(Q)));issued_n=sum(json.loads(t['request'])['version']<=count for t in all_tickets);assert z['tail']==resident+issued_n-len(known);assert z['tail']<=TAIL;peak=max(peak,z['slot_bytes']);peakslots=max(peakslots,z['tail']);count+=1;snap[count]=(S.copy(),J.copy(),theta.copy(),None if shadow is None else shadow.copy(),origin)
        actual=None
        if observed is not None:
            sa,ja=observed[t];close('live_state',S,sa);close('live_jet',J,ja);assert sha(array(sa))==ev['digest'] and sha(array(ja))==c['jdigest'];actual=dict(S=sa.tolist(),J=ja.tolist())
        rows.append(dict(ticket=t,request=q,reply=e,frozen=dict(f),credit=dict(c),refine=dict(z),event=dict(ev),prediction=json.loads(x['pred']),actual=actual))
    r,state=b.state();m,T,LJ,Q=b.medium();close('state',S,state);close('jet',J,LJ);close('theta',theta,T);assert r['version']==count and m['eligible']==eligible and m['edits']==edits and m['credit_n']==credits;assert b.report()['tail']==0 and b.report()['front']==len(all_tickets);assert dict((x['source'],(x['offset'],x['prev'])) for x in b.c.execute('SELECT * FROM cursor'))==cursor
    for k in range(Q.shape[1]):
        zz=[oracle(known,np.zeros((2,0)),sign*1e-5*Q[:,k])[0] for sign in (-1,1)];close('finite_diff',(zz[1]-zz[0])/2e-5,J[:,k],1e-7)
    bal=initial;held={};minbal=bal;expenses=collections.Counter();ledger=[dict(x) for x in b.c.execute('SELECT * FROM ledger ORDER BY seq')]
    byid={r['ticket']:r for r in rows};seen=set()
    for row in ledger:
        k,t,d=row['kind'],row['ticket'],row['delta'];bal+=d;minbal=min(bal,minbal)
        if k=='reserve':
            z=byid[t];q=z['request'];assert t not in held;assert -d==BASE+BYTE*q['n']+z['frozen']['extra']+reserve(q['n']);held[t]=-d;expenses['read']+=BASE+BYTE*q['n'];expenses['trace_eval']+=z['frozen']['extra'];expenses['macro']+=reserve(q['n'])
        elif k=='refund':
            z=byid[t];q=z['request'];n=len(bytes.fromhex(z['reply']['data']));assert held.pop(t)==BASE+BYTE*q['n']+z['frozen']['extra']+reserve(q['n']);assert d==BYTE*(q['n']-n)+reserve(q['n'])-z['refine']['actual'];expenses['read']-=BYTE*(q['n']-n);expenses['macro']-=reserve(q['n'])-z['refine']['actual'];assert t not in seen;seen.add(t)
        elif k=='edit':assert d==-EDIT and byid[t]['credit']['edit_fee']==EDIT;expenses['edit']-=d
        else:assert k=='grant' and d>=0
        assert bal>=SAFE and bal+sum(held.values())<=CAP
    assert bal==r['wallet'] and not held and p.c.execute('SELECT COUNT(*) FROM receipt').fetchone()[0]==count
    return dict(events=count,bytes=sum(len(v[1]) for v in known.values()),late=late,dual_checks=dual_checks,errors=dict(errors),arrival_max_difference=arrivaldiff,arrival_final_difference=float(np.max(abs(arrival-S))),first_nll=float(np.mean(first)),expenses=dict(expenses),minwallet=minbal,work=work,flat_replayed_bytes=flat,peak_slot_bytes=peak,peak_tail=peakslots,edits=edits,credits=credits,reasons=dict(reasons)),dict(rows=rows,ledger=ledger)

def run(mode,schedule,root=None,compact=True):
    root=HERE.parent if root is None else Path(root);paths={'contract':root/'v219_closure/FINAL_CONTRACT.zh.md','history':root/'v2128_live_economy/README.zh.md'}
    with tempfile.TemporaryDirectory() as d:
        bp=Path(d)/'b';pp=Path(d)/'p';b=Causal(bp);p=Port(pp);b.init('witness',mode=mode,compact=compact);sources={k:p.register(k,v) for k,v in paths.items()};dup=0;reopens=0;denied=0;observed={}
        def submit(s,n):
            t=b.issue(s,n);b.dispatch(p,t);return t
        def settle(t):
            nonlocal dup
            assert b.commit(p,t);observed[t]=(b.state()[1],b.medium()[2]);before=b.report();assert not b.commit(p,t);assert before==b.report();dup+=1
        def reopen():
            nonlocal b,p,reopens
            b.c.close();p.c.close();b=Causal(bp);p=Port(pp);reopens+=1
        for i in range(4 if schedule=='longlag' else 8 if schedule=='lag' else 16):
            b.grant(2048)
            if schedule=='sequential':
                for s in paths:settle(submit(s,32))
            elif schedule=='reverse':
                a=submit('contract',32);z=submit('history',32);settle(z);reopen();settle(a)
            elif schedule in ('lag','longlag'):
                a=submit('contract',16)
                for j in range(15 if schedule=='longlag' else TAIL-1):settle(submit('history',16))
                if not compact:
                    try:b.issue('history',16)
                    except ValueError as ex:assert 'capacity' in str(ex);denied+=1
                    else:raise AssertionError('unbounded issue')
                reopen();settle(a)
            if schedule=='sequential':reopen()
        a,trace=audit(b,p,observed=observed);result=dict(mode=mode,schedule=schedule,compact=compact,sources=sources,reopens=reopens,duplicates=dup,denied=denied,body=b.report(),audit=a);b.c.close();p.c.close();return result,trace
if __name__=='__main__':
    torch.set_num_threads(1);out=[]
    cases=[(s,c) for s in ('sequential','reverse','lag') for c in (False,True)]+[('longlag',True)]
    if len(sys.argv)>1:cases=[(s,c) for s,c in cases if s in sys.argv[1:]]
    for schedule,compact in cases:
        for mode in ('fixed','rank1','full'):
            r,t=run(mode,schedule,compact=compact);out.append(r);print(pack(r),flush=True)
            name=f'{schedule}_{mode}_{"merged" if compact else "split"}';(HERE/(name+'.summary.json')).write_text(json.dumps(r,indent=2,ensure_ascii=False))
            with gzip.GzipFile(filename=str(HERE/f'{schedule}_{mode}_{"merged" if compact else "split"}.json.gz'),mode='wb',mtime=0) as f:f.write(pack(t).encode())
    (HERE/('summary_'+('_'.join(sys.argv[1:]) or 'all')+'.json')).write_text(json.dumps(out,indent=2,ensure_ascii=False))
