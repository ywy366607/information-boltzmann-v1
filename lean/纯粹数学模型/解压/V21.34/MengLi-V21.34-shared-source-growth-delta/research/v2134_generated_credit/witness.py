"""Independent historical NumPy oracle, no full gradient supplied to live policy."""
from growth import *
import tempfile,collections,gzip
sys.path.insert(0,str(HERE.parent/'v2131_causal_continuation'))
import audit_causal as A
from shared import SharedFull

def run(mode,schedule,steps=36,grant=512,paths=None):
    paths=paths or {'contract':HERE.parent/'v219_closure/FINAL_CONTRACT.zh.md','history':HERE.parent/'v2128_live_economy/README.zh.md'}
    cls=SharedFull if mode=='shared_full' else Growth
    with tempfile.TemporaryDirectory() as d:
        bp=Path(d)/'body';pp=Path(d)/'port';b=cls(bp);b.init('body',mode=mode);p=P.Port(pp);sources={s:p.register(s,f) for s,f in paths.items()};raw={s:f.read_bytes() for s,f in paths.items()};known={};issued={};rows=[];theta=np.zeros(2);errors=collections.Counter();counts=collections.Counter();fees=collections.Counter();losses=[];signals=[];origins={};offsets=collections.Counter();prevs={s:-1 for s in paths};dups=0
        def close(name,x,y):
            e=float(np.max(np.abs(np.asarray(x)-np.asarray(y)),initial=0));errors[name]=max(errors[name],e);assert e<3e-11,(name,e)
        def oracle():return A.oracle(known,np.eye(2))
        def issue(src):
            t=b.issue(src,8);x=b.c.execute('SELECT * FROM ticket WHERE id=?',(t,)).fetchone();f=b.c.execute('SELECT * FROM frozen WHERE ticket=?',(t,)).fetchone();q=json.loads(x['request']);Q=b.medium()[3];s,j=oracle();assert q['version']==len(known) and q['offset']==offsets[src] and q['prev']==prevs[src];pr=P.predict(s,src,q['prev']);dl=P.dlogit(j,src,q['prev']);close('pred',json.loads(x['pred']),pr);close('frozen',json.loads(f['dlogit']),Q.T@dl);close('theta',json.loads(f['theta']),theta);issued[t]=(q,theta.copy(),pr,dl,s,j,Q);b.dispatch(p,t);return t
        def settle(t):
            nonlocal theta,dups
            q,th,pr,dl,ss,jj,Q=issued[t];e=json.loads(p.receipt(t)['reply']);data=bytes.fromhex(e['data']);src=q['source'];assert data==raw[src][q['offset']:q['offset']+q['n']] and data;oldS,oldJ=oracle();front=0
            while front+1 in known:front+=1
            assert b.commit(p,t);z=json.loads(b.c.execute('SELECT detail FROM growth WHERE ticket=?',(t,)).fetchone()[0]);c=dict(b.c.execute('SELECT * FROM credit WHERE ticket=?',(t,)).fetchone());r=dict(b.c.execute('SELECT * FROM refine WHERE ticket=?',(t,)).fetchone());g=dl@(pr-P.bits(data[0]));expect=Q@(Q.T@g);counts[z['reason']]+=1
            if z.get('signal') is not None:
                last=known[front];q0,data0,th0=last;prev=data0[-2] if len(data0)>1 else q0['prev'];k=A.audit_key(q0['source'],prev);v=2*P.bits(data0[-1])-1;a,be=1/(1+np.exp(-(BASE_RAW+th0+np.array([4.,0.]))));inj=(1-a)*(oldS-be*v[None,:,None]*k[:,None,:]);sig=float(P.dlogit(inj[:,None],src,q['prev'])[0]@(pr-P.bits(data[0])));close('signal',sig,z['signal']);signals.append([sig,float(g[0]),z['reason']]);assert q['version']==len(known)==front
                if z['reason']=='small':assert abs(sig)<TAU
                else:assert abs(sig)>=TAU
            if z['reason']=='recovered':
                assert q['version']==len(known)==front;expect=g;close('missing_gradient',z['exact'],g[0]);assert z['fee']==2*z['work']+U.READOUT;assert z['work']==sum(2*len(it[1])+1 for seq,it in known.items() if z['start']<seq<=front)
                if z['origin'] is not None:assert z['origin'] in origins and origins[z['origin']]==z['start'] and front-z['start']<=U.LEASE
                if z['birth']:assert z['birth']==U.ARCHIVE;origins[t]=front;ar=b.c.execute('SELECT * FROM archive').fetchone();close('archive_S',read(ar['S'],U.SHAPE),ss);close('archive_J',read(ar['J'],U.JSHAPE),jj[:,0:1]);assert ar['origin']==t and ar['front']==front
            else:assert z['fee']==0 and z['birth']==0
            close('grad',json.loads(c['grad']),expect);close('before',json.loads(c['theta_before']),theta)
            if c['reason']=='edit':assert q['version']==len(known);theta=np.clip(theta-P.RATE*np.clip(expect,-1,1),-P.BOUND,P.BOUND)
            close('after',json.loads(c['theta_after']),theta);close('live_theta',b.medium()[1],theta);offsets[src]+=len(data);prevs[src]=data[-1];known[int(t.split(':')[-1])]=(q,data,th);s,j=oracle();close('state',b.state()[1],s);close('jet',b.medium()[2],np.einsum('hkij,kr->hrij',j,Q));l=P.loss(pr,data[0]);losses.append(l);snap=b.report();assert not b.commit(p,t) and b.report()==snap;dups+=1;rows.append(dict(ticket=t,request=q,reply=e,pred=pr.tolist(),growth=z,credit=c,refine=r,report=snap,oracle_alpha=float(g[0])))
        for i in range(steps):
            b.grant(grant)
            if schedule=='reverse':
                a,z=[issue(s) for s in paths];settle(z);b.c.close();p.c.close();b=cls(bp);p=P.Port(pp);settle(a)
            else:
                for s in paths:settle(issue(s))
                b.c.close();p.c.close();b=cls(bp);p=P.Port(pp)
        ledger=[dict(x) for x in b.c.execute('SELECT * FROM ledger ORDER BY seq')];ls=collections.deque(dict(x) for x in b.c.execute('SELECT * FROM lease ORDER BY seq'));by={x['ticket']:x for x in rows};bal=CAP;held={};minimum=bal;seen=set()
        for x in ledger:
            k,t,d=x['kind'],x['ticket'],x['delta'];bal+=d;minimum=min(minimum,bal)
            if k=='reserve':assert t not in held;held[t]=-d;fees['read_trace_work']-=d
            elif k=='refund':assert t in held;held.pop(t);fees['read_trace_work']-=d
            elif k=='edit':assert -d==by[t]['credit']['edit_fee'];fees[k]-=d
            elif k.startswith('local_'):
                a=ls.popleft();det=json.loads(a['detail']);t=det.pop('ticket');assert det==by[t]['growth'];assert (t,k) not in seen;seen.add((t,k));assert a['kind']==k and a['fee']==-d==det[{'local_inspect':'inspect','local_replay':'fee','local_birth':'birth'}[k]];fees[k]-=d
            else:assert k=='grant' and d>=0
            assert SAFE<=bal and bal+sum(held.values())<=CAP
        assert not ls and not held and bal==b.report()['wallet'] and b.report()['tail']==0
        for row in rows:
            for k,field in [('local_inspect','inspect'),('local_replay','fee'),('local_birth','birth')]:assert ((row['ticket'],k) in seen)==bool(row['growth'][field])
        s=dict(mode=mode,schedule=schedule,steps=steps,bytes=sum(len(v[1]) for v in known.values()),receipts=len(rows),sources=sources,duplicates=dups,reopens=steps,cost=sum(fees.values()),fees=dict(fees),counts=dict(counts),hits=sum(x['growth'].get('origin') is not None and x['growth']['reason']=='recovered' for x in rows),replay_bytes=sum(x['growth'].get('bytes',0) for x in rows),minwallet=minimum,first_nll=float(np.mean(losses)),errors=dict(errors),theta=theta.tolist(),signals=len(signals),missed_large=sum(abs(g)>=TAU and why=='small' for sig,g,why in signals),spurious_small=sum(abs(g)<TAU and why=='recovered' for sig,g,why in signals),body=b.report());b.c.close();p.c.close();return s,dict(rows=rows,ledger=ledger,signals=signals)
if __name__=='__main__':
    torch.set_num_threads(1);schedule=sys.argv[1];out=[]
    for mode in (*MODES,'shared_full'):
        s,t=run(mode,schedule);out.append(s);print(pack(s),flush=True)
        with gzip.GzipFile(filename=str(HERE/f'{schedule}_{mode}.json.gz'),mode='wb',mtime=0) as f:f.write(pack(t).encode())
    (HERE/f'{schedule}.json').write_text(json.dumps(out,indent=2))
