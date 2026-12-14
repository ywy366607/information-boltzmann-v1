"""Controlled same-body replay terminal witness (not automatic policy).

Use Dot's declared substitute files; no claim of preregistered corpus.
One real use_case, one explicitly paid replay, one actual subsequent reader.
Independent cold comparisons are shadow work, not new observations.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .future_use_study import unpack, unified_body_type, SOURCES
from .future_use import replay_fee
from .metered_material import WORK_UNITS_PER_CASH
from .paid_program import ROWS, row_data, contract


def study(root, inputs):
    archive, _ = unpack(root/'unpack')
    B, Port, U, A = unified_body_type(archive)
    P,T = U.P,A.T
    P.torch.set_num_threads(1)
    b,p = B(root/'body'),Port(root/'port')
    b.init(policy='retain')
    for src,file in zip(SOURCES,inputs):
        p.register(src,file)
    result = dict(inputs=[dict(path=str(f),sha256=sha256(f.read_bytes()).hexdigest()) for f in inputs],
                  scope='controlled paid witness; not an enabled bridge policy', completed=False)
    err=0.
    def close(x,y):
        nonlocal err
        e=float(np.max(np.abs(np.asarray(x)-np.asarray(y)),initial=0))
        err=max(err,e);assert e<3e-11,e
    def settle(t):
        b.dispatch(p,t)
        assert b.commit(p,t)
        assert not b.commit(p,t)
    def rows(cut):
        return [row_data(x) for x in b.c.execute(ROWS+'ticket.settled_version<=? ORDER BY ticket.rowid',(cut,))]
    def theta(r):
        return np.array(json.loads(r['frozen']['theta']))
    try:
        for i in range(6):
            b.grant(512);settle(b.issue(SOURCES[i%2],8))
        b.grant(512)
        seed=b.issue(SOURCES[0],8)
        b.open_future(seed,[[SOURCES[0],24,1]],reuse='retain')
        settle(seed)
        if b.future()['stage']=='early':
            settle(b.issue(*b.future()['request']))
        if b.reveal_future(seed,SOURCES[0],24)=='late':
            settle(b.issue(*b.future()['request']))
        assert b.reveal_future(seed,SOURCES[0],24)=='done'
        case=next((o for o in b.continuations('use_case') if o.origin==seed and 'state' in o.payload),None)
        if case is None:
            return dict(result,blocked='no raw retained case')
        c=case.payload;edit=int(c['edit']); th=np.array(c['theta']); signed=th[edit]-th[1-edit]
        cut=int(b.state()[0]['version'])
        v=int(b.c.execute('SELECT settle_version FROM credit WHERE ticket=?',(seed,)).fetchone()[0])
        rr=rows(cut)
        # Restrict this witness to strictly serial exact frozen paths.
        if any(int(x['settled'])!=i+1 for i,x in enumerate(rr)):
            return dict(result,blocked='nonserial path')
        assert [x['ticket'] for x in rr[v:]]==[x[0] for x in c['tickets']]
        for x in rr[v:]:close(theta(x),th[edit])
        candidates=b._candidate_edits(cut)
        cand=next((e for group in candidates for e in group if e[0]==v and e[5]==edit),None)
        if cand is None:
            return dict(result,blocked='ordinary candidate identity not matched')
        close(cand[1],signed)
        zero=np.zeros((P.H,P.D,P.D))
        def cold(word,alt):
            ts=[theta(x)-(signed if alt and T.issued(x)>=v else 0.) for x in word]
            assert all(np.max(abs(t))<=P.BOUND+1e-12 for t in ts)
            return contract(A,'factored',word,ts,zero)[0]
        close(cold(rr[:v],False),c['state'])
        close(cold(rr,False),b.state()[1])
        reference=cold(rr,True)
        # Explicitly buy one existing replay, protecting the original duty floor.
        # This is a test intervention, not a recommendation to buy it online.
        b.grant(512)
        b.material.clear_pending_burns();b.reconcile_unsettled_burns()
        b.c.execute('BEGIN IMMEDIATE')
        try:
            tail,info=b.resolve_duty_tail_stock_metered(None,cut,b.causal_source_belief(),allow_charge=False)
            wallet=int(b.state()[0]['wallet']); quote=replay_fee(c,WORK_UNITS_PER_CASH)
            ok,pair,meter,debit=b.material.produce_metered_irreversible(
                'bridge_witness','future-use',0,0,b.active_rights(cut),wallet,
                tail,quote,WORK_UNITS_PER_CASH,b.charge,
                lambda m:b._use_replay(case,m,return_terminal=True),
                detail=dict(origin=seed,cut=cut,controlled=True))
            b.c.commit();b.material.mark_committed_burns()
        except BaseException:
            b.c.rollback();b.material.clear_pending_burns();b.reconcile_unsettled_burns();raise
        if not ok:
            return dict(result,blocked='replay not affordable',work=meter.spent,debit=debit)
        curve,terminal=pair
        close(terminal,reference)
        assert debit==quote and int(b.state()[0]['wallet'])==wallet-debit
        # Read the already acquired observations through independent cold packet
        # prefixes; the first-byte ordinary reading is NOT the full-use score.
        first=cold(rr[:v],True)
        want=[]
        for row in rr[v:]:
            q=dict(row['request']);data=T.data(row);alt_theta=theta(row)-signed
            factual=b.c.execute('SELECT loss FROM byte_losses WHERE ticket=? ORDER BY pos_in_packet',(row['ticket'],)).fetchall()
            vals=[]
            for j,byte in enumerate(data):
                loss=T.loss(T.logit(first,q),byte); f=float(factual[j][0])
                vals.append(loss-f if edit else f-loss)
                a,be=T.sigmoid(T.BASE+alt_theta);k=T.key(q['source'],q['prev']);ss=a*first
                first=ss+be*(2*T.bits(byte)[None,:]-1-np.einsum('hij,hj->hi',ss,k))[:,:,None]*k[:,None,:]
                q['prev']=byte
            if row['request']['source']==c['source']:
                start=row['request']['offset']
                for j,val in enumerate(vals):
                    if c['offset']<=start+j<c['offset']+c['span']:want.append(val)
        close(want,curve);close(first,terminal)
        # No extra edit or action is executed for the counterfactual.
        t=b.issue(SOURCES[1],8);settle(t)
        q=json.loads(b.c.execute('SELECT request FROM ticket WHERE id=?',(t,)).fetchone()[0])
        assert int(q['version'])==cut
        reader=rows(cut+1)[-1]; data=T.data(reader)
        if not data:return dict(result,blocked='empty next reader')
        close(terminal,cold(rows(cut),True))
        fact=float(b.c.execute('SELECT loss FROM byte_losses WHERE ticket=? ORDER BY pos_in_packet LIMIT 1',(t,)).fetchone()[0])
        alt=T.loss(T.logit(terminal,q),data[0]); cold_alt=T.loss(T.logit(reference,q),data[0]);close(alt,cold_alt)
        gain=(alt-fact) if edit else (fact-alt)
        # Check that an original readout obligation remains executable.
        assert b.submit('bridge-duty',SOURCES[1])=='pending'
        outcome,_=b.fulfill('bridge-duty')
        result.update(completed=True,origin=seed,edit_version=v,applied=bool(edit),reader=t,
                      actual_edit_identity_verified=True,curve=list(map(float,curve)),
                      use_score=float(np.clip(sum(curve),-1,1)),ordinary_same_edit_gain=gain,
                      replay_work=meter.spent,replay_debit=debit,quote=quote,
                      wallet_before=wallet,wallet_after_payment=wallet-debit,duty_floor=tail.cash,
                      original_duty=outcome,max_abs_error=err,
                      ordinary_selected_same_edit=bool(b.c.execute(
                          "SELECT 1 FROM evidence WHERE reader=? AND edit=? AND status='observed'",(t,v)).fetchone()))
        assert outcome=='done'
        return result
    finally:
        b.close();p.c.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path)
    ap.add_argument('--inputs',nargs=2,type=Path,default=[Path('CLAUDE.md'),Path('docs/information_boltzmann/lifecore_assembly/CORE_COMPACT.md')])
    args=ap.parse_args()
    with TemporaryDirectory() as d: out=study(Path(d),args.inputs)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
