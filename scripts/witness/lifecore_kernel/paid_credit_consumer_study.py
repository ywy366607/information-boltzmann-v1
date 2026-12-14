"""LC09/15/19/21 controlled substitution of ONE already-paid alternate state.

No change to production body or policy. The consumer is the existing native
post_build call, after its own candidate selection and domain proof. The
experimental wrapper substitutes only the emitter of an exact same-cut,
single-mask build. It never selects a candidate, writes evidence, or compiles
a policy. Both paid arms buy the same raw-use replay; the unpaid native arm
measures the cost of creating a donor solely for this use. No autonomous
or full-lifecycle claim. Default warmup=1 reproduces Dot's rejected arm.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from .future_use_study import unpack, unified_body_type, SOURCES
from .phase6_cumulative_study import reconcile_v6
from .future_use import replay_fee
from .metered_material import WORK_UNITS_PER_CASH
from .paid_program import ROWS, row_data
from .unified_material import prefix_digest

BASE = '10669b600182abd332bc610fd4b61b56134d460f'
ARMS = ('native', 'paid_cold', 'paid_shared', 'wrong_arm', 'wrong_word')


def run_arm(rt, root, inputs, warmup, arm):
    B, Port, U, A = rt
    P, T = U.P, A.T
    b, p = B(root/'body'), Port(root/'port')
    b.init(policy='retain')
    for src, file in zip(SOURCES, inputs):
        p.register(src, file)
    out = dict(arm=arm, warmup=warmup, completed=False, builds=[], guards=[])
    alt_outputs = []
    def settle(t):
        b.dispatch(p,t)
        assert b.commit(p,t)
        assert not b.commit(p,t)
    def word(cut, meter):
        meter.spend(1,'bridge_word_header')
        cur = b.c.execute(ROWS+'ticket.settled_version<=? ORDER BY ticket.rowid',(cut,))
        rows = []
        for _ in range(cut):
            meter.spend(1,'bridge_word_row')
            row = cur.fetchone()
            if row is None:
                return None
            rows.append(row_data(row))
        meter.spend(1,'bridge_word_end')
        if cur.fetchone() is not None:
            return None
        if any(int(x['settled']) != i+1 or T.issued(x) != i for i,x in enumerate(rows)):
            return None
        return rows
    def theta(row):
        return np.array(json.loads(row['frozen']['theta']))
    try:
        for i in range(warmup):
            b.grant(512); settle(b.issue(SOURCES[i%2],8))
        b.grant(512)
        seed = b.issue(SOURCES[0],8)
        b.open_future(seed,[[SOURCES[0],24,1]],reuse='retain')
        settle(seed)
        f = b.future()
        if f is not None and f['stage']=='early':
            settle(b.issue(*f['request']))
        if b.reveal_future(seed,SOURCES[0],24)=='late':
            settle(b.issue(*b.future()['request']))
        assert b.reveal_future(seed,SOURCES[0],24)=='done'
        case = next((o for o in b.continuations('use_case')
                     if o.origin==seed and 'state' in o.payload), None)
        if case is None:
            return dict(out,blocked='no raw native use_case'), None
        c = case.payload
        cut = int(b.state()[0]['version'])
        applied = int(c['edit'])
        th = np.asarray(c['theta'])
        out.update(origin=seed,cut=cut,applied=bool(applied))
        b.grant(512)
        donor = None
        produce = b.material.produce_metered_irreversible
        if arm != 'native':
            def certify_and_replay(m):
                m.spend(1,'bridge_credit_identity')
                cr = b.c.execute('SELECT * FROM credit WHERE ticket=?',(seed,)).fetchone()
                if cr is None:
                    return None
                v = int(cr['settle_version'])
                before = np.asarray(json.loads(cr['theta_before']))
                after = np.asarray(json.loads(cr['theta_after']))
                if applied:
                    if cr['reason']!='edit' or not np.array_equal(before,th[0]) or not np.array_equal(after,th[1]):
                        return None
                else:
                    if cr['reason']!='postgate' or cr['grad'] is None or not np.array_equal(before,th[0]) or not np.array_equal(after,th[0]):
                        return None
                    grad = np.asarray(json.loads(cr['grad']))
                    candidate = np.clip(before-P.RATE*np.clip(grad,-1,1),-P.BOUND,P.BOUND)
                    if not np.array_equal(candidate,th[1]) or np.array_equal(candidate,before):
                        return None
                rr = word(cut,m)
                m.spend(1,'bridge_word_contract')
                if (rr is None or not 0<v<cut or rr[v-1]['ticket']!=seed
                    or not np.array_equal(theta(rr[v-1]),th[0])
                    or [[x['ticket'],len(T.data(x))] for x in rr[v:]] != c['tickets']
                    or any(not np.array_equal(theta(x),th[applied]) for x in rr[v:])
                    or not np.all(np.isfinite(th)) or np.max(abs(th))>P.BOUND+1e-12):
                    return None
                curve, terminal = b._use_replay(case,m,return_terminal=True)
                return dict(v=v,applied=applied,cut=cut,word=prefix_digest(rr),
                            curve=curve,terminal=terminal,credit=tuple(cr))
            b.reconcile_unsettled_burns(); b.material.clear_pending_burns()
            b.c.execute('BEGIN IMMEDIATE')
            try:
                tail,_ = b.resolve_duty_tail_stock_metered(None,cut,b.causal_source_belief(),allow_charge=False)
                quote = replay_fee(c,WORK_UNITS_PER_CASH)+math.ceil((cut+4)/WORK_UNITS_PER_CASH)
                ok, donor, m, fee = produce('bridge_donor','future-use',0,0,b.active_rights(cut),
                    int(b.state()[0]['wallet']),tail,quote,WORK_UNITS_PER_CASH,b.charge,
                    certify_and_replay,detail=dict(origin=seed,controlled=True))
                b.c.commit(); b.material.mark_committed_burns()
            except BaseException:
                b.c.rollback(); b.material.clear_pending_burns(); b.reconcile_unsettled_burns(); raise
            out['donor_payment']=dict(ok=ok,work=m.spent,fee=fee,by_op=dict(m.by_op))
            if not ok or donor is None:
                return dict(out,blocked='paid donor refused or incomplete'),None
            out.update(edit_version=donor['v'],use_score=float(np.clip(sum(donor['curve']),-1,1)),
                       terminal_bytes=int(donor['terminal'].nbytes))
            # Negative controls alter only the experimental read request.
            expected_arm = 1-applied if arm=='wrong_arm' else applied
            expected_word = 'wrong' if arm=='wrong_word' else donor['word']
        t = b.issue(SOURCES[1],8)
        q = json.loads(b.c.execute('SELECT request FROM ticket WHERE id=?',(t,)).fetchone()[0])
        assert int(q['version'])==cut
        def intercept(step_name, ledger_kind, uses_rights, makes_rights, rights_now,
                      wallet_now, tail_stock, max_escrow_cash, work_units_per_cash,
                      charge_fn, emit_fn, detail=None, step_id=None):
            if step_name!='post_build' or (detail or {}).get('reader')!=t:
                return produce(step_name,ledger_kind,uses_rights,makes_rights,rights_now,
                    wallet_now,tail_stock,max_escrow_cash,work_units_per_cash,charge_fn,emit_fn,detail,step_id)
            used = False
            # Native selection/proof already ran. Do not replace a joint mask,
            # an alt_state continuation, or a different revision's build.
            if (arm in ('paid_shared','wrong_arm','wrong_word') and donor is not None
                and not detail['joint'] and int(detail['edit'])==donor['v']):
                gquote = cut+5
                # Protect the full original cold quote while buying the guard.
                if wallet_now-tail_stock.cash >= max_escrow_cash+gquote:
                    def guard(m):
                        m.spend(1,'bridge_reader_identity')
                        m.spend(1,'bridge_credit_recheck')
                        cr = b.c.execute('SELECT * FROM credit WHERE ticket=?',(seed,)).fetchone()
                        rr = word(cut,m)
                        m.spend(1,'bridge_exact_word')
                        return (cr is not None and tuple(cr)==donor['credit'] and rr is not None and int(detail['applied'])==donor['applied']==expected_arm
                                and int(b.state()[0]['version'])==donor['cut']
                                and prefix_digest(rr)==donor['word']==expected_word)
                    protected = type(tail_stock)(tail_stock.tools,tail_stock.cash+max_escrow_cash)
                    gok, compatible, gm, gfee = produce('bridge_guard','bridge-guard',0,0,rights_now,
                        wallet_now,protected,gquote,1,charge_fn,guard,detail=dict(reader=t,origin=seed))
                    out['guards'].append(dict(ok=gok,match=bool(compatible),work=gm.spent,fee=gfee,by_op=dict(gm.by_op)))
                    wallet_now = int(b.state()[0]['wallet'])
                    used = bool(gok and compatible)
                else:
                    out['guards'].append(dict(match=False,reason='guard would displace cold fallback'))
            if used:
                def emit_fn(m):
                    m.spend(1,'bridge_terminal_read')
                    return donor['terminal'],None,None
            ok, built, m, fee = produce(step_name,ledger_kind,uses_rights,makes_rights,rights_now,
                wallet_now,tail_stock,max_escrow_cash,work_units_per_cash,charge_fn,emit_fn,
                dict(detail,controlled_shared_terminal=used),step_id)
            out['builds'].append(dict(ok=ok,used=used,work=m.spent,fee=fee,
                by_op=dict(m.by_op),cold_quote=max_escrow_cash,edit=detail['edit'],
                applied=detail['applied'],joint=detail['joint'],route=detail['route']))
            if ok and built is not None:
                alt_outputs.append(np.asarray(built[0]).copy())
            return ok,built,m,fee
        with patch.object(b.material,'produce_metered_irreversible',intercept):
            settle(t)
        assert b.submit('bridge-duty',SOURCES[1])=='pending'
        status,_ = b.fulfill('bridge-duty')
        fin = reconcile_v6(b,P)
        ev = [dict(x) for x in b.c.execute(
            'SELECT edit,edit_applied,cut,status,route,gain,shapley_gain,joint_partner,joint_gamma FROM evidence WHERE reader=? ORDER BY seq',(t,))]
        receipts = [list(x) for x in b.c.execute('SELECT id,request,reply,settled_version FROM ticket ORDER BY rowid')]
        credits = [list(x) for x in b.c.execute('SELECT ticket,reason,theta_before,theta_after FROM credit ORDER BY settle_version')]
        out.update(completed=True,reader=t,duty=status,evidence=ev,finance=fin,
                   receipt_digest=sha256(json.dumps(receipts).encode()).hexdigest(),
                   schedule_digest=sha256(json.dumps(credits).encode()).hexdigest())
        # Shadow instrumentation only; no cold producer was called in the shared arm.
        return out, dict(alt=alt_outputs,state=np.asarray(b.state()[1]).copy(),theta=np.asarray(b.medium()[1]).copy())
    finally:
        b.close();p.c.close()


def study(output,inputs,warmup):
    result=dict(base=BASE,controlled=True,complete=False,
                inputs=[dict(path=str(p),sha256=sha256(p.read_bytes()).hexdigest()) for p in inputs],arms=[])
    def publish():
        output.parent.mkdir(parents=True,exist_ok=True)
        tmp=output.with_name(output.name+'.partial-write')
        tmp.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        tmp.replace(output)
    with TemporaryDirectory() as d:
        root=Path(d)
        archive,_=unpack(root/'unpack')
        rt=unified_body_type(archive)
        rt[2].P.torch.set_num_threads(1)
        states={}
        for arm in ARMS:
            wd=root/arm;wd.mkdir()
            row,states[arm]=run_arm(rt,wd,inputs,warmup,arm)
            result['arms'].append(row);publish()
        rows={x['arm']:x for x in result['arms']}
        a,b=rows['paid_cold'],rows['paid_shared']
        n=rows['native']
        if all(x['completed'] for x in (a,b,n)) and any(x['used'] and x['ok'] for x in b['builds']):
            err=lambda x,y:float(np.max(np.abs(x-y),initial=0))
            ca,cb=states['paid_cold'],states['paid_shared']
            ea,eb=a['evidence'],b['evidence']
            keys=('edit','edit_applied','cut','status','joint_partner')
            same_read=(len(ea)==len(eb)==1 and all(ea[0][k]==eb[0][k] for k in keys))
            same_gain=(same_read and ea[0]['gain'] is not None and eb[0]['gain'] is not None
                       and abs(ea[0]['gain']-eb[0]['gain'])<3e-11
                       and abs(ea[0]['shapley_gain']-eb[0]['shapley_gain'])<3e-11)
            alt_error=err(ca['alt'][0],cb['alt'][0]) if len(ca['alt'])==len(cb['alt'])==1 else None
            def negative_preserved(k):
                z=rows[k]
                st=states[k]
                return (z['completed'] and not any(x['used'] for x in z['builds'])
                    and any(g.get('match') is False for g in z['guards'])
                    and z['receipt_digest']==a['receipt_digest']
                    and z['schedule_digest']==a['schedule_digest']
                    and len(st['alt'])==len(ca['alt'])==1
                    and err(st['alt'][0],ca['alt'][0])<3e-11
                    and err(st['state'],ca['state'])<3e-11)
            negative_ok=all(negative_preserved(k) for k in ('wrong_arm','wrong_word'))
            result['comparison']=dict(same_read=bool(same_read),same_gain=bool(same_gain),
                same_receipts=a['receipt_digest']==b['receipt_digest']==n['receipt_digest'],
                same_parameter_schedule=a['schedule_digest']==b['schedule_digest']==n['schedule_digest'],
                alt_error=alt_error,state_error=err(ca['state'],cb['state']),
                theta_error=err(ca['theta'],cb['theta']),negative_controls=negative_ok,
                all_duties=all(x.get('duty')=='done' for x in result['arms']),
                cold_recompute_units=sum(x['work'] for x in a['builds']),
                shared_build_units=sum(x['work'] for x in b['builds']),
                shared_guard_units=sum(x.get('work',0) for x in b['guards']),
                delta_cash_vs_paid_cold=b['finance']['cost']-a['finance']['cost'],
                delta_cash_vs_native=b['finance']['cost']-n['finance']['cost'])
        else:
            result['comparison']=dict(blocked='native target not replaced or donor incomplete')
        result['complete']=True;publish()
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path)
    p.add_argument('--warmup',type=int,default=1)
    p.add_argument('--inputs',nargs=2,type=Path,default=[Path('CLAUDE.md'),Path('docs/information_boltzmann/lifecore_assembly/CORE_COMPACT.md')])
    a=p.parse_args();print(json.dumps(study(a.output,a.inputs,a.warmup),indent=2))
