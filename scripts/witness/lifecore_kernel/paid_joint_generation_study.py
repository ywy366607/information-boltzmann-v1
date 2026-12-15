"""Native joint-word executor candidate; reuse the original Phase4 exam.

No new worlds, learning policy, or persistent organizations. Both arms use
the same existing factory, historical inputs, duties, tariffs, and independent
cold oracles. The opt-in changes only a funded joint post_build emitter.
Shadow SQL and timing are not charged to, or used by, the body.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import numpy as np
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

from . import phase6_cumulative_study as ps, unified_body as ub


def study(output, all_contexts=False):
    result=dict(base='2bf274bcb2799e51d8b0e9009c65121ea8ea0507',
                controlled=True, complete=False, rows=[])
    def publish():
        output.parent.mkdir(parents=True,exist_ok=True)
        temp=output.with_name(output.name+'.partial-write')
        temp.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        temp.replace(output)
    def dig(x):
        return sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
    def snapshot(path):
        # The original exam has closed the DB; read only.
        db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
        try:
            receipts=[list(x) for x in db.execute(
                'SELECT id,request,reply,settled_version FROM ticket ORDER BY rowid')]
            schedule=[list(x) for x in db.execute(
                'SELECT ticket,reason,theta_before,theta_after FROM credit ORDER BY settle_version')]
            ev=[list(x) for x in db.execute(
                'SELECT reader,edit,edit_applied,cut,status,gain,shapley_gain,joint_partner,joint_gamma '
                'FROM evidence ORDER BY seq')]
            return dict(receipts=dig(receipts),schedule=dig(schedule),evidence=ev)
        finally:db.close()
    with TemporaryDirectory() as d:
        root=Path(d)
        archive,hashes=ps.unpack(root/'unpack')
        result['archive_hashes']=hashes
        contexts=[('sequential',512),('reverse',512)]
        if all_contexts: contexts.append(('sequential',256))
        for schedule,grant in contexts:
            row=dict(schedule=schedule,grant=grant,arms={})
            for enabled in (False,True):
                rt=ub.unified_body_type(archive,share_joint_words=enabled)
                rt[2].P.torch.set_num_threads(1)
                original=ub.UnifiedArtifactMaterial.produce_metered_irreversible
                builds=[]
                def trace(self,step_name,ledger_kind,uses_rights,makes_rights,rights_now,
                          wallet_now,tail_stock,max_escrow_cash,work_units_per_cash,
                          charge_fn,emit_fn,detail=None,step_id=None):
                    t0=process_time()
                    out=original(self,step_name,ledger_kind,uses_rights,makes_rights,rights_now,
                        wallet_now,tail_stock,max_escrow_cash,work_units_per_cash,
                        charge_fn,emit_fn,detail,step_id)
                    if step_name=='post_build' and (detail or {}).get('joint'):
                        ok,built,m,fee=out
                        cpu=process_time()-t0
                        # Shadow identity for pairing; never fed to the executor.
                        t=detail['reader']
                        q=json.loads(self.c.execute('SELECT request FROM ticket WHERE id=?',(t,)).fetchone()[0])
                        cut=int(q['version'])
                        word=[list(x) for x in self.c.execute(
                            'SELECT t.id,t.request,t.reply,t.settled_version,f.theta FROM ticket t '
                            'JOIN frozen f ON f.ticket=t.id WHERE t.settled_version<=? ORDER BY t.rowid',(cut,))]
                        edits=[list(x) for x in self.c.execute(
                            'SELECT ticket,settle_version,reason,theta_before,theta_after,grad FROM credit '
                            'WHERE settle_version<=? ORDER BY settle_version',(cut,))]
                        builds.append(dict(reader=t,edit=detail['edit'],cut=cut,word=dig(word),edit_history=dig(edits),
                            start=detail['start'],route=detail['route'],applied=detail['applied'],
                            ok=ok,work=m.spent,fee=fee,quote=max_escrow_cash,
                            paid_guard_work=m.by_op.get('fork_word_compare',0)+m.by_op.get('fork_word_bind',0),
                            by_op=dict(m.by_op),wallet=wallet_now,tail=tail_stock.cash,
                            cpu=cpu,
                            terminals=[x.tolist() for x in built] if ok and built is not None else []))
                    return out
                wd=root/f'{schedule}-{grant}-{int(enabled)}';wd.mkdir()
                with patch.object(ub.UnifiedArtifactMaterial,'produce_metered_irreversible',trace):
                    res=ps.run_phase4_exam(rt,wd,schedule,grant,'unified_full','factored')
                snap=snapshot(wd/'body')
                arm=dict(summary=res,builds=builds,**snap)
                row['arms']['shared' if enabled else 'native']=arm
            a,b=row['arms']['native'],row['arms']['shared']
            key=lambda x:(x['reader'],x['edit'],x['applied'],x['start'],x['route'],x['word'],x['edit_history'])
            cold={key(x):x for x in a['builds'] if x['ok']}
            pairs=[]
            for x in b['builds']:
                y=cold.get(key(x))
                if y is None or not x['ok'] or not x['paid_guard_work']:
                    continue
                err=float(np.max(np.abs(np.asarray(y['terminals'])-np.asarray(x['terminals'])),initial=0))
                assert err<3e-11,err
                pairs.append(dict(reader=x['reader'],edit=x['edit'],cut=x['cut'],
                    cold_work=y['work'],shared_work=x['work'],cold_fee=y['fee'],shared_fee=x['fee'],error=err))
            row['comparison']=dict(
                matched_joint_cuts=pairs,
                same_receipts=a['receipts']==b['receipts'],
                same_schedule=a['schedule']==b['schedule'],
                full_cost_delta=b['summary']['cost']-a['summary']['cost'],
                native_joint_fee=sum(x['fee'] for x in a['builds']),
                shared_joint_fee=sum(x['fee'] for x in b['builds']),
                actual_shared_calls=sum(x['paid_guard_work']>0 and x['ok'] for x in b['builds']),
                native_duties=a['summary']['uses'],shared_duties=b['summary']['uses'])
            result['rows'].append(row);publish()
            print(schedule,grant,row['comparison'],flush=True)
        result['complete']=True;publish()
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--all',action='store_true')
    a=p.parse_args();study(a.output,a.all)
