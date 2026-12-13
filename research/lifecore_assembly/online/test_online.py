from pathlib import Path
import tempfile,json
import pytest
from online import Online,P,HERE
from audit_online import audit


def test_saved_online_replay():
    data=json.loads((HERE/'results.json').read_text())
    a=audit(data);assert a['totals']['paid_observed']==57 and a['totals']['feedback_blocks']==34
    assert a['max_gain_error']<3e-11


def test_atomic_postuse_rollback():
    class Fault(Online):
        def postuse_credit(self,t,q,data,p):
            super().postuse_credit(t,q,data,p)
            raise RuntimeError('injected after postuse')
    with tempfile.TemporaryDirectory() as d:
        bp=Path(d)/'body';pp=Path(d)/'port';b=Online(bp);p=P.Port(pp)
        p.register('contract',HERE.parent/'research/v219_closure/FINAL_CONTRACT.zh.md');b.init('sham')
        for _ in range(5):
            b.grant(4096);t=b.issue('contract',8);b.dispatch(p,t);assert b.commit(p,t)
        b.grant(4096);t=b.issue('contract',8);b.dispatch(p,t);b.c.close();b=Fault(bp)
        def snapshot(b):
            return (b.report(),[tuple(x) for x in b.c.execute('SELECT * FROM ledger')],[tuple(x) for x in b.c.execute('SELECT * FROM postuse')],[tuple(x) for x in b.c.execute('SELECT * FROM credit')])
        before=snapshot(b)
        with pytest.raises(RuntimeError,match='injected after postuse'):b.commit(p,t)
        assert snapshot(b)==before;b.c.close();b=Online(bp);assert b.commit(p,t)
        after=snapshot(b);assert not b.commit(p,t) and snapshot(b)==after
        b.c.close();p.c.close()
