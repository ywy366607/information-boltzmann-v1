import unittest, json, gzip, zipfile
from pathlib import Path
import numpy as np
from assembly import Arena,domain,certificates,theta_for,T
from guard_check import check
from live_use import U,recover_alpha,ROOT
import test_use

class Contract(unittest.TestCase):
    def test_old_joint_guard(self):
        z=check();self.assertEqual(z['covered'],2938);self.assertIn([2,5],[list(x) for x in z['refutations']])
    def test_generated_program_compose(self):
        p=ROOT/'v2131_causal_continuation'/'reverse_full_merged.json.gz'
        rows=sorted(json.load(gzip.open(p))['rows'],key=T.num)[:4]
        th=[np.array(json.loads(r['frozen']['theta'])) for r in rows];a=Arena();x=a.build(rows[:2],th[:2]);y=a.build(rows[2:],th[2:]);z=a.then(x,y);w=a.build(rows,th);np.testing.assert_allclose(z.run(T.zero(0)),w.run(T.zero(0)),atol=3e-12,rtol=0);self.assertEqual(z.word,w.word)
    def test_not_yet_exposed(self):
        p=ROOT/'v2131_causal_continuation'/'reverse_full_merged.json.gz';rows=json.load(gzip.open(p))['rows'][:2];a=Arena();k,p,ids,bad=domain(rows,[(999,np.array([.2,.1]))],a);g,s=certificates(k,ids);self.assertEqual(ids[(0,)],ids[(1,)]);self.assertEqual(s['retained_conditions'],0);self.assertEqual(a.stats['births'],0)

if __name__=='__main__':
    old=U.Use.recover_alpha;U.Use.recover_alpha=recover_alpha;U.torch.set_num_threads(1)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Contract)
    for name in ('test_use_cut_and_budget','test_cutpoint_and_identity','test_pending_file_blocks_demand','test_expiration'):
        suite.addTest(test_use.Tests(name))
    try:
        result=unittest.TextTestRunner(verbosity=2).run(suite)
    finally:U.Use.recover_alpha=old
    if not result.wasSuccessful():raise SystemExit(1)
