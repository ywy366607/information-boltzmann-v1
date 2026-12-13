import unittest,common as C,json,gzip
from audit_common import replay
class Test(unittest.TestCase):
 def test_compile(self):
    for a in range(8):
        for b in range(1,8):self.assertEqual(C.compile_vector(a,C.vector(a),b),C.vector(b))
 def test_permissions(self):
    p=C.Planner('rich','joint');acts=[x[0] for x in p.options(1,7,16,(),7,5)];self.assertNotIn(('read',7),acts);self.assertIn(('build',3,1,2),acts)
 def test_catalysis_cost(self):
    p=C.Planner('rich','joint');q=C.Planner('rich','joint_uncoupled');self.assertEqual(p.compile_fee(3,7),1);self.assertEqual(q.compile_fee(3,7),2)
 def test_receipt(self):
    s=C.S;mu=s.prior();self.assertEqual(s.branches(mu,s.buildrow()),((0,C.F(1),mu),));self.assertIsNone(s.certificate(mu,lambda x:s.parity(x&7)))
 def test_saved_replay(self):
    for w in ('rich','scarce'):
        fs=json.load(gzip.open(C.HERE/(w+'.json.gz')))
        for f in fs:replay(f)
 def test_fresh_repeat(self):
    f=next(f for f in json.load(gzip.open(C.HERE/'rich.json.gz')) if f['mode']=='joint');g=C.run(C.Planner('rich','joint'), 'rich','joint',f['seed'],T=8);self.assertEqual(json.loads(json.dumps(g['rows'])),f['rows'][:8])
if __name__=='__main__':unittest.main()
