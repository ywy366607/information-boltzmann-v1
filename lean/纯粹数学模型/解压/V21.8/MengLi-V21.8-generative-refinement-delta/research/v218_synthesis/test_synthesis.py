import unittest
from synthesis import *
from audit_synthesis import geometry,dp_bridge,physical_audit
class Test(unittest.TestCase):
 def test_no_evidence_from_build(self):
    b=prior();self.assertEqual(branches(b,buildrow()),((0,F(1),b),));self.assertIsNone(certificate(b,lambda x:parity(x&7)))
 def test_recovery_resource(self):
    p=Planner('rich','ephemeral');q=Planner('rich','primitive');self.assertEqual(p.solve(1,7,6,(),5,1)[0],15);self.assertEqual(q.solve(1,7,6,(),5,1)[0],0)
 def test_opaque(self):
    p=Planner('opaque','persistent');self.assertFalse(any(a[0][0]=='build' for a in p.options(1,10,(),5)))
 def test_stale(self):
    b=receipt(prior(),4,0);self.assertEqual(certificate(b,lambda x:parity(x&3)^parity(x&7)),0);b=receipt(prior(),3,0);self.assertIsNone(certificate(b,lambda x:parity(x&7)))
 def test_geometry(self):self.assertEqual(geometry()['closure_checks'],1024)
 def test_dp(self):self.assertEqual(dp_bridge()['exact_value_checks'],1032)
 def test_replay(self):physical_audit(json.loads(json.dumps(run('scarce','persistent',21800,12))))
 def test_no_recursive_without_parent(self):self.assertNotIn(7,[r[0] for r in recipes(())]);self.assertIn((7,4,3),recipes((3,)))
if __name__=='__main__':unittest.main()
