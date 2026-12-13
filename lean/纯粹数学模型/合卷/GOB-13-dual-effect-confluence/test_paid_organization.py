import unittest
from paid_organization import *
class Tests(unittest.TestCase):
 def setUp(self):self.f=Family(load(11),81011)
 def test_compilation_exact_pending(self):
  b=Body(self.f,'cert_cache');c=Body(self.f,'cert');t=b.issue(2);tt=c.issue(2);b.compile(0);b.tick();c.tick();t2=b.issue(4);tt2=c.issue(4);b.compile(1);b.compile(2);self.assertTrue(b.settle(t2,1));self.assertTrue(c.settle(tt2,1));self.assertTrue(b.settle(t,0));self.assertTrue(c.settle(tt,0));self.assertLess(np.max(abs(b.b-c.b)),1e-12);self.assertFalse(b.settle(t,0));self.assertFalse(b.rows);self.assertGreater(b.max_cache_live,2*N)
 def test_evidence_and_refinement(self):
  b=Body(self.f,'one');c=Body(self.f,'full');forbidden=b.b.copy();b.plan(1,120,2400);self.assertTrue(np.array_equal(b.b,forbidden));self.assertEqual(b.commits,0)
  for a,e in [(0,1),(2,0),(3,1),(4,1)]:
   b.tick();c.tick();b.settle(b.issue(a),e);c.settle(c.issue(a),e)
  self.assertLess(np.max(abs(b.b-c.b)),1e-12)
 def test_bounds(self):
  for target in (0,1):
   b=Body(self.f,'cert');p,rec=b.plan(target,120,2400);f=Body(self.f,'full');p2,rr=f.plan(target,120,2400);scores=sum(f.group(j,target,PROBES)[0] for j in range(N));self.assertLessEqual(scores.max()-scores[PROGRAMS.index(p)],rec['gap']+1e-12)
 def test_hazard_preserves_Az(self):
  b=Body(self.f,'full');b.settle(b.issue(4),1);old=b.b.reshape(N,N,R).sum(1);b.tick();self.assertLess(np.max(abs(b.b.reshape(N,N,R).sum(1)-old)),1e-12)
 def test_common_support(self):
  b=Body(self.f,'economic');p,rec=b.plan(1,0,2400);self.assertIsNone(p[0]);self.assertGreater(b.b.min(),0);self.assertEqual(b.commits,0)
 def test_probability(self):
  b=Body(self.f,'full_cache');b.compile(0);b.compile(1);b.compile(2)
  for a in GOALS:self.assertAlmostEqual(b.forecast(a).sum(),1)
if __name__=='__main__':unittest.main()
