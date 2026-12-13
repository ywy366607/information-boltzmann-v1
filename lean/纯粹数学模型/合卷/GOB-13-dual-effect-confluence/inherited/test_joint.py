import unittest,itertools
from joint import *
class Test(unittest.TestCase):
 def setUp(self):self.K=joint(np.stack([kernel(),kernel(True)]),.012)
 def test_normalize(self):
  np.testing.assert_allclose(self.K.sum(axis=(1,3)),1,atol=1e-14);self.assertGreater(self.K.min(),0)
 def test_law_correlation(self):
  b=np.zeros(8);c=b.copy();b[[0,5]]=.5;c[[1,4]]=.5
  np.testing.assert_array_equal(project_independent(b),project_independent(c))
  for a in range(2):np.testing.assert_allclose(predict(b,self.K,a),predict(c,self.K,a),atol=1e-12)
  self.assertGreater(max(abs(word(b,self.K,w)-word(c,self.K,w)).sum()/2 for w in itertools.product(range(2),repeat=3)),.1)
 def test_permutations(self):
  aa=[0,1,1,0];ee=[1,0,0,1];expected=np.ones(8)/8
  for a,e in zip(aa,ee):expected=propagate(expected,self.K[a,e])
  for order in itertools.permutations(range(4)):
   b=Body(self.K);ts=[b.issue(a) for a in aa]
   for i in order:self.assertTrue(b.commit(ts[i],ee[i]))
   np.testing.assert_allclose(b.b,expected,atol=1e-14);self.assertEqual(b.front,4);self.assertEqual(b.pending,[])
 def test_partial_evidence(self):
  aa=[0,1,0,1];b=Body(self.K);ts=[b.issue(a) for a in aa];b.commit(ts[2],1);b.commit(ts[0],0);x=np.zeros(8)
  for e1,e3 in itertools.product(range(2),repeat=2):
   v=np.ones(8)/8
   for a,e in zip(aa,[0,e1,1,e3]):v=v@self.K[a,e]
   x+=v
  np.testing.assert_allclose(b.b,x/x.sum(),atol=1e-14)
 def test_ticket(self):
  b=Body(self.K,bound=2,session='alpha');a=b.issue(0);c=b.issue(1);before=b.b.copy()
  for bad in [Ticket(a.slot,1,0,'alpha'),Ticket(a.slot,0,1,'alpha'),Ticket(a.slot,0,0,'beta'),Ticket(999,0,0,'alpha')]:self.assertFalse(b.commit(bad,0));np.testing.assert_array_equal(before,b.b)
  with self.assertRaises(ValueError):b.issue(0)
  self.assertTrue(b.commit(c,0));old=b.b.copy();self.assertFalse(b.commit(c,1));np.testing.assert_array_equal(old,b.b);self.assertTrue(b.commit(a,1));self.assertFalse(b.commit(a,1));self.assertEqual(b.pending,[])
 def test_zero_mass(self):
  with self.assertRaises(ValueError):propagate(np.ones(8)/8,np.zeros((8,8)))
 def test_nonmutating(self):
  b=Body(self.K);b.issue(1);old=b.b.copy();q=word(b.b,b.K,[0,1,0,1]);self.assertAlmostEqual(q.sum(),1);np.testing.assert_array_equal(old,b.b)
 def test_fit(self):
  a,e,_=stream(8,512);K,h,ll=joint_fit(a,e,2,4,5,64);q=joint(K,h);np.testing.assert_allclose(q.sum(axis=(1,3)),1,atol=1e-14);self.assertGreater(q.min(),0);self.assertLess(ll[-1],ll[0])
if __name__=='__main__':unittest.main()
