import unittest
from panel import *
class PanelTest(unittest.TestCase):
 def setUp(self):self.f=Family(load(11),71011)
 def test_shared_dense(self):
  rng=np.random.default_rng(13);b=norm(rng.random((N,N,R)));Q=np.array([[self.f.truth(i,j) for j in range(N)] for i in range(N)])
  for a in GOALS:
   for e in (0,1):self.assertTrue(np.allclose(self.f.apply(b,a,e),np.einsum('ijx,ijxy->ijy',b,Q[:,:,a,e]),atol=1e-14,rtol=0))
 def test_mark_mass(self):
  b=Body(self.f,'soft_target');self.assertAlmostEqual(b.forecast(2).sum(),1);self.assertTrue(np.allclose(sum(self.f.apply(b.b,2,e).sum(-1) for e in (0,1)),b.structure()))
 def test_preview_no_fact(self):
  b=Body(self.f,'soft_paid');old=b.b.copy();b.info(2);b.paid_choice(1,PROBES);self.assertEqual(b.commits,0);self.assertTrue(np.array_equal(old,b.b))
 def test_hard_support(self):
  b=Body(self.f,'hard_paid');b.commit(1,0);self.assertEqual(float(b.structure()[:,1:].sum()),0.)
 def test_soft_support(self):
  b=Body(self.f,'soft_paid');b.commit(1,0);self.assertTrue(np.all(b.structure()>0))
 def test_hazard(self):
  b=Body(self.f,'soft_paid',h=.015);p=b.posterior(2,0);b.commit(2,0);self.assertTrue(np.allclose(p.sum(1),b.b.sum(1)));self.assertAlmostEqual(b.b.sum(),1)
 def test_feedback_value(self):
  b=Body(self.f,'soft_paid');_,s,_=b.paid_choice(0,PROBES);self.assertTrue(np.all(np.array(s['adaptive'])>=np.array(s['blind'])-1e-13))
 def test_reference_words(self):
  for p in self.f.ref:self.assertGreaterEqual(p.min(),0);self.assertTrue(np.allclose(p.sum(-1),1))
 def test_history_witness(self):self.assertEqual(witness()['true_new_receipts'],0)
if __name__=='__main__':unittest.main()
