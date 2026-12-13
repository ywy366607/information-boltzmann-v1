import unittest,itertools
import numpy as np
from ecology import Body,Issue,Edit,norm
from birth import kernel,joint,world_new
from historical.probability_witness import witness
from joint import word
class Tests(unittest.TestCase):
 def setUp(self):self.K=joint(np.stack([kernel(),kernel(True)]),.012)
 def candidate(self,b,seed):
  K=self.K.copy();K[0]=world_new(K,seed);return b.make(K)
 def test_permutations_with_birth_release(self):
  out=[]
  for order in itertools.permutations(range(4)):
   b=Body(self.K,cap=2,audit=True);t=[b.issue(0)];b.birth(self.candidate(b,1));t.append(b.issue(2));b.birth(self.candidate(b,2));t.append(b.issue(3));t.append(b.issue(1));self.assertEqual(b.releases,1)
   for j in order:self.assertTrue(b.settle(t[j],j%2));self.assertFalse(b.settle(t[j],j%2))
   self.assertLess(b.dense_audit(),1e-12);self.assertEqual(len(b.rows),0);out.append(b.b.copy())
  for x in out:np.testing.assert_allclose(x,out[0],atol=1e-13)
 def test_protected_words(self):
  b=Body(self.K,audit=True);b.birth(self.candidate(b,1));b.settle(b.issue(2),1);before=b.b.sum(0);p=b.word((1,)*6);b.birth(self.candidate(b,2));np.testing.assert_allclose(before,b.b.sum(0),atol=1e-13);np.testing.assert_allclose(p,b.word((1,)*6),atol=1e-13)
 def test_old_version_retained_pending(self):
  b=Body(self.K,cap=1,audit=True);t=b.issue(2);old=b.rows[0].models[0];b.birth(self.candidate(b,3));self.assertIs(b.rows[0].models[0],old);self.assertIsNot(b.models[0],old);self.assertTrue(b.settle(t,0));self.assertLess(b.dense_audit(),1e-12);self.assertFalse(b.rows)
 def test_no_double_evidence(self):
  b=Body(self.K,audit=True);t=b.issue(1);b.settle(t,0);old=b.b.copy();self.assertFalse(b.settle(t,0));np.testing.assert_array_equal(old,b.b);self.assertEqual(witness()['true_new_receipts'],0)
 def test_zero_mass(self):
  K=self.K.copy();K[0,0]=K[0].sum(0);K[0,1]=0;b=Body(K);t=b.issue(0);old=b.b.copy()
  with self.assertRaises(ValueError):b.settle(t,1)
  np.testing.assert_array_equal(old,b.b);self.assertIsNone(b.rows[0].e);self.assertEqual(b.commits,0)
 def test_joint_not_marginals(self):
  b=Body(self.K);b.birth(self.candidate(b,3));q=np.arange(1,17.).reshape(2,8);q/=q.sum();ind=q.sum(1)[:,None]*q.sum(0)[None,:];np.testing.assert_allclose(q.sum(0),ind.sum(0));np.testing.assert_allclose(q.sum(1),ind.sum(1));self.assertGreater(np.max(abs(b.forecast(0,q)-b.forecast(0,ind))),1e-5)
 def test_compiled_dense(self):
  b=Body(self.K);b.birth(self.candidate(b,3));q=b.b.copy();row=Issue(b.issue(2),b.models,.015,1);np.testing.assert_allclose(row.apply(q).ravel(),q.ravel()@row.dense(),atol=1e-13)
 def test_invalid_protected_revision(self):
  b=Body(self.K);K=self.K.copy();K[1]=world_new(K,3)
  with self.assertRaises(ValueError):b.make(K)
if __name__=='__main__':unittest.main()
