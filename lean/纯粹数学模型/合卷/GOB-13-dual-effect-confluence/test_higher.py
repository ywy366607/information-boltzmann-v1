import unittest,itertools,numpy as np
from higher import *
from algebra import delta_word
class Tests(unittest.TestCase):
 def setUp(self):self.K=load(11)
 def test_closure(self):
  for c in CWORDS:
   for f in CLOSURES:
    expanded=f.apply(c);q=compose(self.K,expanded);K=np.stack([*self.K,compose(self.K,c)]);np.testing.assert_allclose(q,compose(K,f.syntax),atol=1e-13);self.assertAlmostEqual(float(q.sum((0,2)).max()),1.)
 def test_finite_change(self):
  new=self.K.copy();new[0]=.8*new[0]+.2*world_new(self.K,42)
  for f in CLOSURES:
   for c in CWORDS:
    w=f.apply(c);np.testing.assert_allclose(compose(self.K,w)+delta_word(self.K,new,w),compose(new,w),atol=1e-13)
 def test_unborn(self):
  b=JointBody(self.K,'linked');old=b.b.copy();with_error=False
  with self.assertRaises(ValueError):b.issue(3)
  np.testing.assert_array_equal(old,b.b)
 def test_marginal(self):
  for mode in ('linked','cut','flat','linked_lazy'):
   b=JointBody(self.K,mode);t=b.issue(2);b.settle(t,1);old=b.b.copy();R=b.birth_closure();np.testing.assert_allclose(b.b.reshape(8,-1,8).sum(1),old,atol=1e-14);np.testing.assert_allclose(R.sum(1),1.)
 def test_matched_d_marginal(self):
  a,b=(JointBody(self.K,m) for m in ('linked','cut'))
  for x in (a,b):t=x.issue(2);x.settle(t,1);x.birth_closure()
  np.testing.assert_allclose([a.dprob(w) for w in POOL],[b.dprob(w) for w in POOL],atol=1e-14)
  np.testing.assert_allclose(a.cprob(),b.cprob(),atol=1e-14)
  # Identical marginals don't imply identical joint distributions; zero pattern.
  self.assertGreater(len(b.models),len(a.models));self.assertEqual(len(a.models),48)
 def test_arrival_orders(self):
  ref=None
  for perm in itertools.permutations(range(4)):
   b=JointBody(self.K,'linked');tickets=[b.issue(2),b.issue(1)];b.birth_closure();tickets.extend((b.issue(3),b.issue(2)))
   for j in perm:self.assertTrue(b.settle(tickets[j],j%2));self.assertFalse(b.settle(tickets[j],j%2))
   if ref is None:ref=b.b.copy()
   else:np.testing.assert_allclose(ref,b.b,atol=1e-13)
 def test_lazy(self):
  a,b=(JointBody(self.K,m) for m in ('linked','linked_lazy'))
  for x in (a,b):x.birth_closure()
  for k in range(12):
   for x in (a,b):t=x.issue(k%4);x.settle(t,k%2)
   np.testing.assert_allclose(a.b,b.b,atol=1e-13)
  self.assertLess(b.resident(),a.resident());self.assertEqual(b.arena.work,0)
 def test_old_evidence(self):self.assertEqual(witness()['true_new_receipts'],0)
if __name__=='__main__':unittest.main()
