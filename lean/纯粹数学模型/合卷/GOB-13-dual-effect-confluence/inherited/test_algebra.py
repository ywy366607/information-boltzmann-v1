import unittest,itertools,json
import numpy as np
from algebra import *
from experiment import fit,expand,async_trial,scenario,run,filter_seq,HERE
from birth import joint,kernel,world_new
from historical.v142_fixtures import pair
from historical.probability_witness import witness
class AlgebraTests(unittest.TestCase):
 def setUp(self):self.K=joint(np.stack([kernel(),kernel(True)]),.012)
 def test_exact_finite_delta(self):
  rng=np.random.default_rng(411)
  for i in range(100):
   new=np.stack([.8*x+.2*world_new(self.K,i+j) for j,x in enumerate(self.K)])
   for w in WORDS:
    old=compose(self.K,w);d=delta_word(self.K,new,w);np.testing.assert_allclose(old+d,compose(new,w),atol=1e-13)
    for e in range(2):
     acc=(np.eye(8).tolist(),np.zeros((8,8)).tolist())
     for j,a in enumerate(w):
      x=self.K[a,e] if j==len(w)-1 else self.K[a].sum(0);y=new[a,e] if j==len(w)-1 else new[a].sum(0)
      acc=pair('mm',acc,(x.tolist(),(y-x).tolist()),1)
     np.testing.assert_allclose(acc[1],d[e],atol=1e-13)
 def test_protect_reject_snapshot(self):
  g=Graph(self.K,protected=(1,2));old=g.matrix();new=self.K.copy();new[0]=world_new(new,10);self.assertFalse(g.edit(new));self.assertEqual(g.version,0);np.testing.assert_array_equal(g.matrix(),old)
  self.assertTrue(g.edit(new,'snapshot'));np.testing.assert_array_equal(g.matrix()[[1,2]],old[[1,2]]);self.assertGreater(abs(g.matrix()[3]-old[3]).max(),.01)
  for w in itertools.product([1,2],repeat=5):
   from joint import word
   np.testing.assert_allclose(word(np.ones(8)/8,g.matrix(),w),word(np.ones(8)/8,old,w),atol=1e-13)
 def test_nonlocal_dependency(self):
  g=Graph(self.K);old=g.matrix();new=self.K.copy();new[0]=world_new(new,9);self.assertTrue(g.edit(new));np.testing.assert_array_equal(g.matrix()[1],old[1]);self.assertGreater(abs(g.matrix()[2]-old[2]).max(),.01);self.assertGreater(abs(g.matrix()[4]-old[4]).max(),.01)
 def test_async_permutations_cross_version(self):
  new=self.K.copy();new[0]=world_new(new,9);acts=[2,3,4,0];es=[1,0,1,0]
  for order in itertools.permutations(range(4)):
   g=Graph(self.K);b=Body(g,session=str(order));ts=[];ref=np.ones(8)/8
   for j,(a,e) in enumerate(zip(acts,es)):
    if j==2:self.assertTrue(g.edit(new))
    ref=propagate(ref,g.roots[a].matrix()[e]);ts.append(b.issue(a))
   for j in order:self.assertTrue(b.commit(ts[j],es[j]));self.assertFalse(b.commit(ts[j],es[j]))
   np.testing.assert_allclose(b.b,ref,atol=1e-13);self.assertEqual(b.commits,4);self.assertEqual(len(b.pending),0)
 def test_zero_mass_atomic(self):
  K=self.K.copy();K[0,0]=K[0].sum(0);K[0,1]=0;g=Graph(K);b=Body(g);t=b.issue(0);old=b.b.copy()
  with self.assertRaises(ValueError):b.commit(t,1)
  np.testing.assert_array_equal(b.b,old);self.assertIsNone(b.pending[0][2]);self.assertEqual(b.commits,0);self.assertTrue(b.commit(t,0))
 def test_em_valid_and_protection(self):
  a,e,_=scenario(10,'shift');K,_,w=fit(self.K,None,np.ones(8)/8,a[:96],e[:96],'tied');self.assertTrue(all(valid(x) for x in K));np.testing.assert_array_equal(K[1],self.K[1]);self.assertGreater(w,0)
 def test_no_fake_receipts(self):self.assertEqual(witness()['true_new_receipts'],0)
 def test_shared_memory(self):
  g=Graph(self.K);self.assertIs(g.roots[2].leaves[0],g.roots[4].leaves[2]);self.assertIs(g.roots[3].leaves[0],g.atoms[1]);self.assertEqual(len({id(x) for root in g.roots for x in root.leaves}),2)
if __name__=='__main__':unittest.main()
