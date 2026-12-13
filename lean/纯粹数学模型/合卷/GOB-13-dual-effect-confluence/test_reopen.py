import unittest,itertools,numpy as np
from fused import *
from birth import fit_new
class Tests(unittest.TestCase):
 def setUp(self):self.K=load(11)
 def test_fit_inherited(self):
  a=np.array([0,1,2,2,0,2,1,2]);e=np.array([1,0,1,1,0,0,1,0]);b=np.ones(8)/8;L=unknown(self.K);x,w=fit_new(self.K,L,b,a,e,3);y,v=fit_last(self.K,L,b,a,e,3);np.testing.assert_array_equal(x,y);self.assertEqual(w,v)
 def test_block(self):
  b=ReopenBody(self.K,'linked');b.birth_closure();b.issue(3);old=b.b.copy();T=b.expand(node_pair(b,2,42));row=b.rows[-1];np.testing.assert_allclose(row.apply(old).ravel(),old.ravel()@row.dense(),atol=1e-14);self.assertEqual(T.size*8,48*64);np.testing.assert_allclose(T.sum(-1),1.)
 def test_protected_words(self):
  b=ReopenBody(self.K,'linked');b.birth_closure();old=b.fork();b.expand(node_pair(b,2,42));
  for w in itertools.product(range(3),repeat=3):np.testing.assert_allclose(old.word(w),b.word(w),atol=1e-13)
 def test_order(self):
  ref=None
  for p in itertools.permutations(range(4)):
   b=ReopenBody(self.K,'linked');b.birth_closure();ts=[b.issue(2),b.issue(3)];b.expand(node_pair(b,2,42));ts.extend([b.issue(3),b.issue(1)]);
   for j in p:self.assertTrue(b.settle(ts[j],j%2));self.assertFalse(b.settle(ts[j],j%2))
   if ref is None:ref=b.b.copy()
   else:np.testing.assert_allclose(ref,b.b,atol=1e-13)
 def test_fork(self):
  b=ReopenBody(self.K,'linked');b.birth_closure();s=b.fork();s.expand(node_pair(s,2,42));self.assertEqual(len(b.models),48);self.assertEqual(len(s.models),64);self.assertIsNot(b.rows,s.rows);self.assertIsNot(b.arena.nodes,s.arena.nodes)
 def test_shared_fork(self):
  for p in (False,True):
   for k in (1,2):
    x=witness_fused(11,108001,p,k,24);self.assertLess(x['error'],1e-12);self.assertLess(x['shared_models'],x['separate_models'])
if __name__=='__main__':unittest.main()
