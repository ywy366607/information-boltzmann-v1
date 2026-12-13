import unittest,itertools
from fractions import Fraction as F
from grow import *
from historical.contract import safety,refine,quotient
class BirthTests(unittest.TestCase):
 def setUp(self):self.K=joint(np.stack([kernel(),kernel(True)]),.012)
 def test_grammar_probability(self):
  for w in WORDS:
   L=compose(self.K,w);self.assertLess(abs(L.sum(axis=(0,2))-1).max(),1e-12)
   for e in range(2):
    X=np.zeros_like(L[e]);
    for prefix in itertools.product(range(2),repeat=len(w)-1):
     m=np.eye(8)
     for a,v in zip(w,(*prefix,e)):m=m@self.K[a,v]
     X+=m
    np.testing.assert_allclose(X,L[e],atol=1e-12)
 def test_noncommute(self):self.assertGreater(np.max(abs(compose(self.K,(0,1))-compose(self.K,(1,0)))),.1)
 def test_version(self):
  b=VersionedBody(augment(self.K,unknown(self.K)));t=b.issue(2);old=b.b.copy()
  with self.assertRaises(ValueError):b.revise(compose(self.K,(0,1)))
  np.testing.assert_array_equal(old,b.b);self.assertTrue(b.commit(t,1));old=b.b.copy();b.revise(compose(self.K,(0,1)));self.assertFalse(b.commit(t,1));np.testing.assert_array_equal(old,b.b);self.assertEqual(b.version,1)
 def test_async_permutations(self):
  Q=augment(self.K,compose(self.K,(0,1,1)));a=(0,2,1,2);e=(1,0,1,1);p=np.ones(8)/8
  for u,v in zip(a,e):p=propagate(p,Q[u,v])
  for order in itertools.permutations(range(4)):
   b=VersionedBody(Q);tt=[b.issue(u) for u in a]
   for j in order:self.assertTrue(b.commit(tt[j],e[j]))
   np.testing.assert_allclose(b.b,p,atol=1e-12)
 def test_birth_retire_preserves_all_old_words(self):
  b=Growing(self.K);rng=np.random.default_rng(8)
  for _ in range(30):b.update(int(rng.integers(3)),int(rng.integers(2)))
  for t in range(3):
   p=b.b.sum(axis=0);old=[b.word(aa) for aa in itertools.product(range(2),repeat=6)];b.birth(compose(self.K,WORDS[t]),t)
   np.testing.assert_allclose(p,b.b.sum(axis=0),atol=1e-12)
   for aa,ref in zip(itertools.product(range(2),repeat=6),old):np.testing.assert_allclose(b.word(aa),ref,atol=1e-12)
  self.assertEqual(b.dropped,1);self.assertEqual(b.n,17)
 def test_bank_joint_word(self):
  b=Bank(self.K);aa=(2,0,2);p=b.word(aa);ref=[]
  for es in itertools.product(range(2),repeat=len(aa)):
   x=b.b.copy()
   for a,e in zip(aa,es):
    x=np.stack([x[j]@b.ops[j,a,e] for j in range(b.n)]);x=(1-b.h)*x+b.h*x.sum(axis=0)/b.n
   ref.append(x.sum())
  np.testing.assert_allclose(p,ref,atol=1e-12)
 def test_prior_and_fit(self):
  K=self.K;L=unknown(K);b=np.ones(8)/8;a=np.tile([0,2,1],12);e=np.tile([0,1,1],12);out,_=fit_new(K,L,b,a,e);self.assertTrue(np.all(out>0));np.testing.assert_allclose(out.sum(axis=(0,2)),1,atol=1e-12)
 def test_safety_old_contract(self):
  m=(0,F(0),0);eps=F(1,10**6);safe=({0});good=({'a':[(m,F(1),0)]},{'a':[(m,F(1),1)]});bad=({'a':[(m,1-eps,0),(('fail',F(0),0),eps,1)]},good[1]);self.assertEqual(safety(good,safe),{0});self.assertEqual(safety(bad,safe),set())
if __name__=='__main__':unittest.main()
