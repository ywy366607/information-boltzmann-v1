import unittest,itertools
from gob1_reference import *
class Test(unittest.TestCase):
 def test_hidden_joint(self):
  a,b=Positive(kernel()),Positive(kernel());a.s=np.array([.5,0,0,.5]);b.s=np.array([0,.5,.5,0]);
  for i in range(A):np.testing.assert_allclose(a.predict(i),b.predict(i),atol=1e-14)
  self.assertAlmostEqual(np.abs(a.word([0,1])-b.word([0,1])).sum()/2,.673848)
 def test_population_rank(self):
  self.assertEqual(np.linalg.matrix_rank(population(1)[0],tol=1e-10),2);self.assertEqual(np.linalg.matrix_rank(population(2)[0],tol=1e-10),4)
 def test_spectral_exact(self):
  H,Hx,_=population(2);m=Spectral(H,Hx,4);b=Positive(kernel());a,e=stream(1,300)
  for u,v in zip(a,e):
   np.testing.assert_allclose(m.predict(u),b.predict(u),atol=1e-10);np.testing.assert_allclose(m.word([0,1,0,1]),b.word([0,1,0,1]),atol=1e-10);m.observe(u,v);b.observe(u,v)
 def test_positive(self):
  a,e=stream(23,1024);K,ll=fit(a,e,4,4,8);self.assertGreater(K.min(),0);np.testing.assert_allclose(K.sum(axis=(1,3)),1,atol=1e-12);b=Positive(K)
  for u,v in zip(a,e):
   self.assertAlmostEqual(b.predict(u).sum(),1);old=b.s.copy();p=b.word([0,1,1,0]);np.testing.assert_array_equal(old,b.s);self.assertAlmostEqual(p.sum(),1);self.assertGreaterEqual(p.min(),0);b.observe(u,v)
 def test_refinement(self):
  # Split state zero into two; exact old-alphabet quotient. Not the approximate EM replacement.
  Q=np.eye(4)[[0,0,1,2,3]];J=np.array([[.4,.6,0,0,0],[0,0,1,0,0],[0,0,0,1,0],[0,0,0,0,1]])
  np.testing.assert_allclose(J@Q,np.eye(4));K=kernel();F=Q@K@J
  # arbitrary positive redistribution inside old state-zero fibre
  d=.5*F[:,:,0,0];F[:,:,0,0]-=d;F[:,:,0,1]+=d
  np.testing.assert_allclose(F@Q,Q@K,atol=1e-14);np.testing.assert_allclose(F.sum(axis=(1,3)),1,atol=1e-14)
  a,b=Positive(K),Positive(F);b.s=a.s@J
  for w in itertools.product(range(2),repeat=6):np.testing.assert_allclose(a.word(w),b.word(w),atol=1e-12)
  aa,ee=stream(5,256)
  for u,v in zip(aa,ee):a.observe(u,v);b.observe(u,v);np.testing.assert_allclose(b.s@Q,a.s,atol=1e-12)
 def test_gauge(self):
  H,Hx,_=population(2);m=Spectral(H,Hx,4);Q=np.random.default_rng(99).normal(size=(4,4));qi=np.linalg.inv(Q);p=m.word([0,1,0,1]);m.s=m.s@Q;m.ops=qi@m.ops@Q;m.l=qi@m.l;np.testing.assert_allclose(m.word([0,1,0,1]),p,atol=1e-12)
 def test_support_not_accuracy(self):
  # Rare irreversible failure invalidates sure safety for any positive epsilon.
  def viability(K):
   safe={0}; old=None
   while safe!=old:
    old=safe.copy();safe={i for i in old if any(set(np.flatnonzero(row>0))<=old for row in K[:,i,:])}
   return safe
  base=np.array([[[1.,0.],[0.,1.]]]);self.assertEqual(viability(base),{0})
  for eps in (1e-3,1e-9):
   changed=np.array([[[1-eps,eps],[0.,1.]]]);self.assertAlmostEqual(np.abs(changed-base).sum()/2,eps,places=15);self.assertEqual(viability(changed),set())
if __name__=='__main__':unittest.main()
