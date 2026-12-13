import unittest
from compact_plan import *
from audit10 import Reference
class Tests(unittest.TestCase):
 def test_all_modes_bounds(self):
  rng=np.random.default_rng(1542)
  for train in (11,22,33):
   b=ReopenBody(load(train),'linked');b.birth_closure();b.expand(node_pair(b,2,train))
   for i in range(5):
    b.b=norm(rng.random(b.b.shape));t=i%2;budget=[0,2,3,60,60][i];truth=b.plan(t,budget,True)[0]
    for mode in ('full','cert','economic'):
     v,rec=plan(b.b,b.models,t,budget,mode);self.assertLessEqual(truth[0]-v[0],rec['gap']+rec['remaining']*20+1e-10)
     if mode!='economic':self.assertEqual(v[1:],truth[1:]);self.assertAlmostEqual(v[0],truth[0]) if rec['remaining']<1e-14 else None
 def test_identity_not_word(self):
  # Two distinct immutable nodes with same word but different kernels must not merge.
  b=ReopenBody(load(11),'linked');b.birth_closure();n=node_pair(b,2,15);m=Node(n[0].word,n[1].L,n[1].U);b.expand([n[0],m]);v,rec=plan(b.b,b.models,0,60);truth=b.plan(0,60,True)[0];self.assertAlmostEqual(v[0],truth[0]);self.assertEqual(v[1:],truth[1:])
 def test_read_only(self):
  b=ReopenBody(load(11),'linked');b.birth_closure();tk=b.issue(3);old=b.b.copy();plan(b.b,b.models,1,60,'economic');np.testing.assert_array_equal(b.b,old);self.assertEqual(b.commits,0);self.assertTrue(b.settle(tk,1))
if __name__=='__main__':unittest.main()
