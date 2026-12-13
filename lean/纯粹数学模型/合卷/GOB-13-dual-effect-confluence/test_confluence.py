import unittest,itertools,numpy as np
from confluence import *

class LifecycleTests(unittest.TestCase):
 def test_select_all_orders(self):
  # Four real receipts: one before fork, two during trial, one after projection.
  # First two may arrive in either order before or after the fixed choice.
  K=load(11)
  for branch,prev in itertools.product((0,1),(False,True)):
   for order in itertools.permutations(range(4)):
    old=ReopenBody(K,'linked');old.birth_closure()
    if prev:old.expand(node_pair(old,2,42))
    tk=old.issue(2);s=old.fork();s.expand(node_pair(s,2,43));u=Lifecycle(old,s);g=u.g
    ots=[tk,old.issue(3),old.issue(1)];sts=[tk,s.issue(3),s.issue(1)];uts=[tk,g.issue(3),g.issue(1)]
    chosen=(old,s)[branch];ts=(ots,sts)[branch]
    # Select while all three old obligations are in flight; action after select.
    g=u.select(branch);uts.append(g.issue(3));ts.append(chosen.issue(3))
    for j in order:
     e=j%2;self.assertTrue(chosen.settle(ts[j],e));self.assertTrue(g.settle(uts[j],e));self.assertFalse(g.settle(uts[j],e));np.testing.assert_allclose(g.b,chosen.b,atol=1e-12)
    self.assertFalse(g.rows)
    for a in range(4):np.testing.assert_allclose(g.forecast(a),chosen.forecast(a),atol=1e-12)
 def test_repeated_selection(self):
  K=load(22);old=ReopenBody(K,'linked');old.birth_closure();g=old.fork()
  for j,branch in enumerate((1,0,1,1,0)):
   s=old.fork();s.expand(node_pair(s,1+j%2,48+j));f=Lifecycle(g,s);g=f.g
   t0=old.issue(3);t1=s.issue(3);t=g.issue(3)
   np.testing.assert_allclose(f.views()[0],old.b,atol=1e-12);np.testing.assert_allclose(f.views()[1],s.b,atol=1e-12)
   g=f.select(branch);old=(old,s)[branch];self.assertTrue(old.settle((t0,t1)[branch],j%2));self.assertTrue(g.settle(t,j%2));np.testing.assert_allclose(g.b,old.b,atol=1e-12)
 def test_select_is_not_new_receipt(self):
  b=ReopenBody(load(11),'linked');b.birth_closure();s=b.fork();s.expand(node_pair(s,1,44));f=Lifecycle(b,s);next_slot=f.g.next;commits=f.g.commits;g=f.select(1);self.assertEqual(g.next,next_slot);self.assertEqual(g.commits,commits);np.testing.assert_allclose(g.b,s.b,atol=1e-12)
if __name__=='__main__':unittest.main()
