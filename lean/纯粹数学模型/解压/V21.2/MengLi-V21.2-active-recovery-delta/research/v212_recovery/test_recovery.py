import unittest
from recovery import *
class TestRecovery(unittest.TestCase):
    def test_adaptive_cost(self):
        s=Solver('branch');self.assertEqual(s.robust(INIT,3,4)[0],2);self.assertIsNone(s.fixed(INIT,3,4));self.assertEqual(s.fixed(INIT,4,4)[0],3)
        self.assertLess(s.openbayes(INIT,3,4)[0],1)
    def test_safety(self):
        s=Solver('fragile');self.assertFalse(s.legal(INIT,5,'left'));self.assertIsNone(s.fixed(INIT,5,4));self.assertEqual(s.robust(INIT,3,4)[0],2)
    def test_noisy(self):
        s=Solver('noisy');self.assertIsNone(s.robust(INIT,5,4)[0]);self.assertEqual(s.bayes(INIT,3,4)[0],F(81,100))
    def test_sync(self):
        s=Solver('renew');self.assertEqual(s.branches(INIT,'sync'),((0,F(1),((0,F(1)),)),));self.assertEqual(s.fixed(INIT,3,4)[1],('sync',))
    def test_unknown(self):
        b=initial('unknown');s=Solver('unknown');self.assertEqual(s.robust(b,4,4)[0],3);self.assertIsNone(s.robust(b,3,4)[0]);self.assertEqual(s.greedy(b,4,4),'group')
        bb=s.branches(b,'group')[0][2];self.assertEqual(s.greedy(bb,3,3),'stop');self.assertTrue(s.legal(bb,3,'cal'))
    def test_opaque(self):
        s=Solver('opaque');b=initial('opaque');self.assertIsNone(s.robust(b,5,4)[0]);self.assertEqual(s.bayes(b,5,4)[0],F(1,2))
    def test_target(self):
        s=Solver('unknown','group');self.assertEqual(s.robust(initial('unknown'),2,4)[0],1);self.assertEqual(Solver('unknown','irrelevant').robust(initial('unknown'),1,4)[0],0)
    def test_monotone(self):
        for w,k in product(('branch','fragile','noisy','renew','unknown','opaque'),('full','group','irrelevant')):
            s=Solver(w,k);b=initial(w);vals=[s.bayes(b,r,4)[0] for r in range(1,6)];self.assertEqual(vals,sorted(vals))
if __name__=='__main__':unittest.main()
