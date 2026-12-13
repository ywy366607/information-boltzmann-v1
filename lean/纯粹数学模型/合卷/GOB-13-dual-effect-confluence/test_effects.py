import unittest
from effects import *
class Tests(unittest.TestCase):
 def test_leaf_and_tree(self):
  b=ReopenBody(load(11),'linked');b.birth_closure();rng=np.random.default_rng(731);b.b=norm(rng.random(b.b.shape));cache=EffectCache(64,'second');cache.start(b.models)
  def forward(x,n,t):
   if t[0]=='goal':_,a,y=t;return REWARD*(x@n[a].L[y]).sum()-COST[a]*x.sum()
   _,a,c0,c1=t;return -COST[a]*x.sum()+sum(forward(x@n[a].L[e],n,c) for e,c in enumerate((c0,c1)))
  def random_tree(d):
   if not d:return ('goal',int(rng.integers(4)),int(rng.integers(2)))
   return ('probe',int(rng.integers(4)),random_tree(d-1),random_tree(d-1))
  for d in range(5):
   for _ in range(4):
    t=random_tree(d);v,w=tree_value(b.b,b.models,t,cache);truth=sum(forward(x,g.nodes,t) for x,g in zip(b.b,b.models));self.assertAlmostEqual(v,truth,places=12)
  self.assertLessEqual(cache.peak,64)
 def test_version_identity(self):
  b=ReopenBody(load(11),'linked');b.birth_closure();k=b.models[0].nodes[3];L=k.L[::-1].copy();L.flags.writeable=False;other=Node(k.word,L,k.U);cache=EffectCache(2);st=Stats();v=cache.leaf(k,0,3,st);w=cache.leaf(other,0,3,st);self.assertGreater(np.max(abs(v-w)),1e-6);self.assertEqual(cache.miss,2)
 def test_exact_contributions(self):
  b=ReopenBody(load(22),'linked');b.birth_closure();b.expand(node_pair(b,2,37));rng=np.random.default_rng(29)
  for cap,policy in ((0,'lru'),(3,'lru'),(64,'second')):
   c=EffectCache(cap,policy);c.start(b.models)
   for _ in range(4):
    x=norm(rng.random(b.b.shape));s=Stats();q=contribution(x,b.models,1,range(4),s,c);r=contributions(x,b.models,1,range(4),Stats());np.testing.assert_allclose(q,r,atol=2e-14);self.assertLessEqual(c.peak_bytes,cap*64)
 def test_pending_not_cache(self):
  b=ReopenBody(load(11),'linked');b.birth_closure();ticket=b.issue(3);c=EffectCache(64);c.start(b.models);tree_value(b.b,b.models,('goal',3,1),c);old=b.b.copy();c.data.clear();np.testing.assert_array_equal(b.b,old);self.assertTrue(b.settle(ticket,0))
 def test_prune_only_execution_cache(self):
  from types import SimpleNamespace
  b=ReopenBody(load(11),'linked');b.birth_closure();old=b.models[0].nodes[3];t=b.issue(3);c=EffectCache(2,'second');st=Stats();c.leaf(old,0,3,st);c.leaf(old,0,3,st);self.assertEqual(len(c.data),1);c.start([SimpleNamespace(nodes=b.atoms)]);self.assertEqual(len(c.data),0);self.assertEqual(c.prune,1);self.assertTrue(b.settle(t,1))
if __name__=='__main__':unittest.main()
