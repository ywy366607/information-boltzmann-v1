import unittest,tempfile,subprocess,os
from discover import *

class Test(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.f=self.root/'source';self.f.write_bytes((HERE.parent/'v219_closure/FINAL_CONTRACT.zh.md').read_bytes());self.paths=[]
    def tearDown(self):self.tmp.cleanup()
    def create(self,name,mode='auto',wallet=CAP,discovery_fee=FEE):
        bp=self.root/(name+'b');pp=self.root/(name+'p');body=Body(bp);body.init(name,wallet,mode,discovery_fee);port=P.Port(pp)
        for src in ('a','b'):port.register(src,self.f)
        return body,port,bp,pp
    def receipt(self,body,port,source='a',n=8):
        t=body.issue(source,n);body.dispatch(port,t);assert body.commit(port,t);return t
    def test_propose_then_certify(self):
        # In-domain gate b=.5: b and 1-b look identical on the entire packet.
        th=np.array([0.,-BASE_RAW[1]]);r,c=discover('a',-1,b'actual bytes',th)
        self.assertEqual(r,{0:(1,-1,0)});x=c['candidates'][3];self.assertIn((0,0,1),x['matches']);self.assertNotIn((0,0,1),x['proved']);self.assertIn((1,0,-1),x['proved']);self.assertIsNone(x['chosen']);self.assertEqual(c['candidate_checks'],108)
        # Exhaustive grammar check also shows there is exactly one universally
        # valid multiplicative derivative, with two local-only affine relations.
        exact={(i,j,k) for i in range(2) for j in range(2) for k in GRAMMAR if certify(i,j,k)};self.assertEqual(exact,{(0,0,(1,-1,0)),(1,0,(0,0,0)),(1,1,(1,0,-1))})
    def test_affine_nonclosure(self):
        # dB_alpha=0 at each leaf, but the product generates B1 dA2.
        r,_=discover('a',-1,b'a',np.zeros(2));x=local('a',-1,65,np.zeros(2),r);y=local('a',65,66,np.zeros(2),r);z,_=compose(x,y);self.assertGreater(np.linalg.norm(z[3][0]),1e-5)
    def test_native_and_mixed_schedule(self):
        rng=np.random.default_rng(2135);r,_=discover('a',-1,b'actual',np.zeros(2));dense=P.ident(np.eye(2));mixed=ident({});compact=ident(r);prev=-1
        S=rng.normal(size=(H,D,D));J=rng.normal(size=(H,2,D,D))
        for i in range(80):
            th=rng.uniform(-2,2,2);byte=int(rng.integers(256));x,w=P.compile_packet('a',prev,bytes([byte]),th,np.eye(2));dense=P.compose_jet(dense,x);mixed,_=compose(mixed,local('a',prev,byte,th,r if i%3 else {}));compact,_=compose(compact,local('a',prev,byte,th,r));prev=byte
            for op in (mixed,compact):
                A,B,DA,DB=decode(encode(op));ref=tuple(x.numpy()[0] for x in dense)
                for got,want in ((A,ref[0]),(B,ref[1]),(np.stack([matrix(v,A) for v in DA],axis=1),ref[2]),(np.stack(DB,axis=1),ref[3])):np.testing.assert_allclose(got,want,atol=3e-13,rtol=0)
        self.assertEqual(len(encode(mixed)),6145);self.assertEqual(len(encode(compact)),5129)
        s,j=P.apply(S,J,dense);u,v,_=apply(S,J,decode(encode(compact)));np.testing.assert_allclose(s,u,atol=3e-13,rtol=0);np.testing.assert_allclose(j,v,atol=3e-13,rtol=0)
        # Compare even to arbitrary finite differences with a frozen schedule
        # separately via the historical native derivative test; no sample fit.
    def test_low_budget_and_retry(self):
        b,p,_,_=self.create('small',wallet=SAFE+P.BASE+P.BYTE+2+3*P.reserve(1),discovery_fee=48);t=self.receipt(b,p,n=1);z=json.loads(b.c.execute('SELECT detail FROM growth WHERE ticket=?',(t,)).fetchone()[0]);self.assertEqual(z['reason'],'compiler_budget');self.assertFalse(b.rules());b.grant(256);t=self.receipt(b,p,n=1);self.assertTrue(b.rules());self.assertEqual(b.report()['compiler']['origin'],t);self.assertEqual(b.c.execute("SELECT COUNT(*) FROM ledger WHERE kind='local_inspect'").fetchone()[0],1);b.c.close();p.c.close()
    def test_version_guard(self):
        b,p,_,_=self.create('version');self.receipt(b,p);b.c.execute("UPDATE compiler SET model='different-generator'")
        t=b.issue('a',1);b.dispatch(p,t);before=b.report()
        with self.assertRaisesRegex(ValueError,'version mismatch'):b.commit(p,t)
        self.assertEqual(b.report(),before);b.c.close();p.c.close()
    def test_long_delay_before_after_birth(self):
        bodies=[self.create(k,k) for k in ('auto','cut')];outputs=[]
        for body,port,bp,pp in bodies:
            old=body.issue('a',8);body.dispatch(port,old);first=self.receipt(body,port,'b');self.assertEqual(body.report()['compiler']['origin'],first)
            for _ in range(15):body.grant(256);self.receipt(body,port,'b')
            slot=body.c.execute('SELECT op FROM slot WHERE op IS NOT NULL').fetchone()[0];self.assertEqual(len(slot),6145) # cannot retroactively rewrite first dense suffix
            self.assertEqual(body.report()['tail'],2);body.c.close();port.c.close();body=Body(bp);port=P.Port(pp);self.assertTrue(body.commit(port,old));self.assertEqual(body.report()['tail'],0)
            body.grant(2048);old=body.issue('a',8);body.dispatch(port,old)
            for _ in range(15):body.grant(256);self.receipt(body,port,'b')
            slot=body.c.execute('SELECT op FROM slot WHERE op IS NOT NULL').fetchone()[0];sz=len(slot);self.assertEqual(sz,5129 if body.report()['compiler']['arm']=='auto' else 6145);self.assertEqual(body.report()['tail'],2);body.c.close();port.c.close();body=Body(bp);port=P.Port(pp);self.assertTrue(body.commit(port,old));self.assertEqual(body.report()['tail'],0);outputs.append((body.state()[1],body.medium()[2],body.medium()[1],body.report()['wallet'],sz));body.c.close();port.c.close()
        for u,v in zip(outputs[0][:3],outputs[1][:3]):np.testing.assert_allclose(u,v,atol=3e-13,rtol=0)
        self.assertEqual(outputs[0][3],outputs[1][3]);print('long delay mixed then certified:',outputs[0][4],outputs[1][4],flush=True)
    def test_crash_discovery(self):
        b,p,bp,pp=self.create('crash');t=b.issue('a',8);b.dispatch(p,t);before=b.report();script='from discover import *;import sys;Body(sys.argv[1]).commit(P.Port(sys.argv[2]),sys.argv[3],sys.argv[4])'
        for stage in ('commit-before','commit-after'):
            result=subprocess.run([sys.executable,'-c',script,str(bp),str(pp),t,stage],capture_output=True,cwd=HERE,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'));self.assertEqual(result.returncode,91,result.stderr.decode())
            if stage=='commit-before':self.assertEqual(b.report(),before);self.assertIsNone(b.report()['compiler']['rule'])
        self.assertTrue(b.rules());after=b.report();self.assertFalse(b.commit(p,t));self.assertEqual(b.report(),after);self.assertEqual(b.c.execute("SELECT COUNT(*) FROM ledger WHERE kind='local_inspect'").fetchone()[0],1);b.c.close();p.c.close()
if __name__=='__main__':torch.set_num_threads(1);unittest.main(verbosity=2)
