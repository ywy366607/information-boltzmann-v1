import unittest,tempfile,subprocess,os,gzip,sqlite3
from witness import *
import shared as F

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.d=Path(self.tmp.name)
        self.files={'contract':HERE.parent/'v219_closure/FINAL_CONTRACT.zh.md','history':HERE.parent/'v2128_live_economy/README.zh.md'}
    def tearDown(self):self.tmp.cleanup()
    def create(self,name,mode='local',wallet=CAP):
        bp=self.d/(name+'b');pp=self.d/(name+'p');b=(F.SharedFull if mode=='shared_full' else Growth)(bp);b.init(name,wallet,mode);p=P.Port(pp)
        for s,f in self.files.items():p.register(s,f)
        return b,p,bp,pp
    def read(self,b,p,src,n=8):
        t=b.issue(src,n);b.dispatch(p,t);self.assertTrue(b.commit(p,t));return t
    def get(self,b,t):return json.loads(b.c.execute('SELECT detail FROM growth WHERE ticket=?',(t,)).fetchone()[0])
    def test_shared_jet(self):
        rng=np.random.default_rng(2134);S=rng.normal(size=(H,D,D));J=rng.normal(size=(H,2,D,D));dense=P.ident(np.eye(2));compact=F.ident();prev=-1
        for i in range(20):
            th=rng.uniform(-2,2,2);v=int(rng.integers(256));op,_=P.compile_packet('contract',prev,bytes([v]),th,np.eye(2));dense=P.compose_jet(dense,op);compact=F.compose(compact,F.local('contract',prev,v,th));prev=v
            a,b,u,x,y,l=compact;np.testing.assert_allclose(l*a,dense[2].numpy()[0,:,0],atol=1e-13,rtol=0);self.assertEqual(len(F.encode(compact)),5128)
        new,jet=F.apply(S,J,F.decode(F.encode(compact)));s,j=P.apply(S,J,dense);np.testing.assert_allclose(new,s,atol=1e-13,rtol=0);np.testing.assert_allclose(jet,j,atol=1e-13,rtol=0)
    def test_local_source(self):
        rng=np.random.default_rng(11);S=rng.normal(size=(H,D,D));J=rng.normal(size=(H,1,D,D));prev=-1
        for _ in range(80):
            th=rng.uniform(-2,2,2);v=int(rng.integers(256));s,j=A.step(S,J,'contract',prev,v,th,np.eye(2)[:,0:1]);S,J=step(S,J,'contract',prev,v,th);np.testing.assert_allclose(S,s,atol=1e-13,rtol=0);np.testing.assert_allclose(J,j,atol=1e-13,rtol=0);prev=v
    def test_cut_qualifies(self):
        out=[]
        for mode in ('local','cut'):
            b,p,_,_=self.create(mode,mode,380)
            for src in ('contract','history','contract'):self.read(b,p,src)
            before=b.report();t=b.issue('history',8);opening=b.report()['wallet'];b.dispatch(p,t);self.assertTrue(b.commit(p,t));z=self.get(b,t);out.append((before,opening,z,b.report()));b.c.close();p.c.close()
        a,c=out;self.assertEqual(a[0]['wallet'],c[0]['wallet']);self.assertEqual(a[0]['digest'],c[0]['digest']);self.assertEqual(a[1],c[1]);self.assertEqual(a[2]['reason'],'recovered');self.assertEqual(c[2]['reason'],'replay_budget');self.assertEqual(a[3]['digest'],c[3]['digest']);self.assertEqual(a[3]['theta'][1],c[3]['theta'][1]);self.assertNotEqual(a[3]['theta'][0],c[3]['theta'][0]);self.assertGreaterEqual(a[3]['wallet'],SAFE);print('paired initial380, before',a[0]['wallet'],'after reserve',a[1],'warm',a[2]['fee'],'cold quoted',2*c[2]['work']+U.READOUT,'final',a[3]['wallet'],c[3]['wallet'],flush=True)
    def test_archive_other_use(self):
        b,p,_,_=self.create('other');
        for src in ('contract','history','contract'):self.read(b,p,src)
        self.assertIsNotNone(b.archive_info());self.assertEqual(b.submit('external','history'),'pending');q=b.c.execute("SELECT * FROM obligation WHERE id='external'").fetchone();self.assertGreater(b.plan_use(q)[1],0);status,reply=b.fulfill('external');self.assertEqual(status,'done');known={}
        for i,x in enumerate(b.c.execute('SELECT request,reply,frozen.theta FROM ticket JOIN frozen ON frozen.ticket=ticket.id ORDER BY ticket.rowid'),1):known[i]=(json.loads(x['request']),bytes.fromhex(json.loads(x['reply'])['data']),np.array(json.loads(x['theta'])))
        s,j=A.oracle(known,np.eye(2));np.testing.assert_allclose(reply['dlogit'],P.dlogit(j,'history',reply['prev']),atol=1e-13);self.assertEqual(b.report()['trace_bytes'],1024);b.c.close();p.c.close()
    def test_long_open_suffix(self):
        out=[]
        for mode in ('full','shared_full'):
            b,p,bp,pp=self.create(mode,mode);t=b.issue('contract',8);b.dispatch(p,t);mx=0
            for i in range(15):
                b.grant(256);self.read(b,p,'history');r=b.report();mx=max(mx,r['slot_bytes']);self.assertEqual(r['tail'],2);self.assertEqual(r['front'],0)
            b.c.close();p.c.close();b=(F.SharedFull if mode=='shared_full' else Growth)(bp);p=P.Port(pp);self.assertTrue(b.commit(p,t));self.assertEqual(b.report()['tail'],0);self.assertEqual(b.report()['front'],16);out.append((mx,b.state()[1],b.medium()[2],b.medium()[1]));b.c.close();p.c.close()
        self.assertEqual([x[0] for x in out],[6144,5128]);
        for a,b in zip(out[0][1:],out[1][1:]):np.testing.assert_allclose(a,b,atol=3e-14,rtol=0)
    def test_crash_local_commit(self):
        b,p,bp,pp=self.create('crash');
        for src in ('contract','history','contract'):self.read(b,p,src)
        t=b.issue('history',8);b.dispatch(p,t);before=b.report();archive=b.archive_info()
        def crash(stage):
            script='from growth import Growth,P; import sys; Growth(sys.argv[1]).commit(P.Port(sys.argv[2]),sys.argv[3],sys.argv[4])';r=subprocess.run([sys.executable,'-c',script,str(bp),str(pp),t,stage],cwd=HERE,capture_output=True,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'));self.assertEqual(r.returncode,91,r.stderr.decode())
        crash('commit-before');self.assertEqual(before,b.report());self.assertEqual(archive,b.archive_info());self.assertIsNone(b.c.execute('SELECT 1 FROM growth WHERE ticket=?',(t,)).fetchone());crash('commit-after');after=b.report();self.assertEqual(self.get(b,t)['reason'],'recovered');self.assertFalse(b.commit(p,t));self.assertEqual(after,b.report());b.c.close();p.c.close()
    def test_stale_and_pending(self):
        b,p,_,_=self.create('reverse');self.read(b,p,'contract');a=b.issue('contract',8);z=b.issue('history',8);b.dispatch(p,a);b.dispatch(p,z);b.commit(p,z);b.commit(p,a);self.assertEqual(self.get(b,a)['reason'],'unavailable_prefix');self.assertEqual(self.get(b,a)['fee'],0);self.assertFalse(b.commit(p,a));b.c.close();p.c.close()
    def test_exact_replay(self):
        s,t=run('shared_full','reverse');old=json.loads((HERE/'reverse.json').read_text());self.assertEqual(s,next(x for x in old if x['mode']=='shared_full'));self.assertEqual(json.loads(pack(t)),json.load(gzip.open(HERE/'reverse_shared_full.json.gz')))
if __name__=='__main__':torch.set_num_threads(1);unittest.main(verbosity=2)
