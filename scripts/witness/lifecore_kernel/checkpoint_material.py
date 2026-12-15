"""V21.33 paid readout on the existing Material, not an independent store.

The historical pinned class remains unchanged. Only the canonical candidate
uses this transaction; the certified seed lives in this call, never a cache.
"""
import json
import numpy as np
from .unified_material import Organization, Step, Phase, Stock

KIND = 'alpha_checkpoint'
KEY = 'sealed'
MODEL = 'V21.33:sealed:alpha:v1'


def init_use_schema(body, path, U):
    # Exact Use.__init__ schema except for its former archive table.
    U.P.Paid.__init__(body, path)
    body.c.executescript('''CREATE TABLE IF NOT EXISTS use_config(id INTEGER PRIMARY KEY CHECK(id=1),policy TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS obligation(id TEXT PRIMARY KEY,source TEXT NOT NULL,prev INTEGER,version INTEGER,front INTEGER,status TEXT,reply TEXT);
    CREATE TRIGGER IF NOT EXISTS guard_use BEFORE INSERT ON ticket WHEN EXISTS(SELECT 1 FROM obligation WHERE status='pending') BEGIN SELECT RAISE(ABORT,'pending protected use'); END;''')


def domain(front, U):
    return {'role': {'eq': KIND}, 'front': {'interval': [front, front + U.LEASE]}}


def publish(body, front, a, b, origin, U):
    body.material.publish(Organization(KIND, KEY, MODEL, domain(front, U), 0, 0,
        dict(front=front, S=a.hex(), J=b.hex(), digest=U.sha(a+b), origin=origin), origin, front))


def raw(body, U):
    rows = body.material.rows(KIND)
    if not rows:
        return None
    if len(rows) != 1:
        raise ValueError('multiple sealed checkpoint organizations')
    o = rows[0]
    p = o.payload
    if (o.key != KEY or o.model != MODEL or o.domain != domain(o.last, U)
            or (o.rights, o.cash) != (0, 0) or (o.last, o.origin) != (p['front'], p['origin'])):
        raise ValueError('checkpoint organization identity mismatch')
    return dict(front=o.last, S=bytes.fromhex(p['S']), J=bytes.fromhex(p['J']),
                digest=p['digest'], origin=o.origin, org=o)


def authentic(body, x, U):
    origin = body.c.execute("""SELECT * FROM obligation WHERE id=? AND status='done'
                              AND front=? AND version=?""",
                            (x['origin'], x['front'], x['front'])).fetchone()
    return (origin is not None and U.sha(x['S']+x['J']) == x['digest']
            and len(x['S']) == int(np.prod(U.SHAPE))*8
            and len(x['J']) == int(np.prod(U.JSHAPE))*8
            and body.matches(x['front'], x['S']))


def archive_row(body, cut, U):
    x = raw(body, U)
    if x is None or not x['org'].matches(MODEL, dict(role=KIND, front=cut)) or not x['org'].admits(Stock()):
        return None
    return x if authentic(body, x, U) else None


def archive_info(body, U):
    x = raw(body, U)
    front = body.c.execute('SELECT front FROM chain').fetchone()[0]
    return None if x is None else dict(front=x['front'], origin=x['origin'],
        bytes=len(x['S'])+len(x['J']), usable=front-x['front']<=U.LEASE)


def migrate(body, U):
    """One-time old-store migration, including expired valid checkpoints.

    Never prefer one of two conflicting copies, and never erase an invalid
    source. The table removal and publication commit together.
    """
    if not body.c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='archive'").fetchone():
        return
    body.c.execute('BEGIN IMMEDIATE')
    try:
        old = body.c.execute('SELECT * FROM archive').fetchone()
        if old is not None:
            if raw(body, U) is not None or not authentic(body, old, U):
                raise ValueError('ambiguous or invalid legacy checkpoint; migration refused')
            publish(body, old['front'], old['S'], old['J'], old['origin'], U)
        body.c.execute('DROP TABLE archive')
        body.c.commit()
    except BaseException:
        body.c.rollback()
        raise


def fulfill(body, uid, keep, crash, cut, U):
    """Original Use.fulfill settlement, with a single bound Material input."""
    P = U.P
    body.c.execute('BEGIN IMMEDIATE')
    try:
        req = body.c.execute('SELECT * FROM obligation WHERE id=?', (uid,)).fetchone()
        if req is None:
            raise ValueError('unknown obligation')
        if req['status'] == 'done':
            body.c.commit()
            return 'done', json.loads(req['reply'])
        r, S = body.state()
        m, theta, J, Q = body.medium()
        assert body.sealed() and r['version'] == req['version'] and body.c.execute('SELECT front FROM chain').fetchone()[0] == req['front']
        work, start, origin, seed = body._bind_use(req, cut)
        fee = 2*work + U.READOUT
        tail = Stock(0, U.SAFE+keep)
        def generate():
            body.charge('use', fee, dict(id=uid, front=req['front'], start=start, origin=origin, work=work, readout=U.READOUT))
            if Q.shape[1] == 1:
                s, alpha, actual = body._recover_alpha_from(start, req['front'], seed)
                assert actual == work
                np.testing.assert_allclose(s, S, atol=3e-11, rtol=0)
                full = np.concatenate([alpha, J], axis=1)
            else:
                full, alpha = J, J[:,0:1]
            p = P.predict(S, req['source'], req['prev'])
            d = P.dlogit(full, req['source'], req['prev'])
            return dict(id=uid, source=req['source'], prev=req['prev'], version=req['version'], prob=p.tolist(), dlogit=d.tolist()), alpha
        ok, product = body.material.produce(Step('readout', 0, Phase(fee,fee), 0, generate), Stock(0, r['wallet']), tail)
        if not ok:
            body.c.rollback()
            return 'budget', None
        reply, alpha = product
        body.c.execute("UPDATE obligation SET status='done',reply=? WHERE id=?", (U.pack(reply), uid))
        policy = body.policy()
        prev = body.c.execute("SELECT MAX(front) FROM obligation WHERE status='done' AND id!=?", (uid,)).fetchone()[0]
        eligible = policy in ('checkpoint','cut') or (policy=='adaptive' and prev is not None and 0<req['front']-prev<=U.LEASE and 2*work>U.ARCHIVE)
        if eligible:
            def condense():
                body.charge('archive', U.ARCHIVE, dict(id=uid, front=req['front'], birth=U.BIRTH, rent=U.RENT, lease=U.LEASE, bytes=2*S.nbytes))
                publish(body, req['front'], U.array(S), U.array(alpha), uid, U)
            body.material.produce(Step('archive',0,Phase(U.ARCHIVE,U.ARCHIVE),0,condense), Stock(0,r['wallet']-fee), tail)
        U.die('use-before', crash)
        body.c.commit()
        U.die('use-after', crash)
        return 'done', reply
    except BaseException:
        body.c.rollback()
        raise
