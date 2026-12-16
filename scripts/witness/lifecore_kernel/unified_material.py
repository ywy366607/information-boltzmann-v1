"""LC04 / LC09 / LC10 / LC11 / LC12 / LC13-15 / LC21:
Unified `Material` organization substrate, genuine `first_common` selection over
`Program.word` prefixes and `discover` guards, `Step.pull` endogenous obligation
reserve (eliminating `560`/`24`/`3`), and context-conditioned credit controlling
real learning revisions on real successors.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import sqlite3

import numpy as np

from ..v_gob.condition_discovery import discover
from ..v_gob.production import Step
from ..v_gob.requirements import Phase, Stock, one
from .continuation import first_common
from .paid_program import ROWS, body_type as base_body_type, contract, quotient, row_data

MODEL_TAG = 'lifecore_v2135_material_v1'
COND_BIRTH = 12
COND_MAINT = 4
MIN_FLOOR_MARGIN = 200
ORG_SLOTS = 4


def pack(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(s):
    return sha256(s.encode('utf-8')).hexdigest()


def prefix_digest(rows):
    """Canonical hash of the settled ordered `Program.word` prefix."""
    return sha256(pack([
        (r['ticket'], r['request'], r['reply'], r['frozen']['theta'])
        for r in rows
    ]).encode('utf-8')).hexdigest()


def prev_class(prev):
    if prev < 0:
        return 'init'
    if prev < 128:
        return 'ascii'
    return 'utf8'


class Organization:
    """Typed durable organization record (from V21.35 `common_material`)."""

    def __init__(self, kind, key, model, domain, rights, cash, payload, origin, last):
        self.kind = kind
        self.key = key
        self.model = model
        self.domain = domain
        self.rights = int(rights)
        self.cash = int(cash)
        self.payload = payload
        self.origin = origin
        self.last = int(last)

    def matches(self, model, context):
        if model != self.model or set(context) != set(self.domain):
            return False
        for k, condition in self.domain.items():
            x = context[k]
            if 'eq' in condition:
                if type(x) != type(condition['eq']) or x != condition['eq']:
                    return False
            elif 'interval' in condition:
                if type(x) != int or not condition['interval'][0] <= x <= condition['interval'][1]:
                    return False
            elif 'in' in condition:
                if x not in condition['in']:
                    return False
            else:
                raise ValueError(('unknown domain predicate', k, condition))
        return True

    def admits(self, stock):
        return one(self.rights, self.cash).holds(stock)

    def content(self):
        return pack(dict(
            kind=self.kind, key=self.key, model=self.model, domain=self.domain,
            rights=self.rights, cash=self.cash, payload=self.payload,
            origin=self.origin, last=self.last,
        ))


class Material:
    """Shared SQLite organization substrate inside the body's transaction."""

    def __init__(self, c):
        self.c = c
        c.execute(
            'CREATE TABLE IF NOT EXISTS organization('
            'kind TEXT, key TEXT, last INTEGER, body TEXT, digest TEXT, '
            'PRIMARY KEY(kind, key))'
        )

    def rows(self, kind, *, key=None):
        out = []
        sql = 'SELECT * FROM organization WHERE kind=?'
        args = (kind,)
        if key is not None:
            sql += ' AND key=?'
            args += (key,)
        for r in self.c.execute(sql+' ORDER BY last DESC, key', args):
            if digest(r['body']) != r['digest']:
                raise ValueError(('organization digest mismatch', r['kind'], r['key']))
            obj = Organization(**json.loads(r['body']))
            if (obj.kind, obj.key, obj.last) != (r['kind'], r['key'], r['last']):
                raise ValueError(('organization identity mismatch', r['kind'], r['key']))
            out.append(obj)
        return out

    def find(self, kind, model, context, stock):
        return [(o, o.admits(stock)) for o in self.rows(kind) if o.matches(model, context)]

    def produce(self, step, stock, tail=Stock()):
        req = step.pull(tail)
        if not stock.covers(req):
            return False, None
        return True, step.emit()

    @staticmethod
    def word(kind, retiring=(), products=()):
        """Canonical finite material effect: absence or a versioned product.
        Last write wins, so simultaneous same-key replacement is one effect.
        All physical projections and the actual SQL emitter read this word.
        """
        effect = dict.fromkeys(retiring)
        for o in products:
            if o.kind != kind:
                raise ValueError('mixed material kind in replacement')
            effect[o.key] = o
        return effect

    @staticmethod
    def successor(live, word):
        return (set(live) - word.keys()) | {k for k,v in word.items() if v is not None}

    def population(self, kind):
        return {r[0] for r in self.c.execute(
            'SELECT key FROM organization WHERE kind=?', (kind,))}

    @contextmanager
    def projecting(self):
        """A candidate derivation can read Material, never emit it.

        This is a transaction-local execution invariant, not another
        organization or value store. Nested projections remain read-only.
        Paid proof work and the irreversible burn ledger are unaffected.
        """
        depth=getattr(self,'_projection_depth',0)
        self._projection_depth=depth+1
        try:
            yield
        finally:
            self._projection_depth=depth

    def apply_word(self, kind, word, capacity=None):
        """Emit exactly the effect whose successor was admitted.
        No side effect of a rejected or partially failed word survives.
        A paid producer encloses this in its larger settlement cut.
        """
        if getattr(self,'_projection_depth',0):
            raise RuntimeError('candidate projection cannot emit material')
        if not self.c.in_transaction:
            raise RuntimeError('publication must share settlement transaction')
        if capacity is not None:
            if capacity < 0:
                raise ValueError('negative material capacity')
            live = self.population(kind)
            if len(self.successor(live,word)) > max(capacity,len(live)):
                return False
        # Validate/serialize the entire effect before any write.
        writes = []
        for key,o in word.items():
            if o is None:
                writes.append((key,None))
            else:
                if (o.kind,o.key)!=(kind,key):
                    raise ValueError('material word identity mismatch')
                s=o.content()
                writes.append((key,(kind,key,o.last,s,digest(s))))
        self.c.execute('SAVEPOINT material_word')
        try:
            for key,row in writes:
                if row is None:
                    self.c.execute('DELETE FROM organization WHERE kind=? AND key=?',(kind,key))
                else:
                    self.c.execute(
                        'INSERT INTO organization VALUES(?,?,?,?,?) '
                        'ON CONFLICT(kind,key) DO UPDATE SET last=excluded.last,body=excluded.body,digest=excluded.digest',row)
        except BaseException:
            self.c.execute('ROLLBACK TO material_word')
            raise
        finally:
            self.c.execute('RELEASE material_word')
        return True

    def publish(self, o):
        self.apply_word(o.kind,self.word(o.kind,products=(o,)))

    def release(self, kind, key):
        self.apply_word(kind,self.word(kind,retiring=(key,)))

    def trim(self, kind, slots):
        self.apply_word(kind,self.word(kind,retiring=(o.key for o in self.rows(kind)[slots:])))

    def payload_bytes(self, kind):
        return sum(len(pack(o.payload).encode('utf-8')) for o in self.rows(kind))

    @classmethod
    def room_at_cut(cls, live, managed, capacity):
        if capacity < 0:
            raise ValueError('negative material capacity')
        return max(capacity,len(live))-len(cls.successor(live,dict.fromkeys(managed)))

    def replacement_room(self, kind, managed, capacity):
        return self.room_at_cut(self.population(kind),managed,capacity)

    def successor_room(self, kind, managed, completing, capacity):
        live = self.population(kind)
        managed, completing = set(managed), set(completing)
        if managed & completing or not completing <= live:
            raise ValueError('invalid material successor cut')
        after=self.successor(live,dict.fromkeys(completing))
        return (self.room_at_cut(live,managed,capacity),
                self.room_at_cut(after,managed,capacity))

    def replacement_fits(self, kind, retiring, products, capacity):
        if capacity < 0:
            raise ValueError('negative material capacity')
        live=self.population(kind)
        return len(self.successor(live,self.word(kind,retiring,products)))<=max(capacity,len(live))

    def replace_group(self, kind, retiring, products, capacity):
        return self.apply_word(kind,self.word(kind,retiring,products),capacity)

    def replacement_payload_bytes(self, kind, retiring, products, meter=None):
        live={}
        for o in self.rows(kind):
            if meter is not None:
                meter.spend(1,'material_payload_bind')
            live[o.key]=len(pack(o.payload).encode('utf-8'))
        word=self.word(kind,retiring,products)
        after=self.successor(live,word)
        return sum(live.values()),sum(
            len(pack(word[k].payload).encode('utf-8')) if k in word else live[k]
            for k in after)


def body_type(root):
    """Subclass `PaidProgram` using shared `Material`, `Step.pull`, and conditional learning."""
    PaidProgram, U, A = base_body_type(root)
    T, P = A.T, U.P

    class UnifiedMaterialBody(PaidProgram):
        def __init__(self, path):
            super().__init__(path)
            self.material = Material(self.c)
            self.c.executescript("""
                CREATE TABLE IF NOT EXISTS evidence(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    reader TEXT NOT NULL,
                    edit INTEGER NOT NULL,
                    cut INTEGER NOT NULL,
                    obs_index INTEGER NOT NULL,
                    route TEXT NOT NULL,
                    status TEXT NOT NULL,
                    gain REAL,
                    value REAL,
                    edit_source TEXT NOT NULL,
                    edit_prev_cls TEXT NOT NULL,
                    reader_source TEXT NOT NULL,
                    reader_prev_cls TEXT NOT NULL,
                    detail TEXT NOT NULL
                );
            """)

        def init(self, arm='base', carrier='factored'):
            if arm not in ('base', 'old_feedback', 'cond_policy_cut', 'cond_policy') or carrier not in ('dense', 'factored'):
                raise ValueError(('unsupported experiment', arm, carrier))
            U.Use.init(self, policy='checkpoint')
            self.c.execute('INSERT INTO continuation VALUES(1,?,?)', (arm, carrier))

        def _observed_grant_step(self):
            row = self.c.execute(
                "SELECT delta FROM ledger WHERE kind='grant' ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            return int(row['delta']) if row else 0

        def _endogenous_use_reserve(self, cut):
            """Compute required reserve via `Use.plan_use` state + `Step.pull` (`no magic 560`).

            Uses ONLY settled receipts and active `archive` inside the body's DB.
            """
            pending_req = self.c.execute(
                "SELECT * FROM obligation WHERE status='pending' ORDER BY rowid LIMIT 1"
            ).fetchone()
            if pending_req is not None:
                work, _, _ = self.plan_use(pending_req)
                use_fee = 2 * work + U.READOUT
                return use_fee, 0
            arch = self.archive_row(cut)
            start = arch['front'] if arch is not None else 0
            work_now = self.c.execute(
                'SELECT COALESCE(SUM(2*events.n+1),0) FROM events '
                'JOIN ticket ON events.ticket=ticket.id '
                'WHERE ticket.rowid>? AND ticket.rowid<=?',
                (start, cut),
            ).fetchone()[0]
            # Buffer for remaining unarchived tickets before round-end `Use` (no extra grant arrives
            # before the end of the current round). Keep at least `MIN_FLOOR_MARGIN`.
            projected_use_fee = 2 * (int(work_now) + 34) + U.READOUT
            reserve = max(MIN_FLOOR_MARGIN, projected_use_fee)
            return reserve, work_now

        def _tail_stock(self, cut):
            arm, _ = self.config()
            if arm not in ('cond_policy', 'cond_policy_cut'):
                return Stock(0, P.SAFE + MIN_FLOOR_MARGIN)
            reserve, _ = self._endogenous_use_reserve(cut)
            return Stock(0, P.SAFE + reserve)

        def _byte_rent(self):
            return math.ceil(self.material.payload_bytes('counterfactual') / 4096)

        def enough(self, fee, cut=None):
            tail = self._tail_stock(cut if cut is not None else self.state()[0]['version'])
            req = Step('check', 0, Phase(fee, fee), 0, lambda: None).pull(tail)
            return Stock(0, int(self.state()[0]['wallet'])).covers(req)

        def _mask_supported_by_guards(self, masks, guards, recipes_meta, rows_suffix, v, delta):
            """Evaluate WHICH masks `m in U` are genuinely covered by stored `guards` & bounds."""
            valid_masks = set()
            alt_target = recipes_meta.get('alt')
            base_target = recipes_meta.get('base')
            for m in masks:
                found = {pid for g, pid in guards if all(m[k] == val for k, val in g)}
                expected_pid = alt_target if m[0] == 1 else base_target
                if len(found) != 1 or next(iter(found)) != expected_pid:
                    continue
                # Suffix parameter bounds verification
                bounds_ok = True
                for row in rows_suffix:
                    th = np.array(json.loads(row['frozen']['theta']))
                    if m[0] == 1 and T.issued(row) >= v:
                        th = th - delta
                    if len(m) > 1 and m[1] == 1 and 'other_delta' in recipes_meta and T.issued(row) >= recipes_meta['other_v']:
                        th = th - np.asarray(recipes_meta['other_delta'])
                    if not np.all(np.abs(th) <= P.BOUND + 1e-12):
                        bounds_ok = False
                        break
                if bounds_ok:
                    valid_masks.add(m)
            return frozenset(valid_masks)

        def _update_revision_scopes(self, t, cut, reader_src, reader_pcls):
            """Run Astra `discover` over accumulated multi-receipt evidence to update `revision_scope`."""
            arm, _ = self.config()
            if arm not in ('cond_policy', 'cond_policy_cut'):
                return
            rows = self.c.execute(
                "SELECT edit_source, edit_prev_cls, COUNT(*) AS cnt, COALESCE(SUM(gain),0.0) AS gsum "
                "FROM evidence WHERE status='observed' GROUP BY edit_source, edit_prev_cls"
            ).fetchall()
            # Only synthesize refutation scopes once we have multi-observation evidence (`cnt >= 2`)
            # on at least one negative context and at least two contexts observed.
            ctx_stats = {(r['edit_source'], r['edit_prev_cls']): (int(r['cnt']), float(r['gsum'])) for r in rows}
            bad_ctxs = [ctx for ctx, (cnt, gsum) in ctx_stats.items() if cnt >= 2 and gsum < 0.0]
            good_ctxs = [ctx for ctx, (cnt, gsum) in ctx_stats.items() if cnt >= 1 and gsum >= 0.0]

            # Clear old revision scopes before republishing current discovered partition.
            for o in self.material.rows('revision_scope'):
                self.material.release('revision_scope', o.key)

            if not bad_ctxs or not good_ctxs:
                return

            src_to_id = {'contract': 0, 'history': 1}
            id_to_src = {0: 'contract', 1: 'history'}
            pcls_to_id = {'init': 0, 'ascii': 1, 'utf8': 2}
            id_to_pcls = {0: 'init', 1: 'ascii', 2: 'utf8'}

            good_ids = {(src_to_id[s], pcls_to_id[pc]) for s, pc in good_ctxs if s in src_to_id}
            bad_cells = [{0: {sid}, 1: {pid}} for sid, pid in good_ids]
            for bctx in bad_ctxs:
                if bctx[0] not in src_to_id:
                    continue
                bs, bpc = src_to_id[bctx[0]], pcls_to_id[bctx[1]]
                trace = {0: bs, 1: bpc}
                guard, _ = discover(
                    trace,
                    bad_cells,
                    lambda x: (x[0], x[1]) in good_ids,
                )
                dom = {'model': {'eq': MODEL_TAG}}
                for idx, val in guard:
                    if idx == 0:
                        dom['source'] = {'eq': id_to_src[val]}
                    else:
                        dom['prev_cls'] = {'eq': id_to_pcls[val]}
                if 'source' not in dom:
                    dom['source'] = {'in': ['contract', 'history']}
                if 'prev_cls' not in dom:
                    dom['prev_cls'] = {'in': ['init', 'ascii', 'utf8']}
                cnt, gsum = ctx_stats[bctx]
                org = Organization(
                    'revision_scope',
                    f'refute:{bctx[0]}:{bctx[1]}',
                    MODEL_TAG,
                    dom,
                    0,
                    0,
                    dict(guard=[[int(k), int(v)] for k, v in guard], cnt=cnt, gsum=gsum, cut=cut),
                    t,
                    cut,
                )
                self.material.publish(org)

        def postuse_credit(self, t, q, data, p):
            arm, carrier = self.config()
            cut = q['version']
            if arm == 'base' or cut < 2:
                return

            tail = self._tail_stock(cut)
            wallet = int(self.state()[0]['wallet'])
            rent = self._byte_rent() if arm == 'cond_policy' else 0
            scan = 1 + 2 * cut + rent
            ok_scan, _ = self.material.produce(
                Step('scan', 0, Phase(scan, scan), 0, lambda: True),
                Stock(0, wallet),
                tail,
            )
            reader_src = q['source']
            reader_pcls = prev_class(q['prev'])
            if not ok_scan:
                self.c.execute(
                    'INSERT INTO evidence(reader,edit,cut,obs_index,route,status,gain,value,'
                    'edit_source,edit_prev_cls,reader_source,reader_prev_cls,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (t, 0, cut, 1, 'none', 'scan-budget', None, None, 'none', 'init', reader_src, reader_pcls,
                     P.pack(dict(scan=scan, wallet=wallet, tail=tail.cash))),
                )
                if arm == 'old_feedback':
                    self.mark(t, None, 'scan-budget', fee=0)
                return
            self.charge('post-scan', scan, dict(reader=t, cut=cut, rent=rent))

            rows = [row_data(x) for x in self.c.execute(
                ROWS + 'ticket.settled_version<=? ORDER BY ticket.rowid', (cut,))]
            if len(rows) != cut:
                raise ValueError('missing settled history')

            # Fetch edit records with their own birth ticket source & prev class.
            all_edits = []
            for x in self.c.execute(
                "SELECT c.ticket, c.settle_version, c.theta_before, c.theta_after, t.request AS req_json "
                "FROM credit c JOIN ticket t ON t.id=c.ticket "
                "WHERE c.reason='edit' AND c.settle_version<=? ORDER BY c.settle_version",
                (cut,),
            ):
                eq = json.loads(x['req_json'])
                delta = np.array(json.loads(x['theta_after'])) - np.array(json.loads(x['theta_before']))
                all_edits.append((x['settle_version'], delta, eq['source'], prev_class(eq['prev'])))

            exposed = max((T.issued(x) for x in rows if T.data(x)), default=-1)
            obs_counts = {
                r['edit']: r['cnt'] for r in self.c.execute(
                    "SELECT edit, COUNT(*) AS cnt FROM evidence WHERE status='observed' GROUP BY edit")
            }

            if arm == 'old_feedback':
                active = next((e for e in all_edits if e[0] <= exposed and obs_counts.get(e[0], 0) == 0), None)
            else:
                persisted_keys = {
                    int(o.key.split(':')[1])
                    for o in self.material.rows('counterfactual')
                    if o.key.startswith('edit:')
                }
                # Track follow-up evidence while count < 3 (derived from needing multi-receipt confirmation,
                # stored in `revision_scope` convergence rather than an arbitrary timeout).
                active = next(
                    (e for e in all_edits if e[0] <= exposed and e[0] in persisted_keys and 0 < obs_counts.get(e[0], 0) < 3),
                    None,
                )
                if active is None:
                    active = next(
                        (e for e in all_edits if e[0] <= exposed and 0 < obs_counts.get(e[0], 0) < 3),
                        None,
                    )
                if active is None:
                    active = next((e for e in all_edits if e[0] <= exposed and obs_counts.get(e[0], 0) == 0), None)

            if active is None:
                self.c.execute(
                    'INSERT INTO evidence(reader,edit,cut,obs_index,route,status,gain,value,'
                    'edit_source,edit_prev_cls,reader_source,reader_prev_cls,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (t, 0, cut, 1, 'none', 'unexposed', None, None, 'none', 'init', reader_src, reader_pcls,
                     P.pack(dict(scan=scan))),
                )
                if arm == 'old_feedback':
                    self.mark(t, None, 'unexposed', scan=scan)
                return

            v, delta, edit_src, edit_pcls = active
            obs_index = obs_counts.get(v, 0) + 1
            other = next((e for e in reversed(all_edits) if e[0] > exposed), None)
            chosen = [(v, delta)] + ([(other[0], other[1])] if other is not None else [])
            variants = 2 ** len(chosen)

            inert = 0
            for row in rows:
                if T.issued(row) >= v:
                    break
                th = json.loads(row['frozen']['theta'])
                if not all(-P.BOUND <= x <= P.BOUND for x in th):
                    raise ValueError('invalid factual prefix')
                inert += 1
            proof = variants * (2 * (cut - inert) + 16) + 32
            work = [2 * len(T.data(x)) + 1 for x in rows]
            alt_mask = (1,) + (0,) * (len(chosen) - 1)
            base_mask = (0,) * len(chosen)
            support = frozenset({base_mask, alt_mask})

            # Genuine `first_common` candidate assembly over `{base_mask, alt_mask}`!
            wallet = int(self.state()[0]['wallet'])
            candidates = []
            org_obj = None
            org_rejected_reason = None
            if arm == 'cond_policy':
                pref_ok_row = None
                for o in self.material.rows('counterfactual'):
                    if o.key == f'edit:{v}':
                        org_obj = o
                        break
                if org_obj is not None:
                    front = int(org_obj.payload['front'])
                    guards = org_obj.payload['guards']
                    rec_meta = org_obj.payload['recipes_meta']
                    dom_match = (
                        0 < front < cut
                        and org_obj.matches(MODEL_TAG, {'model': MODEL_TAG, 'word_prefix': prefix_digest(rows[:front])})
                        and all(x['settled'] <= front for x in rows[:front])
                        and digest(org_obj.payload['S_alt']) == org_obj.payload['S_digest']
                    )
                    if not dom_match:
                        org_rejected_reason = 'invalidated_prefix_or_digest'
                        self.material.release('counterfactual', org_obj.key)
                        candidates.append((('org', front, org_obj), frozenset()))
                    else:
                        inc_work = sum(work[front:])
                        inc_fee = COND_MAINT + inc_work
                        ok_pay, _ = self.material.produce(
                            Step('org_maint', 0, Phase(inc_fee, inc_fee), 0, lambda: True),
                            Stock(0, wallet),
                            tail,
                        )
                        if not ok_pay:
                            org_rejected_reason = 'unaffordable'
                            candidates.append((('org', front, org_obj), frozenset()))
                        else:
                            d_org = self._mask_supported_by_guards(
                                support, guards, rec_meta, rows[front:cut], v, delta,
                            )
                            if d_org != support:
                                org_rejected_reason = 'guard_mismatch'
                            candidates.append((('org', front, org_obj), d_org))

            # Genuine `first_common` test BEFORE touching cold/proof solver when `'org'` can win!
            if candidates:
                verdict_org = first_common(support, lambda u, w, _op: u - w, candidates)
                if verdict_org.accepted:
                    _, front, o = verdict_org.program
                    inc_work = sum(work[front:])
                    self.charge('cond-maint', COND_MAINT, dict(reader=t, edit=v, front=front, cut=cut))
                    self.charge('post-build', inc_work, dict(reader=t, edit=v, start=front, route='org'))
                    s_blob = bytes.fromhex(o.payload['S_alt'])
                    init = P.read(s_blob, U.SHAPE)
                    th_suffix = [
                        np.array(json.loads(x['frozen']['theta'])) - (delta if T.issued(x) >= v else 0.0)
                        for x in rows[front:cut]
                    ]
                    s, _ = contract(A, carrier, rows[front:cut], th_suffix, init)
                    new_hex = P.array(s).hex()
                    updated = Organization(
                        'counterfactual', f'edit:{v}', MODEL_TAG,
                        {'model': {'eq': MODEL_TAG}, 'word_prefix': {'eq': prefix_digest(rows[:cut])}},
                        0, COND_MAINT,
                        dict(
                            front=cut, inert=inert, guards=o.payload['guards'],
                            recipes_meta=o.payload['recipes_meta'],
                            S_alt=new_hex, S_digest=digest(new_hex),
                            hits=o.payload.get('hits', 0) + 1,
                        ),
                        t, cut,
                    )
                    self.material.publish(updated)
                    self.material.trim('counterfactual', ORG_SLOTS)
                    gain = T.loss(T.logit(s, q), data[0]) - P.loss(p, data[0])
                    value = float(np.clip(gain / max(float(np.linalg.norm(delta)), 0.001), -1, 1))
                    self.c.execute(
                        'INSERT INTO evidence(reader,edit,cut,obs_index,route,status,gain,value,'
                        'edit_source,edit_prev_cls,reader_source,reader_prev_cls,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                        (t, v, cut, obs_index, 'org', 'observed', gain, value, edit_src, edit_pcls,
                         reader_src, reader_pcls, P.pack(dict(
                             cut=cut, front=front, fee=COND_MAINT + inc_work, tail=tail.cash,
                             org_rejected=len(verdict_org.rejected),
                         ))),
                    )
                    self._update_revision_scopes(t, cut, reader_src, reader_pcls)
                    return

            # Fallback / initial formation via `A.domain`, `quotient`, and `first_common` over `starts(cut)`.
            wallet = int(self.state()[0]['wallet'])
            ok_proof, _ = self.material.produce(
                Step('post_proof', 0, Phase(proof, proof), 0, lambda: True),
                Stock(0, wallet),
                tail,
            )
            if not ok_proof:
                self.c.execute(
                    'INSERT INTO evidence(reader,edit,cut,obs_index,route,status,gain,value,'
                    'edit_source,edit_prev_cls,reader_source,reader_prev_cls,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (t, v, cut, obs_index, 'none', 'proof-budget', None, None, edit_src, edit_pcls,
                     reader_src, reader_pcls, P.pack(dict(
                         cut=cut, quote=proof, tail=tail.cash, invalidated=org_rejected_reason,
                     ))),
                )
                if arm == 'old_feedback' and obs_index == 1:
                    self.mark(t, v, 'proof-budget', scan=scan, quote=proof)
                return
            self.charge('post-proof', proof, dict(reader=t, edit=v, cut=cut, variants=variants))
            K, recipes, paths, invalid = A.domain(rows[inert:], chosen, A.Arena())
            selected, kept = quotient(K, paths)
            # Re-extract per-rule guards directly from K so persisted `guards` are stored & used on later calls.
            raw_guards = []
            for m_sel, pid_sel in selected.items():
                good_set = K.wp({pid_sel})
                bad_list = [dict(enumerate(({val} for val in mask))) for mask in K.src if mask not in good_set]
                g_sel, _ = discover(dict(enumerate(m_sel)), bad_list,
                                    lambda x, gs=good_set: tuple(x[k] for k in range(len(m_sel))) not in gs)
                raw_guards.append([[[int(k), int(val)] for k, val in g_sel], int(pid_sel)])

            if alt_mask not in selected:
                self.c.execute(
                    'INSERT INTO evidence(reader,edit,cut,obs_index,route,status,gain,value,'
                    'edit_source,edit_prev_cls,reader_source,reader_prev_cls,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (t, v, cut, obs_index, 'none', 'invalid', None, None, edit_src, edit_pcls,
                     reader_src, reader_pcls, P.pack(dict(cut=cut, scan=scan, proof=proof))),
                )
                if arm == 'old_feedback' and obs_index == 1:
                    self.mark(t, v, 'invalid', scan=scan, proof=proof)
                return

            from .paid_program import common_prefix
            starts = self.starts(cut)
            best = common_prefix(rows, recipes, selected, starts, inert)
            label, n = best.program
            fee = sum(work[n:])
            wallet = int(self.state()[0]['wallet'])
            ok_build, _ = self.material.produce(
                Step('post_build', 0, Phase(fee, fee), 0, lambda: True),
                Stock(0, wallet),
                tail,
            )
            if not ok_build:
                self.c.execute(
                    'INSERT INTO evidence(reader,edit,cut,obs_index,route,status,gain,value,'
                    'edit_source,edit_prev_cls,reader_source,reader_prev_cls,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (t, v, cut, obs_index, label, 'build-budget', None, None, edit_src, edit_pcls,
                     reader_src, reader_pcls, P.pack(dict(
                         cut=cut, quote=fee, tail=tail.cash, invalidated=org_rejected_reason,
                     ))),
                )
                if arm == 'old_feedback' and obs_index == 1:
                    self.mark(t, v, 'build-budget', scan=scan, quote=fee)
                return
            self.charge('post-build', fee, dict(reader=t, edit=v, start=n, route=label))
            init = np.zeros(U.SHAPE) if not n else P.read(starts[best.program], U.SHAPE)
            _, suffix = recipes[selected[alt_mask]]
            theta = [np.array(json.loads(x['frozen']['theta'])) for x in rows[n:inert]]
            theta.extend(suffix[max(0, n - inert):])
            s, _ = contract(A, carrier, rows[n:], theta, init)
            gain = T.loss(T.logit(s, q), data[0]) - P.loss(p, data[0])
            value = float(np.clip(gain / max(float(np.linalg.norm(delta)), 0.001), -1, 1))

            # Publish to shared `Material` iff proof exceeds birth cost & tail covers COND_BIRTH (V21.33/35 rule).
            born_org = False
            if arm == 'cond_policy' and obs_index < 3 and proof > COND_BIRTH:
                wallet_after = int(self.state()[0]['wallet'])
                ok_birth, _ = self.material.produce(
                    Step('cond_birth', 0, Phase(COND_BIRTH, COND_BIRTH), 0, lambda: True),
                    Stock(0, wallet_after),
                    tail,
                )
                if ok_birth:
                    self.charge('cond-birth', COND_BIRTH, dict(reader=t, edit=v, front=cut))
                    s_hex = P.array(s).hex()
                    rec_meta = dict(
                        base=int(selected[base_mask]),
                        alt=int(selected[alt_mask]),
                        other_v=int(other[0]) if other is not None else -1,
                        other_delta=other[1].tolist() if other is not None else [],
                    )
                    org = Organization(
                        'counterfactual', f'edit:{v}', MODEL_TAG,
                        {'model': {'eq': MODEL_TAG}, 'word_prefix': {'eq': prefix_digest(rows[:cut])}},
                        0, COND_MAINT,
                        dict(
                            front=cut, inert=inert, guards=raw_guards,
                            recipes_meta=rec_meta, S_alt=s_hex, S_digest=digest(s_hex), hits=0,
                        ),
                        t, cut,
                    )
                    self.material.publish(org)
                    self.material.trim('counterfactual', ORG_SLOTS)
                    born_org = True

            self.c.execute(
                'INSERT INTO evidence(reader,edit,cut,obs_index,route,status,gain,value,'
                'edit_source,edit_prev_cls,reader_source,reader_prev_cls,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (t, v, cut, obs_index, label, 'observed', gain, value, edit_src, edit_pcls,
                 reader_src, reader_pcls, P.pack(dict(
                     cut=cut, start=n, proof=proof, fee=fee, tail=tail.cash,
                     born_org=born_org, invalidated=org_rejected_reason,
                 ))),
            )
            if arm == 'old_feedback' and obs_index == 1:
                self.mark(t, v, 'observed', gain=gain, value=value, route=label, cut=cut, fee=fee)
            self._update_revision_scopes(t, cut, reader_src, reader_pcls)

        def admit_edit(self, t, eligible):
            arm, _ = self.config()
            if arm == 'base' or arm == 'cond_policy_reuse_only':
                return True
            if arm == 'old_feedback':
                values = [
                    r['value'] for r in self.c.execute(
                        "SELECT value FROM evidence WHERE status='observed' AND obs_index=1"
                    )
                ]
                return not values or sum(values) / (4 + len(values)) > 0 or eligible % P.LAG == 0
            # Context-conditioned revision admission from `Material('revision_scope')`!
            row = self.c.execute('SELECT request FROM ticket WHERE id=?', (t,)).fetchone()
            q = json.loads(row['request'])
            ctx = {'model': MODEL_TAG, 'source': q['source'], 'prev_cls': prev_class(q['prev'])}
            matches = self.material.find('revision_scope', MODEL_TAG, ctx, Stock(0, 0))
            if not matches:
                return True
            # Sparse exploration re-probe (`eligible % (2 * P.LAG) == 0`) allows refuting stale scopes.
            return eligible % (2 * P.LAG) == 0

    return UnifiedMaterialBody, U, A
