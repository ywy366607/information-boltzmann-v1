"""LC04 / LC09 / LC10 / LC11 / LC12 / LC21: Online conditional program
persistence, call-paid maintenance, hole-free prefix invalidation, and wallet
obligation reserve inside V21.32 commit / V21.33 fulfill.
"""
import json

import numpy as np

from .continuation import first_common
from .paid_program import ROWS, body_type as base_body_type, contract, quotient, row_data

MAX_OBS = 3
COND_LEASE = 24
COND_BIRTH = 12
COND_MAINT = 4
DUTY_RESERVE = 560


def body_type(root):
    """Subclass `PaidProgram` without altering the verified baseline file."""
    PaidProgram, U, A = base_body_type(root)
    T, P = A.T, U.P

    class PaidConditionBody(PaidProgram):
        def __init__(self, path):
            super().__init__(path)
            self.c.executescript("""
                CREATE TABLE IF NOT EXISTS cond_program(
                    edit INTEGER PRIMARY KEY,
                    front INTEGER NOT NULL,
                    inert INTEGER NOT NULL,
                    guards TEXT NOT NULL,
                    S_alt BLOB NOT NULL,
                    digest TEXT NOT NULL,
                    born INTEGER NOT NULL,
                    expires INTEGER NOT NULL,
                    hits INTEGER NOT NULL DEFAULT 0,
                    maint_paid INTEGER NOT NULL DEFAULT 0
                );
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
                    detail TEXT NOT NULL
                );
            """)

        def init(self, arm='base', carrier='factored'):
            if arm not in ('base', 'cut_cond', 'cond_reuse', 'cond_duty') or carrier not in ('dense', 'factored'):
                raise ValueError(('unsupported experiment', arm, carrier))
            # Bypass `PaidProgram.init`'s narrow arm tuple and set `Use` + `continuation` cleanly.
            U.Use.init(self, policy='checkpoint')
            self.c.execute('INSERT INTO continuation VALUES(1,?,?)', (arm, carrier))

        def floor(self):
            arm, _ = self.config()
            return P.SAFE + (DUTY_RESERVE if arm == 'cond_duty' else 200)

        def enough(self, fee):
            return self.state()[0]['wallet'] - fee >= self.floor()

        def cond_info(self, edit):
            return self.c.execute('SELECT * FROM cond_program WHERE edit=?', (edit,)).fetchone()

        def _record_evidence(self, t, edit_id, cut_ver, obs_index, route_name, status, gain=None, value=None, **detail):
            pack_detail = P.pack(detail)
            self.c.execute(
                'INSERT INTO evidence(reader,edit,cut,obs_index,route,status,gain,value,detail) VALUES(?,?,?,?,?,?,?,?,?)',
                (t, edit_id, cut_ver, obs_index, route_name, status, gain, value, pack_detail),
            )
            if obs_index == 1:
                if status == 'observed':
                    mark_detail = {k: val for k, val in detail.items() if k not in ('gain', 'value')}
                    self.mark(t, edit_id, status, gain=gain, value=value, **mark_detail)
                else:
                    self.c.execute('INSERT OR REPLACE INTO postuse VALUES(?,?,?,?)', (t, edit_id, status, pack_detail))

        def _check_cond_program(self, prog, rows, cut, v, delta):
            front = prog['front']
            if not (0 < front < cut <= prog['expires']):
                return 'expired', None
            if any(x['settled'] > front for x in rows[:front]):
                return 'invalidated_late_hole', None
            if P.sha(prog['S_alt']) != prog['digest']:
                return 'invalidated_corrupt', None
            for row in rows[front:cut]:
                th = np.array(json.loads(row['frozen']['theta']))
                if T.issued(row) >= v:
                    th = th - delta
                if not np.all(np.abs(th) <= P.BOUND + 1e-12):
                    return 'invalidated_bounds', None
            # Verify via shared `first_common` selector against empty baseline candidate.
            support = frozenset({0, 1})
            verdict = first_common(
                support,
                lambda u, w, _op: u - w,
                [(('cond', front), support), (('cold', 0), support)],
            )
            assert verdict.accepted and verdict.program == ('cond', front)
            return 'ok', front

        def postuse_credit(self, t, q, data, p):
            arm, carrier = self.config()
            cut = q['version']
            if arm == 'base' or cut < 2:
                return
            expired_rows = self.c.execute('SELECT edit FROM cond_program WHERE expires < ?', (cut,)).fetchall()
            if expired_rows:
                self.c.execute('DELETE FROM cond_program WHERE expires < ?', (cut,))

            scan = 1 + 2 * cut
            if not self.enough(scan):
                self._record_evidence(t, 0, cut, 1, 'none', 'scan-budget', fee=0,
                                      expired_on_scan=len(expired_rows))
                return
            self.charge('post-scan', scan, dict(reader=t, cut=cut))

            rows = [row_data(x) for x in self.c.execute(
                ROWS + 'ticket.settled_version<=? ORDER BY ticket.rowid', (cut,))]
            if len(rows) != cut:
                raise ValueError('missing settled history')

            all_edits = [
                (x['settle_version'], np.array(json.loads(x['theta_after'])) - np.array(json.loads(x['theta_before'])))
                for x in self.c.execute(
                    "SELECT * FROM credit WHERE reason='edit' AND settle_version<=? ORDER BY settle_version", (cut,))
            ]
            exposed = max((T.issued(x) for x in rows if T.data(x)), default=-1)
            obs_counts = {
                r['edit']: r['cnt'] for r in self.c.execute(
                    "SELECT edit, COUNT(*) AS cnt FROM evidence WHERE status='observed' GROUP BY edit")
            }

            # Prioritize follow-up tests on persisted programs still below MAX_OBS,
            # otherwise take the earliest unevaluated exposed edit.
            persisted_edits = {
                r['edit'] for r in self.c.execute('SELECT edit FROM cond_program')
            }
            active = next(
                (e for e in all_edits if e[0] <= exposed and e[0] in persisted_edits
                 and 0 < obs_counts.get(e[0], 0) < MAX_OBS),
                None,
            )
            if active is None:
                # In `cut_cond`, keep the exact same target progression (earliest edit below MAX_OBS
                # with existing observations if any, else earliest unevaluated) so arms stay comparable.
                active = next(
                    (e for e in all_edits if e[0] <= exposed and 0 < obs_counts.get(e[0], 0) < MAX_OBS),
                    None,
                )
            if active is None:
                active = next(
                    (e for e in all_edits if e[0] <= exposed and obs_counts.get(e[0], 0) == 0),
                    None,
                )
            if active is None:
                self._record_evidence(t, 0, cut, 1, 'none', 'unexposed', scan=scan,
                                      expired_on_scan=len(expired_rows))
                return

            v, delta = active
            obs_index = obs_counts.get(v, 0) + 1
            other = next((e for e in reversed(all_edits) if e[0] > exposed), None)
            chosen = [active] + ([other] if other is not None else [])
            variants = 2 ** len(chosen)

            # Precompute the honest inert-prefix length & full-proof quote for comparison.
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
            starts = self.starts(cut)
            # Worst-case baseline build from latest existing start (`archive` or `shadow` or `cold`)
            best_existing_start = max((n for _, n in starts if n <= cut), default=0)
            without_cond_approx = proof + sum(work[best_existing_start:])

            # Step A: Attempt persisted conditional program continuation (`cond_reuse` / `cond_duty`).
            invalid_reason = None
            prog = self.cond_info(v) if arm in ('cond_reuse', 'cond_duty') else None
            if prog is not None:
                status_chk, front = self._check_cond_program(prog, rows, cut, v, delta)
                if status_chk != 'ok':
                    invalid_reason = status_chk
                    self.c.execute('DELETE FROM cond_program WHERE edit=?', (v,))
                else:
                    build_inc = sum(work[front:])
                    total_inc = COND_MAINT + build_inc
                    cash = self.state()[0]['wallet']
                    info = dict(
                        cut=cut, scan=scan, front=front, inert=prog['inert'],
                        quote=total_inc, maint=COND_MAINT, build=build_inc,
                        alternative=without_cond_approx, cash=cash, floor=self.floor(),
                        extra=not self.enough(without_cond_approx), expired_on_scan=len(expired_rows),
                    )
                    if not self.enough(total_inc):
                        self._record_evidence(t, v, cut, obs_index, 'cond', 'cond-budget', **info)
                        return
                    self.charge('cond-maint', COND_MAINT, dict(reader=t, edit=v, front=front, cut=cut))
                    self.charge('post-build', build_inc, dict(reader=t, edit=v, start=front, route='cond'))
                    init = P.read(prog['S_alt'], U.SHAPE)
                    th_suffix = [
                        np.array(json.loads(x['frozen']['theta'])) - (delta if T.issued(x) >= v else 0.0)
                        for x in rows[front:cut]
                    ]
                    s, _ = contract(A, carrier, rows[front:cut], th_suffix, init)
                    s_blob = P.array(s)
                    self.c.execute(
                        'UPDATE cond_program SET front=?, S_alt=?, digest=?, expires=?, hits=hits+1, maint_paid=maint_paid+? WHERE edit=?',
                        (cut, s_blob, P.sha(s_blob), cut + COND_LEASE, COND_MAINT, v),
                    )
                    gain = T.loss(T.logit(s, q), data[0]) - P.loss(p, data[0])
                    value = float(np.clip(gain / max(float(np.linalg.norm(delta)), 0.001), -1, 1))
                    self._record_evidence(
                        t, v, cut, obs_index, 'cond', 'observed',
                        gain=gain, value=value, fee=total_inc, **info,
                    )
                    return

            # Step B: Initial formation / invalidated fallback / `cut_cond` baseline.
            if not self.enough(proof):
                self._record_evidence(
                    t, v, cut, obs_index, 'none', 'proof-budget',
                    scan=scan, quote=proof, floor=self.floor(),
                    invalidated=invalid_reason, expired_on_scan=len(expired_rows),
                )
                return
            self.charge('post-proof', proof, dict(reader=t, edit=v, cut=cut, variants=variants))
            K, recipes, paths, invalid = A.domain(rows[inert:], chosen, A.Arena())
            selected, kept = quotient(K, paths)
            alt = (1,) + (0,) * (len(chosen) - 1)
            info = dict(
                cut=cut, scan=scan, inert=inert, proof=proof, edits=[i for i, _ in chosen],
                full=len(paths) * len(chosen), kept=kept, invalid=len(invalid),
                invalidated=invalid_reason, expired_on_scan=len(expired_rows),
            )
            if alt not in selected:
                self._record_evidence(t, v, cut, obs_index, 'none', 'invalid', **info)
                return
            from .paid_program import common_prefix
            best = common_prefix(rows, recipes, selected, starts, inert)
            label, n = best.program
            fee = sum(work[n:])
            cash = self.state()[0]['wallet']
            info.update(
                route=label, start=n, quote=fee, cash=cash, floor=self.floor(),
                blocked=len(best.rejected),
            )
            if not self.enough(fee):
                self._record_evidence(t, v, cut, obs_index, label, 'build-budget', **info)
                return
            self.charge('post-build', fee, dict(reader=t, edit=v, start=n, route=label))
            init = np.zeros(U.SHAPE) if not n else P.read(starts[best.program], U.SHAPE)
            _, suffix = recipes[selected[alt]]
            theta = [np.array(json.loads(x['frozen']['theta'])) for x in rows[n:inert]]
            theta.extend(suffix[max(0, n - inert):])
            s, _ = contract(A, carrier, rows[n:], theta, init)
            gain = T.loss(T.logit(s, q), data[0]) - P.loss(p, data[0])
            value = float(np.clip(gain / max(float(np.linalg.norm(delta)), 0.001), -1, 1))

            # Persist conditional program if enabled and more observations are still possible within horizon.
            born_cond = False
            if arm in ('cond_reuse', 'cond_duty') and obs_index < MAX_OBS and self.enough(COND_BIRTH):
                self.charge('cond-birth', COND_BIRTH, dict(reader=t, edit=v, front=cut, lease=COND_LEASE))
                s_blob = P.array(s)
                guards_json = json.dumps(list(selected), default=list)
                self.c.execute(
                    'INSERT OR REPLACE INTO cond_program VALUES(?,?,?,?,?,?,?,?,0,0)',
                    (v, cut, inert, guards_json, s_blob, P.sha(s_blob), cut, cut + COND_LEASE),
                )
                born_cond = True
            self._record_evidence(
                t, v, cut, obs_index, label, 'observed',
                gain=gain, value=value, fee=fee, born_cond=born_cond, **info,
            )

    return PaidConditionBody, U, A
