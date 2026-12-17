"""One paid continuation, instantiated inside V21.32 commit and V21.33 fulfill.

Checkpoint S is a partial evaluation at zero. It can serve ALL requested
deletions up to their first disagreement, even when the caller originally
paid for (S, alpha). A later suffix never gains permission to issue receipts.
"""
import json
import sys

import numpy as np

from ..v_gob.condition_discovery import discover
from .continuation import first_common
from .kernel import AffineMacroKernel


def row_data(x):
    return dict(ticket=x['id'], request=json.loads(x['request']), reply=json.loads(x['reply']),
                settled=x['settled_version'], frozen=dict(theta=x['theta']))


class PrefixStarts(dict):
    """The original prefix menu with its authenticated archive binding."""

    def __init__(self, archive):
        super().__init__({('cold', 0): None})
        self.archive = archive


ROWS = """SELECT ticket.id, ticket.request, ticket.reply, ticket.settled_version, frozen.theta
          FROM ticket JOIN frozen ON frozen.ticket=ticket.id WHERE """


def common_prefix(rows, recipes, paths, candidates, inert=0):
    """An admissible prefix has to be both chronologically available and
    unchanged for every required execution. A hole filled later can reorder
    the first n issued tickets even when n settled receipts were known.
    """
    base = recipes[paths[tuple(0 for _ in next(iter(paths)))]][0]
    support = frozenset(paths)
    def options():
        for label, n in sorted(candidates, key=lambda c: -c[1]):
            chronological = 0 <= n <= len(rows) and all(x['settled'] <= n for x in rows[:n])
            ok = frozenset(m for m, j in paths.items() if chronological
                           and recipes[j][0][:max(0,n-inert)] == base[:max(0,n-inert)])
            yield (label, n), ok
    return first_common(support, lambda u, v, op: u - v, options())


def prefix_surplus(first_fee, issued, masks, versions):
    """Lower bound vs distinct whole words, using only the first exposure.

    A successful comparison avoids at least one packet header. A failed
    comparison separates that pair forever, so reserve each pair once
    across the entire trie. Only count the extra byte work saved on the
    first row. Later equal atoms can improve this bound, never weaken it.
    """
    visible = {tuple(bit for bit, v in zip(m, versions, strict=True) if v <= issued)
               for m in masks}
    pairs = len(masks)*(len(masks)-1)//2
    return max(0, (len(masks)-len(visible))*(first_fee-1)-pairs)


def shared_word_replay(words, initial, advance, meter):
    """Evaluate existing certified Program.words from one legal common seed.

    Inherit threeway/assembly.Arena/Program.word without a donor cache or
    prefix search. Equal atoms at the same row share a state only until the
    first actual split. Never merge diverged states by numerical equality.
    The caller proves the word identities and pays binding before slicing;
    advance pays the existing physical packet law and does not mutate state.
    """
    masks = tuple(words)
    if not masks:
        return {}
    length = len(words[masks[0]])
    if any(len(words[m]) != length for m in masks):
        raise ValueError('word length mismatch')
    result = {}

    def run(group, i, state):
        while i < length:
            if len(group) == 1:
                m = group[0]
                for j in range(i, length):
                    state = advance(state, m, j, meter)
                result[m] = state
                return
            parts = [[group[0]]]
            for m in group[1:]:
                for part in parts:
                    meter.spend(1, 'fork_word_compare')
                    if words[m][i] == words[part[0]][i]:
                        part.append(m)
                        break
                else:
                    parts.append([m])
            if len(parts) == 1:
                state = advance(state, group[0], i, meter)
                i += 1
                continue
            for part in parts:
                nxt = advance(state, part[0], i, meter)
                run(tuple(part), i + 1, nxt)
            return
        for m in group:
            result[m] = state

    run(masks, 0, initial)
    return result


def certified_quotient_replay(ids, length, common, initial, advance, meter, *,
                              suffix_words=None):
    """Consume the already-produced domain quotient and proven inert prefix.

    Equal program IDs are exact word identities, not equal readouts. All
    programs share the first common packets by the caller's inert-prefix
    proof. Different IDs are never merged after divergence. The old
    packet tariff is paid once per actual generation, plus one binding
    unit per mask. Optional exact suffixes buy finer splits at the existing
    comparison tariff inside the same escrow.
    """
    if not ids or not 0 <= common <= length:
        raise ValueError('invalid certified word domain')
    meter.spend(len(ids), 'fork_word_bind')
    first = next(iter(ids))
    state = initial
    for j in range(common):
        state = advance(state, first, j, meter)
    if suffix_words is not None:
        if (suffix_words.keys() != ids.keys() or
                any(len(w) != length-common for w in suffix_words.values())):
            raise ValueError('suffix outside certified word domain')
        return shared_word_replay(suffix_words, state,
                                  lambda x, k, j, m: advance(x, k, common+j, m), meter)
    terminals, out = {}, {}
    for mask, pid in ids.items():
        if pid not in terminals:
            x = state
            for j in range(common, length):
                x = advance(x, mask, j, meter)
            terminals[pid] = x
        out[mask] = terminals[pid]
    return out


def quotient(K, paths):
    """Prove which edit literals actually matter before buying a replay."""
    guards = []
    for m, j in paths.items():
        good = K.wp({j})
        bad = [dict(enumerate(({v} for v in mask))) for mask in K.src if mask not in good]
        guard, _ = discover(dict(enumerate(m)), bad,
                            lambda x: tuple(x[k] for k in range(len(m))) not in good)
        guards.append((guard, j))
    selected = {}
    for m in K.src:
        found = {j for g, j in guards if all(m[k] == v for k, v in g)}
        if m in paths and found == {paths[m]}:
            selected[m] = found.pop()
        elif found or m in paths:
            raise ValueError('ambiguous or missing public program')
    return selected, sum(len(g) for g, _ in guards)


def contract(A, carrier, rows, theta, state, alpha=None):
    """Lower one ordered word to block matrices or to per-head factors."""
    T = A.T
    if not rows:
        return state, alpha
    if carrier == 'dense':
        rank = int(alpha is not None)
        program = A.Arena(r=rank).build(rows, theta)
        x = T.zero(rank)
        x[:, :, :T.D] = state
        if rank:
            x[:, :, T.N:T.N+T.D] = alpha[:, 0]
        out = program.run(x)
        return T.state(out), T.jet(out, 1) if rank else None
    if carrier != 'factored':
        raise ValueError(carrier)
    op = None
    for row, th in zip(rows, theta, strict=True):
        a, b = T.sigmoid(T.BASE + th)
        r = row['request']
        prev = r['prev']
        for byte in T.data(row):
            step = AffineMacroKernel.from_gdn_step(T.key(r['source'], prev), T.bits(byte), a, b)
            op = step if op is None else op.compose(step)
            prev = byte
    if op is None:
        return state, alpha
    if alpha is not None:
        alpha = alpha[:, 0] @ op.A + state @ op.dA_alpha() + op.V_alpha
        alpha = alpha[:, None]
    return state @ op.A + op.B, alpha


def body_type(root):
    """Load the hash-checked historical dependencies in a fresh worker."""
    sys.path[:0] = [str(root/'online'), str(root/'research/v2133_use_continuation')]
    import online
    import assembly as A
    import use as U
    from pathlib import Path
    if U.P is not online.P or any(not Path(m.__file__).resolve().is_relative_to(root.resolve())
                                  for m in (online, A, A.T, U, U.P)):
        raise RuntimeError('load the pinned archive in a fresh process')
    T, P = A.T, U.P

    class PaidProgram(U.Use):
        # Use's archive and obligation have a single writer. Commit remains Paid.commit.
        mark = online.Online.mark
        enough = online.Online.enough

        def __init__(self, path, *, material_checkpoint=False):
            if material_checkpoint:
                from .checkpoint_material import init_use_schema
                init_use_schema(self, path, U)
            else:
                super().__init__(path)
            self.c.executescript("""
                CREATE TABLE IF NOT EXISTS continuation(id INTEGER PRIMARY KEY CHECK(id=1),
                    arm TEXT, carrier TEXT);
                CREATE TABLE IF NOT EXISTS postuse(reader TEXT PRIMARY KEY,edit INTEGER,
                    status TEXT, detail TEXT);
                CREATE UNIQUE INDEX IF NOT EXISTS once_postuse ON postuse(edit)
                    WHERE status='observed';
            """)

        def init(self, arm='base', carrier='factored'):
            if arm not in ('base', 'cold', 'cut', 'reuse', 'feedback', 'full') or carrier not in ('dense','factored'):
                raise ValueError('unsupported experiment')
            super().init(policy='replay' if arm == 'cold' else 'checkpoint')
            self.c.execute('INSERT INTO continuation VALUES(1,?,?)', (arm, carrier))

        def config(self):
            return tuple(self.c.execute('SELECT arm,carrier FROM continuation').fetchone())

        def archive_row(self, cut):
            x = self.c.execute('SELECT * FROM archive').fetchone()
            if x is None or not 0 <= cut-x['front'] <= U.LEASE:
                return None
            origin = self.c.execute("""SELECT * FROM obligation WHERE id=? AND status='done'
                                      AND front=? AND version=?""",
                                    (x['origin'], x['front'], x['front'])).fetchone()
            if origin is None or P.sha(x['S']+x['J']) != x['digest']:
                return None
            return x if self.matches(x['front'], x['S']) else None

        def matches(self, version, data):
            digest = self.c.execute('SELECT digest FROM events WHERE version=?', (version,)).fetchone()
            return digest is not None and digest[0] == P.sha(data)

        def _bind_use(self, req, cut=False):
            # Consume the certified row directly. The old parent call selected the
            # same row again and repeated its lease check after certification.
            x = None if cut else self.archive_row(req['front'])
            _, _, _, Q = self.medium()
            start, origin, seed = 0, None, None
            if Q.shape[1] == 1 and x is not None and self.policy() != 'cut':
                start, origin, seed = x['front'], x['origin'], x
            work = 0 if Q.shape[1] == 2 else self.c.execute(
                'SELECT COALESCE(SUM(2*events.n+1),0) FROM events JOIN ticket ON events.ticket=ticket.id WHERE ticket.rowid>? AND ticket.rowid<=?',
                (start, req['front'])).fetchone()[0]
            return int(work), start, origin, seed

        def plan_use(self, req, cut=False):
            return self._bind_use(req, cut)[:3]

        def recover_alpha(self, start, front):
            seed = self.archive_row(front) if start else None
            return self._recover_alpha_from(start, front, seed)

        def _recover_alpha_from(self, start, front, seed):
            state, alpha = np.zeros(U.SHAPE), np.zeros(U.JSHAPE)
            if start:
                if seed is None or seed['front'] != start:
                    raise ValueError('lost checkpoint during transaction')
                state, alpha = P.read(seed['S'], U.SHAPE), P.read(seed['J'], U.JSHAPE)
            rows = [row_data(x) for x in self.c.execute(
                ROWS+'ticket.rowid>? AND ticket.rowid<=? ORDER BY ticket.rowid', (start,front))]
            theta = [np.array(json.loads(x['frozen']['theta'])) for x in rows]
            s, j = contract(A, self.config()[1], rows, theta, state, alpha)
            return s, j, sum(2*len(T.data(x))+1 for x in rows)

        def starts(self, cut):
            # Free alternative in EVERY arm: the body already keeps the state
            # just before its last nonempty commit. Bind to the actual origin.
            archive = self.archive_row(cut)
            sources = PrefixStarts(archive)
            m = self.medium()[0]
            if m['shadow'] is not None:
                v = self.c.execute('SELECT settled_version FROM ticket WHERE id=?',
                                   (m['origin'],)).fetchone()[0]-1
                if 0 < v <= cut and self.matches(v, m['shadow']):
                    sources['shadow', v] = m['shadow']
            if archive is not None:
                sources['archive', archive['front']] = archive['S']
            return sources

        def postuse_credit(self, t, q, data, p):
            arm, carrier = self.config()
            cut = q['version']
            if arm == 'base' or cut < 2:
                return
            scan = 1+2*cut
            if not self.enough(scan):
                return self.mark(t,None,'scan-budget',fee=0)
            self.charge('post-scan',scan,dict(reader=t,cut=cut))
            rows = [row_data(x) for x in self.c.execute(
                ROWS+'ticket.settled_version<=? ORDER BY ticket.rowid', (cut,))]
            if len(rows) != cut:
                raise ValueError('missing settled history')
            edits = [(x['settle_version'], np.array(json.loads(x['theta_after']))-
                      np.array(json.loads(x['theta_before']))) for x in self.c.execute("""
                      SELECT * FROM credit WHERE reason='edit' AND settle_version<=?
                      AND settle_version NOT IN (SELECT edit FROM postuse WHERE status='observed')
                      ORDER BY settle_version""", (cut,))]
            exposed = max((T.issued(x) for x in rows if T.data(x)), default=-1)
            active = next((e for e in edits if e[0] <= exposed), None)
            if active is None:
                return self.mark(t,None,'unexposed',scan=scan)
            v, delta = active
            other = next((e for e in reversed(edits) if e[0] > exposed), None)
            chosen = [active] + ([other] if other is not None else [])
            # Factor the largest literal common prefix BEFORE expanding edit
            # masks. Every issued theta in it is the same for all variants.
            # Scan pays for reading the original rows. Bind a min-version
            # certificate once, including a separate check of the parameter box.
            variants = 2**len(chosen)
            inert = 0
            if arm != 'full':
                for row in rows:
                    if T.issued(row) >= v:
                        break
                    th = json.loads(row['frozen']['theta'])
                    if not all(-P.BOUND <= x <= P.BOUND for x in th):
                        raise ValueError('invalid factual prefix')
                    inert += 1
            proof = variants*(2*(cut-inert)+16)+32
            if not self.enough(proof):
                return self.mark(t,v,'proof-budget',scan=scan,quote=proof)
            self.charge('post-proof',proof,dict(reader=t,edit=v,cut=cut,variants=variants))
            K, recipes, paths, invalid = A.domain(rows[inert:], chosen, A.Arena())
            selected, kept = quotient(K, paths)
            alt = (1,)+(0,)*(len(chosen)-1)
            info = dict(cut=cut,scan=scan,inert=inert,proof=proof,edits=[i for i,_ in chosen],
                        full=len(paths)*len(chosen),kept=kept,invalid=len(invalid))
            if alt not in selected:
                return self.mark(t,v,'invalid',**info)
            starts = self.starts(cut)
            direct = [s for s in starts if s[0] != 'archive']
            cheap = common_prefix(rows, recipes, selected, direct, inert)
            best = common_prefix(rows, recipes, selected, starts, inert)
            route = best if arm in ('reuse','feedback','full') else cheap
            label, n = route.program
            work = [2*len(T.data(x))+1 for x in rows]
            fee, without = sum(work[n:]), sum(work[cheap.program[1]:])
            cash = self.state()[0]['wallet']
            info.update(route=label,start=n,alternative=without,quote=fee,
                        cash=cash,minimum=P.SAFE+200,blocked=len(route.rejected),
                        extra=not self.enough(without),available=best.program)
            if not self.enough(fee):
                return self.mark(t,v,'build-budget',**info)
            self.charge('post-build',fee,dict(reader=t,edit=v,start=n,route=label))
            init = np.zeros(U.SHAPE) if not n else P.read(starts[route.program],U.SHAPE)
            _, suffix = recipes[selected[alt]]
            theta = [np.array(json.loads(x['frozen']['theta'])) for x in rows[n:inert]]
            theta.extend(suffix[max(0,n-inert):])
            s, _ = contract(A, carrier, rows[n:], theta, init)
            gain = T.loss(T.logit(s,q),data[0])-P.loss(p,data[0])
            value = float(np.clip(gain/max(float(np.linalg.norm(delta)),.001),-1,1))
            self.mark(t,v,'observed',**info,fee=fee,gain=gain,value=value)

        def admit_edit(self, t, eligible):
            if self.config()[0] != 'feedback':
                return True
            # Negative control only. Retain the exact old admission rule.
            values = [json.loads(x[0])['value'] for x in self.c.execute(
                "SELECT detail FROM postuse WHERE status='observed'")]
            return not values or sum(values)/(4+len(values)) > 0 or eligible % P.LAG == 0

    return PaidProgram, U, A

