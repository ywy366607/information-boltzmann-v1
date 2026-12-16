"""V21.33 paid readout on the existing Material, not an independent store.

The historical pinned class remains unchanged. Only the canonical candidate
uses this transaction; the certified seed lives in this call, never a cache.
"""
import json
from dataclasses import dataclass
from fractions import Fraction as F
import numpy as np
from ..v_gob.production import first_use
from .unified_material import Organization, Step, Phase, Stock, digest, pack

KIND = 'alpha_checkpoint'
KEY = 'sealed'
MODEL = 'V21.33:sealed:alpha:v1'
NO_EMIT = lambda: None


@dataclass(frozen=True)
class CheckpointContinuation:
    """Public paired words at one sealed frontier, with the same promised effects.

    Branches are (public mass, keep-current word, publish-new word). A word
    consists of (public target, Step) pairs. The caller declares the same
    outcomes for both words under the same public mark and frozen costs.
    """

    front: int
    parent_receipt: int | None
    branches: tuple


def checkpoint_effect(name, work, U, *, guard=None, emit=NO_EMIT):
    """Cash effect of the same steps used by the three native consumers."""
    if name == 'use':
        debit = 2 * work + U.READOUT
    elif name == 'regen':
        debit = 2 * work + U.ARCHIVE
    elif name == 'post-build':
        debit = work
    else:
        raise ValueError('unknown checkpoint consumer')
    return Step(name, 0, Phase(debit if guard is None else guard, debit), 0, emit)


def joint_continuation_projection(continuation, tail, publication, meter, max_steps):
    """Paid GOB whole-tail pull, shared on identical cash-effect suffixes."""
    memo = {}
    signature = []
    total, mass = 0, 0
    keep_need = publish_need = tail
    for weight, current, produced in continuation.branches:
        meter.spend(1, 'checkpoint_joint_branch')
        if type(weight) is not int or weight <= 0:
            raise ValueError('joint continuation needs positive integer mass')
        if len(current) != len(produced) or len(current) > max_steps:
            raise ValueError('joint alternatives must serve the same bounded public effects')
        results = []
        terms = []
        for word in (current, produced):
            need, debit = tail, 0
            word_terms = []
            for target, step in reversed(word):
                meter.spend(1, 'checkpoint_joint_bind')
                phase = step.phase
                if (not isinstance(target, str) or not target
                        or step.name not in ('use', 'post-build', 'regen')
                        or step.uses or step.makes
                        or type(phase.guard) is not int or type(phase.debit) is not int
                        or min(phase.guard, phase.debit) < 0):
                    raise ValueError('expected bound checkpoint cash effects')
                word_terms.append((target, step.name, phase.guard, phase.debit))
                # This proof is only for cash. Reuse it on precisely the same
                # guard, debit and downstream requirement, never on a label.
                key = phase, need
                if key not in memo:
                    meter.spend(1, 'checkpoint_joint_pull')
                    memo[key] = step.pull(need)
                need = memo[key]
                debit += phase.debit
            results.append((need, debit))
            terms.append(word_terms)
        if [t[:2] for t in terms[0]] != [t[:2] for t in terms[1]]:
            raise ValueError('joint alternatives must serve the same public targets')
        if len({t[0] for t in terms[0]}) != len(current):
            raise ValueError('each public target must occur once per word')
        signature.append((weight, terms))
        (keep, keep_cost), (publish, publish_cost) = results
        keep_need = keep_need.both_tests(keep)
        publish_need = publish_need.both_tests(publish)
        total += weight * (keep_cost - publish_cost)
        mass += weight
    if not mass:
        raise ValueError('empty joint continuation')
    publish_need = publication.pull(publish_need)
    value = F(total, mass) - publication.phase.debit
    return value, dict(keep_need=keep_need.cash, publish_need=publish_need.cash,
                       public_mass=mass, proved_effects=len(memo), gross_joint_value=str(value),
                       contract=digest(pack((continuation.front, continuation.parent_receipt,
                                             tail.cash, publication.phase.debit, signature))))


def init_use_schema(body, path, U):
    # Exact Use.__init__ schema except for its former archive table.
    U.P.Paid.__init__(body, path)
    body.c.executescript('''CREATE TABLE IF NOT EXISTS use_config(id INTEGER PRIMARY KEY CHECK(id=1),policy TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS obligation(id TEXT PRIMARY KEY,source TEXT NOT NULL,prev INTEGER,version INTEGER,front INTEGER,status TEXT,reply TEXT);
    CREATE TRIGGER IF NOT EXISTS guard_use BEFORE INSERT ON ticket WHEN EXISTS(SELECT 1 FROM obligation WHERE status='pending') BEGIN SELECT RAISE(ABORT,'pending protected use'); END;''')


def domain(front, U):
    return {'role': {'eq': KIND}, 'front': {'interval': [front, front + U.LEASE]}}


def publish(body, front, a, b, origin, U, *, receipt_seq=None, prefix_work=None):
    payload = dict(front=front, S=a.hex(), J=b.hex(), digest=U.sha(a+b), origin=origin)
    if receipt_seq is not None:
        payload['receipt_seq'] = receipt_seq
    if prefix_work is not None:
        payload['prefix_work'] = prefix_work
    if getattr(body, 'overlap_checkpoint_leases', False):
        # Reuse the existing paid lease: replacement is not expiration.
        # Keep only one product per earlier frontier and never extend it.
        for old in body.material.rows(KIND):
            if old.last + U.LEASE < front:
                body.material.release(KIND, old.key)
            elif old.key == KEY and old.last < front:
                body.material.publish(Organization(KIND, f'{KEY}:{old.last}', old.model,
                    old.domain, old.rights, old.cash, old.payload, old.origin, old.last))
    body.material.publish(Organization(KIND, KEY, MODEL, domain(front, U), 0, 0,
        payload, origin, front))


def _charge_receipt(body, kind, fee, detail):
    """Read the actual lease identity from the existing charge transaction."""
    body.charge(kind, fee, detail)
    seq = body.c.execute('SELECT last_insert_rowid()').fetchone()[0]
    row = body.c.execute('SELECT kind,fee,detail FROM lease WHERE seq=?', (seq,)).fetchone()
    if row is None or row[0] != kind or row[1] != fee or json.loads(row[2]) != detail:
        raise ValueError('charge did not produce the expected lease receipt')
    return seq


def raw(body, U):
    rows = body.material.rows(KIND, key=KEY)
    return unpack_product(rows[0], U) if rows else None


def unpack_product(o, U):
    p = o.payload
    if (o.key not in (KEY, f'{KEY}:{o.last}') or o.model != MODEL or o.domain != domain(o.last, U)
            or (o.rights, o.cash) != (0, 0) or (o.last, o.origin) != (p['front'], p['origin'])):
        raise ValueError('checkpoint organization identity mismatch')
    return dict(front=o.last, S=bytes.fromhex(p['S']), J=bytes.fromhex(p['J']),
                digest=p['digest'], origin=o.origin, org=o, receipt_seq=p.get('receipt_seq'),
                prefix_work=p.get('prefix_work'))


def older_inert_seed(body, cut, inert, current, rows, U, meter):
    """Only already-paid, unexpired, chronologically closed inert prefixes.
    This is a sufficient common-word test, not a new approximate guard.
    The newest recovery seed remains the canonical mandatory-duty input.
    """
    closed = [True]
    latest = 0
    for n, row in enumerate(rows[:inert], 1):
        meter.spend(1, 'checkpoint_overlap_prefix')
        latest = max(latest, row['settled'])
        closed.append(latest <= n)
    for o in body.material.rows(KIND):
        meter.spend(1, 'checkpoint_overlap_bind')
        if (o.key == KEY or not current < o.last <= inert
                or not closed[o.last] or not o.matches(MODEL, dict(role=KIND, front=cut))
                or not o.admits(Stock())):
            continue
        x = unpack_product(o, U)
        if authentic(body, x, U):
            return x
    return None


def parent_product(seed):
    """Name the actual already-bound input; no second archive selection."""
    if seed is None:
        return None
    edge = dict(front=seed['front'], origin=seed['origin'], digest=seed['digest'],
                receipt_seq=seed['receipt_seq'] if 'receipt_seq' in seed.keys() else None)
    if 'prefix_work' in seed.keys() and seed['prefix_work'] is not None:
        edge['prefix_work'] = seed['prefix_work']
    return edge


def settled_checkpoint_successors(body, receipt_seq, through_seq, U, meter, *, limit, effects=False):
    """Recover an observed successor word from paid, completed receipt edges.

    This is a bounded proof about an already closed ledger prefix. An
    incomplete scan does not certify absence of a successor. No destination
    is inferred from a shared frontier or from a debit that failed to settle.
    """
    if not (0 < receipt_seq <= through_seq and limit > 0):
        raise ValueError('expected an ordered nonempty receipt interval')
    meter.spend(1, 'checkpoint_consumer_origin')
    root = body.c.execute(
        "SELECT fee,detail FROM lease WHERE kind='archive' AND seq=?", (receipt_seq,)
    ).fetchone()
    if root is None or root[0] != U.ARCHIVE:
        raise ValueError('unknown checkpoint publication')
    publication = json.loads(root[1])
    if (publication.get('generation') not in ('use', 'regen')
            or type(publication.get('generation_seq')) is not int
            or not 0 < publication['generation_seq'] < receipt_seq
            or not publication.get('product_digest')):
        raise ValueError('publication has no bound paid generation')
    meter.spend(2, 'checkpoint_consumer_source')
    settled_front = body.c.execute('SELECT MAX(seq) FROM lease').fetchone()[0]
    source = body.c.execute(
        'SELECT fee,detail FROM lease WHERE seq=? AND kind=? AND version=?',
        (publication['generation_seq'], publication['generation'], publication['front']),
    ).fetchone()
    if through_seq > settled_front or source is None:
        raise ValueError('unsettled checkpoint receipt interval')
    generated = json.loads(source[1])
    expected_fee = 2 * publication['work'] + (U.READOUT if publication['generation'] == 'use' else 0)
    if (source[0] != expected_fee or generated.get('id') != publication['id']
            or generated.get('work') != publication['work']
            or generated.get('aborted') or generated.get('burn_reconciled')):
        raise ValueError('checkpoint generation receipt did not settle')
    parent = dict(front=publication['front'], origin=publication['id'],
                  digest=publication['product_digest'], receipt_seq=receipt_seq)
    if publication.get('prefix_work') is not None:
        parent['prefix_work'] = publication['prefix_work']

    # Address the already paid parent directly, rather than purchasing
    # every unrelated lease in the interval again. This is a logical
    # receipt-binding tariff; it is not a measurement of SQL wall time.
    # All legal consumers and their child publications carry this exact
    # receipt identity. A candidate is still verified against the FULL
    # parent edge below; an equal frontier or forged digest is insufficient.
    meter.spend(1, 'checkpoint_consumer_receipts')
    rows = []
    cursor=body.c.execute(
        """SELECT seq,kind,version,fee,detail FROM lease
           WHERE seq>? AND seq<=? AND kind IN ('use','post-build','regen','archive')
             AND json_extract(detail,'$.parent_product.receipt_seq')=?
           ORDER BY seq LIMIT ?""",(receipt_seq,through_seq,receipt_seq,limit+1))
    complete=True
    for seq,kind,version,fee,detail in cursor:
        meter.spend(1,'checkpoint_consumer_receipts')
        if len(rows)==limit:
            complete=False
            break
        rows.append((seq,kind,version,fee,json.loads(detail)))
    published = {
        (d.get('generation_seq'), d.get('id'), version, d.get('work'))
        for seq, kind, version, fee, d in rows
        if kind == 'archive' and fee == U.ARCHIVE and d.get('generation') == 'regen'
        and d.get('parent_product') == parent and d.get('product_digest')
        and 0 < (d.get('generation_seq') or 0) < seq
    }
    word = []
    for seq, kind, version, fee, detail in rows:
        if (kind not in ('use', 'post-build', 'regen') or detail.get('aborted')
                or detail.get('burn_reconciled') or detail.get('parent_product') != parent):
            continue
        meter.spend(1, 'checkpoint_consumer_verify')
        if detail.get('start') != parent['front']:
            continue
        if kind != 'post-build' and (detail.get('front') != version
                or fee != 2 * detail.get('work', -1) + (U.READOUT if kind == 'use' else 0)):
            continue
        if kind == 'use':
            target = detail.get('id')
            settled = body.c.execute(
                "SELECT 1 FROM obligation WHERE id=? AND status='done' AND version=? AND front=?",
                (target, version, version),
            ).fetchone()
        elif kind == 'post-build':
            target = detail.get('reader')
            settled = detail.get('route') == 'archive' and fee == detail.get('spent_units') and body.c.execute(
                "SELECT 1 FROM evidence WHERE reader=? AND edit=? AND cut=? AND edit_applied=? "
                "AND status='observed' AND route='archive' AND (joint_partner IS NOT NULL)=?",
                (target, detail.get('edit'), detail.get('cut'), detail.get('applied'), detail.get('joint')),
            ).fetchone()
        else:
            target = detail.get('id')
            settled = (seq, target, version, detail['work']) in published
        if settled:
            term = dict(seq=seq, kind=kind, target=target, fee=fee, version=version)
            if effects:
                term['effect'] = detail
            word.append(term)
    edges = [(d['seq'], (receipt_seq,)) for d in word]
    first = first_use(edges, receipt_seq, {d['seq'] for d in word})
    return dict(origin=parent, through_seq=through_seq, complete=complete, first_use=first, word=word)


def build_cash(single, joint, shared=None, *, extra=0):
    """Replaying an extra inert prefix costs once when shared, thrice otherwise."""
    single += extra
    if not joint:
        return single, single
    separate = 3 * single
    return (separate if shared is None else min(separate, shared + extra)), 2 * separate


def settled_continuation(body, seed, front, work, U, meter, *, alternatives=None, support_sink=None):
    """Propose one conditional workload from the last closed production interval.

    Translate only an unchanged suffix after a sealed, inert prefix. No old
    target, state, future grant or observation becomes a new obligation.
    """
    meter.spend(1, 'checkpoint_interval')
    end = seed.get('receipt_seq') if seed else None
    if not end or not seed['front'] < front <= seed['front'] + U.LEASE:
        return None, dict(reason='no_bound_interval')
    publication = json.loads(body.c.execute('SELECT detail FROM lease WHERE seq=?', (end,)).fetchone()[0])
    parent = publication.get('parent_product')
    if not parent or not parent.get('receipt_seq'):
        return None, dict(reason='no_bound_interval')
    start = parent['receipt_seq']
    sample = settled_checkpoint_successors(body, start, end, U, meter,
                                          limit=min(end - start, 4 * U.LEASE), effects=True)
    word = sample['word']
    meta = dict(source_receipt=start, through_seq=end, first_use=sample['first_use'])
    if (not sample['complete'] or sample['origin'] != parent or not 0 < len(word) <= U.LEASE
            or word[-1]['seq'] != publication['generation_seq']):
        return None, dict(meta, reason='incomplete_interval')

    # Regeneration alone is endogenous work, not independent demand.
    # A closed generation cycle does not prove that it should recur.
    if not any(t['kind'] in ('use','post-build') for t in word):
        return None, dict(meta,reason='no_independent_consumer')

    current, produced = [], []
    for term in word:
        meter.spend(1, 'checkpoint_rebind')
        d, name = term['effect'], term['kind']
        # A build consumes the cut, not the lease's settlement version.
        gap = d['cut' if name == 'post-build' else 'front'] - parent['front']
        if not 0 < gap <= seed['front'] + U.LEASE - front:
            return None, dict(meta, reason='outside_joint_lease')
        target = f"{front + gap}:{name}:{term['seq']}"
        if name == 'post-build':
            shared = d.get('shared_quote')
            if (d.get('carrier') != body.config()[1] or d.get('inert', -1) < parent['front']
                    or (shared is not None) != (d['joint'] and body.share_joint_words and d['carrier'] == 'factored')):
                return None, dict(meta, reason='unsupported_build_domain')
            price, guard = build_cash(d['single_work'], d['joint'], shared, extra=work)
            old = checkpoint_effect(name, price, U, guard=guard)
            price, guard = build_cash(d['single_work'], d['joint'], shared)
            new = checkpoint_effect(name, price, U, guard=guard)
            if alternatives is not None and d['joint']:
                alternatives[target] = (checkpoint_effect(name, d['single_work'] + work, U),
                                        checkpoint_effect(name, d['single_work'], U))
            if (guard, price) != (d['admission_guard'], term['fee']):
                return None, dict(meta, reason='changed_build_tariff')
        else:
            old = checkpoint_effect(name, d['work'] + work, U)
            new = checkpoint_effect(name, d['work'], U)
        current.append((target, old))
        produced.append((target, new))
    meta['consumers'] = [t['kind'] for t in word]
    if support_sink is not None:
        support_sink.update(end=end,publication=publication,sample=sample)
    return CheckpointContinuation(front, end, ((1, tuple(current), tuple(produced)),)), meta


def settled_external_continuation(body,seed,front,work,U,meter,*,bound_support=None):
    """Two actual closed parent intervals, projected without future regeneration.

    Only independently fulfilled external readouts are mandatory in this
    alternative. They must recur in both observed intervals, with the same
    positive frontier gap and a single readout at the later frontier.
    No production is forecast merely because it occurred in the past.
    Use the two observed incremental recovery costs in chronological order;
    both counterfactual words serve identical projected demand. This is
    conditional on recurrence, not a claim of future obligations.
    """
    if seed is None or not seed.get('receipt_seq') or not seed.get('prefix_work'):
        return None,None
    end=seed['receipt_seq']
    increments=[]
    receipts=[]
    for i in range(2):
        if meter.remaining_active<16:
            return None,None
        meter.spend(1,'external_interval_bind')
        if i==0 and bound_support is not None and bound_support.get('end')==end:
            # This exact interval was just bound by the same paid solve.
            # Reuse only this transaction-local, verified receipt word.
            publication=bound_support['publication']
            sample=bound_support['sample']
            parent=publication['parent_product']
            start=parent['receipt_seq']
        else:
            row=body.c.execute("SELECT detail FROM lease WHERE seq=? AND kind='archive'",(end,)).fetchone()
            if row is None:
                return None,None
            publication=json.loads(row[0])
            parent=publication.get('parent_product')
            if not parent or not parent.get('receipt_seq') or parent.get('prefix_work') is None:
                return None,None
            start=parent['receipt_seq']
            bound=min(end-start,4*U.LEASE)
            # The original escrow is shared with the native solve. Never
            # consume the last work units trying to add an optional forecast.
            if bound<1 or meter.remaining_active<2*bound+16:
                return None,None
            sample=settled_checkpoint_successors(body,start,end,U,meter,limit=bound,effects=True)
        gap=publication['front']-parent['front']
        delta=publication.get('prefix_work',-1)-parent['prefix_work']
        uses=[t for t in sample['word'] if t['kind']=='use']
        if (not sample['complete'] or sample['origin']!=parent
                or gap<=0 or delta<=0 or len(uses)!=1
                or uses[0]['version']!=publication['front']
                or uses[0]['effect']['work']!=delta):
            return None,None
        increments.append((gap,delta))
        receipts.append((start,end,uses[0]['seq']))
        end=start
    increments.reverse()
    receipts.reverse()
    if increments[0][0]!=increments[1][0] or front-seed['front']!=increments[0][0]:
        return None,None
    if front+sum(g for g,_ in increments)>seed['front']+U.LEASE:
        return None,None
    old,new=[],[]
    total=0
    for idx,(_,delta) in enumerate(increments):
        meter.spend(1,'external_successor_rebind')
        total+=delta
        target='external_readout:'+str(idx)
        old.append((target,checkpoint_effect('use',work+total,U)))
        new.append((target,checkpoint_effect('use',total,U)))
    return CheckpointContinuation(front,seed['receipt_seq'],((1,tuple(old),tuple(new)),)),dict(
        receipts=[list(r) for r in receipts],increments=[list(x) for x in increments],
        independent_readouts=2,forecast_regenerations=0,conditional=True)


def reachable_projection(plan, alternatives, publication, stock, tail, meter):
    from .future_use import NativeAction, NativeCut, solve_renewal_cut
    # Rebind the same supported demands. No extra payoff for producing an
    # observation. Keep the expensive option at its own guard, alongside
    # ordinary single replay; the executing cut can supply newer evidence.
    def route(word, side):
        replies = ()
        for target, step in reversed(word):
            actions = [NativeAction(target, (step,), replies=replies)]
            if target in alternatives:
                single = alternatives[target][side]
                actions.insert(0, NativeAction(target + ':single', (single,), replies=replies))
            replies = ((1, tuple(actions)),)
        return replies[0][1]

    menu = tuple(NativeAction(key, (publication,) if side else (), replies=tuple(
        (mass, route(pair[side], side)) for mass, *pair in plan.branches))
        for side, key in enumerate(('keep', 'publish')))
    result = solve_renewal_cut(NativeCut(menu, stock, tail), meter=meter)
    q = result['values']
    delta = q['publish'] - q['keep'] if len(q) == 2 else None
    return delta, dict(action=result['action'], values={k: str(v) for k, v in q.items()},
                       support=len(plan.branches), paired_builds=len(alternatives),
                       conditional=True, cash=stock.cash)


def recovered_prefix_work(work, seed, compressed):
    """The recovery already traversed this word; fold its work with the
    authenticated consumed prefix. A resident Jet or legacy input does
    not by itself certify a cold recovery count."""
    if not compressed:
        return None
    if seed is None:
        return work
    prior = seed.get('prefix_work') if isinstance(seed, dict) else None
    return None if prior is None else prior+work


def authentic(body, x, U):
    # New products have the same paid publication witness regardless of
    # whether the preceding recovery also yielded an external readout.
    receipt_seq = x['receipt_seq'] if 'receipt_seq' in x.keys() else None
    if receipt_seq is not None:
        if type(receipt_seq) is not int or receipt_seq <= 0:
            return False
        rows = body.c.execute("""SELECT fee,detail FROM lease WHERE seq=? AND kind='archive'
                              AND version=? AND json_extract(detail,'$.id')=?
                              AND json_extract(detail,'$.product_digest') IS NOT NULL""",
                              (receipt_seq, x['front'], x['origin'])).fetchall()
        if len(rows) != 1:
            return False
    else:
        rows = body.c.execute("""SELECT fee,detail FROM lease WHERE kind='archive'
                              AND version=? AND json_extract(detail,'$.id')=?
                              AND json_extract(detail,'$.product_digest') IS NOT NULL""",
                              (x['front'], x['origin'])).fetchall()
    if rows:
        if len(rows) != 1:
            return False
        fee, d = rows[0]
        d = json.loads(d)
        kind = d.get('generation')
        if (fee != U.ARCHIVE or d.get('front') != x['front']
                or d.get('product_digest') != x['digest'] or kind not in ('use','regen')):
            return False
        generation_seq = d.get('generation_seq')
        if generation_seq is not None or receipt_seq is not None:
            if (type(generation_seq) is not int or generation_seq <= 0
                    or (receipt_seq is not None and generation_seq >= receipt_seq)):
                return False
            paid = body.c.execute("""SELECT fee,detail FROM lease WHERE seq=? AND kind=?
                                 AND version=? AND json_extract(detail,'$.id')=?""",
                                 (generation_seq,kind,x['front'],x['origin'])).fetchall()
        else:
            paid = body.c.execute("""SELECT fee,detail FROM lease WHERE kind=?
                                 AND version=? AND json_extract(detail,'$.id')=?""",
                                 (kind,x['front'],x['origin'])).fetchall()
        if len(paid) != 1:
            return False
        fee, q = paid[0]; q = json.loads(q)
        work = d.get('work')
        if (type(work) is not int or work < 0 or q.get('front') != x['front']
                or q.get('work') != work or q.get('start') != d.get('start')
                or q.get('origin') != d.get('parent')
                or fee != 2*work + (U.READOUT if kind == 'use' else 0)
                or q.get('aborted') or (kind == 'regen' and q.get('burn_reconciled'))):
            return False
        prefix = d.get('prefix_work')
        if prefix != q.get('prefix_work'):
            return False
        if 'prefix_work' in x.keys() and x['prefix_work'] != prefix:
            return False
        if prefix is not None and (type(prefix) is not int or prefix < work
                                   or 'parent_product' not in d):
            return False
        if 'parent_product' in d or 'parent_product' in q:
            if ('parent_product' not in d or 'parent_product' not in q
                    or d['parent_product'] != q['parent_product']):
                return False
            edge = d['parent_product']
            if edge is None:
                if (d.get('start') != 0 or d.get('parent') is not None
                        or (prefix is not None and prefix != work)):
                    return False
            else:
                if (not isinstance(edge, dict) or type(edge.get('front')) is not int
                        or not 0 < edge['front'] <= x['front']
                        or edge['front'] != d.get('start') or edge.get('origin') != d.get('parent')
                        or not isinstance(edge.get('digest'), str)):
                    return False
                parent_seq = edge.get('receipt_seq')
                parent_work = edge.get('prefix_work')
                if prefix is not None and (type(parent_work) is not int
                                           or parent_work < 0
                                           or parent_seq is None
                                           or prefix != parent_work+work):
                    return False
                if parent_seq is not None:
                    if (type(parent_seq) is not int or type(generation_seq) is not int
                            or not 0 < parent_seq < generation_seq):
                        return False
                    prior = body.c.execute(
                        "SELECT fee,detail FROM lease WHERE seq=? AND kind='archive' AND version=?",
                        (parent_seq,edge['front'])).fetchone()
                    if prior is None or prior[0] != U.ARCHIVE:
                        return False
                    binding = json.loads(prior[1])
                    if (binding.get('id') != edge['origin'] or binding.get('front') != edge['front']
                            or binding.get('product_digest') != edge['digest']
                            or binding.get('prefix_work') != parent_work):
                        return False
                # A pre-receipt seed remains explicitly legacy; no exact
                # parent-publication claim is made for that edge.
        # An external readout must still satisfy its own immutable
        # settlement contract. Internal generation has no external obligation.
        provenance = kind == 'regen' or body.c.execute(
            "SELECT 1 FROM obligation WHERE id=? AND status='done' AND front=? AND version=?",
            (x['origin'],x['front'],x['front'])).fetchone() is not None
    else:
        # Historical pre-publication-witness bodies: retain their exact
        # original authentication and migration contract.
        provenance = body.c.execute("""SELECT 1 FROM obligation WHERE id=? AND status='done'
                                      AND front=? AND version=?""",
                                    (x['origin'], x['front'], x['front'])).fetchone() is not None
    return (provenance and U.sha(x['S']+x['J']) == x['digest']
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
            # Preserve exact publication identity when migrating a
            # receipt-era object through the historical physical schema.
            witnesses = body.c.execute(
                """SELECT seq,detail FROM lease WHERE kind='archive' AND version=?
                   AND json_extract(detail,'$.id')=?
                   AND json_extract(detail,'$.product_digest')=?""",
                (old['front'],old['origin'],old['digest'])).fetchall()
            seq = (witnesses[0][0] if len(witnesses)==1
                   and type(json.loads(witnesses[0][1]).get('generation_seq')) is int else None)
            prefix = json.loads(witnesses[0][1]).get('prefix_work') if seq is not None else None
            publish(body, old['front'], old['S'], old['J'], old['origin'], U,
                    receipt_seq=seq, prefix_work=prefix)
        body.c.execute('DROP TABLE archive')
        body.c.commit()
    except BaseException:
        body.c.rollback()
        raise


def recover(body, front, work, start, seed, U):
    """One recovered material, with or without a requested readout."""
    _, S = body.state()
    _, _, J, Q = body.medium()
    if Q.shape[1] == 1:
        state, alpha, actual = body._recover_alpha_from(start, front, seed)
        assert actual == work
        np.testing.assert_allclose(state, S, atol=3e-11, rtol=0)
        full = np.concatenate([alpha, J], axis=1)
    else:
        full, alpha = J, J[:,0:1]
    return S, full, alpha


def condense(body, front, S, alpha, uid, work, start, parent, generation, tail, U, *, generation_seq, parent_edge, prefix_work):
    """A paid publication witness binds the actual product, not its purpose."""
    a, b = U.array(S), U.array(alpha)
    def emit():
        receipt_seq = _charge_receipt(body, 'archive', U.ARCHIVE, dict(id=uid, front=front, birth=U.BIRTH,
                    rent=U.RENT, lease=U.LEASE, bytes=len(a)+len(b),
                    product_digest=U.sha(a+b), generation=generation,
                    work=work, start=start, parent=parent, generation_seq=generation_seq,
                    parent_product=parent_edge, prefix_work=prefix_work))
        publish(body, front, a, b, uid, U, receipt_seq=receipt_seq, prefix_work=prefix_work)
    return body.material.produce(Step('archive',0,Phase(U.ARCHIVE,U.ARCHIVE),0,emit),
        Stock(0,int(body.state()[0]['wallet'])),tail)[0]


def first_use_projection(rows, work, cold, age, lease, archive_fee, meter, *, recovery_paid=False):
    """Exact affine contraction of the existing public first-use tree.

    Both arms share later history/readout and have no intervening birth.
    The three mass classes are sufficient for this consumer, not a new
    posterior or a quotient for all future consumers. A callable cold
    quote is evaluated only when its coefficient can change the answer.
    With no usable seed, the already-bound work is the cold quote.
    """
    if not (work >= 0 and lease >= 0 and archive_fee >= 0
            and (age is None or 0 <= age <= lease)):
        raise ValueError('invalid checkpoint fee projection')
    if not callable(cold) and (cold < work or (age is None and cold != work)):
        raise ValueError('cold binding disagrees with recovery work')
    both = new_only = miss = 0
    for offset, weight in rows:
        meter.spend(1, 'checkpoint_first_use_branch')
        if (offset is not None and (type(offset) is not int or offset < 0)) or type(weight) is not int or weight < 0:
            raise ValueError('invalid public first-use mass')
        if offset is None or offset > lease:
            miss += weight
        elif age is not None and age + offset <= lease:
            both += weight
        else:
            new_only += weight
    mass = both + new_only + miss
    if not mass:
        raise ValueError('empty public first-use law')
    # Same per-value logical tariff, now once per nonempty exact mass class.
    for weight in (both, new_only, miss):
        if weight:
            meter.spend(1, 'checkpoint_first_use_value')
    if age is None or not new_only:
        gap = 0
    else:
        W = cold() if callable(cold) else cold
        if W < work:
            raise ValueError('cold binding disagrees with recovery work')
        gap = W-work
    # A real settled readout has already paid recovery in both alternatives.
    # Compare only incremental production, never charge that sunk cost twice.
    return F(2*gap*new_only-2*work*miss, mass)-archive_fee + (2*work if recovery_paid else 0)


def observed_first_use(front, recent_fronts, lease, meter):
    """Empirical residual time to the next fulfilled external readout.

    Input is a descending sequence of settled obligation frontiers, not
    regeneration receipts or a future schedule. Condition completed gaps on
    survival to the current age (inclusive: another use at this frontier is
    possible). The still-open gap is censoring, not an observed non-use.
    This is a fulfilled-use estimate under historical policy, not latent
    demand, a calibrated posterior, or a proof of future solvency.
    """
    if not recent_fronts:
        return (), dict(support=0, completed_gaps=0, elapsed=None)
    if recent_fronts[0] > front or recent_fronts[0] < 0:
        raise ValueError('invalid latest settled frontier')
    elapsed = front-recent_fronts[0]
    mass = {}
    for newer, older in zip(recent_fronts, recent_fronts[1:]):
        meter.spend(1, 'checkpoint_use_gap')
        if not 0 <= older <= newer:
            raise ValueError('unordered settled frontiers')
        gap = newer-older
        if gap < elapsed:
            continue
        offset = gap-elapsed
        key = offset if offset <= lease else None
        mass[key] = mass.get(key, 0)+1
    rows = tuple(sorted(mass.items(), key=lambda x: (x[0] is None, x[0] or 0)))
    return rows, dict(support=sum(mass.values()),
                      completed_gaps=len(recent_fronts)-1, elapsed=elapsed)


def paid_first_use(body, front, work, start, seed, prefix, first_use, entry, U, info, *, recovery_paid=False, uid=None, tail=None):
    """One existing paid first-use comparison shared by explicit regeneration
    and a real fulfilled readout. The caller owns settlement and recovery.
    An unavailable forecast is not a fabricated zero-value observation.
    """
    from_history = first_use == 'history'
    wallet=int(body.state()[0]['wallet'])
    fee=2*work
    from .strict_budget_partition import WORK_UNITS_PER_CASH
    from .future_use import MAX_EMPIRICAL_SAMPLES
    # Pay for the cold quote (at most front historical row positions)
    # and the two existing conditional-tree passes. These are logical
    # tariff units, not physical SQL or matrix-work measurements.
    unit = WORK_UNITS_PER_CASH
    age = front-start if seed is not None and start > 0 else None
    cold_units = 1 if prefix is not None else front
    settled = first_use == 'settled'
    joint = isinstance(first_use, CheckpointContinuation)
    native = settled and getattr(body, 'renewal', False)
    if settled:
        # One interval lookup, bounded scan + verification, one rebind and
        # at most two bindings and two pulls per effect, one branch.
        units = 6 + 2 * (4 * U.LEASE) + 5 * U.LEASE
    elif joint:
        receipt = seed['receipt_seq'] if seed is not None else None
        if (first_use.front, first_use.parent_receipt) != (front, receipt):
            raise ValueError('stale public checkpoint continuation')
        if not 0 < len(first_use.branches) <= MAX_EMPIRICAL_SAMPLES:
            raise ValueError('public checkpoint continuation exceeds branch cap')
        # Only quote the offered words. Each effect can require one binding
        # and one new pull; repeated effects need only the binding.
        sizes = [(len(current), len(produced)) for _, current, produced in first_use.branches]
        if any(max(pair) > U.LEASE for pair in sizes):
            raise ValueError('public checkpoint continuation exceeds word cap')
        units = sum(1 + 2 * (current + produced) for current, produced in sizes)
    elif from_history and age is None and not recovery_paid:
        # The known cold binding makes every possible first-use
        # law nonprofitable. Do not buy a demand estimate.
        units = 1
    elif from_history:
        # Reuse the existing empirical sample cap; gaps require one
        # more endpoint. A bounded logical scan is not a SQL FLOP bound.
        sample_cap = MAX_EMPIRICAL_SAMPLES
        units = cold_units + (sample_cap+1) + 3*sample_cap
    else:
        units = cold_units + 2*len(first_use)
    escrow = (units + unit - 1)//unit
    quote_need = Step('checkpoint_first_use',0,Phase(escrow,escrow),0,
                      lambda:None).pull(entry)
    info['need'] = quote_need.cash
    if not Stock(0,wallet).covers(quote_need):
        return 'budget', info

    quote_detail = dict(front=front,phase='first_use_quote',cold_quote_used=False)
    if recovery_paid:
        quote_detail.update(recovery_paid=True,id=uid)
    def compare_first_use(meter):
        if joint or settled:
            plan = first_use
            if settled:
                alternatives = {} if native else None
                bound_support={} if native else None
                plan, evidence = settled_continuation(body, seed, front, work, U, meter,
                                                      alternatives=alternatives,support_sink=bound_support)
                quote_detail['settled_word'] = evidence
                if plan is None:
                    return None, evidence
            debit = U.ARCHIVE if recovery_paid else fee + U.ARCHIVE
            publication = Step('publish_checkpoint', 0, Phase(debit, debit), 0, NO_EMIT)
            if native:
                # Prefer independent observed demand to an extrapolated
                # generation cycle where there is enough repeated evidence.
                # The existing one-interval word remains a conditional
                # workload forecast, not a global economic certificate.
                external,independent=settled_external_continuation(body,seed,front,work,U,meter,
                                                                      bound_support=bound_support)
                if external is not None:
                    plan,alternatives=external,{}
                    quote_detail['independent_word']=independent
                value, meta = reachable_projection(plan, alternatives, publication,
                                                   Stock(0, wallet - escrow), tail, meter)
                if independent is not None:
                    meta['independent_word']=independent
                quote_detail['native_menu'] = meta
                return value, meta
            value, meta = joint_continuation_projection(plan, tail, publication, meter, U.LEASE)
            quote_detail['joint_continuation'] = dict(meta, parent_receipt=plan.parent_receipt)
            return value, meta
        rows = first_use
        meta = {}
        if from_history and age is None and not recovery_paid:
            meter.spend(1, 'checkpoint_first_use_value')
            # This is an upper bound, not an inferred probability
            # or an exact net value. No history sample was read.
            meta = dict(reason='cold_seed_no_fee_gain',
                        gross_first_use_upper=str(-U.ARCHIVE))
            quote_detail['first_use_evidence'] = meta
            return None, meta
        if from_history:
            meter.spend(sample_cap+1, 'checkpoint_use_history')
            recent = tuple(r[0] for r in body.c.execute(
                "SELECT front FROM obligation WHERE status='done' AND version=front "
                "AND front<=? ORDER BY front DESC, rowid DESC LIMIT ?",
                (front,sample_cap+1)))
            rows, meta = observed_first_use(front,recent,U.LEASE,meter)
            # JSON-native evidence, so receipt equality survives
            # serialization and the same quote can be audited on skip.
            meta['rows'] = [list(row) for row in rows]
            quote_detail['first_use_evidence'] = meta
            if not rows:
                return None, meta
        def cold_quote():
            if prefix is not None:
                # Consume the already authenticated production, not a
                # second scan of immutable historical packet lengths.
                meter.spend(1, 'checkpoint_prefix_work')
                quote_detail['prefix_work_used'] = True
                return prefix
            meter.spend(front, 'checkpoint_first_use_cold_quote')
            cold, _, _ = body.plan_use(dict(front=front), cut=True)
            quote_detail['cold_quote_used'] = True
            return cold
        value = first_use_projection(rows,work,cold_quote,age,U.LEASE,U.ARCHIVE,meter,
                                     recovery_paid=recovery_paid)
        quote_detail['gross_first_use_value'] = str(value)
        return value, meta

    ok_quote, quote, _, quote_fee = body.material.produce_metered_irreversible(
        'checkpoint_first_use','regen',0,0,0,wallet,entry,
        escrow,unit,body.charge,compare_first_use,
        detail=quote_detail)
    if not ok_quote:
        info.update(reason='comparison_exhausted', planning_fee=quote_fee, paid_now=quote_fee)
        return 'unsupported', info
    value, forecast = quote
    info.update(planning_fee=quote_fee,
                first_use_net=None if value is None else str(value-quote_fee),
                total_fee_if_produced=(0 if recovery_paid else fee)+U.ARCHIVE+quote_fee,
                paid_now=quote_fee)
    if from_history:
        info['first_use_evidence'] = forecast
    if settled:
        info['settled_word'] = quote_detail['settled_word']
        if 'native_menu' in quote_detail:
            info['native_menu'] = forecast
            if forecast['action'] is None:
                info['reason'] = 'no_funded_continuation'
                return 'unsupported', info
            return ('done' if forecast['action'] == 'publish' and (value is None or value > quote_fee)
                    else 'skip'), info
        if value is None:
            info['reason'] = forecast['reason']
            return 'unsupported', info
    if joint or settled:
        available = wallet - quote_fee
        keep_funded = available >= forecast['keep_need']
        publish_funded = available >= forecast['publish_need']
        info['joint_continuation'] = dict(
            forecast, keep_funded=keep_funded, publish_funded=publish_funded
        )
        if not publish_funded:
            info['reason'] = 'joint_tail_unfunded'
            return 'skip', info
        if not keep_funded:
            info['reason'] = 'joint_tail_requires_publication'
            return 'done', info
    if value is None:
        reason = forecast.get('reason', 'no_completed_gap_support')
        info['reason'] = reason
        if reason == 'no_completed_gap_support':
            return 'unsupported', info
        return 'skip',info
    if value <= quote_fee:
        return 'skip',info

    return 'done', info


def validate_first_use(value):
    if (value not in ('history', 'settled') and not isinstance(value, CheckpointContinuation)
            and not (isinstance(value, (list, tuple)) and value)):
        raise ValueError('expected a public first-use law, history or settled')


def regenerate(body, keep, cut, U, *, first_use=None):
    """Explicit paid generation at a sealed cut; no fabricated obligation.

    Without first_use, retain the explicit production contract. An optional
    public first-use law selects production only for strictly positive net
    fee saving on its declared one-use contract, including paid comparison.
    first_use='history' uses a bounded empirical estimate from existing
    settled external obligations. No forecast state or schedule is stored.
    Neither input is a guarantee of future solvency.
    Full admission before any recovery; old checkpoint survives refusal.
    The inherited tariff is 2*work, plus the same publication fee.
    """
    P = U.P
    if type(keep) is not int or keep < 0:
        raise ValueError('invalid retained cash')
    if first_use is not None:
        validate_first_use(first_use)
    body.reconcile_unsettled_burns()
    body.material.clear_pending_burns()
    body.c.execute('BEGIN IMMEDIATE')
    try:
        front=int(body.state()[0]['version'])
        if (not body.sealed() or body.future() is not None
                or body.c.execute("SELECT 1 FROM obligation WHERE status='pending'").fetchone()):
            raise ValueError('requires sealed uncommitted-free cut')
        if body.policy()!='checkpoint' or body.medium()[3].shape[1]!=1:
            raise ValueError('regeneration requires compressed checkpoint policy')
        old=raw(body,U)
        if old is not None and old['front']==front and authentic(body,old,U):
            body.c.commit()
            return 'unchanged',dict(front=front,origin=old['origin'])
        work,start,parent,seed=body._bind_use(dict(front=front),cut)
        fee=2*work
        if not work:
            body.c.commit()
            return 'unchanged',dict(front=front)
        uid='regen:'+str(front)
        if body.c.execute('SELECT 1 FROM obligation WHERE id=?',(uid,)).fetchone():
            raise ValueError('regeneration identity collides with external obligation')
        tail=Stock(0,P.SAFE+keep)
        publication=Step('archive',0,Phase(U.ARCHIVE,U.ARCHIVE),0,lambda:None)
        entry=checkpoint_effect('regen',work,U).pull(tail)
        wallet=int(body.state()[0]['wallet'])
        edge = parent_product(seed)
        prefix = recovered_prefix_work(work, seed, True)
        info=dict(id=uid,front=front,work=work,start=start,origin=parent,fee=fee+U.ARCHIVE,need=entry.cash,
                  parent_product=edge,prefix_work=prefix)
        if not Stock(0,wallet).covers(entry):
            body.c.rollback()
            return 'budget',info
        if first_use is not None:
            decision,info=paid_first_use(body,front,work,start,seed,prefix,first_use,entry,U,info,tail=tail)
            if decision=='budget':
                body.c.rollback()
                return decision,info
            if decision in ('skip', 'unsupported'):
                body.c.commit()
                body.material.mark_committed_burns()
                return 'skip',info
            wallet=int(body.state()[0]['wallet'])
            assert Stock(0,wallet).covers(entry)
        # The fixed inherited recovery tariff is preauthorized. Conservatively
        # burn its full logical charge before recovery, including crash cases.
        # Not a per-matrix-product or physical energy measurement.
        def emit(meter):
            meter.spend(fee,'checkpoint_recovery_tariff')
            return recover(body,front,work,start,seed,U)
        receipts = []
        def charge(kind, amount, detail):
            receipts.append(_charge_receipt(body, kind, amount, detail))
        ok, product, _, debit=body.material.produce_metered_irreversible(
            'checkpoint_recovery','regen',0,0,0,wallet,publication.pull(tail),
            fee,1,charge,emit,detail=info)
        assert ok and debit==fee and product is not None
        S,_,alpha=product
        assert len(receipts) == 1
        assert condense(body,front,S,alpha,uid,work,start,parent,'regen',tail,U,
                        generation_seq=receipts[0], parent_edge=edge, prefix_work=prefix)
        assert body.archive_row(front)['origin']==uid
        body.c.commit()
        body.material.mark_committed_burns()
        if first_use is not None:
            info['paid_now'] = info['total_fee_if_produced']
        return 'done',info
    except BaseException:
        body.c.rollback()
        body.material.clear_pending_burns()
        body.reconcile_unsettled_burns()
        raise


def fulfill(body, uid, keep, crash, cut, U, *, first_use=None):
    """Same paid readout, optionally applying the existing first-use law
    to the already generated result; only the publication is optional.
    The original explicit checkpoint contract remains the default.
    """
    P = U.P
    if first_use is not None:
        validate_first_use(first_use)
        body.reconcile_unsettled_burns()
        body.material.clear_pending_burns()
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
        policy = body.policy()
        if (first_use == 'settled' or isinstance(first_use, CheckpointContinuation)) and (
                policy != 'checkpoint' or cut or Q.shape[1] != 1):
            raise ValueError('joint continuation requires compressed checkpoint policy')
        work, start, origin, seed = body._bind_use(req, cut)
        fee = 2*work + U.READOUT
        tail = Stock(0, U.SAFE+keep)
        edge = parent_product(seed)
        prefix = recovered_prefix_work(work, seed, Q.shape[1]==1)
        def generate():
            generation_seq = _charge_receipt(body, 'use', fee, dict(id=uid, front=req['front'], start=start, origin=origin, work=work, readout=U.READOUT,
                                                                      parent_product=edge,prefix_work=prefix))
            _, full, alpha = recover(body, req['front'], work, start, seed, U)
            p = P.predict(S, req['source'], req['prev'])
            d = P.dlogit(full, req['source'], req['prev'])
            return dict(id=uid, source=req['source'], prev=req['prev'], version=req['version'], prob=p.tolist(), dlogit=d.tolist()), alpha, generation_seq
        read = checkpoint_effect('use', work, U, emit=generate)
        ok, product = body.material.produce(read, Stock(0, r['wallet']), tail)
        if not ok:
            body.c.rollback()
            return 'budget', None
        reply, alpha, generation_seq = product
        body.c.execute("UPDATE obligation SET status='done',reply=? WHERE id=?", (U.pack(reply), uid))
        prev = body.c.execute("SELECT MAX(front) FROM obligation WHERE status='done' AND id!=?", (uid,)).fetchone()[0]
        eligible = policy in ('checkpoint','cut') or (policy=='adaptive' and prev is not None and 0<req['front']-prev<=U.LEASE and 2*work>U.ARCHIVE)
        if eligible and first_use is not None and policy=='checkpoint' and not cut and Q.shape[1]==1:
            if seed is not None and start==req['front']:
                # The current authentic product already covers this cut.
                eligible=False
            else:
                publication=Step('archive',0,Phase(U.ARCHIVE,U.ARCHIVE),0,lambda:None)
                entry=publication.pull(tail)
                info=dict(front=req['front'],work=work,start=start,origin=origin)
                decision,info=paid_first_use(body,req['front'],work,start,seed,prefix,
                    first_use,entry,U,info,recovery_paid=True,uid=uid,tail=tail)
                # The readout has already generated a valid checkpoint seed.
                # An unsupported projection cannot retire that existing option.
                # Condense still authorizes publication against the original tail.
                eligible=decision in ('done', 'unsupported')
        if eligible:
            condense(body, req['front'], S, alpha, uid, work, start, origin, 'use', tail, U,
                     generation_seq=generation_seq, parent_edge=edge, prefix_work=prefix)
        U.die('use-before', crash)
        body.c.commit()
        if first_use is not None:
            body.material.mark_committed_burns()
        U.die('use-after', crash)
        return 'done', reply
    except BaseException:
        body.c.rollback()
        if first_use is not None:
            body.material.clear_pending_burns()
            body.reconcile_unsettled_burns()
        raise
