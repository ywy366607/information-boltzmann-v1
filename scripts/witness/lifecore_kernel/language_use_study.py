"""Stage 2.3 design audit on already heard utterances. No model or live port.

An external, append-only FTS5 index is allowed to see book spans strictly
before an inquiry. An inquiry sends quoted contiguous phrases, alone or in conjunction.
The evaluator alone sees historical reply-to edges. No simulated Mother.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from ..v_gob.condition_discovery import least
from .strict_budget_partition import ComputeMeter
from .unified_material import Material, Organization
from ..v_gob.production import Step
from ..v_gob.requirements import Phase, Stock

MODEL = 'append-only/ascii-phrase/first-visible-v1'
KIND = 'continuation'


def words(text):
    return tuple(re.findall(r'[a-z0-9]+', text.lower()))


@dataclass(frozen=True)
class Turn:
    seq: int
    event: str
    source: str
    tokens: tuple[str, ...]


def heard(store):
    # Do not stitch across a cut. A repeated span has no new evidence rights.
    events = store['events']
    seen = set()
    order = -1
    for c in store['consumptions']:
        k = c['event_id']
        if k not in events or c['observer_id'] != 'mengli':
            continue
        a, b = c['payload_start'], c['payload_end']
        if (k, a, b) in seen or c['first_exposure_or_revisit'] != 'first_exposure':
            continue
        seen.add((k, a, b))
        e = events[k]
        data = bytes.fromhex(e['payload_hex'])
        if hashlib.sha256(data).hexdigest() != e['payload_hash'] or not 0 <= a <= b <= len(data):
            raise ValueError('invalid origin')
        seq = c['body_sequence']
        if seq < order:
            raise ValueError('out of order')
        order = seq
        if e['producer_id'] in ('mother', 'book'):
            yield Turn(seq, k, e['producer_id'], words(data[a:b].decode(errors='replace')))


def index():
    db = sqlite3.connect(':memory:')
    db.execute("CREATE VIRTUAL TABLE pages USING fts5(page UNINDEXED, content, tokenize='ascii')")
    return db


def call(db, forms):
    if not forms or not all(re.fullmatch(r'[a-z0-9]+(?: [a-z0-9]+)*', f) for f in forms):
        raise ValueError('invalid phrase')
    # A page may have several consumed spans. No single phrase crosses a
    # gap, but distinct phrases can be witnessed in different spans.
    query = 'SELECT DISTINCT page FROM pages WHERE pages MATCH ?'
    sql = ' INTERSECT '.join(query for _ in forms) + ' ORDER BY page'
    return tuple(r[0] for r in db.execute(sql, ['"' + f + '"' for f in forms]))


def separate(target, base, candidates, counts):
    """Use the inherited *joint* refutation algorithm over public replies.

    base is a previously executed expression's current denotation. Each
    competitor is an objection that at least one added term must remove.
    Return None on a genuine obstruction, never use the hidden parent.
    """
    if target not in base:
        raise ValueError('lost target')
    candidates = {f: hits for f, hits in candidates.items() if target in hits}
    forms = tuple(candidates)
    if len(forms) > 12:
        raise ValueError('beyond the declared bounded method')
    clashes = set()
    for page in sorted(set(base) - {target}):
        counts['checks'] += len(forms)
        diff = tuple(i for i, f in enumerate(forms) if page not in candidates[f])
        if not diff:
            return None
        clashes.add(diff)
    if not clashes:
        return ()
    counts['solve'] += 1
    return tuple(forms[i] for i in least(clashes))


def propose(offers, counts):
    """A public hypothesis and its executable distinguishing program.

    Votes are only a diagnostic proposal order. Never read incoming links.
    Only multiply-matching phrases participate, so no leaf alone can win.
    """
    votes = Counter()
    for form, hits in offers.items():
        if len(hits) > 1:
            votes.update(hits)
    top = votes.most_common(2)
    if not top or (len(top) == 2 and top[0][1] == top[1][1]):
        return None
    target = top[0][0]
    counts['unique_plurality'] += 1
    candidates = sorted((len(h), f) for f, h in offers.items() if len(h)>1 and target in h)
    bank = {f: offers[f] for _, f in candidates[:12]}
    return target, bank


def compound(db, offers, live, counts):
    proposal = propose(offers, counts)
    if not proposal:
        return None
    target, bank = proposal
    recipe = separate(target, live, bank, counts)
    if not recipe:
        return None
    assert len(recipe) >= 2
    counts['compound_contacts'] += 1
    if call(db, recipe) != (target,):
        raise AssertionError('effect differs from actual joint retrieval')
    spares = tuple(f for f in bank if f not in recipe)
    return target, recipe, spares, bank


def specialize(target, bank, fixed, counts):
    """Partially apply the same separating problem to the surviving rivals."""
    if not fixed:
        raise ValueError('partial application needs an anchor')
    base = set.intersection(*(bank[f] for f in fixed))
    extra = separate(target, base, {f:h for f,h in bank.items() if f not in fixed}, counts)
    if extra is None:
        return None
    # An old anchor may have become redundant with the new arguments.
    solution = fixed + extra
    for f in fixed:
        tail = tuple(t for t in solution if t != f)
        counts['prune_tests'] += 1
        if tail and set.intersection(*(bank[t] for t in tail)) == {target}:
            solution = tail
    return solution


def grow(db, material, seq, event, target, bank, live, mode, counts, capacity, decisions):
    """Pass actual successful queries to the next formation cut as methods.

    An open conjunction accepts a bank of today's phrase programs and
    returns a new query. Its children are its irredundant proper contexts.
    """
    options = []
    if mode in ('recursive', 'one'):
        for o in material.rows(KIND):
            counts['method_screen'] += 1
            fixed = tuple(o.payload['fixed'])
            if (o.origin[1] >= seq or o.origin[0] == event or
                    not set(fixed).issubset(bank)):
                continue
            support = set.intersection(*(bank[f] for f in fixed))
            if len(support) > 1 and target in support:
                options.append((len(support), fixed, o.key, o))
    source = None
    if mode == 'fresh':
        fixed = (next(iter(bank)),)
        recipe = specialize(target, bank, fixed, counts)
    elif options:
        _, fixed, _, source = min(options)
        recipe = specialize(target, bank, fixed, counts)
    else:
        recipe = separate(target, live, bank, counts)
        counts['cold_calls'] += 1
    if recipe is None:
        counts['unresolved'] += 1
        return
    if not recipe or call(db, recipe) != (target,):
        raise AssertionError('new expression did not discharge the same obligation')
    # Withholding the method is evaluated after choosing and executing.
    # The independent comparison never supplies a candidate or a label.
    comparison = Counter()
    cold = separate(target, live, bank, comparison)
    counts['cold_comparison_checks'] += comparison['checks']
    if not cold:
        raise AssertionError('inconsistent public constraints')
    if source:
        counts['uses'] += 1
        counts['descendant_changed'] += source.payload['level'] > 1 and set(recipe) != set(cold)
        counts['anchor_survives'] += set(fixed).issubset(recipe)
        counts['descendant_uses'] += source.payload['level'] > 1
        counts['different_page'] += target != source.payload['target']
        counts['changed_vs_withhold'] += set(recipe) != set(cold)
        counts['changed_vs_parent'] += set(recipe) != set(source.payload['recipe'])
    decisions[seq, event] = (target, tuple(sorted(recipe)), source.key if source else None)
    counts['executed'] += 1
    counts['terms'] += len(recipe)
    level = 1 + (source.payload['level'] if source else 0)
    if mode == 'fresh' or (mode == 'one' and source):
        return
    for missing in recipe:
        fixed = tuple(sorted(set(recipe) - {missing}))
        counts['open_tests'] += 1
        if len(set.intersection(*(bank[f] for f in fixed))) < 2:
            raise AssertionError('a redundant clause cannot justify an open position')
        key = 'open:' + '&'.join(fixed)
        if material.rows(KIND, key=key):
            continue
        payload = dict(fixed=fixed, recipe=recipe, level=level, target=target,
                       parent=source.key if source else None)
        obj = Organization(KIND, key, MODEL, {}, 0, 0, payload, [event,seq], seq)
        step = Step('open', 0, Phase(1, 1), 0,
                    lambda: material.apply_word(KIND, material.word(KIND,products=(obj,)),capacity))
        free = capacity - counts['stored']
        ok, made = material.produce(step, Stock(0, free))
        if ok and made:
            counts['stored'] += 1
            counts['max_level'] = max(counts['max_level'], level)
            counts['stored_bytes'] += len(obj.content().encode())
        else:
            counts['full'] += 1


def method_audit(turns, rows, mode, capacity=1024):
    """Matched at fixed public query receipts. No historical labels here."""
    db = index()
    db.row_factory = sqlite3.Row
    material = Material(db)
    groups, results = defaultdict(list), defaultdict(dict)
    for t in turns:
        groups[t.seq].append(t)
    for r in rows:
        results[r['seq'], r['event']][r['phrase']] = set(r['hits'])
    live, counts, trace, decisions = set(), Counter(), [], {}
    for seq, group in groups.items():
        with db:
            db.execute('BEGIN')
            for k in sorted({t.event for t in group if t.source=='mother'}):
                proposal = propose(results[seq, k], counts)
                if proposal:
                    grow(db, material, seq, k, *proposal, live, mode, counts, capacity, decisions)
            for t in group:
                if t.source == 'book':
                    live.add(t.event)
                    db.execute('INSERT INTO pages VALUES (?,?)', (t.event, ' '.join(t.tokens)))
    history = {o.key:o for o in material.rows(KIND)}
    if history:
        o = max(history.values(), key=lambda x:x.payload['level'])
        while o is not None:
            trace.append(dict(key=o.key, event=o.origin, **o.payload))
            o = history.get(o.payload['parent'])
    db.close()
    return dict(counts=counts, first_deepest_chain=trace[::-1]), decisions


def resume(db, target, recipe, spares, counts):
    """Reopen the *old* recipe after the library grew, without the parent label."""
    counts['recheck'] += 1
    hits = call(db, recipe)
    if hits == (target,):
        return recipe
    counts['refuted'] += 1
    candidates = {}
    for f in spares:
        counts['reopened_contacts'] += 1
        candidates[f] = set(call(db, (f,)))
    more = separate(target, hits, candidates, counts)
    if more is None:
        counts['unresolved'] += 1
        return None
    revised = recipe + more
    counts['reopened_contacts'] += 1
    if call(db, revised) != (target,):
        raise AssertionError('repair failed')
    counts['repaired'] += 1
    return revised


def joint_audit(turns, rows, cut, targets):
    """Only use past book spans. The archive comparison is a post-hoc readout."""
    db = index()
    events = defaultdict(list)
    for t in turns:
        events[t.seq].append(t)
    results = defaultdict(dict)
    for r in rows:
        results[r['seq'], r['event']][r['phrase']] = set(r['hits'])
    live = set()
    born = []
    stages = {'early':Counter(), 'later':Counter()}
    for seq, group in events.items():
        counts = stages['early' if seq <= cut else 'later']
        for k in sorted({t.event for t in group if t.source=='mother'}):
            counts['spans'] += 1
            made = compound(db, results[seq,k], live, counts)
            if made:
                target, recipe, spares, _ = made
                born.append((seq, k, target, recipe, spares))
                counts['generated'] += 1
                counts['terms'] += len(recipe)
        for t in group:
            if t.source == 'book':
                live.add(t.event)
                db.execute('INSERT INTO pages VALUES (?,?)', (t.event, ' '.join(t.tokens)))
    revisit = Counter()
    examples = {}
    for seq, k, target, recipe, spares in born:
        revised = resume(db, target, recipe, spares, revisit)
        counts = stages['early' if seq <= cut else 'later']
        # Below this point the historical parent can no longer change any action.
        if targets[seq,k]:
            counts['linked_generated'] += 1
            counts['agreement'] += target in targets[seq,k]
        tag = ('unresolved' if revised is None else 'repaired' if revised != recipe else
               'agrees' if target in targets[seq,k] else 'other_link' if targets[seq,k] else None)
        if tag is not None:
            examples.setdefault(tag, dict(event=k, seq=seq, page=target, recipe=recipe,
                                          revised=revised, linked=sorted(targets[seq,k])))
    db.close()
    return dict(**stages, revisit=revisit, first_examples=examples)


def evidence(db, key):
    rows = list(Material(db).rows(KIND, key=key))
    if not rows:
        return None
    o, = rows
    if o.model != MODEL or o.payload['left'] != key or len(set(o.payload['pages'])) != 2:
        raise ValueError('invalid certificate')
    return o


def publish(m, key, pages, turn, origin, parents, meter, capacity):
    """Construct an executable left context from a paid refutation.

    New arguments can yield further residuals after an actual intervention. No lookup
    result for the extended phrase is exported by a successful application.
    """
    if len(set(pages)) < 2:
        raise ValueError('a second distinct witness is required')
    meter.spend(1, 'bind')
    if evidence(m.c, key):
        return
    o = Organization(KIND, key, MODEL, {}, 0, 0,
                     dict(left=key, pages=pages[:2], origin=origin, parents=[p.key for p in parents],
                          depth=1 + max((p.payload['depth'] for p in parents), default=0)),
                     [turn.event, turn.seq], turn.seq)
    step = Step('publish', 0, Phase(1, 1), 0,
                lambda: m.apply_word(KIND, m.word(KIND, products=(o,)), capacity))
    meter.spend(1, 'attempt')
    meter.spend(len(o.content().encode()), 'attempted_bytes')
    if meter.by_op['stored'] >= capacity:
        meter.spend(1, 'full')
        return
    ok, made = m.produce(step, Stock(0, capacity - meter.by_op['stored']))
    if ok and made:
        meter.spend(1, 'stored')


def extend(op, fragment):
    return op.payload['left'] + ' ' + fragment


def derive(m, phrase, pages, turn, parents, mode, meter, capacity):
    if mode == 'cold' or len(pages) < 2 or (mode == 'first' and parents):
        return
    publish(m, phrase, pages, turn, 'direct', parents, meter, capacity)
    if mode == 'both':
        meter.spend(1, 'derive_read')
        # Each factor of a phrase with two hits has the very same witnesses.
        # All prefixes were already ambiguous. Derive the other factors too.
        tokens = phrase.split()
        proof = evidence(m.c, phrase)
        if proof:
            for start in range(1, len(tokens)):
                for end in range(start + 1, len(tokens) + 1):
                    publish(m, ' '.join(tokens[start:end]), pages, turn, 'factor',
                            (proof,), meter, capacity)


def choose(m, tokens, start, meter, mode):
    """Propose at one public cut. New receipts only affect subsequent cuts."""
    phrase = tokens[start]
    used = []
    if mode == 'cold':
        return phrase, used
    at = start + 1
    while at < len(tokens):
        meter.spend(1, 'guard')
        op = evidence(m.c, phrase)
        if not op:
            break
        used.append(op)
        phrase = extend(op, tokens[at])
        at += 1
    return phrase, used

def independent_scan(db, turn, i):
    """Cold evaluator, not called by proposal or learning."""
    for end in range(i + 1, len(turn.tokens) + 1):
        result = call(db, (' '.join(turn.tokens[i:end]),))
        if len(result) < 2:
            return end - i, result
    return end - i, result


def run(turns, mode, capacity=1024, frozen_after=None):
    pages = index()
    db = sqlite3.connect(':memory:')
    db.row_factory = sqlite3.Row
    m = Material(db)
    meter = ComputeMeter(10**9)  # Work census, not an assumed hardware price.
    out = []
    seen = set()
    event_order = defaultdict(list)
    for turn in turns:
        event_order[turn.seq].append(turn)
    for seq, group in event_order.items():
        todo = []
        for t in group:
            if t.source != 'mother':
                continue
            prior = set(seen)
            for i in range(len(t.tokens)):
                form, parents = choose(m, t.tokens, i, meter, mode)
                meter.spend(1, 'contact')
                meter.spend(len(form), 'sent_bytes')
                hits = call(pages, (form,))
                meter.spend(len(hits), 'returned_ids')
                width = 1 + len(parents)
                # Simultaneous probes cannot give one another evidence.
                todo.append((form, hits, t, parents))
                depth = max((p.payload['depth'] for p in parents), default=0)
                out.append(dict(event=t.event, seq=seq, at=i, phrase=form, hits=hits,
                                width=width, depth=depth, unseen=form not in prior,
                                inferred=any(p.payload['origin']=='factor' for p in parents),
                                origins=tuple((p.key, p.origin[0]) for p in parents)))
        with db:
            db.execute('BEGIN')
            for form, hits, t, parents in todo:
                seen.add(form)
                if frozen_after is None or seq <= frozen_after:
                    derive(m, form, hits, t, parents, mode, meter, capacity)
        meter.spend(meter.by_op['stored'], 'slot_ticks')
        for t in group:
            if t.source == 'book':
                pages.execute('INSERT INTO pages VALUES (?,?)', (t.event, ' '.join(t.tokens)))
    records = m.rows(KIND)
    db.close()
    pages.close()
    return out, dict(meter.by_op), {o.key:o for o in records}


def oracle(turns):
    db = index()
    event_order = defaultdict(list)
    for t in turns:
        event_order[t.seq].append(t)
    ref = []
    for group in event_order.values():
        for t in group:
            if t.source == 'mother':
                for i in range(len(t.tokens)):
                    ref.append((t.event, t.seq, i, *independent_scan(db, t, i)))
        for t in group:
            if t.source == 'book':
                db.execute('INSERT INTO pages VALUES (?,?)', (t.event, ' '.join(t.tokens)))
    db.close()
    return ref


def summarize(rows, ref, targets, cut):
    counts = Counter()
    by_event = defaultdict(Counter)
    for row, (k, seq, i, length, expected) in zip(rows, ref, strict=True):
        assert (row['event'], row['seq'], row['at']) == (k, seq, i)
        width, hits = row['width'], row['hits']
        assert width <= length and (width == length or len(hits) >= 2)
        if width == length:
            assert hits == expected
        if seq <= cut:
            continue
        counts['positions'] += 1
        counts['remaining_cold_calls'] += length - width
        counts['longer'] += width > 1
        counts['new_form'] += int(width > 1 and row['unseen'])
        counts['factor_used'] += row['inferred']
        counts['uses_descendant'] += row['depth'] > 1
        counts['no_hit'] += not hits
        counts['ambiguous'] += len(hits) >= 2
        counts['unique'] += len(hits) == 1
        by_event[k]['heard'] += 1
        if targets[seq,k]:
            by_event[k]['linked'] = 1
            if len(hits) == 1:
                correct = hits[0] in targets[seq,k]
                counts['linked_unique'] += 1
                counts['agrees'] += correct
                by_event[k]['success'] += correct
                by_event[k]['miss'] += not correct
                if width > 1:
                    counts['longer_agrees'] += correct
                    counts['longer_misses'] += not correct
                    counts['descendant_agrees'] += correct and row['depth'] > 1
    counts['events'] = len(by_event)
    counts['linked_events'] = sum(c['linked'] for c in by_event.values())
    counts['events_with_agreement'] = sum(c['success'] > 0 for c in by_event.values())
    return dict(counts)


def effect_audit(turns, rows, cut):
    """Compare public actions via the operators they induce on live support.

    For this read-only instrument the operator is intersection, so its action
    on the whole domain determines its action on every restricted domain.
    No text enters that operator after a contact. No target labels here.
    """
    db = index()
    before = {r['phrase'] for r in rows if r['seq'] <= cut}
    for t in turns:
        if t.source == 'book' and t.seq <= cut:
            db.execute('INSERT INTO pages VALUES (?,?)', (t.event, ' '.join(t.tokens)))
    classes = defaultdict(list)
    counts = Counter()
    for f in sorted(before):
        hits = call(db, (f,))
        counts['original_contacts'] += 1
        if hits:
            classes[hits].append(f)
            counts['nonempty'] += 1
    counts['operators'] = len(classes)
    for t in turns:
        if t.source == 'book' and t.seq > cut:
            db.execute('INSERT INTO pages VALUES (?,?)', (t.event, ' '.join(t.tokens)))
    examples = {}
    for support, forms in classes.items():
        if len(forms) < 2:
            continue
        counts['shared'] += 1
        after = {f: call(db, (f,)) for f in forms}
        counts['recheck_contacts'] += len(forms)
        if any(not set(support).issubset(v) for v in after.values()):
            raise AssertionError('non-monotone library')
        counts['split'] += len(set(after.values())) > 1
        pairs = [(f, g) for i, f in enumerate(forms) for g in forms[i+1:]
                 if set(f.split()).isdisjoint(g.split())]
        if not pairs:
            continue
        counts['disjoint_classes'] += 1
        counts['disjoint_pairs'] += len(pairs)
        counts['disjoint_split'] += sum(after[f] != after[g] for f, g in pairs)
        if len(support) > 1:
            counts['multi_page_disjoint_classes'] += 1
        for f, g in pairs:
            key = ('split' if after[f] != after[g] else 'still_equal')
            if len(support) > 1:
                key += '_multiple'
            examples.setdefault(key, dict(forms=[f,g], before=support,
                                           later=[after[f], after[g]]))
    db.close()
    return dict(counts=counts, examples=examples)


def study(path, cut, capacity=1024):
    data = path.read_bytes()
    store = json.loads(data)['mother_world']['mother_unified_port']['event_world_v21']['store']
    turns = list(heard(store))
    arms = {}
    traces = {}
    for mode in ('cold', 'first', 'direct', 'both', 'frozen'):
        rows, work, objects = run(turns, 'both' if mode == 'frozen' else mode,
                                  capacity, cut if mode == 'frozen' else None)
        traces[mode] = rows
        arms[mode] = dict(work=work, material=len(objects),
                          last_birth=max([0]+[o.last for o in objects.values()]),
                          max_depth=max([0]+[o.payload['depth'] for o in objects.values()]))
    ref = oracle(turns)
    # The action world never receives the following parent links.
    historical = store['events']
    targets = {}
    available = set()
    group = defaultdict(list)
    for t in turns:
        group[t.seq].append(t)
    for batch in group.values():
        for t in batch:
            if t.source == 'mother':
                targets[t.seq,t.event] = set(historical[t.event]['in_reply_to_event_ids']) & available
        available.update(t.event for t in batch if t.source == 'book')
    for mode, rows in traces.items():
        arms[mode]['joint'] = joint_audit(turns, rows, cut, targets)
        arms[mode]['all'] = summarize(rows, ref, targets, -1)
        arms[mode]['later'] = summarize(rows, ref, targets, cut)
    methods, programs = {}, {}
    for arm in ('one', 'recursive', 'fresh'):
        methods[arm], programs[arm] = method_audit(turns, traces['both'], arm, capacity)
    paired = {}
    for mode in ('one', 'fresh'):
        if programs[mode].keys() != programs['recursive'].keys():
            raise AssertionError('unmatched support')
        changed = []
        for point, (page, recipe, method) in programs['recursive'].items():
            other_page, other_recipe, _ = programs[mode][point]
            if page != other_page:
                raise AssertionError('unmatched obligation')
            if recipe != other_recipe:
                changed.append(dict(point=point, page=page, recursive=recipe, method=method,
                                    other=other_recipe, linked=sorted(targets[point])))
        paired[mode + '_vs_recursive'] = dict(changed=len(changed), examples=changed[:3])
    for mode in ('direct', 'frozen', 'first'):
        changes = Counter()
        for a, b in zip(traces['both'], traces[mode], strict=True):
            changes['phrases'] += a['phrase'] != b['phrase']
            changes['responses'] += a['hits'] != b['hits']
            changes['later_responses'] += a['seq'] > cut and a['hits'] != b['hits']
        paired[mode + '_vs_both'] = changes
    return dict(effects=effect_audit(turns, traces['both'], cut), methods=methods, paired=paired,
                source='16025 to 16351, final retained first-exposure spans only',
                scope='Offline FTS5 effects. Historical reply links held out. No live calls, training or economic claim.',
                turns=len(turns), metadata_sha256=hashlib.sha256(data).hexdigest(), cut=cut, capacity=capacity,
                sqlite=sqlite3.sqlite_version, arms=arms, cold_completion_queries=sum(r[3] for r in ref))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('metadata', type=Path)
    cli.add_argument('--cut', type=int, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    report = study(args.metadata, args.cut)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
