"""Ways: the same generation acting on its own past (kernel spec 22.13, first construction round).

A way is a versioned Lifecore definition. Calling it suspends at ``(request "act" ...)`` with a
first-class continuation; the act's bytes become one candidate at the body's single choice point,
next to her free speech and silence. Nothing here issues anything: an unchosen candidate writes
nothing. A chosen one waits for the membrane's public confirmation (``【界膜】签发 拍=T 行动号=A``)
and is continued, exactly once, by the public receipt that names its action
(``【回执 行动号=A 来自=S】text``), possibly across many ticks and restores.

Ways are formed from demonstrated acts by the formation definition ``form`` (spec 22.13.5 step 6):
``form`` is itself a versioned, addressable Lifecore definition. It decides, for each part of a
demonstrated act, whether it becomes a parameter and which parts share one parameter. Version 1
(engineer seed): parts with the same literal value that she has read elsewhere share one
parameter. Swapping ``form`` changes the ways formed afterwards and never the ways or waits
formed before (no silent version switch).

This round's limits, on purpose: formation fires on every demonstrated act (the trigger is the
engineer's, recorded as such); fillers for a parameter are the parts' original values and the
words of the latest world lines (recency attention); her trunk ranks them. Edits of ``form`` by
her own proposal do not exist yet: only engineer-supplied versions, counted as engineering.

The addressee/content split in ``abstract`` is the membrane's transport encoding
(``→name：content``), not a semantic slot of knowledge; nothing about persons or items is coded.

The Lifecore modules are reused from the main repository, pinned by content hash; the facts
(confirmations, receipts) come only from the membrane's bytes, never from a second database.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace
import importlib.util
import re
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

LIFECORE = Path('D:/information-boltzmann-v1/scripts/ib_local')
OLD_TREE = Path('E:/mengli-runs/oldbody_inventory_20261224/src_c6acc16b')
PINNED = {'lifecore_exec': '5d9e56d0a4266dde', 'lifecore_language': '86dd42958c2bbd02',
          'lifecore_language_runtime': '0d3a8bc58f5d193e'}

ARROW, COLON, HOLE = '→', '：', '…'
from mengli_n.address import TAGGED, WORD  # noqa: E402  one tokenisation for reading and addressing
DEMO = re.compile(r'(?:^|(?<=[\s:：]))→([^\s：:→【】]{1,24})：([^\n]{1,200})')
ISSUED = re.compile(r'签发 拍=(\d+) 行动号=(\S+)')
NOT_ISSUED = re.compile(r'未签发 拍=(\d+)')
RECEIPT = re.compile(r'回执 行动号=([^ ]+) 来自=(.+)')
DIGEST = re.compile(r'摘要=([0-9a-f]{8})')
NAME_OK = re.compile(r'^[^\s：:→【】［］]{1,24}$')  # the membrane's own address legality
MAX_CONTENT_BYTES = 200

FORM_V1 = ('(fn (demo) (fold (fn (p) (quasiquote ((splice (first p)) (unquote (if (get (second p) "seen") '
           '(get (second p) "value") null))))) (list) (get demo "parts") 64))')
# Reopening a formed way (spec 22.14.11 B): a definition, versioned like `form`, that decides for a
# way's fixed parts whether to look for evidence, which query, where (scope) and how far (limit);
# then, given what the paid recall returned, whether to open that part. v1 (engineer seed):
# propose every fixed part, query its own value in her whole archive up to 512 lines; open it if
# any hit lies outside a demonstration. Opening on "seen elsewhere" is claim level 1 only (the
# value was met; not that it may vary): the reopened way is a candidate with that claim recorded.
REOPEN_V1 = ('(fn (w) (if (= (get w "stage") "propose") '
             '(fold (fn (p) (if (= (get (second p) "kind") "fixed") '
             '(quasiquote ((splice (first p)) (unquote (record "index" (get (second p) "index") '
             '"query" (get (second p) "value") "scope" "archive" "limit" 512)))) (first p))) '
             '(list) (get w "parts") 64) '
             '(record "open" (< 0 (fold (fn (p) (if (get (second p) "demo") (first p) (+ (first p) 1))) '
             '0 (get w "hits") 4096)) "claim" "seen")))')  # R007: the `need` stage is deleted
MAX_RECALL_LINES = 4096  # resource guard on one recall
# fill (R007, design 2.3): the constants of common content addressing for her ways, versioned like
# `form` (engineer seed v1). m ways are drawn per tick, b filling paths per way; a way is offered only
# when the best way score (cosine/τ of the situation to the way's situation key) exceeds theta. The
# procedure (situation query, per-slot query = slot key + situation + filled keys, Gumbel-top-k in a
# pinned shortlist) is the host's this round and is registered as such; the numbers are hers.
FILL_V1 = '(fn (x) (record "m" 4 "b" 2 "theta" 0.0))'
# store.release (R007 design 4, integration review I4): which stored entries (ways, notes) she would
# let go. This round capacity is unlimited and the answer is only logged (a shadow release), so the
# freedom to condense, merge, release and regenerate stays addressable without yet being exercised.
# v1 (engineer seed): a way superseded by a newer version or revoked.
STORE_RELEASE_V1 = ('(fn (x) (fold (fn (p) (if (get (second p) "live") (first p) '
                    '(quasiquote ((splice (first p)) (unquote (get (second p) "handle")))))) '
                    '(list) (get x "entries") 4096))')

# Same interface; every part she has read becomes its own parameter, so equal values no longer
# merge (the spec 22.13.5 counterexample: sender and addressee happen to share a name). Supplied
# by the engineer for the version-isolation contract; it is not her discovery.
FORM_SPLIT = FORM_V1.replace('"value") null', '"index") null')


def lifecore():
    """Load the main repository's Lifecore modules by path, verifying their pinned content."""
    if 'scripts.ib_local.lifecore_language_runtime' in sys.modules and getattr(
            sys.modules['scripts.ib_local.lifecore_language_runtime'], '_mengli_pinned', False):
        m = sys.modules
        return m['scripts.ib_local.lifecore_exec'], m['scripts.ib_local.lifecore_language'], \
            m['scripts.ib_local.lifecore_language_runtime']
    if str(OLD_TREE) not in sys.path:  # the package the trunk loader pins; same in CPU tests
        sys.path.insert(0, str(OLD_TREE))
    out = []
    for name, digest in PINNED.items():
        path = LIFECORE / f'{name}.py'
        got = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        if got != digest:
            raise RuntimeError(f'{path} changed ({got} != {digest}); re-pin after review')
        full = f'scripts.ib_local.{name}'
        spec = importlib.util.spec_from_file_location(full, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module  # resolved by full name: the pinned old tree keeps its own package
        spec.loader.exec_module(module)
        out.append(module)
    out[2]._mengli_pinned = True
    return tuple(out)


def _quote(text: str) -> str:
    return '"' + text.replace('\\', '\\\\').replace('"', '\\"') + '"'


def abstract(parts: list[dict], labels: list) -> tuple[str, list[str], list]:
    """Lifecore source of the way: equal non-null labels become one parameter; parts[0] is the
    addressee, the rest the content words. Returns the source, the parameter names and each
    parameter's demonstrated value."""
    names: dict = {}
    defaults = []
    for p, lab in zip(parts, labels):
        if lab is not None and lab not in names:
            names[lab] = f'x{len(names)}'
            defaults.append(p['value'])
    exprs = [names[lab] if lab is not None else _quote(p['value']) for p, lab in zip(parts, labels)]
    params = list(names.values()) or ['go']
    body = f'(request "act" (record "to" {exprs[0]} "say" (list {" ".join(exprs[1:])})))'
    for p in reversed(params):
        body = f'(fn ({p}) {body})'
    return body, params, defaults or [None]


class Ways:
    def __init__(self, *, window_ticks: int = 3, steps: int = 4096, max_reopen: int = 2, archive_cap: int = 50000):
        self.window_ticks, self.steps = window_ticks, steps
        self.max_reopen, self.archive_cap = max_reopen, archive_cap
        # R007 (design 1): which ways to offer and what fills their parameters are no longer the
        # host's (relevance by trunk log-probability, per-slot top-3 fillers, the combination grid,
        # the recency word list and the `need` recall are deleted). The body's common content
        # addressing does both (``plans`` passed to ``propose``); this store keeps the definitions,
        # renders acts and continues them by receipts.
        self.archive: list[dict] = []            # every world line she was shown (her own record)
        self.recalled: list[dict] = []           # lines a recall returned, kept for a few ticks
        self.tried: set = set()                  # (way, version, part index) already reopened or tried
        self.issued: dict[str, int] = {}         # world/action id -> issue tick, every confirmed output
        self.world = 'a2'                        # which fact source action ids belong to (spec 22.14.11 C.4)
        self.formed_now: list[str] = []         # ways defined while reading this tick (keyed by the body after learning)
        self.defs: dict[str, list[dict]] = {}   # name -> versions (index + 1), each {source, origin}
        self.revoked: set = set()                # (name, version): no new calls
        self.lines: list[dict] = []              # recent world lines: tick, offset, source, text
        self.awaiting: dict[int, dict] = {}      # issue tick -> chosen use waiting for confirmation
        self.pending: dict[str, dict] = {}       # action id -> use waiting for its receipt
        self.uses: list[dict] = []               # every chosen use, with its generation basis
        self.receipts_seen: set = set()
        self.cost = Counter()
        self._reindex()
        self.define('form', FORM_V1, {'author': 'engineer', 'note': 'seed: equal read values share a parameter'})
        self.define('reopen', REOPEN_V1, {'author': 'engineer', 'note': 'seed: open a fixed part met outside a demonstration'})
        self.define('fill', FILL_V1, {'author': 'engineer', 'note': 'seed: m, b and theta of common content addressing (R007)'})
        self.define('store.release', STORE_RELEASE_V1, {'author': 'engineer', 'note': 'seed: shadow release of superseded or revoked ways (R007)'})

    # -- indexes (R-016: per-tick work does not grow with the length of her life) ----------
    def _reindex(self) -> None:
        """Derived from ``issued`` and ``uses`` only; never saved, rebuilt on load."""
        self._issued_ticks = Counter(self.issued.values())
        self._recall_ticks = {u['issued_tick'] for u in self.uses if u.get('kind') == 'reopen'}
        self._cont = {u['use_id'] for u in self.uses if u.get('status') == 'continues'}
        # (world, action id) -> use id: participants and basis look a use up in O(1), so the cost of
        # settling does not grow with the length of her life (integration review I6)
        self._by_action = {}
        for u in self.uses:
            if u.get('action_id') is not None:
                self._by_action.setdefault((u.get('world', self.world), u['action_id']), u['use_id'])

    def _issue(self, key: str, tick: int) -> None:
        old = self.issued.get(key)
        if old is not None:
            self._issued_ticks[old] -= 1
            if not self._issued_ticks[old]:
                del self._issued_ticks[old]
        self.issued[key] = tick
        self._issued_ticks[tick] += 1

    def keeps(self, tick: int) -> bool:
        """A choice at ``tick`` an actual chain may still settle: a confirmed issue, or a recall."""
        return tick in self._issued_ticks or tick in self._recall_ticks

    # -- definitions ----------------------------------------------------------
    def define(self, name: str, source: str, origin: dict) -> int:
        _, lang, _ = lifecore()
        lang.compile_form(lang.parse(source)[0])  # must compile
        self.defs.setdefault(name, []).append({'source': source, 'origin': origin})
        return len(self.defs[name])

    def head(self, name: str) -> int:
        live = [v for v in range(len(self.defs[name]), 0, -1) if (name, v) not in self.revoked]
        return live[0] if live else 0

    def revoke(self, name: str, version: int) -> None:
        """No new calls of this version. A use already waiting for a receipt is still continued
        by it (the act was issued); a use whose next act was not yet issued pauses until revalidated
        (spec 22.13.3 item 3: no silent continuation on a revoked basis)."""
        self.revoked.add((name, version))
        for use in self.uses:
            if use.get('status') == 'continues' and tuple(use['way']) == (name, version):
                use['status'] = 'paused_revoked'

    def _term(self, name: str, version: int):
        if version < 1:
            raise ValueError(f'no live version of {name}')
        _, lang, _ = lifecore()
        return lang.compile_form(lang.parse(self.defs[name][version - 1]['source'])[0])

    def _runner(self):
        _, _, rt = lifecore()
        session = getattr(self, '_session', None)
        if session is None:  # one in-memory session; its tables are never used (facts: membrane)
            session = self._session = rt.LanguageSession(':memory:', steps=self.steps)
        origin = {'term': None, 'definitions': [], 'receipts': []}
        return session._runner(origin)  # the language's own primitives; definitions not used here

    def enter_world(self, world: str) -> None:
        """Action ids are only unique inside one world; facts from different worlds never mix."""
        self.world = world

    def root(self, name: str, version: int) -> tuple:
        """The first way of a reopen lineage (children inherit what their ancestors tried)."""
        seen = set()
        while (name, version) not in seen:
            seen.add((name, version))
            parent = self.defs[name][version - 1]['origin'].get('parent_way')
            if not parent:
                break
            name, version = parent
        return name, version

    def recall(self, query: str, scope: str, limit: int) -> tuple[list[dict], int]:
        """Search her own record of what she was shown, newest first, for lines containing
        ``query``; ``scope`` 'window' or 'archive'; stops after ``limit`` lines. Costs the lines
        scanned. Finding an address is a computation that can fail; nothing hidden is searched."""
        pool = self.lines if scope == 'window' else self.archive
        hits, scanned = [], 0
        pat = re.compile(rf'(?<![^\s.,;:!?"«»()：。，]){re.escape(str(query))}(?![^\s.,;:!?"«»()：。，])')
        for ln in reversed(pool):
            if scanned >= max(0, int(limit)):
                break
            scanned += 1
            if pat.search(ln['text']):
                hits.append({'at': f"{ln['tick']}:{ln['offset']}", 'source': ln['source'], 'text': ln['text'],
                             'demo': bool(DEMO.search(ln['text']))})
        self.cost['recall_lines'] += scanned
        self.cost['recalls'] += 1
        return hits, scanned

    def _eval(self, term, args: list):
        ex, _, _ = lifecore()
        prims, store = self._runner()
        for a in args:
            term = ex.Apply(term, ex.Value(a))
        self.cost['eval_steps'] += 1
        return self._guarded(lambda: ex.eval_term(term, primitives=prims, store=store,
                                                  budget=ex.Budget(self.steps, self.steps)))

    def _guarded(self, run):
        """A definition that raises (ill-typed, missing name, host error) is a failed candidate with
        its cost charged; it never ends her life (R-021, platform spec 12-25)."""
        ex, _, _ = lifecore()
        try:
            return run()
        except Exception as err:  # noqa: BLE001  (any error inside a definition is hers to pay for)
            self.cost['eval_errors'] += 1
            self.last_error = f'{type(err).__name__}: {str(err)[:200]}'
            return SimpleNamespace(status=ex.OutcomeStatus.PARTIAL_FAILURE, outcome=None, continuation=None,
                                   error=self.last_error)

    # -- reading --------------------------------------------------------------
    def observe(self, tick: int, obs: bytes) -> list[dict]:
        """Read this tick's world bytes: membrane facts first, then world lines and demonstrations.
        Returns the uses continued by a receipt this tick."""
        text = obs.decode('utf-8', 'replace')
        self.now = tick
        self.formed_now = []
        self.lines = [ln for ln in self.lines if ln['tick'] > tick - self.window_ticks]
        continued = []
        offset = 0
        for m in TAGGED.finditer(text):
            source, body = m.group(1), m.group(2)
            offset = m.start()
            if source == '界膜':
                if (i := ISSUED.search(body)) is not None:
                    self._issue(f'{self.world}/{i.group(2)}', int(i.group(1)))
                    use = self.awaiting.pop(int(i.group(1)), None)
                    if use is not None:
                        digest = DIGEST.search(body)
                        if digest is not None and hashlib.sha256(use['bytes']).hexdigest()[:8] != digest.group(1):
                            use['status'] = 'digest_mismatch'  # the confirmed output was not this act
                        else:
                            use['action_id'] = i.group(2)
                            self._by_action.setdefault((use.get('world', self.world), use['action_id']), use['use_id'])
                            use['status'] = 'waiting_receipt'
                            self.pending[i.group(2)] = use
                elif (n := NOT_ISSUED.search(body)) is not None:
                    use = self.awaiting.pop(int(n.group(1)), None)
                    if use is not None:
                        use['status'] = 'not_issued'
                continue
            if (r := RECEIPT.match(source)) is not None:
                for aid in r.group(1).split(','):
                    done = self._receive(tick, offset, aid, r.group(2), body)
                    if done is not None:
                        continued.append(done)
            line = {'tick': tick, 'offset': offset, 'source': source, 'text': body,
                    'byte_offset': len(text[:offset].encode('utf-8')),
                    'body_byte': len(text[:m.start(2)].encode('utf-8'))}
            self.lines.append(line)
            self.archive.append(line)
            if len(self.archive) > self.archive_cap:
                self.cost['archive_dropped'] += len(self.archive) - self.archive_cap
                del self.archive[:-self.archive_cap]
            for d in DEMO.finditer(body):
                self._form(line, d)
        self.lines = [ln for ln in self.lines if ln['tick'] > tick - self.window_ticks]
        self.recalled = [ln for ln in self.recalled if ln['until'] >= tick]
        return continued

    def _receive(self, tick, offset, aid, sender, text):
        """Continue the use that issued ``aid`` with this receipt, once (spec 22.13.3 item 3)."""
        key = (aid, tick, offset)
        use = self.pending.get(aid)
        if use is None or key in self.receipts_seen or use.get('status') != 'waiting_receipt':
            return None
        self.receipts_seen.add(key)
        ex, _, _ = lifecore()
        prims, store = self._runner()
        cont = replace(use['continuation'], provenance={**use['continuation'].provenance, 'ticket': aid})
        res = self._guarded(lambda: ex.resume(
            cont, supplied_value={'from': sender, 'text': text}, primitives=prims, store=store,
            budget=ex.Budget(self.steps, self.steps), supply_mode='factual',
            receipt_verifier=lambda prov, k: (prov.get('ticket'), prov.get('port')) == k,
            receipt_context=(aid, 'act')))
        use['receipt'] = {'tick': tick, 'offset': offset, 'from': sender, 'text': text}
        del self.pending[aid]
        if res.status == ex.OutcomeStatus.AWAITING_EXTERNAL:  # the way continues with another act
            use['status'] = 'continues'
            use['next'] = res.continuation
            self._cont.add(use['use_id'])
        elif res.status == ex.OutcomeStatus.BUDGET_EXHAUSTED:  # resumable, not terminal
            use['status'] = 'budget_paused'
            use['next'] = res.continuation
        else:
            use['status'] = 'done' if res.status == ex.OutcomeStatus.OK else res.status.value
            use['result'] = res.outcome if isinstance(res.outcome, (str, int, float, dict, list, type(None))) else repr(res.outcome)
        return use

    def _form(self, line: dict, d: re.Match) -> None:
        """Run the current ``form`` on a demonstrated act; define or support a way."""
        words = d.group(2).split()
        parts = [{'value': v, 'index': i} for i, v in enumerate([d.group(1)] + words)]
        for p in parts:
            if HOLE in p['value']:  # a place the helper left open (G18 partial demonstration):
                # unbound, no default, never merged with another hole; the decomposition is the
                # helper's and is recorded as such (inheritance, not her discovery)
                p.update(value=f'{HOLE}{p["index"]}', seen=True, source='help_hole', hole=True)
        for p in parts:  # where did she read this value, outside the demonstration itself?
            if p.get('hole'):
                continue
            p['seen'], p['source'] = False, None
            # a value read only inside another demonstration is not an independent read (review 12-25)
            for ln in reversed([ln for ln in self.lines if ln is not line and not DEMO.search(ln['text'])]):
                if re.search(rf'(?<![^\s.,;:!?"«»()：。，]){re.escape(p["value"])}(?![^\s.,;:!?"«»()：。，])', ln['text']):
                    p['seen'], p['source'] = True, f"{ln['tick']}:{ln['offset']}"
                    break
        version = self.head('form')
        if not version:  # every form version revoked: nothing is formed, and that is recorded
            self.cost['formations_without_live_form'] += 1
            return
        res = self._eval(self._term('form', version), [{'parts': parts}])
        self.cost['formations'] += 1
        labels = res.outcome
        if not (isinstance(labels, list) and len(labels) == len(parts) and
                all(lab is None or isinstance(lab, (str, int)) and not isinstance(lab, bool) for lab in labels)):
            self.cost['form_outputs_rejected'] += 1  # an ill-typed form result: keep the act literal
            labels = [None] * len(parts)
        for i, p in enumerate(parts):  # a hole stays open whatever form says
            if p.get('hole') and labels[i] is None:
                labels[i] = p['value']
        source, params, defaults = abstract(parts, labels)
        defaults = [None if isinstance(v, str) and v.startswith(HOLE) else v for v in defaults]
        origin = {'demo': {k: line[k] for k in ('tick', 'offset', 'source', 'text')}, 'act': d.group(0),
                  'form': ['form', version], 'parts': parts, 'labels': labels, 'params': params,
                  'defaults': defaults,
                  'help_holes': [p['index'] for p in parts if p.get('hole')],
                  'decomposition': [{'index': p['index'], 'value': p['value'], 'read_at': p['source'],
                                     'kind': 'fixed' if lab is None else ('shared' if labels.count(lab) > 1 else 'open')}
                                    for p, lab in zip(parts, labels)]}
        for name, versions in self.defs.items():  # same program AND same evidence only (Astra 12-25:
            live = self.head(name) if name.startswith('way.') else 0  # a first demonstration must not
            if live:                                                    # decide later defaults or holes)
                first = versions[live - 1]['origin']
                if (versions[live - 1]['source'] == source and first.get('defaults') == defaults
                        and first.get('help_holes') == origin['help_holes']):
                    first.setdefault('supports', []).append(
                        {**origin['demo'], 'decomposition': origin['decomposition'], 'form': origin['form']})
                    return
        name = f'way.{sum(n.startswith("way.") for n in self.defs)}'
        origin['act_byte'] = line['body_byte'] + len(line['text'][:d.start()].encode('utf-8'))  # '→' in obs bytes
        self.define(name, source, origin)
        self.formed_now.append(name)

    # -- proposing ------------------------------------------------------------
    def fill_constants(self) -> dict | None:
        """The live `fill` definition's constants, type-checked (an ill-typed version offers nothing)."""
        version = self.head('fill')
        if not version:
            return None
        res = self._eval(self._term('fill', version), [{}])
        c = res.outcome if isinstance(res.outcome, dict) else {}
        ok = (type(c.get('m')) is int and 0 < c['m'] <= 16 and type(c.get('b')) is int and 0 < c['b'] <= 8
              and isinstance(c.get('theta'), (int, float)) and not isinstance(c.get('theta'), bool))
        if not ok:
            self.cost['fill_outputs_rejected'] += 1
            return None
        return {'m': c['m'], 'b': c['b'], 'theta': float(c['theta']), 'version': version}

    def live_ways(self) -> list[tuple[str, int]]:
        return [(n, self.head(n)) for n in self.defs if n.startswith('way.') and self.head(n)]

    def propose(self, plans: list[dict], fresh: bool) -> list[dict]:
        """Candidate acts: the body's addressing plans rendered by their ways (each plan names a
        way version and the fillers addressing drew for its parameters), then reopen proposals
        (when something new was read) and ways continued by a receipt. Identical bytes from two
        plans are kept once (the first; the duplicate is counted: probability merging is not done
        this round, registered)."""
        cands, seen = [], set()
        for plan in plans:
            name, version = plan['way']
            origin = self.defs[name][version - 1]['origin']
            res = self._eval(self._term(name, version), plan['args'])
            act = self._render(res)
            if act is None or not self.legal(act):
                self.cost['fill_illegal'] += 1
                continue
            if act in seen:
                self.cost['fill_duplicates'] += 1
                continue
            seen.add(act)
            cands.append({'bytes': act, 'way': [name, version], 'args': plan['args'],
                          'arg_sources': plan['arg_sources'], 'continuation': res.continuation,
                          'formed_by': origin['form'], 'demo': origin['demo'], 'fill': plan['fill']})
        cands += self._reopen_candidates(fresh)  # reopen when something new was read
        for uid in sorted(self._cont):  # ways continued by a receipt and waiting to act again
            use = self.uses[uid]
            if use.get('status') != 'continues':
                self._cont.discard(uid)  # handed on or revoked since
                continue
            act = self._render_cont(use['next'])
            if act is not None:
                cands.append({'bytes': act, 'way': use['way'], 'args': use['args'], 'arg_sources': use['arg_sources'],
                              'continuation': use['next'], 'formed_by': use['formed_by'], 'demo': use['demo'],
                              'parent': use['use_id']})
        return cands

    def _valid(self, prop, parts) -> bool:
        """A proposal from a versioned definition is checked before the host acts on it (an
        ill-typed version must not crash a life)."""
        ok = (isinstance(prop, dict) and isinstance(prop.get('query'), str) and prop['query']
              and prop.get('scope') in ('window', 'archive')
              and type(prop.get('limit')) is int and 0 <= prop['limit'] <= MAX_RECALL_LINES)
        if ok:
            ok = type(prop.get('index')) is int and 0 <= prop['index'] < len(parts) \
                and parts[prop['index']]['kind'] == 'fixed'
        if not ok:
            self.cost['reopen_outputs_rejected'] += 1
        return bool(ok)

    def _reopen_candidates(self, fresh: bool) -> list[dict]:
        """Internal acts at the call site of spec 22.14.11 B, decided by the live `reopen`
        definition: does this finished way hold elsewhere? which fixed part, query, scope, limit.
        Parts already tried in a way's lineage are not proposed again; the host caps how many are
        offered per tick and rotates the start, it does not rank them. The `need` call site is
        deleted (R007 design 1): material for an open part is reached by common content addressing."""
        version = self.head('reopen')
        if not version or not fresh:
            return []
        props = []
        for name in [n for n in self.defs if n.startswith('way.')]:
            v = self.head(name)
            if not v:
                continue
            origin = self.defs[name][v - 1]['origin']
            holes_given = set(origin.get('help_holes') or [])
            parts = [{'index': d['index'], 'value': d['value'], 'kind': d['kind'], 'hole': d['index'] in holes_given}
                     for d in origin.get('decomposition', [])]
            if not parts:
                continue
            root = self.root(name, v)
            base = {'way': [name, v], 'reopen_by': ['reopen', version], 'args': None, 'arg_sources': None,
                    'formed_by': origin.get('form'), 'demo': origin.get('demo')}
            res = self._eval(self._term('reopen', version), [{'stage': 'propose', 'parts': parts}])
            for prop in (res.outcome if isinstance(res.outcome, list) else []):
                if self._valid(prop, parts) and (root, prop['index']) not in self.tried:
                    props.append({**base, 'kind': 'reopen', 'index': prop['index'], 'query': prop['query'],
                                  'scope': prop['scope'], 'limit': prop['limit']})
        # one proposal per (lineage, part) or (lineage, query): children never re-ask what a sibling asks
        uniq = list({(c['kind'], self.root(*c['way']), c['index'], c['query']): c for c in reversed(props)}.values())[::-1]
        if not uniq:
            return []
        start = (getattr(self, 'now', 0) or 0) % len(uniq)
        chosen = (uniq[start:] + uniq[:start])[:self.max_reopen]
        for c in chosen:
            c['bytes'] = f"{ARROW}我{COLON}recall {c['query']}\n".encode('utf-8')
            c['offered_from'] = len(uniq)
        return chosen

    def execute_reopen(self, tick: int, cand: dict) -> str | None:
        """The chosen internal act: pay the recall, let the same `reopen` version judge, and if it
        opens, define a child way with that part open (claim recorded). Returns the child's name."""
        name, v = cand['way']
        root = self.root(name, v)
        hits, scanned = self.recall(cand['query'], cand['scope'], cand['limit'])
        self.recalled += [{**h, 'until': tick + self.window_ticks, 'recall_tick': tick} for h in hits]
        self.tried.add((root, cand['index']))
        res = self._eval(self._term(*cand['reopen_by']), [{'stage': 'judge', 'hits': hits, 'index': cand['index']}])
        verdict = res.outcome if isinstance(res.outcome, dict) else {}
        record = {'tick': tick, 'way': cand['way'], 'index': cand['index'], 'query': cand['query'],
                  'scope': cand['scope'], 'limit': cand['limit'], 'scanned': scanned,
                  'hits': [h['at'] for h in hits], 'reopen_by': cand['reopen_by'], 'opened': bool(verdict.get('open'))}
        self._recall_ticks.add(tick)
        self.uses.append({'use_id': len(self.uses), 'kind': 'reopen', 'status': 'opened' if record['opened'] else 'not_opened',
                          'issued_tick': tick, 'bytes': cand['bytes'], 'way': cand['way'], 'args': None,
                          'arg_sources': None, 'continuation': None, 'formed_by': cand['formed_by'],
                          'demo': cand['demo'], 'parent': None, 'alternatives': [], 'reopen': record})
        if not record['opened']:
            return None
        origin = self.defs[name][v - 1]['origin']
        parts = [dict(p) for p in origin['parts']]
        labels = list(origin['labels'])
        labels[cand['index']] = f"reopen{cand['index']}"
        source, params, defaults = abstract(parts, labels)
        child = {**{k: origin[k] for k in ('demo', 'act', 'form', 'parts', 'help_holes') if k in origin},
                 'labels': labels, 'params': params, 'defaults': defaults,
                 'decomposition': [{**d, 'kind': 'open', 'read_at': 'recall'} if d['index'] == cand['index'] else d
                                   for d in origin['decomposition']],
                 'parent_way': [name, v], 'reopened_at': tick, 'reopen': record,
                 'claim': verdict.get('claim', 'seen')}
        for other, versions in self.defs.items():  # an identical program with identical evidence exists
            live = self.head(other) if other.startswith('way.') else 0
            if live and versions[live - 1]['source'] == source and versions[live - 1]['origin'].get('defaults') == defaults:
                versions[live - 1]['origin'].setdefault('supports', []).append({'reopened_at': tick, 'from': [name, v]})
                return other
        child_name = f'way.{sum(n.startswith("way.") for n in self.defs)}'
        self.define(child_name, source, child)
        return child_name

    def _use_of(self, action_id: str, world=None) -> dict | None:
        uid = self._by_action.get((self.world if world is None else world, action_id))
        return self.uses[uid] if uid is not None else None

    def participants(self, action_id: str) -> list[tuple[int, str]]:
        """Choice ticks that took part in the issued act ``action_id``, along its actual chain: the
        issue itself, earlier acts of the same chained use, and the reopen that formed its way
        (and its ancestors'). Nothing is added for having merely read or been near the task."""
        out = []
        key = f'{self.world}/{action_id}'
        if key in self.issued:
            out.append((self.issued[key], 'issue'))
        use = self._use_of(action_id)
        for sources in (use or {}).get('arg_sources') or []:
            # a recall counts only when it alone supplied the argument; mixed sources stay unknown
            ticks = {s.split('@')[0][len('recall'):] for s in sources if s.startswith('recall')}
            if sources and len(ticks) == 1 and all(s.startswith('recall') for s in sources):
                out.append((int(ticks.pop()), 'recall'))
            elif ticks and sources not in use.setdefault('unknown_sources', []):
                use['unknown_sources'].append(sources)
        seen = set()
        while use is not None and use.get('parent') is not None and use['parent'] not in seen:
            seen.add(use['parent'])
            use = self.uses[use['parent']]
            out.append((use['issued_tick'], 'chain'))
        use = self._use_of(action_id)
        way = tuple(use['way']) if use and use.get('way') else None
        while way is not None and way not in seen:
            seen.add(way)
            origin = self.defs[way[0]][way[1] - 1]['origin']
            if origin.get('reopened_at') is not None:
                out.append((origin['reopened_at'], 'reopen'))
            way = tuple(origin['parent_way']) if origin.get('parent_way') else None
        return list(dict.fromkeys(out))

    @staticmethod
    def legal(act: bytes) -> bool:
        """The membrane's own legality of ``→name：content`` (protocol, not correctness)."""
        text = act.decode('utf-8').rstrip('\n')
        if not text.startswith(ARROW) or COLON not in text:
            return False
        name, content = text[1:].split(COLON, 1)
        return bool(NAME_OK.match(name)) and 0 < len(content.encode('utf-8')) <= MAX_CONTENT_BYTES

    def _act_bytes(self, term, args):
        return self._render(self._eval(term, args))

    def _render(self, res):
        ex, _, _ = lifecore()
        if res.status != ex.OutcomeStatus.AWAITING_EXTERNAL:
            return None
        return self._render_cont(res.continuation)

    @staticmethod
    def _render_cont(cont):
        prov = cont.provenance
        if prov.get('port') != 'act' or not isinstance(prov.get('payload'), dict):
            return None
        to, say = prov['payload'].get('to'), prov['payload'].get('say')
        if not isinstance(to, str) or not isinstance(say, list) or not all(isinstance(w, str) for w in say):
            return None
        return f'{ARROW}{to}{COLON}{" ".join(say)}\n'.encode('utf-8')

    # -- committing -----------------------------------------------------------
    def commit(self, tick: int, cand: dict, alternatives: list[dict]) -> dict:
        """The chosen candidate (and only it) becomes a use waiting for its public confirmation."""
        use = {k: cand.get(k) for k in ('bytes', 'way', 'args', 'arg_sources', 'continuation', 'formed_by', 'demo')}
        use.update(use_id=len(self.uses), issued_tick=tick, status='awaiting_confirmation', parent=cand.get('parent'), world=self.world,
                   alternatives=alternatives)
        if use['parent'] is not None:
            self.uses[use['parent']]['status'] = 'handed_on'
        self.uses.append(use)
        self.awaiting[tick] = use
        return use

    def basis(self, action_id: str) -> dict | None:
        """Generation basis of an issued act: which way version, formed by which ``form`` version
        from which demonstration, which reads filled which parameter, what else was on offer."""
        hits = [uid for (w, a), uid in self._by_action.items() if a == action_id]
        if hits:  # the earliest use with this action id (any world), as the old scan returned
            use = self.uses[min(hits)]
            return {k: use.get(k) for k in ('way', 'formed_by', 'demo', 'args', 'arg_sources',
                                             'alternatives', 'issued_tick', 'status', 'receipt', 'parent')}
        return None

    # -- persistence ----------------------------------------------------------
    def state(self) -> dict:
        ex, _, _ = lifecore()
        dump = lambda use: {**{k: v for k, v in use.items() if k not in ('continuation', 'next', 'bytes')},
                            'bytes': use['bytes'].decode('utf-8'),
                            'continuation': ex.value_to_dict(use['continuation']) if use.get('continuation') is not None else None,
                            'next': ex.value_to_dict(use['next']) if use.get('next') is not None else None}
        uses = [dump(u) for u in self.uses]
        return {'defs': self.defs, 'revoked': sorted(self.revoked), 'lines': self.lines, 'uses': uses,
                'awaiting': {t: u['use_id'] for t, u in self.awaiting.items()},
                'pending': {a: u['use_id'] for a, u in self.pending.items()},
                'receipts_seen': sorted(self.receipts_seen), 'cost': dict(self.cost),
                'archive': self.archive, 'recalled': self.recalled, 'tried': sorted(self.tried),
                'issued': self.issued, 'world': self.world, 'formed_now': self.formed_now,
                'now': getattr(self, 'now', None)}

    def load(self, st: dict) -> None:
        ex, _, _ = lifecore()
        self.defs = st['defs']
        self.revoked = {tuple(x) for x in st['revoked']}
        self.lines = st['lines']
        self.uses = []
        for u in st['uses']:
            u = dict(u)
            for k in ('continuation', 'next'):
                u[k] = ex.value_from_dict(u[k]) if u.get(k) is not None else None
            u['bytes'] = u['bytes'].encode('utf-8')
            self.uses.append(u)
        self.awaiting = {int(t): self.uses[i] for t, i in st['awaiting'].items()}
        self.pending = {a: self.uses[i] for a, i in st['pending'].items()}
        self.receipts_seen = {tuple(x) for x in st['receipts_seen']}
        self.now = st.get('now')
        self.archive, self.recalled = st.get('archive', []), st.get('recalled', [])
        self.tried = {(tuple(x[0]), x[1]) for x in st.get('tried', [])}
        self.issued = st.get('issued', {})
        self.world = st.get('world', 'a2')
        self.formed_now = list(st.get('formed_now', []))
        self.cost = Counter(st['cost'])
        self._reindex()


def chain_credit(row: dict, ways: Ways, changes: dict, settled: set, unattributed: dict):
    """Chain attribution of one closed obligation (spec 22.14.11 C.2). Yields (tick, policy) for
    each recorded choice on the actual chain of the act that settled it, each (task, tick) once;
    ``policy`` is true only for her own sampled bytes that were that act. An obligation closed
    without a settling act (expiry, silence, a competing duty served instead) has no proven
    participant: nothing is credited, and the reason is kept. Mutates ``settled``/``unattributed``."""
    aid = row.get('action_id')
    chain = ways.participants(aid) if aid else []
    if not chain:
        unattributed.setdefault(row['task_id'], 'no settling act' if not aid else 'settling act not on record')
        return
    for tick, role in chain:
        entry, key = changes.get(tick), (row['task_id'], tick)
        if entry is None:
            # the verdict is known but the choice it would revise was released first: censored for
            # that choice, not a missing participant (fix 12-25)
            unattributed.setdefault(row['task_id'], f"censored: choice {tick} released before verdict {row.get('status')}")
            continue
        if key in settled:
            continue
        settled.add(key)
        # a policy term for her own sampled bytes (speech) and for an addressed act (fill: its draw
        # has a replayable log-probability, R007); offered acts without a draw learn value only
        yield tick, role == 'issue' and bool(entry['out']) and (entry.get('source', 'speech') == 'speech'
                                                               or entry.get('fill') is not None)


def settle_samples(row: dict, ways: Ways, changes: dict, settled: set, estimated: set, unattributed: dict):
    """Value samples of one closed obligation (Astra 12-25, spec 22.17.2): first the proven
    participants P (the actual chain, via ``chain_credit``), then labelled estimates on the
    choices H made after she was shown the task, taken from H minus P. One outcome enters the
    value readout at most once per choice; different outcomes may each use the same choice.
    Returns [(tick, proven, policy)]. Predicting how a task will end (estimate) is not the same
    as how much a choice improved it (proven needs the chain; a causal margin needs a fork)."""
    out = [(t, True, pol) for t, pol in chain_credit(row, ways, changes, settled, unattributed)]
    task = row['task_id']
    proven = {t for (k, t) in settled if k == task}
    tid = str(task)
    pat = re.compile(rf'(?<![\w-]){re.escape(tid)}(?![\w-])')
    shown = [ln['tick'] for ln in ways.archive if pat.search(ln['text'])]
    if shown:
        lo = min(shown)
        hi = row['closed'] if row.get('closed') is not None else max(changes, default=lo)
        for t in sorted(changes):
            if lo <= t <= hi and t not in proven and (tid, t) not in estimated:
                estimated.add((tid, t))
                out.append((t, False, False))
    return out
