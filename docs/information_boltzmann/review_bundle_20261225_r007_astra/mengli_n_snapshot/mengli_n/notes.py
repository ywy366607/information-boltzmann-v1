"""Notes: the co-evolution field's slots as versioned records she writes, merges and releases.

Kernel spec 22.19 with the three-review verdict (12-22). A note is a coordinate of the quotient
"same consequences under her actions" (insights #93, #102), not a place that stores text:

* **record first.** A note is a record ``{id, version, members, anchors, ...}``; ``members`` are
  membrane addresses ``(tick, offset, length, part)`` (the ledger is her experience; bytes can be
  read back, paid, through the runner's ``read`` service). The field's tensors (anchors, valid,
  versions, slot ids) are derived from the records and nothing else. Inherited 16351 slots are
  old-coordinate knowledge (spec 22.12) and are masked.
* **anchors are features, not bytes.** The four anchors (source, action, successor, long
  successor) are trunk features taken while learning (chunk ends of the world bytes), so holding
  costs no extra forward; the byte address is the condition to regenerate them.
* **three changes, all paid internal acts at the body's single choice point:** ``hold`` writes a
  segment of what she just read into a free slot (or releases one, chosen by the ``release``
  definition, when full); ``merge`` joins two notes whose consequences agree (action, successor,
  long successor; the source is deliberately not compared: bisimulation, not deduplication);
  ``release`` happens only inside hold and merge, so forgetting is the same choice that keeps.
  ``split`` exists only as a mechanism test this round (verdict item 3), not here.
* **the proposals are versioned Lifecore definitions** stored with her ways (one definition store,
  one version and revocation rule): ``note.hold``, ``note.merge``, ``note.release``. Version 1 is
  the engineer's seed; the numbers they compare against are literals in the source, so a new
  version is a new definition, never a silent knob.
* **settlement: eating information.** At the ticks given by the note's own ``note.settle``
  definition (seed: 8, 32 and 128 ticks after the change) the body measures the loss of fresh
  world bytes with the note present, masked, and replaced by a same-time stand-in; net gain over
  the stand-in, in nats, is the outcome that trains the value readout for the choices in the
  note's lineage (life definition: survival is keeping useful predictive structure), at the rate
  given by the same definition. A merged note's settlements also reach the choices of parents
  that never got an outcome; a note out of the field keeps its record but drops its features.

Permissions (who decides): host — which segments exist (chunk boundaries of the world bytes);
common content addressing (R007) — the order in which segments are offered and which note is a
merge candidate (the same revisable relation as fill), the similarity numbers from one shared cosine; her definitions (first versions written by the
engineer, insight #104) — which segments to offer for holding, which pairs to offer for merging,
which note to release, when notes are measured and at what rate; her value readout — whether
any offered change is taken, against speaking, silence and her ways.
"""
from __future__ import annotations

import torch

# Lifecore seeds (engineer, version 1). Inputs are records built by the host from numbers only.
# hold: given segments sorted by surprise (nats/byte) and the tick's mean surprise, offer those at
# least 0.25 nats/byte above the mean, at most 2 (relative: offers do not stop as her loss falls).
NOTE_HOLD_V1 = ('(fn (c) (fold (fn (p) (if (< (+ (get c "mean") 0.25) (get (second p) "surprise")) '
                '(if (< (fold (fn (q) (+ (first q) 1)) 0 (first p) 8) 2) '
                '(quasiquote ((splice (first p)) (unquote (get (second p) "index")))) (first p)) '
                '(first p))) (list) (get c "segments") 64))')
# merge: offer a pair when action, successor and long-successor features all agree (cosine >= 0.9).
NOTE_MERGE_V1 = ('(fn (x) (record "merge" (if (< 0.9 (get x "action")) '
                 '(if (< 0.9 (get x "successor")) (< 0.9 (get x "long")) false) false)))')
# release (R-029): each slot comes with ``settled`` (every scheduled measurement taken),
# ``measured`` (at least one taken), ``gain`` (last net gain, null while unmeasured) and ``issued``.
# Pending is a flag, never a number. The seed releases, in this order: the lowest-gain fully
# settled note; else the lowest-gain partly measured one (its later measurements, the only ones
# that reach past the 81-tick late-credit horizon, are censored); else the oldest unmeasured one.
# First on ties. She may version this.
_TIER = '(if (get {x} "settled") 0 (if (get {x} "measured") 1 2))'
NOTE_RELEASE_V1 = (
    '(fn (c) (get (fold (fn (p) (if (= (get (first p) "index") -1) (second p) '
    f'(if (< {_TIER.format(x="(second p)")} {_TIER.format(x="(first p)")}) (second p) '
    f'(if (< {_TIER.format(x="(first p)")} {_TIER.format(x="(second p)")}) (first p) '
    '(if (get (second p) "measured") '
    '(if (< (get (second p) "gain") (get (first p) "gain")) (second p) (first p)) '
    '(if (< (get (second p) "issued") (get (first p) "issued")) (second p) (first p))))))) '
    '(record "index" -1) (get c "slots") 64) "index"))')

# settle: when (ticks after the change) a note is measured, at what exchange rate its predictive
# gain enters the value readout, and how many fresh bytes each measurement reads. Host numbers live
# here, in a definition she may later version, not in Python constants (insight #104).
NOTE_SETTLE_V1 = '(fn (x) (record "at" (list 8 32 128) "rate" 0.01 "probe" 256))'

ANCHORS = ('source', 'action', 'successor', 'long')


class Notes:
    def __init__(self, ways, slots: int, width: int, *, index=None, max_merge_offers: int = 1):
        # R007 (design 7.1, integration review I3): notes join common content addressing. Which of
        # this tick's chunks are offered for holding is ordered by addressing them with the
        # situation (the same draw as fill; surprise stays an entry scalar her `note.hold` compares),
        # and a new note's merge partner is found by addressing its consequence key over the notes
        # in the index (#93: equal consequences, not equal sources). The host's surprise sort, the
        # all-pairs scan and the private similarity are deleted.
        if index is None:
            raise ValueError('notes are addressed through the common index (R007)')
        self.ways, self.slots, self.width, self.index = ways, slots, width, index
        self.fresh: list[int] = []                   # notes changed since the last proposal (merge searches)
        self.max_merge_offers = max_merge_offers
        self.records: dict[int, dict] = {}          # note id -> current record (versions bump in place)
        self.history: list[dict] = []               # every change, for audit and replay
        self.net_range: list | None = None           # [lowest, highest] net gain measured so far
        self.slot_of: list = [None] * slots         # slot -> note id
        self.next_id = 0
        self.segments: list[dict] = []              # this tick's holdable segments (host)
        self.cost = {'holds': 0, 'merges': 0, 'releases': 0, 'settle_bytes': 0, 'evals': 0}
        for name, src in (('note.hold', NOTE_HOLD_V1), ('note.merge', NOTE_MERGE_V1),
                          ('note.release', NOTE_RELEASE_V1), ('note.settle', NOTE_SETTLE_V1)):
            if name not in ways.defs:
                ways.define(name, src, {'author': 'engineer', 'seed': True})

    # -- Lifecore ---------------------------------------------------------------------------
    def _call(self, name: str, arg):
        """Evaluate the live version of a definition; None if there is none or it did not finish."""
        ex, _, _ = __import__('mengli_n.ways', fromlist=['lifecore']).lifecore()
        version = self.ways.head(name)
        if version < 1:
            return None
        self.cost['evals'] += 1
        res = self.ways._eval(self.ways._term(name, version), [arg])
        if res.status != ex.OutcomeStatus.OK:
            self.cost['failed_evals'] = self.cost.get('failed_evals', 0) + 1
            return None
        return res.outcome, version

    @staticmethod
    def _plain(v):
        """Lifecore values to Python (records come back as dict-like or tuples)."""
        if isinstance(v, (list, tuple)):
            return [Notes._plain(x) for x in v]
        return v

    # -- reading ----------------------------------------------------------------------------
    def offer_segments(self, tick: int, segments: list[dict]) -> None:
        """Host: the chunks of this tick's world bytes, each {offset, length, surprise, source,
        successor, long, key} (features on the CPU), in reading order; the host no longer sorts."""
        self.segments = [{**s, 'tick': tick} for s in segments]

    @staticmethod
    def consequence_key(anchors: dict) -> torch.Tensor:
        """The note's consequence key: mean of its RMS-normalised action, successor and long
        anchors (the source is deliberately left out: bisimulation, not deduplication)."""
        from mengli_n.address import _rms
        return torch.stack([_rms(anchors[k].float()) if float(anchors[k].norm()) > 0 else anchors[k].float()
                            for k in ('action', 'successor', 'long')]).mean(0)

    # -- proposals ----------------------------------------------------------------------------
    def propose(self, now: int, action_feature: torch.Tensor | None, situation: torch.Tensor | None = None) -> list[dict]:
        out = []
        if self.segments and situation is not None and all(s.get('key') is not None for s in self.segments):
            rec = self.index.address_keys(situation, torch.stack([s['key'] for s in self.segments]),
                                          len(self.segments), ('hold', now))
            self.segments = [self.segments[i] for i in rec['order']]  # addressing's order, not the host's
        if self.segments:
            mean = sum(float(s['surprise']) for s in self.segments) / len(self.segments)
            arg = {'mean': mean,
                   'segments': [{'index': i, 'surprise': float(s['surprise'])} for i, s in enumerate(self.segments)]}
            res = self._call('note.hold', arg)
            if res is not None:
                picked, version = res
                ok = isinstance(picked, list) and all(isinstance(i, int) and not isinstance(i, bool)
                                                      and 0 <= i < len(self.segments) for i in picked)
                if not ok:  # an ill-typed answer offers nothing
                    self.cost['rejected'] = self.cost.get('rejected', 0) + 1
                    picked = []
                for i in dict.fromkeys(picked):
                    seg = self.segments[int(i)]
                    text = f'→我：记住 拍={seg["tick"]} 偏移={seg["offset"]} 长={seg["length"]}'
                    out.append({'kind': 'note', 'op': 'hold', 'bytes': text.encode('utf-8'), 'segment': seg,
                                'definition': ('note.hold', version)})
        offers = 0
        for nid in self.fresh:  # each changed note looks once for a partner with equal consequences
            if offers >= self.max_merge_offers:
                break
            ra = self.records.get(nid)
            if ra is None or ra['slot'] is None:
                continue
            rec = self.index.address(self.consequence_key(ra['anchors']), ('note',), 2, ('merge', now, nid))
            partner = next((self.index.entry(rec['refs'][i])['note'] for i in (rec['order'] if rec else [])
                            if self.index.entry(rec['refs'][i])['note'] != nid), None)
            if partner is None:
                continue
            rb = self.records[partner]
            from mengli_n.address import anchor_cos
            sims = {k: anchor_cos(ra['anchors'][k], rb['anchors'][k]) for k in ('action', 'successor', 'long')}
            res = self._call('note.merge', {'action': sims['action'], 'successor': sims['successor'],
                                            'long': sims['long']})
            if res is None:
                continue
            decision, version = res
            if bool(self._get(decision, 'merge')):
                a, b = sorted((ra['id'], rb['id']))
                text = f'→我：合并 {a} {b}'
                out.append({'kind': 'note', 'op': 'merge', 'bytes': text.encode('utf-8'),
                            'pair': (a, b), 'sims': sims, 'definition': ('note.merge', version)})
                offers += 1
        self.fresh = []
        return out

    @staticmethod
    def _get(rec, key):
        if isinstance(rec, dict):
            return rec.get(key)
        get = getattr(rec, 'get', None)
        if get is not None:
            return get(key)
        return dict(rec).get(key)

    def _release_slot(self) -> int:
        free = [i for i, nid in enumerate(self.slot_of) if nid is None]
        if free:
            return free[0]
        arg = {'slots': [{'index': i, 'settled': bool(self.records[nid]['gains']) and not self.records[nid]['settle_at'],
                          'measured': bool(self.records[nid]['gains']),
                          'gain': float(self.records[nid]['gain']) if self.records[nid]['gains'] else None,
                          'issued': int(self.records[nid]['issued'])}
                         for i, nid in enumerate(self.slot_of)]}
        res = self._call('note.release', arg)
        idx = int(res[0]) if res is not None and res[0] is not None and int(res[0]) >= 0 else 0
        gone = self.slot_of[idx]
        self.history.append({'op': 'release', 'note': gone, 'slot': idx, 'tick': self.now,
                             'definition': ('note.release', res[1] if res else 0),
                             'unsettled': not self.records[gone]['gains']})
        self.records[gone]['slot'] = None
        self._retire(gone)
        self.slot_of[idx] = None
        self.cost['releases'] += 1
        return idx

    def _retire(self, note_id: int, inherited: bool = False, proxy_to: int | None = None) -> None:
        """A note out of the field keeps its record (addresses, lineage, gains) but not its
        features: the record stays small, so memory does not grow with the length of her life.
        A note is measured by masking it in the field, so measurements still due when it leaves
        can never come in this life: they are censored (R-029), recorded with the range of net
        gains measured so far on any note (an observed range, not a proven bound), never silently
        dropped and never scored 0. (A merge
        keeps its parents' unsettled choices in the child's lineage, so it censors nothing those
        choices still wait for.)"""
        rec = self.records[note_id]
        # A parent's own measurements can no longer be taken once it is merged: censored, always
        # (fix 12-25; they were silently dropped when the parent had no gains). Its choices may still
        # be paid from the child's measurements, but only as a recorded proxy (``proxy_to``).
        if rec['settle_at']:
            rec['censored'] = {'tick': self.now, 'missing': len(rec['settle_at']),
                               'observed_range': tuple(self.net_range) if self.net_range else None,
                               'proxy_to': proxy_to if inherited else None}
            self.cost['censored'] = self.cost.get('censored', 0) + len(rec['settle_at'])
            self.history.append({'op': 'censor', 'note': note_id, 'tick': self.now, **rec['censored']})
        rec['anchors'] = None
        rec['settle_at'] = []
        self.index.drop(f'note:{note_id}')

    def _schedule(self, now: int) -> dict:
        res = self._call('note.settle', {'now': now})
        rec = res[0] if res is not None else None
        try:
            at = [int(a) for a in rec['at']]
            rate, probe = float(rec['rate']), int(rec['probe'])
            assert at == sorted(at) and all(a > 0 for a in at) and 0 < probe <= 4096
        except Exception:  # an ill-typed answer: measure once, late, at no value
            self.cost['rejected'] = self.cost.get('rejected', 0) + 1
            at, rate, probe = [8], 0.0, 256
        return {'settle_at': [now + a for a in at], 'rate': rate, 'probe': probe,
                'settle_def': ('note.settle', res[1] if res else 0)}

    # -- execution (only the chosen candidate) ------------------------------------------------
    def execute(self, now: int, cand: dict) -> dict:
        """Apply a chosen change; returns {changed: [slot, ...], note: id} for the body to refresh."""
        self.now = now
        if cand['op'] == 'hold':
            seg = cand['segment']
            slot = self._release_slot()
            act = seg.get('action')
            act = act.float().cpu() if act is not None else torch.zeros(self.width)
            rec = {'id': self.next_id, 'version': 1, 'slot': slot, 'origin': 'hold', 'issued': now,
                   'members': [(seg['tick'], seg['offset'], seg['length'], 'obs')],
                   'anchors': {'source': seg['source'], 'action': act,
                               'successor': seg['successor'], 'long': seg['long']},
                   'credit_ticks': [now], 'gains': [], 'gain': None, 'definition': cand['definition'],
                   **self._schedule(now)}
            self.next_id += 1
            self.cost['holds'] += 1
        else:  # merge
            ia, ib = cand['pair']
            ra, rb = self.records[ia], self.records[ib]
            slot = ra['slot']
            self.slot_of[rb['slot']] = None  # the freed slot
            freed = rb['slot']
            rb['slot'] = None
            n_a, n_b = len(ra['members']), len(rb['members'])
            anchors = {k: (ra['anchors'][k] * n_a + rb['anchors'][k] * n_b) / (n_a + n_b) for k in ANCHORS}
            # parents that never got an outcome pass their choices on: the merged note's
            # settlements credit them too (lineage), so a merge never swallows a choice's outcome
            inherited = [t for r in (ra, rb) if not r['gains'] for t in r['credit_ticks']]
            rec = {'id': self.next_id, 'version': 1, 'slot': slot, 'origin': 'merge', 'issued': now,
                   'members': ra['members'] + rb['members'], 'parents': [ia, ib], 'anchors': anchors,
                   'credit_ticks': [now] + inherited, 'inherited_ticks': inherited, 'gains': [], 'gain': None,
                   'definition': cand['definition'], **self._schedule(now)}
            self.next_id += 1
            self.cost['merges'] += 1
            self.history.append({'op': 'free', 'slot': freed, 'tick': now, 'note': ib})
            ra['slot'] = None
            self._retire(ia, inherited=not ra['gains'], proxy_to=rec['id'])
            self._retire(ib, inherited=not rb['gains'], proxy_to=rec['id'])
        if self.slot_of[slot] is not None:
            self.records[self.slot_of[slot]]['slot'] = None
        self.slot_of[slot] = rec['id']
        self.records[rec['id']] = rec
        self.index.put(f"note:{rec['id']}", 'note', self.consequence_key(rec['anchors']), note=rec['id'], protected=True)
        self.fresh.append(rec['id'])
        self.history.append({'op': cand['op'], 'note': rec['id'], 'slot': slot, 'tick': now,
                             'definition': cand['definition']})
        changed = [slot] + ([freed] if cand['op'] == 'merge' else [])
        return {'changed': changed, 'note': rec['id']}

    # -- derived tensors -----------------------------------------------------------------------
    def tensors(self, device) -> dict:
        """The field's workset, derived from the records only."""
        anchors = torch.zeros(4, self.slots, self.width)
        valid = torch.zeros(self.slots, dtype=torch.bool)
        ids = torch.zeros(self.slots, dtype=torch.long)
        versions = torch.full((self.slots,), -1, dtype=torch.long)
        for i, nid in enumerate(self.slot_of):
            if nid is None:
                continue
            rec = self.records[nid]
            for j, k in enumerate(ANCHORS):
                anchors[j, i] = rec['anchors'][k]
            valid[i], ids[i], versions[i] = True, rec['id'], rec['version']
        return {'anchors': anchors.to(device), 'valid': valid.to(device), 'slots_id': ids.to(device),
                'versions': versions.to(device)}

    def _live(self) -> list[dict]:
        """Records in the field, in record order (ids ascend with insertion). Reads ``slot_of``
        only: at most ``slots`` records per tick, whatever the length of her life (R-016)."""
        return [self.records[nid] for nid in sorted(n for n in self.slot_of if n is not None)]

    def due(self, now: int) -> list[dict]:
        """Live notes with a measurement due now."""
        return [r for r in self._live() if r['settle_at'] and now >= r['settle_at'][0]]

    def pending_ticks(self) -> set:
        """Choice ticks whose outcome may still come (the body keeps their issue records)."""
        return {t for r in self._live() if r['settle_at'] for t in r['credit_ticks']}

    def settle(self, note_id: int, gain_nats: float, control_nats: float, probe_bytes: int) -> float:
        """One measurement: gain = loss masked - loss present; control = loss with a same-time
        stand-in note - loss present. Net = gain - control (what this note adds over any note)."""
        rec = self.records[note_id]
        net = gain_nats - control_nats
        rec['gains'].append({'tick': self.now, 'gain': gain_nats, 'control': control_nats, 'net': net})
        rec['gain'] = net
        self.net_range = [min(self.net_range[0], net), max(self.net_range[1], net)] if self.net_range else [net, net]
        rec['settle_at'] = rec['settle_at'][1:]
        self.cost['settle_bytes'] += 3 * probe_bytes
        self.history.append({'op': 'settle', 'note': note_id, 'gain': gain_nats, 'control': control_nats,
                             'net': net, 'tick': self.now})
        return net

    # -- persistence ---------------------------------------------------------------------------
    def state(self) -> dict:
        return {'records': self.records, 'history': self.history, 'slot_of': self.slot_of,
                'next_id': self.next_id, 'cost': self.cost, 'net_range': self.net_range, 'fresh': list(self.fresh)}

    def load(self, st: dict) -> None:
        self.records, self.history = st['records'], st['history']
        self.slot_of, self.next_id, self.cost = st['slot_of'], st['next_id'], st['cost']
        self.net_range = st['net_range']
        self.fresh = list(st.get('fresh', []))
