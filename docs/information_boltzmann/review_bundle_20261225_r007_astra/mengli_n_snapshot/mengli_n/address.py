"""Common content addressing (R007, fill.v1 design v3; engineer seed, ledger 36-40).

One index, one scoring relation, one sampler. Ways, notes, experience segments and parameter
slots are entries addressed by the same function; the definitions that use it (fill, reopen,
note.hold, note.merge) are versioned Lifecore programs that only pass entry handles, never
tensors (value_to_dict would turn tensors into lists).

Storage (design 2.1, 7.2):
* **experience ring** - word segments of the public bytes she was shown (tag words included),
  first in, first out. Capacity from the membrane's byte bound, not from measured traffic:
  S <= tick_bytes/2 segments per tick, C >= S*(D+1) keeps every task line until its deadline
  (lean/CGBAxioms/reviews/IndexCapacity.lean). Evictions are counted, never silent.
* **store** - ways and notes. Protected from the ring for now (not a permanent principle: they
  are addressable entries, so condensing, merging, releasing, regenerating and internalising
  them later go through this same address, ledger 40).

Keys (design 2.1, body review must 5): byte positions, not character positions; the hidden
vector at forward position p has read input byte p, which is data[p-1] (the pending byte comes
first), so "having read byte e" is position e+1. A segment ending on the last byte of an
observation is keyed at position 0 of the next read (its input is that pending byte).

Scoring (design 2.2, must 1/6): s(q,k) = cos(q,k)/tau + q^ U diag(1 + W q^) V^T k^, q^ and k^
RMS-normalised. U = 0, V small random, W = 0: the initial score is the trunk's cosine and dU != 0.
Sampling (must 8): Gumbel-top-k without replacement inside a pinned shortlist (must 3); the
log-probability is Plackett-Luce over the shortlist, recomputed at replay by the same function.
Scoring runs on the CPU in float32 with fixed shapes (must 10).
"""
from __future__ import annotations

import hashlib
import re

import torch

TAGGED = re.compile(r'【([^】]*)】([^\n]*)\n?')
WORD = re.compile(r'[^\s.,;:!?"«»()：。，→【】［］…]+')


def derived_seed(*parts) -> int:
    """Independent generator seed from (seed, tick, stage, way, slot, path...): a hash, so it never
    collides with the linear seeds of _speak and _choose (body review must 10)."""
    h = hashlib.sha256(repr(parts).encode('utf-8')).digest()
    return int.from_bytes(h[:8], 'little') & 0x7FFFFFFFFFFFFFFF


def segments(obs: bytes) -> list[dict]:
    """Word segments of the tagged lines in ``obs`` with byte offsets [start, end) into ``obs``.
    Tag words and body words alike; the membrane's own lines are segmented too (they are facts
    she reads). Character offsets are mapped to byte offsets through the UTF-8 encoding."""
    text = obs.decode('utf-8', 'replace')
    byte_at = [0]
    for ch in text:
        byte_at.append(byte_at[-1] + len(ch.encode('utf-8')))
    out = []
    for m in TAGGED.finditer(text):
        line = {'tag': m.group(1), 'line_start': byte_at[m.start()], 'line_end': byte_at[m.end()]}
        for part, base in ((1, m.start(1)), (2, m.start(2))):
            for w in WORD.finditer(m.group(part)):
                s, e = base + w.start(), base + w.end()
                out.append({'text': w.group(0), 'start': byte_at[s], 'end': byte_at[e],
                            'in_tag': part == 1, **line})
    return out


class Relation(torch.nn.Module):
    """The revisable part of the score: low rank, gated by the query (content-dependent quotient)."""

    def __init__(self, d: int, rank: int = 16, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(derived_seed('relation-init', seed))
        self.U = torch.nn.Parameter(torch.zeros(d, rank))
        self.V = torch.nn.Parameter(torch.randn(d, rank, generator=gen) / d ** 0.5)
        self.W = torch.nn.Parameter(torch.zeros(rank, d))

    def forward(self, qn: torch.Tensor, kn: torch.Tensor) -> torch.Tensor:
        """qn [d], kn [n, d] (both RMS-normalised) -> [n] plastic term."""
        gate = 1. + self.W @ qn
        return (kn @ self.V) @ (gate * (self.U.t() @ qn))


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()


def score(rel: Relation, q: torch.Tensor, keys: torch.Tensor, tau: float) -> torch.Tensor:
    """The one scoring function used at issue and at replay (must 3)."""
    qn, kn = _rms(q.float()), _rms(keys.float())
    cos = (kn @ qn) / (kn.norm(dim=-1) * qn.norm() + 1e-6)
    return cos / tau + rel(qn, kn)


def anchor_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine of two anchors; two absent acts (zero features: she only read) are the same act."""
    na, nb = float(a.norm()), float(b.norm())
    if na == 0. and nb == 0.:
        return 1.0
    if na == 0. or nb == 0.:
        return 0.0
    return float((a.float() @ b.float()) / (na * nb))


def plackett_luce_logp(logits: torch.Tensor, order: list[int]) -> torch.Tensor:
    """Log-probability of drawing ``order`` (indices into logits) without replacement."""
    total = logits.new_zeros(())
    removed: list[int] = []
    for i in order:
        mask = torch.ones(len(logits), dtype=torch.bool)
        if removed:
            mask[removed] = False
        total = total + logits[i] - torch.logsumexp(logits[mask], 0)
        removed.append(i)
    return total


class Index:
    """Experience ring plus store; one ``address`` over both."""

    def __init__(self, d: int, *, capacity: int = 48_800, shortlist: int = 64, rank: int = 16,
                 tau: float = 0.1, seed: int = 0, lr: float = 1e-3, line_context: bool = True):
        self.d, self.capacity, self.shortlist, self.tau, self.seed = d, capacity, shortlist, tau, seed
        # line_context (fill.v2, C2 attribution 12-25): a word's key at its last byte has read only
        # its left context, so same-line binding ("whose task", "what is asked") cannot be in it.
        # The key becomes rms(word key) + rms(line-end key): the line's last segment has read the
        # whole line. A line whose last segment is still pending waits whole for the next read.
        self.line_context = line_context
        self.keys = torch.zeros(capacity, d)
        self.meta: list[dict | None] = [None] * capacity
        self.write = 0                       # next ring slot
        self.count = 0                       # entries ever written to the ring
        self.evicted = 0                     # ring entries overwritten (reported, never silent)
        self.store: dict[str, dict] = {}     # handle -> {kind, key, ...} for ways and notes
        self.pending: dict | None = None     # a segment ending on the last byte, keyed next read
        self.relation = Relation(d, rank, seed)
        self.opt = torch.optim.Adam(self.relation.parameters(), lr=lr)
        self.cost = {'scored': 0, 'addresses': 0, 'replays': 0}

    # -- writing ------------------------------------------------------------------------------
    def add_segments(self, tick: int, obs: bytes, hidden: torch.Tensor, *, extra: dict | None = None) -> list[int]:
        """Key the segments of ``obs`` from the per-position hidden vectors of the forward that read
        it (``hidden[p]`` has read obs[p-1]; position 0 has read the previous pending byte).
        Returns the ring slots written. ``extra`` is merged into each entry's metadata."""
        hidden = hidden.detach().float().cpu()
        slots = []
        if self.pending is not None:  # keyed at position 0: its last byte was the pending one
            pend, self.pending = self.pending, None
            if not self.line_context:
                slots.append(self._ring(hidden[0], pend))
            else:
                slots += self._ring_line(pend['entries'], pend['keys'] + [hidden[0]])
        lines: dict[int, list] = {}
        for seg in segments(obs):
            lines.setdefault(seg['line_start'], []).append({'kind': 'span', 'tick': tick, **seg, **(extra or {})})
        for line in lines.values():
            done = [e for e in line if e['end'] < len(obs)]
            keys = [hidden[e['end']] for e in done]
            if not self.line_context:
                slots += [self._ring(k, e) for k, e in zip(keys, done)]
                if len(done) < len(line):
                    self.pending = line[-1]
                continue
            if len(done) < len(line):  # the line ends on the last byte: wait whole
                self.pending = {'entries': line, 'keys': keys}
                continue
            slots += self._ring_line(line, keys)
        return slots

    def _ring_line(self, entries: list, keys: list) -> list[int]:
        end = _rms(keys[-1])
        return [self._ring(_rms(k) + end, e) for k, e in zip(keys, entries)]

    def _ring(self, key: torch.Tensor, entry: dict) -> int:
        slot = self.write
        if self.meta[slot] is not None:
            self.evicted += 1
        self.keys[slot] = key
        self.meta[slot] = entry
        self.write = (self.write + 1) % self.capacity
        self.count += 1
        return slot

    def put(self, handle: str, kind: str, key: torch.Tensor, **meta) -> None:
        """A way or a note. Being in the store means not being overwritten by the ring; whether it
        stays is an entry state (``protected``), not a property of its kind (R007 design 4: way
        protection is a current measure; release, merging and regeneration stay open)."""
        self.store[handle] = {'kind': kind, 'key': key.detach().float().cpu(), 'protected': True,
                              'draws': 0, 'drawn': None, **meta}

    def drop(self, handle: str) -> None:
        self.store.pop(handle, None)

    # -- addressing ---------------------------------------------------------------------------
    def _pool(self, kinds: tuple) -> tuple[torch.Tensor, list]:
        refs, keys = [], []
        if 'span' in kinds:  # the ring fills in order, so its live slots are its first min(count, capacity)
            n = min(self.count, self.capacity)
            refs += [('ring', i) for i in range(n)]
            keys.append(self.keys[:n])
        for h, e in self.store.items():
            if e['kind'] in kinds:
                refs.append(('store', h))
                keys.append(e['key'][None])
        return (torch.cat(keys) if keys else torch.zeros(0, self.d)), refs

    def entry(self, ref) -> dict:
        where, at = ref
        return self.meta[at] if where == 'ring' else self.store[at]

    @torch.no_grad()
    def address(self, q: torch.Tensor, kinds: tuple, k: int, seed_parts: tuple) -> dict | None:
        """Sample ``k`` entries of the given kinds. Returns a record with the pinned shortlist
        (references and keys: the issue inputs), the drawn order and its log-probability."""
        keys, refs = self._pool(kinds)
        return self._draw(q, keys, refs, k, seed_parts)

    @torch.no_grad()
    def address_keys(self, q: torch.Tensor, keys: torch.Tensor, k: int, seed_parts: tuple) -> dict | None:
        """The same draw over explicitly given keys (references are their positions): candidates
        that are not (yet) index entries, e.g. this tick's chunks offered for holding."""
        return self._draw(q, keys.float().cpu(), list(range(len(keys))), k, seed_parts)

    def _draw(self, q, keys, refs, k, seed_parts):
        if not refs:
            return None
        q = q.detach().float().cpu()
        s = score(self.relation, q, keys, self.tau)
        self.cost['scored'] += len(refs)
        self.cost['addresses'] += 1
        top = torch.topk(s, min(self.shortlist, len(refs))).indices.tolist()  # not differentiated
        logits = s[top]
        gen = torch.Generator().manual_seed(derived_seed(self.seed, *seed_parts))
        gumbel = -torch.log(-torch.log(torch.rand(len(top), generator=gen).clamp_min(1e-12)))
        order = torch.argsort(logits + gumbel, descending=True)[:min(k, len(top))].tolist()
        for i in order:  # store entries remember being drawn (a reading for release, not a score)
            ref = refs[top[i]]
            if isinstance(ref, tuple) and ref[0] == 'store':
                e = self.store[ref[1]]
                e['draws'] += 1
                e['drawn'] = seed_parts[1] if len(seed_parts) > 1 else None
        return {'refs': [refs[i] for i in top], 'keys': keys[top].clone(), 'q': q.clone(),
                'order': order, 'logp': float(plackett_luce_logp(logits, order)),
                'scores': logits.tolist()}

    def replay_logp(self, record: dict, q: torch.Tensor | None = None) -> torch.Tensor:
        """Today's log-probability of the recorded draw over the pinned shortlist, with gradient to
        the relation (and to ``q`` when a query recomputed with gradient is given)."""
        self.cost['replays'] += 1
        q = record['q'] if q is None else q.float().cpu()
        return plackett_luce_logp(score(self.relation, q, record['keys'], self.tau), record['order'])

    # -- persistence --------------------------------------------------------------------------
    def state(self) -> dict:
        return {'keys': self.keys.clone(), 'meta': list(self.meta), 'write': self.write, 'count': self.count,
                'evicted': self.evicted, 'store': {h: dict(e) for h, e in self.store.items()},
                'pending': self.pending, 'relation': {k: v.clone() for k, v in self.relation.state_dict().items()},
                'opt': self.opt.state_dict(), 'cost': dict(self.cost),
                'config': {'capacity': self.capacity, 'shortlist': self.shortlist, 'tau': self.tau, 'seed': self.seed,
                           'line_context': self.line_context}}

    def load(self, st: dict) -> None:
        if st['config']['capacity'] != self.capacity:
            raise ValueError('index capacity differs from the saved one')
        self.keys.copy_(st['keys'])
        self.meta = list(st['meta'])
        self.write, self.count, self.evicted = st['write'], st['count'], st['evicted']
        self.store = {h: dict(e) for h, e in st['store'].items()}
        self.pending = st['pending']
        self.relation.load_state_dict(st['relation'])
        self.opt.load_state_dict(st['opt'])
        self.cost = dict(st['cost'])
        self.shortlist, self.tau, self.seed = st['config']['shortlist'], st['config']['tau'], st['config']['seed']
        if st['config'].get('line_context', False) != self.line_context:
            raise ValueError('index key form (line context) differs from the saved one')

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(self.keys.numpy().tobytes())
        h.update(repr((self.meta, self.write, self.count, self.evicted, self.pending,
                       sorted((k, {a: b for a, b in v.items() if a not in ('key', 'slot_keys')})
                              for k, v in self.store.items()))).encode('utf-8'))
        for k, v in sorted(self.store.items()):
            h.update(v['key'].numpy().tobytes())
            for sk in v.get('slot_keys') or []:
                h.update(sk.numpy().tobytes())
        for v in self.relation.state_dict().values():
            h.update(v.detach().numpy().tobytes())
        return h.hexdigest()[:16]
