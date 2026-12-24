"""MengLi-N, stage N0: one trunk reads, speaks and learns through the exam's byte boundary.

Spec: main repository, kernel spec section 22 (with 22.8). One generator (the inherited 16351
TableGDN trunk), one learning target (the world's bytes), one optimizer step per tick. Her own
bytes advance the state without gradient and are never a prediction target.

The trunk's H-Net chunker carries one streaming state through the whole life. Measured 12-24: with
that state, reading 2 KiB in chunks of 128, 16 or 1 byte gives the same loss (1.812 nats/byte), so
reading and byte-by-byte speaking are one computation; without the chunker the held-out loss rises
from 1.962 to 2.320 nats/byte, so it stays.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mengli_n.received import Received

SNAPSHOT = Path('D:/mengli-oldbody-exam-20261224/source_16351/body/last.pt.gz')
LOADER = Path('D:/ib-project-temp/oldbody_inventory_20261224/scripts/min_lm_loader.py')
SPOOL = Path('E:/mengli-runs/mengli_n/spool')
NEWLINE = 10
PEEK = b'\x00'  # a one-byte placeholder: feeds only the pending byte; its own value is never read
STREAM_FIELDS = ('has_prev', 'prev_k', 'prev_z_bar', 'prev_inc', 'steps', 'boundaries')
CHOICE_RULE = 'choose.v1'  # the host's choice rule (value, then seeded ties); bumped when it changes (R-002)


def _guard_protected_originals() -> None:
    """Never open the F: originals (CLAUDE.md section 5)."""
    def hook(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            text = os.fsdecode(args[0]).replace('\\', '/').lower()
            if text.startswith('f:/') or '/f:/' in text:
                raise PermissionError(f'protected original: {args[0]}')
    sys.addaudithook(hook)


def _loader():
    if 'min_lm_loader' in sys.modules:
        return sys.modules['min_lm_loader']
    spec = importlib.util.spec_from_file_location('min_lm_loader', LOADER)
    module = importlib.util.module_from_spec(spec)
    sys.modules['min_lm_loader'] = module
    spec.loader.exec_module(module)
    return module


def _newborn_body(lm_module, lm, seed: int):
    """A body with 16351's architecture and none of its learning (same constructors as the loader)."""
    torch.manual_seed(seed)
    cfg, old = lm.config, lm.body
    spec = cfg['native_body']
    base = lm_module.GatedDeltaNetLM(**spec['backbone'])
    body = lm_module.TableGDN(base, True, inject_layer=spec['byte_table_layer'])
    coev = cfg.get('past_present_coevolution')
    if coev is not None and getattr(old, 'coevolution', None) is not None:
        enc = torch.nn.Linear(lm.encoder.in_features, lm.encoder.out_features, bias=lm.encoder.bias is not None)
        field = lm_module.PastPresentField(int(old.coevolution.anchors.shape[-1]), int(lm.encoder.out_features),
                                           int(coev['slots']), int(coev['rank']))
        field.candidate_limit = coev.get('candidate_limit', field.slots)
        field.baseline_slots = coev.get('baseline_slots', field.slots)
        field.admission = coev.get('admission', 'legacy')
        owner = type('_Owner', (), {})()
        owner.encoder = enc
        owner.memory = lm_module.SimpleNamespace(_read_credit_active=False, read_credit_enabled=False)
        body.coevolution = field
        body._coev_owner_strong = owner
        body._coev_owner = lm_module.weakref.ref(owner)
    h = cfg.get('hnet_chunking')
    if h is not None:
        body.hnet_chunker = lm_module.HNetDynamicChunker(
            base.d, enc_layers=h['enc_layers'], dec_layers=h['dec_layers'], target_ratio=h['target_ratio'],
            ratio_loss_weight=h['ratio_loss_weight'], min_seq_len=h.get('min_seq_len', 1),
            router_scale=h.get('router_scale', 6.0), router_thresh_init=h.get('router_thresh_init', 0.25))
    return body


TRUNK_CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'trunk_16351_config.json'
# The fast arm (user 12-22, two speeds): the same architecture and the same life (membrane, notes,
# ways, settlement), a much smaller trunk, born new. Life laws are searched here in minutes per
# life and confirmed on the 16351 trunk; a law that only holds on the large trunk is a finding too.
SMALL = {'d': 128, 'layers': 10, 'heads': 4, 'mlp_hidden': 384, 'enc_layers': 2, 'dec_layers': 2,
         'slots': 16, 'rank': 16, 'latent': 64}


def _small_body(lm_module, seed: int, size: dict):
    """A newborn trunk of 16351's architecture scaled down; no checkpoint is opened."""
    import json
    torch.manual_seed(seed)
    cfg = json.loads(TRUNK_CONFIG.read_text(encoding='utf-8'))
    spec, coev, h = cfg['native_body'], cfg['past_present_coevolution'], cfg['hnet_chunking']
    bb = dict(spec['backbone'], d=size['d'], layers=size['layers'], heads=size['heads'],
              mlp_hidden=size['mlp_hidden'])
    base = lm_module.GatedDeltaNetLM(**bb)
    body = lm_module.TableGDN(base, True, inject_layer=spec['byte_table_layer'])
    enc = torch.nn.Linear(size['d'], size['latent'])
    field = lm_module.PastPresentField(size['d'], size['latent'], size['slots'], size['rank'])
    field.candidate_limit = field.baseline_slots = size['slots']
    field.admission = coev.get('admission', 'legacy')
    owner = type('_Owner', (), {})()
    owner.encoder = enc
    owner.memory = lm_module.SimpleNamespace(_read_credit_active=False, read_credit_enabled=False)
    body.coevolution = field
    body._coev_owner_strong = owner
    body._coev_owner = lm_module.weakref.ref(owner)
    body.hnet_chunker = lm_module.HNetDynamicChunker(
        base.d, enc_layers=size['enc_layers'], dec_layers=size['dec_layers'], target_ratio=h['target_ratio'],
        ratio_loss_weight=h['ratio_loss_weight'], min_seq_len=h.get('min_seq_len', 1),
        router_scale=h.get('router_scale', 6.0), router_thresh_init=h.get('router_thresh_init', 0.25))
    state = torch.zeros(size['layers'], 1, base.layers[0].state_size + size['slots'] * size['rank'])
    return body, state


def _clone(value):
    return value.detach().clone() if torch.is_tensor(value) else value


class MengLiN:
    """Byte-in, byte-out body: ``step(obs) -> output`` plus ``save``, ``restore``, ``probe``."""

    uses_cuda = True

    def __init__(self, *, checkpoint: str = str(SNAPSHOT), seed: int = 0, lr: float = 3e-4,
                 clip: float = 1.0, chunk: int = 512, max_output: int = 128, temperature: float = 1.0,
                 device: str = 'cuda', fresh: bool = False, credit: bool = False, k: int = 1,
                 window: int = 80, value_lr: float = 1e-3, ratio_clip: float = 0.2,
                 ways: bool = False, silence: bool = False, credit_mode: str | None = None,
                 explore: float = 0.0, notes: bool = False, small: dict | bool | None = None,
                 fused: bool = True, key_layer: str = 'l28_in', index_capacity: int = 48_800,
                 shortlist: int = 64, tau: float = 0.1, cost_share: float = 0.0, line_context: bool = True):
        _guard_protected_originals()
        lm_module = _loader()
        from scripts.ib_local.hnet_chunking import HNetStepState  # importable once the loader pinned the tree
        # Fused recurrence (infra 12-22): the per-position loop of every Gated DeltaNet layer runs
        # inside one Triton kernel, same mathematics step for step (tests/test_fast_gdn.py: outputs,
        # states, diagnostics and all gradients within 2e-4 relative of the loop, budget binding or
        # not). Declared tolerance; fused=False restores the original loop for comparison.
        from scripts.ib_local.gated_deltanet import GatedDeltaNetLayer
        from mengli_n import fast_gdn
        (fast_gdn.install if fused and device != 'cpu' else lambda cls: fast_gdn.uninstall())(GatedDeltaNetLayer)
        SPOOL.mkdir(parents=True, exist_ok=True)
        self.small = None
        if small:  # the fast arm: no checkpoint opened, nothing inherited
            self.small = dict(SMALL, **(small if isinstance(small, dict) else {}))
            built, state0 = _small_body(lm_module, seed, self.small)
            lm = lm_module.SimpleNamespace(body=built, table=None, recurrent=state0)
            fresh = False  # already a newborn; the 16351 newborn path below does not apply
        else:
            lm, _ = lm_module.load_minimal_lm(Path(checkpoint), device=device, spool_dir=SPOOL)
        self.body, self.table, self.device = lm.body.to(device), lm.table, torch.device(device)
        if self.small:
            self.body._coev_owner_strong.encoder.to(device)
            lm.recurrent = lm.recurrent.to(device)
        self.fresh = fresh
        self.inherited_buffers = []  # provenance audit: learned products that are not parameters
        if fresh:  # the same-architecture newborn arm: built anew from the same configuration
            self.body = _newborn_body(lm_module, lm, seed).to(self.device)
            owner = getattr(self.body, '_coev_owner_strong', None)
            if owner is not None:  # a plain Python owner: Module.to() does not reach its encoder
                owner.encoder.to(self.device)
            lm.recurrent = torch.zeros_like(lm.recurrent)
            # Nothing learned by 16351 is loaded: parameters, buffers (incl. the co-evolution field's
            # archive slots and the H-Net router threshold), the field's encoder and the byte table
            # (replaced by a uniform prior in _prior). Astra 12-25: initialise once, then choose
            # what to load, instead of zeroing field by field.
        self.body.eval()  # no dropout anywhere; gradients still flow
        field = getattr(self.body, 'coevolution', None)
        if field is not None and fused and device != 'cpu':
            # 16351's own fused one-byte exchange kernel (coev_decode_fused.py), used only for no-grad
            # one-byte decoding; checked 12-22 against the eager exchange: max logit difference 7.6e-6
            # over 24 bytes with live slots; 44 -> 25 ms per byte.
            field._decode_fused_exchange = True
        self.stream = HNetStepState()
        self.stream.observation_length = 1 << 20  # always stream: same chunking for reading and speaking
        self.body._hnet_step_state = self.stream
        self.body._decode_no_diagnostics = True
        self.state = lm.recurrent.detach().clone()
        self.params = [p for p in self.body.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(self.params, lr=lr)
        self.seed, self.clip, self.chunk = seed, clip, chunk
        self.max_output, self.temperature = max_output, temperature
        self.table_logp = lm_module.frozen_table_logp
        self.reach = max(int(o) for o in self.table.orders) + 1 if self.table is not None else 1
        self.context = bytearray(b'\n')  # recent stream, for the frozen byte table
        self.context_keep = 4096
        self.tick = 0
        # N1 (spec 22.8 items 1-2). credit=False, k=1 is the N-CE arm ("16351-ordinary").
        self.credit, self.k, self.window, self.ratio_clip = credit, k, window, ratio_clip
        self.value = torch.nn.Linear(self.body.base.d, 1).to(self.device)
        torch.nn.init.zeros_(self.value.weight); torch.nn.init.zeros_(self.value.bias)
        self.vopt = torch.optim.Adam(self.value.parameters(), lr=value_lr)
        self.changes: dict[int, dict] = {}  # world tick -> one generated output and how it was issued
        self.settled: set = set()           # (consequence id, generation id): paid once
        self.received = Received()  # settlement facts she has received (R-001)
        # Spec 22.13: ways (versioned Lifecore definitions formed from demonstrated acts) offer
        # candidates at the same choice point; silence is a candidate too. Off: the N-CE/N1 arms.
        self.silence = silence or ways
        self.ways = None
        self.index = None
        if ways:
            from mengli_n.ways import Ways
            from mengli_n.address import Index
            self.ways = Ways()
            # R007 common content addressing (design 2): one index over her public experience and
            # her ways; keys from one byte-level position of the learning forward (``key_layer``,
            # chosen by calibration C2); capacity from the membrane's byte bound (IndexCapacity.lean).
            self.key_layer = key_layer
            self.index = Index(self.body.base.d, capacity=index_capacity, shortlist=shortlist, tau=tau, seed=seed,
                               line_context=line_context)
            self._situation = None       # this tick's situation key (mean of new tagged-segment keys)
            self._situation_pos: list = []
            self._pre_tick = None        # the state before this tick's bytes (replay of a fill draw, I1)
            self._ways_unkeyed: list = []  # ways formed but not yet keyed (a part ended on the last byte)
            self._recent_slots: dict = {}  # tick -> ring slots of that tick's segments (last two ticks)
        # Spec 22.19 with the three-review verdict (12-22): the co-evolution field's slots become
        # her notes (records she holds, merges and releases; tensors derived from the records).
        # Inherited 16351 slots are old-coordinate knowledge (22.12) and are masked in both arms.
        # The field's encoder joins the trained parameters (it was outside the optimizer).
        self.notes = None
        self.internal_act = b''
        self._segments: list = []
        self._act_feature = None
        self._note_values: list = []
        field = getattr(self.body, 'coevolution', None)
        if notes:
            if self.ways is None or field is None:
                raise ValueError('notes need the ways definition store and the co-evolution field')
            from mengli_n.notes import Notes
            self.notes = Notes(self.ways, slots=field.slots, width=int(field.anchors.shape[-1]), index=self.index)
            self._apply_notes(changed=list(range(field.slots)))
            owner = self.body._coev_owner()
            enc = [p for p in owner.encoder.parameters() if p.requires_grad]
            self.params += enc
            self.opt.add_param_group({'params': enc})
            # Body review 12-22: Adam's first steps follow the sign, not the size, of an outcome, so
            # the exchange rate between nats and obligations had no effect. With notes the value
            # readout learns by plain gradient descent (floor: base learning rule; rate in note.settle).
            self.vopt = torch.optim.SGD(self.value.parameters(), lr=0.05)
        # Chunk 512 (T1, 12-22, GTX 1650): reading 1600 bytes with gradient takes 2.2 s instead of
        # 7.2-9.5 s at chunk 128; the loss is identical (3.30609 nats/byte) and the gradient differs
        # by 0.42 % (relative norm), fewer chunk cuts. Declared tolerance; earlier runs used 128.
        self.chosen_from: list = []  # per tick: which source the chosen output came from
        # 'window' (N1, frozen reference): every output while a task was open gets its outcome.
        # 'chain' (spec 22.14.11 C.2): an outcome goes only to the choices on the actual chain of
        # the act that settled it (issue, chained acts, the reopen that formed its way); an
        # outcome with no settling act (expiry, silence) has no proven participant.
        self.credit_mode = credit_mode or ('chain' if ways else 'window')
        # Bounded exploration at the choice of a whole act (spec 22.16.3 item 2): with probability
        # `explore` the choice ignores the readout, draws a source uniformly, then a candidate in
        # it (identical bytes count once), from the same replayable generator; recorded.
        self.explore = explore
        # choose (R007, integration review I2): her exploration rate and the exchange rate of
        # compute into outcome units live in one versioned definition, seeded from the constructor.
        # cost_share: the mean chosen act's marginal GPU seconds is worth this fraction of a ±1
        # outcome, i.e. λ = cost_share / (running mean marginal seconds of chosen acts), recorded.
        self.cost_share = cost_share
        self._act_cost = [0., 0]  # sum and count of chosen acts' marginal seconds (the λ denominator)
        self.settled_costs: list = []  # per settled choice this tick: reward, λ, seconds (read by the runner)
        if self.ways is not None and 'choose' not in self.ways.defs:
            self.ways.define('choose', f'(fn (x) (record "explore" {float(explore)!r} "cost_share" {float(cost_share)!r}))',
                             {'author': 'engineer', 'note': 'seed: exploration and the compute exchange rate (R007 I2)'})
        if self.credit_mode == 'chain' and self.ways is None:
            raise ValueError('chain credit reads the issue chain kept by ways')
        # Per-stage wall clock (R007, integration review I5): the cost columns of the autocatalysis
        # account are computed from these, so they are a hard prerequisite of the long life. Each
        # stage ends with a device synchronisation (measured, not estimated); the stages of one
        # tick sum to its step wall clock up to the meter's own overhead (``last_timing['other']``).
        self.last_timing: dict = {}
        self.unattributed: dict = {}  # task id -> reason no choice was credited
        self.estimated: set = set()   # (task, tick): value-only estimates, never proven contribution

    # -- streaming state ------------------------------------------------------
    def _stream_get(self) -> dict:
        return {k: _clone(getattr(self.stream, k)) for k in STREAM_FIELDS}

    def _stream_set(self, saved: dict) -> None:
        for k in STREAM_FIELDS:
            v = saved[k]
            setattr(self.stream, k, v.to(self.device) if torch.is_tensor(v) else v)

    def _branch(self) -> dict:
        return {'state': self.state.clone(), 'context': bytearray(self.context), 'stream': self._stream_get()}

    @staticmethod
    def _copy(saved: dict) -> dict:
        return {'state': saved['state'].clone(), 'context': bytearray(saved['context']),
                'stream': {k: _clone(v) for k, v in saved['stream'].items()}}

    def _return(self, saved: dict) -> None:
        self.state, self.context = saved['state'], saved['context']
        self._stream_set(saved['stream'])

    # -- the stream -----------------------------------------------------------
    def _prior(self, new: bytes) -> torch.Tensor:
        """Frozen-table log-probabilities for the inputs that precede each byte of ``new``."""
        if self.fresh or self.table is None:  # no inherited byte statistics
            return torch.full((1, len(new), 256), -float(np.log(256)), device=self.device)
        stream = bytes(self.context[-self.reach:]) + new
        logp = self.table_logp(self.table, np.frombuffer(stream[:-1], np.uint8).copy())[-len(new):]
        return torch.as_tensor(logp, device=self.device)[None]

    def _inputs(self, new: bytes) -> torch.Tensor:
        ids = np.frombuffer(bytes(self.context[-1:]) + new[:-1], np.uint8).astype(np.int64)
        return torch.as_tensor(ids, device=self.device)[None]

    def _append(self, data: bytes) -> None:
        self.context += data
        del self.context[:-self.context_keep]

    def _run(self, data: bytes, *, diag: bool = False):
        """Predict ``data`` from the current state. Convention: the state has consumed every byte
        of the stream except the last (pending) one, so the inputs are that byte and ``data[:-1]``;
        afterwards ``data[-1]`` is the pending byte. Returns logits, next state (and last diagnostics)."""
        ids, prior = self._inputs(data), self._prior(data)
        # The H-Net VRAM safety cap counts boundaries against observation_length (fixed at 2^20 so
        # reading and speaking chunk alike); counted over her whole life it would stop all chunking
        # after 2^19 boundaries (~tick 3,470 measured 12-25). The cap is per call, so the count is too.
        # Bit-identical to before until that point (the cap never bound earlier).
        # The lifetime count itself is kept (it enters the issue digest and chunk-event readouts:
        # body review 12-25); only the cap sees a per-call count.
        lifetime = self.stream.boundaries if getattr(self, 'stream', None) is not None else None
        if lifetime is not None:
            self.stream.boundaries = 0
        state, logits, last = self.state, [], {}
        try:
            for start in range(0, len(data), self.chunk):
                end = min(start + self.chunk, len(data))
                out, state, last = self.body.predict(ids[:, start:end], state, prior[:, start:end])
                logits.append(out[0])
        finally:
            if lifetime is not None:
                self.stream.boundaries += lifetime
        return (torch.cat(logits), state, last) if diag else (torch.cat(logits), state)

    def _detach_stream(self) -> None:
        for k in ('prev_k', 'prev_z_bar', 'prev_inc'):
            v = getattr(self.stream, k)
            if torch.is_tensor(v):
                setattr(self.stream, k, v.detach())

    # -- notes: the field's workset derived from her records ----------------------------------
    def _field_snapshot(self) -> dict | None:
        f = getattr(self.body, 'coevolution', None)
        if self.notes is None or f is None:
            return None
        return {k: getattr(f, k).detach().cpu().clone() for k in ('anchors', 'valid', 'slots_id', 'versions', 'preference')}

    def _field_load(self, snap: dict) -> None:
        f = self.body.coevolution
        for k, v in snap.items():
            getattr(f, k).copy_(v.to(getattr(f, k).device))
        f._decode_projection_cache = None

    def _apply_notes(self, changed: list) -> None:
        """Write the derived workset into the field; a slot whose occupant changed starts with an
        empty working coordinate (a recycled address never inherits its previous occupant's state)."""
        f = self.body.coevolution
        t = self.notes.tensors(f.anchors.device)
        f.anchors.copy_(t['anchors']); f.valid.copy_(t['valid'])
        f.slots_id.copy_(t['slots_id']); f.versions.copy_(t['versions'])
        f.preference.zero_()
        f._decode_projection_cache = None
        if changed:
            phys = self.body.base.layers[0].state_size
            work = self.state[..., phys:].view(self.state.shape[0], self.state.shape[1], f.slots, f.rank)
            work[:, :, changed] = 0.

    def _masked_nll(self, data: bytes, slot: int | None) -> float:
        """Mean nats per byte of ``data`` from the current state on a copy, optionally with one
        slot masked; no gradient, nothing kept."""
        f = self.body.coevolution
        saved, was = self._branch(), None
        try:
            if slot is not None:
                was = bool(f.valid[slot]); f.valid[slot] = False
            with torch.no_grad():
                logits, _ = self._run(data)
            target = torch.as_tensor(np.frombuffer(data, np.uint8).astype(np.int64), device=self.device)
            return float(F.cross_entropy(logits.float(), target)) 
        finally:
            if slot is not None:
                f.valid[slot] = was
            self._return(saved)

    def _settle_notes(self, obs: bytes) -> None:
        """Notes with a measurement due are measured on fresh world bytes: loss with the note
        masked, present, and with a same-time stand-in in its place (the latest segment's
        features). Net = what this note adds over any note, in nats over the probe bytes (her
        food). Each measurement trains the value readout for every choice in the note's lineage
        that awaits an outcome, at the rate of the note's own settle definition (note.settle)."""
        if self.notes is None or not obs:
            return
        now = self._now()
        self.notes.now = now
        f = self.body.coevolution
        for rec in self.notes.due(now):
            probe = bytes(obs[:rec['probe']])
            slot = rec['slot']
            present = self._masked_nll(probe, None)
            masked = self._masked_nll(probe, slot)
            control = present
            if self._segments:
                stand = self._segments[-1]
                keep = f.anchors[:, slot].clone()
                for j, k in enumerate(('source', 'action', 'successor', 'long')):
                    v = stand.get(k)
                    f.anchors[j, slot] = (v if v is not None else torch.zeros(self.notes.width)).to(f.anchors.device)
                f._decode_projection_cache = None
                try:
                    control = self._masked_nll(probe, None)
                finally:
                    f.anchors[:, slot] = keep
                    f._decode_projection_cache = None
            n = len(probe)
            net = self.notes.settle(rec['id'], (masked - present) * n, (masked - control) * n, n)
            proxy = set(rec.get('inherited_ticks', ()))
            paid = {'own': [], 'proxy': []}
            for t in dict.fromkeys(rec['credit_ticks']):
                entry = self.changes.get(t)
                if entry is not None:
                    self._note_values.append((entry['feature'], rec['rate'] * net))
                    paid['proxy' if t in proxy else 'own'].append(t)
            # a parent's choice paid from its merged child's measurement is a proxy (an estimate of
            # that choice's contribution, not a measurement of it): recorded as such (fix 12-25)
            self.notes.history[-1]['paid'] = paid

    def _key_hook(self, sink: list):
        """Capture the per-position hidden vectors of the key layer during one ``_run`` (byte
        level: the encoder exit, the decoder's inputs, or the final norm). Returns the handle."""
        base, hnet = self.body.base, self.body.hnet_chunker
        layer = self.key_layer
        if layer == 'enc_out':
            return base.layers[hnet.enc_layers - 1].register_forward_hook(lambda m, a, o: sink.append(o[0][0]))
        if layer == 'final':
            return base.final_norm.register_forward_hook(lambda m, a, o: sink.append(o[0]))
        at = {'l28_in': len(base.layers) - hnet.dec_layers, 'l31_in': len(base.layers) - 1}[layer]
        return base.layers[at].register_forward_pre_hook(lambda m, a: sink.append(a[0][0]))

    def _index_tick(self, obs: bytes, hidden: torch.Tensor) -> None:
        """After learning: key this tick's word segments, form the situation, key new ways."""
        now = self._now()
        with self._stage('learn.index'):
            slots = self.index.add_segments(now, obs, hidden)
            for i in slots:
                self._recent_slots.setdefault(self.index.meta[i]['tick'], []).append(i)
            self._recent_slots = {t: v for t, v in self._recent_slots.items() if t >= now - 1}
            mine = [i for i in slots if self.index.meta[i]['tick'] == now]
            line_end = {}
            for i in mine:  # a line is ringed whole, so its last segment is among this tick's slots
                m = self.index.meta[i]
                line_end[m['line_start']] = max(line_end.get(m['line_start'], 0), m['end'])
            # (word position, line-end position) per situation segment: the replay recomputes the
            # same keys from the same positions (I1a); without line context both are the word's
            self._situation_pos = [(self.index.meta[i]['end'],
                                    line_end[self.index.meta[i]['line_start']] if self.index.line_context
                                    else self.index.meta[i]['end']) for i in mine]
            self._situation = self.index.keys[mine].mean(0) if mine else None
            self._ways_unkeyed += [(name, now) for name in self.ways.formed_now]
            waiting = []
            for name, formed in self._ways_unkeyed:
                if not self._key_way(name, formed):
                    waiting.append((name, formed))
            self._ways_unkeyed = [w for w in waiting if w[1] > now - 2]  # give up after one more tick
            self._shadow_release(now)
            self.index.cost['ways_unkeyable'] = self.index.cost.get('ways_unkeyable', 0) + len(waiting) - len(self._ways_unkeyed)

    def _shadow_release(self, now: int) -> None:
        """Ask her live ``store.release`` which stored ways she would let go; log, do not act."""
        version = self.ways.head('store.release')
        if not version:
            return
        entries = [{'handle': h, 'kind': e['kind'], 'draws': e['draws'],
                    'live': e['kind'] != 'way' or self.ways.head(e['way'][0]) == e['way'][1]}
                   for h, e in self.index.store.items()]
        res = self.ways._eval(self.ways._term('store.release', version), [{'entries': entries, 'now': now}])
        would = res.outcome if isinstance(res.outcome, (list, tuple)) else []
        for h in would:
            e = self.index.store.get(h) if isinstance(h, str) else None
            if e is not None and 'shadow_release' not in e:
                e['shadow_release'] = now  # first tick she would have released it
                self.index.cost['shadow_releases'] = self.index.cost.get('shadow_releases', 0) + 1

    def _key_way(self, name: str, formed: int) -> bool:
        """A way's keys: its situation key (the situation of the tick it was demonstrated) and one
        slot key per parameter (mean key of the demonstrated parts sharing that parameter)."""
        version = self.ways.head(name)
        origin = self.ways.defs[name][version - 1]['origin']
        at = origin.get('act_byte')
        tick_slots = self._recent_slots.get(formed, [])
        segs = [(i, self.index.meta[i]) for i in tick_slots
                if at is not None and self.index.meta[i]['start'] > at
                and self.index.meta[i]['line_start'] <= at < self.index.meta[i]['line_end']]
        segs.sort(key=lambda x: x[1]['start'])
        parts = origin['parts']
        keys, j = [], 0
        for p in parts:  # demonstrated parts in order, matched to the act's segments in order
            while j < len(segs) and segs[j][1]['text'] != p['value']:
                j += 1
            if j == len(segs):
                return False
            keys.append(self.index.keys[segs[j][0]].clone())
            j += 1
        sit = [self.index.keys[i] for i in tick_slots]
        labels = origin['labels']
        order = list(dict.fromkeys(lab for lab in labels if lab is not None))
        slot_keys = [torch.stack([k for k, lab in zip(keys, labels) if lab == want]).mean(0) for want in order]
        self.index.put(f'{name}@{version}', 'way', torch.stack(sit).mean(0), way=[name, version],
                       slot_keys=slot_keys, protected=True, formed=formed)
        return True

    def _fill(self, now: int) -> list[dict]:
        """fill.v1 (design 2.3): draw ways for the situation, then fill each parameter by
        addressing the experience ring with slot key + situation + already filled keys."""
        if self.index is None or self._situation is None:
            return []
        const = self.ways.fill_constants()
        if const is None:
            return []
        sit = self._situation
        rec_w = self.index.address(sit, ('way',), const['m'], ('fill', now, 'way'))
        if rec_w is None or max(rec_w['scores']) <= const['theta']:
            return []
        plans = []
        for pos in rec_w['order']:
            entry = self.index.entry(rec_w['refs'][pos])
            name, version = entry['way']
            if self.ways.head(name) != version:
                continue  # revoked or superseded since it was keyed
            if not entry['slot_keys']:  # a way without parameters
                plans.append({'way': [name, version], 'args': ['unit'], 'arg_sources': [],
                              'fill': {'way_rec': rec_w, 'way_pos': pos, 'slots': [], 'fill_version': const['version']}})
                continue
            for path in range(const['b']):
                filled, slots, args, srcs = [], [], [], []
                for j, slot_key in enumerate(entry['slot_keys']):
                    prefix = torch.stack(filled).sum(0) if filled else torch.zeros_like(sit)
                    q = slot_key + sit + prefix
                    rec = self.index.address(q, ('span',), 1, ('fill', now, name, version, j, path))
                    if rec is None:
                        break
                    pick = rec['order'][0]
                    e = self.index.entry(rec['refs'][pick])
                    filled.append(rec['keys'][pick])
                    args.append(e['text'])
                    srcs.append([f"addr@{e['tick']}:{e['start']}"])
                    slots.append({'rec': rec, 'slot_key': slot_key, 'prefix': prefix})
                if len(args) == len(entry['slot_keys']):
                    plans.append({'way': [name, version], 'args': args, 'arg_sources': srcs,
                                  'fill': {'way_rec': rec_w, 'way_pos': pos, 'slots': slots,
                                           'fill_version': const['version']}})
        return plans

    def _fill_replay_logp(self, entry: dict) -> torch.Tensor:
        """Today's log-probability of an addressed act (I1a): from the state before its tick, the
        tick's bytes up to the last situation segment are read again with gradient, the situation
        key is recomputed, and every draw of the act (the way order, each slot) is scored again
        over its pinned shortlist. Gradient reaches the relation and, through the situation, the trunk."""
        fill = entry['fill']
        current = self._branch()
        try:
            pre = fill['pre']
            self._return({'state': pre['state'].to(self.device), 'context': bytearray(pre['context']),
                          'stream': {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in pre['stream'].items()}})
            if fill.get('field') is not None:
                self._field_load(fill['field'])
            sink: list = []
            hook = self._key_hook(sink)
            try:
                self._run(fill['prefix'])
            finally:
                hook.remove()
            hidden = torch.cat(sink, 0).float()
            pos = fill['situation_pos']
            word = hidden[[p for p, _ in pos]]
            if self.index.line_context:
                from mengli_n.address import _rms
                keys = _rms(word) + _rms(hidden[[q for _, q in pos]])
            else:
                keys = word
            sit = keys.mean(0).cpu()
            logp = self.index.replay_logp(fill['way_rec'], sit)
            for sl in fill['slots']:
                logp = logp + self.index.replay_logp(sl['rec'], sl['slot_key'] + sit + sl['prefix'])
            return logp
        finally:
            self._return(current)

    def _learn(self, obs: bytes, credited: int = 0) -> float:
        """Read the world's bytes with gradient on top of any settled credit gradients already
        accumulated by ``_settle`` (both are sums of byte log-likelihoods, in nats; no weight
        between them); one optimizer step. Returns the world bytes' mean nats per byte."""
        if not obs and not credited:
            return float('nan')
        nll = float('nan')
        if obs:
            ends = []
            hook = None
            if self.notes is not None:  # chunk-end features come free with the learning forward
                # 16351's field was trained on features taken at the input of its experience layer
                # (31, the last; latent_navigation.py 197-222): take the same chart (body review 12-22)
                hook = self.body.base.layers[-1].register_forward_pre_hook(
                    lambda m, args: ends.append(args[0][0, -1].detach().float().cpu()))
            keys_sink, key_hook = [], None
            if self.index is not None:
                key_hook = self._key_hook(keys_sink)
            try:
                logits, state = self._run(obs)
            finally:
                if hook is not None:
                    hook.remove()
                if key_hook is not None:
                    key_hook.remove()
            target = torch.as_tensor(np.frombuffer(obs, np.uint8).astype(np.int64), device=self.device)
            per = F.cross_entropy(logits.float(), target, reduction='none')
            ce = per.sum()
            nll = float(ce.item()) / len(obs)
            hidden_keys = torch.cat(keys_sink, 0).detach().float().cpu() if keys_sink else None
            if self.notes is not None:
                before = getattr(self, '_last_end', None)
                before = before if before is not None else torch.zeros(self.notes.width)
                self._segments = []
                starts = list(range(0, len(obs), self.chunk))
                if len(ends) == len(starts):
                    for i, s0 in enumerate(starts):
                        e0 = min(s0 + self.chunk, len(obs))
                        self._segments.append({'offset': s0, 'length': e0 - s0,
                                               'surprise': float(per[s0:e0].detach().mean()),
                                               'source': before if i == 0 else ends[i - 1],
                                               'action': self._act_feature if i == 0 else None,
                                               'successor': ends[i], 'long': ends[-1],
                                               'key': hidden_keys[min(e0, len(obs) - 1)] if hidden_keys is not None else None})
                    self._last_end = ends[-1]
            ce.backward()
        torch.nn.utils.clip_grad_norm_(self.params, self.clip)
        self.opt.step()
        if self.index is not None:  # the revisable relation learns from the same settled terms
            rel = list(self.index.relation.parameters())
            if any(p.grad is not None for p in rel):
                torch.nn.utils.clip_grad_norm_(rel, self.clip)
                self.index.opt.step()
            self.index.opt.zero_grad(set_to_none=True)
        if obs:
            self.state = state.detach()
            self._detach_stream()
            self._append(obs)
            if self.index is not None:
                self._index_tick(obs, hidden_keys)
        return nll

    @torch.no_grad()
    def _hear(self, data: bytes) -> None:
        """Advance the state through bytes that are not learning targets (her own)."""
        if data:
            _, self.state = self._run(data)
            self._append(data)

    @torch.no_grad()
    def _speak(self, draw: int = 0) -> tuple[bytes, float]:
        """Continue the stream byte by byte up to a newline. Afterwards she has heard her words
        (the newline is the pending byte). Returns the bytes and their total log-probability."""
        gen = torch.Generator(device=self.device)
        gen.manual_seed((self.seed * 1_000_003 + self.tick * 7919 + draw) & 0x7FFFFFFF)
        out, logp = bytearray(), 0.
        for _ in range(self.max_output):
            # the pending byte is fed; its logits give the next byte
            logits, self.state = self._run(PEEK)
            dist = torch.log_softmax(logits[-1].float() / self.temperature, -1)
            nxt = int(torch.multinomial(dist.exp(), 1, generator=gen).item())
            logp += float(dist[nxt])
            out.append(nxt)
            self.context.append(nxt)
            if nxt == NEWLINE:
                break
        del self.context[:-self.context_keep]
        return bytes(out), logp

    @torch.no_grad()
    def _feature(self) -> torch.Tensor:
        """The trunk's hidden vector after reading the pending byte, without committing it."""
        saved = self._branch()
        try:
            _, _, diag = self._run(PEEK, diag=True)
            return diag['decoder_input'].reshape(-1).float()
        finally:
            self._return(saved)

    # -- the exam interface ---------------------------------------------------
    def _now(self) -> int:
        return int(getattr(getattr(self, 'env', None), 'membrane_tick', self.tick))

    def _replay_logp(self, entry: dict) -> torch.Tensor:
        """Log-probability of an issued output under today's parameters, from its issue state
        (K1 contract: recompute from the issued inputs), with the same chunking as when sampled."""
        current = self._branch()
        try:
            issue = entry['issue']
            self._return({'state': issue['state'].to(self.device), 'context': bytearray(issue['context']),
                          'stream': {k: (v.to(self.device) if torch.is_tensor(v) else v)
                                     for k, v in issue['stream'].items()}})
            out = entry['out']
            field_now = None
            if entry.get('field') is not None:  # the workset she read with when she issued it
                field_now = self._field_snapshot()
                self._field_load(entry['field'])
            # inputs are the pending byte and out[:-1]; one-byte steps and a chunked run give the
            # same logits (streaming H-Net, measured 12-24)
            try:
                logits, _ = self._run(out)
            finally:
                if field_now is not None:
                    self._field_load(field_now)
            target = torch.as_tensor(np.frombuffer(out, np.uint8).astype(np.int64), device=self.device)
            return torch.log_softmax(logits.float() / self.temperature, -1).gather(1, target[:, None]).sum()
        finally:
            self._return(current)

    def _settle(self):
        """Credit from verdicts she has received (R-001): ``self.received`` reads them from her
        observed bytes and attributes each from her own issue record; the examiner's ledger is
        never read. A verdict is paid once, at the tick it reached her. In window mode every output
        she produced between being shown the task and receiving its verdict is settled with the
        same advantage, once per (task, tick); chain mode credits the actual chain."""
        if not self.credit:
            return None
        terms, values = [], []
        self.last_verdicts = 0
        for row in self.received.take():
            self.last_verdicts += 1
            reward = 1. if row['status'] == 'done' else -1.
            if row.get('why'):
                self.unattributed[row['task_id']] = row['why']
            if self.credit_mode == 'chain':
                from mengli_n.ways import settle_samples
                for tick, proven, use_policy in settle_samples(row, self.ways, self.changes, self.settled,
                                                               self.estimated, self.unattributed):
                    entry = self.changes[tick]
                    lam = self._lambda(entry.get('cost_share', 0.))
                    net = reward - lam * entry.get('cost_s', 0.)  # the outcome net of what the act cost
                    self.settled_costs.append({'tick': tick, 'reward': reward, 'lambda': lam,
                                               'cost_s': entry.get('cost_s', 0.)})
                    values.append((entry['feature'], net))  # each (outcome, choice) enters once
                    if not use_policy:
                        continue
                    advantage = net - entry['v']
                    logp = self._fill_replay_logp(entry) if entry.get('fill') is not None else self._replay_logp(entry)
                    ratio = float(torch.exp(logp.detach() - entry['logp']))
                    ratio = min(max(ratio, 1 - self.ratio_clip), 1 + self.ratio_clip)
                    (-advantage * ratio * logp).backward()  # one replay graph at a time (P4 OOM, 12-25)
                    terms.append(1)
                continue
            if row['opened'] is None:
                continue  # no task notice reached her: nothing of hers to settle
            for tick, entry in sorted(self.changes.items()):
                if not row['opened'] <= tick <= row['closed']:
                    continue
                key = (row['task_id'], tick)
                if key in self.settled:
                    continue
                self.settled.add(key)
                values.append((entry['feature'], reward))
                if entry.get('source', 'speech') != 'speech' or not entry['out']:
                    continue  # offered acts and silence: value learning only, no policy term
                advantage = reward - entry['v']
                logp = self._replay_logp(entry)
                ratio = float(torch.exp(logp.detach() - entry['logp']))
                ratio = min(max(ratio, 1 - self.ratio_clip), 1 + self.ratio_clip)
                (-advantage * ratio * logp).backward()  # one replay graph at a time (P4 OOM, 12-25)
                terms.append(1)
        values += self._note_values  # note settlements: predictive gain at the permissions rate
        self._note_values = []
        if values:  # the value readout learns from the same facts; it never trains the trunk
            feats = torch.stack([f.to(self.device) for f, _ in values])
            target = torch.tensor([r for _, r in values], device=self.device)
            err2 = (self.value(feats).squeeze(-1) - target) ** 2
            if isinstance(self.vopt, torch.optim.SGD):
                # normalised LMS (integrator review 12-25): with feature norm ~11 and lr 0.05 a plain
                # step overshot the target about tenfold (lr·λ_max ≈ 10-13 > 2) and the readout
                # diverged; dividing by 1 + |f|^2 moves each prediction a fixed fraction toward
                # its target, so the step follows the size of the error, not of the feature
                err2 = err2 / (1. + (feats.float() ** 2).sum(-1))
            vloss = err2.mean()
            self.vopt.zero_grad(set_to_none=True); vloss.backward(); self.vopt.step()
        return len(terms)  # policy terms whose gradients are already accumulated

    def _choose_constants(self) -> tuple[float, float]:
        """(explore, cost_share) from her live ``choose``; an ill-typed version falls back to none."""
        if self.ways is None or not self.ways.head('choose'):
            return self.explore, 0.
        res = self.ways._eval(self.ways._term('choose', self.ways.head('choose')), [{}])
        c = res.outcome if isinstance(res.outcome, dict) else {}
        e, k = c.get('explore'), c.get('cost_share')
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x <= 1 for x in (e, k)):
            self.ways.cost['choose_outputs_rejected'] += 1
            return 0., 0.
        return float(e), float(k)

    def _lambda(self, share: float) -> float:
        total, n = self._act_cost
        return share * n / total if share and total > 0 else 0.

    def _choose(self) -> bytes:
        """One choice point. Candidates: k drawn continuations of her own stream; silence; acts
        offered by her ways, rebound to what she reads now (spec 22.13.3 item 2). Each is heard
        on a copy and rated by the value readout; ties are broken by a replayable draw (Astra
        12-25: a zero-initialised readout with a strict maximum always took the first). The
        advantage baseline is the value of the state before choosing. Offered acts were not
        sampled from her stream, so they never enter the trunk's policy term (the value readout
        learns from their outcomes); with k > 1 that term is an approximation."""
        base = self._branch()
        before = self._feature() if self.credit else None
        v_before = float(self.value(before.to(self.device))) if before is not None else 0.
        pool = []
        explore, share = self._choose_constants()
        with self._stage('choose.speak'):
            for j in range(self.k):
                self._return(self._copy(base))
                t0 = self._clock()
                out, logp = self._speak(draw=j)
                pool.append({'out': out, 'logp': logp, 'source': 'speech', 'after': self._branch(),
                             'cost_s': self._clock() - t0})
        if self.silence:
            pool.append({'out': b'', 'logp': 0., 'source': 'silence', 'after': self._copy(base), 'cost_s': 0.})
        with self._stage('choose.propose'):
            offered = (self.ways.propose(self._fill(self._now()), fresh=self._situation is not None)
                       if self.ways is not None else [])
            if self.notes is not None:
                self.notes.offer_segments(self._now(), self._segments)
                offered = offered + self.notes.propose(self._now(), None, situation=self._situation)
        t_hear = time.perf_counter()
        shared = self.last_timing.get('choose.propose', 0.) / max(1, len(offered))  # addressing, split evenly
        for cand in offered:
            self._return(self._copy(base))
            t0 = self._clock()
            self._hear(cand['bytes'])
            source = {'reopen': 'reopen', 'note': 'note'}.get(cand.get('kind'), 'way')
            pool.append({'out': cand['bytes'], 'logp': None, 'source': source, 'cand': cand, 'after': self._branch(),
                         'cost_s': shared + self._clock() - t0})
        # Ties: first a draw among the sources present (speech, silence, way), then within the
        # source, so an untrained readout does not let the number of offered acts crowd out
        # waiting (review 12-25). Seed, order, value and draw of every candidate are recorded.
        seed = (self.seed * 1_000_003 + self.tick * 7919 + 104729) & 0x7FFFFFFF
        gen = torch.Generator().manual_seed(seed)
        sources = sorted({it['source'] for it in pool})
        source_tie = dict(zip(sources, torch.rand(len(sources), generator=gen).tolist()))
        ties = torch.rand(len(pool), generator=gen).tolist()
        rate = self.credit or len(pool) > 1
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.last_timing['choose.hear'] = time.perf_counter() - t_hear
        t_rate = time.perf_counter()
        for item, tie in zip(pool, ties):
            self._return(self._copy(item['after']))
            item['feature'] = self._feature() if rate else None
            item['v'] = float(self.value(item['feature'].to(self.device))) if item['feature'] is not None else 0.
            item['tie'] = (source_tie[item['source']], tie)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.last_timing['choose.rate'] = time.perf_counter() - t_rate
        best = max(pool, key=lambda it: (it['v'], it['tie']))
        explored = False
        if explore > 0 and float(torch.rand(1, generator=gen)) < explore:
            distinct = list({it['out']: it for it in pool}.values())
            srcs = sorted({it['source'] for it in distinct})
            src = srcs[int(torch.randint(len(srcs), (1,), generator=gen))]
            members = [it for it in distinct if it['source'] == src]
            best, explored = members[int(torch.randint(len(members), (1,), generator=gen))], True
        self._return(best['after'])
        now = self._now()
        record = [{'bytes': it['out'].decode('utf-8', 'replace'), 'source': it['source'], 'v': it['v'],
                   'tie': list(it['tie']), 'way': it['cand'].get('way') if 'cand' in it else None,
                   'args': it['cand'].get('args') if 'cand' in it else None,
                   'arg_sources': it['cand'].get('arg_sources') if 'cand' in it else None,
                   'note': it['cand'].get('op') if 'cand' in it else None,
                   'query': it['cand'].get('query') if 'cand' in it else None} for it in pool]
        self.last_pool = record  # diagnostics only: what was offered, with values (loop smoke 12-25)
        others = [it['v'] for it in pool if it is not best]
        self.chosen_from.append({'tick': now, 'source': best['source'], 'pool': len(pool), 'seed': seed,
                                 'strict': bool(others) and best['v'] > max(others) and not explored,
                                 'explored': explored, 'explore_p': explore, 'cost_s': best['cost_s'],
                                 'sources': sorted({it['source'] for it in pool})})
        emitted = best['out']
        self.last_issue = self._issue_basis(best, base)
        if best['source'] == 'way':
            self.ways.commit(now, best['cand'], [r for r, it in zip(record, pool) if it is not best])
        elif best['source'] == 'reopen':  # an internal act (reopen or need): heard, not sent to the world
            self.chosen_from[-1]['opened'] = self.ways.execute_reopen(now, best['cand'])
            emitted = b''
        elif best['source'] == 'note':  # hold or merge: an internal act, heard, recorded by the runner
            done = self.notes.execute(now, best['cand'])
            self._apply_notes(done['changed'])
            self.chosen_from[-1]['note'] = {'op': best['cand']['op'], 'id': done['note'], 'slots': done['changed']}
            emitted = b''
        self.internal_act = best['out'] if best['source'] in ('reopen', 'note') else b''
        self._act_feature = (best['feature'].detach().float().cpu()
                             if best['source'] in ('speech', 'way') and best['out'] and best['feature'] is not None else None)
        if self.credit:
            # The readout rates candidates by the state after hearing them, so it learns on the
            # chosen candidate's feature; the state before choosing is only the baseline (review 12-25).
            self.changes[now] = {'out': best['out'], 'logp': best['logp'], 'v': v_before, 'source': best['source'],
                                 'v_after': best['v'], 'feature': best['feature'].detach().cpu(),
                                 'cost_s': best['cost_s'], 'cost_share': share}
            if best['source'] != 'silence':
                self._act_cost = [self._act_cost[0] + best['cost_s'], self._act_cost[1] + 1]
            if best['source'] == 'way' and (best.get('cand') or {}).get('fill') is not None:
                fill = dict(best['cand']['fill'])
                pre = self._pre_tick
                end = max(q for _, q in self._situation_pos) + 1
                fill.update(pre={k: pre[k] for k in ('state', 'context', 'stream')}, field=pre['field'],
                            prefix=pre['obs'][:end], situation_pos=list(self._situation_pos))
                self.changes[now]['fill'] = fill
                # the issue log-probability of every draw of this act (same function as the replay)
                self.changes[now]['logp'] = fill['way_rec']['logp'] + sum(sl['rec']['logp'] for sl in fill['slots'])
            if best['source'] == 'speech' and best['out']:
                # only her own sampled bytes can ever take a policy term, so only they keep what a
                # replay needs (issue state ~257 KB on the small trunk); the rest keep the feature
                # the value readout learns on (body review 12-25: the change table's cost)
                self.changes[now].update(field=self._field_snapshot(), issue={
                    'state': base['state'].cpu(), 'context': bytes(base['context']),
                    'stream': {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in base['stream'].items()}})
            # Never release a change that a verdict she has not yet received may still settle
            # (Astra 12-25; R-001: "open" is what she was shown and has no verdict for, not the
            # examiner's obligation table). Bounded at 20 windows in both modes.
            pending_since = self.received.pending_since(default=now)
            notes_wait = self.notes.pending_ticks() if self.notes is not None else set()  # a note's choice waits
            if self.credit_mode == 'chain':  # keep what an actual chain may still settle
                keep = lambda t: self.ways.keeps(t) or t in notes_wait or t >= pending_since  # noqa: E731
            else:
                keep = lambda t: t >= pending_since or t in notes_wait  # noqa: E731
            for old in [t for t in self.changes if t < now - self.window and (not keep(t) or t < now - 20 * self.window)]:
                del self.changes[old]
            # Payment marks are needed only while their choice can still be paid (R007 I6: they grew
            # with her life). A mark whose choice left the change table can never match again.
            self.settled = {k for k in self.settled if k[1] in self.changes}
            self.estimated = {k for k in self.estimated if k[1] in self.changes}
        # The choice records are a per-tick readout written by the runner as they happen
        # (``last_choice``); the body keeps only a bounded tail (R007 I6).
        self.last_choice = self.chosen_from[-1]
        del self.chosen_from[:-64]
        self.received.issue(self._now(), emitted)
        return emitted

    def _issue_basis(self, best: dict, base: dict) -> dict:
        """What the issue record says about how this act was generated (R-002): author, an opaque
        generator tag (the runner never interprets it), the choice rule version, and the digest of
        the issue inputs (recurrent state, context, stream, tick). Parameters are not hashed: with a
        deterministic body they are fixed by the ledger prefix, and hashing a full trunk per tick
        would cost more than the tick. No score, value or advantage enters the record."""
        cand = best.get('cand') or {}
        tag = {'source': best['source']}
        for k in ('way', 'formed_by', 'demo', 'op', 'definition', 'parent', 'reopen_by'):
            if cand.get(k) is not None:
                tag[k] = cand[k]
        h = hashlib.sha256()
        _canon({'state': base['state'], 'context': bytes(base['context']), 'stream': base['stream'],
                'tick': self.tick}, h)
        return {'author': 'her', 'generator': tag, 'rule': CHOICE_RULE, 'digest': h.hexdigest()[:16]}

    def _clock(self) -> float:
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    @contextmanager
    def _stage(self, name: str):
        """Accumulate the wall clock of one stage of this tick (synchronised on the device)."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            self.last_timing[name] = self.last_timing.get(name, 0.) + time.perf_counter() - t0

    def step(self, obs: bytes):
        self.last_timing = {}
        self.settled_costs = []
        t0 = time.perf_counter()
        with self._stage('observe'):
            if self.ways is not None:  # membrane facts and demonstrations are read from the same bytes
                self.ways.observe(self._now(), bytes(obs))
            self.received.observe(self._now(), bytes(obs))
        self.opt.zero_grad(set_to_none=True)  # credit gradients accumulate first, then the world bytes
        with self._stage('maintain_notes'):
            self._settle_notes(bytes(obs))
        with self._stage('settle'):
            credited = self._settle()
        if self.index is not None:  # the state before this tick's bytes (I1: replay of a fill draw)
            self._situation, self._situation_pos = None, []
            self._pre_tick = {'state': self.state.detach().cpu().clone(), 'context': bytes(self.context),
                              'stream': {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v)
                                         for k, v in self._stream_get().items()},
                              'field': self._field_snapshot(), 'obs': bytes(obs)}
        with self._stage('learn'):
            nll = self._learn(bytes(obs), credited)
        with self._stage('choose'):
            out = self._choose()
        total = time.perf_counter() - t0
        self.last_timing['total'] = total
        # sub-stages ('choose.speak' ...) are inside their stage and are not summed again
        self.last_timing['other'] = total - sum(v for k, v in self.last_timing.items() if k != 'total' and '.' not in k)
        self.tick += 1
        info = {'timing': dict(self.last_timing)}
        if nll == nll:
            info['nll_bits'] = nll / np.log(2)
        return out, info

    @torch.no_grad()
    def probe(self, obs: bytes, candidates: list[bytes]) -> list[float]:
        """Log-probability of each candidate after ``obs``, on a copy; nothing changes."""
        saved = self._branch()
        try:
            self._hear(bytes(obs))
            base = self._branch()
            scores = []
            for cand in candidates:
                self._return(self._copy(base))
                logits, _ = self._run(cand)
                target = torch.as_tensor(np.frombuffer(cand, np.uint8).astype(np.int64), device=self.device)
                scores.append(-float(F.cross_entropy(logits.float(), target, reduction='sum')))
            return scores
        finally:
            self._return(saved)

    def save(self, path: str) -> None:
        buf = io.BytesIO()
        torch.save({'body': self.body.state_dict(), 'opt': self.opt.state_dict(), 'state': self.state,
                    'stream': self._stream_get(), 'context': bytes(self.context), 'tick': self.tick,
                    'seed': self.seed, 'value': self.value.state_dict(), 'vopt': self.vopt.state_dict(),
                    'changes': self.changes, 'settled': self.settled, 'received': self.received.state(),
                    'ways': self.ways.state() if self.ways is not None else None,
                    'unattributed': self.unattributed, 'estimated': self.estimated,
                    'chosen_from': self.chosen_from,
                    'index': self._index_state(), 'act_cost': list(self._act_cost),
                    'notes': self.notes.state() if self.notes is not None else None,
                    'note_body': {'segments': self._segments, 'act_feature': self._act_feature,
                                  'last_end': getattr(self, '_last_end', None), 'note_values': self._note_values,
                                  'encoder': self.body._coev_owner().encoder.state_dict()
                                  if self.notes is not None else None}}, buf)
        with gzip.open(path, 'wb', compresslevel=1) as f:
            f.write(buf.getvalue())

    def restore(self, path: str) -> None:
        with gzip.open(path, 'rb') as f:
            saved = torch.load(io.BytesIO(f.read()), map_location='cpu', weights_only=False)  # change table stays on the CPU
        self.body.load_state_dict(saved['body'])
        self.opt.load_state_dict(saved['opt'])
        self.state = saved['state'].to(self.device)
        self._stream_set(saved['stream'])
        self.context = bytearray(saved['context'])
        self.tick, self.seed = saved['tick'], saved['seed']
        self.value.load_state_dict(saved['value']); self.vopt.load_state_dict(saved['vopt'])
        self.changes, self.settled = saved['changes'], saved['settled']
        self.received = Received()
        self.received.load(saved['received'])
        self._act_cost = list(saved.get('act_cost', [0., 0]))
        if self.ways is not None:
            self.ways.load(saved['ways'])
        if self.index is not None:
            st = saved.get('index')
            if st is None:
                raise ValueError('this body addresses its experience; the saved body has no index (pre-R007 state)')
            self.index.load(st['index'])
            self._ways_unkeyed = [tuple(w) for w in st['unkeyed']]
            self._recent_slots = {int(t): list(v) for t, v in st['recent'].items()}
        self.chosen_from = list(saved.get('chosen_from', []))
        self.unattributed = dict(saved.get('unattributed', {}))
        self.estimated = set(saved.get('estimated', set()))
        nb = saved['note_body']  # kept and digested with or without notes (fix: was restored only with notes)
        self._segments, self._act_feature = nb['segments'], nb['act_feature']
        self._last_end, self._note_values = nb['last_end'], nb['note_values']
        if self.notes is not None:
            self.notes.load(saved['notes'])
            self.body._coev_owner().encoder.load_state_dict(nb['encoder'])
            self._apply_notes(changed=[])  # working coordinates come back with the saved state

    def _index_state(self) -> dict | None:
        if self.index is None:
            return None
        return {'index': self.index.state(), 'unkeyed': [list(w) for w in self._ways_unkeyed],
                'recent': {t: list(v) for t, v in self._recent_slots.items()}}

    def state_digest(self) -> str:
        """Digest of everything ``save`` keeps (R-004, platform spec 12-25): trunk, optimizers,
        value readout, change table, payment marks, ways, notes and the note body. Two bodies with
        the same digest continue the same life bit for bit."""
        h = hashlib.sha256(self.trunk_digest().encode())
        parts = {'opt': self.opt.state_dict(), 'value': self.value.state_dict(), 'vopt': self.vopt.state_dict(),
                 'seed': self.seed, 'changes': self.changes, 'settled': self.settled,
                 'received': self.received.state(), 'unattributed': self.unattributed,
                 'estimated': self.estimated, 'chosen_from': self.chosen_from,
                 'index': self._index_state(), 'act_cost': self._act_cost,
                 'ways': self.ways.state() if self.ways is not None else None,
                 'notes': self.notes.state() if self.notes is not None else None,
                 'note_body': {'segments': self._segments, 'act_feature': self._act_feature,
                               'last_end': getattr(self, '_last_end', None), 'note_values': self._note_values,
                               'encoder': self.body._coev_owner().encoder.state_dict()
                               if self.notes is not None else None}}
        _canon(parts, h)
        return h.hexdigest()[:16]

    def trunk_digest(self) -> str:
        """The pre-R-004 scope: trunk parameters, recurrent state, stream, context, tick."""
        h = hashlib.sha256()
        for value in self.body.state_dict().values():
            h.update(value.detach().cpu().numpy().tobytes())
        h.update(self.state.detach().cpu().numpy().tobytes())
        for k in STREAM_FIELDS:
            v = getattr(self.stream, k)
            h.update(v.detach().cpu().numpy().tobytes() if torch.is_tensor(v) else repr(v).encode())
        h.update(bytes(self.context))
        h.update(str(self.tick).encode())
        return h.hexdigest()[:16]


def _canon(x, h) -> None:
    """Feed ``x`` into ``h`` in a canonical form: dict keys and set members sorted, tensors as
    dtype, shape and bytes. Unknown types raise, so nothing enters the digest by address."""
    if x is None or isinstance(x, (bool, int, float, str)):
        h.update(f'{type(x).__name__}:{x!r};'.encode())
    elif isinstance(x, (bytes, bytearray)):
        h.update(b'b%d:' % len(x)); h.update(bytes(x))
    elif torch.is_tensor(x):
        t = x.detach().cpu().contiguous()
        h.update(f't{t.dtype}{tuple(t.shape)}:'.encode()); h.update(t.view(-1).view(torch.uint8).numpy().tobytes()
                                                                   if t.numel() else b'')
    elif isinstance(x, np.ndarray):
        h.update(f'n{x.dtype}{x.shape}:'.encode()); h.update(np.ascontiguousarray(x).tobytes())
    elif isinstance(x, np.generic):
        h.update(f'g{x.dtype}:{x.item()!r};'.encode())
    elif isinstance(x, dict):
        h.update(b'{%d' % len(x))
        for k in sorted(x, key=repr):
            _canon(k, h); _canon(x[k], h)
        h.update(b'}')
    elif isinstance(x, (set, frozenset)):
        h.update(b'<%d' % len(x))
        for k in sorted(x, key=repr):
            _canon(k, h)
        h.update(b'>')
    elif isinstance(x, (list, tuple)):
        h.update(b'[%d' % len(x))
        for v in x:
            _canon(v, h)
        h.update(b']')
    else:
        raise TypeError(f'state_digest: no canonical form for {type(x).__name__}')
