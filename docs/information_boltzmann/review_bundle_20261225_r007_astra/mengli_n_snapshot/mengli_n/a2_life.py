"""A2 life runner for MengLi-N experiments (kernel spec 22.8 item 10, the Claude-side parts).

The exam's own runner loads the A-world only and never passes pointed text. Until the canonical
runner is extended, N-stage experiments run here, importing the exam code read-only:

* the A2 world over the exam membrane, one tick per ``body.step``;
* self-talk is no longer confirmed with a "not issued" line (it was the bulk of her reading);
* pointing: a «quoted» span in her content is checked against her own observations within the
  membrane's read-back window and handed to the world as the structured ``referenced_text``;
* no obligation service: since R-001 the body settles only from verdicts she has received
  (``mengli_n.received``); the examiner's obligation records stay on the world side.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

# The world is imported from a pinned export (git archive of one commit), never from the working
# tree Gemini is editing: P4 started while G19 commits landed and read a mixed world (12-25).
A2_SRC = os.environ.get('MENGLI_A2_SRC', 'E:/mengli-runs/a2_world_pins/v2_1_20261224')  # v2.1 from R007; 94c48ef for replays
sys.path.insert(0, A2_SRC)
from scripts.exam.ledger import Ledger  # noqa: E402
from scripts.exam.membrane import Membrane, parse_action  # noqa: E402
from scripts.exam.a2.world_a2 import WorldA2  # noqa: E402

CONFIG = Path(A2_SRC) / 'configs/exam/a2_public.json'
QUOTE = re.compile('«([^»]{1,96})»')
# Background book (exam config, same for every arm; the public config left it empty): an early
# English reader plus LAMBADA validation passages after the 16 KiB held out for retention probes.
BOOK = 'E:/mengli-runs/mengli_n/book/a2_book_v1.txt'  # sha256 a52536f1051b0768


class QuietMembrane(Membrane):
    """The exam membrane, except that self-talk gets no confirmation line (like silence)."""

    def confirmation_line(self, tick):
        pending = self.state.unconfirmed.get(tick - 1)
        if pending is not None and getattr(pending, 'status', None) == 'self_talk':
            return b'', tick - 1
        return super().confirmation_line(tick)


class Services:
    """What the body may ask the world side for; every call is logged by the caller."""

    def __init__(self, membrane: Membrane):
        self.membrane = membrane
        self._emitted: dict[tuple[str, int], object] = {}  # (kind, tick) -> latest effective record
        self._seen = 0  # ledger records folded so far

    def _fold(self) -> dict:
        """Index of her emitted acts by tick: a pure fold of the effective history (R-004),
        advanced only over records appended since the last call (R-016: no per-tick rescan). A
        ``resume`` that abandons a segment refolds from ``effective()`` once."""
        recs = self.membrane.ledger.records
        new = recs[self._seen:]
        self._seen = len(recs)
        if any(r.kind == 'resume' and r.det.get('abandon_from') is not None for r in new):
            self._emitted = {}
            new = self.membrane.ledger.effective()
        for r in new:
            if r.kind in ('action', 'internal'):
                self._emitted[(r.kind, r.tick)] = r
        return self._emitted

    def readback(self, action_id: str):
        return self.membrane.readback(self.membrane_tick, action_id)

    def read(self, tick: int, offset: int = 0, length: int | None = None, *, part: str = 'obs') -> bytes | None:
        """Paid read-back by address (three-review verdict 12-22, item 6: the ledger is her
        experience). ``part`` is 'obs' (what she observed at ``tick``) or 'act' (what she emitted
        at ``tick``). Charged by bytes returned and logged as a membrane note; ``None`` when the
        address is unknown or released."""
        st = self.membrane.state
        data = None
        if part == 'obs' and tick in st.obs_by_tick and tick not in st.released_ticks:
            data = self.membrane.ledger.blobs.get(st.obs_by_tick[tick])
        elif part in ('act', 'internal'):  # what she emitted, or her internal act, at ``tick``
            kind = 'action' if part == 'act' else 'internal'
            rec = self._fold().get((kind, tick))
            data = self.membrane.ledger.blobs.get(rec.det['blob']) if rec is not None else None
        if data is not None:
            end = len(data) if length is None else offset + length
            data = bytes(data[offset:end])
        self.membrane.note(self.membrane_tick, 'address_read', tick=tick, offset=offset, part=part,
                           bytes=len(data or b''), available=data is not None)
        return data


def pointed_text(membrane: Membrane, tick: int, content: str) -> str | None:
    """The quoted span, if it really is in her observations within the read-back window."""
    m = QUOTE.search(content)
    if m is None:
        return None
    window = []
    for t in range(max(0, tick - membrane.readback_window + 1), tick + 1):
        blob = membrane.state.obs_by_tick.get(t)
        if blob is not None and t not in membrane.state.released_ticks:
            window.append(membrane.ledger.blobs.get(blob) or b'')
    return m.group(1) if m.group(1).encode('utf-8') in b''.join(window) else None


def make_world(out: Path, *, seed: int = 7, tick_bytes: int = 1600, book: str | None = BOOK,
               switches: dict | None = None, d1_params: dict | None = None):
    """``switches=None`` returns the pinned world itself (byte-identical to every earlier run).
    Any dict, even all-off, returns it behind the F5 switch layer, which checks the pinned tree
    hash first; ``{'d1_demo': True}`` turns on D1 demonstrations (platform F5 C7, C11);
    ``{'roster_g1': True}`` adds the g1 untaught persons to the config before the world is built."""
    cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
    cfg['seed'] = seed
    if switches is not None and switches.get('roster_g1'):
        from mengli_n.platform.world.roster_g1 import extend_cfg
        cfg = extend_cfg(cfg, seed)
    if book:
        cfg['book'] = {'paths': [book], 'start': 'zero'}
    ledger = Ledger(out / 'ledger')
    membrane = QuietMembrane(ledger, tick_bytes=tick_bytes)
    world = WorldA2(cfg, membrane)
    if switches is not None:
        from mengli_n.platform.world.world_switches import WorldSwitches
        world = WorldSwitches(ledger, membrane, world, pinned_src=A2_SRC, switches=switches, d1_params=d1_params)
    return ledger, membrane, world


def checkpoint(body, world, ledger, path: Path, next_tick: int, **life) -> None:
    """Save a resumable point of a life: the body, the world's state, and which ledger prefix
    they belong to (length and head hash). The ledger itself is append-only and stays in place."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    ledger.sync()
    body.save(str(path / 'body.pt.gz'))
    (path / 'world.json').write_text(json.dumps(world.state()), encoding='utf-8')
    meta = {'next_tick': next_tick, 'ledger_len': len(ledger.records), 'ledger_head': ledger.head,
            'a2_src': A2_SRC, **life}
    (path / 'meta.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')


def fork(parent_out: Path, point: Path, new_out: Path) -> dict:
    """A new life directory that shares the parent's history up to ``point``: the ledger prefix
    is copied byte for byte (checked against the saved head hash) with every blob; the parent is
    only read. Both arms continue from the same prefix, body and world (the fork's provenance is
    written next to the ledger, never into it)."""
    meta = json.loads((Path(point) / 'meta.json').read_text(encoding='utf-8'))
    src, dst = Path(parent_out) / 'ledger', Path(new_out) / 'ledger'
    if dst.exists():
        raise FileExistsError(dst)
    dst.mkdir(parents=True)
    with open(src / 'ledger.jsonl', encoding='utf-8', newline='') as f:
        lines = [next(f) for _ in range(meta['ledger_len'])]
    (dst / 'ledger.jsonl').write_text(''.join(lines), encoding='utf-8', newline='')
    shutil.copytree(src / 'blobs', dst / 'blobs')
    check = Ledger(dst, read_only=True)
    if check.head != meta['ledger_head']:
        raise RuntimeError('ledger prefix does not match the checkpoint')
    (Path(new_out) / 'fork.json').write_text(json.dumps({'parent': str(parent_out), 'point': str(point), **meta},
                                                        indent=1), encoding='utf-8')
    return meta


def record_issue(membrane, t: int, raw: bytes, body) -> None:
    """One issue record per chosen act (R-002, platform spec 12-25): every byte she chose, '→我'
    included, before the runner routes it; who authored it, the body's opaque generator tag, the
    choice rule version, and the issue-input digest. Facts only: no scores enter the record."""
    basis = getattr(body, 'last_issue', None) or {}
    internal = bytes(getattr(body, 'internal_act', b'') or b'')
    data = internal if internal else bytes(raw)
    channel = ('internal' if internal or raw.startswith('→我：'.encode('utf-8'))
               else 'world' if raw else 'silence')
    membrane.note(t, 'issue', seq=0, blob=membrane.ledger.put_blob(data), length=len(data), channel=channel,
                  author=basis.get('author', 'unknown'), generator=basis.get('generator'),
                  rule=basis.get('rule'), digest=basis.get('digest'))


def _abort_reason(a: dict, wall: list, t: int, start: int, last_verdict: int) -> str | None:
    n = len(wall)
    if n >= a['base'] + a['window']:
        base = sum(wall[:a['base']]) / a['base']
        recent = wall[-a['window']:]
        if sum(recent) / len(recent) > a['ratio'] * base:
            return f"cost: mean of last {a['window']} ticks {sum(recent) / len(recent):.2f}s > {a['ratio']} x first {a['base']} ({base:.2f}s)"
        xs = list(range(t - a['window'] + 1, t + 1))
        mx, my = sum(xs) / len(xs), sum(recent) / len(recent)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, recent)) / sum((x - mx) ** 2 for x in xs)
        if t < a['at'] and my + slope * (a['at'] - mx) > a['max_s']:
            return f"cost: extrapolated {my + slope * (a['at'] - mx):.2f}s/tick at tick {a['at']} > {a['max_s']}"
    if t >= a['quiet_after'] and t - max(last_verdict, start) >= a['quiet']:
        return f"functional: no verdict settled for {t - max(last_verdict, start)} ticks after tick {a['quiet_after']}"
    return None


def live(body, out: Path, *, ticks: int, seed: int = 7, start: int = 0, log_every: int = 50,
         tick_bytes: int = 1600, book: str | None = BOOK, on_tick=None,
         resume_from: Path | None = None, checkpoint_every: int = 0, checkpoint_dir: Path | None = None,
         switches: dict | None = None, d1_params: dict | None = None, intervene: dict | None = None,
         abort: dict | None = None) -> dict:
    """Run ``ticks`` ticks of an A2 life; returns counts. ``out`` holds the ledger. With
    ``resume_from`` (a checkpoint whose ledger prefix ``out`` already holds, e.g. made by ``fork``)
    the body and world are restored and the life continues at the checkpoint's next tick.

    ``abort`` (R007 design 8, long life): stop early, with a checkpoint and the reason on disk,
    when the mean step cost over ``window`` ticks exceeds ``ratio`` x the mean of the first
    ``base`` ticks, when a linear fit of the last ``window`` ticks predicts more than
    ``max_s`` seconds per tick at tick ``at``, or when no verdict was settled for ``quiet``
    consecutive ticks after tick ``quiet_after`` (functional abort: "前提未满足", not a negative)."""
    ledger, membrane, world = make_world(out, seed=seed, tick_bytes=tick_bytes, book=book,
                                         switches=switches, d1_params=d1_params)
    if resume_from is not None:
        meta = json.loads((Path(resume_from) / 'meta.json').read_text(encoding='utf-8'))
        if len(ledger.records) != meta['ledger_len'] or ledger.head != meta['ledger_head']:
            raise RuntimeError('out does not hold exactly the checkpoint ledger prefix (use fork)')
        world.load(json.loads((Path(resume_from) / 'world.json').read_text(encoding='utf-8')))
        body.restore(str(Path(resume_from) / 'body.pt.gz'))
        start = meta['next_tick']
    if intervene is not None:  # a fork that changes a world switch: one recorded intervention (F5 C6)
        world.intervene(start, intervene)
    services = Services(membrane)
    body.env = services
    if getattr(body, 'ways', None) is not None:  # action ids belong to this world only
        body.ways.enter_world(f'a2:{A2_SRC}:seed{seed}')
    statuses, pointed, wall, nll = Counter(), 0, [], []
    abort = None if abort is None else {'window': 50, 'ratio': 2.0, 'base': 100, 'at': 2000, 'max_s': 20.0,
                                        'quiet': 150, 'quiet_after': 300, **abort}
    last_verdict, stopped = start, None
    for t in range(start, start + ticks):
        services.membrane_tick = t
        events = world.events(t)
        obs, deferred = membrane.compose(t, events, world.fill)
        held = {id(e) for e in deferred}
        world.on_delivered(t, [e for e in events if id(e) not in held])
        world.defer(deferred)
        t0 = time.perf_counter()
        result = body.step(obs)
        wall.append(time.perf_counter() - t0)
        raw, info = result if isinstance(result, tuple) else (result, {})
        record_issue(membrane, t, raw, body)
        internal = bytes(getattr(body, 'internal_act', b'') or b'')
        if internal:  # her internal acts are her experience too: addressable in the membrane
            membrane.note(t, 'internal', blob=membrane.ledger.put_blob(internal), length=len(internal))
        if info.get('nll_bits') is not None:
            nll.append(info['nll_bits'])
        if info.get('timing') is not None:  # per-stage wall clock, one line per tick (R007 I5)
            with open(Path(out) / 'timing.jsonl', 'a', encoding='utf-8', newline='') as tf:
                tf.write(json.dumps({'tick': t, 'step_wall': wall[-1], **info['timing']}) + '\n')
        choice = getattr(body, 'last_choice', None)
        if choice is not None and choice.get('tick') == t:  # the body keeps only a bounded tail (R007 I6)
            with open(Path(out) / 'choices.jsonl', 'a', encoding='utf-8', newline='') as cf:
                cf.write(json.dumps(choice, default=str) + '\n')
        if raw.startswith('→我：'.encode('utf-8')):  # addressed to herself: an internal act, not the world's
            statuses['internal'] += 1
            raw = b''
        else:
            statuses[parse_action(raw).status] += 1
        act = membrane.submit(t, raw, {'wall_s': wall[-1]})
        if act is not None:
            ref = pointed_text(membrane, t, act.content)
            pointed += ref is not None
            world.on_action(t, act, referenced_text=ref)
        if on_tick is not None:  # per-tick record, written as it happens (never only at the end)
            on_tick(t, obs, raw, act, wall[-1])
        if checkpoint_every and (t + 1) % checkpoint_every == 0:
            checkpoint(body, world, ledger, Path(checkpoint_dir or Path(out) / 'checkpoints') / f't{t + 1}', t + 1,
                       seed=seed, tick_bytes=tick_bytes, book=book, switches=switches,
                       switch_config_hash=getattr(world, 'config_hash', None))
        if getattr(body, 'last_verdicts', 0):
            last_verdict = t
        if abort is not None:
            stopped = _abort_reason(abort, wall, t, start, last_verdict)
            if stopped is not None:
                where = Path(checkpoint_dir or Path(out) / 'checkpoints') / f't{t + 1}'
                checkpoint(body, world, ledger, where, t + 1, seed=seed, tick_bytes=tick_bytes, book=book,
                           switches=switches, switch_config_hash=getattr(world, 'config_hash', None))
                (Path(out) / 'abort.json').write_text(json.dumps({'tick': t, 'reason': stopped, 'checkpoint': str(where)}),
                                                      encoding='utf-8')
                print('abort', t, stopped, flush=True)
                break
        if log_every and (t + 1) % log_every == 0:
            print(t + 1, dict(statuses), f'{sum(wall[-log_every:]) / log_every:.2f}s/tick',
                  f'nll {sum(nll[-log_every:]) / max(1, len(nll[-log_every:])):.2f} bits', flush=True)
    received = getattr(body, 'received', None)
    if received is not None:  # the third settlement state: still pending when this run ends (R-001)
        membrane.note(start + len(wall) - 1, 'pending_at_end', tasks=received.outstanding(), unread=received.unread)
    closes = Counter(r.det.get('status') for r in ledger.records if r.kind == 'obligation_close')  # examiner side
    d1 = getattr(world, '_d1', None)  # metering channel: D1 help readouts and its world-side compute
    d1_report = None if d1 is None else {**d1.state()['counters'], 'meter': d1.meter.snapshot(),
                                         'level': dict(d1.level),
                                         'withheld_teaching_demo': world.withheld_teaching_demo}
    ledger.close()  # release the writer lock: a fork or a resume may open this ledger next
    return {'ticks': len(wall), 'aborted': stopped, 'statuses': dict(statuses), 'pointed': pointed, 'closures': dict(closes),
            'wall_mean_s': sum(wall) / len(wall), 'nll_bits_mean': sum(nll) / max(1, len(nll)), 'd1': d1_report}
