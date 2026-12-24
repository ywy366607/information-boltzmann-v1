"""Family life: one life lived through a sequence of families, the cost of each measured on
copies (property graph R.N02, the C_k experiment; replaces ``g21_life``).

* A *source* is one world for one seed. ``DomainsSource`` wraps the G21 ``domains`` tree;
  ``WorldSpecSource`` wraps any G23-style ``WorldSpec`` (G25 ``gen_cyclic`` uses the same
  contract). The runner never sees a world type, a rule or a hypothesis table: only material
  bytes by address, answers to questions she addresses to the world, and probe scores.
* The schedule is a list of segments ``{'family', 'mode', 'ticks'}``. ``fixed`` lives the family
  for exactly ``ticks`` ticks without probes; ``measured`` lives it for exactly ``ticks`` ticks and
  probes it until mastery is confirmed (the C_k experiment: measurement never changes her life,
  integrator review 12-22 on #94); ``mastery`` ends the segment once mastery is confirmed (kept
  for calibration tools; the host then decides her schedule from her hidden state). Where a segment starts is world state, saved with
  every checkpoint, so fork and resume continue the same schedule.
* Material by address: tick ``i`` of a segment reads page ``i`` (``book`` bytes from offset
  ``i * book``) whatever else the tick shows, so arms forked from one prefix read the same bytes.
* Asking: ``→世界：<question>`` is answered by the family's own rule as a receipt on the next
  tick; asked queries are logged, and probes she asked about are not scored (G22-1).
* Cost of a segment, three columns never converted into one another: ticks (and material bytes
  addressed), body seconds (``step`` wall time, CUDA synchronised), and contacts (questions to the
  world). Probing time is measurement and is not charged to her. A ``mastery`` segment that hits
  the cap is recorded ``censored`` at the cap.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from mengli_n.a2_life import QuietMembrane, Services, checkpoint, fork, record_issue  # noqa: F401 (re-exported)
from scripts.exam.ledger import Ledger
from scripts.exam.membrane import Event

WORLD_SRC = os.environ.get('MENGLI_WORLD_SRC', 'E:/mengli-runs/a2_world_gemini/src')
WORLD_NAMES = ('世界', 'world')


def _world_path() -> None:
    if WORLD_SRC not in sys.path:
        sys.path.append(WORLD_SRC)


class DomainsSource:
    """The G21 ``domains`` tree for one seed. Material wraps around at its length."""

    def __init__(self, seed: int):
        _world_path()
        self.seed = seed
        self._mat = importlib.import_module('domains.material')
        self._probes = importlib.import_module('domains.probes')
        self._qa = importlib.import_module('domains.qa')
        self._key = importlib.import_module('domains.rules').canonical_query_key
        self.tag = f'g21:{WORLD_SRC}:seed{seed}'

    def material(self, family: str, offset: int, length: int) -> bytes:
        total = self._mat.material_length(family, self.seed)
        off = offset % total
        data = self._mat.material(family, self.seed, off, min(length, total - off))
        while len(data) < length:
            data += self._mat.material(family, self.seed, 0, min(length - len(data), total))
        return data

    def query_key(self, family: str, question: bytes):
        q = self._qa.parse_question(family, question.strip().split(b'\n')[-1])
        return None if q is None else tuple(self._key(family, q))

    def answer(self, family: str, question: bytes) -> bytes:
        return self._qa.answer(family, question)

    def probes(self, family: str) -> list:
        return self._probes.probe_prompts(family, self.seed)

    def grade(self, family: str, item_id: str, answer: bytes) -> bool:
        return bool(self._probes.grade(family, item_id, answer))


class WorldSpecSource:
    """A G23-contract world (``worlds.<module>.WORLD``) for one seed; material is defined for
    every offset (epochs reordered by the world)."""

    def __init__(self, module: str, seed: int, **material_kw):
        _world_path()
        self.seed, self.kw = seed, material_kw
        self.world = importlib.import_module(f'worlds.{module}').WORLD
        self._core = importlib.import_module('worlds.core')
        self._probes = importlib.import_module('worlds.probes')
        self.tag = f'{module}:{WORLD_SRC}:seed{seed}:{json.dumps(material_kw, sort_keys=True)}'

    def material(self, family: str, offset: int, length: int) -> bytes:
        return self._core.material(self.world, family, self.seed, offset, length, **self.kw)

    def query_key(self, family: str, question: bytes):
        text = self._core.strip_qa_wrapper(question.decode('utf-8', 'replace'))
        q = self.world.parse_question(family, text.encode('utf-8')) if text else None
        return None if q is None else tuple(self.world.canonical_key(family, q))

    def answer(self, family: str, question: bytes) -> bytes:
        return self._core.answer(self.world, family, question, self.seed)

    def probes(self, family: str) -> list:
        return self._probes.probe_prompts(self.world, family, self.seed)

    def practice(self, family: str) -> list:
        return self._core.practice_questions(self.world, family, self.seed)

    def grade(self, family: str, item_id: str, answer: bytes) -> bool:
        return bool(self._probes.grade(self.world, family, item_id, answer))


class G25Source:
    """G25 ``gen_cyclic`` through its opaque ``PublicWorldHandle`` (bytes, answers, probes,
    grading). Families are integer ids; ``num_families`` may exceed the life's families so a cut
    arm can take an unused private family. Asked-question keys come from the world's own question
    parser: harness side, never shown to her."""

    def __init__(self, seed: int, mode: str, num_families: int = 9, derivation_ratio: float = 0.0,
                 derivation_style: str = 'none'):
        _world_path()
        w = importlib.import_module('worlds.gen_cyclic.world')
        self._gen = importlib.import_module('worlds.gen_cyclic.generator')
        self._pr = importlib.import_module('worlds.gen_cyclic.probes')
        self._core = importlib.import_module('worlds.core')
        self.seed, self.handle = seed, w.open_world(seed, mode, num_families=num_families)
        self.kw = {'derivation_ratio': derivation_ratio, 'derivation_style': derivation_style}
        self.tag = f'gen_cyclic:{WORLD_SRC}:seed{seed}:{mode}:{num_families}:{json.dumps(self.kw, sort_keys=True)}'

    def material(self, family, offset: int, length: int) -> bytes:
        return self.handle.material(int(family), offset, length, **self.kw)

    def query_key(self, family, question: bytes):
        text = self._core.strip_qa_wrapper(question.decode('utf-8', 'replace'))
        if not text:
            return None
        key = self._pr._parse_question_to_key(self._gen.make_family(self.seed, int(family)), text.encode('utf-8'))
        return None if key is None else tuple(key)

    def answer(self, family, question: bytes) -> bytes:
        return self.handle.answer(int(family), question)

    def probes(self, family) -> list:
        return self.handle.probe_prompts(int(family))

    def practice(self, family) -> list:
        return self.handle.practice_questions(int(family))

    def grade(self, family, item_id: str, answer: bytes) -> bool:
        return bool(self.handle.grade(int(family), item_id, answer))


def segments(families, mode: str = 'mastery', ticks: int = 200) -> list[dict]:
    return [{'family': f, 'mode': mode, 'ticks': ticks} for f in families]


class FamilyWorld:
    def __init__(self, source, schedule: list[dict], *, book: int = 1400):
        self.sources = source if isinstance(source, dict) else {'main': source}
        self.source, self.book = self.sources['main'], book
        self.schedule = [dict(s, source=s.get('source', 'main')) for s in schedule]
        for s in self.schedule:  # which world a segment came from is part of the lived past
            s['source_tag'] = self.sources[s['source']].tag
        self.seg, self.seg_start = 0, 0          # current segment and the tick it started
        self.pending: list[list] = []            # [due, action_id, reply]
        self.asked: dict[str, list] = {}

    def src(self, seg: int):
        return self.sources[self.schedule[seg]['source']]

    def asked_key(self, seg: int) -> str:
        return f"{self.schedule[seg]['source']}/{self.schedule[seg]['family']}"

    def place(self, t: int) -> tuple[str | None, int]:
        if self.seg >= len(self.schedule):
            return None, t - self.seg_start
        return self.schedule[self.seg]['family'], t - self.seg_start

    def advance(self, t: int) -> None:
        """The current segment ends after tick ``t``; the next starts at ``t + 1``."""
        self.seg, self.seg_start = self.seg + 1, t + 1

    def events(self, t: int) -> list:
        out = [Event(f'fam:{aid}', '世界', reply, 'receipt', (aid,), {}, due)
               for due, aid, reply in self.pending if due <= t]
        self.pending = [p for p in self.pending if p[0] > t]
        return out

    def fill_for(self, t: int):
        family, i = self.place(t)
        src = self.src(self.seg) if family is not None else None

        def fill(room: int) -> bytes:
            if family is None:
                return b''
            return src.material(family, i * self.book, self.book)[:room]  # address moves by `book`
        return fill

    def defer(self, deferred) -> None:
        self.pending.extend([e.due, e.action_ids[0], e.text] for e in deferred)

    def on_action(self, t: int, act) -> bool:
        if act is None or act.target not in WORLD_NAMES:
            return False
        family, _ = self.place(t)
        if family is None:
            return False
        q = act.content.encode('utf-8')
        src = self.src(self.seg)
        key = src.query_key(family, q)
        if key is not None:
            self.asked.setdefault(self.asked_key(self.seg), []).append(list(key))
        self.pending.append([t + 1, act.action_id, src.answer(family, q).decode('utf-8', 'replace')])
        return True

    def state(self) -> dict:
        return {'tag': self.source.tag, 'schedule': self.schedule, 'book': self.book, 'seg': self.seg,
                'seg_start': self.seg_start, 'pending': self.pending, 'asked': self.asked}

    def load(self, st: dict, next_tick: int) -> None:
        """Restore. The lived past must match: same world, same book, same segments up to and
        including the current one once it has started. Segments not yet begun may differ: that is
        the intervention of a cut arm (another family, or matched fixed exposure, from here on)."""
        for k in ('tag', 'book'):
            mine = self.source.tag if k == 'tag' else getattr(self, k)
            if st[k] != mine:
                raise RuntimeError(f'checkpoint world {k} {st[k]!r} != {mine!r}')
        lived = st['seg'] + (st['seg_start'] < next_tick)  # the current segment is past once it has begun
        if st['schedule'][:lived] != self.schedule[:lived]:
            raise RuntimeError('checkpoint schedule differs in segments already lived')
        self.seg, self.seg_start, self.pending, self.asked = st['seg'], st['seg_start'], st['pending'], st['asked']


def probe_bytes(body, prompt: bytes) -> bytes:
    """What she hears for a probe (body review 12-22: the old rule appended a newline after
    ``A: ``, so she answered on a fresh line, a form the material never shows). The prompt starts
    on a fresh line; a prompt whose last line is an answer cue (``A:``) is heard as is, so her
    next bytes are the answer in the taught form; a bare question gets the newline after it."""
    ctx = getattr(body, 'context', b'\n')
    lead = b'' if not ctx or ctx[-1] == 10 or prompt.startswith(b'\n') else b'\n'
    last = prompt.rstrip(b' ').split(b'\n')[-1]
    if last.startswith(b'A:'):
        return lead + prompt
    return lead + (prompt if prompt.endswith(b'\n') else prompt + b'\n')


@torch.no_grad()
def greedy_answer(body, prompt: bytes, limit: int = 12) -> bytes:
    """Her answer to a prompt on a copy of her state: hear the prompt, decode greedily to a
    newline. Nothing she has learned or holds changes; the state is restored."""
    from mengli_n.body import PEEK, NEWLINE
    saved = body._branch()
    try:
        body._hear(probe_bytes(body, prompt))
        out = bytearray()
        for _ in range(limit):
            logits, body.state = body._run(PEEK)
            nxt = int(torch.argmax(logits[-1]))
            body.context.append(nxt)
            if nxt == NEWLINE:
                break
            out.append(nxt)
        return bytes(out).strip()
    finally:
        body._return(saved)


def probe(body, world: FamilyWorld, seg: int) -> dict:
    """Score the sealed probes of segment ``seg``'s family on a copy; probes whose query she
    asked are skipped. Only scores are returned, never prompts or answers."""
    src, family = world.src(seg), world.schedule[seg]['family']
    asked = {tuple(a) for a in world.asked.get(world.asked_key(seg), [])}
    right = n = excluded = unmatched = 0
    said = set()  # how many different answers she gave (a constant answer scores at chance whatever the prompt)
    for item_id, prompt in src.probes(family):
        key = src.query_key(family, prompt)
        if key is None:
            unmatched += 1
        elif key in asked:
            excluded += 1
            continue
        n += 1
        ans = greedy_answer(body, prompt)
        said.add(ans)
        right += src.grade(family, item_id, ans)
    return {'family': family, 'n': n, 'right': right, 'acc': right / max(1, n), 'excluded': excluded,
            'unmatched': unmatched, 'asked': len(asked), 'distinct': len(said)}


def retention(body, world: FamilyWorld, upto: int | None = None) -> list[dict]:
    """Probe every segment lived so far on copies (knowledge retention, R.c075's target): the
    same sealed probes, the same exclusions. A measurement; nothing about her changes."""
    out = []
    for seg in range(world.seg if upto is None else upto):
        if world.schedule[seg]['mode'] in ('mastery', 'measured'):
            r = probe(body, world, seg)
            r['seg'] = seg
            out.append(r)
    return out


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def live(body, out: Path, source, schedule: list[dict], *, ticks: int, book: int = 1400, tick_bytes: int = 1600,
         probe_every: int = 25, threshold: float = 0.9, min_judged: float = 0.75, early_every: int = 5, early_until: int = 25,
         on_tick=None, resume_from: Path | None = None,
         checkpoint_every: int = 0, checkpoint_at_segments: tuple = (), stop_after_segment: int | None = None,
         log_every: int = 50) -> dict:
    """Live at most ``ticks`` ticks (or until the schedule ends, or segment ``stop_after_segment``
    ends). ``checkpoint_at_segments``: save a resumable point at the start of those segments
    (the fork points of cut arms). Returns per-segment costs and probe scores."""
    out = Path(out)
    if any(s['mode'] in ('mastery', 'measured') and s['ticks'] % probe_every for s in schedule):
        raise ValueError('a mastery cap must be a multiple of probe_every (the last probe falls on the cap)')
    ledger = Ledger(out / 'ledger')
    membrane = QuietMembrane(ledger, tick_bytes=tick_bytes)
    world = FamilyWorld(source, schedule, book=book)
    services = Services(membrane)
    body.env = services
    if getattr(body, 'ways', None) is not None:
        body.ways.enter_world(f'fam:{world.source.tag}')
    start, costs, acc = 0, [], {'secs': 0.0, 'asks': 0, 'first': None, 'mastered': None}
    rules = {'book': book, 'tick_bytes': tick_bytes, 'probe_every': probe_every, 'threshold': threshold,
             'min_judged': min_judged,
             'early_every': early_every, 'early_until': early_until, 'confirm': 2}
    if resume_from is not None:
        meta = json.loads((Path(resume_from) / 'meta.json').read_text(encoding='utf-8'))
        if meta.get('rules') != rules:
            raise RuntimeError(f"checkpoint rules {meta.get('rules')} != {rules}")
        if len(ledger.records) != meta['ledger_len'] or ledger.head != meta['ledger_head']:
            raise RuntimeError('out does not hold exactly the checkpoint ledger prefix (use fork)')
        world.load(json.loads((Path(resume_from) / 'world.json').read_text(encoding='utf-8')), meta['next_tick'])
        body.restore(str(Path(resume_from) / 'body.pt.gz'))
        start, costs, acc = meta['next_tick'], meta['costs'], meta['acc']

    def save_point(t_next: int, name: str) -> None:
        checkpoint(body, world, ledger, out / 'checkpoints' / name, t_next, world_src=WORLD_SRC, costs=costs, acc=acc,
                   rules=rules)

    probes_log, wall = [], []
    t = start
    while t < start + ticks and world.seg < len(world.schedule):
        seg = world.schedule[world.seg]
        family, i = world.place(t)
        if i == 0 and world.seg in checkpoint_at_segments and not (out / 'checkpoints' / f'seg{world.seg}').exists():
            save_point(t, f'seg{world.seg}')
        services.membrane_tick = t
        obs, deferred = membrane.compose(t, world.events(t), world.fill_for(t))
        world.defer(deferred)
        _sync()
        t0 = time.perf_counter()
        raw, _info = body.step(obs)
        _sync()
        wall.append(time.perf_counter() - t0)
        acc['secs'] += wall[-1]
        record_issue(membrane, t, raw, body)
        internal = bytes(getattr(body, 'internal_act', b'') or b'')
        if internal:
            membrane.note(t, 'internal', blob=ledger.put_blob(internal), length=len(internal))
        if raw.startswith('→我：'.encode('utf-8')):
            raw = b''
        act = membrane.submit(t, raw, {'wall_s': wall[-1]})
        acc['asks'] += world.on_action(t, act)
        measured = seg['mode'] in ('mastery', 'measured')
        due = (i + 1) % probe_every == 0 or (i + 1 <= early_until and (i + 1) % early_every == 0)
        end = i + 1 >= seg['ticks']
        if measured and acc['mastered'] is None and due:  # probing stops once mastery is confirmed
            r = probe(body, world, world.seg)
            r.update(tick=t, seg=world.seg, seg_tick=i + 1)
            probes_log.append(r)
            membrane.note(t, 'probe_score', family=family, seg=world.seg, acc=r['acc'], n=r['n'], asked=r['asked'])
            # mastery needs enough judgeable probes: at least 8 and min_judged of all (asking cannot empty the exam)
            passed = r['acc'] >= threshold and r['n'] >= max(8, min_judged * (r['n'] + r['excluded']))
            if not passed:
                acc['first'] = None
            elif acc['first'] is None:  # mastery is two passes in a row (world review W7: small exams)
                acc['first'] = {'ticks': i + 1, 'secs': acc['secs'], 'asks': acc['asks']}
            else:
                acc['mastered'] = acc['first']
                end = end or seg['mode'] == 'mastery'  # only a mastery segment ends early
        censored = None
        if end:
            here = {'ticks': i + 1, 'secs': acc['secs'], 'asks': acc['asks']}
            censored = measured and acc['mastered'] is None
            at = (acc['mastered'] if measured else None) or here  # cost at the first of the two passes
            costs.append({'seg': world.seg, 'family': family, 'mode': seg['mode'], 'ticks': at['ticks'],
                          'bytes': at['ticks'] * book, 'secs': at['secs'], 'asks': at['asks'], 'censored': censored,
                          'start': world.seg_start, 'lived': i + 1})
            membrane.note(t, 'segment_cost', **costs[-1])
            acc = {'secs': 0.0, 'asks': 0, 'first': None, 'mastered': None}
            ended = world.seg
            world.advance(t)
        if on_tick is not None:
            on_tick(t, obs, raw, act, wall[-1])
        t += 1
        if checkpoint_every and t % checkpoint_every == 0:
            save_point(t, f't{t}')
        if log_every and t % log_every == 0:
            print(t, family, f'{np.mean(wall[-log_every:]):.2f}s/tick', probes_log[-1:] if probes_log else '', flush=True)
        if censored is not None and stop_after_segment is not None and ended >= stop_after_segment:
            break
    if (world.seg < len(world.schedule) and world.place(t)[1] == 0 and world.seg in checkpoint_at_segments
            and not (out / 'checkpoints' / f'seg{world.seg}').exists()):
        save_point(t, f'seg{world.seg}')
    ledger.close()
    return {'next_tick': t, 'seg': world.seg, 'costs': costs, 'probes': probes_log,
            'wall_mean_s': float(np.mean(wall)) if wall else 0.0,
            'asked': {f: len(v) for f, v in world.asked.items()}, 'asked_keys': world.asked}
