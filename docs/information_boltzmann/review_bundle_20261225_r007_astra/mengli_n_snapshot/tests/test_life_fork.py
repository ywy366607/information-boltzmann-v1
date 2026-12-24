"""Resume and fork of an A2 life (three-review verdict 12-22, runner items), CPU only, with a
deterministic stand-in body: a life run straight through and a life checkpointed, forked into a
new directory and resumed produce the same ledger after the fork point; the parent is untouched."""
import hashlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mengli_n.a2_life import fork, live  # noqa: E402
from scripts.exam.ledger import Ledger  # noqa: E402  (the pinned world's package, put on the path by a2_life)


class Echo:
    """Says a line derived from everything it has read; state is its running digest."""
    ways = None

    def __init__(self):
        self.h = hashlib.sha256()
        self.tick = 0
        self.internal_act = b''

    def step(self, obs):
        self.h.update(obs)
        self.tick += 1
        d = self.h.hexdigest()
        if int(d[0], 16) < 4:
            return f'→Dana：hello {d[:4]}\n'.encode(), {}
        return b'', {}

    def save(self, path):
        Path(path).write_text(json.dumps({'tick': self.tick, 'h': self.h.hexdigest(), 'log': self._log}))

    def restore(self, path):
        st = json.loads(Path(path).read_text())
        self.tick, self._log = st['tick'], st['log']
        self.h = hashlib.sha256()
        for chunk in self._log:
            self.h.update(bytes.fromhex(chunk))


class Logged(Echo):
    def __init__(self):
        super().__init__()
        self._log = []

    def step(self, obs):
        self._log.append(bytes(obs).hex())
        return super().step(obs)


def semantic(out, since_tick):
    led = Ledger(Path(out) / 'ledger', read_only=True)
    return [(r.kind, r.tick, json.dumps(r.det, sort_keys=True)) for r in led.records if r.tick >= since_tick]


def test_fork_and_resume_continue_the_same_life(tmp_path):
    straight = tmp_path / 'straight'
    live(Logged(), straight, ticks=24, seed=7, log_every=0, tick_bytes=400)
    parent = tmp_path / 'parent'
    live(Logged(), parent, ticks=12, seed=7, log_every=0, tick_bytes=400, checkpoint_every=12)
    point = parent / 'checkpoints' / 't12'
    before = (parent / 'ledger' / 'ledger.jsonl').read_bytes()
    child = tmp_path / 'child'
    meta = fork(parent, point, child)
    assert meta['next_tick'] == 12
    live(Logged(), child, ticks=12, seed=7, log_every=0, tick_bytes=400, resume_from=point)
    assert (parent / 'ledger' / 'ledger.jsonl').read_bytes() == before  # the parent is only read
    assert semantic(child, 0) == semantic(straight, 0)
