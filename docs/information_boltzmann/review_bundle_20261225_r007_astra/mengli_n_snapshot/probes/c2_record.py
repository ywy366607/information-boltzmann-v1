"""R007 calibration C2, stage 1 (GPU, frozen 16351 trunk, no learning): record addressing keys.

A silent reader lives in the pinned A2 world v2 (D1 and g1 on, same switches as the planned long
life). Each tick it reads the observation with the frozen trunk (no gradient, nothing updated
except the recurrent state, exactly as a body that never learns), and stores, for every word
segment of every tagged line and of the book page, the key at four byte-level positions of the
same forward (design 2.1): encoder exit (layer 3 output), layer 28 input, layer 31 input,
final_norm output. Keys are fp16. A segment ending on the observation's last byte is keyed at
position 0 of the next read (mengli_n.address convention).

The examiner side (never seen by the reader): per tick the task records (to_dict) and the D1
demonstration log, written to a separate file for the CPU analysis (stage 2) and the world-law
ruler C4.

    D:/conda_envs/vox/python.exe probes/c2_record.py --seed 7 --ticks 500 --out E:/mengli-runs/addressing/c2/s7
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mengli_n import a2_life  # noqa: E402  (pins the world source first)
from mengli_n.address import segments  # noqa: E402
from mengli_n.body import MengLiN as Body  # noqa: E402

LAYERS = ('enc_out', 'l28_in', 'l31_in', 'final')


class Reader:
    """Frozen trunk, silent. Not a candidate body: a measuring instrument (design 4, C2)."""

    def __init__(self, out: Path, device: str):
        self.b = Body(device=device, ways=False, notes=False, credit=False)
        for p in self.b.params:
            p.requires_grad_(False)
        base = self.b.body.base
        self.cap: dict[str, list] = {k: [] for k in LAYERS}
        self.hooks = [
            base.layers[3].register_forward_hook(lambda m, a, o: self.cap['enc_out'].append(o[0][0].detach())),
            base.layers[28].register_forward_pre_hook(lambda m, a: self.cap['l28_in'].append(a[0][0].detach())),
            base.layers[31].register_forward_pre_hook(lambda m, a: self.cap['l31_in'].append(a[0][0].detach())),
            base.final_norm.register_forward_hook(lambda m, a, o: self.cap['final'].append(o[0].detach())),
        ]
        self.out = out
        self.keys = {k: [] for k in LAYERS}
        self.meta: list[dict] = []
        self.pending: dict | None = None
        self.tick = 0
        self.timing: list[float] = []

    def step(self, obs: bytes):
        t0 = time.perf_counter()
        if obs:
            for v in self.cap.values():
                v.clear()
            with torch.no_grad():
                _, self.b.state = self.b._run(obs)
            self.b._detach_stream()
            self.b._append(obs)
            hid = {k: torch.cat(v, 0).float().cpu() if v else None for k, v in self.cap.items()}
            n = len(obs)
            if any(h is None or h.shape[0] != n for h in hid.values()):
                raise RuntimeError(f'tick {self.tick}: hooked lengths {[None if h is None else h.shape[0] for h in hid.values()]} != {n}')
            if self.pending is not None:
                self._put(hid, 0, self.pending)
                self.pending = None
            for seg in segments(obs):
                entry = {'tick': self.tick, **seg}
                if seg['end'] >= n:
                    self.pending = entry
                    continue
                self._put(hid, seg['end'], entry)
            # the book page: untagged bytes after the tagged block are segmented with the same WORD rule
            tagged_end = max((s['line_end'] for s in segments(obs)), default=0)
            text = obs[tagged_end:].decode('utf-8', 'replace')
            from mengli_n.address import WORD
            byte_at = [tagged_end]
            for ch in text:
                byte_at.append(byte_at[-1] + len(ch.encode('utf-8')))
            for w in WORD.finditer(text):
                s, e = byte_at[w.start()], byte_at[w.end()]
                if e >= n:
                    continue  # the page's last word: dropped (book segments are distractors only)
                self._put(hid, e, {'tick': self.tick, 'text': w.group(0), 'start': s, 'end': e, 'in_tag': False,
                                   'tag': None, 'book': True})
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.timing.append(time.perf_counter() - t0)
        self.tick += 1
        return b''

    def _put(self, hid, pos, entry):
        for k in LAYERS:
            self.keys[k].append(hid[k][pos].half())
        self.meta.append(entry)

    def save(self):
        self.out.mkdir(parents=True, exist_ok=True)
        torch.save({k: torch.stack(v) if v else torch.zeros(0, 256, dtype=torch.float16) for k, v in self.keys.items()},
                   self.out / 'keys.pt')
        with open(self.out / 'meta.jsonl', 'w', encoding='utf-8', newline='') as f:
            for m in self.meta:
                f.write(json.dumps(m, ensure_ascii=False) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--ticks', type=int, default=500)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    reader = Reader(out, a.device)
    exam = open(out / 'examiner.jsonl', 'w', encoding='utf-8', newline='')
    stream = open(out / 'stream.jsonl', 'w', encoding='utf-8', newline='')
    holder = {}

    def on_tick(t, obs, raw, act, wall):
        stream.write(json.dumps({'tick': t, 'obs': obs.decode('utf-8', 'replace'), 'wall': wall}, ensure_ascii=False) + '\n')
        w = holder['world']
        inner = getattr(w, '_world', w)
        tasks = {tid: tr.to_dict() for tid, tr in inner.tasks.tasks.items()}
        d1 = getattr(w, '_d1', None)
        exam.write(json.dumps({'tick': t, 'tasks': tasks,
                               'd1': None if d1 is None else d1.state().get('counters')}, ensure_ascii=False) + '\n')

    orig = a2_life.make_world

    def make_world(*args, **kw):
        ledger, membrane, world = orig(*args, **kw)
        holder['world'] = world
        return ledger, membrane, world

    a2_life.make_world = make_world
    t0 = time.time()
    res = a2_life.live(reader, out / 'life', ticks=a.ticks, seed=a.seed, log_every=50, on_tick=on_tick,
                       switches={'d1_demo': True, 'roster_g1': True})
    exam.close(); stream.close()
    reader.save()
    summary = {'seed': a.seed, 'ticks': a.ticks, 'entries': len(reader.meta), 'wall_s': time.time() - t0,
               'read_s_mean': float(np.mean(reader.timing)), 'read_s_max': float(np.max(reader.timing)),
               'life': res, 'pin': a2_life.A2_SRC, 'trunk_digest': reader.b.trunk_digest()}
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('entries', 'wall_s', 'read_s_mean', 'read_s_max')}))


if __name__ == '__main__':
    main()
