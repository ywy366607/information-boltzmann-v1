"""Exam runner: drives one body through one world, tick by tick.

Per tick:  world events -> membrane composes the observation (confirmation
first) -> body.step in its own process -> membrane parses/issues the action ->
world reacts.  Around that loop the runner provides:

* restores, either at fixed ticks or automatically at the three boundaries the
  exam requires (``after_issue``: issued but unconfirmed; ``after_confirm``:
  confirmed, reply still pending; ``after_receipt``: a receipt just delivered);
  every restore happens in a fresh process, and the old process is kept for
  ``k`` more ticks as the *uninterrupted reference*: both get identical
  observations and must produce identical outputs, self-reported losses and
  state digests;
* extra consistency probes at chosen ticks (save -> shadow in a new process ->
  lockstep for ``k`` ticks), which never act on the world;
* checkpoints and resume, so a life can run in segments (<= 4 h each) and
  survive a crash: the ledger keeps the abandoned tail as history, marked by a
  ``resume`` record, and the effective history continues from the checkpoint.

Usage:  python -m scripts.exam.runner CONFIG.json [--resume]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from scripts.exam import checkers
from scripts.exam.body_host import BodyHost
from scripts.exam.ledger import Ledger, canonical, sha256_hex
from scripts.exam.membrane import Membrane
from scripts.exam.world import World

EXAM_VERSION = 1
AUTO_TRIGGERS = ("after_issue", "after_confirm", "after_receipt")
_EXAM_DIR = Path(__file__).resolve().parent


def _digest(obj) -> str:
    return sha256_hex(canonical(obj).encode("utf-8"))


def code_digest() -> str:
    h = hashlib.sha256()
    for p in sorted(_EXAM_DIR.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def _dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


class Runner:
    def __init__(self, cfg: dict, *, resume: bool = False, takeover: bool = False):
        self.cfg = cfg
        self.run_dir = Path(cfg["run_dir"]).resolve()
        self.body_dir = self.run_dir / "body"
        self.world_dir = self.run_dir / "world"
        self.ledger = Ledger(self.run_dir, takeover=takeover or resume)
        has_history = bool(self.ledger.records)
        if has_history and not resume:
            self.ledger.close()
            raise RuntimeError(f"{self.run_dir} already holds a run; pass resume=True to continue it")
        if not has_history and resume:
            self.ledger.close()
            raise RuntimeError(f"nothing to resume in {self.run_dir}")
        self.body_dir.mkdir(exist_ok=True)
        self.world_dir.mkdir(exist_ok=True)
        self.tick = 0
        self.host: BodyHost | None = None
        self.shadow: dict | None = None
        self.fired: set[str] = set()
        self.digest_missing_noted = False
        self.start_tick = self._resume() if has_history else self._fresh()

    # -- set-up ---------------------------------------------------------------
    def _membrane(self) -> Membrane:
        return Membrane(self.ledger, tick_bytes=int(self.cfg.get("tick_bytes", 256)),
                        confirm_silence=bool(self.cfg.get("confirm_silence", False)),
                        readback_window=int(self.cfg.get("readback_window", 4)))

    def _denied(self) -> list[str]:
        books = list(self.cfg["world"].get("book", {}).get("paths", []))
        registries = [f["path"] for f in self.cfg["world"].get("families", [])]
        return [str(self.run_dir)] + books + registries + list(self.cfg.get("denied", []))

    def _spawn(self, *, dry_services: bool = False) -> tuple[BodyHost, float]:
        spec = dict(self.cfg["body"])
        spec["allowed"] = [str(self.body_dir)] + list(spec.get("allowed", []))
        if self.cfg.get("deterministic"):
            spec["deterministic"] = True
        rb = (lambda action_id: self.membrane.readback(self.tick, action_id, log=False)) if dry_services \
            else (lambda action_id: self.membrane.readback(self.tick, action_id))
        t0 = time.perf_counter()
        host = BodyHost(spec, denied=self._denied(), services={"readback": rb},
                        timeout=float(self.cfg.get("body_timeout_s", 600)))
        return host, time.perf_counter() - t0

    def _fresh(self) -> int:
        self.membrane = self._membrane()
        self.world = World(self.cfg["world"], self.membrane)
        world_cfg = {k: v for k, v in self.cfg["world"].items() if k not in ("book", "families")}
        if "families" in self.cfg["world"]:
            # registries are named by content, not by where they sit on disk
            world_cfg["families"] = [{"prefix": f["prefix"], "sha256": f["sha256"]}
                                     for f in self.cfg["world"]["families"]]
        if "book" in self.cfg["world"]:
            world_cfg["book"] = {**{k: v for k, v in self.cfg["world"]["book"].items() if k != "paths"},
                                 "content": self.world.input_digests()["book"]}
        # det covers what defines the life (world content, body, exam code);
        # run mechanics (directories, checkpoints, probes) live in meas.
        self.ledger.append("run_start", 0, {
            "exam_version": EXAM_VERSION,
            "exam_code": code_digest(),
            "world_digest": _digest(world_cfg),
            "body_digest": _digest({k: v for k, v in self.cfg["body"].items() if k != "allowed"}),
            "world_seed": int(self.cfg["world"]["seed"]),
            "tick_bytes": int(self.cfg.get("tick_bytes", 256)),
        }, {"config": self.cfg, "config_digest": _digest(self.cfg), "started": time.time()})
        self.host, spawn_s = self._spawn()
        self.ledger.sync()
        return 0

    def _resume(self) -> int:
        recs = list(self.ledger.effective())
        if recs[-1].kind == "run_end":
            self.ledger.close()
            raise RuntimeError("run already finished")
        start = next(r for r in recs if r.kind == "run_start")
        stored = start.meas["config"]
        if _digest(stored) != start.meas["config_digest"]:
            raise RuntimeError("stored config does not match run_start digest")
        overrides = {k: v for k, v in self.cfg.items() if k in ("ticks", "body_timeout_s")}
        self.cfg = {**stored, **overrides}
        ckpts = [r for r in recs if r.kind == "checkpoint"]
        if ckpts:
            ck = ckpts[-1]
            self.ledger.append("resume", ck.tick, {"abandon_from": ck.seq + 1, "checkpoint_seq": ck.seq})
            self.membrane = self._membrane()
            self.world = World(self.cfg["world"], self.membrane)
            self.world.load(json.loads((self.run_dir / ck.det["world"]).read_text(encoding="utf-8")))
            self.host, _ = self._spawn()
            self.host.restore(str(self.run_dir / ck.det["body"]))
            self.fired = set(ck.det.get("fired", []))
            self.ledger.sync()
            return ck.tick + 1
        self.ledger.append("resume", 0, {"abandon_from": start.seq + 1, "checkpoint_seq": None})
        self.membrane = self._membrane()
        self.world = World(self.cfg["world"], self.membrane)
        self.host, _ = self._spawn()
        self.ledger.sync()
        return 0

    # -- the loop -------------------------------------------------------------
    def run(self) -> dict:
        ticks = int(self.cfg["ticks"])
        sync_every = int(self.cfg.get("sync_every", 1))
        try:
            for t in range(self.start_tick, ticks):
                self.tick = t
                events = self.world.events(t)
                obs, deferred = self.membrane.compose(t, events, self.world.fill)
                held = {id(e) for e in deferred}
                self.world.on_delivered(t, [e for e in events if id(e) not in held])
                self.world.defer(deferred)
                action, meas = self.host.step(obs)
                self._shadow_step(t, obs, action, meas)
                act = self.membrane.submit(t, action, meas)
                if act is not None:
                    self.world.on_action(t, act)
                self._record_violations(t, self.host)
                self._maybe_restore(t, act)
                self._maybe_start_probe(t)
                self._maybe_checkpoint(t)
                if (t + 1) % sync_every == 0:
                    self.ledger.sync()
            self._finish_shadow(truncated=True)
            self.host.close()
            self._record_violations(self.tick, self.host)
            report = checkers.check(self.ledger, self.cfg)
            self.ledger.append("run_end", self.tick, {"ticks": ticks}, {"finished": time.time()})
            self.ledger.sync()
            (self.run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
            return report
        finally:
            if self.shadow:
                self.shadow["host"].kill()
            if self.host:
                self.host.kill()
            self.ledger.close()

    def _record_violations(self, t: int, host: BodyHost | None) -> None:
        for path in (host.take_violations() if host else []):
            self.ledger.append("violation", t, {"check": "forbidden_access",
                                                "path_digest": sha256_hex(path.encode())}, {"path": path})

    def _digest_or_note(self, host: BodyHost, t: int) -> str | None:
        d = host.digest()
        if d is None and self.cfg.get("consistency", {}).get("require_digest", True) \
                and not self.digest_missing_noted:
            self.ledger.append("violation", t, {"check": "no_state_digest"})
            self.digest_missing_noted = True
        return d

    # -- restores (old process becomes the uninterrupted reference) -----------
    def _restore_reason(self, t: int, act) -> str | None:
        rcfg = self.cfg.get("restore", {})
        if t in set(int(x) for x in rcfg.get("at", [])):
            return "scheduled"
        auto = [a for a in rcfg.get("auto", []) if a in AUTO_TRIGGERS and a not in self.fired]
        if not auto:
            return None
        obs_rec = next(r for r in reversed(self.ledger.records) if r.kind == "obs" and r.tick == t)
        if "after_issue" in auto and act is not None:
            return "after_issue"
        if "after_receipt" in auto and "receipt" in obs_rec.det.get("event_kinds", {}).values():
            return "after_receipt"
        if "after_confirm" in auto and obs_rec.det.get("confirmed_tick") is not None:
            ct = int(obs_rec.det["confirmed_tick"])
            if any(a.tick == ct for a in self.membrane.state.actions.values()):
                return "after_confirm"
        return None

    def _maybe_restore(self, t: int, act) -> None:
        reason = self._restore_reason(t, act)
        if reason is None:
            return
        if reason != "scheduled":
            self.fired.add(reason)
        path = self.body_dir / f"restore_{t:08d}"
        rel = path.relative_to(self.run_dir).as_posix()
        save_s = self.host.save(str(path))
        self.ledger.append("save", t, {"path": rel, "reason": reason},
                           {"save_wall_s": save_s, "state_bytes": _dir_bytes(path)})
        old = self.host
        self.host, spawn_s = self._spawn()
        restore_s = self.host.restore(str(path))
        self.ledger.append("restore", t, {"path": rel, "reason": reason},
                           {"spawn_wall_s": spawn_s, "restore_wall_s": restore_s})
        if self.shadow is None:
            old.services["readback"] = lambda action_id: self.membrane.readback(self.tick, action_id, log=False)
            self._begin_shadow(old, t, role="reference", digest_live=self._digest_or_note(self.host, t))
        else:
            old.close()
            self._record_violations(t, old)

    # -- consistency probes ----------------------------------------------------
    def _maybe_start_probe(self, t: int) -> None:
        ccfg = self.cfg.get("consistency", {})
        if self.shadow is not None or t not in set(int(x) for x in ccfg.get("at", [])):
            return
        path = self.body_dir / f"shadow_{t:08d}"
        self.host.save(str(path))
        shadow, _ = self._spawn(dry_services=True)
        shadow.restore(str(path))
        self._begin_shadow(shadow, t, role="probe", digest_live=self._digest_or_note(self.host, t))

    def _begin_shadow(self, host: BodyHost, t: int, *, role: str, digest_live: str | None) -> None:
        d_other = host.digest()
        self.shadow = {"host": host, "start": t, "role": role, "mismatch": [], "nll_mismatch": [],
                       "left": int(self.cfg.get("consistency", {}).get("k", 8)),
                       "digest_at_start": None if digest_live is None else digest_live == d_other}

    def _shadow_step(self, t: int, obs: bytes, action: bytes, meas: dict) -> None:
        sh = self.shadow
        if sh is None:
            return
        s_action, s_meas = sh["host"].step(obs)
        self._record_violations(t, sh["host"])
        if s_action != action:
            sh["mismatch"].append(t)
        if s_meas.get("nll_bits") != meas.get("nll_bits"):
            sh["nll_mismatch"].append(t)
        sh["left"] -= 1
        if sh["left"] <= 0:
            self._finish_shadow()

    def _finish_shadow(self, truncated: bool = False) -> None:
        sh = self.shadow
        if sh is None:
            return
        d_live, d_other = self.host.digest(), sh["host"].digest()
        sh["host"].close()
        self._record_violations(self.tick, sh["host"])
        k = int(self.cfg.get("consistency", {}).get("k", 8))
        self.ledger.append("consistency", self.tick, {
            "start": sh["start"], "role": sh["role"], "steps": k - max(sh["left"], 0),
            "mismatch_ticks": sh["mismatch"], "nll_mismatch_ticks": sh["nll_mismatch"],
            "digest_at_start": sh["digest_at_start"],
            "digest_at_end": None if d_live is None else d_live == d_other,
            "truncated": truncated and sh["left"] > 0})
        self.shadow = None

    # -- checkpoints for resume ----------------------------------------------
    def _maybe_checkpoint(self, t: int) -> None:
        every = int(self.cfg.get("checkpoint_every", 0))
        if not every or (t + 1) % every != 0 or self.shadow is not None:
            return
        body_path = self.body_dir / f"ckpt_{t:08d}"
        save_s = self.host.save(str(body_path))
        world_path = self.world_dir / f"ckpt_{t:08d}.json"
        tmp = world_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.world.state(), ensure_ascii=False), encoding="utf-8")
        tmp.replace(world_path)
        self.ledger.sync()
        rec = self.ledger.append("checkpoint", t, {"body": body_path.relative_to(self.run_dir).as_posix(),
                                                   "world": world_path.relative_to(self.run_dir).as_posix(),
                                                   "fired": sorted(self.fired)},
                                 {"save_wall_s": save_s, "state_bytes": _dir_bytes(body_path)})
        self.ledger.sync()
        self.membrane.collect(rec.seq)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    report = Runner(cfg, resume=args.resume).run()
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0 if not report["violations"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
