"""Run a body in its own process and talk to it over a pipe.

The runner never imports a body directly.  ``BodyHost`` spawns a fresh Python
process (``spawn`` start method, so nothing is inherited from the runner's
memory), loads the body from ``"package.module:Factory"`` with JSON kwargs,
and forwards ``step/save/restore/probe/digest``.  Restores always happen in a
new process.

During ``step`` the body may call ``self.env.readback(action_id)``; the host
forwards that to the runner and blocks for the answer, so paid services are
charged in the ledger at the tick they are used.

An audit hook records attempts to open anything under the denied roots (the
run directory with its ledger and blobs); the runner turns these into
violations.
"""

from __future__ import annotations

import importlib
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

_CTX = mp.get_context("spawn")


class BodyError(RuntimeError):
    pass


def _load_factory(spec: str):
    module, _, attr = spec.partition(":")
    obj = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


class _Env:
    def __init__(self, conn):
        self._conn = conn
        self.wait_s = 0.0  # time spent waiting on runner services, not charged to the body

    def readback(self, action_id: str) -> bytes | None:
        t0 = time.perf_counter()
        self._conn.send({"op": "service", "name": "readback", "action_id": action_id})
        reply = self._conn.recv()
        self.wait_s += time.perf_counter() - t0
        return reply.get("data")


_SPAWN_EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile")


def _norm(path: str) -> str:
    p = path[4:] if path.startswith(("\\\\?\\", "//?/")) else path
    return os.path.normcase(os.path.abspath(p))


def _host_main(conn, spec: dict, denied: list[str], repo_root: str) -> None:
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    if spec.get("deterministic"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    denied_paths = [_norm(p) for p in denied]
    allowed_paths = [_norm(p) for p in spec.get("allowed", [])]
    violations: list[str] = []
    armed = [False]

    def hook(event: str, args: tuple) -> None:
        # Best effort only: code in the same process can defeat any in-process
        # monitor.  Real isolation would need an OS sandbox; honest bodies plus
        # code review are the trust model.
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            try:
                p = _norm(os.fsdecode(args[0]))
            except (TypeError, ValueError):
                return
            if any(p.startswith(d) for d in denied_paths) and not any(p.startswith(a) for a in allowed_paths):
                violations.append(p)
        elif armed[0] and event in _SPAWN_EVENTS:
            violations.append(f"spawn:{event}")

    sys.addaudithook(hook)
    try:
        body = _load_factory(spec["factory"])(**spec.get("kwargs", {}))
        body.env = env = _Env(conn)
        cuda = bool(getattr(body, "uses_cuda", False))
        if cuda or spec.get("deterministic"):
            try:
                import torch
                if spec.get("deterministic"):
                    torch.use_deterministic_algorithms(True)
            except ImportError:
                pass
        armed[0] = True
        conn.send({"op": "ready"})
        while True:
            msg = conn.recv()
            op = msg["op"]
            t0 = time.perf_counter()
            try:
                if op == "step":
                    env.wait_s = 0.0
                    c0 = time.process_time()
                    out = body.step(msg["obs"])
                    if cuda:
                        import torch
                        torch.cuda.synchronize()
                    wall = time.perf_counter() - t0 - env.wait_s
                    cpu = time.process_time() - c0
                    action, info = (out if isinstance(out, tuple) else (out, {}))
                    if not isinstance(action, (bytes, bytearray)):
                        raise TypeError("step must return bytes")
                    meas = {"wall_s": wall, "cpu_s": cpu, "gpu_s": wall if cuda else 0.0}
                    if info.get("nll_bits") is not None:
                        meas["nll_bits"] = float(info["nll_bits"])
                    if info.get("costs"):
                        # self-reported breakdown of internal work (e.g. inference,
                        # rollout, organisation, edit, inquiry, recovery); audited
                        # against wall/gpu totals, never used as world facts
                        meas["costs"] = {str(k): float(v) for k, v in dict(info["costs"]).items()}
                    reply = {"op": "result", "action": bytes(action), "meas": meas}
                elif op == "save":
                    body.save(msg["path"])
                    reply = {"op": "result", "wall_s": time.perf_counter() - t0}
                elif op == "restore":
                    body.restore(msg["path"])
                    reply = {"op": "result", "wall_s": time.perf_counter() - t0}
                elif op == "probe":
                    reply = {"op": "result", "scores": list(body.probe(msg["obs"], msg["candidates"]))}
                elif op == "digest":
                    reply = {"op": "result", "digest": body.state_digest()}
                elif op == "close":
                    conn.send({"op": "result", "violations": violations})
                    return
                else:
                    raise ValueError(f"unknown op {op}")
            except Exception:  # report to the runner, keep the process alive
                reply = {"op": "error", "trace": traceback.format_exc()}
            reply["violations"] = violations[:]
            violations.clear()
            conn.send(reply)
    except Exception:
        conn.send({"op": "error", "trace": traceback.format_exc(), "violations": violations})


class BodyHost:
    def __init__(self, spec: dict, *, denied: list[str], services: dict[str, Callable[..., Any]] | None = None,
                 timeout: float = 600.0):
        self.spec = spec
        self.services = services or {}
        self.timeout = timeout
        self.violations: list[str] = []
        repo_root = str(Path(__file__).resolve().parents[2])
        self._conn, child = _CTX.Pipe()
        self._proc = _CTX.Process(target=_host_main, args=(child, spec, denied, repo_root), daemon=True)
        self._proc.start()
        child.close()
        first = self._recv()
        if first.get("op") != "ready":
            raise BodyError(first.get("trace", "body failed to start"))

    def _recv(self) -> dict:
        if not self._conn.poll(self.timeout):
            self.kill()
            raise BodyError(f"body did not answer within {self.timeout}s")
        msg = self._conn.recv()
        self.violations += msg.get("violations", [])
        return msg

    def _call(self, msg: dict) -> dict:
        self._conn.send(msg)
        while True:
            reply = self._recv()
            if reply["op"] == "service":
                handler = self.services.get(reply["name"])
                data = handler(**{k: v for k, v in reply.items() if k not in ("op", "name", "violations")}) \
                    if handler else None
                self._conn.send({"data": data})
                continue
            if reply["op"] == "error":
                raise BodyError(reply["trace"])
            return reply

    def step(self, obs: bytes) -> tuple[bytes, dict]:
        r = self._call({"op": "step", "obs": obs})
        return r["action"], r["meas"]

    def save(self, path: str) -> float:
        return float(self._call({"op": "save", "path": path}).get("wall_s", 0.0))

    def restore(self, path: str) -> float:
        return float(self._call({"op": "restore", "path": path}).get("wall_s", 0.0))

    def probe(self, obs: bytes, candidates: list[bytes]) -> list[float]:
        return self._call({"op": "probe", "obs": obs, "candidates": candidates})["scores"]

    def digest(self) -> str | None:
        return self._call({"op": "digest"})["digest"]

    def close(self) -> None:
        """Stop the process; any last violations stay in ``self.violations``."""
        try:
            self._conn.send({"op": "close"})
            self._recv()
        except (BodyError, EOFError, OSError):
            pass
        self.kill()

    def take_violations(self) -> list[str]:
        found, self.violations = self.violations, []
        return found

    def kill(self) -> None:
        if self._proc.is_alive():
            self._proc.terminate()
        self._proc.join(timeout=10)
