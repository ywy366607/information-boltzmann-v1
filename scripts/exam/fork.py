"""Fork a new exam run from a checkpoint of a finished or in-progress run.

Reads the parent run directory strictly read-only (never acquiring ``.lock``
and never modifying any file under ``parent_dir``), copies the raw ledger bytes
up to and including the selected checkpoint record, copies all required blobs
and checkpoint artifacts, records provenance in ``out_dir/fork.json``, and
optionally resumes execution in ``out_dir`` via a subclass of ``Runner``.

No ``fork`` record is injected into ``ledger.jsonl`` so that a fork with no
body overrides produces the exact same ``semantic_digest`` as the parent's
continuation from the same checkpoint.

Usage:
    python -m scripts.exam.fork PARENT OUT [--after-stage K | --at-tick T]
        [--ticks N] [--override KEY=JSON ...] [--body-kwargs JSON]
        [--factory SPEC] [--prepare-only]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from scripts.exam.ledger import BLOB_DIR, LEDGER_FILE, Ledger, Record
from scripts.exam.runner import Runner


def _norm(path: Path) -> str:
    return os.path.normcase(str(path.resolve()))


def _overlaps(a: Path, b: Path) -> bool:
    na, nb = _norm(a), _norm(b)
    if na == nb:
        return True
    sep = os.sep
    return na.startswith(nb.rstrip(sep) + sep) or nb.startswith(na.rstrip(sep) + sep)


def _is_within(path: Path, root: Path) -> bool:
    np, nr = _norm(path), _norm(root)
    sep = os.sep
    return np == nr or np.startswith(nr.rstrip(sep) + sep)


def _safe_rel(root: Path, rel: str) -> Path:
    target = (root / rel).resolve()
    if not _is_within(target, root):
        raise ValueError(f"path escapes directory {root}: {rel!r}")
    return target


def _select_checkpoint(
    recs: list[Record],
    schedule: list[dict],
    *,
    after_stage: int | None,
    at_tick: int | None,
) -> Record:
    if after_stage is not None and at_tick is not None:
        raise ValueError("after_stage and at_tick are mutually exclusive")
    ckpts = [r for r in recs if r.kind == "checkpoint"]
    if not ckpts:
        raise ValueError("parent run has no checkpoint records in effective history")

    if at_tick is not None:
        matches = [r for r in ckpts if r.tick == int(at_tick)]
        if not matches:
            raise ValueError(f"no checkpoint found at tick {at_tick}")
        return matches[-1]

    if after_stage is None:
        return ckpts[-1]

    k = int(after_stage)
    stage_matches = [r for r in recs if r.kind == "stage" and int(r.det.get("index", -1)) == k]
    if not stage_matches:
        raise ValueError(f"stage {k} not found in parent ledger effective history")
    stage_start = stage_matches[-1].tick

    next_stage_tick: int | None = None
    next_in_ledger = [r for r in recs if r.kind == "stage" and int(r.det.get("index", -1)) == k + 1]
    if next_in_ledger:
        next_stage_tick = next_in_ledger[0].tick
    else:
        for op in schedule:
            if op.get("op") == "stage" and int(op.get("index", -1)) == k + 1:
                next_stage_tick = int(op["tick"])
                break

    if next_stage_tick is not None:
        target_tick = next_stage_tick - 1
        matches = [r for r in ckpts if r.tick == target_tick]
        if not matches:
            raise ValueError(
                f"no checkpoint found at end of stage {k} (expected tick {target_tick})"
            )
        return matches[-1]

    in_stage = [r for r in ckpts if r.tick >= stage_start]
    if not in_stage:
        raise ValueError(f"no checkpoint found in stage {k} (tick >= {stage_start})")
    return in_stage[-1]


def _copy_ledger_prefix(
    src_ledger: Path,
    dst_ledger: Path,
    target_seq: int,
    expected_hash: str,
) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    last_line: bytes | None = None
    with open(src_ledger, "rb") as src, open(dst_ledger, "wb") as dst:
        for line_idx, raw_line in enumerate(src):
            if not raw_line.endswith(b"\n"):
                raise ValueError(f"ledger record at line {line_idx} is missing trailing newline")
            dst.write(raw_line)
            h.update(raw_line)
            total += len(raw_line)
            last_line = raw_line
            if line_idx == target_seq:
                break
        else:
            raise ValueError(f"ledger ended before checkpoint seq {target_seq}")
    if last_line is None:
        raise ValueError(f"empty ledger: cannot copy up to seq {target_seq}")
    rec = Record.from_json(last_line.rstrip(b"\r\n").decode("utf-8"))
    if rec.seq != target_seq or rec.hash != expected_hash:
        raise ValueError(
            f"ledger prefix verification failed at seq {target_seq}: "
            f"got seq={rec.seq} hash={rec.hash}, expected hash={expected_hash}"
        )
    return total, h.hexdigest()


def _copy_required_blobs(
    parent_dir: Path,
    out_dir: Path,
    records: list[Record],
    upto_seq: int,
) -> int:
    src_blobs = parent_dir / BLOB_DIR
    dst_blobs = out_dir / BLOB_DIR
    dst_blobs.mkdir(parents=True, exist_ok=True)

    # Track released observation ticks in effective history up to upto_seq so
    # blobs already garbage-collected before the checkpoint can be skipped.
    obs_by_tick: dict[int, str] = {}
    released_ticks: set[int] = set()
    abandoned: list[tuple[int, int]] = []
    prefix_recs = [r for r in records if r.seq <= upto_seq]
    for rec in prefix_recs:
        if rec.kind == "resume" and rec.det.get("abandon_from") is not None:
            abandoned.append((int(rec.det["abandon_from"]), rec.seq))
    for rec in prefix_recs:
        if any(lo <= rec.seq < hi for lo, hi in abandoned):
            continue
        if rec.kind == "obs" and rec.det.get("blob"):
            obs_by_tick[rec.tick] = str(rec.det["blob"])
        elif rec.kind == "release":
            released_ticks.update(int(t) for t in rec.det.get("ticks", ()))
    released_blobs = {obs_by_tick[t] for t in released_ticks if t in obs_by_tick}

    copied: set[str] = set()
    for rec in prefix_recs:
        if rec.kind not in ("obs", "action"):
            continue
        digest = rec.det.get("blob")
        if not digest or digest in copied:
            continue
        digest = str(digest)
        rel = Path(digest[:2]) / digest[2:]
        src = src_blobs / rel
        if not src.exists():
            if digest in released_blobs:
                continue
            raise FileNotFoundError(
                f"missing required blob {digest} referenced by {rec.kind} "
                f"at seq={rec.seq} tick={rec.tick}"
            )
        dst = dst_blobs / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.add(digest)
    return len(copied)


def _copy_checkpoint_artifacts(parent_dir: Path, out_dir: Path, ck: Record) -> None:
    body_rel = ck.det.get("body")
    world_rel = ck.det.get("world")
    if not body_rel or not world_rel:
        raise ValueError(f"checkpoint seq={ck.seq} tick={ck.tick} missing body/world artifact paths")
    src_body = _safe_rel(parent_dir, str(body_rel))
    dst_body = _safe_rel(out_dir, str(body_rel))
    src_world = _safe_rel(parent_dir, str(world_rel))
    dst_world = _safe_rel(out_dir, str(world_rel))
    if not src_body.exists():
        raise FileNotFoundError(f"checkpoint body artifact missing: {src_body}")
    if not src_world.exists():
        raise FileNotFoundError(f"checkpoint world artifact missing: {src_world}")
    dst_body.parent.mkdir(parents=True, exist_ok=True)
    dst_world.parent.mkdir(parents=True, exist_ok=True)
    if src_body.is_dir():
        shutil.copytree(src_body, dst_body)
    else:
        shutil.copy2(src_body, dst_body)
    shutil.copy2(src_world, dst_world)


class _ForkRunner(Runner):
    """Runner subclass that denies access to parent_dir and applies body overrides."""

    def __init__(
        self,
        cfg: dict,
        *,
        parent_dir: Path,
        body_overrides: dict[str, Any] | None = None,
        body_factory: str | None = None,
    ):
        self._parent_dir = Path(parent_dir).resolve()
        self._body_overrides = dict(body_overrides or {})
        self._body_factory = body_factory
        super().__init__(cfg, resume=True, takeover=False)

    def _denied(self) -> list[str]:
        denied = super()._denied()
        parent_str = str(self._parent_dir)
        if not any(_norm(Path(p)) == _norm(self._parent_dir) for p in denied):
            denied.append(parent_str)
        return denied

    def _spawn(self, *, dry_services: bool = False):
        allowed = self.cfg["body"].get("allowed", [])
        strip_parent = any(_is_within(Path(p), self._parent_dir) for p in allowed)
        if self._body_overrides or self._body_factory is not None or strip_parent:
            body_cfg = dict(self.cfg["body"])
            if self._body_factory is not None:
                body_cfg["factory"] = self._body_factory
            if self._body_overrides:
                merged_kwargs = dict(body_cfg.get("kwargs") or {})
                merged_kwargs.update(self._body_overrides)
                body_cfg["kwargs"] = merged_kwargs
            if strip_parent:
                body_cfg["allowed"] = [
                    p for p in allowed if not _is_within(Path(p), self._parent_dir)
                ]
            self.cfg = {**self.cfg, "body": body_cfg}
        return super()._spawn(dry_services=dry_services)


def fork_run(
    parent_dir: str | Path,
    out_dir: str | Path,
    *,
    after_stage: int | None = None,
    at_tick: int | None = None,
    ticks: int | None = None,
    body_kwargs: dict[str, Any] | None = None,
    body_factory: str | None = None,
    run: bool = True,
) -> dict[str, Any]:
    """Prepare a forked run directory from ``parent_dir`` and optionally execute it."""
    parent = Path(parent_dir).resolve()
    out = Path(out_dir).resolve()

    if not parent.is_dir():
        raise FileNotFoundError(f"parent run directory does not exist: {parent}")
    if _overlaps(parent, out):
        raise ValueError(f"output directory {out} must not overlap parent directory {parent}")
    if out.exists():
        if not out.is_dir():
            raise FileExistsError(f"output path exists and is not a directory: {out}")
        if any(out.iterdir()):
            raise FileExistsError(f"output directory already exists and is non-empty: {out}")

    parent_ledger_path = parent / LEDGER_FILE
    if not parent_ledger_path.is_file():
        raise FileNotFoundError(f"parent ledger not found: {parent_ledger_path}")

    # Open parent strictly read-only: no lock, no repair, no writes.
    led = Ledger(parent, read_only=True, repair=False)
    try:
        all_records = list(led.records)
        eff_records = list(led.effective())
    finally:
        led.close()

    if not eff_records:
        raise ValueError(f"parent ledger has no records: {parent_ledger_path}")
    start_rec = next((r for r in eff_records if r.kind == "run_start"), None)
    if start_rec is None:
        raise ValueError("parent ledger has no run_start record")
    stored_cfg = start_rec.meas["config"]
    schedule = list(stored_cfg.get("world", {}).get("schedule", []))

    ck = _select_checkpoint(
        eff_records,
        schedule,
        after_stage=after_stage,
        at_tick=at_tick,
    )

    target_ticks = int(stored_cfg["ticks"] if ticks is None else ticks)
    if target_ticks <= ck.tick:
        raise ValueError(
            f"target ticks ({target_ticks}) must be greater than fork tick ({ck.tick})"
        )

    overrides = dict(body_kwargs or {})
    created_out = not out.exists()
    out.mkdir(parents=True, exist_ok=True)
    try:
        prefix_bytes, prefix_sha256 = _copy_ledger_prefix(
            parent_ledger_path,
            out / LEDGER_FILE,
            ck.seq,
            ck.hash,
        )
        _copy_required_blobs(parent, out, all_records, ck.seq)
        _copy_checkpoint_artifacts(parent, out, ck)

        meta: dict[str, Any] = {
            "parent_run_dir": str(parent),
            "fork_tick": int(ck.tick),
            "checkpoint_seq": int(ck.seq),
            "after_stage": int(after_stage) if after_stage is not None else None,
            "ledger_prefix_bytes": prefix_bytes,
            "ledger_prefix_sha256": prefix_sha256,
            "parent_checkpoint_hash": ck.hash,
            "body_factory_override": body_factory,
            "body_overrides": overrides,
            "target_ticks": target_ticks,
            "created_at": time.time(),
        }
        (out / "fork.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        if created_out and out.exists():
            shutil.rmtree(out, ignore_errors=True)
        raise

    if not run:
        return {"fork": meta, "report": None}

    run_cfg: dict[str, Any] = {"run_dir": str(out), "ticks": target_ticks}
    runner = _ForkRunner(
        run_cfg,
        parent_dir=parent,
        body_overrides=overrides,
        body_factory=body_factory,
    )
    report = runner.run()
    return {"fork": meta, "report": report}


def _parse_override(item: str) -> tuple[str, Any]:
    if "=" not in item:
        raise argparse.ArgumentTypeError(f"override must be KEY=JSON, got {item!r}")
    key, raw_val = item.split("=", 1)
    key = key.strip()
    if not key:
        raise argparse.ArgumentTypeError(f"override key is empty in {item!r}")
    try:
        val = json.loads(raw_val)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(
            f"override value for {key!r} is not valid JSON ({raw_val!r}): {exc}"
        ) from exc
    return key, val


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("parent", help="parent run directory (read-only)")
    ap.add_argument("out", help="new output run directory")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--after-stage", type=int, default=None, help="fork at end of 1-based stage K")
    group.add_argument("--at-tick", type=int, default=None, help="fork at exact checkpoint tick T")
    ap.add_argument("--ticks", type=int, default=None, help="target total ticks (default: parent config)")
    ap.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=JSON",
        help="override a single body kwarg with a JSON value (repeatable)",
    )
    ap.add_argument("--body-kwargs", default=None, metavar="JSON", help="JSON object of body kwarg overrides")
    ap.add_argument("--factory", default=None, metavar="SPEC", help="override body factory 'module:Attr'")
    ap.add_argument("--prepare-only", action="store_true", help="prepare fork directory without running")
    args = ap.parse_args(argv)

    merged_kwargs: dict[str, Any] = {}
    if args.body_kwargs is not None:
        try:
            loaded = json.loads(args.body_kwargs)
        except json.JSONDecodeError as exc:
            print(f"error: invalid --body-kwargs JSON: {exc}", file=sys.stderr)
            return 2
        if not isinstance(loaded, dict):
            print("error: --body-kwargs must be a JSON object", file=sys.stderr)
            return 2
        merged_kwargs.update(loaded)
    for item in args.override:
        try:
            k, v = _parse_override(item)
        except argparse.ArgumentTypeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        merged_kwargs[k] = v

    try:
        res = fork_run(
            args.parent,
            args.out,
            after_stage=args.after_stage,
            at_tick=args.at_tick,
            ticks=args.ticks,
            body_kwargs=merged_kwargs or None,
            body_factory=args.factory,
            run=not args.prepare_only,
        )
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.prepare_only:
        print(json.dumps(res["fork"], ensure_ascii=False, indent=2))
        return 0
    report = res["report"]
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0 if not report["violations"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
