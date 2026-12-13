"""Check the published GOB-15 and V21.32 regressions in a temporary assembly."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


ARCHIVE = Path(__file__).resolve().parents[2] / "lean" / "纯粹数学模型"
_MODULES = {
    "v201_credit": "V20.1", "v202_jet": "V20.2", "v205_future": "V20.5",
    "v217_live": "V21.7", "v219_closure": "V21.9", "v2128_live_economy": "V21.28",
    "v2129_living_boundary": "V21.29", "v2130_durable_credit": "V21.30",
    "v2131_causal_continuation": "V21.31", "v2132_paid_continuation": "V21.32",
}
_DEPENDENTS = ("v2130_durable_credit", "v2131_causal_continuation", "v2132_paid_continuation")


def _unique(candidates) -> Path:
    matches = list(candidates)
    if len(matches) != 1:
        raise ValueError(f"expected one archive source, found {matches}")
    return matches[0]


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(path: Path, expected: str) -> None:
    actual = _digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual} != {expected}")


def _assemble(archive: Path, work: Path) -> tuple[Path, Path, dict]:
    extracted = archive / "解压"
    gob_source = _unique(p for p in (extracted / "GOB-15").glob("MengLi-GOB-15-*") if p.is_dir())
    gob = work / "gob15"
    shutil.copytree(gob_source, gob)
    research = work / "research"
    research.mkdir()
    sources = {module: _unique((extracted / version).glob(f"*/research/{module}"))
               for module, version in _MODULES.items()}
    for module in _DEPENDENTS:
        shutil.copytree(sources[module], research / module)

    counts = {}
    unique = set()
    for module in _DEPENDENTS:
        destination = research / module
        listing = (destination / "dependencies.sha256").read_text(encoding="utf8")
        counts[_MODULES[module]] = 0
        for line in listing.splitlines():
            expected, entry = line.split(maxsplit=1)
            target = (destination / entry.lstrip("*")).resolve()
            relative = target.relative_to(research.resolve())
            src = sources[relative.parts[0]].joinpath(*relative.parts[1:])
            _check(src, expected)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
            _check(target, expected)
            unique.add(relative)
            counts[_MODULES[module]] += 1

    manifests = {}
    for module in _DEPENDENTS:
        source = research / module
        manifest = source / "manifest.json"
        if manifest.exists():
            entries = json.loads(manifest.read_text(encoding="utf8"))
            for entry in entries:
                path = source / entry["file"]
                if path.stat().st_size != entry["bytes"]:
                    raise ValueError(f"archive length mismatch for {path}")
                _check(path, entry["sha256"])
            manifests[_MODULES[module]] = len(entries)

    inherited = json.loads((gob / "inheritance15.json").read_text(encoding="utf8"))
    for name, expected in inherited.items():
        _check(gob / name, expected)
    gob_manifest = json.loads((gob / "manifest.json").read_text(encoding="utf8"))
    return gob, research, dict(dependencies=counts, distinct_dependency_files=len(unique),
                               v_manifests=manifests, gob_manifest_entries=len(gob_manifest),
                               gob_inherited_entries=len(inherited))


def _run(executable, cwd, *command, expected=None):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    try:
        result = subprocess.run([str(executable), "-B", "-X", "utf8", *command], cwd=cwd,
                                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf8", errors="replace", timeout=300)
    except subprocess.TimeoutExpired as exc:
        output = exc.output or b""
        if isinstance(output, bytes):
            output = output.decode("utf8", errors="replace")
        return dict(ok=False, exit_code=None, timeout_seconds=exc.timeout, expected=expected,
                    output=output.strip())
    count = re.search(r"\bRan (\d+) tests?\b", result.stdout)
    observed = int(count[1]) if count else None
    ok = result.returncode == 0 and (expected is None or observed == expected)
    detail = dict(ok=ok, exit_code=result.returncode)
    if expected is not None:
        detail.update(tests=observed, expected=expected)
    if not ok:
        detail["output"] = result.stdout.strip()
    return detail


def run_organization_regression(archive: Path = ARCHIVE, executable=sys.executable) -> dict:
    """Execute only the archived verification, selected tests, and GOB replay."""
    with tempfile.TemporaryDirectory(prefix="mengli-regression-") as temporary:
        gob, research, hashes = _assemble(archive, Path(temporary))
        gob_verify = _run(executable, gob, "verify.py")
        gob_tests = _run(executable, gob, "-m", "unittest", "-q", "test_fork15", "test_life14",
                         "test_effects", "test_compact_plan", "test_confluence", "test_reopen",
                         "test_higher", "test_panel", "test_paid_organization", expected=50)
        inherited_tests = _run(executable, gob / "inherited", "-m", "unittest", "-q",
                               "test_ecology", "test_algebra", "test_birth", "test_joint",
                               "test_gob1_reference", expected=39)
        audit = _run(executable, gob, "audit15.py")
        if audit["ok"]:
            flows = json.loads((gob / "audit15.json").read_text(encoding="utf8"))
            audit.update(flows=len(flows), ok=len(flows) == 21,
                         receipts=sum(r["receipts"] for r in flows.values()),
                         plans=sum(r["plans"] for r in flows.values()),
                         trials=sum(r["trials"] for r in flows.values()),
                         max_error=max(r["error"] for r in flows.values()))
        paid = _run(executable, research / "v2132_paid_continuation", "test_paid.py", "-v", expected=6)
        causal = _run(executable, research / "v2131_causal_continuation", "test_causal.py", "-v", expected=9)
    groups = dict(gob15_verify=gob_verify, gob15_tests=gob_tests, gob15_inherited_tests=inherited_tests,
                  gob15_replay=audit, v2132_paid=paid, v2131_causal=causal)
    return dict(ok=all(x["ok"] for x in groups.values()), hashes=hashes, checks=groups)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_organization_regression(args.archive, args.python)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf8")
    print(rendered)
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
