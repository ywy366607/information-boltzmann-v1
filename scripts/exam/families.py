"""Relation families: text -> reply text, built from a small primitive library.

A relation spec is JSON.  ``{"type": "shift", "k": 3}`` is a primitive;
``{"type": "pipeline", "steps": [...]}`` applies specs left to right;
``{"type": "cond", "test": "has_digit", "then": {...}, "else": {...}}`` picks a
branch by a property of the input.  A family is a named spec in a registry
file:

    {"schema": 1, "families": [{"id": "F01", "relation": {...}}, ...]}

Registries are content-addressed: the world config names each file with its
sha256 and a prefix, and a responder refers to ``{"family": "<prefix>:<id>"}``.
A sealed registry is written by someone who authors no body; body authors see
only the commitment that ``python -m scripts.exam.families check`` prints.
The runner denies every registry path to the body process.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Callable

from scripts.exam.membrane import MAX_EVENT_TEXT_BYTES, clip

ALNUM = "abcdefghijklmnopqrstuvwxyz0123456789"
MAX_DEPTH = 6
NO_REPLY = "不懂"


class RelationError(ValueError):
    pass


def _shift(text: str, k: int) -> str:
    out = []
    for ch in text:
        i = ALNUM.find(ch)
        out.append(ALNUM[(i + k) % len(ALNUM)] if i >= 0 else ch)
    return "".join(out)


def _add(text: str, k: int, m: int) -> str:
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits:
        raise RelationError("no number")
    return str((int(digits) + k) % m)


def _rotate(text: str, k: int) -> str:
    if not text:
        return text
    k %= len(text)
    return text[k:] + text[:k]


def _swap_pairs(text: str) -> str:
    chars = list(text)
    for i in range(0, len(chars) - 1, 2):
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return "".join(chars)


_SBOX_CACHE: dict[int, dict[str, str]] = {}


def _sbox(text: str, seed: int) -> str:
    table = _SBOX_CACHE.get(seed)
    if table is None:
        perm = list(ALNUM)
        random.Random(seed).shuffle(perm)
        table = _SBOX_CACHE[seed] = dict(zip(ALNUM, perm))
    return "".join(table.get(ch, ch) for ch in text)


PRIMITIVES: dict[str, tuple[Callable[..., str], dict[str, type]]] = {
    "echo": (lambda t: t, {}),
    "reverse": (lambda t: t[::-1], {}),
    "shift": (lambda t, k=1: _shift(t, int(k)), {"k": int}),
    "add": (lambda t, k=1, m=1000: _add(t, int(k), int(m)), {"k": int, "m": int}),
    "rotate": (lambda t, k=1: _rotate(t, int(k)), {"k": int}),
    "swap_pairs": (_swap_pairs, {}),
    "sort": (lambda t: "".join(sorted(t)), {}),
    "sbox": (lambda t, seed=0: _sbox(t, int(seed)), {"seed": int}),
}

TESTS: dict[str, Callable[[str], bool]] = {
    "has_digit": lambda t: any(c.isdigit() for c in t),
    "first_is_digit": lambda t: bool(t) and t[0].isdigit(),
    "len_even": lambda t: len(t) % 2 == 0,
}


def validate(spec: dict, depth: int = 0) -> int:
    """Return the nesting depth of ``spec``; raise RelationError if malformed."""
    if depth > MAX_DEPTH:
        raise RelationError(f"deeper than {MAX_DEPTH}")
    if not isinstance(spec, dict) or "type" not in spec:
        raise RelationError(f"not a relation spec: {spec!r}")
    kind = spec["type"]
    if kind == "pipeline":
        steps = spec.get("steps")
        if set(spec) != {"type", "steps"} or not isinstance(steps, list) or not steps:
            raise RelationError("pipeline needs a non-empty steps list")
        return 1 + max(validate(s, depth + 1) for s in steps)
    if kind == "cond":
        if set(spec) != {"type", "test", "then", "else"} or spec["test"] not in TESTS:
            raise RelationError(f"cond needs test in {sorted(TESTS)}, then, else")
        return 1 + max(validate(spec["then"], depth + 1), validate(spec["else"], depth + 1))
    if kind not in PRIMITIVES:
        raise RelationError(f"unknown primitive {kind!r}")
    params = PRIMITIVES[kind][1]
    extra = set(spec) - {"type"} - set(params)
    if extra:
        raise RelationError(f"{kind}: unknown parameters {sorted(extra)}")
    for name, typ in params.items():
        if name in spec and not isinstance(spec[name], typ):
            raise RelationError(f"{kind}.{name} must be {typ.__name__}")
    return 1


def _run(spec: dict, text: str) -> str:
    kind = spec["type"]
    if kind == "pipeline":
        for step in spec["steps"]:
            text = _run(step, text)
        return text
    if kind == "cond":
        return _run(spec["then"] if TESTS[spec["test"]](text) else spec["else"], text)
    fn = PRIMITIVES[kind][0]
    return fn(text, **{k: v for k, v in spec.items() if k != "type"})


def apply_relation(spec: dict, text: str) -> str:
    """Reply text; raises RelationError (the responder then answers 不懂)."""
    return clip(_run(spec, text.strip()), MAX_EVENT_TEXT_BYTES)


# --------------------------------------------------------------------------
# Registries
# --------------------------------------------------------------------------
def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_registry(path: str | Path) -> dict[str, dict]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") != 1 or not isinstance(doc.get("families"), list):
        raise RelationError(f"{path}: expected schema 1 with a families list")
    out: dict[str, dict] = {}
    for fam in doc["families"]:
        fid = fam.get("id")
        if not isinstance(fid, str) or not fid or ":" in fid or fid in out:
            raise RelationError(f"{path}: bad or duplicate family id {fid!r}")
        validate(fam["relation"])
        out[fid] = fam["relation"]
    return out


def load_families(entries: list[dict]) -> dict[str, dict]:
    """``entries``: [{"prefix", "path", "sha256"}]; returns {"prefix:id": spec}."""
    table: dict[str, dict] = {}
    for entry in entries:
        got = file_sha256(entry["path"])
        if got != entry["sha256"]:
            raise RelationError(f"family registry {entry['prefix']} hash {got} != committed {entry['sha256']}")
        for fid, spec in read_registry(entry["path"]).items():
            table[f"{entry['prefix']}:{fid}"] = spec
    return table


def resolve(relation: dict, families: dict[str, dict]) -> tuple[dict, str | None]:
    """A responder relation is a spec or {"family": "prefix:id"}."""
    if set(relation) == {"family"}:
        ref = relation["family"]
        if ref not in families:
            raise RelationError(f"unknown family {ref}")
        return families[ref], ref
    validate(relation)
    return relation, None


# --------------------------------------------------------------------------
# Commitment check (run by the registry author; prints nothing secret)
# --------------------------------------------------------------------------
def _probe_inputs(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(ALNUM) for _ in range(rng.randint(3, 8))) for _ in range(n)]


def _profile(spec: dict, inputs: list[str]) -> list[str]:
    out = []
    for x in inputs:
        try:
            out.append(apply_relation(spec, x))
        except RelationError:
            out.append(NO_REPLY)
    return out


def check(path: str, against: list[str], n: int = 400) -> dict:
    fams = read_registry(path)
    inputs = _probe_inputs(n, 20261221)
    others = {f"{Path(p).name}:{fid}": _profile(s, inputs)
              for p in against for fid, s in read_registry(p).items()}
    problems = []
    profiles = {}
    for fid, spec in fams.items():
        prof = profiles[fid] = _profile(spec, inputs)
        no_reply = sum(y == NO_REPLY for y in prof) / n
        identity = sum(y == x for x, y in zip(inputs, prof)) / n
        if no_reply > 0.2:
            problems.append(f"{fid}: no reply on {no_reply:.0%} of probe inputs (limit 20%)")
        if identity > 0.5:
            problems.append(f"{fid}: equals its input on {identity:.0%} of probe inputs (limit 50%)")
        for name, other in list(others.items()) + [(k, v) for k, v in profiles.items() if k != fid]:
            same = sum(a == b for a, b in zip(prof, other)) / n
            if same > 0.5:
                problems.append(f"{fid}: agrees with {name} on {same:.0%} of probe inputs (limit 50%)")
    depths = Counter(validate(s) for s in fams.values())
    return {
        "sha256": file_sha256(path),
        "families": len(fams),
        "depth_histogram": dict(sorted(depths.items())),
        "problems": sorted(set(problems)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="validate a registry and print its commitment")
    c.add_argument("path")
    c.add_argument("--against", action="append", default=[], help="registries it must differ from")
    args = ap.parse_args()
    report = check(args.path, args.against)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
