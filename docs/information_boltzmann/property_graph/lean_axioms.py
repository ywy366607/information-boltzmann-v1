"""Compile every Lean witness file and print the axioms each witness theorem depends on.

For each file named by a `kind: lean` witness, a copy with `#print axioms <decl>` lines appended is
checked with `lake env lean` (the original file is not touched). A witness passes when its file
compiles and its axioms are within Lean's standard three (propext, Classical.choice, Quot.sound);
`sorryAx` or any other axiom fails it. Library modules under CGBAxioms/ must be built first
(`lake build <module>`); review files only need Mathlib.

Usage: python lean_axioms.py [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PROJECT = REPO / 'lean' / 'CGBAxioms'
STANDARD = {'propext', 'Classical.choice', 'Quot.sound'}


def namespaces(text: str) -> list[str]:
    """Namespaces open at some point in the file, outermost first, as dotted paths."""
    stack, seen = [], []
    for line in text.splitlines():
        m = re.match(r'\s*namespace\s+(\S+)', line)
        if m:
            stack.append(m.group(1))
            full = '.'.join(stack)
            if full not in seen:
                seen.append(full)
        elif re.match(r'\s*end\s+(\S+)', line) and stack and line.split()[1] == stack[-1]:
            stack.pop()
    return seen


REVIEW_OUT = Path(os.environ.get('REVIEW_OLEAN_DIR', 'E:/lean/review_oleans'))
_ENV: dict | None = None
_BUILT: set[str] = set()


def lean_env() -> dict:
    """lake's LEAN_PATH plus a directory holding compiled review modules (`reviews.X`)."""
    global _ENV
    if _ENV is None:
        lp = subprocess.run(['lake', 'env', 'printenv', 'LEAN_PATH'], cwd=PROJECT, capture_output=True,
                            text=True).stdout.strip()
        _ENV = dict(os.environ, LEAN_PATH=lp + os.pathsep + str(REVIEW_OUT))
    return _ENV


def build_review(mod: str, timeout: int) -> str | None:
    """Compile reviews.<mod> and the review modules it imports into REVIEW_OUT; return an error or None."""
    if mod in _BUILT:
        return None
    src = PROJECT / 'reviews' / f'{mod}.lean'
    for dep in re.findall(r'^import reviews\.(\S+)', src.read_text(encoding='utf-8'), re.M):
        err = build_review(dep, timeout)
        if err:
            return err
    out = REVIEW_OUT / 'reviews'
    out.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(['lean', '-R', str(PROJECT), '-o', str(out / f'{mod}.olean'), str(src)], cwd=PROJECT,
                       env=lean_env(), capture_output=True, text=True, encoding='utf-8', errors='replace',
                       timeout=timeout)
    if p.returncode != 0:
        return f'reviews.{mod}: ' + ' | '.join(l for l in (p.stdout + p.stderr).splitlines() if 'error' in l)[:400]
    _BUILT.add(mod)
    return None


def run(path: Path, decls: list[str], timeout: int) -> dict:
    text = path.read_text(encoding='utf-8')
    for dep in re.findall(r'^import reviews\.(\S+)', text, re.M):
        err = build_review(dep, timeout)
        if err:
            return {'file': str(path), 'ok': False, 'error': err, 'decls': {}}
    opens = ''.join(f'open {ns}\n' for ns in namespaces(text))
    probe = text + '\n\n' + opens + ''.join(f'#print axioms {d}\n' for d in decls)
    with tempfile.NamedTemporaryFile('w', suffix='.lean', delete=False, encoding='utf-8',
                                     dir=os.environ.get('LEAN_PROBE_DIR')) as f:
        f.write(probe)
        tmp = f.name
    try:
        p = subprocess.run(['lean', tmp], cwd=PROJECT, env=lean_env(), capture_output=True, text=True,
                           encoding='utf-8', errors='replace', timeout=timeout)
        out = p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return {'file': str(path), 'ok': False, 'error': 'timeout', 'decls': {}}
    finally:
        os.unlink(tmp)
    res = {}
    for d in decls:
        short = d.split('.')[-1]
        m = re.search(rf"'[^']*{re.escape(short)}' depends on axioms: \[([^\]]*)\]", out)
        if m:
            axioms = [a.strip() for a in m.group(1).split(',') if a.strip()]
            res[d] = {'axioms': axioms, 'ok': set(axioms) <= STANDARD}
        elif re.search(rf"'[^']*{re.escape(short)}' does not depend on any axioms", out):
            res[d] = {'axioms': [], 'ok': True}
        else:
            res[d] = {'axioms': None, 'ok': False}
    errors = [l for l in out.splitlines() if ': error' in l][:5]
    return {'file': str(path), 'ok': not errors and all(v['ok'] for v in res.values()),
            'errors': errors, 'decls': res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='')
    ap.add_argument('--timeout', type=int, default=1800)
    ap.add_argument('--only', default='', help='substring a witness file path must contain')
    a = ap.parse_args()
    wits = [w for w in yaml.safe_load((HERE / 'witnesses.yaml').read_text(encoding='utf-8'))
            if w.get('kind') == 'lean']
    by = defaultdict(list)
    for w in wits:
        by[w['ref'].split('#')[0]].append(w['decl'])
    report = []
    for f, decls in sorted(by.items()):
        if a.only and a.only not in f:
            continue
        r = run(REPO / f, sorted(set(decls)), a.timeout)
        report.append(r)
        bad = [d for d, v in r['decls'].items() if not v['ok']]
        print(('OK  ' if r['ok'] else 'FAIL'), f, '' if r['ok'] else (bad, r.get('errors') or r.get('error')),
              flush=True)
    n_ok = sum(v['ok'] for r in report for v in r['decls'].values())
    n = sum(len(r['decls']) for r in report)
    print(f'witness theorems with standard axioms only: {n_ok}/{n}')
    if a.out:
        Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
