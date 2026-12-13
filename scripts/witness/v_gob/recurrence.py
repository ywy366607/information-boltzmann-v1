"""Check the support interpretation of backward effects on archived V21.27 graphs."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np


def _solve(actions, safe, target):
    """Boolean support of L times failure indicator, no probability law assigned."""
    n = len(actions)
    source, row, successor = [], [], []
    for x in range(n):
        for destinations in actions[x].values():
            if destinations:
                row.extend([len(source)] * len(destinations))
                source.append(x)
                successor.extend(destinations)
    src, ix, dst = [np.array(a, dtype=np.int64) for a in (source, row, successor)]
    if len(safe) != n:
        raise AssertionError("V21.27 declares every graph vertex initially safe")
    targets = np.zeros(n, dtype=bool)
    targets[list(target)] = True

    def cpre(domain):
        bad = np.zeros(len(src), dtype=bool)
        bad[ix[~domain[dst]]] = True
        out = np.zeros(n, dtype=bool)
        out[src[~bad]] = True
        return out

    z = np.ones(n, dtype=bool)
    while True:
        y = z & targets & cpre(z)
        rank = np.zeros(n, dtype=int)
        level = 0
        while True:
            more = z & ~y & cpre(y)
            if not more.any():
                break
            level += 1
            rank[more] = level
            y |= more
        if np.array_equal(y, z):
            return set(np.flatnonzero(z)), {i: int(rank[i]) for i in np.flatnonzero(z)}
        z = y


def run_budget(root: Path, archive_imports) -> list[dict]:
    """The historical loader needs six original sibling directories."""
    sources = {"V21.0": "relation", "V21.3": "relation_growth", "V21.4": "measure",
               "V21.5": "value", "V21.8": "synthesis", "V21.27": "recovery_common"}
    with TemporaryDirectory() as scratch:
        modules = []
        for version, name in sources.items():
            files = list((root / "解压" / version).glob(f"*/research/*/{name}.py"))
            if len(files) != 1:
                raise ValueError(files)
            folder = files[0].parent
            local = Path(scratch) / "research" / folder.name
            local.mkdir(parents=True)
            modules.append(local)
            copyfile(files[0], local / files[0].name)
        copyfile(folder / "common.py", local / "common.py")
        reference = json.loads((folder / "recovery.json").read_text(encoding="utf8"))
        with archive_imports(*modules):
            trial = importlib.import_module("recovery_common")
            old = trial.recurrent
            checks = []

            def compare(actions, safe, target):
                live, ranks, sizes = old(actions, safe, target)
                if (live, ranks) != _solve(actions, safe, target):
                    raise AssertionError("Boolean pullback disagrees with V21.5")
                checks.append(dict(states=len(actions), accepted=len(live), ranks=len(ranks)))
                return live, ranks, sizes

            trial.recurrent = compare
            for row in reference:
                result = trial.trial(row["grant"], row["mode"], row["dwell"])
                if result != row:
                    raise AssertionError("archived recovery graph changed")
                checks[-1].update(row)
            if len(checks) != 8:
                raise AssertionError("missing contractual regime")
            return checks
