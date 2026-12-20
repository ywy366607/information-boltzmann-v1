"""One-way layering (CLAUDE.md 2.6): membrane <- kernel <- seed <- runner.

Checked statically from import statements.  Test files are exempt: they may
drive any layer.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ROOT / "experiments" / "20261221-seed-arms"

FACT = {"scripts.exam.ledger", "scripts.exam.membrane"}                     # membrane layer
WORLD = {"scripts.exam.world", "scripts.exam.families", "scripts.exam.runner", "scripts.exam.checkers",
         "scripts.exam.bodies", "scripts.exam.body_host"}                     # exam world and runner


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
            found |= {f"{node.module}.{a.name}" for a in node.names}
    return found


def _modules(folder: Path, pattern: str = "*.py") -> list[Path]:
    return sorted(p for p in folder.glob(pattern) if not p.name.startswith("test_"))


def _arms() -> list[Path]:
    """Arm modules are s<N>*.py; other files there are host-side drivers
    (they may run the exam, and no arm may import them)."""
    return [p for p in _modules(SEEDS) if p.stem[:1] == "s" and p.stem[1:2].isdigit()]


def _hits(path: Path, banned) -> list[str]:
    return sorted(m for m in _imports(path) if any(m == b or m.startswith(b + ".") for b in banned))


@pytest.mark.parametrize("path", _modules(ROOT / "scripts" / "exam"), ids=lambda p: p.name)
def test_exam_never_imports_kernel_or_candidates(path):
    assert _hits(path, ["experiments", "scripts.ib_local"]) == []


@pytest.mark.parametrize("path", [p for p in (ROOT / "scripts" / "exam").glob("*.py")
                                  if f"scripts.exam.{p.stem}" in FACT], ids=lambda p: p.name)
def test_membrane_never_imports_world_or_runner(path):
    assert _hits(path, WORLD) == []


@pytest.mark.parametrize("path", _modules(ROOT / "scripts" / "ib_local", "lifecore_*.py"), ids=lambda p: p.name)
def test_kernel_sees_only_the_membrane(path):
    assert _hits(path, sorted(WORLD) + ["experiments"]) == []


@pytest.mark.parametrize("path", _arms(), ids=lambda p: p.name)
def test_seed_arms_see_only_kernel_and_membrane(path):
    others = [f"experiments.20261221-seed-arms.{p.stem}" for p in _modules(SEEDS) if p != path]
    assert _hits(path, sorted(WORLD) + others) == []


def test_production_never_imports_candidates():
    offenders = []
    for folder in ("scripts", "information_boltzmann"):
        for path in (ROOT / folder).rglob("*.py"):
            try:
                if _hits(path, ["experiments"]):
                    offenders.append(str(path.relative_to(ROOT)))
            except SyntaxError:
                continue
    assert offenders == []
