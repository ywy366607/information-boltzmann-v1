"""Run the original V and GOB cases in independent module namespaces."""
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

from .continuation_audit import GOB, ROOT, V212, fingerprints


def tests(folder, *modules):
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "unittest", "-q", *modules],
                   cwd=folder, check=True)


def main():
    sources = fingerprints()
    repo = ROOT.parents[1]
    with TemporaryDirectory() as tmp:
        for name in sources:
            p = repo / name
            if p.parent.name.startswith("v21") and p.parent.parent.name == "research":
                where = Path(tmp) / "research" / p.parent.name
                where.mkdir(exist_ok=True, parents=True)
                copyfile(p, where / p.name)
        for package, module in [(V212.name, "test_recovery"), ("v218_synthesis", "test_synthesis"),
                                ("v2127_common_economy", "test_common")]:
            tests(Path(tmp) / "research" / package, module)
    tests(GOB, "test_effects", "test_compact_plan", "test_confluence", "test_reopen",
          "test_higher", "test_panel", "test_paid_organization")
    tests(GOB / "inherited", "test_ecology", "test_algebra", "test_birth", "test_joint",
          "test_gob1_reference")
    if fingerprints() != sources:
        raise AssertionError("source changes during comparison")


if __name__ == "__main__":
    main()
