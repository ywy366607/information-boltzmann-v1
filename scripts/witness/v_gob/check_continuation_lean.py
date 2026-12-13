"""Type-check the connection to the original V19.11 source without writing to it."""
from __future__ import annotations

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / "lean" / "CGBAxioms"
ORIGINAL = (ROOT / "lean/纯粹数学模型/解压/V19.11/MengLi-V19.11-regenerative-distance-delta"
            / "lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1911_RegenerativeDistance.lean")
REVIEWS = [PROJECT / "reviews" / (p + ".lean") for p in
           ("PaidContinuation", "PublicContinuationCover", "PublicEffectSeparation")]

BRIDGE = """
namespace MengLi.PaidContinuation
theorem returns_V1911 {H I A : Type*} [Nonempty H] [Fintype I]
    (E : H → I → A) (k : ℕ) :
    (∀ D : Finset I, D.card ≤ k → Works (fun h p => h = p) (damaged E D)) ↔
       MengLi.V1911.Robust E k := by
  rw [erasure_iff, exact_pair, MengLi.V1911.robust_iff_distance]
  rfl
#print axioms returns_V1911
#print axioms universal_test
#print axioms inclusion_iff
#print axioms erasure_iff
#print axioms shared_edit_budget
#print axioms CGB.PublicContinuationCover.cover_iff_online
#print axioms CGB.PublicContinuationCover.visits
#print axioms CGB.PublicContinuationCover.at_most_once
#print axioms CGB.PublicEffectSeparation.wordMass_eq_of_equal_tests
end MengLi.PaidContinuation
"""


def main():
    parts = [f.read_text("utf-8-sig") for f in [ORIGINAL, *REVIEWS]]
    header, rest = parts[0].split("\n", 1)
    if header != "import Mathlib":
        raise ValueError("check inherited imports")
    # This checkout builds individual Mathlib modules, not the umbrella.
    # Keep the inherited declarations unmodified.
    imports = sorted({line for part in parts[1:] for line in part.splitlines()
                      if line.startswith("import ")})
    bodies = ["\n".join(r for r in part.splitlines() if not r.startswith("import "))
              for part in parts[1:]]
    with TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "Combined.lean"
        bundle.write_text("\n".join([*imports, rest, *bodies, BRIDGE]), encoding="utf-8")
        out = subprocess.run(["lake", "env", "lean", str(bundle)], cwd=PROJECT,
                             capture_output=True, encoding="utf8")
        print(out.stdout, out.stderr)
        out.check_returncode()
        if "sorryAx" in out.stdout + out.stderr:
            raise AssertionError("proof contains sorry")


if __name__ == "__main__":
    main()
