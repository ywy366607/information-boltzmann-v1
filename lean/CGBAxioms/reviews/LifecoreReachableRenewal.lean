import Std

namespace MengLi.ReachableRenewal

-- Same edit and factual loss. Funding and the decision to buy evidence differ.
example : max 3264 (1632 + 1934) ≤ 4096 ∧ 4096 < 5304 ∧
    (884 - 544 : Int) - (1499 - 544) = -615 := by decide

-- Compiling mandatory suffixes into the optional-visit lattice: a common
-- potential cancels on every edge, including a change of the winning action.
theorem potential (a b u v p q r : Int) :
    max (a + p - q + (u + q)) (b + p - r + (v + r)) - p = max (a + u) (b + v) := by
  omega

theorem option_value (one joint benefit : Int) :
    max (-one) (benefit - joint) + one = max 0 (benefit - (joint - one)) := by
  omega

theorem protect (cash guard fee reserve : Nat) :
    max guard (fee + reserve) ≤ cash ↔ guard ≤ cash ∧ fee ≤ cash ∧ reserve ≤ cash - fee := by
  omega

-- The cheaper prefix need not win if its publication crowds out other work.
example : 544 + 1934 + 1000 ≤ 4096 ∧ ¬ (1499 + 1934 + 1000 ≤ 4096) := by decide

end MengLi.ReachableRenewal
