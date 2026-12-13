import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith

namespace MengLi.LivingDomains

-- Each candidate is a legal public program under the same resource contract.
def Best {P : Type} (v : P → ℝ) (p : P) : Prop := ∀ q, v q ≤ v p

theorem shared {P : Type} {v w : P → ℝ} {p : P} (left : Best v p) (right : Best w p)
    {s : ℝ} (hs : 0 ≤ s) (ht : s ≤ 1) :
    Best (fun q => (1-s)*v q + s*w q) p := by
  intro q
  exact add_le_add (mul_le_mul_of_nonneg_left (left q) (sub_nonneg.mpr ht))
    (mul_le_mul_of_nonneg_left (right q) hs)

-- At the observed switch, both scripts still answer the current task.
theorem switch_27200 (s : ℝ) :
    (1-s)*14444+s*14444 < (1-s)*14419+s*14464 ↔ 5 < 9*s := by
  constructor <;> intro h <;> linarith

end MengLi.LivingDomains
