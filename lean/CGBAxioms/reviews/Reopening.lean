import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace MengLi.Reopening

-- Deficit of ready sites; b is usage loss, a is vacancy recovery.
def update (a b d : ℝ) := (1-a)*d + b*(1-d)

theorem bounded {a b d : ℝ} (ha : 0 ≤ a) (ha' : a ≤ 1) (hb : 0 ≤ b)
    (hb' : b ≤ 1) (hd : 0 ≤ d) (hd' : d ≤ 1) :
    0 ≤ update a b d ∧ update a b d ≤ 1 := by
  unfold update
  constructor
  · exact add_nonneg (mul_nonneg (by linarith) hd) (mul_nonneg hb (by linarith))
  · nlinarith [mul_nonneg ha hd, mul_nonneg (sub_nonneg.mpr hb') (sub_nonneg.mpr hd')]

theorem decay (a b fixed d : ℝ) (h : (a+b)*fixed = b) :
    update a b d - fixed = (1-a-b)*(d-fixed) := by
  unfold update
  linarith

def deficit (a b d : ℝ) : ℕ → ℝ
  | 0 => d
  | n+1 => update a b (deficit a b d n)

theorem run_cost (a b fixed d : ℝ) (h : (a+b)*fixed = b) (n : ℕ) :
    deficit a b d n - fixed = (1-a-b)^n*(d-fixed) := by
  induction n with
  | zero => simp [deficit]
  | succ n ih => rw [deficit, decay a b fixed _ h, ih, pow_succ]; ring

theorem switch_iff (v w penalty d e : ℝ) :
    v-penalty*d < w-penalty*e ↔ v-w < penalty*(d-e) := by
  constructor <;> intro h <;> linarith

theorem common_penalty (v w p : ℝ) : v-p < w-p ↔ v < w := by
  constructor <;> intro h <;> linarith

end MengLi.Reopening
