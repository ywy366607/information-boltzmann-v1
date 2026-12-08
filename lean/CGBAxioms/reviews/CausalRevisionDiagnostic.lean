import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace CausalRevisionDiagnostic

/-- Increasing the diagnostic radius cannot, by itself, distinguish a
    protected obstruction from a fit farther away along the feasible space.
    The protected coordinate is `x = 0`; the local residual is
    `(x + y / (2 * radius) - 1)^2`. -/
theorem larger_ball_can_still_clip_a_feasible_fit (radius : ℝ) (hr : 1 ≤ radius) :
    (1 ≤ radius ∧ (1 + 0 / (2 * radius) - 1 : ℝ) ^ 2 = 0) ∧
    (∀ y : ℝ, |y| ≤ radius → 1 / 4 ≤ (0 + y / (2 * radius) - 1) ^ 2) ∧
    (0 + (2 * radius) / (2 * radius) - 1 : ℝ) ^ 2 = 0 := by
  have hp : 0 < 2 * radius := by linarith
  refine ⟨⟨hr, by ring⟩, ?_, ?_⟩
  · intro y hy
    have hy' := (abs_le.mp hy).2
    have hle : y / (2 * radius) ≤ 1 / 2 :=
      (div_le_iff₀ hp).2 (by linarith)
    nlinarith [sq_nonneg (y / (2 * radius) - 1 / 2)]
  · rw [div_self (ne_of_gt hp)]
    norm_num

/-- A one-sided error bound on the constrained minimizer and a one-sided
    error bound on the feasible comparison suffice to certify an obstruction.
    Bounds can come from attainment plus optimality or an optimization gap. -/
theorem loss_gap_certifies_obstruction
    (protectedLower freeUpper protectedOpt freeOpt tolerance : ℝ)
    (hProtected : protectedLower ≤ protectedOpt)
    (hFree : freeOpt ≤ freeUpper)
    (hGap : tolerance < protectedLower - freeUpper) :
    tolerance < protectedOpt - freeOpt := by
  linarith

/-- For any certified value error, a robust contact decision must leave a
    margin against the zero utility of silence. -/
theorem positive_value_of_certified_readout
    (predicted actual error : ℝ)
    (under : predicted - error ≤ actual)
    (margin : error < predicted) : 0 < actual := by
  linarith

end CausalRevisionDiagnostic
