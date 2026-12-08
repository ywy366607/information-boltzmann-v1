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

/-- A span can carry a sum and count through windows and center once, after
    aggregation. This identity is coordinatewise in the actual hidden layer. -/
theorem center_span_partition
    (firstSum secondSum firstCount secondCount center : ℝ)
    (hCount : firstCount + secondCount ≠ 0) :
    (firstSum - firstCount * center + (secondSum - secondCount * center)) /
        (firstCount + secondCount) =
      (firstSum + secondSum) / (firstCount + secondCount) - center := by
  apply (div_eq_iff hCount).2
  rw [sub_mul, div_mul_cancel₀ _ hCount]
  ring

/-- Certifying two accepted moves against the original budget retains that
    protection and improves the original evidence loss. A per-move drift
    allowance alone would not provide this end-to-end certificate. -/
theorem two_revisions_retain_original_budget
    (initialLoss firstLoss finalLoss initialRead finalRead budget : ℝ)
    (first : firstLoss < initialLoss)
    (second : finalLoss < firstLoss)
    (read : |finalRead - initialRead| ≤ budget) :
    finalLoss < initialLoss ∧ |finalRead - initialRead| ≤ budget :=
  ⟨second.trans first, read⟩

/-- The measured conjunction of interventions and outcomes. Additive score
    terms due solely to an action or solely to an outcome cancel under the
    matched swap. Both outcomes must be observed for this to be evidence. -/
noncomputable def matchedGap (aa ab ba bb : ℝ) : ℝ := ((aa - ab) + (bb - ba)) / 2

theorem matched_gap_invariant
    (aa ab ba bb a b x y : ℝ) :
    matchedGap (aa + a + x) (ab + a + y) (ba + b + x) (bb + b + y) =
      matchedGap aa ab ba bb := by
  unfold matchedGap
  ring

theorem matched_gap_zero_for_common_forecast (x y : ℝ) :
    matchedGap x y x y = 0 := by
  unfold matchedGap
  ring

/-- Coordinatewise version of the held-out squared-error test with the study's
    shared scalar scale applied to both coordinates. A common or directionally
    orthogonal forecast cannot gain by matching the true horizons. -/
theorem squared_successor_swap (predNear predFar realNear realFar : ℝ) :
    ((predNear - realFar)^2 + (predFar - realNear)^2) / 2 -
        ((predNear - realNear)^2 + (predFar - realFar)^2) / 2 =
      (predNear - predFar) * (realNear - realFar) := by
  ring

/-- With equiprobable horizons, erasing the horizon incurs precisely the
    separation penalty when predictions are compared to conditional means. -/
theorem unresolved_horizon_excess (common nearMean farMean : ℝ) :
    ((common - nearMean)^2 + (common - farMean)^2) / 2 =
      (common - (nearMean + farMean) / 2)^2 + (nearMean - farMean)^2 / 4 := by
  ring

/-- Pooled prediction fit and learning the effect of a changed condition are
    orthogonal coordinates of the same squared objective. -/
theorem successor_mean_and_difference (p q x y : ℝ) :
    ((p - x)^2 + (q - y)^2) / 2 =
      ((p + q) / 2 - (x + y) / 2)^2 + ((p - q) - (x - y))^2 / 4 := by
  ring

end CausalRevisionDiagnostic
