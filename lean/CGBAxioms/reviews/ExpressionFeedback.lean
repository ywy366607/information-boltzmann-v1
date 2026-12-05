import Mathlib.LinearAlgebra.Matrix.PosDef

namespace CGB.ExpressionFeedback

/-- Word-level routing allocates one measured event gain without multiplying
it by the length of a message. The routing weights are treated as fixed. -/
theorem event_gain_conserved {P : Type*} [Fintype P] (w : P → ℝ) (g : ℝ)
    (mass : ∑ p, w p = 1) : ∑ p, g * w p = g := by
  rw [← Finset.mul_sum, mass, mul_one]

/-- Sums of genuinely scored suffix gains compose across read batches.
The byte denominator remains attached to the event until it is complete. -/
theorem scored_bytes_compose {P : Type*} [Fintype P]
    (bytes before after : P → ℝ) :
    (∑ p, bytes p * (before p - after p)) =
      (∑ p, bytes p * before p) - (∑ p, bytes p * after p) := by
  simp only [mul_sub, Finset.sum_sub_distrib]

#print axioms event_gain_conserved
#print axioms scored_bytes_compose

/-- A later actual label scores two predictors fixed before its arrival. -/
theorem later_use_zero_for_same_prediction {D Y : Type*}
    (score : D → Y → ℝ) (full cut : D) (y : Y) (same : full = cut) :
    score full y - score cut y = 0 := by rw [same, sub_self]

/-- Frozen expression eligibility carries signed uses additively. -/
theorem later_use_eligibility_adds (u v eligibility : ℝ) :
    -(u + v) * eligibility = -u * eligibility + -v * eligibility := by ring

/-- The second measured contribution is an increment, with the original baseline paid once. -/
theorem later_use_baseline_once (first later baseline : ℝ) :
    ((first + later) - baseline) - (first - baseline) = later := by ring

#print axioms later_use_zero_for_same_prediction
#print axioms later_use_eligibility_adds
#print axioms later_use_baseline_once

end CGB.ExpressionFeedback
