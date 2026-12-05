import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

namespace CGB.BoundaryEffectTransfer

/-- Norm bound for the virtual shared-factor edit in the native boundary
predictor. The hypotheses are the two Cauchy bounds on the action inner
product and the back-and-forward consequence map. The denominator can be
increased for numerical safety. -/
theorem damped_transfer_le_half
    (a b p q error dot image denom : ℝ)
    (he : 0 ≤ error) (hi : 0 ≤ image) (hd : 0 < denom)
    (action : |dot| ≤ a * b) (consequence : image ≤ (p * q) * error)
    (damping : (a ^ 2 + b ^ 2) * (p ^ 2 + q ^ 2) ≤ denom) :
    (2 * |dot| * image) / denom ≤ error / 2 := by
  have hdot : 2 * |dot| ≤ a ^ 2 + b ^ 2 := by nlinarith [sq_nonneg (a - b)]
  have hmap : 2 * image ≤ (p ^ 2 + q ^ 2) * error := by
    have hpq := mul_le_mul_of_nonneg_right (show 2 * p * q ≤ p ^ 2 + q ^ 2 by
      nlinarith [sq_nonneg (p - q)]) he
    nlinarith
  have hnum : (2 * |dot|) * (2 * image) ≤ (a ^ 2 + b ^ 2) * ((p ^ 2 + q ^ 2) * error) :=
    mul_le_mul hdot hmap (by positivity) (by positivity)
  have hscaled := mul_le_mul_of_nonneg_right damping he
  apply (div_le_iff₀ hd).2
  nlinarith

/-- The router learns the actual change in squared error at the later
consequence. A disproportional displacement can lose even with aligned sign. -/
theorem squared_error_change (error shift : ℝ) :
    (error - shift) ^ 2 - error ^ 2 = shift ^ 2 - 2 * error * shift := by ring

/-- At any reached prefix, the issued stop value is fixed before sampling
the next object. Subtracting it cancels against the derivative of the
normalized categorical law, regardless of the scorer's prediction error.
This is the complete conditional expectation, before outcome selection. -/
theorem issued_prefix_baseline_zero {A : Type*} [Fintype A]
    (derivative : A → ℝ) (stopValue emptyValue : ℝ)
    (normalized : ∑ a, derivative a = 0) :
    (∑ a, derivative a * (stopValue - emptyValue)) = 0 := by
  rw [← Finset.sum_mul, normalized, zero_mul]

#print axioms damped_transfer_le_half
#print axioms squared_error_change
#print axioms issued_prefix_baseline_zero

end CGB.BoundaryEffectTransfer
