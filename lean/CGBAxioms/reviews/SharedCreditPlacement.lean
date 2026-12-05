import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Data.Fintype.Card
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-! A local certificate for choosing where a delayed consequence should be
learned. The coordinates are weighted, externally specified response contrasts
(not model parameters or token identities). Use the same ruler before and after
the update. The private subspace is the set of contrast changes available when
only the relevant readouts are updated. A nonlinear body must establish its
actual step's approximation error and protected-output budget separately. -/

namespace CGB.SharedCreditPlacement

open scoped BigOperators

variable {I : Type*} [Fintype I]

noncomputable def responseDot (x y : I → ℝ) : ℝ := ∑ i, x i * y i

noncomputable def risk (r : I → ℝ) : ℝ := ∑ i, (r i) ^ 2

theorem risk_nonneg (r : I → ℝ) : 0 ≤ risk r :=
  Finset.sum_nonneg fun i _ => sq_nonneg (r i)

/-- Exact on any finite set of fixed functional contrasts. Incorporating
weighted residuals simply changes the coordinates. -/
theorem response_gain (r s : I → ℝ) (a : ℝ) :
    risk r - risk (fun i => r i - a * s i) =
      2 * a * responseDot r s - a ^ 2 * risk s := by
  unfold risk responseDot
  simp only [Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- Once the remaining response error is orthogonal to the private response
range, another edit in that range cannot reduce the local risk. This covers shot
selection by a private head only when its whole feasible response range is P. -/
theorem private_range_exhausted (P : Submodule ℝ (I → ℝ)) (r : I → ℝ)
    (orthogonal : ∀ p ∈ P, responseDot r p = 0) :
    ∀ p ∈ P, risk r ≤ risk (fun i => r i - p i) := by
  intro p hp
  have h := response_gain r p 1
  rw [orthogonal p hp] at h
  simp at h
  linarith [risk_nonneg p]

/-- With exact protected predictions, any shared displacement visible in
those predictions strictly raises their risk. A new-task descent alone therefore
cannot authorize a shared step. -/
theorem changes_exact_protected_output_hurt {J : Type*} [Fintype J]
    (s : J → ℝ) (visible : 0 < risk s) :
    risk (fun _ : J => 0) < risk (fun j => 0 - s j) := by
  simpa [risk] using visible

/-- Completing the square gives the best step on a proposed shared direction.
The quadratic coefficient includes output displacement and any quadratic cost. -/
theorem directional_optimum (a q t : ℝ) (hq : 0 < q) :
    a ^ 2 / q - (2 * t * a - q * t ^ 2) = q * (t - a / q) ^ 2 := by
  field_simp
  ring

/-- A shared edit is certified by its extra contrast gain, after quadratic cost,
fixed cost, and a certified bound on optimistic model error. The caller must
also enforce preservation of protected outputs. -/
theorem shared_extension_certificate (r s : I → ℝ)
    (variableCost fixedCost approximationError actualGain : ℝ)
    (curvature : 0 < risk s + variableCost)
    (actualLower : risk r -
      risk (fun i => r i - (responseDot r s / (risk s + variableCost)) * s i) -
      approximationError ≤ actualGain)
    (profitable : responseDot r s ^ 2 / (risk s + variableCost) >
      fixedCost + approximationError) :
    variableCost * (responseDot r s / (risk s + variableCost)) ^ 2 + fixedCost <
      actualGain := by
  let a := responseDot r s
  let q := risk s + variableCost
  have opt := directional_optimum a q (a / q) (by simpa [q] using curvature)
  rw [sub_self, zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero, sub_eq_zero] at opt
  rw [response_gain] at actualLower
  change 2 * (a / q) * a - (a / q) ^ 2 * risk s - approximationError ≤ actualGain at actualLower
  change a ^ 2 / q > fixedCost + approximationError at profitable
  change variableCost * (a / q) ^ 2 + fixedCost < actualGain
  have split : q * (a / q) ^ 2 = risk s * (a / q) ^ 2 + variableCost * (a / q) ^ 2 := by
    simp [q, add_mul]
  rw [split] at opt
  linarith

/-- A realizable shared parameter direction in the kernel of the protected
response map yields an explicit safe step in the linear response model. With
positive curvature, nonzero target coupling pays a nonnegative quadratic cost.
A nonzero fixed cost or nonlinear remainder uses the stronger certificate above. -/
theorem realizable_protected_extension
    {W J : Type*} [AddCommGroup W] [Module ℝ W]
    (newMap : W →ₗ[ℝ] (I → ℝ)) (oldMap : W →ₗ[ℝ] (J → ℝ))
    (r : I → ℝ) (d : W) (c : ℝ)
    (hprotected : oldMap d = 0) (coupled : responseDot r (newMap d) ≠ 0)
    (curvature : 0 < risk (newMap d) + c) :
    let α := responseDot r (newMap d) / (risk (newMap d) + c)
    oldMap (α • d) = 0 ∧
      risk (fun i => r i - (newMap (α • d)) i) + c * α ^ 2 < risk r := by
  let s := newMap d
  let α := responseDot r s / (risk s + c)
  have profit : 0 < responseDot r s ^ 2 / (risk s + c) :=
    div_pos (sq_pos_of_ne_zero coupled) curvature
  have shifted : (fun i => r i - (newMap (α • d)) i) = (fun i => r i - α * s i) := by
    funext i
    simp [s, smul_eq_mul]
  change oldMap (α • d) = 0 ∧
    risk (fun i => r i - (newMap (α • d)) i) + c * α ^ 2 < risk r
  refine ⟨by simp [hprotected], ?_⟩
  rw [shifted]
  have win := shared_extension_certificate r s c 0 0
      (risk r - risk (fun i => r i - α * s i)) curvature (by simp [α]) (by simpa using profit)
  linarith

/-- A fixed code cannot exactly distinguish an arbitrarily large family of
unresolved histories when their required future credit is injective. A code
may be sufficient for a smaller family, or refer to bounded live records. -/
theorem exact_credit_needs_enough_codes {H S C : Type*} [Fintype H] [Fintype S]
    (store : H → S) (read : S → C) (required : H → C)
    (distinct : Function.Injective required)
    (correct : ∀ h, read (store h) = required h) : Fintype.card H ≤ Fintype.card S := by
  apply Fintype.card_le_of_injective store
  intro h h' same
  apply distinct
  simpa only [correct] using congrArg read same

/-- If the later learning signal uses a known finite basis, its derivative
pairings can be retained at issuance. Their linear combination is the exact
surrogate update at that reference, without retaining a replay graph. -/
theorem finite_credit_basis {B K : Type*} [Fintype B]
    (gain : B → ℝ) (eligibility : B → K → ℝ) (i : K) :
    (∑ b, gain b • eligibility b) i = ∑ b, gain b * eligibility b i := by
  simp [Finset.sum_apply, smul_eq_mul]

#print axioms response_gain
#print axioms private_range_exhausted
#print axioms changes_exact_protected_output_hurt
#print axioms directional_optimum
#print axioms shared_extension_certificate
#print axioms realizable_protected_extension
#print axioms exact_credit_needs_enough_codes
#print axioms finite_credit_basis

end CGB.SharedCreditPlacement
