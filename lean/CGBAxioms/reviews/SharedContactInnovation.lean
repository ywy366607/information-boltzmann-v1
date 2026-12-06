import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The real-arithmetic factorization used by the joint GDN/contact scan.
The admission map remains arbitrary, and the observer sees normalized momentum.
The row solver, finite precision, and the learned gain are implementation data. -/

namespace CGB.SharedContactInnovation

open scoped BigOperators

variable {K V : Type*} [Fintype K]

def read (key : K → ℝ) (s : K → V → ℝ) (j : V) : ℝ := ∑ i, key i * s i j

def residual (key : K → ℝ) (value : V → ℝ) (α : ℝ) (s : K → V → ℝ) (j : V) : ℝ :=
  value j - α * read key s j

theorem residual_of_decayed_state (key : K → ℝ) (value : V → ℝ) (α : ℝ)
    (s : K → V → ℝ) (j : V) :
    value j - read key (fun i j => α * s i j) j = residual key value α s j := by
  unfold read residual
  congr 1
  change (∑ i, key i * (α * s i j)) = α * ∑ i, key i * s i j
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- Both continuations factor through a single value of the physical residual.
The gain may itself depend on that residual and the projected momentum. -/
theorem joint_observation_factors (key : K → ℝ) (value : V → ℝ) (α β : ℝ)
    (s m : K → V → ℝ) (gain : (V → ℝ) → (V → ℝ) → ℝ)
    (admit : (K → V → ℝ) → (K → V → ℝ)) :
    let rOld := fun j => value j - read key (fun i j => α * s i j) j
    let u := read key m
    let continueWith := fun (r : V → ℝ) =>
      (admit (fun i j => α * s i j + β * key i * r j),
       fun i j => m i j + gain r u * key i * (r j - u j))
    continueWith rOld = continueWith (residual key value α s) := by
  simp only [residual_of_decayed_state]

/-- A perfectly predicted incoming value can still change inertia. -/
theorem zero_residual_does_not_freeze_momentum
    (m gain key trend : ℝ) (h : gain * key * trend ≠ 0) :
    m + gain * key * (0 - trend) ≠ m := by
  intro heq
  apply h
  linarith [show m + gain * key * (0 - trend) = m - gain * key * trend by ring]

end CGB.SharedContactInnovation

#print axioms CGB.SharedContactInnovation.joint_observation_factors
#print axioms CGB.SharedContactInnovation.zero_residual_does_not_freeze_momentum
