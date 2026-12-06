import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace CGB.EditableAssociation

open scoped BigOperators

def read {K V : Type*} [Fintype K] (s : K → V → ℝ) (k : K → ℝ) (j : V) : ℝ :=
  ∑ i, k i * s i j

theorem read_decay {K V : Type*} [Fintype K] (s : K → V → ℝ) (k : K → ℝ)
    (α : ℝ) (j : V) : read (fun i j => α * s i j) k j = α * read s k j := by
  unfold read
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun i _ => by ring)

def proposal (s α β k v predicted gain : ℝ) : ℝ := α * s + β * k * (v - gain * predicted)

/-- The legal subterm edit changes the pre-admission write at exactly this coordinate. -/
theorem edit_effect (s α β k v predicted g h : ℝ) :
    proposal s α β k v predicted h - proposal s α β k v predicted g =
      β * k * (g - h) * predicted := by
  unfold proposal
  ring

/-- Unit-key dynamics with supplied coefficients, before admission. -/
theorem key_contraction (α β γ : ℝ) (ha₀ : 0 < α) (ha₁ : α < 1)
    (hb₀ : 0 < β) (hb₁ : β < 1) (hg₀ : 0 ≤ γ) (hg₂ : γ ≤ 2) :
    |α * (1 - β * γ)| < 1 := by
  have hl : 0 ≤ β * γ := mul_nonneg hb₀.le hg₀
  have hu : β * γ < 2 :=
    lt_of_le_of_lt (mul_le_mul_of_nonneg_left hg₂ hb₀.le) (by linarith)
  have hp : -1 ≤ 1 - β * γ := by linarith
  have hq : 1 - β * γ ≤ 1 := by linarith
  rw [abs_lt]
  constructor
  · have h := mul_le_mul_of_nonneg_left hp ha₀.le
    linarith
  · have h := mul_le_mul_of_nonneg_left hq ha₀.le
    linarith

theorem key_fixed_point (α β γ τ : ℝ) (h : |α * (1 - β * γ)| < 1) :
    let y := β * τ / (1 - α * (1 - β * γ))
    α * (1 - β * γ) * y + β * τ = y := by
  have hn : 1 - α * (1 - β * γ) ≠ 0 := by
    have hu := (abs_lt.mp h).2
    linarith
  dsimp
  field_simp [hn]
  ring

/-- Terminal demand keeps the same fold and computes the read only on its final state. -/
theorem terminal_realization {S I O : Type*} (advance : S → I → S) (readout : S → O)
    (s : S) (inputs : List I) (i : I) :
    let future := (inputs ++ [i]).foldl advance s
    (readout future, future) =
      (readout (advance (inputs.foldl advance s) i), advance (inputs.foldl advance s) i) := by
  simp [List.foldl_append]

/-- An admissible terminal value cannot certify that admission was inactive in the interior. -/
theorem terminal_admission_is_insufficient :
    let cap := fun s : ℚ => max (-1) (min 1 s)
    let first := fun s : ℚ => s + 2
    let second := fun s : ℚ => s - 3 / 2
    cap (second (first 0)) = second (first 0) ∧
      cap (second (cap (first 0))) ≠ second (first 0) := by
  norm_num

end CGB.EditableAssociation

#print axioms CGB.EditableAssociation.read_decay
#print axioms CGB.EditableAssociation.edit_effect
#print axioms CGB.EditableAssociation.key_contraction
#print axioms CGB.EditableAssociation.key_fixed_point
#print axioms CGB.EditableAssociation.terminal_realization
#print axioms CGB.EditableAssociation.terminal_admission_is_insufficient
