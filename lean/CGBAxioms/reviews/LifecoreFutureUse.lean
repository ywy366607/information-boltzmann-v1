import reviews.LifecorePaidProgram
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Basic.Real.Basic

/-! A continuation fixes the target positions and the order of disclosure.
    Costs of unfinished branches have already been pulled to the public cut.
    A score coordinate is shared by every effect that uses that exposure. -/
namespace MengLi.FutureUse

variable {I : Type*} [Fintype I]

/-- The shared unknown enters as a difference of coefficients. This bound
is exact for a box. For a correlated subset it is sufficient. -/
theorem box (d : I → ℝ) (b : ℝ) :
    (∀ x : I → ℝ, (∀ i, |x i| ≤ 1) → b + ∑ i, d i * x i ≤ 0) ↔
      b + ∑ i, |d i| ≤ 0 := by
  constructor
  · intro h
    let x := fun i => if 0 ≤ d i then (1 : ℝ) else -1
    have hx : ∀ i, |x i| ≤ 1 := by
      intro i
      dsimp [x]
      split <;> simp
    have hd : ∀ i, d i * x i = |d i| := by
      intro i
      dsimp [x]
      split
      · rename_i hi
        simp [abs_of_nonneg hi]
      · rename_i hi
        simp [abs_of_neg (lt_of_not_ge hi)]
    simpa only [hd] using h x hx
  · intro h x hx
    refine le_trans (add_le_add_right (Finset.sum_le_sum ?_) _) h
    intro i _
    calc
      d i * x i ≤ |d i * x i| := le_abs_self _
      _ = |d i| * |x i| := abs_mul _ _
      _ ≤ |d i| := mul_le_of_le_one_right (abs_nonneg _) (hx i)

/-- Reuse PaidProgram's notion of optimality. A dominating public action
admits no positive value of further inspection for *this* menu and use. -/
theorem public_stop {A : Type*} (q : (I → ℝ) → A → ℝ) (a : A)
    (b : A → ℝ) (d : A → I → ℝ)
    (diff : ∀ x c, q x c - q x a = b c + ∑ i, d c i * x i) :
    (∀ x : I → ℝ, (∀ i, |x i| ≤ 1) → x ∈ PaidProgram.accepts q a) ↔
    ∀ c, b c + ∑ i, |d c i| ≤ 0 := by
  have best (x : I → ℝ) : x ∈ PaidProgram.accepts q a ↔ ∀ c, q x c ≤ q x a :=
    (PaidProgram.union_test q a x).trans (ActionDomains.local_exact q a x)
  constructor
  · intro h c
    refine (box (d c) (b c)).mp ?_
    intro x hx
    rw [← diff]
    exact sub_nonpos.mpr ((best x).mp (h x hx) c)
  · intro h x hx
    refine (best x).mpr ?_
    intro c
    apply sub_nonpos.mp
    rw [diff]
    exact (box (d c) (b c)).mpr (h c) x hx

/-- Accumulate before clipping. Splitting the same ordered trace cannot
give two claims on its credit. -/
theorem split_exposure (xs ys : List ℝ) :
    max (-1) (min 1 (xs ++ ys).sum) = max (-1) (min 1 (xs.sum + ys.sum)) := by
  rw [List.sum_append]

/-- A lost acknowledgement is immaterial once the lease and wallet commit
together. A partial payment leaves the rest collectible. -/
theorem due_after (burn paid available : ℕ) (h : paid ≤ burn) :
    let debit := min available (burn - paid)
    paid + debit ≤ burn ∧ burn - (paid + debit) = burn - paid - available ∧
    (burn - (paid + debit) = 0 ↔ burn - paid ≤ available) := by
  dsimp
  omega

end MengLi.FutureUse
