import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! Exact edit freedom separates individual temporal contributions.
Given a fixed gate sequence, x and the second coordinates of w are
differences of contracted writes, not hidden states or unknown raw bytes.
At z = exp(-delta), the relative transport factor is 1/(a+(1-a)z). -/

noncomputable section
namespace CGB.EditFamily
open Polynomial
variable {K : Type*} [Field K]

def gate (a : K) : Polynomial K := C a + C (1-a)*X

def num (x : K) : List (K × K) → Polynomial K
  | [] => C x
  | (a,b) :: ws => C x + gate a * num b ws

def den : List (K × K) → Polynomial K
  | [] => 1
  | (a,_) :: ws => gate a * den ws

def response (z x : K) : List (K × K) → K
  | [] => x
  | (a,b) :: ws => response z (x / (gate a).eval z + b) ws

theorem num_shift (x y : K) (ws : List (K × K)) :
    num (x+y) ws = C x + num y ws := by
  cases ws with
  | nil => simp [num]
  | cons ab _ => obtain ⟨a,b⟩ := ab; simp [num, add_assoc]

theorem clear_den (z x : K) (ws : List (K × K))
    (legal : ∀ p ∈ ws, (gate p.1).eval z ≠ 0) :
    (num x ws).eval z = response z x ws * (den ws).eval z := by
  induction ws generalizing x with
  | nil => simp [num, response, den]
  | cons ab ws ih =>
    obtain ⟨a,b⟩ := ab
    have ok : (gate a).eval z ≠ 0 := legal (a,b) (by simp)
    have h := ih (x / (gate a).eval z + b) (fun p hp => legal p (by simp [hp]))
    rw [num_shift, eval_add, eval_C] at h
    simp only [num, response, den, eval_C, eval_mul, eval_add]
    rw [mul_left_comm, ← h]
    field_simp

theorem degree_bound (x : K) (ws : List (K × K)) :
    (num x ws).natDegree ≤ ws.length := by
  induction ws generalizing x with
  | nil => simp [num]
  | cons ab ws ih =>
    obtain ⟨a,b⟩ := ab
    have hg : (gate a).natDegree ≤ 1 := by
      unfold gate
      refine (natDegree_add_le _ _).trans (max_le (by simp) ?_)
      exact natDegree_mul_le.trans (by simp)
    rw [num, List.length_cons]
    exact (natDegree_add_le _ _).trans (max_le (by simp)
      ((natDegree_mul_le_of_le hg (ih b)).trans (by omega)))

/-- The negative root is used only on a polynomial identity, never
as a physical edit. Evaluating at it strips one degree at a time. -/
theorem coefficients (x : K) (ws : List (K × K))
    (active : ∀ p ∈ ws, p.1 ≠ 1) (hz : num x ws = 0) :
    x = 0 ∧ ∀ p ∈ ws, p.2 = 0 := by
  induction ws generalizing x with
  | nil => simpa [num] using hz
  | cons ab ws ih =>
    obtain ⟨a,b⟩ := ab
    have ha : a ≠ 1 := active (a,b) (by simp)
    have hu : 1-a ≠ 0 := sub_ne_zero.mpr (Ne.symm ha)
    have hz0 := congrArg (eval (-a/(1-a))) hz
    simp only [num, gate, eval_add, eval_mul, eval_C, eval_X, eval_zero] at hz0
    have rt : a+(1-a)*(-a/(1-a)) = 0 := by field_simp; ring
    rw [rt, zero_mul, add_zero] at hz0
    have gn : gate a ≠ 0 := by
      intro h
      have e := congrArg (eval 1) h
      simp [gate] at e
    rw [num, hz0, map_zero, zero_add] at hz
    obtain ⟨hb, ht⟩ := ih b (fun p hp => active p (by simp [hp]))
      ((mul_eq_zero.mp hz).resolve_left gn)
    refine ⟨hz0, fun p hp => ?_⟩
    rcases List.mem_cons.mp hp with h | h
    · rw [h]; exact hb
    · exact ht p h

/-- T distinct legal finite edits separate all T scalar contributions. -/
theorem distinguish (x : K) (ws : List (K × K)) (points : Finset K)
    (active : ∀ p ∈ ws, p.1 ≠ 1)
    (legal : ∀ z ∈ points, ∀ p ∈ ws, (gate p.1).eval z ≠ 0)
    (many : ws.length < points.card)
    (same : ∀ z ∈ points, response z x ws = 0) :
    x = 0 ∧ ∀ p ∈ ws, p.2 = 0 := by
  apply coefficients x ws active
  apply eq_zero_of_natDegree_lt_card_of_eval_eq_zero' _ points _
    (lt_of_le_of_lt (degree_bound x ws) many)
  intro z hz
  rw [clear_den z x ws (legal z hz), same z hz, zero_mul]

end CGB.EditFamily

#print axioms CGB.EditFamily.num_shift
#print axioms CGB.EditFamily.clear_den
#print axioms CGB.EditFamily.degree_bound
#print axioms CGB.EditFamily.coefficients
#print axioms CGB.EditFamily.distinguish
