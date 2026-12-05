import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! A complete action packet is a finite path over the same alphabet. Its
first symbols may bind a recipient, later symbols express content, and stopping
is a terminal branch. The likelihood of a specified outcome conditions the
path. Prefix values must satisfy their actual continuation equation. -/

namespace CGB.OutcomeConditionedGeneration

open scoped BigOperators

variable {A : Type*}

noncomputable def step (p : List A → A → ℝ) (h : List A → ℝ) (u : List A) (x : A) : ℝ :=
  p u x * h (x :: u) / h u

/-- A continuation value is not a free logit bias. Its harmonic identity
is precisely what normalizes one action-generation step. -/
theorem normalized_step [Fintype A] (p : List A → A → ℝ) (h : List A → ℝ) (u : List A)
    (nonzero : h u ≠ 0) (continuation : ∑ x, p u x * h (x :: u) = h u) :
    ∑ x, step p h u x = 1 := by
  simp only [step, div_eq_mul_inv, ← Finset.sum_mul, continuation, mul_inv_cancel₀ nonzero]

def forward (p : List A → A → ℝ) : List A → List A → ℝ
  | _, [] => 1
  | u, x :: xs => p u x * forward p (x :: u) xs

def endpoint : List A → List A → List A
  | u, [] => u
  | u, x :: xs => endpoint (x :: u) xs

/-- Using the consequence to guide every symbol pays its terminal likelihood
once. At a complete packet the terminal value is its modeled outcome rate. -/
theorem one_terminal_weight (p : List A → A → ℝ) (h : List A → ℝ)
    (nonzero : ∀ u, h u ≠ 0) (u xs : List A) :
    forward (step p h) u xs * h u = forward p u xs * h (endpoint u xs) := by
  induction xs generalizing u with
  | nil => simp [forward, endpoint]
  | cons x xs ih =>
      simp only [forward, endpoint]
      calc
        step p h u x * forward (step p h) (x :: u) xs * h u =
            p u x * (forward (step p h) (x :: u) xs * h (x :: u)) := by
          unfold step
          field_simp [nonzero u]
        _ = p u x * forward p (x :: u) xs * h (endpoint (x :: u) xs) := by
          rw [ih (x :: u)]
          ring

#print axioms normalized_step
#print axioms one_terminal_weight

end CGB.OutcomeConditionedGeneration
