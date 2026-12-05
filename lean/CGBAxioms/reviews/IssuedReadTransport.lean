import reviews.WorkspaceExpansion
import Mathlib.Tactic.Ring

/-! An event boundary need not be a globally empty delayed-credit queue.
The implementation keeps issued read maps and self-contained forecasts in
actual receipts, and remaps carried scores by parameter identity. A retired
coordinate must have zero outstanding score. Shared model/noise learning is
still live; these lemmas concern transport, not semantic growth or convergence.
-/
noncomputable section
open scoped BigOperators
namespace CGB.IssuedReadTransport
variable {I J Q : Type*} [Fintype I] [Fintype J] [Fintype Q]

def work (g step : I → ℝ) : ℝ := ∑ i, g i * step i

theorem zero_retired_credit_preserves_work (kept step : I → ℝ) (retired : J → ℝ) :
    work (Sum.elim kept (fun _ : J => 0)) (Sum.elim step retired) = work kept step := by
  simp [work, Fintype.sum_sum_type]

/-- The same retained prediction at the same actual target has the same
quadratic score. The positive scale remains a shared parameter in runtime. -/
def quadraticScore (target prediction scale : I → ℝ) : ℝ :=
  -(∑ i, (target i - prediction i)^2 / scale i)

theorem retained_prediction_same_score (target before after scale : I → ℝ)
    (h : ∀ i, before i = after i) :
    quadraticScore target before scale = quadraticScore target after scale := by
  have he : before = after := funext h
  rw [he]

/-- A query receives its within-law before/after difference. No cross-law
level difference enters the payment when queued actions straddle a migration. -/
theorem same_law_payment_cancels_offset (before after offset : Q → ℝ) :
    (∑ q, ((after q + offset q) - (before q + offset q))) =
      ∑ q, (after q - before q) := by
  apply Finset.sum_congr rfl
  intro q _
  ring

theorem issued_storage_invoice (active capacity : ℕ) (snapshot shared : ℝ)
    (ha : active ≤ capacity) (hs : 0 ≤ snapshot) :
    shared + active * snapshot ≤ shared + capacity * snapshot := by
  have h : (active : ℝ) ≤ capacity := by exact_mod_cast ha
  nlinarith

#print axioms zero_retired_credit_preserves_work
#print axioms retained_prediction_same_score
#print axioms same_law_payment_cancels_offset
#print axioms issued_storage_invoice
end CGB.IssuedReadTransport
