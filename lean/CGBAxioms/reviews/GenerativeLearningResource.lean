import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Verified structure reuse measured in paid resource

`factor k` is the remaining fixed-reference burden after verified discovery k,
divided by the burden before it. `cost k` includes proposal, evidence acquisition,
execution, checking, maintenance and failed attempts since the previous receipt.
Creating a probation template is not a verified discovery.

These theorems connect an arbitrary sequence of real discovery receipts to a
resource-normalized bound. They do not equate description length with NLL, nor
hide an assumed compression factor inside the optimizer.
-/

noncomputable section
open Finset Real
open scoped BigOperators

namespace CGB.GenerativeLearningResource

def paidCost (cost : ℕ → ℝ) (n : ℕ) : ℝ := ∑ k ∈ Finset.range n, cost k
def remainingBurden (initial : ℝ) (factor : ℕ → ℝ) (n : ℕ) : ℝ :=
  initial * ∏ k ∈ Finset.range n, factor k

theorem paidCost_monotone (cost : ℕ → ℝ) (hc : ∀ k, 0 ≤ cost k) :
    Monotone (paidCost cost) := by
  intro m n hmn
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hmn) (fun k _ _ => hc k)

/-- Per-receipt compression efficiency composes across every discovery, including all paid overhead. -/
theorem resource_normalized_compression_bound (initial : ℝ) (factor cost : ℕ → ℝ)
    (g : ℝ) (hi : 0 ≤ initial) (hf : ∀ k, 0 ≤ factor k)
    (heff : ∀ k, factor k ≤ Real.exp (-g * cost k)) (n : ℕ) :
    remainingBurden initial factor n ≤ initial * Real.exp (-g * paidCost cost n) := by
  unfold remainingBurden paidCost
  apply mul_le_mul_of_nonneg_left _ hi
  calc
    _ ≤ ∏ k ∈ Finset.range n, Real.exp (-g * cost k) :=
      Finset.prod_le_prod₀ (fun k _ => hf k) (fun k _ => heff k)
    _ = _ := by rw [← Real.exp_sum]; congr 1; rw [Finset.mul_sum]

/-- Full-cost bounded discoveries yield an exponential resource envelope. Every future receipt
must continue satisfying both its quality bound and its cost bound. -/
theorem bounded_cost_verified_discoveries (initial : ℝ) (factor cost : ℕ → ℝ)
    (kappa cMax : ℝ) (hi : 0 ≤ initial) (hk : 0 ≤ kappa) (hc : 0 < cMax)
    (hf : ∀ k, 0 ≤ factor k) (hquality : ∀ k, factor k ≤ Real.exp (-kappa))
    (hcost : ∀ k, cost k ≤ cMax) (n : ℕ) :
    remainingBurden initial factor n ≤ initial * Real.exp (-(kappa / cMax) * paidCost cost n) := by
  apply resource_normalized_compression_bound initial factor cost (kappa / cMax) hi hf _ n
  intro k
  apply (hquality k).trans
  apply Real.exp_le_exp.mpr
  have hrate := mul_le_mul_of_nonneg_left (hcost k) (div_nonneg hk hc.le)
  have hcancel : (kappa / cMax) * cMax = kappa := div_mul_cancel₀ _ (ne_of_gt hc)
  rw [hcancel] at hrate
  linarith

/-- Completed-discovery rates extend to a wall-clock/resource observation only after the
unfinished work is paid for. A bounded pending cost becomes an explicit prefactor. -/
theorem unfinished_work_paid_in_resource_bound (initial : ℝ) (factor cost : ℕ → ℝ)
    (g C pendingMax : ℝ) (hi : 0 ≤ initial) (hg : 0 ≤ g)
    (hf : ∀ k, 0 ≤ factor k) (heff : ∀ k, factor k ≤ Real.exp (-g * cost k))
    (n : ℕ) (hpending : C ≤ paidCost cost n + pendingMax) :
    remainingBurden initial factor n ≤
      initial * Real.exp (g * pendingMax) * Real.exp (-g * C) := by
  have hb := resource_normalized_compression_bound initial factor cost g hi hf heff n
  have he : -g * paidCost cost n ≤ g * pendingMax + -g * C := by
    nlinarith [mul_le_mul_of_nonneg_left hpending hg]
  calc
    _ ≤ initial * Real.exp (-g * paidCost cost n) := hb
    _ ≤ initial * Real.exp (g * pendingMax + -g * C) :=
      mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr he) hi
    _ = _ := by rw [Real.exp_add]; ring

/-- A positive floor on all paid costs gives a receipt-count bound. -/
theorem discovery_count_le_paid_budget (cost : ℕ → ℝ) (cFloor budget : ℝ)
    (hc : 0 < cFloor) (hcost : ∀ k, cFloor ≤ cost k)
    (n : ℕ) (hbudget : paidCost cost n ≤ budget) : (n : ℝ) ≤ budget / cFloor := by
  apply (le_div_iff₀ hc).mpr
  calc
    (n : ℝ) * cFloor = ∑ _k ∈ Finset.range n, cFloor := by simp
    _ ≤ paidCost cost n := Finset.sum_le_sum (fun k _ => hcost k)
    _ ≤ budget := hbudget

/-- If each discovery also has bounded log-compression, a positive cost floor prevents
unbounded super-exponential burden reduction from being claimed at zero marginal cost. -/
theorem positive_cost_and_bounded_gain_lower_envelope (initial : ℝ) (factor cost : ℕ → ℝ)
    (kappa cFloor : ℝ) (hi : 0 ≤ initial) (hk : 0 ≤ kappa) (hc : 0 < cFloor)
    (hfactor : ∀ k, Real.exp (-kappa) ≤ factor k)
    (hcost : ∀ k, cFloor ≤ cost k) (n : ℕ) :
    initial * Real.exp (-(kappa / cFloor) * paidCost cost n) ≤ remainingBurden initial factor n := by
  have hn : (n : ℝ) ≤ paidCost cost n / cFloor :=
    discovery_count_le_paid_budget cost cFloor (paidCost cost n) hc hcost n (le_refl _)
  unfold remainingBurden
  apply mul_le_mul_of_nonneg_left _ hi
  calc
    Real.exp (-(kappa / cFloor) * paidCost cost n) ≤ Real.exp (-kappa * n) := by
      apply Real.exp_le_exp.mpr
      have h := mul_le_mul_of_nonneg_left hn hk
      have heq : (kappa / cFloor) * paidCost cost n = kappa * (paidCost cost n / cFloor) := by ring
      simp only [neg_mul]
      rw [heq]
      linarith
    _ = ∏ _k ∈ Finset.range n, Real.exp (-kappa) := by
      rw [← Real.exp_sum]
      congr 1
      simp [mul_comm]
    _ ≤ ∏ k ∈ Finset.range n, factor k :=
      Finset.prod_le_prod₀ (fun _ _ => (Real.exp_pos _).le) (fun k _ => hfactor k)

/-- Exact elimination of an exponentially expensive discovery index; this is the algebraic
bridge used after bounding cumulative discovery cost by an exponential scale. -/
theorem exponential_index_cost_power_law_identity (initial kappa mu n : ℝ) (hmu : mu ≠ 0) :
    initial * Real.exp (-kappa * n) =
      initial * (Real.exp (mu * n)) ^ (-kappa / mu) := by
  rw [Real.rpow_def_of_pos (Real.exp_pos _), Real.log_exp]
  congr 2
  field_simp

end CGB.GenerativeLearningResource
