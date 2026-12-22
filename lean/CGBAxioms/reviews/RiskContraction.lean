import Mathlib

/-!
# Risk contraction and the open-world floor (property library, 2026-12-22)

R.L28 (`resource_envelope`) turns "risk falls exponentially with progress" into a sub-power-law
bound. Two facts about that load-bearing premise:

* `contraction_exponential`: if every unit of progress removes at least a fixed fraction `q` of the
  risk that was there before it, risk falls exponentially, `E n ≤ E 0 * exp (-(q * n))`.
* `inflow_floor`: if in addition the world brings in new unknowns at rate `η > 0` per step,
  `E (k+1) = (1 - q) * E k + η`, risk never falls below `η / q`; contraction alone does not make an
  open world's risk vanish, so open-world growth has to be measured by the cost of each new family,
  not by the remaining risk.
-/

namespace CGB.PropertyGraph

theorem contraction_pow (E : ℕ → ℝ) (q : ℝ) (hq1 : q ≤ 1)
    (hstep : ∀ k, E (k + 1) ≤ (1 - q) * E k) : ∀ n, E n ≤ (1 - q) ^ n * E 0 := by
  intro n
  induction n with
  | zero => simp
  | succ n ih =>
    have h1 : 0 ≤ 1 - q := by linarith
    calc E (n + 1) ≤ (1 - q) * E n := hstep n
      _ ≤ (1 - q) * ((1 - q) ^ n * E 0) := mul_le_mul_of_nonneg_left ih h1
      _ = (1 - q) ^ (n + 1) * E 0 := by ring

theorem contraction_exponential (E : ℕ → ℝ) (q : ℝ) (hq1 : q ≤ 1) (h0 : 0 ≤ E 0)
    (hstep : ∀ k, E (k + 1) ≤ (1 - q) * E k) : ∀ n, E n ≤ E 0 * Real.exp (-(q * n)) := by
  intro n
  have h1 : 0 ≤ 1 - q := by linarith
  have h2 : 1 - q ≤ Real.exp (-q) := by
    have := Real.add_one_le_exp (-q)
    linarith
  have h3 : (1 - q) ^ n ≤ Real.exp (-q) ^ n := pow_le_pow_left₀ h1 h2 n
  have h4 : Real.exp (-q) ^ n = Real.exp (-(q * n)) := by
    rw [← Real.exp_nat_mul]
    congr 1
    ring
  calc E n ≤ (1 - q) ^ n * E 0 := contraction_pow E q hq1 hstep n
    _ ≤ Real.exp (-q) ^ n * E 0 := mul_le_mul_of_nonneg_right h3 h0
    _ = E 0 * Real.exp (-(q * n)) := by rw [h4]; ring

theorem inflow_floor (E : ℕ → ℝ) (q η : ℝ) (hq : 0 < q) (hq1 : q ≤ 1)
    (h0 : η / q ≤ E 0) (hstep : ∀ k, E (k + 1) = (1 - q) * E k + η) :
    ∀ n, η / q ≤ E n := by
  intro n
  induction n with
  | zero => exact h0
  | succ n ih =>
    rw [hstep n]
    have h1 : 0 ≤ 1 - q := by linarith
    have hfix : (1 - q) * (η / q) + η = η / q := by
      field_simp
      ring
    have hmul := mul_le_mul_of_nonneg_left ih h1
    linarith

/-- With a positive inflow the floor is positive: such risk never tends to zero. -/
theorem inflow_never_vanishes (E : ℕ → ℝ) (q η : ℝ) (hq : 0 < q) (hq1 : q ≤ 1) (hη : 0 < η)
    (h0 : η / q ≤ E 0) (hstep : ∀ k, E (k + 1) = (1 - q) * E k + η) :
    ∀ n, 0 < E n := fun n =>
  lt_of_lt_of_le (div_pos hη hq) (inflow_floor E q η hq hq1 h0 hstep n)

end CGB.PropertyGraph
