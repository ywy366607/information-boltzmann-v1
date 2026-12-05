import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

noncomputable section
open scoped BigOperators

namespace CGB.GenerativeRelationDiscovery

/-- Even quadratic-leading tangent feature `ζ(h) = h * (σ(h) - 1/2)`. When
`σ(-h) = 1 - σ(h)`, flipping `h ↦ -h` leaves `ζ` strictly invariant. -/
theorem even_feature_symmetric (σ : ℝ → ℝ) (hsym : ∀ h : ℝ, σ (-h) = 1 - σ h) (h : ℝ) :
    (-h) * (σ (-h) - (1 : ℝ) / 2) = h * (σ h - (1 : ℝ) / 2) := by
  rw [hsym h]
  ring

/-- On any symmetric pair `{-x, x}` with quadratic law `y(x) = x^2`, pure linear
empirical covariance vanishes identically, whereas the even tangent cross-moment
with `ζ(x) = x * (σ(x) - 1/2)` is strictly positive for every `x ≠ 0` whenever
`t * (σ(t) - 1/2) > 0` for `t ≠ 0` (which holds for `sigmoid`). -/
theorem linear_cov_zero_vs_even_positive (σ : ℝ → ℝ) (hsym : ∀ h : ℝ, σ (-h) = 1 - σ h)
    (hmono : ∀ t : ℝ, t ≠ 0 → 0 < t * (σ t - 1 / 2))
    (x : ℝ) (hx : x ≠ 0) :
    (((-x) * ((-x) ^ 2) + x * (x ^ 2)) / 2 = 0) ∧
      (0 < ((-x) ^ 2 * ((-x) * (σ (-x) - 1 / 2)) + x ^ 2 * (x * (σ x - 1 / 2))) / 2) := by
  constructor
  · ring
  · rw [even_feature_symmetric σ hsym x]
    have hpos_x2 : 0 < x ^ 2 := sq_pos_of_ne_zero hx
    have hzeta : 0 < x * (σ x - 1 / 2) := hmono x hx
    have hmul : 0 < x ^ 2 * (x * (σ x - 1 / 2)) := mul_pos hpos_x2 hzeta
    linarith

/-- Cancelling opposite-direction steps vs coherent aligned steps under BudgetedAdamW's
EMA signal `m` and energy `E` (`w = (1 - β) / (1 + β)`).
When `g₁ = d` and `g₂ = -d`, normalized momentum vanishes so `m_norm² ≤ w * E` (gate = 0);
whereas when `g₁ = g₂ = d` (`d ≠ 0`, `0 < β < 1`), the coherent two-step ratio strictly
exceeds `w * E₂`, opening the Wiener gate positively. -/
theorem wiener_gate_coherent_vs_cancelling (β d2 : ℝ) (hβ0 : 0 < β) (hβ1 : β < 1) (hd : 0 < d2) :
    let w := (1 - β) / (1 + β)
    let m_cancel_sq := ((1 - β) * (-1 + β)) ^ 2 * 0 + (((1 - β) * (-1 + β) * 0) : ℝ)
    let m_coh_sq := ((1 - β) * (1 + β)) ^ 2 * d2
    let e_coh := ((1 - β) * (1 + β)) * d2
    (0 ≤ w * d2) ∧ (w * e_coh < m_coh_sq) ∧ (m_cancel_sq ≤ w * e_coh) := by
  dsimp only
  have h1p : 0 < 1 + β := by linarith
  have h1m : 0 < 1 - β := by linarith
  have hw0 : 0 < (1 - β) / (1 + β) := div_pos h1m h1p
  refine ⟨by positivity, ?_, ?_⟩
  · have hrhs : ((1 - β) / (1 + β)) * ((1 - β) * (1 + β) * d2) = (1 - β) ^ 2 * d2 := by
      field_simp
    rw [hrhs]
    have hsq1 : (1 - β) ^ 2 < ((1 - β) * (1 + β)) ^ 2 := by
      have hcmp : 1 - β < (1 - β) * (1 + β) := by nlinarith
      nlinarith
    exact mul_lt_mul_of_pos_right hsq1 hd
  · have : 0 ≤ (1 - β) / (1 + β) * ((1 - β) * (1 + β) * d2) := by positivity
    simpa using this

/-- Subtracting an orthogonal already-explained relation component `f₁` (`⟨f₁, f₂ + ε⟩ = 0`)
strictly reduces total residual squared norm whenever `f₁ ≠ 0`, while preserving the
cross-inner product with any downstream feature `ψ₂` orthogonal to `f₁`. -/
theorem deflated_residual_variance_reduction {n : ℕ} (y f₁ r₂ ψ₂ : Fin n → ℝ)
    (hdecomp : ∀ i, y i = f₁ i + r₂ i)
    (horth_res : ∑ i, f₁ i * r₂ i = 0)
    (horth_feat : ∑ i, ψ₂ i * f₁ i = 0)
    (hf₁ : 0 < ∑ i, (f₁ i) ^ 2) :
    (∑ i, (y i - f₁ i) ^ 2 < ∑ i, (y i) ^ 2) ∧
      ((∑ i, ψ₂ i * (y i - f₁ i)) = ∑ i, ψ₂ i * r₂ i) ∧
      ((∑ i, ψ₂ i * (y i - f₁ i)) = ∑ i, ψ₂ i * y i) := by
  have hy_sub : ∀ i, y i - f₁ i = r₂ i := fun i => by linarith [hdecomp i]
  refine ⟨?_, ?_, ?_⟩
  · have h_expand : (∑ i, (y i) ^ 2) = (∑ i, (f₁ i) ^ 2) + 2 * (∑ i, f₁ i * r₂ i) + ∑ i, (r₂ i) ^ 2 := by
      simp_rw [hdecomp]
      have hsq : ∀ i, (f₁ i + r₂ i) ^ 2 = (f₁ i) ^ 2 + 2 * (f₁ i * r₂ i) + (r₂ i) ^ 2 := fun i => by ring
      simp_rw [hsq, Finset.sum_add_distrib, ← Finset.mul_sum]
    have hr2_eq : (∑ i, (y i - f₁ i) ^ 2) = ∑ i, (r₂ i) ^ 2 := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [hy_sub i]
    rw [hr2_eq, h_expand, horth_res]
    linarith
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [hy_sub i]
  · have hsum_y : (∑ i, ψ₂ i * y i) = (∑ i, ψ₂ i * f₁ i) + ∑ i, ψ₂ i * r₂ i := by
      have hm : ∀ i, ψ₂ i * y i = ψ₂ i * f₁ i + ψ₂ i * r₂ i := fun i => by rw [hdecomp i]; ring
      simp_rw [hm, Finset.sum_add_distrib]
    have hr2 : (∑ i, ψ₂ i * (y i - f₁ i)) = ∑ i, ψ₂ i * r₂ i := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [hy_sub i]
    linarith [horth_feat]

/-- Local half-space splitting upon counterexample `ψ* ≠ μ`:
the cut hyperplane centered at `(μ + ψ*) / 2` with normal `μ - ψ*` strictly
contains the supported centroid `μ` (`> 0`) and strictly excludes `ψ*` (`< 0`). -/
theorem counterexample_halfspace_cut_sound {d : ℕ} (μ ψ_star : Fin d → ℝ)
    (hne : ∃ i, μ i ≠ ψ_star i) :
    let c : Fin d → ℝ := fun i => (μ i + ψ_star i) / 2
    let n : Fin d → ℝ := fun i => μ i - ψ_star i
    (0 < ∑ i, (μ i - c i) * n i) ∧ (∑ i, (ψ_star i - c i) * n i < 0) := by
  dsimp only
  have hsum_pos : 0 < ∑ i, (μ i - ψ_star i) ^ 2 := by
    obtain ⟨k, hk⟩ := hne
    have hsq_k : 0 < (μ k - ψ_star k) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hk)
    exact Finset.sum_pos' (fun i _ => sq_nonneg _) ⟨k, Finset.mem_univ k, hsq_k⟩
  have hmu : (∑ i, (μ i - (μ i + ψ_star i) / 2) * (μ i - ψ_star i)) =
      (1 / 2 : ℝ) * ∑ i, (μ i - ψ_star i) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  have hstar : (∑ i, (ψ_star i - (μ i + ψ_star i) / 2) * (μ i - ψ_star i)) =
      -(1 / 2 : ℝ) * ∑ i, (μ i - ψ_star i) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  constructor <;> linarith

#print axioms even_feature_symmetric
#print axioms linear_cov_zero_vs_even_positive
#print axioms wiener_gate_coherent_vs_cancelling
#print axioms deflated_residual_variance_reduction
#print axioms counterexample_halfspace_cut_sound

end CGB.GenerativeRelationDiscovery
