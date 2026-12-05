import reviews.FivePhaseViabilityClosure
import reviews.SubPowerLawClosure

noncomputable section
open scoped BigOperators
namespace CGB.MetalWaterInstantiation

open CGB.FivePhaseViabilityClosure
open CGB.SubPowerLawClosure

/-- Scale-neutral pooled-precision Mahalanobis hyperplane margin between
shared inheritance mode `μs` and local specialization mode `μl`. -/
def mahalMargin {D : ℕ} (w μs μl y : Fin D → ℝ) : ℝ :=
  ∑ d : Fin D, w d * (μs d - μl d) * (y d - (μs d + μl d) / 2)

/-- 1. The pooled-precision hyperplane strictly separates `μs` (positive) from
`μl` (negative) whenever `μs ≠ μl`, and vanishes identically when `μs = μl`,
independent of posterior variance asymmetry between shared and local modes. -/
theorem mahal_separator_strict_orientation {D : ℕ}
    (w μs μl : Fin D → ℝ) (hw : ∀ d, 0 < w d) :
    mahalMargin w μs μl μs = (∑ d : Fin D, w d * (μs d - μl d) ^ 2) / 2 ∧
    mahalMargin w μs μl μl = -(∑ d : Fin D, w d * (μs d - μl d) ^ 2) / 2 ∧
    ((∃ d, μs d ≠ μl d) → 0 < mahalMargin w μs μl μs ∧ mahalMargin w μs μl μl < 0) ∧
    ((∀ d, μs d = μl d) → ∀ y, mahalMargin w μs μl y = 0) := by
  have hAtS : mahalMargin w μs μl μs = (∑ d : Fin D, w d * (μs d - μl d) ^ 2) / 2 := by
    unfold mahalMargin
    have hpt : ∀ d : Fin D,
        w d * (μs d - μl d) * (μs d - (μs d + μl d) / 2) =
          (w d * (μs d - μl d) ^ 2) * (1 / 2 : ℝ) := by
      intro d; ring
    simp_rw [hpt, ← Finset.sum_mul]
    ring
  have hAtL : mahalMargin w μs μl μl = -(∑ d : Fin D, w d * (μs d - μl d) ^ 2) / 2 := by
    unfold mahalMargin
    have hpt : ∀ d : Fin D,
        w d * (μs d - μl d) * (μl d - (μs d + μl d) / 2) =
          (w d * (μs d - μl d) ^ 2) * (-1 / 2 : ℝ) := by
      intro d; ring
    simp_rw [hpt, ← Finset.sum_mul]
    ring
  refine ⟨hAtS, hAtL, ?_, ?_⟩
  · rintro ⟨d0, hd0⟩
    have hnonneg : ∀ d ∈ (Finset.univ : Finset (Fin D)), 0 ≤ w d * (μs d - μl d) ^ 2 := by
      intro d _
      exact mul_nonneg (hw d).le (sq_nonneg _)
    have hpos_term : 0 < w d0 * (μs d0 - μl d0) ^ 2 :=
      mul_pos (hw d0) (sq_pos_of_ne_zero (sub_ne_zero.mpr hd0))
    have hle : w d0 * (μs d0 - μl d0) ^ 2 ≤ ∑ d : Fin D, w d * (μs d - μl d) ^ 2 :=
      Finset.single_le_sum hnonneg (Finset.mem_univ d0)
    have hsum_pos : 0 < ∑ d : Fin D, w d * (μs d - μl d) ^ 2 := lt_of_lt_of_le hpos_term hle
    rw [hAtS, hAtL]
    constructor <;> linarith
  · intro heq y
    unfold mahalMargin
    apply Finset.sum_eq_zero
    intro d _
    simp [heq d]

/-- 2. Symmetric half-space likelihood masses `p_l < 1/2 < p_s` make Bayes
log-likelihood ratio updates strictly sign-consistent: shared evidence increases
inheritance log-odds while local counterevidence decreases it. -/
theorem bayes_odds_sign_consistent (p_s p_l : ℝ)
    (hpl_pos : 0 < p_l) (hpl_lt : p_l < 1 / 2) (hps_gt : 1 / 2 < p_s) (hps_lt : p_s < 1) :
    0 < Real.log (p_s / p_l) ∧ Real.log ((1 - p_s) / (1 - p_l)) < 0 := by
  constructor
  · apply Real.log_pos
    rw [one_lt_div hpl_pos]
    linarith
  · apply Real.log_neg
    · exact div_pos (by linarith) (by linarith)
    · rw [div_lt_one (by linarith)]
      linarith

/-- Quadratic negative-distance score matrix with common diagonal precision `w`
and bilinear cross term. -/
def quadScore {K D : ℕ} (w : Fin D → ℝ) (μ y : Fin K → Fin D → ℝ) (i j : Fin K) : ℝ :=
  -(∑ d : Fin D, w d * (y j d - μ i d) ^ 2) / 2

def bilinearScore {K D : ℕ} (w : Fin D → ℝ) (μ y : Fin K → Fin D → ℝ) (i j : Fin K) : ℝ :=
  ∑ d : Fin D, w d * μ i d * y j d

/-- 3. Under a common cross-row precision `w`, all target marginal quadratic
energy `-(1/2) ∑ w_d y_{j,d}^2` (and predictor energy `-(1/2) ∑ w_d μ_{i,d}^2`)
cancels identically inside row differences of column-centered scores. -/
theorem common_scale_cancels_marginal_quadratic {K D : ℕ} (hK : (K : ℝ) ≠ 0)
    (w : Fin D → ℝ) (μ y : Fin K → Fin D → ℝ) (i j j' : Fin K) :
    colCentered (quadScore w μ y) i j - colCentered (quadScore w μ y) i j' =
      colCentered (bilinearScore w μ y) i j - colCentered (bilinearScore w μ y) i j' := by
  let a : Fin K → ℝ := fun r => -(∑ d : Fin D, w d * μ r d ^ 2) / 2
  let b : Fin K → ℝ := fun c => -(∑ d : Fin D, w d * y c d ^ 2) / 2
  have hfun : quadScore w μ y = fun r c => bilinearScore w μ y r c + a r + b c := by
    funext r c
    unfold quadScore bilinearScore
    dsimp only [a, b]
    have hexp : ∀ d : Fin D,
        w d * (y c d - μ r d) ^ 2 =
          w d * y c d ^ 2 + w d * μ r d ^ 2 - 2 * (w d * μ r d * y c d) := by
      intro d; ring
    simp_rw [hexp, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    ring
  rw [hfun]
  exact marginal_centered_invariant_row_and_col hK (bilinearScore w μ y) a b i j j'

/-- Tempered conditional empirical mutual information at inverse temperature `β`
on a `K × K` centered score matrix `C`. -/
def temperedInfo {K : ℕ} (C : Fin K → Fin K → ℝ) (β : ℝ) : ℝ :=
  (∑ i : Fin K, (β * C i i - Real.log ((∑ j : Fin K, Real.exp (β * C i j)) / (K : ℝ)))) / (K : ℝ)

/-- 4. Tempered mutual information vanishes at `β = 0` and for zero centered scores,
and never exceeds `log K` for any temperature `β`. -/
theorem tempered_information_zero_and_upper_bound {K : ℕ} (hK : 0 < K)
    (C : Fin K → Fin K → ℝ) :
    temperedInfo C 0 = 0 ∧
    ((∀ i j, C i j = 0) → ∀ β, temperedInfo C β = 0) ∧
    (∀ β, temperedInfo C β ≤ Real.log (K : ℝ)) := by
  have hKr : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hK
  have hKne : (K : ℝ) ≠ 0 := hKr.ne'
  refine ⟨?_, ?_, ?_⟩
  · unfold temperedInfo
    simp [div_self hKne]
  · intro hzero β
    unfold temperedInfo
    simp [hzero, div_self hKne]
  · intro β
    unfold temperedInfo
    have hrow : ∀ i : Fin K,
        β * C i i - Real.log ((∑ j : Fin K, Real.exp (β * C i j)) / (K : ℝ)) ≤ Real.log (K : ℝ) := by
      intro i
      have hnonneg : ∀ j ∈ (Finset.univ : Finset (Fin K)), 0 ≤ Real.exp (β * C i j) :=
        fun j _ => (Real.exp_pos _).le
      have hle : Real.exp (β * C i i) ≤ ∑ j : Fin K, Real.exp (β * C i j) :=
        Finset.single_le_sum hnonneg (Finset.mem_univ i)
      have hsum_pos : 0 < ∑ j : Fin K, Real.exp (β * C i j) :=
        lt_of_lt_of_le (Real.exp_pos _) hle
      have hlog : β * C i i ≤ Real.log (∑ j : Fin K, Real.exp (β * C i j)) := by
        simpa [Real.log_exp] using Real.log_le_log (Real.exp_pos _) hle
      rw [Real.log_div hsum_pos.ne' hKne]
      linarith
    have hsum_le : ∑ i : Fin K,
        (β * C i i - Real.log ((∑ j : Fin K, Real.exp (β * C i j)) / (K : ℝ))) ≤
          (K : ℝ) * Real.log (K : ℝ) := by
      calc
        ∑ i : Fin K, (β * C i i - Real.log ((∑ j : Fin K, Real.exp (β * C i j)) / (K : ℝ)))
            ≤ ∑ _i : Fin K, Real.log (K : ℝ) := Finset.sum_le_sum (fun i _ => hrow i)
        _ = (K : ℝ) * Real.log (K : ℝ) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact (div_le_iff₀ hKr).mpr (by simpa [mul_comm] using hsum_le)

/-- 5. Linear/Jensen upper bound via `1 + x ≤ exp x`: `temperedInfo C β` is bounded
above by `β * (diagMean - totalMean)`. Whenever diagonal scores do not exceed the
matrix mean, `temperedInfo C β ≤ 0` for all `β ≥ 0` (strictly zero false-positive). -/
theorem tempered_information_jensen_zero_false_positive {K : ℕ} (hK : 0 < K)
    (C : Fin K → Fin K → ℝ) (β : ℝ) :
    temperedInfo C β ≤
      β * ((∑ i : Fin K, C i i) / (K : ℝ) -
        (∑ i : Fin K, ∑ j : Fin K, C i j) / ((K : ℝ) * (K : ℝ))) := by
  have hKr : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hK
  have hKne : (K : ℝ) ≠ 0 := hKr.ne'
  have hrow : ∀ i : Fin K,
      β * C i i - Real.log ((∑ j : Fin K, Real.exp (β * C i j)) / (K : ℝ)) ≤
        β * (C i i - (∑ j : Fin K, C i j) / (K : ℝ)) := by
    intro i
    let m : ℝ := (∑ j : Fin K, C i j) / (K : ℝ)
    have hlin : ∀ j : Fin K, β * (C i j - m) + 1 ≤ Real.exp (β * (C i j - m)) :=
      fun j => Real.add_one_le_exp (β * (C i j - m))
    have hsum1 : ∑ j : Fin K, (β * (C i j - m) + 1) = (K : ℝ) := by
      simp_rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, mul_one, ← Finset.mul_sum, Finset.sum_sub_distrib]
      have hm : ∑ j : Fin K, C i j - ∑ _j : Fin K, m = 0 := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        dsimp only [m]
        field_simp [hKne]
        ring
      rw [hm, mul_zero, zero_add]
    have hsum_exp : ∑ j : Fin K, Real.exp (β * (C i j - m)) =
        Real.exp (-(β * m)) * ∑ j : Fin K, Real.exp (β * C i j) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      have hexp_eq : β * (C i j - m) = -(β * m) + β * C i j := by ring
      rw [hexp_eq, Real.exp_add]
    have hle_sum : (K : ℝ) ≤ ∑ j : Fin K, Real.exp (β * (C i j - m)) := by
      calc
        (K : ℝ) = ∑ j : Fin K, (β * (C i j - m) + 1) := hsum1.symm
        _ ≤ ∑ j : Fin K, Real.exp (β * (C i j - m)) :=
          Finset.sum_le_sum (fun j _ => hlin j)
    rw [hsum_exp] at hle_sum
    have hmul : (K : ℝ) * Real.exp (β * m) ≤ ∑ j : Fin K, Real.exp (β * C i j) := by
      have hpos := Real.exp_pos (β * m)
      have h := mul_le_mul_of_nonneg_right hle_sum hpos.le
      calc
        (K : ℝ) * Real.exp (β * m)
            ≤ (Real.exp (-(β * m)) * ∑ j : Fin K, Real.exp (β * C i j)) * Real.exp (β * m) := h
        _ = (Real.exp (-(β * m)) * Real.exp (β * m)) * ∑ j : Fin K, Real.exp (β * C i j) := by ring
        _ = ∑ j : Fin K, Real.exp (β * C i j) := by
          rw [← Real.exp_add, neg_add_cancel, Real.exp_zero, one_mul]
    have hexp_avg : Real.exp (β * m) ≤ (∑ j : Fin K, Real.exp (β * C i j)) / (K : ℝ) :=
      (le_div_iff₀ hKr).mpr (by simpa [mul_comm] using hmul)
    have hlog_avg : β * m ≤ Real.log ((∑ j : Fin K, Real.exp (β * C i j)) / (K : ℝ)) := by
      simpa [Real.log_exp] using Real.log_le_log (Real.exp_pos _) hexp_avg
    have hdiff : β * C i i - Real.log ((∑ j : Fin K, Real.exp (β * C i j)) / (K : ℝ)) ≤
        β * (C i i - m) := by
      linarith
    exact hdiff
  unfold temperedInfo
  have hsum_le : ∑ i : Fin K,
      (β * C i i - Real.log ((∑ j : Fin K, Real.exp (β * C i j)) / (K : ℝ))) ≤
        ∑ i : Fin K, β * (C i i - (∑ j : Fin K, C i j) / (K : ℝ)) :=
    Finset.sum_le_sum (fun i _ => hrow i)
  have hsum_div_K : ∑ i : Fin K, (∑ j : Fin K, C i j) / (K : ℝ) =
      (∑ i : Fin K, ∑ j : Fin K, C i j) / (K : ℝ) := by
    simp_rw [div_eq_mul_inv, ← Finset.sum_mul]
  have hrhs : (∑ i : Fin K, β * (C i i - (∑ j : Fin K, C i j) / (K : ℝ))) / (K : ℝ) =
      β * ((∑ i : Fin K, C i i) / (K : ℝ) -
        (∑ i : Fin K, ∑ j : Fin K, C i j) / ((K : ℝ) * (K : ℝ))) := by
    rw [← Finset.mul_sum, Finset.sum_sub_distrib, hsum_div_K]
    field_simp [hKne]
  calc
    (∑ i : Fin K, (β * C i i - Real.log ((∑ j : Fin K, Real.exp (β * C i j)) / (K : ℝ)))) / (K : ℝ)
        ≤ (∑ i : Fin K, β * (C i i - (∑ j : Fin K, C i j) / (K : ℝ))) / (K : ℝ) :=
      div_le_div_of_nonneg_right hsum_le hKr.le
    _ = β * ((∑ i : Fin K, C i i) / (K : ℝ) -
          (∑ i : Fin K, ∑ j : Fin K, C i j) / ((K : ℝ) * (K : ℝ))) := hrhs

/-- 6. Empirical five-phase instantiation with Stage 5 calm-read availability
`r_min = 4 / 5 ≤ 116 / (116 + 27)` and positive calibrated lookahead rate `κ_cal > 0`:
gives strict rate amplification `((κ_base + κ_cal) * (4 / 5 : ℝ)) > κ_base * (4 / 5 : ℝ)`
and the concrete stretched-exponential upper bound via `full_five_phase_sub_power_law_escape`. -/
theorem empirical_five_phase_instantiation
    (risk residual initial κ_base κ_cal C A exponent : ℝ)
    (r g w Δ : ℕ → ℝ) (n : ℕ)
    (hi : 0 ≤ initial) (hcal_pos : 0 < κ_cal)
    (hr : ∀ j < n, (4 / 5 : ℝ) ≤ r j)
    (hg : ∀ j < n, 0 ≤ g j)
    (hw : ∀ j < n, 0 ≤ w j) (hΔ : ∀ j < n, 0 ≤ Δ j)
    (hupper : ∀ j < n, r j * (g j + w j * Δ j) ≤ 1)
    (hread : risk - residual ≤
      initial * (∏ j ∈ Finset.range n, (1 - r j * (g j + w j * Δ j))))
    (hbase : κ_base * (C / A) ^ exponent ≤ ∑ j ∈ Finset.range n, g j)
    (hcal : κ_cal * (C / A) ^ exponent ≤ ∑ j ∈ Finset.range n, w j * Δ j) :
    ((κ_base + κ_cal) * (4 / 5 : ℝ)) > κ_base * (4 / 5 : ℝ) ∧
    (risk ≤ initial * Real.exp (-((κ_base + κ_cal) * (4 / 5 : ℝ)) * (C / A) ^ exponent) + residual) := by
  constructor
  · linarith
  · exact full_five_phase_sub_power_law_escape
      risk residual initial κ_base κ_cal (4 / 5 : ℝ) C A exponent
      r g w Δ n hi (by norm_num) hr hg hw hΔ hupper hread hbase hcal

#print axioms mahal_separator_strict_orientation
#print axioms bayes_odds_sign_consistent
#print axioms common_scale_cancels_marginal_quadratic
#print axioms tempered_information_zero_and_upper_bound
#print axioms tempered_information_jensen_zero_false_positive
#print axioms empirical_five_phase_instantiation

end CGB.MetalWaterInstantiation
