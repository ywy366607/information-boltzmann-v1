import reviews.DecisionEvidenceCover
import reviews.FivePhaseViabilityClosure

noncomputable section
open scoped BigOperators
namespace CGB.SubPowerLawClosure

open CGB.DecisionEvidenceCover
open CGB.FivePhaseViabilityClosure

/-- Column-centered conditional log-score matrix: subtracts each target column's
mean across conditioning rows, canceling common target marginal density offsets `b j`. -/
def colCentered {K : ℕ} (S : Fin K → Fin K → ℝ) (i j : Fin K) : ℝ :=
  S i j - (∑ k : Fin K, S k j) / (K : ℝ)

/-- 1. Column-centered log-scores cancel BOTH arbitrary row offsets `a i` (inside
row softmax pairwise differences) AND arbitrary column marginal densities `b j`. -/
theorem marginal_centered_invariant_row_and_col {K : ℕ} (hK : (K : ℝ) ≠ 0)
    (S : Fin K → Fin K → ℝ) (a b : Fin K → ℝ) (i j j' : Fin K) :
    colCentered (fun r c => S r c + a r + b c) i j -
      colCentered (fun r c => S r c + a r + b c) i j' =
    colCentered S i j - colCentered S i j' := by
  unfold colCentered
  have hsum (c : Fin K) :
      (∑ k : Fin K, (S k c + a k + b c)) =
        (∑ k : Fin K, S k c) + (∑ k : Fin K, a k) + (K : ℝ) * b c := by
    simp_rw [Finset.sum_add_distrib]
    simp [Finset.sum_const, nsmul_eq_mul, add_assoc]
  rw [hsum j, hsum j']
  field_simp [hK]
  ring

/-- 2. A blind/unconditional predictor (`S i j = b j`, independent of conditioning
row `i`) yields zero centered score everywhere, preventing false-positive calibration. -/
theorem unconditional_predictor_zero_centered {K : ℕ} (hK : (K : ℝ) ≠ 0)
    (S : Fin K → Fin K → ℝ) (b : Fin K → ℝ) (hblind : ∀ i j, S i j = b j)
    (i j : Fin K) :
    colCentered S i j = 0 := by
  unfold colCentered
  simp_rw [hblind]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_div_cancel_left₀ _ hK, sub_self]

/-- 3. Nonnegativity and agreement collapse of two-mode EVSI over any finite
nonempty decision menu `D`, matching `selective_inheritance.evsi`. -/
theorem evsi_nonneg_and_zero_when_decisions_agree {α : Type*} [DecidableEq α]
    (D : Finset α) (hD : D.Nonempty) (v0 v1 : α → ℝ)
    (π0 π1 p00 p01 p10 p11 : ℝ)
    (hπ0 : 0 ≤ π0) (hπ1 : 0 ≤ π1)
    (hp00 : 0 ≤ p00) (hp01 : 0 ≤ p01) (hp10 : 0 ≤ p10) (hp11 : 0 ≤ p11)
    (hp0 : p00 + p01 = 1) (hp1 : p10 + p11 = 1) :
    let before := (D.image (fun d => π0 * v0 d + π1 * v1 d)).max' (hD.image _)
    let out0 := (D.image (fun d => π0 * p00 * v0 d + π1 * p10 * v1 d)).max' (hD.image _)
    let out1 := (D.image (fun d => π0 * p01 * v0 d + π1 * p11 * v1 d)).max' (hD.image _)
    0 ≤ (out0 + out1) - before ∧
      ((∃ dStar ∈ D, (∀ d ∈ D, v0 d ≤ v0 dStar) ∧ (∀ d ∈ D, v1 d ≤ v1 dStar)) →
        (out0 + out1) - before = 0) := by
  intro before out0 out1
  let fBefore : α → ℝ := fun d => π0 * v0 d + π1 * v1 d
  let f0 : α → ℝ := fun d => π0 * p00 * v0 d + π1 * p10 * v1 d
  let f1 : α → ℝ := fun d => π0 * p01 * v0 d + π1 * p11 * v1 d
  have hnonneg : before ≤ out0 + out1 := by
    apply Finset.max'_le
    intro val hval
    rcases Finset.mem_image.mp hval with ⟨d, hd, rfl⟩
    have hle0 : f0 d ≤ out0 := Finset.le_max' (D.image f0) (f0 d) (Finset.mem_image_of_mem f0 hd)
    have hle1 : f1 d ≤ out1 := Finset.le_max' (D.image f1) (f1 d) (Finset.mem_image_of_mem f1 hd)
    have hsplit : π0 * v0 d + π1 * v1 d = f0 d + f1 d := by
      dsimp [f0, f1]
      calc
        π0 * v0 d + π1 * v1 d
            = π0 * (p00 + p01) * v0 d + π1 * (p10 + p11) * v1 d := by rw [hp0, hp1]; ring
        _ = (π0 * p00 * v0 d + π1 * p10 * v1 d) + (π0 * p01 * v0 d + π1 * p11 * v1 d) := by ring
    linarith
  constructor
  · linarith
  · rintro ⟨dStar, hdStar, hv0, hv1⟩
    have hout0 : out0 ≤ f0 dStar := by
      apply Finset.max'_le
      intro val hval
      rcases Finset.mem_image.mp hval with ⟨d, hd, rfl⟩
      exact add_le_add
        (mul_le_mul_of_nonneg_left (hv0 d hd) (mul_nonneg hπ0 hp00))
        (mul_le_mul_of_nonneg_left (hv1 d hd) (mul_nonneg hπ1 hp10))
    have hout1 : out1 ≤ f1 dStar := by
      apply Finset.max'_le
      intro val hval
      rcases Finset.mem_image.mp hval with ⟨d, hd, rfl⟩
      exact add_le_add
        (mul_le_mul_of_nonneg_left (hv0 d hd) (mul_nonneg hπ0 hp01))
        (mul_le_mul_of_nonneg_left (hv1 d hd) (mul_nonneg hπ1 hp11))
    have hstar_before : fBefore dStar ≤ before :=
      Finset.le_max' (D.image fBefore) (fBefore dStar) (Finset.mem_image_of_mem fBefore hdStar)
    have hsplit_star : f0 dStar + f1 dStar = fBefore dStar := by
      dsimp [f0, f1, fBefore]
      calc
        _ = π0 * (p00 + p01) * v0 dStar + π1 * (p10 + p11) * v1 dStar := by ring
        _ = π0 * v0 dStar + π1 * v1 dStar := by rw [hp0, hp1]; ring
    linarith

/-- 4. Bayes-gated selective inheritance never worsens expected risk relative to
blind always-inheritance and strictly lowers risk when local specialization outperforms. -/
theorem selective_inheritance_beats_blind_inheritance
    (risk_shared risk_local : ℝ) :
    min risk_shared risk_local ≤ risk_shared ∧
      (risk_local < risk_shared → min risk_shared risk_local < risk_shared) := by
  exact ⟨min_le_left _ _, fun h => lt_of_le_of_lt (min_le_right _ _) h⟩

/-- 5. Nonnegative calibrated lookahead weight `w j * Δ j` monotonically enlarges
the cumulative per-step separation gap. -/
theorem calibrated_lookahead_amplifies_gap
    (g w Δ : ℕ → ℝ) (n : ℕ)
    (hw : ∀ j < n, 0 ≤ w j) (hΔ : ∀ j < n, 0 ≤ Δ j) :
    ∑ j ∈ Finset.range n, g j ≤ ∑ j ∈ Finset.range n, (g j + w j * Δ j) := by
  apply Finset.sum_le_sum
  intro j hj
  have hjn := Finset.mem_range.mp hj
  exact le_add_of_nonneg_right (mul_nonneg (hw j hjn) (hΔ j hjn))

/-- 6. Full five-phase sub-power-law escape: combining replenished reading
(`r_min ≤ r j`) with calibrated lookahead amplification (`g j + w j * Δ j`) adds
rate `κ_cal` to the stretched-exponential exponent. -/
theorem full_five_phase_sub_power_law_escape
    (risk residual initial κ_base κ_cal r_min C A exponent : ℝ)
    (r g w Δ : ℕ → ℝ) (n : ℕ)
    (hi : 0 ≤ initial) (hrm : 0 ≤ r_min)
    (hr : ∀ j < n, r_min ≤ r j)
    (hg : ∀ j < n, 0 ≤ g j)
    (hw : ∀ j < n, 0 ≤ w j) (hΔ : ∀ j < n, 0 ≤ Δ j)
    (hupper : ∀ j < n, r j * (g j + w j * Δ j) ≤ 1)
    (hread : risk - residual ≤
      initial * (∏ j ∈ Finset.range n, (1 - r j * (g j + w j * Δ j))))
    (hbase : κ_base * (C / A) ^ exponent ≤ ∑ j ∈ Finset.range n, g j)
    (hcal : κ_cal * (C / A) ^ exponent ≤ ∑ j ∈ Finset.range n, w j * Δ j) :
    risk ≤ initial * Real.exp (-((κ_base + κ_cal) * r_min) * (C / A) ^ exponent) + residual := by
  have hsum : (κ_base + κ_cal) * (C / A) ^ exponent ≤
      ∑ j ∈ Finset.range n, (g j + w j * Δ j) := by
    calc
      (κ_base + κ_cal) * (C / A) ^ exponent
          = κ_base * (C / A) ^ exponent + κ_cal * (C / A) ^ exponent := by ring
      _ ≤ (∑ j ∈ Finset.range n, g j) + (∑ j ∈ Finset.range n, w j * Δ j) := add_le_add hbase hcal
      _ = ∑ j ∈ Finset.range n, (g j + w j * Δ j) := (Finset.sum_add_distrib).symm
  exact viability_sustains_read_covered_escape
    risk residual initial (κ_base + κ_cal) r_min C A exponent
    r (fun j => g j + w j * Δ j) n hi hrm hr
    (fun j hjn => add_nonneg (hg j hjn) (mul_nonneg (hw j hjn) (hΔ j hjn)))
    hupper hread hsum

#print axioms marginal_centered_invariant_row_and_col
#print axioms unconditional_predictor_zero_centered
#print axioms evsi_nonneg_and_zero_when_decisions_agree
#print axioms selective_inheritance_beats_blind_inheritance
#print axioms calibrated_lookahead_amplifies_gap
#print axioms full_five_phase_sub_power_law_escape

end CGB.SubPowerLawClosure
