import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.LinearAlgebra.Matrix.PosDef

/-!
# Statistical and structural contracts for MengLi's program learner

The sample space is an arbitrary measurable space; it can represent a whole
dialogue/trajectory, not just a finite synthetic cue. The continuous lower bound
uses an explicit regular-score identity, derived externally from a specified
statistical experiment. Unbiasedness/differentiation under the integral are NOT
inferred merely from low empirical loss.

The finite-hypothesis MAP error theorem below permits arbitrary hypothesis and
outcome sets, real probabilities, nonuniform priors and any sequence likelihood.
It is applicable to locked program versions and common observed target tuples.
-/

noncomputable section
open MeasureTheory Finset Real Matrix
open scoped BigOperators

namespace CGB.GenerativeLearningStatistics

section ContinuousUnknowns
variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)

/-- Score identity of a regular unbiased scalar functional, on the ACTUAL experiment.
`err` may be one action-sensitive direction of a much larger prediction vector. -/
structure RegularScoreCertificate (err score : Ω → ℝ) : Prop where
  errorSq : Integrable (fun ω => err ω ^ 2) μ
  scoreSq : Integrable (fun ω => score ω ^ 2) μ
  cross : Integrable (fun ω => err ω * score ω) μ
  identity : (∫ ω, err ω * score ω ∂μ) = 1

/-- General score covariance bound, including biased estimators and arbitrary target functionals.
It yields a useful lower bound when the functional has nonzero score sensitivity. -/
theorem score_covariance_mse_bound (err score : Ω → ℝ)
    (he : Integrable (fun ω => err ω ^ 2) μ)
    (hs : Integrable (fun ω => score ω ^ 2) μ)
    (hes : Integrable (fun ω => err ω * score ω) μ)
    (hI : 0 < ∫ ω, score ω ^ 2 ∂μ) :
    (∫ ω, err ω * score ω ∂μ) ^ 2 ≤
      (∫ ω, score ω ^ 2 ∂μ) * (∫ ω, err ω ^ 2 ∂μ) := by
  let info := ∫ ω, score ω ^ 2 ∂μ
  let covariance := ∫ ω, err ω * score ω ∂μ
  have hp : 0 ≤ ∫ ω, info ^ 2 * err ω ^ 2 -
      (2 * info * covariance) * (err ω * score ω) + covariance ^ 2 * score ω ^ 2 ∂μ := by
    apply integral_nonneg
    intro ω
    change 0 ≤ info ^ 2 * err ω ^ 2 - 2 * info * covariance * (err ω * score ω) +
      covariance ^ 2 * score ω ^ 2
    convert sq_nonneg (info * err ω - covariance * score ω) using 1
    ring
  rw [integral_add, integral_sub, integral_const_mul, integral_const_mul, integral_const_mul] at hp
  rotate_left
  · exact he.const_mul _
  · exact hes.const_mul _
  · exact (he.const_mul _).sub (hes.const_mul _)
  · exact hs.const_mul _
  have hf : 0 ≤ info * (info * (∫ ω, err ω ^ 2 ∂μ) - covariance ^ 2) := by
    change 0 ≤ info ^ 2 * (∫ ω, err ω ^ 2 ∂μ) -
      (2 * info * covariance) * covariance + covariance ^ 2 * info at hp
    nlinarith
  have := (mul_nonneg_iff_of_pos_left hI).mp hf
  linarith

/-- Cramér–Rao core proved with genuine integrals and second moments, for arbitrary sample spaces. -/
theorem score_information_mse_bound (err score : Ω → ℝ)
    (h : RegularScoreCertificate μ err score)
    (hI : 0 < ∫ ω, score ω ^ 2 ∂μ) :
    1 ≤ (∫ ω, score ω ^ 2 ∂μ) * (∫ ω, err ω ^ 2 ∂μ) := by
  have hb := score_covariance_mse_bound μ err score h.errorSq h.scoreSq h.cross hI
  simpa [h.identity] using hb

/-- Information cannot be manufactured by extra optimizer steps on the same evidence.
`nInfo` counts verified observations / effective experiment information, not update calls. -/
theorem continuous_unknown_risk_lower_bound (err score : Ω → ℝ)
    (h : RegularScoreCertificate μ err score)
    (hI : 0 < ∫ ω, score ω ^ 2 ∂μ)
    (nInfo : ℝ) (hn : 0 < nInfo)
    (hbudget : (∫ ω, score ω ^ 2 ∂μ) ≤ nInfo) :
    1 / nInfo ≤ ∫ ω, err ω ^ 2 ∂μ := by
  have hbase := score_information_mse_bound μ err score h hI
  have hm : 0 ≤ ∫ ω, err ω ^ 2 ∂μ := integral_nonneg (fun ω => sq_nonneg _)
  apply (div_le_iff₀ hn).mpr
  nlinarith

/-- The regular-score certificate specializes to n observations with information at most n/σ².
This leaves the Gaussian/other sampling-law verification explicit rather than assuming away noise. -/
theorem sigma_sq_over_n_lower_bound (err score : Ω → ℝ)
    (h : RegularScoreCertificate μ err score)
    (hI : 0 < ∫ ω, score ω ^ 2 ∂μ)
    (n sigmaSq : ℝ) (hn : 0 < n) (hs : 0 < sigmaSq)
    (hbudget : (∫ ω, score ω ^ 2 ∂μ) ≤ n / sigmaSq) :
    sigmaSq / n ≤ ∫ ω, err ω ^ 2 ∂μ := by
  have hb := continuous_unknown_risk_lower_bound μ err score h hI
    (n / sigmaSq) (div_pos hn hs) hbudget
  simpa only [one_div_div] using hb
end ContinuousUnknowns

section StructureIdentification
variable {H Ω : Type*} [Fintype H] [Fintype Ω] [DecidableEq H]

/-- The likelihood is for ONE common target tuple in ONE coordinate/reference measure.
It may already be an entire path likelihood; iid assumptions are not built into this bound. -/
def mapErrorMass (prior : H → ℝ) (likelihood : H → Ω → ℝ) (truth : H) : ℝ :=
  ∑ ω, if ∃ h, h ≠ truth ∧ prior truth * likelihood truth ω ≤ prior h * likelihood h ω
    then likelihood truth ω else 0

/-- Prior-weighted square-root likelihood overlap. No counterfactual gain is relabelled as likelihood. -/
def competitorOverlap (prior : H → ℝ) (likelihood : H → Ω → ℝ) (truth h : H) : ℝ :=
  ∑ ω, Real.sqrt (prior h / prior truth) * Real.sqrt (likelihood truth ω * likelihood h ω)

/-- An independent experiment may have arbitrary finite length and different channels at each position.
Dialogue bytes are not declared independent by this definition; use full path likelihoods for them. -/
def independentLikelihood {T : Type*} [Fintype T] (p : T → Ω → ℝ) (path : T → Ω) : ℝ :=
  ∏ t, p t (path t)

theorem independent_likelihood_normalized {T : Type*} [Fintype T] [DecidableEq T]
    (p : T → Ω → ℝ) (hnorm : ∀ t, ∑ ω, p t ω = 1) :
    (∑ path : T → Ω, independentLikelihood p path) = 1 := by
  unfold independentLikelihood
  rw [← Fintype.prod_sum]
  simp [hnorm]

/-- Genuine product-channel Bhattacharyya factorization, over real probabilities. -/
theorem independent_overlap_factorizes {T : Type*} [Fintype T] [DecidableEq T]
    (p q : T → Ω → ℝ) (hp : ∀ t ω, 0 ≤ p t ω) (hq : ∀ t ω, 0 ≤ q t ω) :
    (∑ path : T → Ω, Real.sqrt (independentLikelihood p path * independentLikelihood q path)) =
      ∏ t, ∑ ω, Real.sqrt (p t ω * q t ω) := by
  unfold independentLikelihood
  simp_rw [← Finset.prod_mul_distrib,
    Real.sqrt_prod Finset.univ (fun t _ => mul_nonneg (hp t _) (hq t _))]
  exact (Fintype.prod_sum (fun t ω => Real.sqrt (p t ω * q t ω))).symm

theorem independent_overlap_exponential_bound {T : Type*} [Fintype T] [DecidableEq T]
    (p q : T → Ω → ℝ) (hp : ∀ t ω, 0 ≤ p t ω) (hq : ∀ t ω, 0 ≤ q t ω)
    (g cost : T → ℝ)
    (hsep : ∀ t, (∑ ω, Real.sqrt (p t ω * q t ω)) ≤ Real.exp (-g t * cost t)) :
    (∑ path : T → Ω, Real.sqrt (independentLikelihood p path * independentLikelihood q path)) ≤
      Real.exp (-(∑ t, g t * cost t)) := by
  rw [independent_overlap_factorizes p q hp hq]
  calc
    _ ≤ ∏ t, Real.exp (-g t * cost t) := Finset.prod_le_prod₀
      (fun t _ => Finset.sum_nonneg (fun ω _ => Real.sqrt_nonneg _)) (fun t _ => hsep t)
    _ = Real.exp (-(∑ t, g t * cost t)) := by
      rw [← Real.exp_sum]
      congr 1
      simp [Finset.sum_neg_distrib, neg_mul]

theorem likelihood_le_overlap_on_map_error (pt ph lt lh : ℝ)
    (hpt : 0 < pt) (hph : 0 ≤ ph) (hlt : 0 ≤ lt) (hlh : 0 ≤ lh)
    (hmap : pt * lt ≤ ph * lh) :
    lt ≤ Real.sqrt (ph / pt) * Real.sqrt (lt * lh) := by
  have hratio : lt ≤ (ph / pt) * lh := by
    rw [div_mul_eq_mul_div]
    exact (le_div_iff₀ hpt).mpr (by simpa [mul_comm] using hmap)
  have hs : lt ^ 2 ≤ (Real.sqrt (ph / pt) * Real.sqrt (lt * lh)) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (div_nonneg hph hpt.le), Real.sq_sqrt (mul_nonneg hlt hlh)]
    nlinarith [mul_le_mul_of_nonneg_left hratio hlt]
  have hp0 := mul_nonneg (Real.sqrt_nonneg (ph / pt)) (Real.sqrt_nonneg (lt * lh))
  nlinarith

/-- Multi-program MAP error is bounded by the sum of pairwise likelihood overlaps.
True normalized likelihoods give an error probability; unnormalized scores do not. -/
theorem finite_program_map_error_bound (prior : H → ℝ) (likelihood : H → Ω → ℝ)
    (truth : H) (hp : ∀ h, 0 ≤ prior h) (hpt : 0 < prior truth)
    (hl : ∀ h ω, 0 ≤ likelihood h ω) :
    mapErrorMass prior likelihood truth ≤
      ∑ h ∈ Finset.univ.erase truth, competitorOverlap prior likelihood truth h := by
  classical
  unfold mapErrorMass competitorOverlap
  rw [Finset.sum_comm]
  apply Finset.sum_le_sum
  intro ω _
  split_ifs with he
  · obtain ⟨h, hne, hmap⟩ := he
    have hone := likelihood_le_overlap_on_map_error (prior truth) (prior h)
      (likelihood truth ω) (likelihood h ω) hpt (hp h) (hl truth ω) (hl h ω) hmap
    have hmem : h ∈ (Finset.univ : Finset H).erase truth :=
      Finset.mem_erase.mpr ⟨hne, Finset.mem_univ h⟩
    have hs : Real.sqrt (prior h / prior truth) *
        Real.sqrt (likelihood truth ω * likelihood h ω) ≤
        ∑ j ∈ Finset.univ.erase truth,
          Real.sqrt (prior j / prior truth) * Real.sqrt (likelihood truth ω * likelihood j ω) :=
      Finset.single_le_sum (f := fun j => Real.sqrt (prior j / prior truth) *
        Real.sqrt (likelihood truth ω * likelihood j ω))
        (fun j _ => mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)) hmem
    exact hone.trans hs
  · exact Finset.sum_nonneg (fun h _ => mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))

/-- A verified overlap rate for every competitor turns common-data structural evidence
into an exponential error bound, with the candidate-set/prior prefactor fully visible. -/
theorem finite_program_exponential_error_bound (prior : H → ℝ)
    (likelihood : H → Ω → ℝ) (truth : H) (c : H → ℝ) (g C : ℝ)
    (hp : ∀ h, 0 ≤ prior h) (hpt : 0 < prior truth)
    (hl : ∀ h ω, 0 ≤ likelihood h ω)
    (hoverlap : ∀ h ∈ Finset.univ.erase truth,
      competitorOverlap prior likelihood truth h ≤ c h * Real.exp (-g * C)) :
    mapErrorMass prior likelihood truth ≤
      (∑ h ∈ Finset.univ.erase truth, c h) * Real.exp (-g * C) := by
  calc
    _ ≤ ∑ h ∈ Finset.univ.erase truth, competitorOverlap prior likelihood truth h :=
      finite_program_map_error_bound prior likelihood truth hp hpt hl
    _ ≤ ∑ h ∈ Finset.univ.erase truth, c h * Real.exp (-g * C) :=
      Finset.sum_le_sum hoverlap
    _ = _ := (Finset.sum_mul ..).symm
end StructureIdentification

section ContinuousTargetDensities
variable {H Ω : Type*} [Fintype H] [DecidableEq H] [MeasurableSpace Ω]

/-- Common dominating measure and normalized densities for real-valued program endpoints.
This is the direct interface for the body's Student-t latent response/decision model. -/
structure ProgramDensityExperiment (μ : Measure Ω) where
  density : H → Ω → ℝ
  nonneg : ∀ h ω, 0 ≤ density h ω
  integrable : ∀ h, Integrable (density h) μ
  normalized : ∀ h, (∫ ω, density h ω ∂μ) = 1

def mapErrorDensity (prior : H → ℝ) (likelihood : H → Ω → ℝ) (truth : H) (ω : Ω) : ℝ :=
  if ∃ h, h ≠ truth ∧ prior truth * likelihood truth ω ≤ prior h * likelihood h ω
    then likelihood truth ω else 0

omit [MeasurableSpace Ω] in
theorem map_error_density_le_overlaps (prior : H → ℝ) (likelihood : H → Ω → ℝ)
    (truth : H) (hp : ∀ h, 0 ≤ prior h) (hpt : 0 < prior truth)
    (hl : ∀ h ω, 0 ≤ likelihood h ω) (ω : Ω) :
    mapErrorDensity prior likelihood truth ω ≤
      ∑ h ∈ Finset.univ.erase truth,
        Real.sqrt (prior h / prior truth) * Real.sqrt (likelihood truth ω * likelihood h ω) := by
  classical
  unfold mapErrorDensity
  split_ifs with he
  · obtain ⟨h, hne, hmap⟩ := he
    have hone := likelihood_le_overlap_on_map_error (prior truth) (prior h)
      (likelihood truth ω) (likelihood h ω) hpt (hp h) (hl truth ω) (hl h ω) hmap
    exact hone.trans (Finset.single_le_sum
      (f := fun j => Real.sqrt (prior j / prior truth) *
        Real.sqrt (likelihood truth ω * likelihood j ω))
      (fun j _ => mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
      (Finset.mem_erase.mpr ⟨hne, Finset.mem_univ h⟩))
  · exact Finset.sum_nonneg (fun h _ => mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))

/-- Multi-program probability-of-error bound for continuous targets, using actual normalized
densities on a common measure. A sampled density value is not itself an error probability. -/
theorem density_program_map_error_bound (μ : Measure Ω) (experiment : ProgramDensityExperiment (H := H) μ)
    (prior : H → ℝ) (truth : H) (hp : ∀ h, 0 ≤ prior h) (hpt : 0 < prior truth)
    (herr : Integrable (mapErrorDensity prior experiment.density truth) μ)
    (hoverlap : ∀ h ∈ Finset.univ.erase truth,
      Integrable (fun ω => Real.sqrt (experiment.density truth ω * experiment.density h ω)) μ) :
    (∫ ω, mapErrorDensity prior experiment.density truth ω ∂μ) ≤
      ∑ h ∈ Finset.univ.erase truth, Real.sqrt (prior h / prior truth) *
        (∫ ω, Real.sqrt (experiment.density truth ω * experiment.density h ω) ∂μ) := by
  have hsum : Integrable (fun ω => ∑ h ∈ Finset.univ.erase truth,
      Real.sqrt (prior h / prior truth) *
        Real.sqrt (experiment.density truth ω * experiment.density h ω)) μ :=
    integrable_finsetSum _ (fun h hh => (hoverlap h hh).const_mul _)
  have hb := integral_mono herr hsum
    (fun ω => map_error_density_le_overlaps prior experiment.density truth hp hpt experiment.nonneg ω)
  rw [integral_finsetSum _ (fun h hh => (hoverlap h hh).const_mul _)] at hb
  simpa only [integral_const_mul] using hb

theorem density_program_exponential_error_bound (μ : Measure Ω)
    (experiment : ProgramDensityExperiment (H := H) μ) (prior : H → ℝ) (truth : H)
    (hp : ∀ h, 0 ≤ prior h) (hpt : 0 < prior truth)
    (herr : Integrable (mapErrorDensity prior experiment.density truth) μ)
    (hint : ∀ h ∈ Finset.univ.erase truth,
      Integrable (fun ω => Real.sqrt (experiment.density truth ω * experiment.density h ω)) μ)
    (coefficient : H → ℝ) (g C : ℝ)
    (hsep : ∀ h ∈ Finset.univ.erase truth,
      (∫ ω, Real.sqrt (experiment.density truth ω * experiment.density h ω) ∂μ) ≤
        coefficient h * Real.exp (-g * C)) :
    (∫ ω, mapErrorDensity prior experiment.density truth ω ∂μ) ≤
      (∑ h ∈ Finset.univ.erase truth, Real.sqrt (prior h / prior truth) * coefficient h) *
        Real.exp (-g * C) := by
  calc
    _ ≤ ∑ h ∈ Finset.univ.erase truth, Real.sqrt (prior h / prior truth) *
        (∫ ω, Real.sqrt (experiment.density truth ω * experiment.density h ω) ∂μ) :=
      density_program_map_error_bound μ experiment prior truth hp hpt herr hint
    _ ≤ ∑ h ∈ Finset.univ.erase truth,
        (Real.sqrt (prior h / prior truth) * coefficient h) * Real.exp (-g * C) := by
      apply Finset.sum_le_sum
      intro h hh
      simpa [mul_assoc] using mul_le_mul_of_nonneg_left (hsep h hh) (Real.sqrt_nonneg _)
    _ = _ := (Finset.sum_mul ..).symm
end ContinuousTargetDensities

section RiskAndRepresentation
variable {I : Type*} [Fintype I]

def vectorSq (x : I → ℝ) : ℝ := ∑ i, x i ^ 2

/-- Same code / same prediction for incompatible targets has an unavoidable full-vector error floor.
No scalar toy replacement: I may be the complete target/action-contrast coordinate set. -/
theorem merged_targets_error_floor (p y₁ y₂ : I → ℝ) :
    vectorSq (y₁ - y₂) / 4 ≤
      (vectorSq (p - y₁) + vectorSq (p - y₂)) / 2 := by
  have h : ∀ i, (y₁ i - y₂ i) ^ 2 ≤
      2 * ((p i - y₁ i) ^ 2 + (p i - y₂ i) ^ 2) := by
    intro i
    nlinarith [sq_nonneg (2 * p i - y₁ i - y₂ i)]
  have hs := Finset.sum_le_sum (fun i (_ : i ∈ (Finset.univ : Finset I)) => h i)
  simp only [← Finset.mul_sum, Finset.sum_add_distrib] at hs
  simp only [vectorSq, Pi.sub_apply]
  linarith

/-- Functional target separation is necessary for an adequate shared code. -/
theorem target_collision_forbids_small_risk (p y₁ y₂ : I → ℝ) (eps : ℝ)
    (hsep : 4 * eps < vectorSq (y₁ - y₂)) :
    eps < (vectorSq (p - y₁) + vectorSq (p - y₂)) / 2 := by
  have h := merged_targets_error_floor p y₁ y₂
  linarith

/-- Two worlds with identical accessible evidence give the same predicted distribution;
the preceding floor applies to their distinct target means. This exposes the premise required
by a source/role merge and prevents a fake gap obtained by deleting target directions. -/
theorem representation_collision_risk {History Code : Type*} (encode : History → Code)
    (readout : Code → I → ℝ) (a b : History)
    (he : encode a = encode b) (y₁ y₂ : I → ℝ) :
    vectorSq (y₁ - y₂) / 4 ≤
      (vectorSq (readout (encode a) - y₁) + vectorSq (readout (encode b) - y₂)) / 2 := by
  rw [← he]
  exact merged_targets_error_floor _ y₁ y₂
end RiskAndRepresentation

section CombinedRisk
variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)

/-- Both sides of the error budget are explicit. Structural identification cannot silently
erase within-program continuous estimation error, approximation error, or maintenance cost. -/
theorem structural_continuous_risk_bound (loss residual bad : Ω → ℝ) (L : ℝ)
    (hloss : Integrable loss μ) (hres : Integrable residual μ) (hbad : Integrable bad μ)
    (hpoint : ∀ ω, loss ω ≤ residual ω + L * bad ω) :
    (∫ ω, loss ω ∂μ) ≤ (∫ ω, residual ω ∂μ) + L * (∫ ω, bad ω ∂μ) := by
  have h := integral_mono hloss (hres.add (hbad.const_mul L)) hpoint
  simpa [integral_add hres (hbad.const_mul L), integral_const_mul] using h

/-- Reusable endpoint certificate: same target risk, real data exposure, true resource cost. -/
theorem combined_resource_risk_bound (risk approximation continuous structural prefactor
    g C lossBound : ℝ)
    (hdecomp : risk ≤ approximation + continuous + lossBound * structural)
    (hL : 0 ≤ lossBound) (hstruct : structural ≤ prefactor * Real.exp (-g * C)) :
    risk ≤ approximation + continuous + lossBound * prefactor * Real.exp (-g * C) := by
  nlinarith [mul_le_mul_of_nonneg_left hstruct hL]
end CombinedRisk

end CGB.GenerativeLearningStatistics
