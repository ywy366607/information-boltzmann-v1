import CGBAxioms.GenerativeCausalDomain.V4_StatisticalPlotDensity
import Mathlib.Probability.Kernel.Representation
import Mathlib.MeasureTheory.Integral.Lebesgue.Map

/-! Candidate V4: no need to choose a measure-preserving bijection of R and R².
Use the pinned Mathlib standard-Borel probability representation theorem,
rescale the source interval to the total mass, and exhaust sigma-finite measures.
This is a genuine sampling representation, not the Borel code from V3. -/
noncomputable section
open MeasureTheory Set
open scoped ENNReal unitInterval Classical
namespace CGB.GenerativeCausalDomain.RandomizedExpectation

private def clampUnit (r : ℝ) : I :=
  ⟨min 1 (max 0 r), le_min (by norm_num) (le_max_left _ _), min_le_left _ _⟩

private theorem clampUnit_measurable : Measurable clampUnit := by
  unfold clampUnit
  exact (measurable_const.min (measurable_const.max measurable_id)).subtype_mk

private theorem clampUnit_coe (r : I) : clampUnit r = r := by
  apply Subtype.ext
  simp [clampUnit, max_eq_right r.property.1, min_eq_right r.property.2]

private theorem map_clampUnit :
    Measure.map clampUnit ((volume : Measure ℝ).restrict (Set.Icc 0 1)) = (volume : Measure I) := by
  rw [← unitInterval.measurePreserving_coe.map_eq,
    Measure.map_map clampUnit_measurable measurable_subtype_coe]
  have he : clampUnit ∘ ((↑) : I → ℝ) = id := funext clampUnit_coe
  rw [he, Measure.map_id]

/-- Scaling the source interval gives exactly the required mass. -/
theorem map_scaled_interval (c : ℝ) (hc : 0 < c) :
    Measure.map (fun r : ℝ => c⁻¹ * r) ((volume : Measure ℝ).restrict (Set.Icc 0 c)) =
      ENNReal.ofReal c • (volume : Measure ℝ).restrict (Set.Icc 0 1) := by
  have hm : Measurable (fun r : ℝ => c⁻¹ * r) := measurable_const.mul measurable_id
  have hpre : (fun r : ℝ => c⁻¹ * r) ⁻¹' Set.Icc 0 1 = Set.Icc 0 c := by
    ext r
    change (0 ≤ c⁻¹ * r ∧ c⁻¹ * r ≤ 1) ↔ (0 ≤ r ∧ r ≤ c)
    rw [← div_eq_inv_mul, div_nonneg_iff, div_le_iff₀ hc]
    have hn : ¬ c ≤ 0 := not_le_of_gt hc
    simp [hc.le, hn]
  rw [← hpre, ← Measure.restrict_map hm measurableSet_Icc,
    Real.map_volume_mul_left (inv_ne_zero hc.ne'), inv_inv, abs_of_pos hc, Measure.restrict_smul]

/-- Every finite measure on the standard Borel plane is the pushforward of a
restricted Lebesgue seed. Zero mass uses the empty domain. This is the exact
analytic lemma used in V4, not an assumption about closure of T. -/
theorem finiteMeasure_realSeed (μ : Measure (ℝ × ℝ)) (hfin : μ Set.univ ≠ ∞) :
    ∃ (g : ℝ → ℝ × ℝ) (D : Set ℝ), Measurable g ∧ MeasurableSet D ∧
      Measure.map g ((volume : Measure ℝ).restrict D) = μ := by
  by_cases hz : μ Set.univ = 0
  · have hμ : μ = 0 := by
      ext s hs
      exact le_antisymm (by simpa [hz] using (measure_mono (μ := μ) (Set.subset_univ s))) (by simp)
    exact ⟨fun _ => (0,0), ∅, measurable_const, MeasurableSet.empty, by simp [hμ]⟩
  · let m := μ Set.univ
    let c := m.toReal
    have hm : m ≠ 0 := hz
    have hmt : m ≠ ∞ := hfin
    have hc : 0 < c := ENNReal.toReal_pos hm hmt
    have hmc : ENNReal.ofReal c = m := ENNReal.ofReal_toReal hmt
    let ν : Measure (ℝ × ℝ) := m⁻¹ • μ
    letI : IsProbabilityMeasure ν := ⟨by
      change (m⁻¹ • μ) Set.univ = 1
      rw [Measure.smul_apply]
      exact ENNReal.inv_mul_cancel hm hmt⟩
    obtain ⟨f, hf, hfmap⟩ := ν.exists_measurable_map_eq
    let scale : ℝ → ℝ := fun r => c⁻¹ * r
    let g : ℝ → ℝ × ℝ := f ∘ clampUnit ∘ scale
    have hs : Measurable scale := measurable_const.mul measurable_id
    refine ⟨g, Set.Icc 0 c, hf.comp (clampUnit_measurable.comp hs), measurableSet_Icc, ?_⟩
    calc
      Measure.map g ((volume : Measure ℝ).restrict (Set.Icc 0 c)) =
          Measure.map (f ∘ clampUnit) (Measure.map scale ((volume : Measure ℝ).restrict (Set.Icc 0 c))) := by
        rw [Measure.map_map (hf.comp clampUnit_measurable) hs]
        rfl
      _ = Measure.map (f ∘ clampUnit) (m • (volume : Measure ℝ).restrict (Set.Icc 0 1)) := by
        rw [show Measure.map scale ((volume : Measure ℝ).restrict (Set.Icc 0 c)) = _ from map_scaled_interval c hc, hmc]
      _ = m • Measure.map (f ∘ clampUnit) ((volume : Measure ℝ).restrict (Set.Icc 0 1)) :=
        Measure.map_smul m (hf.comp clampUnit_measurable).aemeasurable
      _ = m • ν := by rw [← Measure.map_map hf clampUnit_measurable, map_clampUnit, hfmap]
      _ = μ := by rw [show ν = m⁻¹ • μ from rfl, smul_smul, ENNReal.mul_inv_cancel hm hmt, one_smul]

/-- Exhaustion by finite restrictions; the integrand can be unbounded. -/
theorem lintegral_spanningSup (μ : Measure (ℝ × ℝ)) [SigmaFinite μ]
    {H : ℝ × ℝ → ℝ≥0∞} (hH : Measurable H) :
    (⨆ n : ℕ, ∫⁻ z in spanningSets μ n, H z ∂μ) = ∫⁻ z, H z ∂μ := by
  let h : ℕ → (ℝ × ℝ) → ℝ≥0∞ := fun n => (spanningSets μ n).indicator H
  have hm : Monotone h := by
    intro i j hij z
    by_cases hi : z ∈ spanningSets μ i
    · have hj := monotone_spanningSets μ hij hi
      simp [h, Set.indicator_of_mem hi, Set.indicator_of_mem hj]
    · simp [h, Set.indicator_of_notMem hi]
  have he : (fun z => ⨆ n : ℕ, h n z) = H := by
    funext z
    apply le_antisymm
    · apply iSup_le
      intro n
      by_cases hn : z ∈ spanningSets μ n <;> simp [h, hn]
    · have hn := mem_spanningSetsIndex μ z
      simpa [h, Set.indicator_of_mem hn] using le_iSup (fun n => h n z) (spanningSetsIndex μ z)
  have hh : ∀ n, Measurable (h n) := fun n => hH.indicator (measurableSet_spanningSets μ n)
  have hs := lintegral_iSup (μ := μ) hh hm
  rw [he] at hs
  rw [hs]
  congr 1
  funext n
  exact (lintegral_indicator (measurableSet_spanningSets μ n) H).symm

end CGB.GenerativeCausalDomain.RandomizedExpectation
