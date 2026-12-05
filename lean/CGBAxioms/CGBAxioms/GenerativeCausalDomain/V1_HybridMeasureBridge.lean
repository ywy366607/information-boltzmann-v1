import CGBAxioms.GenerativeCausalDomain.Core
import CGBAxioms.GenerativeCausalDomain.BlockA_CausalWiring
import Mathlib.MeasureTheory.Constructions.BorelSpace.Basic
import Mathlib.MeasureTheory.Measure.Dirac.Basic
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import Mathlib.Probability.Kernel.Defs

/-!
# V1 Bridge 1: Discrete–Continuous Coproducts & Measure-Theoretic Kernels (`T1`, `T4`)

Provides:
* `HybridSpace 𝒢 Θ := Sigma Θ`, unifying discrete causal structure families `𝒢` and
  continuous parameter spaces `Θ G` inside one measurable space without forcing
  cross-branch smoothness;
* Faithful embedding of `Core.lean` finite exogenous distributions (`NoiseDist.toMeasure`)
  and structural processes (`CausalProcess.toKernel`) into Mathlib's
  `MeasureTheory.Measure` and `ProbabilityTheory.Kernel` (`IsMarkovKernel`), proving exact
  agreement on singleton masses and independent sequential kernel composition.
-/

noncomputable section
open scoped BigOperators ENNReal MeasureTheory

namespace CGB.GenerativeCausalDomain

/-- Coproduct space `∐ G : 𝒢, Θ G` unifying discrete structures `𝒢` and parameters `Θ G`. -/
abbrev HybridSpace (𝒢 : Type*) (Θ : 𝒢 → Type*) : Type _ := Sigma Θ

/-- Injects a branch `(G, θ)` into the hybrid discrete–continuous space. -/
def injectBranch {𝒢 : Type*} {Θ : 𝒢 → Type*} (G : 𝒢) (θ : Θ G) : HybridSpace 𝒢 Θ :=
  ⟨G, θ⟩

/-- Each branch injection `Θ G → ∐ G', Θ G'` is measurable. -/
theorem measurable_injectBranch {𝒢 : Type*} {Θ : 𝒢 → Type*}
    [∀ G, MeasurableSpace (Θ G)] (G : 𝒢) :
    Measurable (injectBranch (Θ := Θ) G) := by
  intro s hs
  exact MeasurableSpace.measurableSet_iInf.mp hs G

/-- Coproduct universal elimination: a family of measurable maps `(G : 𝒢) → Θ G → Z`
induces a measurable map out of `HybridSpace 𝒢 Θ`. -/
theorem measurable_hybrid_elim {𝒢 Z : Type*} {Θ : 𝒢 → Type*}
    [∀ G, MeasurableSpace (Θ G)] [MeasurableSpace Z]
    (f : ∀ G, Θ G → Z) (hf : ∀ G, Measurable (f G)) :
    Measurable (fun p : HybridSpace 𝒢 Θ => f p.1 p.2) := by
  intro s hs
  refine MeasurableSpace.measurableSet_iInf.mpr (fun G => ?_)
  exact hf G hs

/-- Branch family combining continuous `ℝ` (`true`) and discrete `Fin 2` (`false`). -/
abbrev HybridBranch (b : Bool) : Type :=
  Bool.rec (Fin 2) ℝ b

instance instMeasurableHybridBranch (b : Bool) : MeasurableSpace (HybridBranch b) := by
  cases b <;> exact inferInstance

/-- Concrete hybrid witness combining a continuous `ℝ` branch and a discrete `Fin 2` branch. -/
abbrev hybridDiscreteContinuous : Type :=
  HybridSpace Bool HybridBranch

/-- The concrete discrete–continuous hybrid space inherits a canonical `MeasurableSpace`. -/
theorem hybridDiscreteContinuousMeasurable : Nonempty (MeasurableSpace hybridDiscreteContinuous) :=
  ⟨inferInstance⟩

namespace NoiseDist

/-- Embeds a finite `NoiseDist Ω` into Mathlib's `MeasureTheory.Measure Ω`. -/
def toMeasure {Ω : Type*} [Fintype Ω] [MeasurableSpace Ω]
    (μ : NoiseDist Ω) : MeasureTheory.Measure Ω :=
  ∑ ω : Ω, ENNReal.ofReal (μ.prob ω) • MeasureTheory.Measure.dirac ω

/-- Every embedded `NoiseDist` is a genuine Mathlib `IsProbabilityMeasure`. -/
theorem toMeasure_isProbabilityMeasure {Ω : Type*} [Fintype Ω] [MeasurableSpace Ω]
    (μ : NoiseDist Ω) : MeasureTheory.IsProbabilityMeasure μ.toMeasure := by
  constructor
  rw [toMeasure, MeasureTheory.Measure.finsetSum_apply]
  simp only [MeasureTheory.Measure.smul_apply, smul_eq_mul,
    MeasureTheory.Measure.dirac_apply' _ MeasurableSet.univ, Set.indicator_univ, Pi.one_apply,
    mul_one]
  rw [← ENNReal.ofReal_sum_of_nonneg (fun ω _ => μ.nonneg ω), μ.sum_one, ENNReal.ofReal_one]

end NoiseDist

namespace CausalProcess

/-- Interprets a context-wired `CausalProcess` and noise `μ` as a Mathlib `Kernel X Y`. -/
def toKernel {X Y Ω : Type*} [Fintype Ω]
    [MeasurableSpace X] [DiscreteMeasurableSpace X]
    [MeasurableSpace Y] [MeasurableSpace Ω] [DiscreteMeasurableSpace Ω]
    (μ : NoiseDist Ω) (f : CausalProcess X Y Ω) : ProbabilityTheory.Kernel X Y where
  toFun x := MeasureTheory.Measure.map (f.eval x) μ.toMeasure
  measurable' _ _hs := MeasurableSet.of_discrete

/-- Every embedded `CausalProcess.toKernel` is a `ProbabilityTheory.IsMarkovKernel`. -/
theorem toKernel_isMarkovKernel {X Y Ω : Type*} [Fintype Ω]
    [MeasurableSpace X] [DiscreteMeasurableSpace X]
    [MeasurableSpace Y] [MeasurableSpace Ω] [DiscreteMeasurableSpace Ω]
    (μ : NoiseDist Ω) (f : CausalProcess X Y Ω) :
    ProbabilityTheory.IsMarkovKernel (f.toKernel μ) := by
  refine ⟨fun x => ⟨?_⟩⟩
  have : MeasureTheory.IsProbabilityMeasure μ.toMeasure := μ.toMeasure_isProbabilityMeasure
  change (MeasureTheory.Measure.map (f.eval x) μ.toMeasure) Set.univ = 1
  rw [MeasureTheory.Measure.map_apply (fun _ _ => MeasurableSet.of_discrete) MeasurableSet.univ,
    Set.preimage_univ, MeasureTheory.measure_univ]

/-- Embedded kernel mass on any singleton `{y}` agrees identically with `marg μ f x y`. -/
theorem toKernel_singleton_eq_marg {X Y Ω : Type*} [Fintype Ω]
    [MeasurableSpace X] [DiscreteMeasurableSpace X]
    [MeasurableSpace Y] [MeasurableSingletonClass Y]
    [MeasurableSpace Ω] [DiscreteMeasurableSpace Ω] [DecidableEq Y]
    (μ : NoiseDist Ω) (f : CausalProcess X Y Ω) (x : X) (y : Y) :
    ((f.toKernel μ) x) {y} = ENNReal.ofReal (marg μ f x y) := by
  change (MeasureTheory.Measure.map (f.eval x) μ.toMeasure) {y} = ENNReal.ofReal (marg μ f x y)
  rw [MeasureTheory.Measure.map_apply (fun _ _ => MeasurableSet.of_discrete)
    (measurableSet_singleton y)]
  rw [NoiseDist.toMeasure, MeasureTheory.Measure.finsetSum_apply]
  simp only [MeasureTheory.Measure.smul_apply, smul_eq_mul,
    MeasureTheory.Measure.dirac_apply' _ (MeasurableSet.of_discrete)]
  unfold marg
  rw [ENNReal.ofReal_sum_of_nonneg (fun ω _ => μ.nonneg ω), Finset.sum_filter]
  refine Finset.sum_congr rfl (fun ω _ => ?_)
  by_cases h : f.eval x ω = y
  · rw [Set.indicator_of_mem h]
    simp [h]
  · rw [Set.indicator_of_notMem h]
    simp [h]

/-- Independent sequential composition via `toKernel` agrees with `kernelComp` of marginals. -/
theorem toKernel_seqComp_indep {X Y Z Ω_f Ω_g : Type*}
    [Fintype Ω_f] [Fintype Ω_g] [Fintype Y]
    [MeasurableSpace X] [DiscreteMeasurableSpace X]
    [MeasurableSpace Z] [MeasurableSingletonClass Z]
    [MeasurableSpace Ω_f] [DiscreteMeasurableSpace Ω_f]
    [MeasurableSpace Ω_g] [DiscreteMeasurableSpace Ω_g]
    [DecidableEq Y] [DecidableEq Z]
    (μ_f : NoiseDist Ω_f) (μ_g : NoiseDist Ω_g)
    (f : CausalProcess X Y Ω_f) (g : CausalProcess Y Z Ω_g) (x : X) (z : Z) :
    (((CausalProcess.seqComp Prod.fst Prod.snd f g).toKernel (μ_f.prod μ_g)) x) {z} =
      ENNReal.ofReal (kernelComp (marg μ_f f) (marg μ_g g) x z) := by
  rw [toKernel_singleton_eq_marg, marg_seqComp_indep]

end CausalProcess

end CGB.GenerativeCausalDomain
